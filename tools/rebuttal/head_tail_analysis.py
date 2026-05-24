#!/usr/bin/env python3
"""Head/tail prompt activation & per-class accuracy (Reviewer #3 Comment 2)."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch
from tqdm import tqdm

from dassl.engine import build_trainer


def setup_cfg(args):
    from train import setup_cfg
    from argparse import Namespace

    return setup_cfg(
        Namespace(
            root=args.root,
            output_dir=args.output_dir,
            model_dir=args.model_dir,
            resume="",
            seed=1,
            source_domains=None,
            target_domains=None,
            transforms=None,
            trainer="LAMP",
            backbone="",
            head="",
            beta=None,
            dataset_config_file=f"configs/datasets/{args.dataset}.yaml",
            dataset_new_config_file="",
            config_file=args.config_file,
            opts=[],
        )
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--config-file", required=True)
    ap.add_argument("--imbalance-ratio", type=float, default=10.0)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--head-ratio", type=float, default=0.2)
    args = ap.parse_args()

    cfg = setup_cfg(args)
    cfg.defrost()
    cfg.DATASET.ROOT = args.root
    cfg.DATASET.IMBALANCE_RATIO = args.imbalance_ratio
    cfg.freeze()

    trainer = build_trainer(cfg)
    trainer.build_model()
    trainer.load_model(args.model_dir)
    trainer.model.eval()

    cls_num = trainer.dm.dataset.get_cls_num_list()
    order = sorted(range(len(cls_num)), key=lambda i: -cls_num[i])
    n_head = max(1, int(len(order) * args.head_ratio))
    head_set = set(order[:n_head])
    tail_set = set(order[n_head:])

    correct = defaultdict(lambda: [0, 0])
    loads_head, loads_tail = [], []

    for batch in tqdm(trainer.test_loader):
        inp, lab = trainer.parse_batch_test(batch)
        with torch.no_grad():
            logits, _, _, load_mat, _ = trainer.model(inp.to(trainer.device))
        pred = logits.argmax(1).cpu()
        for y, p in zip(lab, pred):
            correct[int(y)][1] += 1
            correct[int(y)][0] += int(y == p)
        if load_mat is not None:
            loads_head.append(load_mat.mean(0).cpu())

    acc_by_group = {
        "head": sum(correct[c][0] for c in head_set) / max(1, sum(correct[c][1] for c in head_set)),
        "tail": sum(correct[c][0] for c in tail_set) / max(1, sum(correct[c][1] for c in tail_set)),
    }
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "acc_head_tail.json").write_text(json.dumps(acc_by_group, indent=2))
    if loads_head:
        torch.save(torch.stack(loads_head).mean(0), out / "mean_prompt_load.pt")
    print(json.dumps(acc_by_group, indent=2))


if __name__ == "__main__":
    main()
