#!/usr/bin/env python3
"""Export image/text features for t-SNE / visualization (Reviewer #3)."""
import argparse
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
            opts=["DATASET.SUBSAMPLE_CLASSES", args.subsample_classes],
        )
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--config-file", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--subsample-classes", default="base")
    ap.add_argument("--max-samples", type=int, default=1000)
    args = ap.parse_args()

    args.output_dir = str(Path(args.output_dir))
    cfg = setup_cfg(args)
    cfg.defrost()
    cfg.DATASET.ROOT = args.root
    cfg.TRAINER.PHASE = "test"
    cfg.freeze()

    trainer = build_trainer(cfg)
    trainer.build_model()
    trainer.load_model(args.model_dir)
    trainer.model.eval()
    trainer.model.to(trainer.device)

    feats, labels = [], []
    loader = trainer.test_loader
    for i, batch in enumerate(tqdm(loader)):
        inp, lab = trainer.parse_batch_test(batch)
        with torch.no_grad():
            logits, img_f, txt_f, _, _ = trainer.model(inp.to(trainer.device))
        feats.append(img_f.cpu())
        labels.append(lab.cpu())
        if sum(x.size(0) for x in feats) >= args.max_samples:
            break

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"image_features": torch.cat(feats), "labels": torch.cat(labels)},
        out / f"features_{args.subsample_classes}.pt",
    )
    print(f"Saved {out / f'features_{args.subsample_classes}.pt'}")


if __name__ == "__main__":
    main()
