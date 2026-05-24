#!/usr/bin/env python3
"""Benchmark train/eval throughput and GPU memory for a trainer."""
import argparse
import json
import time
from pathlib import Path

import torch

from dassl.config import get_cfg_default
from dassl.engine import build_trainer


def extend_cfg(cfg):
    from train import extend_cfg as _ext

    _ext(cfg)


def setup_cfg(args):
    from train import setup_cfg as _setup
    from argparse import Namespace

    ns = Namespace(
        root=args.root,
        output_dir=str(Path(args.output).parent / "_bench_tmp"),
        model_dir="",
        resume="",
        seed=1,
        source_domains=None,
        target_domains=None,
        transforms=None,
        trainer=args.trainer,
        backbone="",
        head="",
        beta=None,
        dataset_config_file=f"configs/datasets/{args.dataset}.yaml",
        dataset_new_config_file="",
        config_file=args.config_file,
        opts=[],
    )
    return _setup(ns)


def count_trainable(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--trainer", default="LAMP")
    ap.add_argument("--config-file", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--train-batches", type=int, default=30)
    ap.add_argument("--eval-batches", type=int, default=10)
    ap.add_argument("--count-params", action="store_true")
    args = ap.parse_args()

    import os

    repo = Path(__file__).resolve().parents[2]
    os.chdir(repo)

    cfg = setup_cfg(args)
    cfg.defrost()
    cfg.DATASET.ROOT = args.root
    cfg.USE_CUDA = torch.cuda.is_available()
    cfg.TRAINER.NAME = args.trainer
    cfg.freeze()

    trainer = build_trainer(cfg)
    trainer.build_model()
    trainer.model.to(trainer.device)

    result = {
        "trainer": args.trainer,
        "dataset": args.dataset,
        "cuda": torch.cuda.is_available(),
    }
    if args.count_params:
        result["trainable_params"] = count_trainable(trainer.model)

  # Train timing
    trainer.set_model_mode("train")
    if trainer.train_loader_x is None:
        trainer.build_data_loader()
    t0 = time.perf_counter()
    n = 0
    for batch in trainer.train_loader_x:
        trainer.forward_backward(batch)
        n += 1
        if n >= args.train_batches:
            break
    result["train_sec_per_batch"] = (time.perf_counter() - t0) / max(n, 1)
    result["train_batches"] = n

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        result["peak_gpu_mem_mb"] = None

    # Eval timing
    trainer.set_model_mode("eval")
    t0 = time.perf_counter()
    n = 0
    for batch in trainer.test_loader:
        inp, _ = trainer.parse_batch_test(batch)
        with torch.no_grad():
            trainer.model_inference(inp)
        n += 1
        if n >= args.eval_batches:
            break
    result["eval_sec_per_batch"] = (time.perf_counter() - t0) / max(n, 1)
    result["eval_batches"] = n

    if torch.cuda.is_available():
        result["peak_gpu_mem_mb"] = torch.cuda.max_memory_allocated() / (1024 ** 2)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
