#!/usr/bin/env python3
"""Parse B2N eval logs under output/rebuttal/b2n and aggregate HM-A / macro-F1."""
import argparse
import re
from pathlib import Path

import numpy as np

HM_RE = re.compile(r"harmonic mean[:\s]+([\d.]+)", re.I)
ACC_RE = re.compile(r"\* accuracy:\s*([\d.]+)%", re.I)
F1_RE = re.compile(r"macro_f1:\s*([\d.]+)%", re.I)


def parse_log(path: Path):
    text = path.read_text(errors="ignore")
    out = {}
    m = HM_RE.search(text)
    if m:
        out["hm"] = float(m.group(1))
    m = ACC_RE.search(text)
    if m:
        out["acc"] = float(m.group(1))
    m = F1_RE.search(text)
    if m:
        out["macro_f1"] = float(m.group(1))
    return out


def find_logs(root: Path):
    for p in root.rglob("log.txt"):
        yield p
    for p in root.rglob("train.log"):
        yield p
    for p in root.rglob("test_*.log"):
        yield p


def find_metrics_json(root: Path):
    for p in root.rglob("metrics_*.json"):
        yield p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--aggregate", choices=["none", "mean_std"], default="none")
    args = ap.parse_args()

    rows = []
    for logf in find_logs(args.root):
        metrics = parse_log(logf)
        if not metrics:
            continue
        rel = logf.relative_to(args.root)
        rows.append({"source": "log", "path": str(rel), **metrics})

    for mj in find_metrics_json(args.root):
        try:
            import json

            data = json.loads(mj.read_text())
            res = data.get("results", data)
            row = {
                "source": "json",
                "path": str(mj.relative_to(args.root)),
                "subsample": data.get("subsample_classes", ""),
            }
            if isinstance(res, dict):
                row.update({k: v for k, v in res.items() if isinstance(v, (int, float))})
            rows.append(row)
        except Exception:
            pass

    if not rows:
        print(f"No metrics found under {args.root}")
        return

    try:
        import pandas as pd

        df = pd.DataFrame(rows)
        if args.aggregate == "mean_std" and "hm" in df.columns:
            print(df.groupby(df["path"].str.extract(r"seed(\d+)")[0])["hm"].agg(["mean", "std"]))
        print(df.to_string(index=False))
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(args.out, index=False)
            print(f"Wrote {args.out}")
    except ImportError:
        for r in rows:
            print(r)


if __name__ == "__main__":
    main()
