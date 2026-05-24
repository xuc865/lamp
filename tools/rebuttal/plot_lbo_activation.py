#!/usr/bin/env python3
"""Plot LBO activation JSONL logs from R1-C3."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    series = []
    for jf in sorted(args.root.rglob("*.jsonl")):
        loads = []
        for line in jf.read_text().splitlines():
            rec = json.loads(line)
            loads.append(rec.get("load_mean", rec.get("lbo_a")))
        if loads:
            series.append((jf.parent.name, loads[-1]))

    if not series:
        print("No jsonl logs found")
        return

    fig, ax = plt.subplots(figsize=(8, 4))
    for name, load in series[:5]:
        if isinstance(load[0], list):
            ax.plot(load[0], label=name)
    ax.set_xlabel("prompt index")
    ax.set_ylabel("activation rate")
    ax.legend()
    ax.set_title("LBO prompt activation (last batch snapshot)")
    out = args.out or args.root / "lbo_activation.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
