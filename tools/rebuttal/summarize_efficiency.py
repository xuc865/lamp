#!/usr/bin/env python3
import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    rows = []
    for jf in sorted(args.input_dir.glob("*.json")):
        d = json.loads(jf.read_text())
        d["file"] = jf.stem
        rows.append(d)

    try:
        import pandas as pd

        df = pd.DataFrame(rows)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.out, index=False)
        print(df.to_string(index=False))
        print(f"Wrote {args.out}")
    except ImportError:
        for r in rows:
            print(r)


if __name__ == "__main__":
    main()
