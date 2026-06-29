#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cachetraj.ctsc_validation import summarize_ctsc_pairs


def parse_args():
    parser = argparse.ArgumentParser(description="Summarize real-waiting vs CTSC consistency metrics.")
    parser.add_argument("--real-metrics", type=Path, required=True)
    parser.add_argument("--ctsc-metrics", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--key-cols", default="site_id,interval")
    parser.add_argument(
        "--count-metrics",
        default="cache_state_count,resource_count,load_time_ms,flow_count,packet_count",
        help="Numeric columns compared by 1 - relative error.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    real = pd.read_csv(args.real_metrics)
    cloned = pd.read_csv(args.ctsc_metrics)
    summary = summarize_ctsc_pairs(
        real,
        cloned,
        [x.strip() for x in args.key_cols.split(",") if x.strip()],
        [x.strip() for x in args.count_metrics.split(",") if x.strip()],
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output, index=False)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
