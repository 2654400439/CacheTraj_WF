#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Fuse trajectory candidate scores with precomputed cache-semantic "
            "gallery compatibility scores."
        )
    )
    parser.add_argument(
        "--trajectory-candidates",
        type=Path,
        required=True,
        help="CSV from train_cachetraj.py with sample_id,candidate_site,rank,temporal_score.",
    )
    parser.add_argument(
        "--semantic-scores",
        type=Path,
        required=True,
        help="CSV with sample_id,candidate_site,semantic_score from an offline semantic gallery.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--lambda-weight", type=float, default=1.0)
    parser.add_argument("--normalize", choices=["zscore", "minmax", "none"], default="zscore")
    return parser.parse_args()


def normalize_group(values: pd.Series, mode: str) -> pd.Series:
    if mode == "none":
        return values.astype(float)
    if mode == "minmax":
        lo = float(values.min())
        hi = float(values.max())
        if hi - lo < 1e-8:
            return pd.Series(np.zeros(len(values)), index=values.index)
        return (values - lo) / (hi - lo)
    std = float(values.std(ddof=0))
    if std < 1e-8:
        return pd.Series(np.zeros(len(values)), index=values.index)
    return (values - float(values.mean())) / std


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    temporal = pd.read_csv(args.trajectory_candidates)
    semantic = pd.read_csv(args.semantic_scores)
    required_temporal = {"sample_id", "candidate_site", "temporal_score"}
    required_semantic = {"sample_id", "candidate_site", "semantic_score"}
    if not required_temporal.issubset(temporal.columns):
        raise ValueError(f"trajectory candidates must contain {sorted(required_temporal)}")
    if not required_semantic.issubset(semantic.columns):
        raise ValueError(f"semantic scores must contain {sorted(required_semantic)}")

    merged = temporal.merge(semantic, on=["sample_id", "candidate_site"], how="left")
    merged["semantic_score"] = merged["semantic_score"].fillna(merged["semantic_score"].min())
    merged["temporal_norm"] = merged.groupby("sample_id")["temporal_score"].transform(lambda x: normalize_group(x, args.normalize))
    merged["semantic_norm"] = merged.groupby("sample_id")["semantic_score"].transform(lambda x: normalize_group(x, args.normalize))
    merged["final_score"] = merged["temporal_norm"] + args.lambda_weight * merged["semantic_norm"]

    best = merged.sort_values(["sample_id", "final_score"], ascending=[True, False]).groupby("sample_id", as_index=False).first()
    best = best.rename(columns={"candidate_site": "pred_site"})
    merged.to_csv(args.output_dir / "fused_candidate_scores.csv", index=False)
    best.to_csv(args.output_dir / "fused_predictions.csv", index=False)

    if "true_site" in best.columns:
        y_true = best["true_site"].astype(str)
        y_pred = best["pred_site"].astype(str)
        summary = {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
            "lambda_weight": args.lambda_weight,
            "normalize": args.normalize,
        }
        pd.DataFrame([summary]).to_csv(args.output_dir / "fusion_summary.csv", index=False)
        print(summary)
    else:
        print(f"Wrote {args.output_dir / 'fused_predictions.csv'}")


if __name__ == "__main__":
    main()
