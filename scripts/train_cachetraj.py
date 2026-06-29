#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cachetraj.data import TrafficDataset, load_feature_dir, select_rows
from cachetraj.models import CacheTrajNet
from cachetraj.trajectory import build_interval_prototypes, score_trajectories


def parse_args():
    parser = argparse.ArgumentParser(description="Train CacheTraj traffic encoder and nearest-trajectory classifier.")
    parser.add_argument("--feature-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--experiment", choices=["top", "random", "combined"], default="top")
    parser.add_argument("--seen-intervals", required=True)
    parser.add_argument("--eval-intervals", required=True)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--latent-dim", type=int, default=512)
    parser.add_argument("--adjacent-weight", type=float, default=0.2)
    parser.add_argument("--candidate-k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def embed(model, sequences, labels, indices, device):
    loader = DataLoader(TrafficDataset(sequences, labels, indices), batch_size=256, shuffle=False)
    out = {}
    model.eval()
    with torch.no_grad():
        for x, _, idx in loader:
            _, z = model(x.to(device).float(), normalize=True)
            for sample_idx, vec in zip(idx.numpy(), z.cpu().numpy()):
                out[int(sample_idx)] = vec
    emb = np.zeros((len(labels), model.head.in_features), dtype=np.float32)
    for idx, vec in out.items():
        emb[idx] = vec
    return emb


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    metadata, sequences = load_feature_dir(args.feature_dir)
    rows = metadata[metadata["condition"].astype(str).eq("cache")].copy()
    if args.experiment != "combined":
        rows = rows[rows["category"].astype(str).eq(args.experiment)]
    encoder = LabelEncoder()
    labels = np.full(len(metadata), -1, dtype=np.int64)
    labels[rows.index] = encoder.fit_transform(rows["domain"].astype(str))
    seen = [x.strip() for x in args.seen_intervals.split(",") if x.strip()]
    eval_intervals = [x.strip() for x in args.eval_intervals.split(",") if x.strip()]
    train_idx = select_rows(metadata, args.experiment, ["train"], seen)
    val_idx = select_rows(metadata, args.experiment, ["val"], seen)
    test_idx = select_rows(metadata, args.experiment, ["test"], eval_intervals)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CacheTrajNet(len(encoder.classes_), latent_dim=args.latent_dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    loader = DataLoader(TrafficDataset(sequences, labels, train_idx), batch_size=args.batch_size, shuffle=True)
    for _ in range(args.epochs):
        model.train()
        for x, y, _idx in loader:
            logits, z = model(x.to(device).float(), normalize=True)
            loss = F.cross_entropy(logits, y.to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
    all_idx = np.concatenate([train_idx, val_idx, test_idx])
    embeddings = embed(model, sequences, labels, all_idx, device)
    proto_idx = np.concatenate([train_idx, val_idx])
    trajectories = build_interval_prototypes(embeddings, metadata, proto_idx)
    scores, sites = score_trajectories(embeddings[test_idx], trajectories)
    pred_sites = np.asarray(sites)[scores.argmax(axis=1)]
    true_sites = metadata.loc[test_idx, "domain"].astype(str).to_numpy()
    candidate_rows = []
    topk = min(args.candidate_k, len(sites))
    order = np.argsort(-scores, axis=1)[:, :topk]
    for qi, sample_idx in enumerate(test_idx):
        for rank, site_pos in enumerate(order[qi], start=1):
            candidate_rows.append(
                {
                    "sample_id": str(metadata.loc[sample_idx, "sample_id"]),
                    "true_site": str(metadata.loc[sample_idx, "domain"]),
                    "candidate_site": str(sites[site_pos]),
                    "rank": rank,
                    "temporal_score": float(scores[qi, site_pos]),
                }
            )
    summary = {
        "accuracy": float(accuracy_score(true_sites, pred_sites)),
        "macro_f1": float(f1_score(true_sites, pred_sites, average="macro")),
        "seen_intervals": seen,
        "eval_intervals": eval_intervals,
    }
    torch.save({"model": model.state_dict(), "classes": list(encoder.classes_), "args": vars(args)}, args.output_dir / "cachetraj_model.pt")
    pd.DataFrame({"sample_id": metadata.loc[test_idx, "sample_id"].astype(str), "true_site": true_sites, "pred_site": pred_sites}).to_csv(args.output_dir / "predictions.csv", index=False)
    pd.DataFrame(candidate_rows).to_csv(args.output_dir / "trajectory_candidates.csv", index=False)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
