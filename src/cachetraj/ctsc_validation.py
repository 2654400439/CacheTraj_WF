from __future__ import annotations

import numpy as np
import pandas as pd


def consistency(real: np.ndarray, cloned: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Return 1 - relative error, clipped to [0, 1]. Higher is better."""
    real = np.asarray(real, dtype=np.float64)
    cloned = np.asarray(cloned, dtype=np.float64)
    score = 1.0 - np.abs(cloned - real) / np.maximum(np.abs(real), eps)
    return np.clip(score, 0.0, 1.0)


def cosine_similarity(a: np.ndarray, b: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return np.sum(a * b, axis=1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), eps)


def summarize_ctsc_pairs(
    real: pd.DataFrame,
    cloned: pd.DataFrame,
    key_cols: list[str],
    count_metrics: list[str],
) -> pd.DataFrame:
    merged = real.merge(cloned, on=key_cols, suffixes=("_real", "_ctsc"))
    rows = []
    for interval, group in merged.groupby("interval", sort=False):
        row = {"interval": interval, "n_sites": int(group.shape[0])}
        for metric in count_metrics:
            vals = consistency(group[f"{metric}_real"].to_numpy(), group[f"{metric}_ctsc"].to_numpy())
            row[f"{metric}_consistency_mean"] = float(vals.mean())
            row[f"{metric}_consistency_std"] = float(vals.std(ddof=0))
        rows.append(row)
    return pd.DataFrame(rows)

