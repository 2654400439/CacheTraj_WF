from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd

INTERVAL_SECONDS = {
    "0s": 0,
    "5s": 5,
    "30s": 30,
    "1m": 60,
    "5m": 300,
    "30m": 1800,
    "1h": 3600,
    "6h": 21600,
    "1d": 86400,
    "5d": 432000,
    "10d": 864000,
}
INTERVAL_ORDER = ["0s", "5s", "30s", "1m", "5m", "30m", "1h", "6h", "1d", "5d", "10d"]


def build_interval_prototypes(
    embeddings: np.ndarray,
    metadata: pd.DataFrame,
    indices: np.ndarray,
    site_col: str = "domain",
    interval_col: str = "interval",
) -> dict[str, list[tuple[str, np.ndarray]]]:
    grouped: dict[tuple[str, str], list[np.ndarray]] = defaultdict(list)
    for idx in indices:
        site = str(metadata.loc[idx, site_col])
        interval = str(metadata.loc[idx, interval_col])
        grouped[(site, interval)].append(embeddings[idx])

    trajectories: dict[str, list[tuple[str, np.ndarray]]] = defaultdict(list)
    for (site, interval), vecs in grouped.items():
        proto = np.mean(np.stack(vecs), axis=0)
        proto = proto / max(np.linalg.norm(proto), 1e-8)
        trajectories[site].append((interval, proto.astype(np.float32)))

    for site in list(trajectories):
        trajectories[site].sort(key=lambda x: INTERVAL_SECONDS.get(x[0], 10**12))
    return dict(trajectories)


def point_segment_distance(z: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom <= 1e-12:
        return float(np.linalg.norm(z - a))
    t = float(np.dot(z - a, ab) / denom)
    t = max(0.0, min(1.0, t))
    projection = a + t * ab
    return float(np.linalg.norm(z - projection))


def trajectory_distance(z: np.ndarray, trajectory: list[tuple[str, np.ndarray]]) -> float:
    points = [p for _, p in trajectory]
    if not points:
        return float("inf")
    if len(points) == 1:
        return float(np.linalg.norm(z - points[0]))
    return min(point_segment_distance(z, points[i], points[i + 1]) for i in range(len(points) - 1))


def score_trajectories(query_embeddings: np.ndarray, trajectories: dict[str, list[tuple[str, np.ndarray]]]):
    sites = sorted(trajectories)
    scores = np.zeros((query_embeddings.shape[0], len(sites)), dtype=np.float32)
    for i, z in enumerate(query_embeddings):
        for j, site in enumerate(sites):
            scores[i, j] = -trajectory_distance(z, trajectories[site])
    return scores, sites

