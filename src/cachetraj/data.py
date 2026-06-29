from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


def signed_log_transform(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    return np.sign(x) * np.log1p(np.abs(x))


def load_feature_dir(feature_dir: Path) -> tuple[pd.DataFrame, np.ndarray]:
    metadata = pd.read_csv(feature_dir / "metadata.csv")
    packet_data = np.load(feature_dir / "sequences_int16.npz", allow_pickle=True)
    sequences = packet_data["sequences"]
    sample_ids = [str(x) for x in packet_data["sample_id"]]
    if list(metadata["sample_id"].astype(str)) != sample_ids:
        order = {sid: idx for idx, sid in enumerate(sample_ids)}
        metadata = metadata.sort_values("sample_id", key=lambda col: col.astype(str).map(order)).reset_index(drop=True)
    return metadata, sequences


def select_rows(
    metadata: pd.DataFrame,
    experiment: str,
    splits: list[str],
    intervals: list[str] | None = None,
) -> np.ndarray:
    rows = metadata.copy()
    if experiment != "combined":
        rows = rows[rows["category"].astype(str) == experiment]
    mask = rows["condition"].astype(str).eq("cache") & rows["split"].astype(str).isin(splits)
    if intervals is not None:
        mask &= rows["interval"].astype(str).isin(intervals)
    return rows[mask].index.to_numpy(dtype=np.int64)


class TrafficDataset(Dataset):
    def __init__(self, sequences: np.ndarray, labels: np.ndarray, indices: np.ndarray):
        self.sequences = sequences
        self.labels = labels
        self.indices = np.asarray(indices, dtype=np.int64)

    def __len__(self) -> int:
        return int(self.indices.shape[0])

    def __getitem__(self, item: int):
        idx = int(self.indices[item])
        x = signed_log_transform(self.sequences[idx])[None, :]
        return torch.from_numpy(x), int(self.labels[idx]), idx

