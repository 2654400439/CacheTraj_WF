from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DFTrafficEncoder(nn.Module):
    """DF-style 1D CNN encoder for signed packet-length sequences."""

    def __init__(self, latent_dim: int = 512, dropout_scale: float = 1.0):
        super().__init__()
        self.blocks = nn.Sequential(
            self._block(1, 32, elu=True, drop=0.10 * dropout_scale),
            self._block(32, 64, drop=0.10 * dropout_scale),
            self._block(64, 128, drop=0.10 * dropout_scale),
            self._block(128, 256, drop=0.10 * dropout_scale),
            nn.AdaptiveAvgPool1d(16),
        )
        self.proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 16, latent_dim),
            nn.BatchNorm1d(latent_dim),
            nn.ReLU(),
            nn.Dropout(0.55 * dropout_scale),
        )

    @staticmethod
    def _block(in_ch: int, out_ch: int, elu: bool = False, drop: float = 0.1) -> nn.Sequential:
        act = nn.ELU(alpha=1.0) if elu else nn.ReLU()
        return nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size=8, padding="same"),
            nn.BatchNorm1d(out_ch),
            act,
            nn.Conv1d(out_ch, out_ch, kernel_size=8, padding="same"),
            nn.BatchNorm1d(out_ch),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=8, stride=4, padding=3),
            nn.Dropout(drop),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.blocks(x))


class CacheTrajNet(nn.Module):
    """Traffic encoder plus supervised classification head."""

    def __init__(self, n_classes: int, latent_dim: int = 512, dropout_scale: float = 1.0):
        super().__init__()
        self.encoder = DFTrafficEncoder(latent_dim=latent_dim, dropout_scale=dropout_scale)
        self.head = nn.Linear(latent_dim, n_classes)

    def forward(self, x: torch.Tensor, normalize: bool = False):
        z = self.encoder(x)
        if normalize:
            z = F.normalize(z, dim=1)
        return self.head(z), z


class AlignmentNetwork(nn.Module):
    """Map a no-cache traffic anchor and cache semantic vector to a cached prototype."""

    def __init__(self, anchor_dim: int, semantic_dim: int, latent_dim: int = 512):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(anchor_dim + semantic_dim),
            nn.Linear(anchor_dim + semantic_dim, latent_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(latent_dim, latent_dim),
        )

    def forward(self, anchor: torch.Tensor, semantic: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(torch.cat([anchor, semantic], dim=1)), dim=1)

