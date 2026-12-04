"""Compact EEGNet (Lawhern et al., 2018) for single-trial ERP classification."""
from __future__ import annotations

import torch
import torch.nn as nn

NAME = "EEGNet"
INPUT_TYPE = "epochs"


class EEGNet(nn.Module):
    """Temporal Conv -> Depthwise Spatial Conv -> Separable Conv -> Linear logit."""

    def __init__(
        self,
        n_channels: int,
        n_samples: int,
        f1: int = 8,
        d: int = 2,
        f2: int = 16,
        kern_length: int = 64,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.n_channels = int(n_channels)
        self.n_samples = int(n_samples)
        f1, d, f2 = int(f1), int(d), int(f2)
        # Ensure odd kernel length for symmetric same-padding
        k_temp = int(kern_length)
        if k_temp % 2 == 0:
            k_temp += 1
        self.temporal = nn.Sequential(
            nn.Conv2d(1, f1, kernel_size=(1, k_temp), padding=(0, k_temp // 2), bias=False),
            nn.BatchNorm2d(f1),
        )
        self.spatial = nn.Sequential(
            nn.Conv2d(f1, f1 * d, kernel_size=(self.n_channels, 1), groups=f1, bias=False),
            nn.BatchNorm2d(f1 * d),
            nn.ELU(inplace=True),
            nn.AvgPool2d(kernel_size=(1, 4)),
            nn.Dropout(float(dropout)),
        )
        self.separable = nn.Sequential(
            nn.Conv2d(f1 * d, f1 * d, kernel_size=(1, 15), padding=(0, 7), groups=f1 * d, bias=False),
            nn.Conv2d(f1 * d, f2, kernel_size=(1, 1), bias=False),
            nn.BatchNorm2d(f2),
            nn.ELU(inplace=True),
            nn.AvgPool2d(kernel_size=(1, 8)),
            nn.Dropout(float(dropout)),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, 1, self.n_channels, self.n_samples)
            feat = self._extract_features(dummy)
            flat_dim = int(feat.numel())
        self.classifier = nn.Linear(flat_dim, 1)

    def _extract_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.temporal(x)
        x = self.spatial(x)
        x = self.separable(x)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 3:
            x = x.unsqueeze(1)  # (B, 1, C, T)
        feat = self._extract_features(x)
        return self.classifier(feat.flatten(1)).squeeze(-1)

    def get_spatial_weights(self):
        """Return depthwise spatial filter weights of shape (F1 * D, C) for topographic inspection."""
        return self.spatial[0].weight.detach().cpu().numpy()[:, 0, :, 0]


def build(config, input_shape):
    n_channels, n_samples = int(input_shape[0]), int(input_shape[1])
    dl_cfg = config["deep_learning"]
    cfg = dl_cfg["eegnet"]
    kwargs = {
        "n_channels": n_channels,
        "n_samples": n_samples,
        "f1": int(cfg["f1"]),
        "d": int(cfg["d"]),
        "f2": int(cfg["f2"]),
        "kern_length": int(cfg["kern_length"]),
        "dropout": float(dl_cfg["dropout"]),
    }
    return from_kwargs(kwargs), kwargs


def from_kwargs(kwargs):
    """Rebuild the network from saved architecture kwargs (used when loading a checkpoint)."""
    return EEGNet(**kwargs)
