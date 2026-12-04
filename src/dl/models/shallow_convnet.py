"""ShallowConvNet (Schirrmeister et al., 2017) for single-trial EEG classification."""
from __future__ import annotations

import torch
import torch.nn as nn

NAME = "ShallowConvNet"
INPUT_TYPE = "epochs"


class ShallowConvNet(nn.Module):
    """Temporal Conv -> Spatial Conv -> Square -> MeanPool -> Log -> Linear logit."""

    def __init__(
        self,
        n_channels: int,
        n_samples: int,
        n_filters_time: int = 40,
        n_filters_spat: int = 40,
        filter_time_length: int = 25,
        pool_time_length: int = 75,
        pool_time_stride: int = 15,
        dropout: float = 0.5,
    ):
        super().__init__()
        self.n_channels = int(n_channels)
        self.n_samples = int(n_samples)
        self.conv_time = nn.Conv2d(1, int(n_filters_time), kernel_size=(1, int(filter_time_length)), bias=False)
        self.conv_spat = nn.Conv2d(int(n_filters_time), int(n_filters_spat), kernel_size=(self.n_channels, 1), bias=False)
        self.bn = nn.BatchNorm2d(int(n_filters_spat), momentum=0.1, eps=1e-5)
        self.pool = nn.AvgPool2d(kernel_size=(1, int(pool_time_length)), stride=(1, int(pool_time_stride)))
        self.dropout = nn.Dropout(float(dropout))
        with torch.no_grad():
            dummy = torch.zeros(1, 1, self.n_channels, self.n_samples)
            feat = self._extract_features(dummy)
            flat_dim = int(feat.numel())
        self.classifier = nn.Linear(flat_dim, 1)

    def _extract_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_time(x)
        x = self.conv_spat(x)
        x = self.bn(x)
        x = torch.square(x)
        x = self.pool(x)
        x = torch.log(torch.clamp(x, min=1e-6))
        x = self.dropout(x)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 3:
            x = x.unsqueeze(1)
        feat = self._extract_features(x)
        return self.classifier(feat.flatten(1)).squeeze(-1)


def build(config, input_shape):
    n_channels, n_samples = int(input_shape[0]), int(input_shape[1])
    dl_cfg = config["deep_learning"]
    cfg = dl_cfg["shallow_convnet"]
    # Adapt pool length if a tiny synthetic window is passed during unit testing
    filter_len = min(int(cfg["filter_time_length"]), max(3, n_samples // 4))
    rem = max(1, n_samples - filter_len + 1)
    pool_len = min(int(cfg["pool_time_length"]), max(2, rem // 2))
    pool_stride = min(int(cfg["pool_time_stride"]), max(1, pool_len // 2))
    kwargs = {
        "n_channels": n_channels,
        "n_samples": n_samples,
        "n_filters_time": int(cfg["n_filters_time"]),
        "n_filters_spat": int(cfg["n_filters_spat"]),
        "filter_time_length": filter_len,
        "pool_time_length": pool_len,
        "pool_time_stride": pool_stride,
        "dropout": float(dl_cfg["dropout"]),
    }
    return from_kwargs(kwargs), kwargs


def from_kwargs(kwargs):
    """Rebuild the network from saved architecture kwargs (used when loading a checkpoint)."""
    return ShallowConvNet(**kwargs)
