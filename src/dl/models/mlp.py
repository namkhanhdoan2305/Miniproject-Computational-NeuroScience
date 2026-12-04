"""Simple Multi-Layer Perceptron (MLP) on the exact 785 handcrafted EEG features."""
from __future__ import annotations

import torch
import torch.nn as nn

NAME = "MLP"
INPUT_TYPE = "features"


class FeatureMLP(nn.Module):
    def __init__(self, n_features: int, hidden_dims=(256, 64), dropout: float = 0.25):
        super().__init__()
        layers = []
        in_dim = int(n_features)
        for h in hidden_dims:
            layers.extend([
                nn.Linear(in_dim, int(h)),
                nn.BatchNorm1d(int(h)),
                nn.ELU(inplace=True),
                nn.Dropout(float(dropout)),
            ])
            in_dim = int(h)
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def build(config, input_shape):
    n_features = int(input_shape[0])
    dl_cfg = config["deep_learning"]
    mlp_cfg = dl_cfg["mlp"]
    kwargs = {
        "n_features": n_features,
        "hidden_dims": tuple(mlp_cfg["hidden_dims"]),
        "dropout": float(dl_cfg["dropout"]),
    }
    return from_kwargs(kwargs), kwargs


def from_kwargs(kwargs):
    """Rebuild the network from saved architecture kwargs (used when loading a checkpoint)."""
    return FeatureMLP(**kwargs)
