"""EEGNet + Temporal Attention for cross-subject P300 latency variability and interpretability."""
from __future__ import annotations

import torch
import torch.nn as nn

NAME = "EEGNet_Attention"
INPUT_TYPE = "epochs"


class EEGNetAttention(nn.Module):
    """EEGNet backbone with learned temporal attention pooling over compressed time steps."""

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
            nn.AvgPool2d(kernel_size=(1, 2)),
            nn.Dropout(float(dropout)),
        )
        # Temporal attention scores over each downsampled time bin (B, T')
        hidden_attn = max(f2 // 2, 8)
        self.temporal_attn = nn.Sequential(
            nn.Linear(f2, hidden_attn),
            nn.Tanh(),
            nn.Linear(hidden_attn, 1),
        )
        # Combine attention-pooled representation with global average for stability
        self.classifier = nn.Sequential(
            nn.Dropout(float(dropout)),
            nn.Linear(f2 * 2, 1),
        )
        self.last_attention_weights = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 3:
            x = x.unsqueeze(1)  # (B, 1, C, T)
        x = self.temporal(x)
        x = self.spatial(x)
        x = self.separable(x)  # (B, F2, 1, T')
        seq = x.squeeze(2).transpose(1, 2)  # (B, T', F2)
        attn_logits = self.temporal_attn(seq).squeeze(-1)  # (B, T')
        attn_weights = torch.softmax(attn_logits, dim=-1)  # (B, T')
        self.last_attention_weights = attn_weights.detach()
        pooled_attn = torch.sum(seq * attn_weights.unsqueeze(-1), dim=1)  # (B, F2)
        pooled_mean = seq.mean(dim=1)  # (B, F2)
        combined = torch.cat([pooled_attn, pooled_mean], dim=-1)  # (B, 2*F2)
        return self.classifier(combined).squeeze(-1)

    def get_spatial_weights(self):
        """Return depthwise spatial filter weights of shape (F1 * D, C)."""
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
    return EEGNetAttention(**kwargs)
