"""EEGNet + Latency-Aware Temporal Attention for cross-subject P300 latency variability and interpretability."""
from __future__ import annotations

import torch
import torch.nn as nn

NAME = "EEGNet_Attention"
INPUT_TYPE = "epochs"


class EEGNetAttention(nn.Module):
    """EEGNet backbone with positional temporal attention gating + latency-preserving & context readout."""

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
        with torch.no_grad():
            dummy = torch.zeros(1, 1, self.n_channels, self.n_samples)
            trunk = self.separable(self.spatial(self.temporal(dummy)))
            t_steps = int(trunk.shape[-1])
        self.t_steps = t_steps
        self.pos_embed = nn.Parameter(torch.zeros(1, t_steps, f2))
        nn.init.normal_(self.pos_embed, mean=0.0, std=0.02)

        hidden_attn = max(f2 // 2, 8)
        self.temporal_attn = nn.Sequential(
            nn.LayerNorm(f2),
            nn.Linear(f2, hidden_attn),
            nn.Tanh(),
            nn.Linear(hidden_attn, 1),
        )
        readout_k = min(4, max(1, t_steps))
        self.readout_pool = nn.AvgPool1d(kernel_size=readout_k)
        lat_dim = f2 * max(1, t_steps // readout_k)
        self.classifier = nn.Sequential(
            nn.Dropout(float(dropout)),
            nn.Linear(lat_dim + f2, 1),
        )
        self.last_attention_weights = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 3:
            x = x.unsqueeze(1)  # (B, 1, C, T)
        x = self.temporal(x)
        x = self.spatial(x)
        x = self.separable(x)  # (B, F2, 1, T')
        seq = x.squeeze(2).transpose(1, 2)  # (B, T', F2)
        attn_logits = self.temporal_attn(seq + self.pos_embed).squeeze(-1)  # (B, T')
        attn_weights = torch.softmax(attn_logits, dim=-1)  # (B, T')
        self.last_attention_weights = attn_weights.detach()

        # Residual latency-preserving gate (1.0 under uniform attention) + attention context vector
        gate = 0.5 * (1.0 + float(self.t_steps) * attn_weights.unsqueeze(-1))
        gated = (seq * gate).transpose(1, 2)  # (B, F2, T')
        lat_feat = self.readout_pool(gated).flatten(1)
        ctx_feat = torch.sum(seq * attn_weights.unsqueeze(-1), dim=1)  # (B, F2)
        combined = torch.cat([lat_feat, ctx_feat], dim=-1)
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
