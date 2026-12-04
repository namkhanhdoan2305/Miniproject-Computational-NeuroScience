"""Haufe activation patterns for linear ERP models (ERP-LDA on 50 ms erp_bins) from out-of-fold scores."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .common import LOGGER
from .data import build_input
from .mapping import compute_group_erps
from .visualize import save_figure
from .xai_metrics import alignment_metrics, amplitude_unit, top_channels

BIN_MS = 50.0  # erp_bins default bin width


def activation_pattern(x: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Haufe et al. (2014) activation pattern: Cov(x_d, s) / Var(s) for every column d of x."""
    x = np.asarray(x, dtype=np.float64)
    s = np.asarray(scores, dtype=np.float64).ravel()
    if len(x) != len(s):
        raise ValueError(f"x has {len(x)} rows but scores has {len(s)} entries.")
    if len(s) < 2:
        raise ValueError("Need at least two samples for an activation pattern.")
    sc = s - s.mean()
    var = float(sc @ sc) / (len(s) - 1)
    if var <= 0:
        raise ValueError("Scores have zero variance; activation pattern is undefined.")
    cov = (x - x.mean(axis=0)).T @ sc / (len(s) - 1)
    return cov / var


def explain_erp_run(config: dict, run_dir: Path, run_info: dict, ds) -> dict:
    """Haufe pattern of an erp_bins run (OOF scores) reshaped to (C, n_bins), compared to the binned ERP."""
    run_dir = Path(run_dir)
    x = build_input(ds, "erp_bins", run_info.get("align"))
    n_ch = len(ds.channels)
    n_bins = x.shape[1] // n_ch
    oof = pd.read_csv(run_dir / "oof_predictions.csv")
    if "seed" in oof.columns:  # multi-seed runs: explain the seed-0 scores only
        oof = oof[oof["seed"] == 0]
    oof = oof.sort_values("trial_index")
    idx = oof["trial_index"].to_numpy(dtype=int)
    pattern = activation_pattern(x[idx], oof["score"].to_numpy()).reshape(n_ch, n_bins)
    # Binning and averaging are both linear, so the binned grand-average ERP equals the ERP of the bins.
    y = np.asarray(ds.y).astype(int)
    _, _, diff, _ = compute_group_erps(x.reshape(len(x), n_ch, n_bins).astype(np.float64) * 1e-6, y,
                                       np.asarray(ds.groups))
    reference = np.abs(diff)
    centers_s = float(ds.times[0]) + (np.arange(n_bins) + 0.5) * BIN_MS / 1000.0
    p300 = tuple(config["features"]["p300_window"])
    alignment = alignment_metrics(pattern, reference, centers_s, p300)
    channels_top = top_channels(pattern, ds.channels)

    out_dir = run_dir / "xai"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "activation_pattern.npy", pattern.astype(np.float32))
    centers_ms = centers_s * 1000.0
    half = BIN_MS / 2.0
    extent = [centers_ms[0] - half, centers_ms[-1] + half, -0.5, n_ch - 0.5]
    unit = amplitude_unit(run_info.get("align"))
    vlim = float(np.abs(pattern).max()) or 1.0
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharey=True)
    im0 = axes[0].imshow(pattern, aspect="auto", origin="lower", cmap="RdBu_r", vmin=-vlim, vmax=vlim, extent=extent)
    axes[0].axvspan(p300[0] * 1000, p300[1] * 1000, color="gray", alpha=0.12)
    axes[0].set_yticks(np.arange(n_ch))
    axes[0].set_yticklabels(ds.channels, fontsize=8)
    title = run_info.get("model_name", run_info["model"])
    axes[0].set(xlabel="Time (ms)", ylabel="EEG Channel", title=f"{title} | Haufe activation pattern ({unit} per score)")
    fig.colorbar(im0, ax=axes[0], pad=0.02).set_label(f"{unit} per score")
    im1 = axes[1].imshow(reference, aspect="auto", origin="lower", cmap="viridis", extent=extent)
    axes[1].set(xlabel="Time (ms)", title=f"Binned |Target − Standard| ERP ({unit})\n"
                f"Spearman r={alignment['spearman_r']:.3f}, Cosine={alignment['cosine']:.3f}")
    fig.colorbar(im1, ax=axes[1], pad=0.02).set_label(unit)
    fig.tight_layout()
    save_figure(fig, out_dir / "xai_attribution_map.png")

    peak_c, peak_b = np.unravel_index(int(np.argmax(np.abs(pattern))), pattern.shape)
    LOGGER.info("Haufe pattern %s | top channel %s | Spearman r=%.3f | P300 enrichment=%.2fx",
                run_info.get("run_id"), channels_top[0], alignment["spearman_r"], alignment["p300_enrichment"])
    return {
        "method": "haufe_activation_pattern",
        "bin_ms": BIN_MS,
        "top_channels": channels_top,
        "peak": {"channel": str(ds.channels[peak_c]), "time_ms": float(centers_ms[peak_b]),
                 "value": float(pattern[peak_c, peak_b])},
        "alignment": alignment,
    }
