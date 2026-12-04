"""Group-level brain activity mapping: multi-window scalp topographies & channel-by-time ERP maps."""
from __future__ import annotations

import argparse
from pathlib import Path

if __package__ in (None, ""):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "src"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd

from .common import DEFAULT_CONFIG, LOGGER, artifact_dir, load_config, load_epochs, setup_logging, write_json
from .visualize import save_figure


def compute_group_erps(x, y, groups):
    """Average trials within each subject/class first, then average equally across subjects (µV)."""
    subjects = sorted(np.unique(groups).tolist())
    std_subs, tgt_subs = [], []
    for sub in subjects:
        m = groups == sub
        std_subs.append(np.asarray(x[m & (y == 0)], dtype=np.float64).mean(axis=0) * 1e6)
        tgt_subs.append(np.asarray(x[m & (y == 1)], dtype=np.float64).mean(axis=0) * 1e6)
    std_arr = np.stack(std_subs, axis=0)  # (S, C, T)
    tgt_arr = np.stack(tgt_subs, axis=0)  # (S, C, T)
    return std_arr.mean(axis=0), tgt_arr.mean(axis=0), (tgt_arr - std_arr).mean(axis=0), subjects


def _make_mne_info(channels, sfreq):
    info = mne.create_info(ch_names=list(channels), sfreq=float(sfreq), ch_types="eeg")
    montage = mne.channels.make_standard_montage("standard_1005")
    info.set_montage(montage, match_case=False, on_missing="warn")
    return info


def run(config):
    root = artifact_dir(config)
    x, y, groups, channels, times, meta = load_epochs(root)
    out_dir = root / "mapping"
    out_dir.mkdir(parents=True, exist_ok=True)

    std_erp, tgt_erp, diff_erp, subjects = compute_group_erps(x, y, groups)
    np.save(out_dir / "group_erp_standard.npy", std_erp.astype(np.float32))
    np.save(out_dir / "group_erp_target.npy", tgt_erp.astype(np.float32))
    np.save(out_dir / "group_erp_diff.npy", diff_erp.astype(np.float32))
    np.save(out_dir / "times.npy", times)
    np.save(out_dir / "ch_names.npy", channels)

    windows = config["mapping"]["windows"]
    info = _make_mne_info(channels, meta["sfreq"])

    # 1. Multi-window group scalp topography (Standard, Target, Target - Standard)
    win_items = list(windows.items())
    fig, axes = plt.subplots(3, len(win_items), figsize=(3.4 * len(win_items), 8.6), squeeze=False)
    rows_summary = []

    # Shared symmetric vlim across conditions and windows
    cond_vals, diff_vals = [], []
    win_means = {}
    for wname, (t0, t1) in win_items:
        mask = (times >= t0) & (times <= t1)
        if mask.sum() < 1:
            continue
        s_m = std_erp[:, mask].mean(axis=1)
        t_m = tgt_erp[:, mask].mean(axis=1)
        d_m = diff_erp[:, mask].mean(axis=1)
        win_means[wname] = (s_m, t_m, d_m, t0, t1)
        cond_vals.extend([np.abs(s_m).max(), np.abs(t_m).max()])
        diff_vals.append(np.abs(d_m).max())
        for ch_idx, ch in enumerate(channels):
            rows_summary.append({
                "window": wname, "tmin_s": t0, "tmax_s": t1, "channel": str(ch),
                "standard_uv": float(s_m[ch_idx]), "target_uv": float(t_m[ch_idx]),
                "diff_uv": float(d_m[ch_idx]),
            })

    vlim_cond = float(max(cond_vals) if cond_vals else 1.0)
    vlim_diff = float(max(diff_vals) if diff_vals else 1.0)

    for col, (wname, (s_m, t_m, d_m, t0, t1)) in enumerate(win_means.items()):
        for row_idx, (vals, label, vlim) in enumerate([
            (s_m, "Standard", vlim_cond),
            (t_m, "Target", vlim_cond),
            (d_m, "Target − Standard", vlim_diff),
        ]):
            ax = axes[row_idx, col]
            mne.viz.plot_topomap(vals, info, axes=ax, show=False, vlim=(-vlim, vlim), cmap="RdBu_r", contours=4)
            if row_idx == 0:
                ax.set_title(f"{wname}\n({int(t0*1000)}–{int(t1*1000)} ms)", fontsize=10, fontweight="bold")
            if col == 0:
                ax.set_ylabel(label, fontsize=10, fontweight="bold")

    fig.suptitle(f"Group-Level Scalp Topography (n={len(subjects)} subjects, average reference, µV)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    save_figure(fig, out_dir / "group_topography.png")

    # 2. Spatiotemporal Channel × Time Difference ERP Heatmap
    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    vmax = float(np.percentile(np.abs(diff_erp), 99)) or 1.0
    im = ax.imshow(
        diff_erp, aspect="auto", origin="lower", cmap="RdBu_r", vmin=-vmax, vmax=vmax,
        extent=[times[0] * 1000, times[-1] * 1000, -0.5, len(channels) - 0.5],
    )
    ax.axvline(0, color="black", linestyle="--", linewidth=1.0, label="Stimulus onset")
    p300_lo, p300_hi = config["features"]["p300_window"]
    ax.axvspan(p300_lo * 1000, p300_hi * 1000, color="gray", alpha=0.14, label="P300 window")
    ax.set_yticks(np.arange(len(channels)))
    ax.set_yticklabels(channels, fontsize=8)
    ax.set(xlabel="Time relative to stimulus (ms)", ylabel="EEG Channel",
           title=f"Grand-Average Target − Standard ERP Map (n={len(subjects)} subjects)")
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label("Amplitude difference (µV)")
    fig.tight_layout()
    save_figure(fig, out_dir / "erp_channel_time_map.png")

    pd.DataFrame(rows_summary).to_csv(out_dir / "group_topography_summary.csv", index=False)
    write_json(out_dir / "mapping_metadata.json", {
        "n_subjects": len(subjects),
        "n_channels": len(channels),
        "windows": windows,
        "vlim_condition_uv": vlim_cond,
        "vlim_diff_uv": vlim_diff,
        "files": ["group_topography.png", "erp_channel_time_map.png", "group_topography_summary.csv"],
    })
    LOGGER.info("Group brain activity mapping exported to %s (n=%d subjects)", out_dir, len(subjects))
    return out_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--artifacts", type=Path)
    args = parser.parse_args()
    setup_logging()
    config = load_config(args.config)
    if args.artifacts:
        config["paths"]["artifacts"] = str(args.artifacts)
    run(config)


if __name__ == "__main__":
    main()
