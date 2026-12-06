"""Group-level brain activity mapping: multi-window scalp topographies & channel-by-time ERP maps."""
from __future__ import annotations

import argparse
import inspect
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
from .data_overview import export_data_overview
from .visualize import plot_distributions, plot_erp, save_figure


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
    name = "colin27_1005" if "colin27_1005" in mne.channels.get_builtin_montages() else "standard_1005"
    montage = mne.channels.make_standard_montage(name)
    info.set_montage(montage, match_case=False, on_missing="warn")
    return info


def cluster_test(x, y, groups, channels, sfreq, times, n_permutations=1000, seed=42):
    """Spatio-temporal cluster permutation test of Target - Standard across subjects.

    ``x`` is in volts (n_trials, n_channels, n_times). Per-subject mean differences (µV) are tested
    with a one-sample, two-tailed cluster test using the MNE default cluster-forming threshold.
    Returns one row per cluster sorted by ascending p-value.
    """
    columns = ["cluster", "p_value", "t_start_ms", "t_end_ms", "channels", "sum_t"]
    channels = [str(c) for c in channels]
    times = np.asarray(times, dtype=np.float64)
    diffs = []
    for sub in sorted(np.unique(groups).tolist()):
        m = groups == sub
        tgt = np.asarray(x[m & (y == 1)], dtype=np.float64).mean(axis=0) * 1e6
        std = np.asarray(x[m & (y == 0)], dtype=np.float64).mean(axis=0) * 1e6
        diffs.append((tgt - std).T)  # (T, C): MNE expects time before space
    data = np.stack(diffs, axis=0)  # (S, T, C)

    info = _make_mne_info(channels, sfreq)
    adjacency, _ = mne.channels.find_ch_adjacency(info, "eeg")
    rng_key = "rng" if "rng" in inspect.signature(mne.stats.spatio_temporal_cluster_1samp_test).parameters else "seed"
    t_obs, clusters, p_values, _ = mne.stats.spatio_temporal_cluster_1samp_test(
        data, adjacency=adjacency, n_permutations=n_permutations, **{rng_key: seed},
        out_type="mask", tail=0, verbose=False,
    )
    rows = []
    for mask, p_val in zip(clusters, p_values):
        t_idx, c_idx = np.where(mask)
        rows.append({
            "cluster": 0,
            "p_value": float(p_val),
            "t_start_ms": float(times[t_idx.min()] * 1000),
            "t_end_ms": float(times[t_idx.max()] * 1000),
            "channels": [channels[i] for i in sorted(set(c_idx.tolist()))],
            "sum_t": float(t_obs[mask].sum()),
        })
    rows.sort(key=lambda r: r["p_value"])
    for i, r in enumerate(rows, start=1):
        r["cluster"] = i
    return pd.DataFrame(rows, columns=columns)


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

    # 3. Spatio-temporal cluster permutation test (Target - Standard)
    n_perm = int(config.get("mapping", {}).get("cluster_permutations", 1000))
    cl = cluster_test(x, y, groups, channels, meta["sfreq"], times, n_permutations=n_perm)
    cl_csv = cl.copy()
    cl_csv["channels"] = cl_csv["channels"].apply(";".join)
    cl_csv.to_csv(out_dir / "cluster_test.csv", index=False)
    sig = cl[cl["p_value"] < 0.05].reset_index(drop=True)
    if sig.empty:
        fig, ax = plt.subplots(figsize=(5, 3))
        ax.axis("off")
        ax.text(0.5, 0.5, "No significant cluster (p < 0.05)", ha="center", va="center", fontsize=11)
    else:
        fig, axes = plt.subplots(1, len(sig), figsize=(3.6 * len(sig), 3.8), squeeze=False)
        for ax, (_, row) in zip(axes[0], sig.iterrows()):
            mask = (times * 1000 >= row.t_start_ms) & (times * 1000 <= row.t_end_ms)
            vals = diff_erp[:, mask].mean(axis=1)
            vlim = float(np.abs(vals).max()) or 1.0
            in_cl = np.isin(np.asarray(channels).astype(str), row.channels)
            mne.viz.plot_topomap(
                vals, info, axes=ax, show=False, vlim=(-vlim, vlim), cmap="RdBu_r", contours=0,
                mask=in_cl, mask_params=dict(marker="o", markerfacecolor="w", markeredgecolor="k", markersize=6),
            )
            ax.set_title(f"Cluster {int(row.cluster)}: {row.t_start_ms:.0f}–{row.t_end_ms:.0f} ms\np={row.p_value:.3f}",
                         fontsize=9)
        fig.suptitle("Significant Target − Standard clusters (mean µV over cluster span)", fontsize=10)
    fig.tight_layout()
    save_figure(fig, out_dir / "cluster_test.png")

    # 4. Descriptive dataset/ERP/feature figures written to the artifacts root (shown by the notebook).
    p300 = tuple(config["features"]["p300_window"])
    export_data_overview(root, p300)
    viz = config["visualization"]
    plot_erp(root, root / "grand_average_erp.png", viz["channels"], p300)
    if (root / "features.npy").exists():
        try:
            plot_distributions(root, viz)
        except ValueError as exc:  # descriptive figure only; do not abort the mapping
            LOGGER.warning("Skipping feature_distributions.png: %s", exc)
    else:
        LOGGER.warning("No features.npy under %s; skipping feature_distributions.png.", root)

    pd.DataFrame(rows_summary).to_csv(out_dir / "group_topography_summary.csv", index=False)
    write_json(out_dir / "mapping_metadata.json", {
        "n_subjects": len(subjects),
        "n_channels": len(channels),
        "windows": windows,
        "vlim_condition_uv": vlim_cond,
        "vlim_diff_uv": vlim_diff,
        "files": ["group_topography.png", "erp_channel_time_map.png", "group_topography_summary.csv",
                  "cluster_test.csv", "cluster_test.png"],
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
