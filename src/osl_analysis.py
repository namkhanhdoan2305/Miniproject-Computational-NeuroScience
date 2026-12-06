"""OSL-ephys quality control (GESD) and OSL-dynamics Hidden Markov Model (HMM) brain-state mapping.

Complements MNE-Python static ERP topographies (src/mapping.py) with:
  1. OSL-ephys Generalized Extreme Studentized Deviate (GESD) sensor & trial outlier diagnostics.
  2. OSL-dynamics multichannel HMM transient brain-state discovery (K states): spatial mean/power
     topographies, state lifetimes/fractional occupancies, Markov transitions, and stimulus-locked
     evoked state probability dynamics (Target vs Standard across subjects with Holm-Wilcoxon tests).
"""
from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import shutil
import tempfile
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
from scipy import stats

from .common import DEFAULT_CONFIG, LOGGER, artifact_dir, load_config, load_epochs, read_json, setup_logging, write_json
from .mapping import _make_mne_info
from .visualize import COLORS, save_figure, subject_confidence_interval
from .compare import holm


def rosner_gesd(x: np.ndarray, alpha: float = 0.05, p_out: float = 0.1, outlier_side: int = 0) -> np.ndarray:
    """Generalized Extreme Studentized Deviate (GESD) test matching osl_ephys.preprocessing.osl_wrappers.gesd.

    Uses the exact Rosner (1983) / OSL-ephys formulation without triggering osl_ephys's source_recon circular import.
    """
    arr = np.asarray(x, dtype=np.float64).ravel().copy()
    n = len(arr)
    mask = np.zeros(n, dtype=bool)
    if n < 4:
        return mask
    n_out = int(np.floor(n * float(p_out))) if p_out < 1 else int(p_out)
    n_out = min(max(n_out, 1), n - 3)
    if not np.isfinite(arr).all():
        bad = ~np.isfinite(arr)
        mask |= bad
        arr = np.where(bad, np.nanmedian(arr[np.isfinite(arr)]) if np.isfinite(arr).any() else 0.0, arr)

    orig_idx = np.arange(n)
    work = arr.copy()
    work_idx = orig_idx.copy()
    r_vals = np.zeros(n_out, dtype=np.float64)
    lam_vals = np.zeros(n_out, dtype=np.float64)
    removed_idx = np.zeros(n_out, dtype=int)

    for i in range(n_out):
        m = len(work)
        mean = float(np.mean(work))
        sd = float(np.std(work, ddof=1))
        if sd <= 1e-15:
            break
        if outlier_side == 1:
            dev = work - mean
        elif outlier_side == -1:
            dev = mean - work
        else:
            dev = np.abs(work - mean)
        pick = int(np.argmax(dev))
        r_vals[i] = float(dev[pick] / sd)
        removed_idx[i] = int(work_idx[pick])
        work = np.delete(work, pick)
        work_idx = np.delete(work_idx, pick)

        df = m - 2
        p_crit = 1.0 - alpha / (2.0 * m) if outlier_side == 0 else 1.0 - alpha / m
        t_val = float(stats.t.ppf(p_crit, df))
        lam_vals[i] = ((m - 1) * t_val) / np.sqrt((m - 2 + t_val ** 2) * m)

    exceed = np.flatnonzero(r_vals > lam_vals)
    if exceed.size > 0:
        k_max = int(exceed[-1]) + 1
        mask[removed_idx[:k_max]] = True
    return mask


def compute_gesd_qc(x: np.ndarray, y: np.ndarray, groups: np.ndarray, channels, out_dir: Path,
                    alpha: float = 0.05) -> pd.DataFrame:
    """Run OSL-ephys GESD outlier diagnostics per subject across channels and single trials."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    subjects = sorted(np.unique(groups).tolist())
    rows = []
    ch_flag_counts = np.zeros(len(channels), dtype=int)

    for sub in subjects:
        m = groups == sub
        xs = np.asarray(x[m], dtype=np.float64) * 1e6  # (N_s, C, T) in µV
        ys = np.asarray(y[m], dtype=int)
        # 1. Sensor-level RMS GESD (identifies residual high/low-variance electrodes)
        ch_rms = np.sqrt(np.mean(xs ** 2, axis=(0, 2)))
        ch_flags = rosner_gesd(ch_rms, alpha=alpha, p_out=0.15, outlier_side=0)
        ch_flag_counts += ch_flags.astype(int)

        # 2. Single-trial GFP/RMS GESD (identifies residual high-variance epochs post-ICA)
        trial_rms = np.sqrt(np.mean(xs ** 2, axis=(1, 2)))
        tr_flags = rosner_gesd(trial_rms, alpha=alpha, p_out=0.10, outlier_side=1)
        std_mask, tgt_mask = ys == 0, ys == 1
        rows.append({
            "subject": str(sub),
            "n_trials": int(len(ys)),
            "gesd_flagged_channels": int(ch_flags.sum()),
            "flagged_channel_names": ";".join(str(channels[i]) for i in np.flatnonzero(ch_flags)),
            "gesd_outlier_trials": int(tr_flags.sum()),
            "gesd_outlier_rate": float(tr_flags.mean()),
            "gesd_outlier_rate_standard": float(tr_flags[std_mask].mean()) if std_mask.any() else 0.0,
            "gesd_outlier_rate_target": float(tr_flags[tgt_mask].mean()) if tgt_mask.any() else 0.0,
            "median_trial_rms_uv": float(np.median(trial_rms)),
        })

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "osl_gesd_qc.csv", index=False)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4.6))
    x_pos = np.arange(len(df))
    ax1.bar(x_pos - 0.18, df["gesd_outlier_rate_standard"] * 100.0, width=0.36, color=COLORS[0], label="Standard")
    ax1.bar(x_pos + 0.18, df["gesd_outlier_rate_target"] * 100.0, width=0.36, color=COLORS[1], label="Target")
    ax1.set_xticks(x_pos, df["subject"], rotation=90, fontsize=6.5)
    ax1.set(ylabel="Residual GESD outlier trials (%)",
            title=f"OSL-ephys GESD Post-Preprocessing Trial QC (mean={df['gesd_outlier_rate'].mean()*100:.2f}%)")
    ax1.legend(fontsize=8)
    ax1.grid(axis="y", alpha=0.3)

    ch_pos = np.arange(len(channels))
    ax2.bar(ch_pos, ch_flag_counts, color="#009E73")
    ax2.set_xticks(ch_pos, [str(c) for c in channels], rotation=90, fontsize=7.5)
    ax2.set(ylabel=f"Subjects flagged (out of {len(subjects)})",
            title="OSL-ephys GESD Sensor Variance Flags Across Cohort")
    ax2.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    save_figure(fig, out_dir / "osl_gesd_qc.png")
    return df


def _fit_osl_hmm(sessions: list[np.ndarray], sfreq: float, seq_len: int, n_states: int,
                 n_epochs: int, seed: int) -> dict:
    """Fit OSL-dynamics HMM when available; fall back to Gaussian mixture state inference offline."""
    has_osld = importlib.util.find_spec("osl_dynamics") is not None
    if has_osld:
        import tensorflow as tf
        from osl_dynamics.data import Data
        from osl_dynamics.inference import modes
        from osl_dynamics.models import hmm

        np.random.seed(seed)
        tf.random.set_seed(seed)
        tmp_store = Path(tempfile.mkdtemp(prefix="osld_store_"))
        try:
            data = Data([np.asarray(s, dtype=np.float32) for s in sessions],
                        sampling_frequency=float(sfreq), time_axis_first=True,
                        store_dir=str(tmp_store / "data"))
            data.prepare({"standardize": {}})
            n_ch = int(sessions[0].shape[1])
            total_seq = sum(len(s) // seq_len for s in sessions)
            batch_size = min(128, max(8, total_seq // 4))
            cfg = hmm.Config(
                n_states=int(n_states),
                n_channels=n_ch,
                sequence_length=int(seq_len),
                learn_means=True,
                learn_covariances=True,
                batch_size=int(batch_size),
                learning_rate=0.01,
                n_epochs=int(n_epochs),
                n_init=3 if n_epochs >= 6 else 1,
                n_init_epochs=min(2, max(1, n_epochs // 3)),
            )
            model = hmm.Model(cfg)
            model.random_state_time_course_initialization(
                data, n_init=cfg.n_init, n_epochs=cfg.n_init_epochs
            )
            model.fit(data, epochs=int(n_epochs))
            gammas = model.get_gamma(data)
            if isinstance(gammas, np.ndarray):
                gammas = [gammas]
            means = np.asarray(model.get_means(), dtype=np.float64)
            covs = np.asarray(model.get_covariances(), dtype=np.float64)
            trans = np.asarray(model.get_trans_prob(), dtype=np.float64)
            stc = modes.argmax_time_courses(gammas)
            fo = np.asarray(modes.fractional_occupancies(stc), dtype=np.float64)
            lt = np.asarray(modes.mean_lifetimes(stc, sampling_frequency=float(sfreq)), dtype=np.float64) * 1000.0
            itv = np.asarray(modes.mean_intervals(stc, sampling_frequency=float(sfreq)), dtype=np.float64) * 1000.0
            sr = np.asarray(modes.switching_rates(stc, sampling_frequency=float(sfreq)), dtype=np.float64)
            data.delete_dir()
            ver = importlib.metadata.version("osl-dynamics")
            return {
                "backend": f"osl-dynamics {ver}",
                "gammas": gammas, "means": means, "covs": covs, "trans": trans,
                "fo": fo, "lifetimes_ms": lt, "intervals_ms": itv, "switching_hz": sr,
            }
        finally:
            shutil.rmtree(tmp_store, ignore_errors=True)

    # Lightweight Gaussian mixture fallback for offline unit testing when osl-dynamics is not installed
    from sklearn.mixture import GaussianMixture

    normed = []
    for s in sessions:
        mu = s.mean(axis=0, keepdims=True)
        sd = np.where(s.std(axis=0, keepdims=True) < 1e-8, 1.0, s.std(axis=0, keepdims=True))
        normed.append((s - mu) / sd)
    stacked = np.concatenate(normed, axis=0)
    rng = np.random.default_rng(seed)
    sub_idx = rng.choice(len(stacked), size=min(len(stacked), 15000), replace=False)
    gmm = GaussianMixture(n_components=int(n_states), covariance_type="full", max_iter=60, random_state=seed)
    gmm.fit(stacked[sub_idx])
    gammas = [gmm.predict_proba(s) for s in normed]
    trans = np.zeros((n_states, n_states), dtype=np.float64)
    fo, lt, itv, sr = [], [], [], []
    for g in gammas:
        z = np.argmax(g, axis=1)
        for a, b in zip(z[:-1], z[1:]):
            trans[a, b] += 1.0
        fo_s = np.array([(z == k).mean() for k in range(n_states)], dtype=np.float64)
        fo.append(fo_s)
        switches = float(np.mean(z[1:] != z[:-1]) * sfreq)
        sr.append(np.full(n_states, switches))
        lt_s, itv_s = np.zeros(n_states), np.zeros(n_states)
        for k in range(n_states):
            runs = np.diff(np.where(np.r_[False, z == k, False])[0])
            on_runs = runs[0::2] if (len(z) and z[0] == k) else runs
            # Count contiguous 1-runs directly
            padded = np.r_[0, (z == k).astype(int), 0]
            starts = np.flatnonzero(np.diff(padded) == 1)
            ends = np.flatnonzero(np.diff(padded) == -1)
            lens = ends - starts
            lt_s[k] = float(lens.mean() / sfreq * 1000.0) if len(lens) else 0.0
            p0 = np.r_[0, (z != k).astype(int), 0]
            s0 = np.flatnonzero(np.diff(p0) == 1)
            e0 = np.flatnonzero(np.diff(p0) == -1)
            l0 = e0 - s0
            itv_s[k] = float(l0.mean() / sfreq * 1000.0) if len(l0) else 0.0
        lt.append(lt_s)
        itv.append(itv_s)
    row_sums = np.maximum(trans.sum(axis=1, keepdims=True), 1.0)
    trans = trans / row_sums
    return {
        "backend": "sklearn-gmm-fallback",
        "gammas": gammas, "means": np.asarray(gmm.means_, dtype=np.float64),
        "covs": np.asarray(gmm.covariances_, dtype=np.float64), "trans": trans,
        "fo": np.asarray(fo), "lifetimes_ms": np.asarray(lt),
        "intervals_ms": np.asarray(itv), "switching_hz": np.asarray(sr),
    }


def run(config: dict, n_states: int = 4, n_epochs: int = 12, overwrite: bool = False) -> dict:
    """Execute OSL-ephys GESD QC and OSL-dynamics HMM brain-state mapping on consolidated epochs."""
    root = artifact_dir(config)
    out_dir = root / "osl"
    required = ("osl_gesd_qc.csv", "osl_gesd_qc.png", "osl_state_summary.csv",
                "osl_state_topographies.png", "osl_evoked_state_dynamics.png", "osl_summary.json")
    if not overwrite and all((out_dir / f).exists() for f in required):
        saved = read_json(out_dir / "osl_summary.json")
        if int(saved.get("n_states", 0)) == int(n_states):
            LOGGER.info("Skipping OSL analysis: reusing completed outputs in %s", out_dir)
            return saved
    x, y, groups, channels, times, meta = load_epochs(root)
    sfreq = float(meta["sfreq"])
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. OSL-ephys GESD Quality Control
    gesd_df = compute_gesd_qc(x, y, groups, channels, out_dir)

    # 2. Prepare per-subject continuous epoch streams (N_s * T, C) with sequence_length = T
    subjects = sorted(np.unique(groups).tolist())
    n_times = int(len(times))
    sessions, sub_labels = [], []
    for sub in subjects:
        m = groups == sub
        xs = np.asarray(x[m], dtype=np.float32) * 1e6  # (N_s, C, T) in µV
        # Transpose to (N_s, T, C) -> (N_s * T, C) so each sequence of length T is one clean epoch
        sessions.append(np.transpose(xs, (0, 2, 1)).reshape(-1, len(channels)))
        sub_labels.append(np.asarray(y[m], dtype=int))

    fit_res = _fit_osl_hmm(sessions, sfreq=sfreq, seq_len=n_times, n_states=n_states,
                           n_epochs=n_epochs, seed=int(config["seed"]))

    # Align per-subject gamma length in case sequence batching trimmed trailing samples
    p300_lo, p300_hi = config["features"]["p300_window"]
    p300_mask = (times >= p300_lo) & (times <= p300_hi)
    evoked_std_all, evoked_tgt_all = [], []
    for gamma_s, ys in zip(fit_res["gammas"], sub_labels):
        n_usable = len(gamma_s) // n_times
        ys_u = ys[:n_usable]
        g_ep = gamma_s[: n_usable * n_times].reshape(n_usable, n_times, n_states)  # (N_s, T, K)
        evoked_std_all.append(g_ep[ys_u == 0].mean(axis=0))  # (T, K)
        evoked_tgt_all.append(g_ep[ys_u == 1].mean(axis=0))  # (T, K)

    ev_std = np.stack(evoked_std_all, axis=0)  # (S, T, K)
    ev_tgt = np.stack(evoked_tgt_all, axis=0)  # (S, T, K)

    # Canonically order states by mean Target - Standard occupancy in the P300 window (descending)
    p300_delta_per_sub = (ev_tgt[:, p300_mask, :] - ev_std[:, p300_mask, :]).mean(axis=1)  # (S, K)
    order = np.argsort(p300_delta_per_sub.mean(axis=0))[::-1]

    ev_std = ev_std[:, :, order]
    ev_tgt = ev_tgt[:, :, order]
    p300_delta_per_sub = p300_delta_per_sub[:, order]
    means = fit_res["means"][order]
    covs = fit_res["covs"][order]
    trans = fit_res["trans"][np.ix_(order, order)]
    fo = fit_res["fo"][:, order]
    lt = fit_res["lifetimes_ms"][:, order]
    itv = fit_res["intervals_ms"][:, order]
    sr = fit_res["switching_hz"][:, order]

    # Paired Wilcoxon signed-rank tests (Target vs Standard P300-window state occupancy across subjects)
    raw_p = []
    for k in range(n_states):
        diff_k = p300_delta_per_sub[:, k]
        try:
            pv = float(stats.wilcoxon(diff_k, zero_method="wilcox", alternative="two-sided").pvalue)
        except ValueError:
            pv = float("nan")
        raw_p.append(pv)
    adj_p = holm(raw_p)

    state_rows = []
    ch_arr = [str(c) for c in channels]
    for k in range(n_states):
        power_diag = np.diag(covs[k])
        top_idx = np.argsort(np.abs(means[k]))[::-1][:4]
        p_tgt = float(ev_tgt[:, p300_mask, k].mean())
        p_std = float(ev_std[:, p300_mask, k].mean())
        state_rows.append({
            "state": k + 1,
            "fractional_occupancy_mean": float(fo[:, k].mean()),
            "fractional_occupancy_std": float(fo[:, k].std(ddof=1)) if len(fo) > 1 else 0.0,
            "mean_lifetime_ms": float(np.nanmean(lt[:, k])),
            "mean_interval_ms": float(np.nanmean(itv[:, k])),
            "switching_rate_hz": float(np.nanmean(sr[:, k])),
            "p300_standard_occ": p_std,
            "p300_target_occ": p_tgt,
            "p300_occ_diff": p_tgt - p_std,
            "wilcoxon_p": raw_p[k],
            "wilcoxon_p_holm": adj_p[k],
            "top_mean_channels": ";".join(ch_arr[i] for i in top_idx),
            "peak_power_channel": ch_arr[int(np.argmax(power_diag))],
        })
    state_df = pd.DataFrame(state_rows)
    state_df.to_csv(out_dir / "osl_state_summary.csv", index=False)
    np.save(out_dir / "osl_transition_matrix.npy", trans)

    # Figure 1: State spatial mean topographies, spatial power topographies, and transition matrix
    info = _make_mne_info(channels, sfreq)
    fig = plt.figure(figsize=(3.3 * n_states + 4.0, 6.2))
    gs = fig.add_gridspec(2, n_states + 1, width_ratios=[1.0] * n_states + [1.25])
    vlim_m = float(np.max(np.abs(means))) or 1.0
    powers = np.stack([np.diag(covs[k]) - np.mean(np.diag(covs[k])) for k in range(n_states)], axis=0)
    vlim_p = float(np.max(np.abs(powers))) or 1.0

    for k in range(n_states):
        ax_m = fig.add_subplot(gs[0, k])
        mne.viz.plot_topomap(means[k], info, axes=ax_m, show=False, vlim=(-vlim_m, vlim_m), cmap="RdBu_r", contours=4)
        ax_m.set_title(
            f"State {k+1} (FO={fo[:, k].mean()*100:.1f}%)\nΔP300={state_rows[k]['p300_occ_diff']:+.3f}",
            fontsize=9.5, fontweight="bold",
        )
        if k == 0:
            ax_m.set_ylabel("Mean activation\n(standardized)", fontsize=9, fontweight="bold")

        ax_p = fig.add_subplot(gs[1, k])
        mne.viz.plot_topomap(powers[k], info, axes=ax_p, show=False, vlim=(-vlim_p, vlim_p), cmap="RdBu_r", contours=4)
        ax_p.set_title(f"Lifetime: {state_rows[k]['mean_lifetime_ms']:.0f} ms", fontsize=8.5)
        if k == 0:
            ax_p.set_ylabel("Relative variance\n(diag Σ_k)", fontsize=9, fontweight="bold")

    ax_tr = fig.add_subplot(gs[:, n_states])
    im = ax_tr.imshow(trans, cmap="Blues", vmin=0.0, vmax=1.0)
    for i in range(n_states):
        for j in range(n_states):
            ax_tr.text(j, i, f"{trans[i, j]:.2f}", ha="center", va="center",
                       color="white" if trans[i, j] > 0.5 else "black", fontsize=8.5)
    labels_st = [f"S{k+1}" for k in range(n_states)]
    ax_tr.set_xticks(range(n_states), labels_st)
    ax_tr.set_yticks(range(n_states), labels_st)
    ax_tr.set(xlabel="To state", ylabel="From state", title="Markov Transition\nMatrix P(z_t | z_{t-1})")
    fig.colorbar(im, ax=ax_tr, fraction=0.046, pad=0.04)
    fig.suptitle(f"OSL-dynamics HMM Brain States (K={n_states}, n={len(subjects)} subjects, {fit_res['backend']})",
                 fontsize=11.5)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save_figure(fig, out_dir / "osl_state_topographies.png")

    # Figure 2: Stimulus-locked Evoked State Fractional Occupancy (Target vs Standard)
    fig, axes = plt.subplots(1, n_states, figsize=(3.9 * n_states, 3.9), sharey=True, squeeze=False)
    times_ms = times * 1000.0
    for k, ax in enumerate(axes[0]):
        for arr, label, color in ((ev_std[:, :, k], "Standard", COLORS[0]), (ev_tgt[:, :, k], "Target", COLORS[1])):
            mean_c, lo_c, hi_c = subject_confidence_interval(arr)
            ax.plot(times_ms, mean_c, color=color, lw=1.6, label=label)
            if len(subjects) > 1:
                ax.fill_between(times_ms, lo_c, hi_c, color=color, alpha=0.18, linewidth=0)
        ax.axvline(0, color="black", lw=0.7, ls="--")
        ax.axvspan(p300_lo * 1000, p300_hi * 1000, color="gray", alpha=0.13)
        p_txt = f"p_Holm={adj_p[k]:.2e}" if np.isfinite(adj_p[k]) else "p=n/a"
        ax.set_title(f"State {k+1}: ΔP300={state_rows[k]['p300_occ_diff']:+.3f}\n({p_txt})", fontsize=9.5)
        ax.set_xlabel("Time after stimulus (ms)")
        ax.set_xlim(times_ms[0], times_ms[-1])
        ax.grid(alpha=0.25)
        if k == 0:
            ax.set_ylabel("Posterior State Probability γ_t(k)")
            ax.legend(fontsize=8, loc="upper left")
    fig.suptitle(f"Stimulus-Locked Dynamic Brain-State Recruitment (N={len(subjects)} subjects, 95% CI)", fontsize=11.5)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    save_figure(fig, out_dir / "osl_evoked_state_dynamics.png")

    osl_ephys_ver = "unavailable"
    try:
        osl_ephys_ver = importlib.metadata.version("osl-ephys")
    except importlib.metadata.PackageNotFoundError:
        pass

    summary = {
        "backend": fit_res["backend"],
        "osl_ephys_version": osl_ephys_ver,
        "n_states": int(n_states),
        "n_subjects": int(len(subjects)),
        "n_trials": int(len(y)),
        "gesd_mean_outlier_rate": float(gesd_df["gesd_outlier_rate"].mean()),
        "states": state_rows,
    }
    write_json(out_dir / "osl_summary.json", summary)
    LOGGER.info("OSL analysis saved to %s (%s)", out_dir, fit_res["backend"])
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--artifacts", type=Path)
    parser.add_argument("--n-states", type=int, default=4)
    parser.add_argument("--n-epochs", type=int, default=12)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    setup_logging()
    config = load_config(args.config)
    if args.artifacts:
        config["paths"]["artifacts"] = str(args.artifacts)
    run(config, n_states=args.n_states, n_epochs=args.n_epochs, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
