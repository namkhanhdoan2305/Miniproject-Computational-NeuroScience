"""Quantitative Explainability (XAI) for trained Deep Learning waveform models (RQ3)."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from ..common import LOGGER, artifact_dir, load_epochs, read_json, write_json
from ..evaluation import classification_metrics
from ..mapping import compute_group_erps
from ..thresholding import slice_feature_window
from ..visualize import save_figure
from .models import DL_MODEL_SPECS, load_dl_model_module
from .training import _predict_probs, _require_torch, resolve_device


def _input_x_gradient(model, x_array: np.ndarray, batch_size: int, device) -> np.ndarray:
    """Compute |Input * d(logit)/d(Input)| attribution map of shape (N, C, T)."""
    torch, _, _, _, _ = _require_torch()
    model.eval()
    attrs = []
    for start in range(0, len(x_array), batch_size):
        xb = torch.from_numpy(x_array[start : start + batch_size]).to(device)
        xb.requires_grad_(True)
        logits = model(xb)
        logits.sum().backward()
        grad = xb.grad.detach()
        attr = (xb.detach() * grad).abs().cpu().numpy()
        attrs.append(attr)
    return np.concatenate(attrs, axis=0)


def _temporal_occlusion(model, x_array: np.ndarray, y_true: np.ndarray, times_ms: np.ndarray,
                        window_ms: float, step_ms: float, batch_size: int, device):
    """Zero-out sliding temporal windows and measure drop in ROC-AUC and Target probability."""
    base_probs = _predict_probs(model, x_array, batch_size, device)
    base_metrics = classification_metrics(y_true, (base_probs >= 0.5).astype(int), base_probs)
    base_tgt_prob = float(base_probs[y_true == 1].mean()) if (y_true == 1).any() else 0.0
    centers, delta_auc, delta_prob = [], [], []
    t_start = float(times_ms[0])
    t_end = float(times_ms[-1])
    cur = t_start
    while cur + window_ms <= t_end + 1e-6:
        mask = (times_ms >= cur) & (times_ms <= cur + window_ms)
        if mask.any():
            x_occ = x_array.copy()
            x_occ[:, :, mask] = 0.0
            occ_probs = _predict_probs(model, x_occ, batch_size, device)
            occ_metrics = classification_metrics(y_true, (occ_probs >= 0.5).astype(int), occ_probs)
            occ_tgt_prob = float(occ_probs[y_true == 1].mean()) if (y_true == 1).any() else 0.0
            centers.append(cur + window_ms / 2.0)
            delta_auc.append(base_metrics["roc_auc"] - occ_metrics["roc_auc"])
            delta_prob.append(base_tgt_prob - occ_tgt_prob)
        cur += step_ms
    return np.asarray(centers), np.asarray(delta_auc), np.asarray(delta_prob), base_metrics


def _faithfulness_test(model, x_array: np.ndarray, y_true: np.ndarray, attr_map: np.ndarray,
                       fractions=(0.1, 0.2), batch_size: int = 128, device=None, seed: int = 42):
    """Compare metric drop when masking top-K% attributed (C, T) cells vs random cells."""
    rng = np.random.default_rng(seed)
    base_probs = _predict_probs(model, x_array, batch_size, device)
    base_m = classification_metrics(y_true, (base_probs >= 0.5).astype(int), base_probs)
    flat_attr = attr_map.ravel()
    rows = []
    for frac in fractions:
        k = max(1, int(round(frac * flat_attr.size)))
        top_idx = np.argsort(flat_attr)[::-1][:k]
        mask_top = np.zeros(flat_attr.size, dtype=bool)
        mask_top[top_idx] = True
        mask_top = mask_top.reshape(attr_map.shape)

        x_top = x_array.copy()
        x_top[:, mask_top] = 0.0
        p_top = _predict_probs(model, x_top, batch_size, device)
        m_top = classification_metrics(y_true, (p_top >= 0.5).astype(int), p_top)

        # Average over 3 random masks of identical size
        rand_aucs, rand_aps, rand_f1s = [], [], []
        for _ in range(3):
            rand_idx = rng.choice(flat_attr.size, size=k, replace=False)
            mask_r = np.zeros(flat_attr.size, dtype=bool)
            mask_r[rand_idx] = True
            mask_r = mask_r.reshape(attr_map.shape)
            x_r = x_array.copy()
            x_r[:, mask_r] = 0.0
            p_r = _predict_probs(model, x_r, batch_size, device)
            m_r = classification_metrics(y_true, (p_r >= 0.5).astype(int), p_r)
            rand_aucs.append(m_r["roc_auc"])
            rand_aps.append(m_r["average_precision"])
            rand_f1s.append(m_r["f1"])

        rows.append({
            "masked_fraction": float(frac),
            "base_roc_auc": base_m["roc_auc"],
            "top_masked_roc_auc": m_top["roc_auc"],
            "random_masked_roc_auc": float(np.mean(rand_aucs)),
            "auc_drop_top": base_m["roc_auc"] - m_top["roc_auc"],
            "auc_drop_random": base_m["roc_auc"] - float(np.mean(rand_aucs)),
            "ap_drop_top": base_m["average_precision"] - m_top["average_precision"],
            "ap_drop_random": base_m["average_precision"] - float(np.mean(rand_aps)),
            "f1_drop_top": base_m["f1"] - m_top["f1"],
            "f1_drop_random": base_m["f1"] - float(np.mean(rand_f1s)),
        })
    return rows


def explain_dl_model(config, key: str = "eegnet", device: str | None = None):
    if key not in DL_MODEL_SPECS:
        raise KeyError(f"Unknown DL model '{key}'.")
    model_name, input_type, _ = DL_MODEL_SPECS[key]
    if input_type != "epochs":
        raise ValueError(f"Spatiotemporal XAI requires an epoch-based DL model; '{key}' uses '{input_type}'.")

    torch, _, _, _, _ = _require_torch()
    torch_device, _ = resolve_device(device or config["deep_learning"].get("device", "auto"))
    root = artifact_dir(config)
    model_dir = root / "dl" / key
    if not (model_dir / "metadata.json").exists():
        raise FileNotFoundError(f"Trained DL run not found at {model_dir}. Train {key} first.")

    x_raw, y, groups, channels, times, meta = load_epochs(root)
    x_win, win_times = slice_feature_window(x_raw, times, meta["sfreq"], config["features"]["window"])
    x_win = (x_win * 1e6).astype(np.float32)
    times_ms = win_times * 1000.0
    splits_manifest = read_json(model_dir / "cv_splits.json")
    module = load_dl_model_module(key)

    # Grand-average |Target - Standard| ERP on the exact same [0, 1]s window for quantitative alignment
    _, _, diff_full, _ = compute_group_erps(x_raw, y, groups)
    eps = 1e-9 / float(meta["sfreq"])
    win_mask = (times >= config["features"]["window"][0] - eps) & (times <= config["features"]["window"][1] + eps)
    erp_abs_diff = np.abs(diff_full[:, win_mask])  # (C, T_win)

    out_dir = model_dir / "xai"
    out_dir.mkdir(parents=True, exist_ok=True)
    batch_size = int(config["deep_learning"]["batch_size"]) * 2

    fold_attrs, fold_occ_auc, fold_occ_prob, fold_faith = [], [], [], []
    fold_attn_profiles = []
    spatial_weights_list = []
    occ_centers = None

    for fold_info in splits_manifest:
        fold = int(fold_info["fold"])
        ckpt_path = model_dir / "models" / f"{key}_fold{fold}.pt"
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model, _ = module.build(config, x_win.shape[1:])
        model.load_state_dict(ckpt["state_dict"])
        model = model.to(torch_device)
        model.eval()

        test_mask = np.isin(groups, fold_info["test_subjects"])
        mean = np.asarray(ckpt["norm_mean"], dtype=np.float32)
        std = np.asarray(ckpt["norm_std"], dtype=np.float32)
        x_test = ((x_win[test_mask] - mean) / std).astype(np.float32)
        y_test = y[test_mask].astype(int)

        # 1. Input x Gradient on held-out Target trials
        tgt_x = x_test[y_test == 1]
        attr_trials = _input_x_gradient(model, tgt_x, batch_size, torch_device)
        attr_fold = attr_trials.mean(axis=0)  # (C, T)
        fold_attrs.append(attr_fold)

        # 2. Temporal occlusion on all held-out trials in this fold
        centers, d_auc, d_prob, _ = _temporal_occlusion(
            model, x_test, y_test, times_ms, window_ms=50.0, step_ms=25.0,
            batch_size=batch_size, device=torch_device,
        )
        occ_centers = centers
        fold_occ_auc.append(d_auc)
        fold_occ_prob.append(d_prob)

        # 3. Faithfulness test on held-out fold
        fold_faith.extend(_faithfulness_test(
            model, x_test, y_test, attr_fold, fractions=(0.1, 0.2),
            batch_size=batch_size, device=torch_device, seed=int(config["seed"]) + fold,
        ))

        # 4. Spatial filters (if EEGNet / EEGNet_Attention)
        if hasattr(model, "get_spatial_weights"):
            spatial_weights_list.append(model.get_spatial_weights())

        # 5. Temporal attention weights (if EEGNet_Attention)
        if hasattr(model, "last_attention_weights"):
            with torch.no_grad():
                _ = model(torch.from_numpy(tgt_x[: min(len(tgt_x), 256)]).to(torch_device))
                if model.last_attention_weights is not None:
                    fold_attn_profiles.append(model.last_attention_weights.cpu().numpy().mean(axis=0))

    mean_attr = np.mean(fold_attrs, axis=0)  # (C, T)
    mean_occ_auc = np.mean(fold_occ_auc, axis=0)
    std_occ_auc = np.std(fold_occ_auc, axis=0, ddof=1) if len(fold_occ_auc) > 1 else np.zeros_like(mean_occ_auc)
    mean_occ_prob = np.mean(fold_occ_prob, axis=0)

    # Quantitative Neurophysiological Alignment (RQ3)
    a_flat = mean_attr.ravel()
    e_flat = erp_abs_diff.ravel()
    sp_r, sp_p = spearmanr(a_flat, e_flat)
    pe_r, pe_p = pearsonr(a_flat, e_flat)
    cosine_sim = float(np.dot(a_flat, e_flat) / (np.linalg.norm(a_flat) * np.linalg.norm(e_flat) + 1e-12))

    # P300 window concentration ratio (300-600 ms vs full 0-1000 ms)
    p300_lo, p300_hi = [v * 1000.0 for v in config["features"]["p300_window"]]
    p300_mask = (times_ms >= p300_lo) & (times_ms <= p300_hi)
    p300_attr_share = float(mean_attr[:, p300_mask].sum() / (mean_attr.sum() + 1e-12))
    p300_time_share = float(p300_mask.mean())

    faith_df = pd.DataFrame(fold_faith)
    faith_summary = faith_df.groupby("masked_fraction", as_index=False).mean()
    faith_summary.to_csv(out_dir / "xai_faithfulness.csv", index=False)

    np.save(out_dir / "attribution_map.npy", mean_attr.astype(np.float32))
    pd.DataFrame({
        "time_center_ms": occ_centers,
        "delta_roc_auc_mean": mean_occ_auc,
        "delta_roc_auc_std": std_occ_auc,
        "delta_target_prob_mean": mean_occ_prob,
    }).to_csv(out_dir / "temporal_occlusion.csv", index=False)

    # Plot 1: Spatiotemporal Attribution Map vs |Target - Standard| ERP
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharey=True)
    im0 = axes[0].imshow(
        mean_attr, aspect="auto", origin="lower", cmap="inferno",
        extent=[times_ms[0], times_ms[-1], -0.5, len(channels) - 0.5],
    )
    axes[0].axvspan(p300_lo, p300_hi, color="cyan", alpha=0.12)
    axes[0].set_yticks(np.arange(len(channels)))
    axes[0].set_yticklabels(channels, fontsize=8)
    axes[0].set(xlabel="Time (ms)", ylabel="EEG Channel", title=f"{model_name} | Input×Gradient Attribution")
    fig.colorbar(im0, ax=axes[0], pad=0.02)

    im1 = axes[1].imshow(
        erp_abs_diff, aspect="auto", origin="lower", cmap="viridis",
        extent=[times_ms[0], times_ms[-1], -0.5, len(channels) - 0.5],
    )
    axes[1].axvspan(p300_lo, p300_hi, color="white", alpha=0.14)
    axes[1].set(xlabel="Time (ms)", title=f"Grand-Average |Target − Standard| ERP (µV)\nSpearman r={sp_r:.3f}, Cosine={cosine_sim:.3f}")
    fig.colorbar(im1, ax=axes[1], pad=0.02)
    fig.suptitle(f"Neurophysiological Alignment: {model_name} (RQ3)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    save_figure(fig, out_dir / "xai_attribution_map.png")

    # Plot 2: Temporal Occlusion Profile + Attribution Temporal Profile
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.2), sharex=True)
    axes[0].plot(occ_centers, mean_occ_auc, color="#D55E00", linewidth=2, label="Δ ROC-AUC when occluded")
    axes[0].fill_between(occ_centers, mean_occ_auc - std_occ_auc, mean_occ_auc + std_occ_auc, color="#D55E00", alpha=0.2)
    axes[0].axvspan(p300_lo, p300_hi, color="gray", alpha=0.15, label="P300 window (300–600 ms)")
    axes[0].set(ylabel="ROC-AUC drop", title=f"{model_name} | 50 ms Sliding Temporal Occlusion (Outer Test Folds)")
    axes[0].legend(fontsize=8)

    attr_time = mean_attr.mean(axis=0)
    erp_time = erp_abs_diff.mean(axis=0)
    axes[1].plot(times_ms, attr_time / (attr_time.max() + 1e-12), color="#0072B2", linewidth=2, label="Normalized DL attribution")
    axes[1].plot(times_ms, erp_time / (erp_time.max() + 1e-12), color="#009E73", linestyle="--", linewidth=1.8, label="Normalized |Target − Standard| ERP")
    if fold_attn_profiles:
        attn_mean = np.mean(fold_attn_profiles, axis=0)
        attn_t = np.linspace(times_ms[0], times_ms[-1], len(attn_mean))
        axes[1].plot(attn_t, attn_mean / (attn_mean.max() + 1e-12), color="#CC79A7", linewidth=1.8, label="Normalized Temporal Attention")
    axes[1].axvspan(p300_lo, p300_hi, color="gray", alpha=0.15)
    axes[1].set(xlabel="Time relative to stimulus (ms)", ylabel="Normalized importance",
                title="Temporal Alignment with Grand-Average Evoked Response")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    save_figure(fig, out_dir / "xai_temporal_profile.png")

    # Plot 3: Faithfulness Bar Chart
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    pos = np.arange(len(faith_summary))
    width = 0.34
    ax.bar(pos - width / 2, faith_summary["auc_drop_top"], width, label="Mask Top-Attributed Cells", color="#D55E00")
    ax.bar(pos + width / 2, faith_summary["auc_drop_random"], width, label="Mask Random Cells (Control)", color="#999999")
    ax.set(xticks=pos, xticklabels=[f"Top {int(f*100)}%" for f in faith_summary["masked_fraction"]],
           ylabel="ROC-AUC Drop (higher = more faithful)",
           title=f"{model_name} | Quantitative Faithfulness Test")
    ax.legend()
    fig.tight_layout()
    save_figure(fig, out_dir / "xai_faithfulness.png")

    # Plot 4: Top Spatial Filters Topomaps (for EEGNet / EEGNet_Attention)
    if spatial_weights_list:
        w_fold1 = spatial_weights_list[0]  # (F1*D, C)
        n_show = min(8, len(w_fold1))
        info = mne.create_info(ch_names=list(channels), sfreq=float(meta["sfreq"]), ch_types="eeg")
        info.set_montage(mne.channels.make_standard_montage("standard_1005"), match_case=False, on_missing="warn")
        fig, axes = plt.subplots(2, 4, figsize=(11, 5.2))
        for idx, ax in enumerate(axes.ravel()):
            if idx < n_show:
                w = w_fold1[idx]
                vlim = float(np.abs(w).max()) or 1.0
                mne.viz.plot_topomap(w, info, axes=ax, show=False, vlim=(-vlim, vlim), cmap="RdBu_r", contours=3)
                ax.set_title(f"Spatial Filter #{idx + 1}", fontsize=9)
            else:
                ax.axis("off")
        fig.suptitle(f"{model_name} | Learned Depthwise Spatial Filters (Fold 1)", fontsize=12)
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        save_figure(fig, out_dir / "xai_spatial_filters.png")

    top_channels_idx = np.argsort(mean_attr.mean(axis=1))[::-1][:8]
    summary = {
        "model": model_name,
        "key": key,
        "neurophysiological_alignment": {
            "spearman_r": float(sp_r), "spearman_p": float(sp_p),
            "pearson_r": float(pe_r), "pearson_p": float(pe_p),
            "cosine_similarity": cosine_sim,
            "p300_window_attribution_share": p300_attr_share,
            "p300_window_time_share": p300_time_share,
            "p300_enrichment_ratio": float(p300_attr_share / max(p300_time_share, 1e-6)),
        },
        "top_attributed_channels": [str(channels[i]) for i in top_channels_idx],
        "peak_occlusion_time_ms": float(occ_centers[int(np.argmax(mean_occ_auc))]),
        "peak_occlusion_auc_drop": float(np.max(mean_occ_auc)),
        "faithfulness": faith_summary.to_dict(orient="records"),
    }
    write_json(out_dir / "xai_summary.json", summary)
    LOGGER.info(
        "XAI complete for %s | Spearman r=%.3f | Cosine=%.3f | P300 enrichment=%.2fx | Peak occlusion=%.0f ms",
        model_name, sp_r, cosine_sim, summary["neurophysiological_alignment"]["p300_enrichment_ratio"],
        summary["peak_occlusion_time_ms"],
    )
    return summary
