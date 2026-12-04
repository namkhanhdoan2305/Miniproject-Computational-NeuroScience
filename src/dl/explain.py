"""Quantitative explainability (XAI) for trained epoch-based DL models (RQ3).

Per outer fold the saved fold model is explained on its own outer-test trials with Integrated
Gradients (Target trials), 50 ms sliding temporal occlusion and a top-k vs random masking
faithfulness test; fold results are averaged and compared to the |Target - Standard| ERP map.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..common import LOGGER, artifact_dir, read_json, write_json
from ..evaluation import classification_metrics
from ..mapping import compute_group_erps
from ..visualize import save_figure
from ..xai_metrics import alignment_metrics, json_safe, top_channels
from .estimator import TorchEstimator, _predict_probs, _require_torch, resolve_device


def integrated_gradients(model, x: np.ndarray, steps: int = 32, batch_size: int = 64, device="cpu") -> np.ndarray:
    """Integrated Gradients of the Target logit w.r.t. the (already normalised) input, zero baseline.

    Uses the midpoint Riemann rule over `steps` interpolation points; returns signed attributions
    with the same shape as x.
    """
    torch, _, _, _, _ = _require_torch()
    model = model.to(device)
    model.eval()
    x = np.asarray(x, dtype=np.float32)
    alphas = (np.arange(steps, dtype=np.float64) + 0.5) / steps
    out = np.empty_like(x)
    for start in range(0, len(x), batch_size):
        xb = torch.from_numpy(x[start : start + batch_size]).to(device)
        grad_sum = torch.zeros_like(xb)
        for alpha in alphas:
            xi = (float(alpha) * xb).requires_grad_(True)
            (grad,) = torch.autograd.grad(model(xi).sum(), xi)
            grad_sum += grad
        out[start : start + batch_size] = (xb * grad_sum / steps).detach().cpu().numpy()
    return out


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




def explain_dl_folds(folds, times_s: np.ndarray, channels, reference: np.ndarray, out_dir: Path,
                     model_name: str, p300=(0.3, 0.6), seed: int = 42, batch_size: int = 128,
                     device="cpu", ig_steps: int = 32) -> dict:
    """Explain fold models on their outer-test trials and write maps, curves and figures to out_dir.

    `folds` yields (fold, model, x_test_normalised, y_test). Returns a summary with keys
    integrated_gradients, occlusion, faithfulness, top_channels and alignment (of the IG map).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    times_ms = np.asarray(times_s, dtype=np.float64) * 1000.0
    fold_attrs, fold_occ_auc, fold_occ_prob, fold_faith = [], [], [], []
    occ_centers = None
    for fold, model, x_test, y_test in folds:
        model.eval()
        y_test = np.asarray(y_test).astype(int)
        # 1. Integrated Gradients on held-out Target trials -> mean |IG| map (C, T)
        tgt_x = x_test[y_test == 1] if (y_test == 1).any() else x_test
        attr_fold = np.abs(integrated_gradients(model, tgt_x, steps=ig_steps, batch_size=batch_size,
                                                device=device)).mean(axis=0)
        fold_attrs.append(attr_fold)
        # 2. Temporal occlusion on all held-out trials in this fold
        centers, d_auc, d_prob, _ = _temporal_occlusion(
            model, x_test, y_test, times_ms, window_ms=50.0, step_ms=25.0,
            batch_size=batch_size, device=device,
        )
        occ_centers = centers
        fold_occ_auc.append(d_auc)
        fold_occ_prob.append(d_prob)
        # 3. Faithfulness test on held-out fold
        fold_faith.extend(_faithfulness_test(
            model, x_test, y_test, attr_fold, fractions=(0.1, 0.2),
            batch_size=batch_size, device=device, seed=int(seed) + int(fold),
        ))
    if not fold_attrs:
        raise ValueError("No folds to explain.")

    mean_attr = np.mean(fold_attrs, axis=0)  # (C, T)
    mean_occ_auc = np.mean(fold_occ_auc, axis=0)
    std_occ_auc = np.std(fold_occ_auc, axis=0, ddof=1) if len(fold_occ_auc) > 1 else np.zeros_like(mean_occ_auc)
    mean_occ_prob = np.mean(fold_occ_prob, axis=0)
    reference = np.abs(reference)
    alignment = alignment_metrics(mean_attr, reference, times_s, p300)
    channels_top = top_channels(mean_attr, channels)

    faith_summary = pd.DataFrame(fold_faith).groupby("masked_fraction", as_index=False).mean()
    faith_summary.to_csv(out_dir / "xai_faithfulness.csv", index=False)
    np.save(out_dir / "attribution_map.npy", mean_attr.astype(np.float32))
    pd.DataFrame({
        "time_center_ms": occ_centers,
        "delta_roc_auc_mean": mean_occ_auc,
        "delta_roc_auc_std": std_occ_auc,
        "delta_target_prob_mean": mean_occ_prob,
    }).to_csv(out_dir / "temporal_occlusion.csv", index=False)

    p300_lo, p300_hi = p300[0] * 1000.0, p300[1] * 1000.0
    # Figure 1: IG attribution map vs |Target - Standard| ERP
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharey=True)
    extent = [times_ms[0], times_ms[-1], -0.5, len(channels) - 0.5]
    im0 = axes[0].imshow(mean_attr, aspect="auto", origin="lower", cmap="inferno", extent=extent)
    axes[0].axvspan(p300_lo, p300_hi, color="cyan", alpha=0.12)
    axes[0].set_yticks(np.arange(len(channels)))
    axes[0].set_yticklabels(channels, fontsize=8)
    axes[0].set(xlabel="Time (ms)", ylabel="EEG Channel", title=f"{model_name} | Integrated Gradients |attr|")
    fig.colorbar(im0, ax=axes[0], pad=0.02)
    im1 = axes[1].imshow(reference, aspect="auto", origin="lower", cmap="viridis", extent=extent)
    axes[1].axvspan(p300_lo, p300_hi, color="white", alpha=0.14)
    axes[1].set(xlabel="Time (ms)", title="Grand-Average |Target − Standard| ERP (µV)\n"
                f"Spearman r={alignment['spearman_r']:.3f}, Cosine={alignment['cosine']:.3f}")
    fig.colorbar(im1, ax=axes[1], pad=0.02)
    fig.suptitle(f"Neurophysiological Alignment: {model_name} (RQ3)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    save_figure(fig, out_dir / "xai_attribution_map.png")

    # Figure 2: temporal occlusion curve + temporal profiles of attribution and ERP
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.2), sharex=True)
    axes[0].plot(occ_centers, mean_occ_auc, color="#D55E00", linewidth=2, label="Δ ROC-AUC when occluded")
    axes[0].fill_between(occ_centers, mean_occ_auc - std_occ_auc, mean_occ_auc + std_occ_auc,
                         color="#D55E00", alpha=0.2)
    axes[0].axvspan(p300_lo, p300_hi, color="gray", alpha=0.15, label="P300 window")
    axes[0].set(ylabel="ROC-AUC drop", title=f"{model_name} | 50 ms Sliding Temporal Occlusion (Outer Test Folds)")
    axes[0].legend(fontsize=8)
    attr_time = mean_attr.mean(axis=0)
    erp_time = reference.mean(axis=0)
    axes[1].plot(times_ms, attr_time / (attr_time.max() + 1e-12), color="#0072B2", linewidth=2,
                 label="Normalized IG attribution")
    axes[1].plot(times_ms, erp_time / (erp_time.max() + 1e-12), color="#009E73", linestyle="--", linewidth=1.8,
                 label="Normalized |Target − Standard| ERP")
    axes[1].axvspan(p300_lo, p300_hi, color="gray", alpha=0.15)
    axes[1].set(xlabel="Time relative to stimulus (ms)", ylabel="Normalized importance",
                title="Temporal Alignment with Grand-Average Evoked Response")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    save_figure(fig, out_dir / "xai_occlusion.png")

    # Figure 3: faithfulness bars
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    pos = np.arange(len(faith_summary))
    width = 0.34
    ax.bar(pos - width / 2, faith_summary["auc_drop_top"], width, label="Mask Top-Attributed Cells", color="#D55E00")
    ax.bar(pos + width / 2, faith_summary["auc_drop_random"], width, label="Mask Random Cells (Control)",
           color="#999999")
    ax.set(xticks=pos, xticklabels=[f"Top {int(f * 100)}%" for f in faith_summary["masked_fraction"]],
           ylabel="ROC-AUC Drop (higher = more faithful)", title=f"{model_name} | Quantitative Faithfulness Test")
    ax.legend()
    fig.tight_layout()
    save_figure(fig, out_dir / "xai_faithfulness.png")

    peak_t = int(np.argmax(mean_attr.sum(axis=0)))
    summary = {
        "integrated_gradients": {
            "steps": int(ig_steps),
            "baseline": "zero (normalised input)",
            "top_channels": channels_top,
            "peak_time_ms": float(times_ms[peak_t]),
            "alignment": alignment,
        },
        "occlusion": {
            "window_ms": 50.0,
            "step_ms": 25.0,
            "time_center_ms": [float(v) for v in occ_centers],
            "delta_roc_auc_mean": [float(v) for v in mean_occ_auc],
            "peak_time_ms": float(occ_centers[int(np.argmax(mean_occ_auc))]),
            "peak_auc_drop": float(np.max(mean_occ_auc)),
        },
        "faithfulness": faith_summary.to_dict(orient="records"),
        "top_channels": channels_top,
        "alignment": alignment,
    }
    LOGGER.info("XAI %s | Spearman r=%.3f | Cosine=%.3f | P300 enrichment=%.2fx | Peak occlusion=%.0f ms",
                model_name, alignment["spearman_r"], alignment["cosine"], alignment["p300_enrichment"],
                summary["occlusion"]["peak_time_ms"])
    return summary


def explain_dl_run(config: dict, run_dir: Path, run_info: dict, ds, splits, device="auto") -> dict:
    """Explain a finished epoch-based DL run from its saved fold models (models/fold{k}.pt)."""
    from ..data import build_input

    run_dir = Path(run_dir)
    x = build_input(ds, "epochs", run_info.get("align"))
    y = np.asarray(ds.y).astype(int)
    groups = np.asarray(ds.groups)
    # Grand-average |Target - Standard| ERP of the same (optionally aligned) input; x is in µV.
    _, _, diff, _ = compute_group_erps(x.astype(np.float64) * 1e-6, y, groups)
    batch_size = int(config["deep_learning"]["batch_size"]) * 2
    torch_device, _ = resolve_device(device)

    def folds():
        for k, (_, test) in enumerate(splits, start=1):
            path = run_dir / "models" / f"fold{k}.pt"
            if not path.exists():
                raise FileNotFoundError(f"Missing fold model {path}.")
            est = TorchEstimator.load(path, config, device)
            yield k, est.model_, est._normalize(x[test]), y[test]

    return explain_dl_folds(
        folds(), ds.times, ds.channels, diff, run_dir / "xai", run_info.get("model_name", run_info["model"]),
        p300=tuple(config["features"]["p300_window"]), seed=int(config["seed"]), batch_size=batch_size,
        device=torch_device,
    )


def explain_dl_model(config, key: str = "eegnet", device: str | None = None):
    """Legacy wrapper for the pre-refactor artifacts/dl/<key>/ layout (old CLI and its test only)."""
    from ..data import load_dataset
    from .models import DL_MODEL_SPECS, load_dl_model_module

    if key not in DL_MODEL_SPECS:
        raise KeyError(f"Unknown DL model '{key}'.")
    model_name, input_type, _ = DL_MODEL_SPECS[key]
    if input_type != "epochs":
        raise ValueError(f"Spatiotemporal XAI requires an epoch-based DL model; '{key}' uses '{input_type}'.")
    torch, _, _, _, _ = _require_torch()
    torch_device, _ = resolve_device(device or config["deep_learning"].get("device", "auto"))
    model_dir = artifact_dir(config) / "dl" / key
    if not (model_dir / "metadata.json").exists():
        raise FileNotFoundError(f"Trained DL run not found at {model_dir}. Train {key} first.")
    ds = load_dataset(config)
    x = np.asarray(ds.epochs, dtype=np.float32)
    y = np.asarray(ds.y).astype(int)
    _, _, diff, _ = compute_group_erps(x.astype(np.float64) * 1e-6, y, ds.groups)
    module = load_dl_model_module(key)

    def folds():
        for fold_info in read_json(model_dir / "cv_splits.json"):
            fold = int(fold_info["fold"])
            ckpt = torch.load(model_dir / "models" / f"{key}_fold{fold}.pt", map_location="cpu", weights_only=False)
            model, _ = module.build(config, x.shape[1:])
            model.load_state_dict(ckpt["state_dict"])
            test = np.isin(ds.groups, fold_info["test_subjects"])
            mean = np.asarray(ckpt["norm_mean"], dtype=np.float32)
            std = np.asarray(ckpt["norm_std"], dtype=np.float32)
            yield fold, model.to(torch_device), ((x[test] - mean) / std).astype(np.float32), y[test]

    summary = explain_dl_folds(
        folds(), ds.times, ds.channels, diff, model_dir / "xai", model_name,
        p300=tuple(config["features"]["p300_window"]), seed=int(config["seed"]),
        batch_size=int(config["deep_learning"]["batch_size"]) * 2, device=torch_device,
    )
    summary = {"model": model_name, "key": key, "neurophysiological_alignment": summary["alignment"], **summary}
    write_json(model_dir / "xai" / "xai_summary.json", json_safe(summary))
    return summary
