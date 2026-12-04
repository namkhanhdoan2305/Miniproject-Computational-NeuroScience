"""Shared fair subject-wise CV training engine for Deep Learning models (PyTorch)."""
from __future__ import annotations

import copy
from pathlib import Path
import random
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix

from ..common import (LOGGER, artifact_dir, fingerprint, load_epochs,
                      package_versions, read_json, write_json)
from ..evaluation import METRICS, classification_metrics, group_splits
from ..features import load_features
from ..model_plots import export_model_figures
from ..thresholding import slice_feature_window, split_inner_subjects, tune_threshold
from ..training import file_hash
from ..visualize import save_figure
from .models import DL_MODEL_SPECS, load_dl_model_module

DL_PROTOCOL_VERSION = 1


def _require_torch():
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from torch.utils.data import DataLoader, TensorDataset
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required for Deep Learning training. Install it with: "
            "pip install -r requirements-dl.txt (or run on Colab/Kaggle GPU)."
        ) from exc
    return torch, nn, F, DataLoader, TensorDataset


def resolve_device(requested: str = "auto"):
    torch, _, _, _, _ = _require_torch()
    req = str(requested).lower()
    if req == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda"), f"cuda:{torch.cuda.get_device_name(0)}"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps"), "mps:apple_silicon"
        return torch.device("cpu"), "cpu:torch"
    if req in {"cuda", "gpu"}:
        if not torch.cuda.is_available():
            raise RuntimeError("Requested GPU/CUDA device, but torch.cuda.is_available() is False.")
        return torch.device("cuda"), f"cuda:{torch.cuda.get_device_name(0)}"
    if req == "mps":
        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            raise RuntimeError("Requested MPS device, but MPS is not available.")
        return torch.device("mps"), "mps:apple_silicon"
    if req == "cpu":
        return torch.device("cpu"), "cpu:torch"
    raise ValueError(f"Unsupported device '{requested}'. Choose auto, cpu, cuda/gpu, or mps.")


def seed_everything(seed: int):
    torch, _, _, _, _ = _require_torch()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _compute_norm_stats(x_train: np.ndarray, input_type: str):
    if input_type == "epochs":
        # Per-channel mean/std computed strictly on training trials
        mean = x_train.mean(axis=(0, 2), keepdims=True).astype(np.float32)
        std = x_train.std(axis=(0, 2), keepdims=True).astype(np.float32)
    else:
        mean = x_train.mean(axis=0, keepdims=True).astype(np.float32)
        std = x_train.std(axis=0, keepdims=True).astype(np.float32)
    std = np.where(std < 1e-8, 1.0, std).astype(np.float32)
    return mean, std


def _make_loss_fn(loss_name: str, pos_weight_val: float, focal_gamma: float, device):
    torch, nn, F, _, _ = _require_torch()
    pw = torch.tensor([pos_weight_val], dtype=torch.float32, device=device)
    if loss_name == "weighted_bce":
        return nn.BCEWithLogitsLoss(pos_weight=pw)
    if loss_name == "focal":
        gamma = float(focal_gamma)
        def focal_loss(logits, targets):
            bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
            probs = torch.sigmoid(logits)
            pt = torch.where(targets == 1, probs, 1.0 - probs)
            alpha = torch.where(targets == 1, pw, torch.ones_like(pw))
            return (alpha * ((1.0 - pt) ** gamma) * bce).mean()
        return focal_loss
    raise ValueError(f"Unsupported deep_learning.loss: {loss_name}")


def _predict_probs(model, x_array: np.ndarray, batch_size: int, device) -> np.ndarray:
    torch, _, _, DataLoader, TensorDataset = _require_torch()
    model.eval()
    loader = DataLoader(TensorDataset(torch.from_numpy(x_array)), batch_size=batch_size, shuffle=False)
    outputs = []
    with torch.no_grad():
        for (xb,) in loader:
            logits = model(xb.to(device))
            outputs.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(outputs, axis=0).astype(np.float64)


def _plot_training_curves(history_df: pd.DataFrame, output_path: Path, model_name: str):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for fold, grp in history_df.groupby("fold"):
        axes[0].plot(grp["epoch"], grp["train_loss"], alpha=0.35, color="#0072B2")
        axes[0].plot(grp["epoch"], grp["val_loss"], alpha=0.65, color="#D55E00")
        axes[1].plot(grp["epoch"], grp["val_ap"], alpha=0.65, label=f"Fold {fold}")
    axes[0].plot([], [], color="#0072B2", label="Inner train loss")
    axes[0].plot([], [], color="#D55E00", label="Inner val loss")
    axes[0].set(xlabel="Epoch", ylabel="Loss", title=f"{model_name} | Train vs Inner-Val Loss")
    axes[0].legend(fontsize=8)
    axes[1].set(xlabel="Epoch", ylabel="Inner-Val Average Precision", ylim=(0, 1.05),
                title=f"{model_name} | Early-Stopping Monitor (Inner Val AP)")
    axes[1].legend(fontsize=8, ncol=2)
    fig.tight_layout()
    save_figure(fig, output_path)


def _dl_context(config, key: str):
    root = artifact_dir(config)
    model_name, input_type, _ = DL_MODEL_SPECS[key]
    x_raw, y, groups, channels, times, epoch_meta = load_epochs(root)
    if input_type == "features":
        x, y_f, groups_f, names, feat_info = load_features(root)
        if not (np.array_equal(y, y_f) and np.array_equal(groups, groups_f)):
            raise ValueError("features.npy labels/groups do not match X.npy.")
        data_signature = feat_info["signature"]
        window_times = None
        x = np.asarray(x, dtype=np.float32)
    else:
        # Fair comparison: exact same [0.0, 1.0]s window as handcrafted ML features
        x, window_times = slice_feature_window(x_raw, times, epoch_meta["sfreq"], config["features"]["window"])
        x = (x * 1e6).astype(np.float32)  # µV scale for numerical stability
        data_signature = epoch_meta.get("dataset_id") or epoch_meta.get("preprocessing_signature") or "unknown"
        names = channels

    splits = group_splits(x, y, groups, config["training"]["cv_folds"])
    manifest = [{"fold": i, "train_subjects": sorted(np.unique(groups[a]).tolist()),
                 "test_subjects": sorted(np.unique(groups[b]).tolist())}
                for i, (a, b) in enumerate(splits, 1)]
    protocol = {
        "version": DL_PROTOCOL_VERSION,
        "key": key,
        "input_type": input_type,
        "data_signature": data_signature,
        "window": config["features"]["window"],
        "cv_folds": config["training"]["cv_folds"],
        "deep_learning": config["deep_learning"],
        "seed": config["seed"],
        "splits": manifest,
    }
    return root, model_name, input_type, x, y, groups, channels, window_times, epoch_meta, splits, manifest, fingerprint(protocol)


def validate_dl_completed(directory: Path, protocol_signature: str | None = None):
    marker = directory / "metadata.json"
    if not marker.exists():
        raise ValueError(f"Incomplete/missing DL run: {directory}. Train it first.")
    metadata = read_json(marker)
    if protocol_signature is not None and metadata.get("protocol_signature") != protocol_signature:
        raise ValueError(f"Stale/incompatible DL run: {directory}. Rerun with --overwrite.")
    for name, expected in metadata.get("files", {}).items():
        path = directory / name
        if not path.is_file() or file_hash(path) != expected:
            raise ValueError(f"Missing/changed DL result: {path}; rerun with --overwrite.")
    return metadata


def train_dl_one(config, key: str, device: str | None = None, resume: bool = False, overwrite: bool = False):
    if resume and overwrite:
        raise ValueError("Choose --resume or --overwrite, not both.")
    torch, _, _, DataLoader, TensorDataset = _require_torch()
    dl_cfg = config["deep_learning"]
    req_device = device or dl_cfg.get("device", "auto")
    torch_device, backend_label = resolve_device(req_device)
    root, model_name, input_type, x, y, groups, channels, window_times, epoch_meta, splits, manifest, signature = _dl_context(config, key)

    directory = root / "dl" / key
    marker = directory / "metadata.json"
    if directory.exists() and any(directory.iterdir()) and not overwrite:
        if not resume:
            raise FileExistsError(f"{directory} exists; use --resume or --overwrite.")
        validate_dl_completed(directory, signature)
        LOGGER.info("Reusing completed DL model %s", key)
        return pd.read_csv(directory / "metrics.csv")

    directory.mkdir(parents=True, exist_ok=True)
    marker.unlink(missing_ok=True)
    models_dir = directory / "models"
    models_dir.mkdir(exist_ok=True)

    module = load_dl_model_module(key)
    batch_size = int(dl_cfg["batch_size"])
    max_epochs = int(dl_cfg["max_epochs"])
    patience = int(dl_cfg["patience"])
    lr = float(dl_cfg["learning_rate"])
    weight_decay = float(dl_cfg["weight_decay"])
    val_fraction = float(dl_cfg["val_fraction"])
    loss_name = str(dl_cfg["loss"])
    focal_gamma = float(dl_cfg["focal_gamma"])

    fold_rows, subject_rows, history_rows = [], [], []
    predictions = np.full(len(y), -1, dtype=np.int8)
    predictions_tuned = np.full(len(y), -1, dtype=np.int8)
    scores = np.full(len(y), np.nan, dtype=np.float64)
    fold_ids = np.zeros(len(y), dtype=int)
    tuned_thresholds = []
    n_params = 0
    started = time.perf_counter()

    for fold, (train_idx, test_idx) in enumerate(splits, 1):
        seed_everything(int(config["seed"]) + fold)
        in_tr_rel, in_val_rel, val_subjects = split_inner_subjects(
            groups[train_idx], y[train_idx], val_fraction=val_fraction, seed=int(config["seed"]) + fold
        )
        in_tr = train_idx[in_tr_rel]
        in_val = train_idx[in_val_rel]

        # Fit normalization strictly on inner training split (zero leakage to inner val or outer test)
        mean, std = _compute_norm_stats(x[in_tr], input_type)
        x_in_tr = ((x[in_tr] - mean) / std).astype(np.float32)
        x_in_val = ((x[in_val] - mean) / std).astype(np.float32)
        x_test = ((x[test_idx] - mean) / std).astype(np.float32)

        y_in_tr = y[in_tr].astype(np.float32)
        y_in_val = y[in_val].astype(np.int64)

        n_pos = max(int((y_in_tr == 1).sum()), 1)
        n_neg = max(int((y_in_tr == 0).sum()), 1)
        pos_weight_val = float(n_neg / n_pos)

        model, arch_kwargs = module.build(config, x.shape[1:])
        model = model.to(torch_device)
        n_params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))

        loss_fn = _make_loss_fn(loss_name, pos_weight_val, focal_gamma, torch_device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=max(2, patience // 3))

        train_loader = DataLoader(
            TensorDataset(torch.from_numpy(x_in_tr), torch.from_numpy(y_in_tr)),
            batch_size=batch_size,
            shuffle=True,
            drop_last=len(x_in_tr) > batch_size,
        )

        LOGGER.info(
            "%s | fold %d/%d | device=%s | params=%d | inner_train=%d inner_val=%d outer_test=%d",
            model_name, fold, len(splits), backend_label, n_params, len(in_tr), len(in_val), len(test_idx),
        )
        tick = time.perf_counter()
        best_val_ap = -1.0
        best_state = copy.deepcopy(model.state_dict())
        best_epoch = 1
        stale_epochs = 0

        for epoch in range(1, max_epochs + 1):
            model.train()
            running_loss, seen = 0.0, 0
            for xb, yb in train_loader:
                xb = xb.to(torch_device)
                yb = yb.to(torch_device)
                optimizer.zero_grad(set_to_none=True)
                logits = model(xb)
                loss = loss_fn(logits, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                optimizer.step()
                running_loss += float(loss.item()) * len(yb)
                seen += len(yb)
            train_loss = running_loss / max(seen, 1)

            # Evaluate on inner validation subjects
            model.eval()
            val_probs = _predict_probs(model, x_in_val, batch_size=batch_size * 2, device=torch_device)
            with torch.no_grad():
                val_logits = []
                for start in range(0, len(x_in_val), batch_size * 2):
                    xb = torch.from_numpy(x_in_val[start : start + batch_size * 2]).to(torch_device)
                    val_logits.append(model(xb))
                val_logits_t = torch.cat(val_logits, dim=0)
                val_loss = float(loss_fn(val_logits_t, torch.from_numpy(y_in_val.astype(np.float32)).to(torch_device)).item())
            val_ap = float(average_precision_score(y_in_val, val_probs))
            scheduler.step(val_ap)
            history_rows.append({
                "fold": fold, "epoch": epoch, "train_loss": train_loss,
                "val_loss": val_loss, "val_ap": val_ap,
                "lr": float(optimizer.param_groups[0]["lr"]),
            })
            if val_ap > best_val_ap + 1e-5:
                best_val_ap = val_ap
                best_state = copy.deepcopy(model.state_dict())
                best_epoch = epoch
                stale_epochs = 0
            else:
                stale_epochs += 1
                if stale_epochs >= patience:
                    break

        fit_seconds = time.perf_counter() - tick
        model.load_state_dict(best_state)

        # Fair threshold tuning strictly on inner validation probabilities
        tuned_t = 0.5
        if dl_cfg.get("tune_threshold", True):
            best_val_probs = _predict_probs(model, x_in_val, batch_size=batch_size * 2, device=torch_device)
            tuned_t, _ = tune_threshold(y_in_val, best_val_probs, metric="f1")
        tuned_thresholds.append(tuned_t)

        # Predict once on held-out outer test subjects
        tick = time.perf_counter()
        test_probs = _predict_probs(model, x_test, batch_size=batch_size * 2, device=torch_device)
        predict_seconds = time.perf_counter() - tick
        if not np.isfinite(test_probs).all():
            raise RuntimeError(f"Non-finite test probabilities in {model_name} fold {fold}.")

        pred_default = (test_probs >= 0.5).astype(np.int8)
        pred_tuned = (test_probs >= tuned_t).astype(np.int8)
        predictions[test_idx] = pred_default
        predictions_tuned[test_idx] = pred_tuned
        scores[test_idx] = test_probs
        fold_ids[test_idx] = fold

        m_default = classification_metrics(y[test_idx], pred_default, test_probs)
        m_tuned = classification_metrics(y[test_idx], pred_tuned, test_probs)
        fold_rows.append({
            "model": model_name, "family": "DL", "fold": fold, "n_test": len(test_idx),
            "target_prevalence": float(np.mean(y[test_idx])), "backend": backend_label,
            "best_epoch": best_epoch, "best_inner_val_ap": best_val_ap,
            "val_subjects": ",".join(val_subjects),
            "fit_seconds": fit_seconds, "predict_seconds": predict_seconds,
            "tuned_threshold": tuned_t,
            **m_default,
            "f1_tuned": m_tuned["f1"],
            "precision_tuned": m_tuned["precision"],
            "recall_tuned": m_tuned["recall"],
            "balanced_accuracy_tuned": m_tuned["balanced_accuracy"],
        })
        for subject in np.unique(groups[test_idx]):
            mask = groups[test_idx] == subject
            subject_rows.append({
                "model": model_name, "family": "DL", "fold": fold, "subject": str(subject),
                "n_trials": int(mask.sum()), "n_target": int(y[test_idx][mask].sum()),
                **classification_metrics(y[test_idx][mask], pred_default[mask], test_probs[mask]),
                "f1_tuned": float(classification_metrics(y[test_idx][mask], pred_tuned[mask], test_probs[mask])["f1"]),
            })

        torch.save({
            "key": key,
            "model_name": model_name,
            "input_type": input_type,
            "fold": fold,
            "state_dict": {k: v.cpu() for k, v in best_state.items()},
            "arch_kwargs": arch_kwargs,
            "norm_mean": mean,
            "norm_std": std,
            "tuned_threshold": tuned_t,
            "channels": channels.tolist(),
            "window_times": window_times.tolist() if window_times is not None else None,
            "best_epoch": best_epoch,
            "n_params": n_params,
        }, models_dir / f"{key}_fold{fold}.pt")

    folds = pd.DataFrame(fold_rows)
    subjects = pd.DataFrame(subject_rows)
    history = pd.DataFrame(history_rows)
    oof = pd.DataFrame({
        "model": model_name, "family": "DL", "trial_index": np.arange(len(y)),
        "subject": groups.astype(str), "fold": fold_ids,
        "y_true": y.astype(int), "y_pred": predictions.astype(int),
        "y_pred_tuned": predictions_tuned.astype(int), "score": scores,
    })

    row = {
        "model": model_name, "family": "DL", "key": key, "input_type": input_type,
        "backend": backend_label, "n_folds": len(splits),
        "n_trials": len(y), "n_subjects": int(len(np.unique(groups))),
        "n_params": n_params,
        "fit_seconds_mean": float(folds["fit_seconds"].mean()),
        "fit_seconds_std": float(folds["fit_seconds"].std(ddof=1)),
        "tuned_threshold_mean": float(np.mean(tuned_thresholds)),
    }
    for metric in METRICS:
        row[f"{metric}_mean"] = float(folds[metric].mean())
        row[f"{metric}_std"] = float(folds[metric].std(ddof=1))
    for extra in ("f1_tuned", "precision_tuned", "recall_tuned", "balanced_accuracy_tuned"):
        row[f"{extra}_mean"] = float(folds[extra].mean())
        row[f"{extra}_std"] = float(folds[extra].std(ddof=1))

    metrics_df = pd.DataFrame([row])
    metrics_df.to_csv(directory / "metrics.csv", index=False)
    folds.to_csv(directory / "metrics_per_fold.csv", index=False)
    subjects.to_csv(directory / "metrics_per_subject.csv", index=False)
    oof.to_csv(directory / "oof_predictions.csv", index=False)
    history.to_csv(directory / "training_history.csv", index=False)
    pd.DataFrame(
        confusion_matrix(y, predictions, labels=[0, 1]),
        index=["true_standard", "true_target"], columns=["pred_standard", "pred_target"],
    ).to_csv(directory / "confusion_matrix.csv")
    write_json(directory / "cv_splits.json", manifest)
    write_json(directory / "metrics.json", row)
    _plot_training_curves(history, directory / "training_curves.png", model_name)
    export_model_figures(directory, metrics_df, folds, oof)

    tracked = [
        "metrics.csv", "metrics.json", "metrics_per_fold.csv", "metrics_per_subject.csv",
        "oof_predictions.csv", "training_history.csv", "training_curves.png",
        "confusion_matrix.csv", "cv_splits.json", "metrics.png",
        "fig2_roc_and_pr_curves.png", "confusion_matrix.png", "report.html",
    ]
    write_json(marker, {
        "model": model_name, "key": key, "family": "DL", "input_type": input_type,
        "protocol_signature": signature,
        "dataset_id": epoch_meta.get("dataset_id") or epoch_meta.get("preprocessing_signature") or "unknown",
        "window": config["features"]["window"], "deep_learning": dl_cfg,
        "backend": backend_label, "n_params": n_params,
        "seed": config["seed"], "total_seconds": time.perf_counter() - started,
        "versions": package_versions(),
        "files": {name: file_hash(directory / name) for name in tracked},
    })
    LOGGER.info(
        "%s finished | F1=%.4f (tuned=%.4f) | BA=%.4f | ROC-AUC=%.4f | AP=%.4f | params=%d",
        model_name, row["f1_mean"], row["f1_tuned_mean"], row["balanced_accuracy_mean"],
        row["roc_auc_mean"], row["average_precision_mean"], n_params,
    )
    return metrics_df
