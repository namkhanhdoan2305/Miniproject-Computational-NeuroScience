"""Train and evaluate the xDAWN + Riemannian Tangent Space bridge ML model on the exact same CV splits."""
from __future__ import annotations

import argparse
from pathlib import Path
import pickle
import time

if __package__ in (None, ""):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "src"

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from threadpoolctl import threadpool_limits

from .common import (DEFAULT_CONFIG, LOGGER, artifact_dir, fingerprint, load_config,
                     load_epochs, package_versions, read_json, setup_logging, write_json)
from .evaluation import METRICS, classification_metrics, group_splits
from .model_plots import export_model_figures
from .models.xdawn_riemann import NAME, build
from .thresholding import slice_feature_window, split_inner_subjects, tune_threshold
from .training import file_hash

XDAWN_PROTOCOL_VERSION = 1


def train_xdawn_riemann(config, resume=False, overwrite=False):
    if resume and overwrite:
        raise ValueError("Choose --resume or --overwrite, not both.")
    root = artifact_dir(config)
    x_raw, y, groups, channels, times, meta = load_epochs(root)
    # Fair comparison: use the exact same [0.0, 1.0]s window as handcrafted ML features.
    x, window_times = slice_feature_window(x_raw, times, meta["sfreq"], config["features"]["window"])
    splits = group_splits(x, y, groups, config["training"]["cv_folds"])
    manifest = [{"fold": i, "train_subjects": sorted(np.unique(groups[a]).tolist()),
                 "test_subjects": sorted(np.unique(groups[b]).tolist())}
                for i, (a, b) in enumerate(splits, 1)]
    dataset_id = meta.get("dataset_id") or meta.get("preprocessing_signature") or "unknown"
    protocol = {
        "version": XDAWN_PROTOCOL_VERSION,
        "dataset_id": dataset_id,
        "window": config["features"]["window"],
        "xdawn": config["xdawn"],
        "cv_folds": config["training"]["cv_folds"],
        "seed": config["seed"],
        "splits": manifest,
    }
    signature = fingerprint(protocol)
    directory = root / "ml" / "xdawn_riemann"
    marker = directory / "metadata.json"

    if directory.exists() and any(directory.iterdir()) and not overwrite:
        if not resume:
            raise FileExistsError(f"{directory} exists; use --resume or --overwrite.")
        if marker.exists():
            saved = read_json(marker)
            if saved.get("protocol_signature") == signature:
                if all((directory / name).is_file() and file_hash(directory / name) == h
                       for name, h in saved.get("files", {}).items()):
                    LOGGER.info("Reusing completed xdawn_riemann")
                    return pd.read_csv(directory / "metrics.csv")
        raise ValueError(f"Stale/incomplete run in {directory}; rerun with --overwrite.")

    directory.mkdir(parents=True, exist_ok=True)
    marker.unlink(missing_ok=True)
    models_dir = directory / "models"
    models_dir.mkdir(exist_ok=True)

    fold_rows, subject_rows = [], []
    predictions = np.full(len(y), -1, dtype=np.int8)
    predictions_tuned = np.full(len(y), -1, dtype=np.int8)
    scores = np.full(len(y), np.nan, dtype=np.float64)
    fold_ids = np.zeros(len(y), dtype=int)
    tuned_thresholds = []
    started = time.perf_counter()

    with threadpool_limits(limits=1):
        for fold, (train, test) in enumerate(splits, 1):
            LOGGER.info("%s | fold %d/%d | train=%d test=%d", NAME, fold, len(splits), len(train), len(test))
            # Optional fair threshold tuning on inner subject-wise validation (never touches outer test)
            tuned_t = 0.5
            if config["xdawn"].get("tune_threshold", True) and len(np.unique(groups[train])) >= 2:
                in_tr_rel, in_val_rel, _ = split_inner_subjects(
                    groups[train], y[train], val_fraction=0.2, seed=config["seed"] + fold
                )
                inner_model = build(config)
                inner_model.fit(x[train[in_tr_rel]], y[train[in_tr_rel]])
                val_probs = inner_model.predict_proba(x[train[in_val_rel]])[:, 1]
                tuned_t, _ = tune_threshold(y[train[in_val_rel]], val_probs, metric="f1")
            tuned_thresholds.append(tuned_t)

            tick = time.perf_counter()
            model = build(config)
            model.fit(x[train], y[train])
            fit_seconds = time.perf_counter() - tick

            tick = time.perf_counter()
            probs = model.predict_proba(x[test])[:, 1]
            pred_default = (probs >= 0.5).astype(np.int8)
            pred_tuned = (probs >= tuned_t).astype(np.int8)
            predict_seconds = time.perf_counter() - tick

            predictions[test] = pred_default
            predictions_tuned[test] = pred_tuned
            scores[test] = probs
            fold_ids[test] = fold

            m_default = classification_metrics(y[test], pred_default, probs)
            m_tuned = classification_metrics(y[test], pred_tuned, probs)
            fold_rows.append({
                "model": NAME, "family": "ML", "fold": fold, "n_test": len(test),
                "target_prevalence": float(np.mean(y[test])), "backend": "cpu:xdawn_riemann",
                "fit_seconds": fit_seconds, "predict_seconds": predict_seconds,
                "tuned_threshold": tuned_t,
                **m_default,
                "f1_tuned": m_tuned["f1"],
                "precision_tuned": m_tuned["precision"],
                "recall_tuned": m_tuned["recall"],
                "balanced_accuracy_tuned": m_tuned["balanced_accuracy"],
            })
            for subject in np.unique(groups[test]):
                mask = groups[test] == subject
                subject_rows.append({
                    "model": NAME, "family": "ML", "fold": fold, "subject": str(subject),
                    "n_trials": int(mask.sum()), "n_target": int(y[test][mask].sum()),
                    **classification_metrics(y[test][mask], pred_default[mask], probs[mask]),
                })
            if config["training"]["save_fold_models"]:
                with (models_dir / f"xdawn_riemann_fold{fold}.pkl").open("wb") as fh:
                    pickle.dump({"model": model, "channels": channels.tolist(),
                                 "window_times": window_times.tolist(), "fold": fold,
                                 "tuned_threshold": tuned_t}, fh, protocol=pickle.HIGHEST_PROTOCOL)

    folds = pd.DataFrame(fold_rows)
    subjects = pd.DataFrame(subject_rows)
    oof = pd.DataFrame({
        "model": NAME, "family": "ML", "trial_index": np.arange(len(y)),
        "subject": groups.astype(str), "fold": fold_ids,
        "y_true": y.astype(int), "y_pred": predictions.astype(int),
        "y_pred_tuned": predictions_tuned.astype(int), "score": scores,
    })
    row = {
        "model": NAME, "family": "ML", "key": "xdawn_riemann",
        "backend": "cpu:xdawn_riemann", "n_folds": len(splits),
        "n_trials": len(y), "n_subjects": int(len(np.unique(groups))),
        "n_params": int(model.spatial_filters_.size + model.classifier_.coef_.size + 1),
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
    pd.DataFrame(
        confusion_matrix(y, predictions, labels=[0, 1]),
        index=["true_standard", "true_target"], columns=["pred_standard", "pred_target"],
    ).to_csv(directory / "confusion_matrix.csv")
    write_json(directory / "cv_splits.json", manifest)
    write_json(directory / "metrics.json", row)
    export_model_figures(directory, metrics_df, folds, oof)

    tracked = [
        "metrics.csv", "metrics.json", "metrics_per_fold.csv", "metrics_per_subject.csv",
        "oof_predictions.csv", "confusion_matrix.csv", "cv_splits.json",
        "metrics.png", "fig2_roc_and_pr_curves.png", "confusion_matrix.png", "report.html",
    ]
    write_json(marker, {
        "model": NAME, "key": "xdawn_riemann", "family": "ML",
        "protocol_signature": signature, "dataset_id": dataset_id,
        "window": config["features"]["window"], "xdawn": config["xdawn"],
        "seed": config["seed"], "total_seconds": time.perf_counter() - started,
        "versions": package_versions(),
        "files": {name: file_hash(directory / name) for name in tracked},
    })
    LOGGER.info(
        "%s finished | F1=%.4f (tuned=%.4f) | BA=%.4f | ROC-AUC=%.4f | AP=%.4f",
        NAME, row["f1_mean"], row["f1_tuned_mean"], row["balanced_accuracy_mean"],
        row["roc_auc_mean"], row["average_precision_mean"],
    )
    return metrics_df


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--artifacts", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    setup_logging()
    config = load_config(args.config)
    if args.artifacts:
        config["paths"]["artifacts"] = str(args.artifacts)
    train_xdawn_riemann(config, resume=args.resume, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
