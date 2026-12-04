"""Aggregate completed Deep Learning runs under artifacts/dl/ without retraining."""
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
import numpy as np
import pandas as pd

from .common import DEFAULT_CONFIG, LOGGER, artifact_dir, load_config, read_json, setup_logging, write_json
from .dl.models import DL_MODEL_SPECS
from .dl.training import validate_dl_completed
from .evaluation import METRICS
from .visualize import plot_roc_pr, save_figure


def run(config, models=None):
    root = artifact_dir(config)
    dl_root = root / "dl"
    requested = list(models) if models else list(DL_MODEL_SPECS)
    completed = []
    for key in requested:
        model_dir = dl_root / key
        if (model_dir / "metadata.json").exists():
            meta = validate_dl_completed(model_dir)
            completed.append((key, model_dir, meta))
    if not completed:
        raise ValueError(f"No completed DL runs found in {dl_root}. Train DL models first.")

    # Verify all completed DL models share identical outer CV splits
    ref_splits = read_json(completed[0][1] / "cv_splits.json")
    for key, model_dir, _ in completed[1:]:
        if read_json(model_dir / "cv_splits.json") != ref_splits:
            raise ValueError(f"CV split mismatch for DL model '{key}'.")

    summary = pd.concat([pd.read_csv(d / "metrics.csv") for _, d, _ in completed], ignore_index=True)
    folds = pd.concat([pd.read_csv(d / "metrics_per_fold.csv") for _, d, _ in completed], ignore_index=True)
    subjects = pd.concat([pd.read_csv(d / "metrics_per_subject.csv", dtype={"subject": str}) for _, d, _ in completed], ignore_index=True)
    oof = pd.concat([pd.read_csv(d / "oof_predictions.csv", dtype={"subject": str}) for _, d, _ in completed], ignore_index=True)

    summary.to_csv(root / "dl_benchmark_results.csv", index=False)
    folds.to_csv(dl_root / "dl_metrics_per_fold.csv", index=False)
    subjects.to_csv(dl_root / "dl_metrics_per_subject.csv", index=False)
    oof.to_csv(dl_root / "dl_oof_predictions.csv", index=False)

    report = {
        "results": summary.to_dict(orient="records"),
        "best_by_metric": {m: str(summary.loc[summary[f"{m}_mean"].idxmax(), "model"]) for m in METRICS},
        "models_included": [key for key, _, _ in completed],
        "aggregation": "Mean ± sample SD (ddof=1) across outer subject-wise test folds; positive class target=1",
    }
    write_json(root / "dl_benchmark_results.json", report)
    plot_roc_pr(dl_root, summary, folds, oof)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    positions = np.arange(len(summary))
    for i, metric in enumerate(["balanced_accuracy", "f1", "roc_auc", "average_precision"]):
        axes[0].errorbar(positions + (i - 1.5) * 0.14, summary[f"{metric}_mean"],
                         yerr=summary[f"{metric}_std"], fmt="o", capsize=3, label=metric)
    axes[0].set(xticks=positions, xticklabels=summary["model"], ylim=(0, 1.05),
                ylabel="Mean ± fold SD", title="Deep Learning Comparison (Same Subject-Wise CV)")
    axes[0].tick_params(axis="x", labelrotation=15)
    axes[0].legend(fontsize=8)
    axes[1].bar(positions, summary["fit_seconds_mean"], yerr=summary["fit_seconds_std"], capsize=3, color="#D55E00")
    axes[1].set(xticks=positions, xticklabels=summary["model"],
                ylabel="Fit time per fold (seconds)", title="DL Training Time per Fold")
    axes[1].tick_params(axis="x", labelrotation=15)
    fig.tight_layout()
    save_figure(fig, dl_root / "dl_model_comparison.png")
    LOGGER.info("DL comparison complete:\n%s", summary[["model", "n_params", *[f"{m}_mean" for m in METRICS]]].to_string(index=False))
    return summary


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
