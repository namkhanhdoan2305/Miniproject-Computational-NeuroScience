"""Per-run and per-algorithm result figures, drawn only from the CSVs a finished run saved (no retraining).

Per run (runs/<run_id>/figures/):
  performance.png      ROC and precision-recall curves per outer fold, confusion matrices at the default and the
                       tuned threshold, and the score distribution of each class (seed 0 of stochastic models).
  per_subject.png      balanced accuracy and F1 (tuned threshold) of every test subject, and per-fold metrics.
  learning_curves.png  DL only: train/validation loss and validation AP per fold (seed 0).
Across algorithms (comparison/):
  algorithms_overview.png  best run of each algorithm (chosen on inner-validation AP, never on test scores):
                           mean per-fold metrics and the per-subject balanced-accuracy distribution.
"""
from __future__ import annotations

import argparse
import logging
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
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve

from .common import setup_logging
from .experiments import ALL_RUNS
from .visualize import save_figure

LOGGER = logging.getLogger(__name__)

ALGORITHMS = ("lda", "logistic_regression", "svm", "random_forest", "xdawn_riemann",
              "mlp", "eegnet", "shallow_convnet", "eegnet_attention")
FIGURES = "figures"
FOLD_METRICS = ("roc_auc", "average_precision", "balanced_accuracy_tuned", "f1_tuned")
CLASS_NAMES = ("Standard", "Target")


def algorithm_runs(root: Path, algorithm: str) -> list[str]:
    """Finished run ids of one algorithm, in catalogue order."""
    root = Path(root)
    return [s.run_id for s in ALL_RUNS
            if s.model == algorithm and (root / "runs" / s.run_id / "done.json").exists()]


def _seed0(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[frame["seed"] == frame["seed"].min()] if "seed" in frame else frame


def _confusion(ax, y, pred, title):
    cm = confusion_matrix(y, pred, labels=[0, 1])
    rate = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    ax.imshow(rate, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{rate[i, j]:.0%}\n({cm[i, j]})", ha="center", va="center",
                    color="white" if rate[i, j] > 0.5 else "black", fontsize=9)
    ax.set_xticks([0, 1], CLASS_NAMES)
    ax.set_yticks([0, 1], CLASS_NAMES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title, fontsize=10)


def plot_performance(run_dir: Path, path: Path) -> None:
    oof = _seed0(pd.read_csv(run_dir / "oof_predictions.csv"))
    folds = _seed0(pd.read_csv(run_dir / "metrics_per_fold.csv")).set_index("fold")
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    (roc_ax, pr_ax, hist_ax), (cm_def, cm_tuned, note_ax) = axes
    for k, part in oof.groupby("fold"):
        fpr, tpr, _ = roc_curve(part["y_true"], part["score"])
        roc_ax.plot(fpr, tpr, lw=1.2, label=f"fold {k}: AUC={folds.loc[k, 'roc_auc']:.3f}")
        prec, rec, _ = precision_recall_curve(part["y_true"], part["score"])
        pr_ax.plot(rec, prec, lw=1.2, label=f"fold {k}: AP={folds.loc[k, 'average_precision']:.3f}")
    roc_ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="chance")
    roc_ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC per outer fold")
    pr_ax.axhline(oof["y_true"].mean(), color="k", ls="--", lw=0.8, label=f"prevalence={oof['y_true'].mean():.2f}")
    pr_ax.set(xlabel="Recall", ylabel="Precision", title="Precision-recall per outer fold")
    for ax in (roc_ax, pr_ax):
        ax.legend(fontsize=8, loc="lower right" if ax is roc_ax else "upper right")
        ax.grid(alpha=0.3)
    lo, hi = np.percentile(oof["score"], [0.5, 99.5])
    bins = np.linspace(lo, hi, 60)
    for label, name, color in ((0, "Standard", "C0"), (1, "Target", "C3")):
        hist_ax.hist(oof.loc[oof["y_true"] == label, "score"].clip(lo, hi), bins=bins, density=True, alpha=0.55,
                     color=color, label=name)
    hist_ax.axvline(folds["threshold_default"].iloc[0], color="k", lw=1, label="default threshold")
    hist_ax.axvline(folds["threshold_tuned"].median(), color="k", ls="--", lw=1, label="tuned threshold (median)")
    hist_ax.set(xlabel="Model score", ylabel="Density", title="Score distribution on outer-test trials")
    hist_ax.legend(fontsize=8)
    _confusion(cm_def, oof["y_true"], oof["y_pred"], "Confusion, default threshold")
    _confusion(cm_tuned, oof["y_true"], oof["y_pred_tuned"], "Confusion, tuned threshold")
    note_ax.axis("off")
    summary = pd.read_csv(run_dir / "metrics.csv").iloc[0]
    lines = [f"{m}: {summary[m + '_mean']:.3f} +/- {summary[m + '_std']:.3f}"
             for m in ("roc_auc", "average_precision", "balanced_accuracy", "balanced_accuracy_tuned", "f1", "f1_tuned")
             if m + "_mean" in summary and m + "_std" in summary]
    note_ax.text(0, 1, "Mean +/- std over folds\n\n" + "\n".join(lines), va="top", family="monospace", fontsize=10)
    seeds = pd.read_csv(run_dir / "metrics_per_fold.csv")["seed"].nunique()
    fig.suptitle(f"{run_dir.name}: outer-test performance"
                 + (" (curves and matrices: seed 0)" if seeds > 1 else ""), fontsize=13)
    save_figure(fig, path)


def plot_per_subject(run_dir: Path, path: Path) -> None:
    subjects = pd.read_csv(run_dir / "metrics_per_subject.csv")
    per = (subjects.groupby("subject")[["balanced_accuracy_tuned", "f1_tuned"]].mean()
           .sort_values("balanced_accuracy_tuned"))
    folds = pd.read_csv(run_dir / "metrics_per_fold.csv")
    fig, (sub_ax, fold_ax) = plt.subplots(1, 2, figsize=(15, max(5, 0.16 * len(per) + 1.5)),
                                          gridspec_kw={"width_ratios": [2, 1]})
    y = np.arange(len(per))
    sub_ax.barh(y - 0.2, per["balanced_accuracy_tuned"], height=0.4, label="balanced accuracy (tuned)")
    sub_ax.barh(y + 0.2, per["f1_tuned"], height=0.4, label="F1 (tuned)")
    sub_ax.axvline(0.5, color="k", ls=":", lw=0.8)
    sub_ax.set_yticks(y, per.index, fontsize=7)
    sub_ax.set_xlim(0, 1)
    sub_ax.set_title(f"Per test subject (n={len(per)}), sorted by balanced accuracy")
    sub_ax.legend(fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.06))
    for i, metric in enumerate(FOLD_METRICS):
        values = folds.groupby("fold")[metric].mean()
        fold_ax.scatter(np.full(len(values), i) + np.linspace(-0.15, 0.15, len(values)), values, zorder=3)
        fold_ax.hlines(values.mean(), i - 0.3, i + 0.3, color="k")
    fold_ax.set_xticks(range(len(FOLD_METRICS)), [m.replace("_", "\n") for m in FOLD_METRICS], fontsize=8)
    fold_ax.set_ylim(0, 1)
    fold_ax.set_title("Per outer fold (dots) and mean (line)")
    fold_ax.grid(axis="y", alpha=0.3)
    fig.suptitle(f"{run_dir.name}: variability across subjects and folds", fontsize=13)
    save_figure(fig, path)


def plot_learning_curves(run_dir: Path, path: Path) -> None:
    hist = _seed0(pd.read_csv(run_dir / "history.csv"))
    fig, (loss_ax, ap_ax) = plt.subplots(1, 2, figsize=(14, 4.5))
    for k, part in hist.groupby("fold"):
        color = f"C{int(k) - 1}"
        loss_ax.plot(part["epoch"], part["train_loss"], color=color, lw=1, ls="--")
        loss_ax.plot(part["epoch"], part["val_loss"], color=color, lw=1.4, label=f"fold {k}")
        ap_ax.plot(part["epoch"], part["val_ap"], color=color, lw=1.4, label=f"fold {k}")
        best = part.loc[part["val_ap"].idxmax()]
        ap_ax.scatter(best["epoch"], best["val_ap"], color=color, zorder=3)
    loss_ax.set(xlabel="Epoch", ylabel="Loss", title="Loss (solid: inner validation, dashed: train)")
    ap_ax.set(xlabel="Epoch", ylabel="Average precision", title="Inner-validation AP (dot: best epoch)")
    for ax in (loss_ax, ap_ax):
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(f"{run_dir.name}: training curves (seed 0)", fontsize=13)
    save_figure(fig, path)


def make_run_figures(run_dir: Path, overwrite: bool = False) -> list[Path]:
    """Write the figures of one finished run into run_dir/figures/ and return their paths."""
    run_dir = Path(run_dir)
    out = run_dir / FIGURES
    out.mkdir(exist_ok=True)
    jobs = [("performance.png", plot_performance), ("per_subject.png", plot_per_subject)]
    if (run_dir / "history.csv").exists():
        jobs.append(("learning_curves.png", plot_learning_curves))
    paths = []
    for name, plot in jobs:
        path = out / name
        if overwrite or not path.exists():
            plot(run_dir, path)
        paths.append(path)
    return paths


def best_run_per_algorithm(root: Path) -> dict[str, str]:
    """{algorithm: run_id} with the highest mean inner-validation AP of the selected candidate (no test scores)."""
    root = Path(root)
    best = {}
    for algorithm in ALGORITHMS:
        scored = []
        for run_id in algorithm_runs(root, algorithm):
            row = pd.read_csv(root / "runs" / run_id / "metrics.csv").iloc[0]
            key = "inner_val_ap_select_mean" if "inner_val_ap_select_mean" in row else "inner_val_ap_mean"
            scored.append((float(row[key]), run_id))
        if scored:
            best[algorithm] = max(scored)[1]
    return best


def plot_algorithms_overview(root: Path, path: Path) -> dict[str, str]:
    root = Path(root)
    best = best_run_per_algorithm(root)
    if not best:
        raise FileNotFoundError(f"No finished runs under {root / 'runs'}")
    labels = [f"{a}\n({r})" if r != a else a for a, r in best.items()]
    summaries = {r: pd.read_csv(root / "runs" / r / "metrics.csv").iloc[0] for r in best.values()}
    fig, (bar_ax, box_ax) = plt.subplots(1, 2, figsize=(17, 6.5))
    x = np.arange(len(best))
    width = 0.8 / len(FOLD_METRICS)
    for i, metric in enumerate(FOLD_METRICS):
        means = [summaries[r][metric + "_mean"] for r in best.values()]
        stds = [summaries[r][metric + "_std"] for r in best.values()]
        bar_ax.bar(x + (i - 1.5) * width, means, width, yerr=stds, capsize=2, label=metric)
    bar_ax.set_xticks(x, labels, fontsize=7, rotation=30, ha="right")
    bar_ax.set_ylim(0, 1.12)
    bar_ax.set_title("Mean +/- std over outer folds")
    bar_ax.legend(fontsize=8, ncol=len(FOLD_METRICS), loc="upper center")
    bar_ax.grid(axis="y", alpha=0.3)
    per_subject = [pd.read_csv(root / "runs" / r / "metrics_per_subject.csv")
                   .groupby("subject")["balanced_accuracy_tuned"].mean().values for r in best.values()]
    box_ax.boxplot(per_subject, showmeans=True)
    for i, values in enumerate(per_subject, start=1):
        box_ax.scatter(np.full(len(values), i) + np.random.default_rng(i).uniform(-0.12, 0.12, len(values)),
                       values, s=8, alpha=0.5, color="k", zorder=3)
    box_ax.axhline(0.5, color="k", ls=":", lw=0.8)
    box_ax.set_xticks(x + 1, labels, fontsize=7, rotation=30, ha="right")
    box_ax.set_ylabel("Balanced accuracy (tuned), per subject")
    box_ax.set_title("Per-subject distribution")
    fig.suptitle("Best run of each algorithm (selected on inner-validation AP)", fontsize=13)
    save_figure(fig, path)
    return best


def run(root: Path, run_ids: list[str] | None = None, overwrite: bool = False) -> None:
    root = Path(root)
    if run_ids is None:
        run_ids = [s.run_id for s in ALL_RUNS if (root / "runs" / s.run_id / "done.json").exists()]
    for run_id in run_ids:
        run_dir = root / "runs" / run_id
        if not (run_dir / "done.json").exists():
            LOGGER.warning("Skipping %s: not finished", run_id)
            continue
        make_run_figures(run_dir, overwrite)
    if run_ids:
        (root / "comparison").mkdir(exist_ok=True)
        plot_algorithms_overview(root, root / "comparison" / "algorithms_overview.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--run", action="append", help="run id (repeatable); default: every finished run")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    setup_logging()
    run(args.artifacts, args.run, args.overwrite)


if __name__ == "__main__":
    main()
