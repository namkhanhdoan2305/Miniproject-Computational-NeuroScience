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
    fig, axes = plt.subplots(2, 4, figsize=(20, 9))
    (roc_ax, pr_ax, hist_ax, note_ax), (cm_def, cm_tuned, cm_sn, spare_ax) = axes
    spare_ax.axis("off")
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
    if "y_pred_subjnorm" in oof:
        _confusion(cm_sn, oof["y_true"], oof["y_pred_subjnorm"], "Confusion, subject-normalized threshold")
    else:
        cm_sn.axis("off")
    note_ax.axis("off")
    summary = pd.read_csv(run_dir / "metrics.csv").iloc[0]
    lines = [f"{m}: {summary[m + '_mean']:.3f} +/- {summary[m + '_std']:.3f}"
             for m in ("roc_auc", "average_precision", "balanced_accuracy", "balanced_accuracy_tuned",
                       "balanced_accuracy_subjnorm", "f1", "f1_tuned", "f1_subjnorm")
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


def _label(algorithm: str, run_id: str) -> str:
    return run_id if run_id.startswith(algorithm) else f"{algorithm} ({run_id})"


def plot_roc_pr_comparison(root: Path, best: dict[str, str], path: Path) -> None:
    """Mean ROC and PR curve (+/- SD over outer folds, seed 0) of the best run of every algorithm."""
    grid = np.linspace(0, 1, 201)
    fig, (roc_ax, pr_ax) = plt.subplots(1, 2, figsize=(15, 6.5))
    for i, (algorithm, run_id) in enumerate(best.items()):
        oof = _seed0(pd.read_csv(Path(root) / "runs" / run_id / "oof_predictions.csv"))
        tprs, precs = [], []
        for _, part in oof.groupby("fold"):
            fpr, tpr, _ = roc_curve(part["y_true"], part["score"])
            tprs.append(np.interp(grid, fpr, tpr))
            prec, rec, _ = precision_recall_curve(part["y_true"], part["score"])
            precs.append(np.interp(grid, rec[::-1], prec[::-1]))
        summary = pd.read_csv(Path(root) / "runs" / run_id / "metrics.csv").iloc[0]
        color, style = f"C{i % 10}", "-" if i < 10 else "--"
        for ax, curves, metric in ((roc_ax, tprs, "roc_auc"), (pr_ax, precs, "average_precision")):
            mean, sd = np.mean(curves, axis=0), np.std(curves, axis=0)
            ax.plot(grid, mean, color=color, ls=style, lw=1.5,
                    label=f"{_label(algorithm, run_id)}: {summary[metric + '_mean']:.3f}")
            ax.fill_between(grid, mean - sd, mean + sd, color=color, alpha=0.08)
    roc_ax.plot([0, 1], [0, 1], "k:", lw=0.8)
    roc_ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC (legend: mean ROC-AUC)")
    pr_ax.set(xlabel="Recall", ylabel="Precision", title="Precision-recall (legend: mean AP)")
    for ax in (roc_ax, pr_ax):
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="lower right" if ax is roc_ax else "upper right")
    fig.suptitle("Best run of each algorithm: mean curve over outer folds, band = +/- 1 SD", fontsize=13)
    save_figure(fig, path)


def plot_confusion_comparison(root: Path, best: dict[str, str], path: Path) -> None:
    """Out-of-fold confusion matrix at the tuned threshold of the best run of every algorithm (seed 0)."""
    n = len(best)
    cols = min(3, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.6 * cols, 4.2 * rows), squeeze=False)
    for ax, (algorithm, run_id) in zip(axes.flat, best.items()):
        oof = _seed0(pd.read_csv(Path(root) / "runs" / run_id / "oof_predictions.csv"))
        _confusion(ax, oof["y_true"], oof["y_pred_tuned"], _label(algorithm, run_id))
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.suptitle("Confusion matrices at the tuned threshold (row %, all outer-test trials)", fontsize=13)
    fig.tight_layout()
    save_figure(fig, path)


def plot_subject_scatter(root: Path, path: Path, metrics=("f1_tuned", "roc_auc")) -> tuple[str, str]:
    """Per-subject scores of the best ML (x) vs best DL (y) run from comparison/wilcoxon.csv."""
    root = Path(root)
    wil = pd.read_csv(root / "comparison" / "wilcoxon.csv")
    run_a, run_b = wil["run_a"].iloc[0], wil["run_b"].iloc[0]
    fig, axes = plt.subplots(1, len(metrics), figsize=(6.2 * len(metrics), 6), squeeze=False)
    for ax, metric in zip(axes.flat, metrics):
        a, b = (pd.read_csv(root / "runs" / r / "metrics_per_subject.csv").groupby("subject")[metric].mean()
                for r in (run_a, run_b))
        a, b = a.align(b, join="inner")
        ax.scatter(a, b, s=25, alpha=0.75)
        lo, hi = min(a.min(), b.min()) - 0.02, max(a.max(), b.max()) + 0.02
        ax.plot([lo, hi], [lo, hi], "k--", lw=0.8)
        ax.set(xlim=(lo, hi), ylim=(lo, hi), xlabel=f"{run_a} (best ML)", ylabel=f"{run_b} (best DL)")
        row = wil[wil["metric"] == metric]
        text = f"DL better: {int((b > a).sum())}/{len(a)} subjects"
        if len(row):
            text += f"\np (Holm) = {row['p_holm'].iloc[0]:.1e}"
        ax.text(0.96, 0.04, text, transform=ax.transAxes, va="bottom", ha="right", fontsize=10,
                bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none"})
        ax.set_title(metric)
        ax.grid(alpha=0.3)
    fig.suptitle("Every point is one test subject; above the diagonal = DL better", fontsize=13)
    save_figure(fig, path)
    return run_a, run_b


def plot_dl_training_curves(root: Path, run_ids: list[str], path: Path) -> None:
    """Train/validation loss and validation AP per epoch, mean +/- SD over outer folds (seed 0)."""
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    for i, run_id in enumerate(run_ids):
        hist = _seed0(pd.read_csv(Path(root) / "runs" / run_id / "history.csv"))
        stats = hist.groupby("epoch")[["train_loss", "val_loss", "val_ap"]].agg(["mean", "std"])
        for ax, column in zip(axes, ("train_loss", "val_loss", "val_ap")):
            mean, sd = stats[(column, "mean")], stats[(column, "std")].fillna(0)
            ax.plot(stats.index, mean, color=f"C{i}", lw=1.5, label=run_id)
            ax.fill_between(stats.index, mean - sd, mean + sd, color=f"C{i}", alpha=0.12)
    for ax, title in zip(axes, ("Training loss", "Inner-validation loss", "Inner-validation AP")):
        ax.set(xlabel="Epoch", title=title)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle("Deep models: mean +/- SD over outer folds (folds stop early at different epochs)", fontsize=13)
    save_figure(fig, path)


def plot_spatial_filters(root: Path, run_id: str, path: Path, fold: int = 1) -> None:
    """Scalp maps of the depthwise spatial filters EEGNet learned (weights of the first spatial layer)."""
    import mne
    import torch
    root = Path(root)
    ckpt = torch.load(root / "runs" / run_id / "models" / f"fold{fold}.pt", map_location="cpu", weights_only=False)
    weights = ckpt["state_dict"]["spatial.0.weight"].numpy()[:, 0, :, 0]  # (F1*D, channels)
    channels = [str(c) for c in np.load(root / "ch_names.npy", allow_pickle=False)]
    info = mne.create_info(channels, 250.0, "eeg")
    mname = "colin27_1005" if "colin27_1005" in mne.channels.get_builtin_montages() else "standard_1005"
    info.set_montage(mne.channels.make_standard_montage(mname), match_case=False, on_missing="ignore")
    cols = 8
    rows = int(np.ceil(len(weights) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.1 * cols, 2.3 * rows), squeeze=False)
    for i, (ax, w) in enumerate(zip(axes.flat, weights)):
        vlim = float(np.abs(w).max()) or 1.0
        mne.viz.plot_topomap(w, info, axes=ax, show=False, cmap="RdBu_r", vlim=(-vlim, vlim), contours=0)
        ax.set_title(f"filter {i + 1}", fontsize=8)
    for ax in list(axes.flat)[len(weights):]:
        ax.axis("off")
    fig.suptitle(f"{run_id}, fold {fold}: learned spatial filter weights (sign is arbitrary; filters, not "
                 f"activation patterns)", fontsize=11)
    save_figure(fig, path)


def make_comparison_figures(root: Path) -> dict[str, Path]:
    """Cross-algorithm figures in comparison/ (and EEGNet spatial filters); returns {name: path} of those made."""
    root = Path(root)
    out = root / "comparison"
    out.mkdir(exist_ok=True)
    best = best_run_per_algorithm(root)
    made = {}
    if best:
        made["roc_pr"] = out / "roc_and_pr_curves.png"
        plot_roc_pr_comparison(root, best, made["roc_pr"])
        made["confusion"] = out / "confusion_matrices.png"
        plot_confusion_comparison(root, best, made["confusion"])
    if (out / "wilcoxon.csv").exists() and len(pd.read_csv(out / "wilcoxon.csv")):
        made["scatter"] = out / "subject_scatter_best_ml_vs_dl.png"
        plot_subject_scatter(root, made["scatter"])
    dl = [r for a, r in best.items() if (root / "runs" / r / "history.csv").exists()]
    if dl:
        made["training"] = out / "dl_training_curves.png"
        plot_dl_training_curves(root, dl, made["training"])
    eegnet = next((r for r in ("eegnet", "eegnet__ea") if (root / "runs" / r / "models" / "fold1.pt").exists()), None)
    if eegnet:
        made["spatial_filters"] = out / f"spatial_filters_{eegnet}.png"
        plot_spatial_filters(root, eegnet, made["spatial_filters"])
    return made


def plot_tradeoffs_and_calibration(root: Path, path: Path) -> Path | None:
    """Three-panel diagnostic figure: Pareto compute vs AP, DL probability calibration, and subject SNR vs F1."""
    from scipy.stats import spearmanr
    from sklearn.calibration import calibration_curve

    root = Path(root)
    best = best_run_per_algorithm(root)
    if not best:
        return None
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.5))
    ax_pareto, ax_cal, ax_snr = axes

    # Panel 1: Compute time per fold vs outer-test Average Precision
    for algorithm, run_id in best.items():
        row = pd.read_csv(root / "runs" / run_id / "metrics.csv").iloc[0]
        sec = max(float(row.get("fit_seconds_mean", 0.01)), 1e-3)
        ap = float(row["average_precision_mean"])
        fam = str(row.get("family", "ML"))
        color = "#D55E00" if fam == "DL" else "#0072B2"
        marker = "s" if str(row.get("align", "")) == "ea" else "o"
        n_params = row.get("n_params")
        label_txt = _label(algorithm, run_id)
        if pd.notna(n_params) and float(n_params) > 0:
            label_txt += f" ({int(float(n_params))/1e3:.1f}k)"
        ax_pareto.scatter(sec, ap, s=70, color=color, marker=marker, alpha=0.88, zorder=3)
        ax_pareto.annotate(label_txt, (sec, ap), textcoords="offset points", xytext=(5, 4), fontsize=7.5)
    ax_pareto.set_xscale("log")
    ax_pareto.set(xlabel="Training time per outer fold (s, log scale)",
                  ylabel="Outer-test Average Precision (AP)",
                  title="Operational Trade-off: Compute Cost vs AP\n(blue=ML, orange=DL; square=EA, circle=Inductive)")
    ax_pareto.grid(alpha=0.3, which="both")

    # Panel 2: Calibration curve of probability-scoring models (shows class-weight prior shift)
    ax_cal.plot([0, 1], [0, 1], "k--", lw=0.9, label="Perfect calibration")
    for i, (algorithm, run_id) in enumerate(best.items()):
        oof = _seed0(pd.read_csv(root / "runs" / run_id / "oof_predictions.csv"))
        scores = oof["score"].to_numpy(dtype=float)
        if scores.min() < -1e-6 or scores.max() > 1.0 + 1e-6:
            continue  # decision_function margins are unbounded, skip reliability curve
        prob_true, prob_pred = calibration_curve(oof["y_true"].to_numpy(dtype=int), np.clip(scores, 0.0, 1.0), n_bins=8)
        ax_cal.plot(prob_pred, prob_true, "o-", lw=1.4, markersize=4, color=f"C{i % 10}", label=_label(algorithm, run_id))
    ax_cal.axhline(0.1404, color="gray", ls=":", lw=0.8, label="True Target prevalence")
    ax_cal.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean predicted P(Target)",
               ylabel="Empirical Target fraction",
               title="Probability Calibration (explains weighted-BCE shift)")
    ax_cal.legend(fontsize=7.5, loc="upper left")
    ax_cal.grid(alpha=0.3)

    # Panel 3: Slice error analysis — Per-subject physiological P300 SNR vs Best-DL Target F1
    wil_path = root / "comparison" / "wilcoxon.csv"
    target_run = pd.read_csv(wil_path)["run_b"].iloc[0] if wil_path.exists() and len(pd.read_csv(wil_path)) else next(iter(best.values()))
    sub_df = pd.read_csv(root / "runs" / target_run / "metrics_per_subject.csv").set_index("subject")
    if (root / "X.npy").exists() and (root / "times.npy").exists() and (root / "ch_names.npy").exists():
        x = np.load(root / "X.npy", mmap_mode="r", allow_pickle=False)
        y = np.load(root / "y.npy", mmap_mode="r", allow_pickle=False)
        groups = np.load(root / "groups.npy", mmap_mode="r", allow_pickle=False)
        times = np.load(root / "times.npy", allow_pickle=False)
        chs = [str(c) for c in np.load(root / "ch_names.npy", allow_pickle=False)]
        pz_idx = chs.index("Pz") if "Pz" in chs else 0
        w_mask = (times >= 0.3) & (times <= 0.6)
        snr_map = {}
        for s in sub_df.index:
            m = groups == s
            if (m & (y == 1)).any() and (m & (y == 0)).any():
                xp = np.asarray(x[m, pz_idx][:, w_mask], dtype=np.float64) * 1e6
                ys = y[m]
                diff_rms = float(np.sqrt(np.mean((xp[ys == 1].mean(axis=0) - xp[ys == 0].mean(axis=0)) ** 2)))
                noise_sd = float(np.std(xp)) + 1e-9
                snr_map[s] = diff_rms / noise_sd
        snr_s = pd.Series(snr_map)
        common = sub_df.index.intersection(snr_s.index)
        xv = snr_s.loc[common].to_numpy(dtype=float)
        yv = sub_df.loc[common, "f1_tuned"].to_numpy(dtype=float)
        r_sp, p_sp = spearmanr(xv, yv)
        ax_snr.scatter(xv, yv, s=34, color="#009E73", alpha=0.8)
        if len(xv) >= 2:
            coef = np.polyfit(xv, yv, 1)
            xs = np.linspace(xv.min(), xv.max(), 50)
            ax_snr.plot(xs, np.polyval(coef, xs), "k--", lw=1.1)
        ax_snr.set(xlabel="Subject Pz P300 Effect-to-Noise Ratio (300–600 ms)",
                   ylabel=f"{target_run} Tuned F1",
                   title=f"Subject Error Analysis: SNR vs Decoding F1\n(Spearman r={r_sp:.3f}, p={p_sp:.2e})")
    else:
        ax_snr.axis("off")
    ax_snr.grid(alpha=0.3)
    fig.tight_layout()
    save_figure(fig, path)
    return path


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
        make_comparison_figures(root)
        plot_tradeoffs_and_calibration(root, root / "comparison" / "tradeoffs_and_calibration.png")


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
