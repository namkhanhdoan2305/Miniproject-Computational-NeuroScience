"""Unified ML vs DL comparison loader: reads completed artifacts/ml/ and artifacts/dl/ without retraining."""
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
from scipy.stats import wilcoxon

from .common import DEFAULT_CONFIG, LOGGER, artifact_dir, load_config, read_json, setup_logging, write_json
from .dl.models import DL_MODEL_SPECS
from .evaluation import METRICS
from .models import MODELS as ML_CORE_MODELS
from .visualize import plot_roc_pr, save_figure

ML_ORDER = list(ML_CORE_MODELS) + ["xdawn_riemann"]
DL_ORDER = list(DL_MODEL_SPECS)


def discover_completed_runs(root: Path):
    """Discover completed ML and DL model directories under artifacts/ml and artifacts/dl."""
    runs = []
    for family, subdir, order in [("ML", "ml", ML_ORDER), ("DL", "dl", DL_ORDER)]:
        base = root / subdir
        if not base.exists():
            continue
        for key in order:
            d = base / key
            if (d / "metadata.json").exists() and (d / "metrics.csv").exists():
                runs.append({"family": family, "key": key, "dir": d, "meta": read_json(d / "metadata.json")})
    return runs


def _paired_wilcoxon(subjects_df: pd.DataFrame, model_a: str, model_b: str, metric: str):
    a = subjects_df[subjects_df["model"] == model_a].set_index("subject")[metric]
    b = subjects_df[subjects_df["model"] == model_b].set_index("subject")[metric]
    common = a.index.intersection(b.index)
    if len(common) < 3:
        return None
    diff = (b.loc[common] - a.loc[common]).to_numpy(dtype=float)
    wins_b = int((diff > 1e-12).sum())
    wins_a = int((diff < -1e-12).sum())
    ties = int(len(diff) - wins_a - wins_b)
    if np.allclose(diff, 0.0):
        stat, pval = 0.0, 1.0
    else:
        stat, pval = wilcoxon(diff, zero_method="wilcox", alternative="two-sided")
    return {
        "model_ml": model_a,
        "model_dl": model_b,
        "metric": metric,
        "n_subjects": int(len(common)),
        "mean_ml": float(a.loc[common].mean()),
        "mean_dl": float(b.loc[common].mean()),
        "mean_diff_dl_minus_ml": float(diff.mean()),
        "median_diff_dl_minus_ml": float(np.median(diff)),
        "dl_wins": wins_b,
        "ml_wins": wins_a,
        "ties": ties,
        "wilcoxon_stat": float(stat),
        "p_value": float(pval),
    }


def run(config, require_both: bool = False):
    root = artifact_dir(config)
    runs = discover_completed_runs(root)
    if not runs:
        raise ValueError(f"No completed ML or DL runs found under {root / 'ml'} or {root / 'dl'}.")

    ml_runs = [r for r in runs if r["family"] == "ML"]
    dl_runs = [r for r in runs if r["family"] == "DL"]
    if require_both and (not ml_runs or not dl_runs):
        raise ValueError(f"Expected both ML and DL runs; found {len(ml_runs)} ML and {len(dl_runs)} DL.")

    # Strict fairness check: every loaded model must share identical outer subject splits
    ref_splits = read_json(runs[0]["dir"] / "cv_splits.json")
    for r in runs[1:]:
        splits = read_json(r["dir"] / "cv_splits.json")
        if splits != ref_splits:
            raise ValueError(
                f"Fairness violation: {r['family']}/{r['key']} uses different outer CV splits than "
                f"{runs[0]['family']}/{runs[0]['key']}."
            )

    out_dir = root / "comparison"
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_rows, fold_frames, subj_frames, oof_frames = [], [], [], []
    for r in runs:
        d = r["dir"]
        m = pd.read_csv(d / "metrics.csv")
        m["family"] = r["family"]
        m["key"] = r["key"]
        summary_rows.append(m)

        f = pd.read_csv(d / "metrics_per_fold.csv")
        f["family"] = r["family"]
        fold_frames.append(f)

        s = pd.read_csv(d / "metrics_per_subject.csv", dtype={"subject": str})
        s["family"] = r["family"]
        subj_frames.append(s)

        o = pd.read_csv(d / "oof_predictions.csv", dtype={"subject": str})
        o["family"] = r["family"]
        oof_frames.append(o)

    summary = pd.concat(summary_rows, ignore_index=True)
    folds = pd.concat(fold_frames, ignore_index=True)
    subjects = pd.concat(subj_frames, ignore_index=True)
    oof = pd.concat(oof_frames, ignore_index=True)

    summary.to_csv(out_dir / "ml_vs_dl_benchmark.csv", index=False)
    folds.to_csv(out_dir / "ml_vs_dl_per_fold.csv", index=False)
    subjects.to_csv(out_dir / "ml_vs_dl_per_subject.csv", index=False)

    # Combined ROC & PR curves across all ML & DL models
    plot_roc_pr(out_dir, summary, folds, oof)
    if (out_dir / "fig2_roc_and_pr_curves.png").exists():
        (out_dir / "fig2_roc_and_pr_curves.png").replace(out_dir / "ml_vs_dl_roc_pr.png")

    # Progression Comparison Chart (ML in blue tones, DL in orange/red tones)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    positions = np.arange(len(summary))
    colors = ["#0072B2" if fam == "ML" else "#D55E00" for fam in summary["family"]]
    labels = [f"[{fam}] {mod}" for fam, mod in zip(summary["family"], summary["model"])]

    for i, (metric, marker, label_m) in enumerate([
        ("f1", "o", "Target F1"),
        ("balanced_accuracy", "s", "Balanced Acc."),
        ("roc_auc", "^", "ROC-AUC"),
        ("average_precision", "D", "Avg. Precision"),
    ]):
        axes[0].errorbar(
            positions + (i - 1.5) * 0.14,
            summary[f"{metric}_mean"],
            yerr=summary[f"{metric}_std"],
            fmt=marker, capsize=3, label=label_m,
        )
    axes[0].set(xticks=positions, xticklabels=labels, ylim=(0, 1.05),
                ylabel="Score (mean ± fold SD)", title="ML vs DL Progression (Same Outer Subject Splits)")
    axes[0].tick_params(axis="x", labelrotation=25)
    axes[0].legend(fontsize=8, loc="lower right")
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].bar(positions, summary["f1_mean"], yerr=summary["f1_std"], capsize=4, color=colors, alpha=0.88)
    axes[1].set(xticks=positions, xticklabels=labels, ylim=(0, 1.05),
                ylabel="Target F1 (mean ± fold SD)", title="Primary Metric: Target F1 (Blue=ML, Orange=DL)")
    axes[1].tick_params(axis="x", labelrotation=25)
    axes[1].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    save_figure(fig, out_dir / "ml_vs_dl_comparison.png")

    # Paired Wilcoxon tests & Best ML vs Best DL subject-level scatter
    wilcoxon_rows = []
    best_ml_name = None
    best_dl_name = None
    if ml_runs and dl_runs:
        ml_sub = summary[summary["family"] == "ML"]
        dl_sub = summary[summary["family"] == "DL"]
        best_ml_name = str(ml_sub.loc[ml_sub["f1_mean"].idxmax(), "model"])
        best_dl_name = str(dl_sub.loc[dl_sub["f1_mean"].idxmax(), "model"])

        for m_row in ml_sub.itertuples():
            for d_row in dl_sub.itertuples():
                for metric in ("f1", "balanced_accuracy", "roc_auc", "average_precision"):
                    res = _paired_wilcoxon(subjects, m_row.model, d_row.model, metric)
                    if res is not None:
                        wilcoxon_rows.append(res)

        if wilcoxon_rows:
            pd.DataFrame(wilcoxon_rows).to_csv(out_dir / "ml_vs_dl_wilcoxon.csv", index=False)

        # Subject-level scatter: Best ML vs Best DL (F1 & ROC-AUC)
        a_df = subjects[subjects["model"] == best_ml_name].set_index("subject")
        b_df = subjects[subjects["model"] == best_dl_name].set_index("subject")
        common = a_df.index.intersection(b_df.index)
        if len(common) >= 2:
            fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
            for ax, metric, title_m in zip(axes, ["f1", "roc_auc"], ["Target F1", "ROC-AUC"]):
                xa = a_df.loc[common, metric].to_numpy()
                xb = b_df.loc[common, metric].to_numpy()
                ax.scatter(xa, xb, alpha=0.8, color="#0072B2", edgecolor="white", s=48)
                lo = min(0.0, float(min(xa.min(), xb.min())) - 0.05)
                hi = 1.02
                ax.plot([lo, hi], [lo, hi], "k--", alpha=0.5, label="Equal performance")
                dl_w = int((xb > xa).sum())
                ml_w = int((xa > xb).sum())
                ax.set(xlim=(lo, hi), ylim=(lo, hi),
                       xlabel=f"Best ML: {best_ml_name} ({title_m})",
                       ylabel=f"Best DL: {best_dl_name} ({title_m})",
                       title=f"Per-Subject {title_m} (n={len(common)} | DL>{ml_w} vs ML>{dl_w})" if False
                             else f"Per-Subject {title_m} (n={len(common)} | DL wins: {dl_w}, ML wins: {ml_w})")
                ax.legend(fontsize=8)
                ax.grid(alpha=0.25)
            fig.tight_layout()
            save_figure(fig, out_dir / "ml_vs_dl_subject_scatter.png")

    clean_records = [
        {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in rec.items()}
        for rec in summary.to_dict(orient="records")
    ]
    report = {
        "n_ml_models": len(ml_runs),
        "n_dl_models": len(dl_runs),
        "best_ml_by_f1": best_ml_name,
        "best_dl_by_f1": best_dl_name,
        "best_overall_by_metric": {m: str(summary.loc[summary[f"{m}_mean"].idxmax(), "model"]) for m in METRICS},
        "fairness_verified": "All loaded models verified to share identical outer subject-wise cv_splits.json.",
        "results": clean_records,
        "wilcoxon_best_pair": [
            r for r in wilcoxon_rows if r["model_ml"] == best_ml_name and r["model_dl"] == best_dl_name
        ],
    }
    write_json(out_dir / "ml_vs_dl_benchmark.json", report)
    LOGGER.info(
        "Unified ML vs DL comparison exported to %s (%d ML, %d DL models):\n%s",
        out_dir, len(ml_runs), len(dl_runs),
        summary[["family", "model", *[f"{m}_mean" for m in ("f1", "balanced_accuracy", "roc_auc", "average_precision")]]].to_string(index=False),
    )
    return summary, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--artifacts", type=Path)
    parser.add_argument("--require-both", action="store_true")
    args = parser.parse_args()
    setup_logging()
    config = load_config(args.config)
    if args.artifacts:
        config["paths"]["artifacts"] = str(args.artifacts)
    run(config, require_both=args.require_both)


if __name__ == "__main__":
    main()
