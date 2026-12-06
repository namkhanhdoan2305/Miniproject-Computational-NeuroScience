"""Unified comparison (E5): aggregate finished runs, select the best ML and DL run, test them across subjects."""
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
from scipy.stats import rankdata, wilcoxon

from .common import DEFAULT_CONFIG, artifact_dir, load_config, read_json, setup_logging
from .cv import RunSpec, config_hash
from .data import load_dataset
from .experiments import ALL_RUNS, EXPERIMENTS
from .visualize import save_figure

LOGGER = logging.getLogger(__name__)

WILCOXON_METRICS = ("f1_tuned", "balanced_accuracy_tuned", "roc_auc", "average_precision")
WILCOXON_COLUMNS = ["run_a", "run_b", "metric", "mean_a", "mean_b", "mean_diff", "wins_b", "wins_a", "n_subjects", "p_value",
                    "median_diff", "effect_size_rb", "p_holm"]

# Pre-planned pairwise contrasts (run_a, run_b, question), tested on every metric in WILCOXON_METRICS with
# one Holm correction over the whole family. Chosen before looking at results; pairs with an unfinished
# run are skipped.
CONTRASTS = (
    ("eegnet", "eegnet__ea", "EA effect"),
    ("shallow_convnet", "shallow_convnet__ea", "EA effect"),
    ("eegnet_attention", "eegnet_attention__ea", "EA effect"),
    ("xdawn_riemann", "xdawn_riemann__ea", "EA effect"),
    ("lda__erp_bins", "lda__erp_bins__ea", "EA effect"),
    ("lda", "lda__erp_bins", "features vs ERP time bins"),
    ("svm", "svm__erp_bins", "features vs ERP time bins"),
    ("logistic_regression", "mlp", "neural vs linear classifier on the same features"),
    ("mlp", "eegnet", "learned from raw EEG vs handcrafted features"),
    ("eegnet", "eegnet_attention", "temporal attention"),
    ("eegnet__ea", "eegnet_attention__ea", "temporal attention (with EA)"),
)
BOOTSTRAP_METRICS = ("f1_tuned", "f1_subjnorm", "balanced_accuracy_tuned", "balanced_accuracy_subjnorm",
                     "roc_auc", "average_precision")

_REFERENCE_RUNS = {"E2": ["lda", "svm"], "E3": ["lda__erp_bins"], "E4a": ["lda", "svm"]}


def _table_run_ids() -> dict[str, list[str]]:
    tables = {}
    for name, specs in EXPERIMENTS.items():
        ids = [s.run_id for s in specs]
        tables[name] = ids + [r for r in _REFERENCE_RUNS.get(name, []) if r not in ids]
    return tables


# E1 = E1 runs; E2/E3/E4a also list earlier reference runs (spec section 3); E4b = E4b runs.
EXPERIMENT_TABLES: dict[str, list[str]] = _table_run_ids()


def collect_runs(root: Path, config: dict | None = None) -> pd.DataFrame:
    """Concatenate the metrics.csv summary row of every finished run (done.json present), sorted by run_id.

    Adds ``in_catalogue`` (run_id is in the experiment catalogue) and ``stale`` (the run's recorded config hash
    differs from the hash recomputed from the current config and dataset; needs ``config``, else False).
    """
    root = Path(root)
    ds = load_dataset(config) if config is not None else None
    catalogue = {s.run_id for s in ALL_RUNS}
    rows = []
    for done in sorted(root.glob("runs/*/done.json")):
        metrics = done.parent / "metrics.csv"
        if not metrics.exists():
            continue
        row = pd.read_csv(metrics)
        row["in_catalogue"] = done.parent.name in catalogue
        stale = False
        if ds is not None:
            info = read_json(done.parent / "run.json")
            spec = RunSpec(info["model"], info.get("input"), info.get("align"))
            stale = config_hash(config, spec, ds) != read_json(done).get("config_hash")
        row["stale"] = stale
        rows.append(row)
    if not rows:
        return pd.DataFrame()
    df = pd.concat(rows, ignore_index=True)
    df["align"] = df["align"].fillna("") if "align" in df else ""
    return df.sort_values("run_id").reset_index(drop=True)


def _usable(summary: pd.DataFrame) -> pd.DataFrame:
    """Rows that are catalogue runs and not stale (no-op when the flag columns are absent)."""
    keep = pd.Series(True, index=summary.index)
    if "stale" in summary:
        keep &= ~summary["stale"].astype(bool)
    if "in_catalogue" in summary:
        keep &= summary["in_catalogue"].astype(bool)
    return summary[keep]


def select_best(summary: pd.DataFrame, family: str) -> str:
    """run_id of the family's usable run with the highest inner-validation AP (never a test metric).

    Ranks by `inner_val_ap_select_mean` (seed-0 chosen candidate's inner-val AP), falling back to
    `inner_val_ap_mean` when that column is missing or NaN (older runs).
    """
    summary = _usable(summary)
    score = summary["inner_val_ap_mean"]
    if "inner_val_ap_select_mean" in summary:
        score = summary["inner_val_ap_select_mean"].fillna(score)
    sub = summary.assign(_score=score)
    sub = sub[sub["family"] == family].dropna(subset=["_score"])
    if sub.empty:
        raise ValueError(f"No finished {family} run with an inner-val selection score.")
    return str(sub.loc[sub["_score"].idxmax(), "run_id"])


def holm(pvalues) -> list[float]:
    """Holm step-down adjusted p-values (monotone, capped at 1); NaN entries stay NaN and are not counted."""
    p = np.asarray(pvalues, dtype=float)
    out = np.full(p.shape, np.nan)
    idx = np.flatnonzero(~np.isnan(p))
    order = idx[np.argsort(p[idx], kind="stable")]
    m, running = len(order), 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        out[i] = min(1.0, running)
    return out.tolist()


def _rank_biserial(diff: np.ndarray) -> float:
    """Matched-pairs rank-biserial correlation over non-zero differences; +1 when every difference is positive."""
    nz = diff[diff != 0]
    if nz.size == 0:
        return float("nan")
    ranks = rankdata(np.abs(nz))
    r_plus, r_minus = ranks[nz > 0].sum(), ranks[nz < 0].sum()
    return float((r_plus - r_minus) / (r_plus + r_minus))


def _per_subject(root: Path, run_id: str, metric: str) -> pd.Series:
    df = pd.read_csv(Path(root) / "runs" / run_id / "metrics_per_subject.csv")
    return df.set_index("subject")[metric].astype(float)


def paired_wilcoxon(root: Path, run_a: str, run_b: str, metric: str) -> dict:
    """Paired two-sided Wilcoxon test of run_b - run_a over the subjects both runs scored."""
    a, b = _per_subject(root, run_a, metric), _per_subject(root, run_b, metric)
    common = a.index.intersection(b.index)
    a, b = a.loc[common], b.loc[common]
    keep = a.notna() & b.notna()
    a, b = a[keep], b[keep]
    diff = (b - a).to_numpy(dtype=float)
    try:
        p_value = float(wilcoxon(diff, zero_method="wilcox", alternative="two-sided").pvalue)
    except ValueError as exc:
        LOGGER.warning("Wilcoxon failed for %s vs %s on %s: %s", run_a, run_b, metric, exc)
        p_value = float("nan")
    return {
        "run_a": run_a, "run_b": run_b, "metric": metric,
        "mean_a": float(a.mean()) if len(a) else float("nan"),
        "mean_b": float(b.mean()) if len(b) else float("nan"),
        "mean_diff": float(diff.mean()) if len(diff) else float("nan"),
        "wins_b": int((diff > 0).sum()), "wins_a": int((diff < 0).sum()),
        "n_subjects": int(len(diff)), "p_value": p_value,
        "median_diff": float(np.median(diff)) if len(diff) else float("nan"),
        "effect_size_rb": _rank_biserial(diff),
    }


def bootstrap_ci(root: Path, run_id: str, metrics=BOOTSTRAP_METRICS, n_boot: int = 2000,
                 seed: int = 42) -> list[dict]:
    """Subject-level percentile bootstrap 95% CI of the mean per-subject metric of one run."""
    df = pd.read_csv(Path(root) / "runs" / run_id / "metrics_per_subject.csv").set_index("subject")
    rng = np.random.default_rng(seed)
    rows = []
    for metric in metrics:
        if metric not in df:
            continue
        values = df[metric].dropna().to_numpy(dtype=float)
        if values.size == 0:
            continue
        boots = values[rng.integers(0, values.size, size=(n_boot, values.size))].mean(axis=1)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        rows.append({"run_id": run_id, "metric": metric, "subject_mean": float(values.mean()),
                     "ci_low": float(lo), "ci_high": float(hi), "n_subjects": int(values.size)})
    return rows


def planned_contrasts(root: Path, finished: set[str]) -> pd.DataFrame:
    """Paired Wilcoxon tests of CONTRASTS on WILCOXON_METRICS, Holm-corrected over the whole family."""
    rows = []
    for run_a, run_b, question in CONTRASTS:
        if run_a in finished and run_b in finished:
            rows += [{"question": question, **paired_wilcoxon(root, run_a, run_b, m)} for m in WILCOXON_METRICS]
    if not rows:
        return pd.DataFrame(columns=["question", *WILCOXON_COLUMNS])
    table = pd.DataFrame(rows)
    table["p_holm"] = holm(table["p_value"])
    return table[["question", *WILCOXON_COLUMNS]]


def _plot_f1(tables: dict[str, pd.DataFrame], path: Path) -> None:
    rows = [(name, r) for name, t in tables.items() for r in t.itertuples()]
    fig, ax = plt.subplots(figsize=(8, max(3, 0.35 * len(rows) + 1)))
    ypos = np.arange(len(rows))
    colors = {name: f"C{i}" for i, name in enumerate(tables)}
    ax.barh(ypos, [r.f1_tuned_mean for _, r in rows], xerr=[r.f1_tuned_std for _, r in rows],
            color=[colors[n] for n, _ in rows], capsize=2)
    ax.set_yticks(ypos)
    ax.set_yticklabels([f"{n}: {r.run_id}" for n, r in rows], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("F1 (tuned threshold), mean +/- std over folds")
    save_figure(fig, path)


def run(config: dict) -> None:
    """Write summary, per-experiment tables, Wilcoxon results and the F1 figure to artifacts/comparison/."""
    root = artifact_dir(config)
    out = root / "comparison"
    out.mkdir(parents=True, exist_ok=True)
    all_runs = collect_runs(root, config)
    if all_runs.empty:
        raise ValueError(f"No finished runs under {root / 'runs'}.")
    all_runs.to_csv(out / "summary.csv", index=False)
    stale = all_runs.loc[all_runs["stale"], "run_id"].tolist()
    if stale:
        LOGGER.warning("Excluding stale runs (config or dataset changed since they ran; re-run them): %s", stale)
    extra = all_runs.loc[~all_runs["in_catalogue"], "run_id"].tolist()
    if extra:
        LOGGER.warning("Excluding runs outside the experiment catalogue: %s", extra)
    summary = _usable(all_runs)
    if summary.empty:
        raise ValueError("No usable (non-stale, catalogue) runs to compare.")

    tables = {}
    for name, ids in EXPERIMENT_TABLES.items():
        table = summary[summary["run_id"].isin(ids)]
        if table.empty:
            continue
        table = table.set_index("run_id").loc[[i for i in ids if i in set(table["run_id"])]].reset_index()
        table.to_csv(out / f"{name}.csv", index=False)
        tables[name] = table

    families = set(summary["family"])
    if {"ML", "DL"} <= families:
        best_ml, best_dl = select_best(summary, "ML"), select_best(summary, "DL")
        LOGGER.info("Best ML: %s; best DL: %s (by inner_val_ap_select_mean)", best_ml, best_dl)
        wil = pd.DataFrame([paired_wilcoxon(root, best_ml, best_dl, m) for m in WILCOXON_METRICS])
        wil["p_holm"] = holm(wil["p_value"])
        wil = wil[WILCOXON_COLUMNS]
    else:
        LOGGER.warning("Only %s runs found; Wilcoxon needs both ML and DL, writing an empty wilcoxon.csv.", sorted(families))
        wil = pd.DataFrame(columns=WILCOXON_COLUMNS)
    wil.to_csv(out / "wilcoxon.csv", index=False)
    inductive = summary[summary["align"].fillna("") == ""]
    if {"ML", "DL"} <= set(inductive["family"]):
        best_ml_ind, best_dl_ind = select_best(inductive, "ML"), select_best(inductive, "DL")
        LOGGER.info("Best Inductive ML: %s; best Inductive DL: %s", best_ml_ind, best_dl_ind)
        wil_ind = pd.DataFrame([paired_wilcoxon(root, best_ml_ind, best_dl_ind, m) for m in WILCOXON_METRICS])
        wil_ind["p_holm"] = holm(wil_ind["p_value"])
        wil_ind = wil_ind[WILCOXON_COLUMNS]
    else:
        wil_ind = pd.DataFrame(columns=WILCOXON_COLUMNS)
    wil_ind.to_csv(out / "wilcoxon_inductive.csv", index=False)

    tradeoff_cols = [
        c for c in (
            "run_id", "model", "family", "input", "align", "n_params", "n_seeds",
            "fit_seconds_mean", "fit_seconds_std", "inner_val_ap_select_mean",
            "roc_auc_mean", "average_precision_mean", "f1_mean", "f1_tuned_mean",
            "f1_subjnorm_mean", "balanced_accuracy_tuned_mean", "balanced_accuracy_subjnorm_mean",
        ) if c in summary.columns
    ]
    sort_col = "average_precision_mean" if "average_precision_mean" in summary.columns else "run_id"
    summary[tradeoff_cols].sort_values(sort_col, ascending=(sort_col == "run_id")).to_csv(
        out / "tradeoffs.csv", index=False
    )
    finished = set(summary["run_id"])
    planned_contrasts(root, finished).to_csv(out / "wilcoxon_contrasts.csv", index=False)
    ci = [row for run_id in sorted(finished) for row in bootstrap_ci(root, run_id)]
    pd.DataFrame(ci, columns=["run_id", "metric", "subject_mean", "ci_low", "ci_high", "n_subjects"]).to_csv(
        out / "bootstrap_ci.csv", index=False)
    _plot_f1(tables, out / "f1_tuned_by_experiment.png")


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
