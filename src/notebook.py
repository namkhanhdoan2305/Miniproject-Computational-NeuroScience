"""Helpers for the executable English E0-E6 notebook (notebooks/main.ipynb)."""
from pathlib import Path
import subprocess
import sys

import os

import numpy as np
import pandas as pd

from .common import read_json

# ---------------------------------------------------------------------------
# Helpers for notebooks/main.ipynb (unified runs under artifacts/runs and artifacts/comparison)
# ---------------------------------------------------------------------------
EXPERIMENT_COLUMNS = ["run_id", "f1_mean", "f1_tuned_mean", "f1_subjnorm_mean", "balanced_accuracy_tuned_mean",
                      "balanced_accuracy_subjnorm_mean", "roc_auc_mean", "average_precision_mean", "inner_val_ap_mean"]


def experiment_columns(frame):
    """EXPERIMENT_COLUMNS present in ``frame``, with ``n_seeds`` and each ``<metric>_seed_std`` next to its metric."""
    columns = ["run_id"]
    for column in EXPERIMENT_COLUMNS[1:]:
        if column in frame.columns:
            columns.append(column)
        std = column.removesuffix("_mean") + "_seed_std"
        if std in frame.columns:
            columns.append(std)
    if "n_seeds" in frame.columns:
        columns.insert(1, "n_seeds")
    return [c for c in columns if c in frame.columns]


def _git(*arguments, cwd=None):
    subprocess.run(["git", *arguments], check=True, cwd=cwd)


def _in_kaggle() -> bool:
    return Path("/kaggle/working").exists()


def setup_environment(repo_url, ref="main"):
    """Return (repo_dir, artifacts_dir, raw_dir) for Colab, Kaggle or a local checkout.

    On Colab/Kaggle the repo is cloned when absent and pinned to ``ref`` (branch, tag or commit); it is never pulled.
    """
    in_colab = "google.colab" in sys.modules
    in_kaggle = _in_kaggle()
    name = repo_url.rstrip("/").removesuffix(".git").rsplit("/", 1)[-1]
    if in_colab:
        from google.colab import drive
        drive.mount("/content/drive")
        repo = Path("/content") / name
        artifacts, raw = Path("/content/drive/MyDrive/oddball_artifacts"), Path("/content/temp_raw")
    elif in_kaggle:
        repo = Path("/kaggle/working") / name
        artifacts, raw = Path("/kaggle/working/oddball_artifacts"), Path("/kaggle/temp/temp_raw")
    else:
        repo = Path.cwd()
        artifacts, raw = repo / "artifacts", repo / "temp_raw"
    if in_colab or in_kaggle:
        if not repo.exists():
            _git("clone", repo_url, str(repo))
            _git("checkout", ref, cwd=repo)
        elif (repo / ".git").exists():
            _git("fetch", "--all", "--tags", cwd=repo)
            _git("checkout", ref, cwd=repo)
        os.chdir(repo)
    artifacts.mkdir(parents=True, exist_ok=True)
    print(f"Repo: {repo}\nArtifacts: {artifacts}\nRaw: {raw}")
    return repo, artifacts, raw


def run_module(module, *args, artifacts):
    """Run ``python -m <module> --artifacts <artifacts> *args``, streaming output; raise on failure."""
    command = [sys.executable, "-m", module, "--artifacts", str(artifacts), *map(str, args)]
    print(">>>", " ".join(command), flush=True)
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in process.stdout:
        print(line, end="", flush=True)
    code = process.wait()
    if code != 0:
        raise subprocess.CalledProcessError(code, command)


def _tuned_first(frame):
    """Order columns so each default metric sits next to its _tuned counterpart."""
    ordered = []
    for column in frame.columns:
        if column in ordered:
            continue
        ordered.append(column)
        tuned = column.replace("_mean", "_tuned_mean") if column.endswith("_mean") else column + "_tuned"
        if tuned in frame.columns and tuned not in ordered:
            ordered.append(tuned)
    return frame[ordered]


def show_run(artifacts, run_id):
    """Display summary and per-fold tables (default and _tuned side by side) plus figures of one run."""
    from IPython.display import Image, Markdown, display
    run = Path(artifacts) / "runs" / run_id
    display(Markdown(f"### Run `{run_id}`"))
    for filename, title in [("metrics.csv", "Summary"), ("metrics_per_fold.csv", "Per fold")]:
        path = run / filename
        if path.exists():
            display(Markdown(f"**{title}**"))
            display(_tuned_first(pd.read_csv(path)).round(4))
        else:
            print("Missing:", path)
    figures = sorted(run.glob("*.png")) + sorted((run / "figures").glob("*.png")) + sorted((run / "xai").glob("*.png"))
    for figure in figures:
        display(Markdown(f"`{figure.relative_to(run)}`"))
        display(Image(filename=str(figure)))


ALGORITHM_COLUMNS = ["run_id", "input", "align", "n_seeds", "inner_val_ap_select_mean", "roc_auc_mean",
                     "average_precision_mean", "balanced_accuracy_tuned_mean", "balanced_accuracy_subjnorm_mean",
                     "f1_mean", "f1_tuned_mean", "f1_subjnorm_mean"]


RUN_FIGURE_CAPTIONS = {
    "performance.png": "ROC and precision-recall curves per outer fold, confusion matrices at the default and the "
                       "tuned threshold, and the score distribution of Standard and Target test trials.",
    "per_subject.png": "Result of every test subject (sorted) and of every outer fold.",
    "learning_curves.png": "Training curves: loss on the training and inner-validation subjects, and "
                           "inner-validation average precision per epoch.",
}


def show_algorithm(artifacts, algorithm):
    """One algorithm's results: what it is, a table of all its runs, then the figures of every run.

    Figures are drawn from the saved CSVs on first use (src.run_figures); nothing is retrained.
    """
    from IPython.display import Image, Markdown, display

    from .models.registry import get_spec
    from .run_figures import algorithm_runs, make_run_figures
    root = Path(artifacts)
    spec = get_spec(algorithm)
    display(Markdown(f"### {spec.name} (`{algorithm}`, {spec.family})"))
    run_ids = algorithm_runs(root, algorithm)
    if not run_ids:
        print(f"No finished run of {algorithm} under {root / 'runs'}")
        return
    table = pd.concat([pd.read_csv(root / "runs" / r / "metrics.csv") for r in run_ids], ignore_index=True)
    display(table[[c for c in ALGORITHM_COLUMNS if c in table.columns]].round(4))
    for run_id in run_ids:
        display(Markdown(f"#### `{run_id}`"))
        for figure in make_run_figures(root / "runs" / run_id):
            display(Markdown(RUN_FIGURE_CAPTIONS.get(figure.name, "")))
            display(Image(filename=str(figure)))


def show_algorithms_overview(artifacts):
    """Best run of each algorithm side by side (selected on inner-validation AP)."""
    from IPython.display import Image, Markdown, display

    from .run_figures import plot_algorithms_overview
    root = Path(artifacts)
    (root / "comparison").mkdir(exist_ok=True)
    path = root / "comparison" / "algorithms_overview.png"
    best = plot_algorithms_overview(root, path)
    display(Markdown("### All algorithms: best run of each"))
    display(pd.DataFrame({"algorithm": list(best), "best_run": list(best.values())}))
    display(Image(filename=str(path)))


COMPARISON_CAPTIONS = {
    "roc_pr": "ROC and precision-recall curves of the best run of each algorithm (mean over outer folds, band = +/- 1 SD).",
    "confusion": "Confusion matrices of the best run of each algorithm at the tuned threshold.",
    "scatter": "Best ML vs best DL run, one point per test subject.",
    "training": "Training curves of the deep models (mean +/- SD over outer folds).",
    "spatial_filters": "Spatial filters learned by the first EEGNet layer (fold 1), drawn on the scalp.",
    "f1": "F1 at the tuned threshold of every run, grouped by experiment.",
}


def show_comparison_figures(artifacts, *names):
    """Draw the cross-algorithm figures from saved outputs and display the requested ones (see COMPARISON_CAPTIONS)."""
    from IPython.display import Image, Markdown, display

    from .run_figures import make_comparison_figures
    root = Path(artifacts)
    made = make_comparison_figures(root)
    made["f1"] = root / "comparison" / "f1_tuned_by_experiment.png"
    for name in names:
        path = made.get(name)
        if path is None or not path.exists():
            print(f"{name}: not available yet")
            continue
        display(Markdown(COMPARISON_CAPTIONS[name]))
        display(Image(filename=str(path)))


def show_tradeoffs(artifacts):
    """Display inductive (zero-calibration) Wilcoxon results, operational trade-offs table and calibration/SNR plots."""
    from IPython.display import Image, Markdown, display

    from .run_figures import plot_tradeoffs_and_calibration
    root = Path(artifacts)
    ind_path = root / "comparison" / "wilcoxon_inductive.csv"
    if ind_path.exists() and len(pd.read_csv(ind_path)):
        display(Markdown("### Strictly inductive comparison (no Euclidean Alignment): best ML vs best DL"))
        display(pd.read_csv(ind_path).round(4))
    tr_path = root / "comparison" / "tradeoffs.csv"
    if tr_path.exists():
        display(Markdown("### Operational trade-offs (compute cost, model size and accuracy)"))
        display(pd.read_csv(tr_path).round(4))
    fig_path = root / "comparison" / "tradeoffs_and_calibration.png"
    plot_tradeoffs_and_calibration(root, fig_path)
    if fig_path.exists():
        display(Markdown("Compute-vs-AP frontier, probability calibration curves and per-subject P300 SNR error analysis."))
        display(Image(filename=str(fig_path)))


def show_osl_analysis(artifacts):
    """Display OSL-ephys GESD quality control and OSL-dynamics HMM brain-state mapping outputs."""
    from IPython.display import Image, Markdown, display

    root = Path(artifacts) / "osl"
    if not root.exists():
        print("OSL outputs not found under", root)
        return
    state_csv = root / "osl_state_summary.csv"
    if state_csv.exists():
        display(Markdown("### OSL-dynamics HMM brain-state summary"))
        display(pd.read_csv(state_csv).round(4))
    for name, caption in (
        ("osl_gesd_qc.png", "OSL-ephys Generalized ESD (GESD) post-preprocessing trial and channel outlier diagnostics."),
        ("osl_state_topographies.png", "OSL-dynamics HMM inferred brain states: scalp mean activation, relative variance and transition matrix."),
        ("osl_evoked_state_dynamics.png", "Stimulus-locked dynamic brain-state recruitment (Target vs Standard posterior state probabilities)."),
    ):
        path = root / name
        if path.exists():
            display(Markdown(caption))
            display(Image(filename=str(path)))


def pack_results(artifacts, name="oddball_results.zip"):
    """Zip every result file (CSV, JSON, figures, models) next to the artifacts folder; skips the epoch arrays."""
    import zipfile
    root = Path(artifacts)
    target = root.parent / name
    keep = {".csv", ".json", ".png", ".html", ".pt"}
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(root.rglob("*")):
            if path.is_file() and path.suffix in keep and "partial" not in path.parts:
                archive.write(path, path.relative_to(root.parent))
    print(f"Saved {target} ({target.stat().st_size / 1e6:.1f} MB)")
    return target


def show_experiment(artifacts, name):
    """Display the comparison table comparison/<name>.csv with default and tuned columns."""
    from IPython.display import Markdown, display
    path = Path(artifacts) / "comparison" / f"{name}.csv"
    if not path.exists():
        print("Missing:", path)
        return
    frame = pd.read_csv(path)
    display(Markdown(f"### {name}"))
    display(frame[experiment_columns(frame)].round(4))


def explain_run_ids(artifacts, default=("lda__erp_bins", "eegnet")):
    """Run ids for E6: ``lda__erp_bins`` plus the best E4b run (highest inner_val_ap_select_mean; never the MLP).

    Only runs with a done.json are returned; falls back to ``default`` when no E4b run can be selected.
    """
    root = Path(artifacts)
    ids = [default[0]]
    summary = root / "comparison" / "summary.csv"
    best = default[1]
    if summary.exists():
        from .compare import select_best
        from .experiments import EXPERIMENTS
        table = pd.read_csv(summary)
        try:
            best = select_best(table[table["run_id"].isin([r.run_id for r in EXPERIMENTS["E4b"]])], "DL")
        except (ValueError, KeyError):
            pass
    ids.append(best)
    return [r for r in dict.fromkeys(ids) if (root / "runs" / r / "done.json").exists()]


def _figures(directory, names=None):
    from IPython.display import Image, Markdown, display
    paths = [Path(directory) / n for n in names] if names else sorted(Path(directory).glob("*.png"))
    for path in paths:
        if path.exists():
            display(Markdown(f"`{path.name}`"))
            display(Image(filename=str(path)))


def show_dataset_summary(artifacts):
    """Print cohort counts from metadata.json/y/groups/ch_names and show the dataset overview figure."""
    root = Path(artifacts)
    meta = read_json(root / "metadata.json")
    y = np.load(root / "y.npy", mmap_mode="r", allow_pickle=False)
    groups = np.load(root / "groups.npy", mmap_mode="r", allow_pickle=False)
    channels = np.load(root / "ch_names.npy", allow_pickle=False)
    n_target = int((y == 1).sum())
    print(f"Subjects: {len(np.unique(groups))}\nTrials: {len(y)}\n"
          f"Standard: {len(y) - n_target}\nTarget: {n_target} ({n_target / max(len(y), 1):.1%})\n"
          f"Channels: {len(channels)}\nSampling rate: {meta.get('sfreq', 'n/a')} Hz\n"
          f"Epoch array shape: {tuple(meta.get('shape', []))}")
    _ensure_descriptive_figures(root)
    _figures(root, ["dataset_overview.png"])


# (file name, caption) of the recording-level QC figures, in reading order: raw -> filtered -> ICA -> epochs.
PREPROCESSING_FIGURES = (
    ("raw_filtered_ica_traces.png", "Before vs after: the same 10 s of signal raw, after notch + band-pass + "
                                    "resampling, and after ICA eye-artifact removal."),
    ("psd_before_after.png", "Before vs after: power spectrum of the same segment at each stage "
                             "(50 Hz line noise and out-of-band power removed)."),
    ("channel_quality.png", "Raw channel quality (heuristic flags)."),
    ("ica_eog_scores.png", "ICA: correlation of every component with the frontal EOG proxies (Fp1, Fp2); "
                           "components above threshold are removed."),
    ("ica_sources.png", "ICA: time courses of the removed components."),
    ("erp_stages_matched_trials.png", "Before vs after: Target and Standard ERPs on the same trials at each stage."),
    ("event_retention.png", "Trials kept after epoching and amplitude rejection."),
    ("single_trial_heatmap.png", "After preprocessing: single trials at a midline channel."),
    ("p300_topography.png", "After preprocessing: scalp map of the P300 window."),
)


def show_preprocessing(artifacts, subject=None, recording=0):
    """Before/after preprocessing figures of one QC subject, then the cohort-level processed data figures."""
    from IPython.display import Image, Markdown, display
    root = Path(artifacts)
    recordings = sorted(p for p in root.glob(f"qc/{subject or '*'}/*") if p.is_dir())
    if recordings:
        qc_dir = recordings[min(recording, len(recordings) - 1)]
        display(Markdown(f"**Recording `{qc_dir.parent.name}/{qc_dir.name}`**"))
        for name, caption in PREPROCESSING_FIGURES:
            if (qc_dir / name).exists():
                display(Markdown(caption))
                display(Image(filename=str(qc_dir / name)))
        for path in sorted(qc_dir.glob("ica_components_*.png"))[:1]:
            display(Markdown("ICA: scalp maps of the components."))
            display(Image(filename=str(path)))
    else:
        print("No QC figures found (they are written while the raw files of qc.detail_subjects are available).")
    _ensure_descriptive_figures(root)
    for name, caption in (("processed_trial_examples.png", "After preprocessing: example epochs of each class."),
                          ("grand_average_erp.png", "After preprocessing: grand-average ERP over all subjects "
                                                    "(Target vs Standard, P300 window shaded).")):
        if (root / name).exists():
            display(Markdown(caption))
            display(Image(filename=str(root / name)))


def train_algorithm(artifacts, algorithm, device="auto"):
    """Run the cross-validation of every catalogue run of one algorithm (input sets and EA variants).

    Finished runs with a matching config hash are reused, and an interrupted run continues at its next fold.
    """
    from .experiments import ALL_RUNS
    specs = [s for s in ALL_RUNS if s.model == algorithm]
    if not specs:
        raise KeyError(f"No catalogue run for {algorithm!r}")
    for spec in specs:
        args = ["--model", spec.model]
        if spec.input:
            args += ["--input", spec.input]
        if spec.align:
            args += ["--align", spec.align]
        run_module("src.run", *args, "--device", device, artifacts=artifacts)


def show_feature_summary(artifacts):
    """Print the handcrafted feature count and a few names from feature_metadata.json/feature_names.npy."""
    root = Path(artifacts)
    info = read_json(root / "feature_metadata.json")
    names = np.load(root / "feature_names.npy", allow_pickle=False)
    shape = info.get("shape", [None, len(names)])
    print(f"Feature matrix: {shape[0]} trials x {shape[1]} features")
    from IPython.display import display
    from .features import load_features
    x, y, _, names, _ = load_features(root)
    table = feature_separability(np.asarray(x), np.asarray(y), names)
    groups = table.groupby("group").agg(n_features=("feature", "size"), max_abs_auc_minus_half=("auc_distance", "max"))
    print("\nFeature groups (best |AUC - 0.5| of a single feature, all trials pooled; descriptive only, "
          "never used for model selection):")
    display(groups.sort_values("max_abs_auc_minus_half", ascending=False).round(3))
    print("Top 15 single features separating Target from Standard (AUC > 0.5: larger for Target):")
    display(table.head(15)[["feature", "group", "auc"]].round(3).reset_index(drop=True))
    if not (root / "feature_distributions.png").exists():
        from .common import load_config
        from .visualize import plot_distributions
        try:
            plot_distributions(root, load_config()["visualization"])
        except ValueError as exc:  # configured features missing (e.g. a reduced feature set)
            print(f"feature_distributions.png skipped: {exc}")
    _figures(root, ["feature_distributions.png"])


FEATURE_GROUPS = (("p300_", "P300 window"), ("log10_power_", "band power"), ("wavelet", "wavelet"),
                  ("entropy", "entropy"))


def feature_group(name: str) -> str:
    """Coarse family of a '<channel>__<suffix>' feature name."""
    suffix = str(name).split("__", 1)[-1]
    for key, label in FEATURE_GROUPS:
        if suffix.startswith(key) or key in suffix:
            return label
    return "statistical"


def feature_separability(x: np.ndarray, y: np.ndarray, names) -> pd.DataFrame:
    """Per-feature ROC-AUC of Target vs Standard (Mann-Whitney ranks), sorted by |AUC - 0.5|."""
    from scipy.stats import rankdata
    y = np.asarray(y).astype(bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    ranks = rankdata(np.nan_to_num(np.asarray(x, dtype=np.float64)), axis=0)
    auc = (ranks[y].sum(axis=0) - n1 * (n1 + 1) / 2) / max(n1 * n0, 1)
    table = pd.DataFrame({"feature": [str(n) for n in names], "auc": auc})
    table["group"] = table.feature.map(feature_group)
    table["auc_distance"] = (table.auc - 0.5).abs()
    return table.sort_values("auc_distance", ascending=False, kind="stable").reset_index(drop=True)


def _ensure_descriptive_figures(root: Path) -> None:
    """Draw the dataset overview and grand-average ERP now if src.mapping has not produced them yet."""
    if (root / "dataset_overview.png").exists() and (root / "grand_average_erp.png").exists():
        return
    from .common import load_config
    from .data_overview import export_data_overview
    from .visualize import plot_erp
    config = load_config()
    p300 = tuple(config["features"]["p300_window"])
    if not (root / "dataset_overview.png").exists():
        export_data_overview(root, p300)
    if not (root / "grand_average_erp.png").exists():
        plot_erp(root, root / "grand_average_erp.png", config["visualization"]["channels"], p300)
