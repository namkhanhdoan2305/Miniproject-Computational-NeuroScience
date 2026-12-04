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
EXPERIMENT_COLUMNS = ["run_id", "f1_mean", "f1_tuned_mean", "balanced_accuracy_tuned_mean",
                      "roc_auc_mean", "average_precision_mean", "inner_val_ap_mean"]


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


def setup_environment(repo_url, ref="main"):
    """Return (repo_dir, artifacts_dir, raw_dir) for Colab, Kaggle or a local checkout.

    On Colab/Kaggle the repo is cloned when absent and pinned to ``ref`` (branch, tag or commit); it is never pulled.
    """
    in_colab = "google.colab" in sys.modules
    in_kaggle = Path("/kaggle/working").exists()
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
        else:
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
    for figure in sorted(run.glob("*.png")) + sorted((run / "xai").glob("*.png")):
        display(Markdown(f"`{figure.relative_to(run)}`"))
        display(Image(filename=str(figure)))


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
    """Print cohort counts from metadata.json/y/groups/ch_names and show dataset figures; QC is optional."""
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
    _figures(root, ["dataset_overview.png", "processed_trial_examples.png", "grand_average_erp.png", "erp_sub01_check.png"])
    qc = sorted(root.glob("qc/*/*.png")) + sorted(root.glob("qc/*/*/*.png"))
    if qc:
        from IPython.display import Image, Markdown, display
        for path in qc[:12]:
            display(Markdown(f"`{path.relative_to(root)}`"))
            display(Image(filename=str(path)))
    else:
        print("No QC figures found (QC is optional and was not generated).")


def show_feature_summary(artifacts):
    """Print the handcrafted feature count and a few names from feature_metadata.json/feature_names.npy."""
    root = Path(artifacts)
    info = read_json(root / "feature_metadata.json")
    names = np.load(root / "feature_names.npy", allow_pickle=False)
    shape = info.get("shape", [None, len(names)])
    print(f"Feature matrix: {shape[0]} trials x {shape[1]} features")
    print("Examples:", ", ".join(map(str, names[:5])))
    _figures(root, ["feature_distributions.png"])
