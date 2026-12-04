"""Shared configuration, provenance, and memory-mapped artifact loading."""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "config.yaml"
LOGGER = logging.getLogger("oddball")


def setup_logging():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)


def load_config(path=DEFAULT_CONFIG):
    with Path(path).open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    p = config["preprocessing"]
    if not 0 < p["l_freq"] < p["h_freq"] < p["sfreq"] / 2:
        raise ValueError("Require 0 < l_freq < h_freq < output Nyquist frequency.")
    if not p["tmin"] <= p["baseline"][0] <= p["baseline"][1] <= 0 <= p["tmax"]:
        raise ValueError("Baseline must lie inside the epoch and end at/before stimulus onset.")
    for key in ("window", "p300_window"):
        lo, hi = config["features"][key]
        if not p["tmin"] <= lo < hi <= p["tmax"]:
            raise ValueError(f"features.{key} must lie inside the epoch.")
    if config["training"]["cv_folds"] < 2 or config["features"]["batch_size"] < 1:
        raise ValueError("Need at least two CV folds and a positive batch size.")
    priors = config["training"]["lda_priors"]
    if len(priors) != 2 or min(priors) <= 0 or not np.isclose(sum(priors), 1):
        raise ValueError("lda_priors must contain two positive probabilities summing to one.")
    ica = p["ica"]
    if ica["enabled"] and not p["l_freq"] <= ica["fit_highpass"] < p["h_freq"]:
        raise ValueError("ICA fit high-pass must lie within the preprocessing passband.")
    training = config["training"]
    # Keep older user configs runnable without changing the EEG/feature schema.
    training.setdefault("device", "auto")
    training.setdefault("max_iter", 2000)
    diagnostics = training.setdefault("diagnostics", {})
    diagnostics.setdefault("enabled", True)
    diagnostics.setdefault("fractions", [0.33, 0.66, 1.0])
    diagnostics.setdefault("logistic_max_iter", 300)
    if training["device"] not in {"cpu", "gpu", "auto"}:
        raise ValueError("training.device must be auto, cpu or gpu")
    if not diagnostics["fractions"] or not all(0 < f <= 1 for f in diagnostics["fractions"]):
        raise ValueError("Diagnostic fractions must lie in (0, 1].")
    if training["rf_estimators"] < 1 or training["max_iter"] < 1 or diagnostics["logistic_max_iter"] < 1:
        raise ValueError("Tree/iteration limits must be positive.")
    qc = config.setdefault("qc", {})
    for key, value in {"enabled": True, "detail_subjects": ["sub-01"], "trace_seconds": 10., "psd_seconds": 60.}.items():
        qc.setdefault(key, value)
    if not isinstance(qc["detail_subjects"], list):
        raise ValueError("qc.detail_subjects must be a list of subject IDs")
    if min(config["qc"]["trace_seconds"], config["qc"]["psd_seconds"]) <= 0:
        raise ValueError("QC trace/PSD durations must be positive.")
    xdawn = config.setdefault("xdawn", {})
    xdawn.setdefault("n_components", 4)
    xdawn.setdefault("reg", 0.1)
    xdawn.setdefault("logistic_c", 1.0)
    xdawn.setdefault("tune_threshold", True)
    dl = config.setdefault("deep_learning", {})
    dl.setdefault("device", "auto")
    dl.setdefault("batch_size", 64)
    dl.setdefault("max_epochs", 60)
    dl.setdefault("patience", 10)
    dl.setdefault("learning_rate", 1e-3)
    dl.setdefault("weight_decay", 1e-4)
    dl.setdefault("val_fraction", 0.2)
    dl.setdefault("dropout", 0.25)
    dl.setdefault("loss", "weighted_bce")
    dl.setdefault("focal_gamma", 2.0)
    dl.setdefault("tune_threshold", True)
    dl.setdefault("num_workers", 0)
    dl.setdefault("mlp", {"hidden_dims": [256, 64]})
    dl.setdefault("eegnet", {"f1": 8, "d": 2, "f2": 16, "kern_length": 125})
    dl.setdefault("shallow_convnet", {
        "n_filters_time": 40, "n_filters_spat": 40, "filter_time_length": 25,
        "pool_time_length": 75, "pool_time_stride": 15,
    })
    mapping = config.setdefault("mapping", {})
    mapping.setdefault("windows", {"N1_P2": [0.1, 0.2], "N2": [0.2, 0.3], "P300": [0.3, 0.6], "Late": [0.6, 0.8]})
    return config


def deep_merge(base, overrides):
    """Return a new dict: base with nested overrides applied; neither input is mutated."""
    out = copy.deepcopy(base)
    for key, value in (overrides or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def model_grid(config, model_key):
    """Candidate override dicts for a model; [{}] (the base config) when tuning is off or the grid is empty."""
    tuning = config.get("tuning") or {}
    if not tuning.get("enabled", False):
        return [{}]
    grid = (tuning.get("grids") or {}).get(model_key) or []
    return copy.deepcopy(list(grid)) or [{}]


def artifact_dir(config):
    path = Path(config["paths"]["artifacts"]).expanduser()
    path.mkdir(parents=True, exist_ok=True)
    return path


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def write_json(path, value):
    """Replace a JSON file only after the entire new value has been written."""
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def package_versions():
    packages = ["numpy", "scipy", "mne", "scikit-learn", "PyWavelets", "huggingface_hub", "torch", "cuml-cu12", "cupy-cuda12x"]
    result = {}
    for package in packages:
        try:
            result[package] = version(package)
        except PackageNotFoundError:
            result[package] = "unavailable"
    return result


def load_epochs(directory):
    """Require a completed consolidation and validate its channel/time schema."""
    directory = Path(directory)
    meta = read_json(directory / "metadata.json")
    x = np.load(directory / "X.npy", mmap_mode="r", allow_pickle=False)
    y = np.load(directory / "y.npy", mmap_mode="r", allow_pickle=False)
    groups = np.load(directory / "groups.npy", mmap_mode="r", allow_pickle=False)
    channels = np.load(directory / "ch_names.npy", allow_pickle=False)
    times = np.load(directory / "times.npy", allow_pickle=False)
    if x.ndim != 3 or y.shape != (len(x),) or groups.shape != y.shape:
        raise ValueError("Epoch arrays have inconsistent shapes.")
    if x.shape[1:] != (len(channels), len(times)) or list(x.shape) != meta["shape"]:
        raise ValueError("Epoch schema does not match metadata.")
    if len(set(channels)) != len(channels) or not np.isfinite(times).all() or meta["units"] != "V":
        raise ValueError("Require unique channel names, finite times, and EEG in volts.")
    if set(np.unique(y)) != {0, 1} or set(np.unique(groups)) != set(meta["subjects"]):
        raise ValueError("Require binary labels and the recorded subject identities.")
    if not np.allclose(np.diff(times), 1 / meta["sfreq"], atol=1e-9):
        raise ValueError("Time grid and saved sampling frequency disagree.")
    if any(set(np.unique(y[groups == subject])) != {0, 1} for subject in np.unique(groups)):
        raise ValueError("Each subject must retain both classes for subject-level averaging.")
    return x, y, groups, channels, times, meta
