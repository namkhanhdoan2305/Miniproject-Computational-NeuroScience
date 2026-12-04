"""Unified dataset loading and model-input representations for the CV engine."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.linalg import eigh

from .common import artifact_dir, load_epochs
from .features import load_features
from .thresholding import slice_feature_window

INPUT_KINDS = ("features", "features_p300", "features_p300_power", "erp_bins", "epochs")


@dataclass(frozen=True)
class Dataset:
    """Epochs in microvolts (N, C, T), optional handcrafted features and metadata."""

    epochs: np.ndarray
    features: np.ndarray | None
    feature_names: np.ndarray | None
    y: np.ndarray
    groups: np.ndarray
    channels: np.ndarray
    times: np.ndarray
    sfreq: float


def load_dataset(config: dict) -> Dataset:
    """Load epochs (windowed, in uV) and, when present, handcrafted features."""
    directory = artifact_dir(config)
    x, y, groups, channels, times, meta = load_epochs(directory)
    sfreq = float(meta["sfreq"])
    epochs, win_times = slice_feature_window(x, times, sfreq, config["features"]["window"])
    epochs = (epochs * 1e6).astype(np.float32)
    features = names = None
    if (Path(directory) / "features.npy").exists():
        values, fy, fgroups, names, _ = load_features(directory)
        if not np.array_equal(np.asarray(fy), np.asarray(y)) or not np.array_equal(
            np.asarray(fgroups), np.asarray(groups)
        ):
            raise ValueError("Labels or groups disagree between epochs and features.")
        features = np.asarray(values, dtype=np.float32)
    return Dataset(
        epochs=epochs,
        features=features,
        feature_names=names,
        y=np.asarray(y).astype(np.int8),
        groups=np.asarray(groups).astype(str),
        channels=np.asarray(channels),
        times=np.asarray(win_times),
        sfreq=sfreq,
    )


def erp_bins(epochs: np.ndarray, times: np.ndarray, bin_ms: float = 50.0) -> np.ndarray:
    """Mean amplitude per [t0, t0+bin) segment; returns (N, C * n_bins), channel-major."""
    step = bin_ms / 1000.0
    eps = 1e-9
    columns = []
    t0 = float(times[0])
    end = float(times[-1]) + _dt(times)  # right edge of the sampled grid
    while t0 + step <= end + eps:
        mask = (times >= t0 - eps) & (times < t0 + step - eps)
        if not mask.any():
            break
        columns.append(epochs[..., mask].mean(axis=-1))  # (N, C)
        t0 += step
    stacked = np.stack(columns, axis=-1)  # (N, C, n_bins)
    return stacked.reshape(len(epochs), -1).astype(np.float32)


def euclidean_align(epochs: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Per-subject Euclidean Alignment: X <- R_s^{-1/2} X, R_s = mean_i(X_i X_i^T / T).

    Labels are not used. Computed in float64 with a small ridge; returns float32.
    """
    x = np.asarray(epochs, dtype=np.float64)
    groups = np.asarray(groups)
    out = np.empty(x.shape, dtype=np.float32)
    n_channels, n_times = x.shape[1], x.shape[2]
    for subject in np.unique(groups):
        idx = np.flatnonzero(groups == subject)
        xs = x[idx]
        r = np.einsum("nct,ndt->cd", xs, xs) / (len(idx) * n_times)
        r = (r + r.T) / 2.0
        r += 1e-10 * np.trace(r) / n_channels * np.eye(n_channels)
        vals, vecs = eigh(r)
        inv_sqrt = (vecs / np.sqrt(np.clip(vals, 1e-300, None))) @ vecs.T
        out[idx] = np.einsum("cd,ndt->nct", inv_sqrt, xs).astype(np.float32)
    return out


def _dt(times: np.ndarray) -> float:
    return float(np.median(np.diff(times))) if len(times) > 1 else 0.0


def _select_features(ds: Dataset, prefixes: tuple[str, ...]) -> np.ndarray:
    if ds.features is None or ds.feature_names is None:
        raise ValueError("Dataset has no handcrafted features.")
    suffixes = [str(n).split("__", 1)[-1] for n in ds.feature_names]
    keep = [i for i, s in enumerate(suffixes) if s.startswith(prefixes)]
    if not keep:
        raise ValueError(f"No features match prefixes {prefixes}.")
    return np.asarray(ds.features[:, keep], dtype=np.float32)


def build_input(ds: Dataset, kind: str, align: str | None = None) -> np.ndarray:
    """Return the model input array for an input kind."""
    if kind not in INPUT_KINDS:
        raise ValueError(f"Unknown input kind {kind!r}; expected one of {INPUT_KINDS}.")
    if align not in (None, "ea"):
        raise ValueError(f"Unknown align {align!r}; expected None or 'ea'.")
    if align == "ea":
        if kind.startswith("features"):
            raise ValueError("Euclidean alignment needs epochs; not valid for handcrafted features.")
        ds = dataclasses.replace(ds, epochs=euclidean_align(ds.epochs, ds.groups))
    if kind == "features":
        return _select_features(ds, ("",))
    if kind == "features_p300":
        return _select_features(ds, ("p300_",))
    if kind == "features_p300_power":
        return _select_features(ds, ("p300_", "log10_power_"))
    if kind == "erp_bins":
        return erp_bins(ds.epochs, ds.times)
    return np.asarray(ds.epochs, dtype=np.float32)
