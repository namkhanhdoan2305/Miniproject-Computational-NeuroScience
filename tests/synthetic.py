"""Small synthetic Dataset factory for offline tests."""

from __future__ import annotations

import numpy as np

from src.data import Dataset

FEATURE_NAMES = [
    "Fz__p300_mean_uv",
    "Fz__log10_power_delta",
    "Fz__spectral_entropy",
    "Pz__p300_peak_uv",
    "Pz__log10_power_theta",
    "Pz__wavelet_A4_std_uv",
    "Midline_Fz_Cz_Pz__p300_mean_uv",
    "Cz__shannon_entropy",
]


def make_dataset(n_subjects=6, trials_per_subject=60, n_channels=4, target_rate=0.2, seed=0) -> Dataset:
    rng = np.random.default_rng(seed)
    channels = np.array(["Fz", "Cz", "Pz", "Oz"][:n_channels])
    times = np.arange(251) / 250
    n = n_subjects * trials_per_subject
    groups = np.repeat([f"S{i + 1:02d}" for i in range(n_subjects)], trials_per_subject)
    y = np.zeros(n, dtype=np.int8)
    n_target = max(2, int(round(trials_per_subject * target_rate)))
    for s in range(n_subjects):
        y[s * trials_per_subject : s * trials_per_subject + n_target] = 1
    epochs = rng.normal(0.0, 5.0, size=(n, n_channels, len(times))).astype(np.float32)
    bump = 8.0 * np.exp(-0.5 * ((times - 0.4) / 0.05) ** 2)
    pz = int(np.where(channels == "Pz")[0][0])
    epochs[y == 1, pz, :] += bump.astype(np.float32)
    features = rng.normal(size=(n, len(FEATURE_NAMES))).astype(np.float32)
    features[:, FEATURE_NAMES.index("Pz__p300_peak_uv")] += 2.0 * y
    return Dataset(
        epochs=epochs,
        features=features,
        feature_names=np.array(FEATURE_NAMES),
        y=y,
        groups=groups,
        channels=channels,
        times=times,
        sfreq=250.0,
    )
