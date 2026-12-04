"""Shared fair inner-subject splitting, window slicing, and threshold tuning for ML & DL."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score, balanced_accuracy_score, precision_recall_curve


def slice_feature_window(x, times, sfreq, window):
    """Slice epochs (N, C, T) to the exact temporal window used by handcrafted features."""
    times = np.asarray(times, dtype=np.float64)
    epsilon = 1e-9 / float(sfreq)
    mask = (times >= window[0] - epsilon) & (times <= window[1] + epsilon)
    if int(mask.sum()) < 8:
        raise ValueError(f"Insufficient samples in window {window}: found {int(mask.sum())}.")
    return np.asarray(x[..., mask], dtype=np.float32), times[mask]


def split_inner_subjects(groups_train, y_train, val_fraction=0.2, seed=42):
    """Deterministically split outer-train subjects into disjoint inner train/val indices.

    Guarantees zero subject overlap and both classes {0, 1} in both splits.
    """
    unique_subjects = np.array(sorted(np.unique(groups_train).tolist()))
    if len(unique_subjects) < 2:
        raise ValueError("Need at least 2 training subjects to form an inner validation split.")
    n_val = max(1, int(round(len(unique_subjects) * float(val_fraction))))
    n_val = min(n_val, len(unique_subjects) - 1)
    rng = np.random.default_rng(int(seed))
    for _ in range(32):
        order = rng.permutation(len(unique_subjects))
        val_subjects = set(unique_subjects[order[:n_val]].tolist())
        val_mask = np.isin(groups_train, list(val_subjects))
        train_mask = ~val_mask
        if set(np.unique(y_train[train_mask])) == {0, 1} and set(np.unique(y_train[val_mask])) == {0, 1}:
            return np.flatnonzero(train_mask), np.flatnonzero(val_mask), sorted(val_subjects)
    raise ValueError("Could not find a subject-disjoint inner split with both classes in train and val.")


def tune_threshold(y_true, scores, metric="f1"):
    """Select the decision threshold maximizing target F1 (or balanced accuracy) on inner val."""
    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=np.float64)
    if metric == "f1":
        precision, recall, thresholds = precision_recall_curve(y_true, scores, pos_label=1)
        if len(thresholds) == 0:
            return 0.5, float(f1_score(y_true, (scores >= 0.5).astype(int), pos_label=1, zero_division=0))
        denom = precision[:-1] + recall[:-1]
        f1s = np.divide(2.0 * precision[:-1] * recall[:-1], denom, out=np.zeros_like(denom), where=denom > 0)
        best_idx = int(np.argmax(f1s))
        return float(thresholds[best_idx]), float(f1s[best_idx])
    if metric == "balanced_accuracy":
        candidates = np.unique(np.quantile(scores, np.linspace(0.05, 0.95, 91)))
        best_t, best_s = 0.5, -1.0
        for t in candidates:
            s = float(balanced_accuracy_score(y_true, (scores >= t).astype(int)))
            if s > best_s:
                best_t, best_s = float(t), s
        return best_t, best_s
    raise ValueError(f"Unsupported threshold tuning metric: {metric}")
