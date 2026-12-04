"""Shared quantitative XAI metrics: alignment of an attribution map with the evoked response."""
from __future__ import annotations

import numpy as np
from scipy.stats import pearsonr, spearmanr


def alignment_metrics(attr: np.ndarray, reference: np.ndarray, times_s: np.ndarray,
                      p300=(0.3, 0.6)) -> dict:
    """Compare |attr| with |reference| (both (C, T)) and measure attribution concentration in the P300 window.

    Returns spearman_r, pearson_r, cosine (over flattened cells) and p300_enrichment = mean |attr| inside
    the P300 window divided by mean |attr| over the whole window (1.0 = no concentration).
    """
    a = np.abs(np.asarray(attr, dtype=np.float64))
    r = np.abs(np.asarray(reference, dtype=np.float64))
    if a.shape != r.shape:
        raise ValueError(f"Attribution shape {a.shape} differs from reference shape {r.shape}.")
    times_s = np.asarray(times_s, dtype=np.float64)
    if a.shape[-1] != len(times_s):
        raise ValueError(f"times_s has {len(times_s)} points but maps have {a.shape[-1]} time points.")
    a_flat, r_flat = a.ravel(), r.ravel()
    sp_r = spearmanr(a_flat, r_flat)[0]
    pe_r = pearsonr(a_flat, r_flat)[0]
    cosine = float(np.dot(a_flat, r_flat) / (np.linalg.norm(a_flat) * np.linalg.norm(r_flat) + 1e-12))
    eps = 1e-9
    p300_mask = (times_s >= p300[0] - eps) & (times_s <= p300[1] + eps)
    overall = float(a.mean())
    enrichment = float(a[:, p300_mask].mean() / overall) if p300_mask.any() and overall > 0 else float("nan")
    return {"spearman_r": float(sp_r), "pearson_r": float(pe_r), "cosine": cosine,
            "p300_enrichment": enrichment}


def top_channels(attr: np.ndarray, channels, n: int = 5) -> list[str]:
    """Channels ranked by summed |attribution| over time, descending (at most n)."""
    totals = np.abs(np.asarray(attr, dtype=np.float64)).sum(axis=1)
    order = np.argsort(totals, kind="stable")[::-1][:n]
    return [str(channels[i]) for i in order]


def json_safe(value):
    """Recursively convert numpy scalars to Python types and non-finite floats to None (strict JSON)."""
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def amplitude_unit(align) -> str:
    """Axis/colorbar unit: EA-whitened epochs are no longer in physical units."""
    return "a.u. (EA-whitened)" if align == "ea" else "µV"
