"""xDAWN Spatial Filtering + Riemannian Tangent Space classifier (pure NumPy/SciPy/Sklearn)."""
from __future__ import annotations

import numpy as np
from scipy.linalg import eigh
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

NAME = "xDAWN_Riemann"


def _shrink_cov(x, reg=0.1):
    """Regularized sample covariance for a 2D array (C, T), guaranteed strictly SPD."""
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean(axis=-1, keepdims=True)
    denom = max(x.shape[-1] - 1, 1)
    cov = (x @ x.T) / denom
    trace_mean = np.trace(cov) / cov.shape[0]
    if not np.isfinite(trace_mean) or trace_mean <= 0:
        trace_mean = 1.0
    reg = float(np.clip(reg, 1e-6, 1.0))
    return (1.0 - reg) * cov + reg * trace_mean * np.eye(cov.shape[0])


def _spd_pow(mat, power):
    eigvals, eigvecs = eigh(0.5 * (mat + mat.T))
    eigvals = np.maximum(eigvals, 1e-10)
    return (eigvecs * (eigvals ** power)) @ eigvecs.T


def _spd_log(mat):
    eigvals, eigvecs = eigh(0.5 * (mat + mat.T))
    eigvals = np.maximum(eigvals, 1e-10)
    return (eigvecs * np.log(eigvals)) @ eigvecs.T


def _spd_exp(mat):
    eigvals, eigvecs = eigh(0.5 * (mat + mat.T))
    eigvals = np.clip(eigvals, -30.0, 30.0)
    return (eigvecs * np.exp(eigvals)) @ eigvecs.T


def _spd_log_batch(mats):
    sym = 0.5 * (mats + np.swapaxes(mats, -1, -2))
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals = np.maximum(eigvals, 1e-10)
    return np.matmul(eigvecs * np.log(eigvals)[..., None, :], np.swapaxes(eigvecs, -1, -2))


def riemann_mean(covs, max_iter=15, tol=1e-6):
    """Affine-invariant Riemannian geometric mean of SPD matrices (batched)."""
    covs = np.asarray(covs, dtype=np.float64)
    mean = np.mean(covs, axis=0)
    for _ in range(max_iter):
        inv_sqrt = _spd_pow(mean, -0.5)
        sqrt = _spd_pow(mean, 0.5)
        whitened = inv_sqrt @ covs @ inv_sqrt
        tangent = np.mean(_spd_log_batch(whitened), axis=0)
        mean = sqrt @ _spd_exp(tangent) @ sqrt
        if np.linalg.norm(tangent, ord="fro") < tol:
            break
    return 0.5 * (mean + mean.T)


def tangent_space(covs, ref_mean):
    """Map SPD matrices to vectorized tangent space at ref_mean (batched)."""
    covs = np.asarray(covs, dtype=np.float64)
    inv_sqrt = _spd_pow(ref_mean, -0.5)
    dim = ref_mean.shape[0]
    triu_i, triu_j = np.triu_indices(dim)
    weights = np.where(triu_i == triu_j, 1.0, np.sqrt(2.0))
    log_mats = _spd_log_batch(inv_sqrt @ covs @ inv_sqrt)
    return log_mats[:, triu_i, triu_j] * weights


class XdawnRiemannClassifier(BaseEstimator, ClassifierMixin):
    """Bridge ML model: xDAWN spatial filters -> ERP-augmented SPD covs -> Riemannian Tangent Space -> L2 LR."""

    def __init__(self, n_components=4, reg=0.1, logistic_c=1.0, max_iter=2000, seed=42):
        self.n_components = int(n_components)
        self.reg = float(reg)
        self.logistic_c = float(logistic_c)
        self.max_iter = int(max_iter)
        self.seed = int(seed)

    def _fit_xdawn_class(self, x, y, target_class, cov_all):
        erp = x[y == target_class].mean(axis=0)
        cov_erp = _shrink_cov(erp, reg=1e-4)
        eigvals, eigvecs = eigh(cov_erp, cov_all)
        order = np.argsort(eigvals)[::-1][: self.n_components]
        filters = eigvecs[:, order].T  # (n_comp, C)
        # Normalize each filter to unit norm for stable projections
        norms = np.linalg.norm(filters, axis=1, keepdims=True)
        filters = filters / np.maximum(norms, 1e-12)
        template = filters @ erp  # (n_comp, T)
        return filters, template

    def _augmented_covs(self, x):
        # Stack projected Target template, Standard template, and single-trial xDAWN projection.
        # Input epochs are already in µV (load_dataset), so no extra scaling is needed.
        x_scaled = np.asarray(x, dtype=np.float64)
        n_trials = len(x_scaled)
        covs = np.empty((n_trials, self._cov_dim, self._cov_dim), dtype=np.float64)
        templates = self.templates_  # (2 * k, T)
        filters = self.spatial_filters_  # (2 * k, C)
        for i in range(n_trials):
            proj = filters @ x_scaled[i]  # (2 * k, T)
            super_trial = np.vstack([templates, proj])  # (4 * k, T)
            covs[i] = _shrink_cov(super_trial, reg=self.reg)
        return covs

    def fit(self, x, y):
        x_scaled = np.asarray(x, dtype=np.float64)  # already µV
        y = np.asarray(y, dtype=int)
        self.classes_ = np.array([0, 1], dtype=int)
        n_channels = x_scaled.shape[1]
        k = min(self.n_components, n_channels)
        self.n_components = k
        cov_all = np.mean([_shrink_cov(trial, reg=self.reg) for trial in x_scaled], axis=0)
        f1, t1 = self._fit_xdawn_class(x_scaled, y, 1, cov_all)
        f0, t0 = self._fit_xdawn_class(x_scaled, y, 0, cov_all)
        self.spatial_filters_ = np.vstack([f1, f0])  # (2k, C)
        self.templates_ = np.vstack([t1, t0])  # (2k, T)
        # Forward spatial patterns for interpretability (Haufe et al., 2014): A = Cov_X @ W^T @ (W Cov_X W^T)^-1
        w = self.spatial_filters_
        self.spatial_patterns_ = cov_all @ w.T @ np.linalg.pinv(w @ cov_all @ w.T)
        self._cov_dim = 4 * k
        covs = self._augmented_covs(x)
        self.riemann_mean_ = riemann_mean(covs)
        features = tangent_space(covs, self.riemann_mean_)
        self.scaler_ = StandardScaler()
        features_scaled = self.scaler_.fit_transform(features)
        self.classifier_ = LogisticRegression(
            C=self.logistic_c,
            class_weight="balanced",
            max_iter=self.max_iter,
            random_state=self.seed,
        )
        self.classifier_.fit(features_scaled, y)
        return self

    def _transform(self, x):
        covs = self._augmented_covs(x)
        features = tangent_space(covs, self.riemann_mean_)
        return self.scaler_.transform(features)

    def predict_proba(self, x):
        return self.classifier_.predict_proba(self._transform(x))

    def decision_function(self, x):
        return self.classifier_.decision_function(self._transform(x))

    def predict(self, x):
        return self.classifier_.predict(self._transform(x))


def build(config):
    cfg = config["xdawn"]
    return XdawnRiemannClassifier(
        n_components=cfg["n_components"],
        reg=cfg["reg"],
        logistic_c=cfg["logistic_c"],
        max_iter=config["training"]["max_iter"],
        seed=config["seed"],
    )
