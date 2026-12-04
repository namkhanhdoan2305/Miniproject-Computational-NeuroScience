"""Common estimator interface: every ML model exposes fit(...) and a 1-D float score."""
from __future__ import annotations

from typing import Callable

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


class SklearnEstimator:
    """Wrap a sklearn-style classifier behind fit(x_tr, y_tr, x_val, y_val) / score(x)."""

    n_params: int | None = None

    def __init__(self, factory: Callable[[], BaseEstimator], scale: bool = True):
        self.factory = factory
        self.scale = scale
        self.model_ = None
        self.default_threshold = 0.0
        self._use_decision = True

    def fit(self, x_tr, y_tr, x_val=None, y_val=None) -> "SklearnEstimator":
        """Fit on training data only; validation data is ignored."""
        est = self.factory()
        self.model_ = make_pipeline(StandardScaler(), est) if self.scale else est
        self.model_.fit(x_tr, y_tr)
        self._use_decision = hasattr(self.model_[-1] if self.scale else self.model_, "decision_function")
        self.default_threshold = 0.0 if self._use_decision else 0.5
        return self

    def score(self, x) -> np.ndarray:
        """Decision-function value (threshold 0.0) or P(Target) (threshold 0.5), as float64."""
        if self._use_decision:
            s = self.model_.decision_function(x)
        else:
            s = self.model_.predict_proba(x)[:, 1]
        return np.asarray(s, dtype=np.float64).ravel()
