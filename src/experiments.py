"""Experiment catalogue: the run lists for steps E1-E4 of the roadmap."""

from __future__ import annotations

from .cv import RunSpec

EXPERIMENTS: dict[str, list[RunSpec]] = {
    "E1": [RunSpec(m) for m in ("lda", "svm", "random_forest", "logistic_regression")],
    "E2": [RunSpec(m, k) for m in ("lda", "svm") for k in ("features_p300", "features_p300_power", "erp_bins")],
    "E3": [RunSpec("lda", "erp_bins", "ea"), RunSpec("xdawn_riemann"), RunSpec("xdawn_riemann", align="ea")],
    "E4a": [RunSpec("mlp")],
    "E4b": [RunSpec(m, align=a) for m in ("eegnet", "shallow_convnet", "eegnet_attention") for a in (None, "ea")],
}

ALL_RUNS: list[RunSpec] = list({s.run_id: s for specs in EXPERIMENTS.values() for s in specs}.values())
