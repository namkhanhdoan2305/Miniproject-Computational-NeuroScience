"""Model registry: one ModelSpec per model key. DL entries extend MODEL_SPECS in a later module."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal

from . import lda, logistic_regression, random_forest, svm, xdawn_riemann
from .estimators import SklearnEstimator

TABULAR_INPUTS = ("features", "features_p300", "features_p300_power", "erp_bins")


@dataclass(frozen=True)
class ModelSpec:
    key: str
    name: str
    family: Literal["ML", "DL"]
    default_input: str
    accepts: tuple[str, ...]
    build: Callable[[dict, str], object]  # (config, device) -> estimator
    stochastic: bool = False  # True: repeated over `seeds.n` model seeds


def _ml_spec(key, module, accepts, default_input, scale=True, stochastic=False):
    # ML models run on CPU; device is accepted for interface uniformity and ignored.
    return ModelSpec(
        key=key, name=module.NAME, family="ML", default_input=default_input, accepts=accepts, stochastic=stochastic,
        build=lambda config, device="cpu", _m=module, _s=scale: SklearnEstimator(lambda: _m.build(config), scale=_s),
    )


MODEL_SPECS: dict[str, ModelSpec] = {
    "lda": _ml_spec("lda", lda, TABULAR_INPUTS, "features"),
    "svm": _ml_spec("svm", svm, TABULAR_INPUTS, "features"),
    "random_forest": _ml_spec("random_forest", random_forest, TABULAR_INPUTS, "features", stochastic=True),
    "logistic_regression": _ml_spec("logistic_regression", logistic_regression, TABULAR_INPUTS, "features"),
    "xdawn_riemann": _ml_spec("xdawn_riemann", xdawn_riemann, ("epochs",), "epochs", scale=False),
}


def _dl_spec(key, accepts, default_input):
    from ..dl.models import DL_MODEL_SPECS

    def build(config, device="auto", _k=key):
        from ..dl.estimator import TorchEstimator  # lazy: keeps PyTorch optional until a DL model is built
        return TorchEstimator(_k, config, device)

    return ModelSpec(key=key, name=DL_MODEL_SPECS[key][0], family="DL",
                     default_input=default_input, accepts=accepts, build=build, stochastic=True)


MODEL_SPECS.update({
    "mlp": _dl_spec("mlp", TABULAR_INPUTS, "features"),
    "eegnet": _dl_spec("eegnet", ("epochs",), "epochs"),
    "eegnet_attention": _dl_spec("eegnet_attention", ("epochs",), "epochs"),
    "shallow_convnet": _dl_spec("shallow_convnet", ("epochs",), "epochs"),
})


def get_spec(key: str) -> ModelSpec:
    try:
        return MODEL_SPECS[key]
    except KeyError:
        raise KeyError(f"Unknown model '{key}'. Valid keys: {sorted(MODEL_SPECS)}") from None
