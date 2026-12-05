"""Balanced RBF SVM: test nonlinear separation of the same EEG features.

Backend (`training.device`): "cpu" = scikit-learn SVC; "gpu" = NVIDIA cuML SVC (error if unavailable);
"auto" = cuML when it imports and a CUDA device is visible, else scikit-learn. The resolved backend is
part of the run's config hash, so sklearn and cuML results are never mixed under one run id.
"""
from functools import lru_cache

from sklearn.svm import SVC

NAME = "SVM"
RATIONALE = "Balanced RBF classifier tests nonlinear separation; margins are not calibrated probabilities."


@lru_cache(maxsize=1)
def cuml_available() -> bool:
    """True when cuML's SVC imports and at least one CUDA device is visible."""
    try:
        import cupy
        from cuml.svm import SVC as _  # noqa: F401
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:  # ImportError, CUDA driver errors, ...
        return False


def resolve_backend(config) -> str:
    """'sklearn' or 'cuml' for this config (see module docstring)."""
    requested = str(config["training"].get("device", "auto")).lower()
    if requested == "cpu":
        return "sklearn"
    if requested == "gpu":
        if not cuml_available():
            raise RuntimeError("training.device='gpu' needs cuML and a CUDA device (pip install cuml-cu12).")
        return "cuml"
    return "cuml" if cuml_available() else "sklearn"


def build(config):
    t = config["training"]
    if resolve_backend(config) == "cuml":
        from cuml.svm import SVC as CumlSVC
        return CumlSVC(kernel="rbf", C=t["svm_c"], gamma=t["svm_gamma"], class_weight="balanced",
                       cache_size=t["svm_cache_mb"], output_type="numpy")
    return SVC(kernel="rbf", C=t["svm_c"], gamma=t["svm_gamma"], class_weight="balanced",
               cache_size=t["svm_cache_mb"], random_state=config["seed"])
