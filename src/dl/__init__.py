"""Deep Learning package for single-trial EEG classification and explainability."""
from .models import DL_MODEL_SPECS, load_dl_model_module

__all__ = ["DL_MODEL_SPECS", "load_dl_model_module"]
