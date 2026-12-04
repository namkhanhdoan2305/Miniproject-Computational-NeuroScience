"""Deep Learning model registry (lazy PyTorch imports)."""
from __future__ import annotations

import importlib

DL_MODEL_SPECS = {
    "mlp": ("MLP", "features", "src.dl.models.mlp"),
    "eegnet": ("EEGNet", "epochs", "src.dl.models.eegnet"),
    "eegnet_attention": ("EEGNet_Attention", "epochs", "src.dl.models.eegnet_attention"),
    "shallow_convnet": ("ShallowConvNet", "epochs", "src.dl.models.shallow_convnet"),
}


def load_dl_model_module(key: str):
    if key not in DL_MODEL_SPECS:
        raise KeyError(f"Unknown DL model '{key}'. Available: {sorted(DL_MODEL_SPECS)}")
    _, _, module_path = DL_MODEL_SPECS[key]
    return importlib.import_module(module_path)
