"""TorchEstimator: the DL training loop behind the common fit/score estimator interface."""
from __future__ import annotations

import contextlib
import copy
import random
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from .models import DL_MODEL_SPECS, load_dl_model_module

HISTORY_COLUMNS = ["epoch", "train_loss", "val_loss", "val_ap", "lr"]


def _require_torch():
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from torch.utils.data import DataLoader, TensorDataset
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required for Deep Learning training. Install it with: "
            "pip install -r requirements-dl.txt (or run on Colab/Kaggle GPU)."
        ) from exc
    return torch, nn, F, DataLoader, TensorDataset


def resolve_device(requested: str = "auto"):
    torch, _, _, _, _ = _require_torch()
    req = str(requested).lower()
    if req == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda"), f"cuda:{torch.cuda.get_device_name(0)}"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps"), "mps:apple_silicon"
        return torch.device("cpu"), "cpu:torch"
    if req in {"cuda", "gpu"}:
        if not torch.cuda.is_available():
            raise RuntimeError("Requested GPU/CUDA device, but torch.cuda.is_available() is False.")
        return torch.device("cuda"), f"cuda:{torch.cuda.get_device_name(0)}"
    if req == "mps":
        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            raise RuntimeError("Requested MPS device, but MPS is not available.")
        return torch.device("mps"), "mps:apple_silicon"
    if req == "cpu":
        return torch.device("cpu"), "cpu:torch"
    raise ValueError(f"Unsupported device '{requested}'. Choose auto, cpu, cuda/gpu, or mps.")


def seed_everything(seed: int):
    torch, _, _, _, _ = _require_torch()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _compute_norm_stats(x_train: np.ndarray):
    """Per-channel (axis 0,2) for 3-D input, per-column (axis 0) for 2-D; computed on training data only."""
    axis = (0, 2) if x_train.ndim == 3 else 0
    mean = x_train.mean(axis=axis, keepdims=True).astype(np.float32)
    std = x_train.std(axis=axis, keepdims=True).astype(np.float32)
    std = np.where(std < 1e-8, 1.0, std).astype(np.float32)
    return mean, std


def _make_loss_fn(loss_name: str, pos_weight_val: float, focal_gamma: float, device):
    torch, nn, F, _, _ = _require_torch()
    pw = torch.tensor([pos_weight_val], dtype=torch.float32, device=device)
    if loss_name == "weighted_bce":
        return nn.BCEWithLogitsLoss(pos_weight=pw)
    if loss_name == "focal":
        gamma = float(focal_gamma)

        def focal_loss(logits, targets):
            bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
            probs = torch.sigmoid(logits)
            pt = torch.where(targets == 1, probs, 1.0 - probs)
            alpha = torch.where(targets == 1, pw, torch.ones_like(pw))
            return (alpha * ((1.0 - pt) ** gamma) * bce).mean()
        return focal_loss
    raise ValueError(f"Unsupported deep_learning.loss: {loss_name}")


def _autocast(torch, device, enabled: bool):
    """float16 autocast on CUDA when enabled; a no-op context elsewhere."""
    if enabled and torch.device(device).type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return contextlib.nullcontext()


def _predict_logits(model, x, batch_size: int, device, amp: bool = False):
    """Float32 logits on `device`; `x` is a numpy array (moved per batch) or a tensor already on device."""
    torch, _, _, _, _ = _require_torch()
    model.eval()
    outputs = []
    with torch.no_grad(), _autocast(torch, device, amp):
        for start in range(0, len(x), batch_size):
            xb = x[start: start + batch_size]
            if isinstance(xb, np.ndarray):
                xb = torch.from_numpy(np.ascontiguousarray(xb)).to(device)
            outputs.append(model(xb).float())
    return torch.cat(outputs, dim=0)


def _predict_probs(model, x_array, batch_size: int, device, amp: bool = False) -> np.ndarray:
    torch, _, _, _, _ = _require_torch()
    logits = _predict_logits(model, x_array, batch_size, device, amp)
    return torch.sigmoid(logits).cpu().numpy().astype(np.float64)


class TorchEstimator:
    """Train a DL model with early stopping on inner-validation AP; score() returns P(Target)."""

    default_threshold = 0.5

    def __init__(self, key: str, config: dict, device: str = "auto"):
        if key not in DL_MODEL_SPECS:
            raise KeyError(f"Unknown DL model '{key}'. Available: {sorted(DL_MODEL_SPECS)}")
        self.key = key
        self.config = config
        self.device, self.backend_label = resolve_device(device)
        self.model_ = None
        self.arch_kwargs = None
        self.input_shape = None
        self.norm_mean = None
        self.norm_std = None
        self.best_epoch = None
        self.best_val_ap = None
        self.n_params = 0
        self.history = pd.DataFrame(columns=HISTORY_COLUMNS)

    def _normalize(self, x) -> np.ndarray:
        return ((np.asarray(x, dtype=np.float32) - self.norm_mean) / self.norm_std).astype(np.float32)

    def fit(self, x_tr, y_tr, x_val, y_val) -> "TorchEstimator":
        """Fit on x_tr; x_val/y_val drive LR scheduling, early stopping and best-state restore."""
        if x_val is None or y_val is None:
            raise ValueError("TorchEstimator.fit requires validation data (x_val, y_val) for early stopping.")
        torch, _, _, DataLoader, TensorDataset = _require_torch()
        dl_cfg = self.config["deep_learning"]
        batch_size = int(dl_cfg["batch_size"])
        max_epochs = int(dl_cfg["max_epochs"])
        patience = int(dl_cfg["patience"])
        lr = float(dl_cfg["learning_rate"])
        weight_decay = float(dl_cfg["weight_decay"])
        loss_name = str(dl_cfg["loss"])
        focal_gamma = float(dl_cfg["focal_gamma"])
        device = self.device

        x_tr = np.asarray(x_tr, dtype=np.float32)
        self.norm_mean, self.norm_std = _compute_norm_stats(x_tr)
        x_in_tr = self._normalize(x_tr)
        x_in_val = self._normalize(x_val)
        y_in_tr = np.asarray(y_tr).astype(np.float32)
        y_in_val = np.asarray(y_val).astype(np.int64)

        n_pos = max(int((y_in_tr == 1).sum()), 1)
        n_neg = max(int((y_in_tr == 0).sum()), 1)
        pos_weight_val = float(n_neg / n_pos)

        module = load_dl_model_module(self.key)
        self.input_shape = tuple(int(s) for s in x_tr.shape[1:])
        model, self.arch_kwargs = module.build(self.config, self.input_shape)
        model = model.to(device)
        self.n_params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))

        loss_fn = _make_loss_fn(loss_name, pos_weight_val, focal_gamma, device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=max(2, patience // 3))
        amp = bool(dl_cfg.get("amp", False)) and torch.device(device).type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=amp)

        # Inner-train / inner-val live on the device for the whole fit: batches are index slices,
        # so there is no per-batch host collation or transfer.
        x_tr_t = torch.from_numpy(x_in_tr).to(device)
        y_tr_t = torch.from_numpy(y_in_tr).to(device)
        x_val_t = torch.from_numpy(x_in_val).to(device)
        y_val_t = torch.from_numpy(y_in_val.astype(np.float32)).to(device)
        n_train = len(x_tr_t)
        n_batches = n_train // batch_size if n_train > batch_size else 1  # drop the last partial batch

        best_val_ap = -1.0
        best_state = copy.deepcopy(model.state_dict())
        best_epoch = 1
        stale_epochs = 0
        rows = []
        for epoch in range(1, max_epochs + 1):
            model.train()
            perm = torch.randperm(n_train).to(device)  # CPU RNG (seeded by seed_everything)
            running_loss = torch.zeros((), device=device)
            seen = 0
            for b in range(n_batches):
                idx = perm[b * batch_size: (b + 1) * batch_size]
                xb, yb = x_tr_t[idx], y_tr_t[idx]
                optimizer.zero_grad(set_to_none=True)
                with _autocast(torch, device, amp):
                    logits = model(xb)
                loss = loss_fn(logits.float(), yb)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                scaler.step(optimizer)
                scaler.update()
                running_loss += loss.detach() * len(idx)
                seen += len(idx)
            train_loss = float(running_loss.item()) / max(seen, 1)

            # One forward pass over inner-val gives both the loss and the AP.
            val_logits = _predict_logits(model, x_val_t, batch_size * 2, device, amp)
            with torch.no_grad():
                val_loss = float(loss_fn(val_logits, y_val_t).item())
            val_probs = torch.sigmoid(val_logits).cpu().numpy().astype(np.float64)
            val_ap = float(average_precision_score(y_in_val, val_probs))
            scheduler.step(val_ap)
            rows.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                         "val_ap": val_ap, "lr": float(optimizer.param_groups[0]["lr"])})
            if val_ap > best_val_ap + 1e-5:
                best_val_ap = val_ap
                best_state = copy.deepcopy(model.state_dict())
                best_epoch = epoch
                stale_epochs = 0
            else:
                stale_epochs += 1
                if stale_epochs >= patience:
                    break

        del x_tr_t, y_tr_t, x_val_t, y_val_t  # free device memory before the next fit
        model.load_state_dict(best_state)
        model.eval()
        self.model_ = model
        self.best_epoch = best_epoch
        self.best_val_ap = best_val_ap
        self.history = pd.DataFrame(rows, columns=HISTORY_COLUMNS)
        return self

    def score(self, x) -> np.ndarray:
        """Sigmoid probability of Target as a 1-D float64 array."""
        if self.model_ is None:
            raise RuntimeError("TorchEstimator is not fitted.")
        dl_cfg = self.config["deep_learning"]
        bs = int(dl_cfg["batch_size"]) * 2
        return _predict_probs(self.model_, self._normalize(x), batch_size=bs, device=self.device,
                              amp=bool(dl_cfg.get("amp", False))).ravel()

    def save(self, path: Path) -> None:
        torch, _, _, _, _ = _require_torch()
        torch.save({
            "key": self.key,
            "state_dict": {k: v.cpu() for k, v in self.model_.state_dict().items()},
            "arch_kwargs": self.arch_kwargs,
            "input_shape": self.input_shape,
            "norm_mean": self.norm_mean,
            "norm_std": self.norm_std,
            "best_epoch": self.best_epoch,
            "n_params": self.n_params,
        }, Path(path))

    @classmethod
    def load(cls, path: Path, config: dict, device: str = "auto") -> "TorchEstimator":
        torch, _, _, _, _ = _require_torch()
        ckpt = torch.load(Path(path), map_location="cpu", weights_only=False)
        est = cls(ckpt["key"], config, device)
        module = load_dl_model_module(ckpt["key"])
        est.input_shape = tuple(ckpt["input_shape"])
        arch = ckpt["arch_kwargs"]  # rebuild from the checkpoint, not from the current config
        model, est.arch_kwargs = module.from_kwargs(arch), arch
        model.load_state_dict(ckpt["state_dict"])
        est.model_ = model.to(est.device).eval()
        est.norm_mean, est.norm_std = ckpt["norm_mean"], ckpt["norm_std"]
        est.best_epoch, est.n_params = ckpt["best_epoch"], ckpt["n_params"]
        return est
