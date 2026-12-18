"""dl_utils.py — PyTorch deep-learning Numerai estimators (MLP, RealMLP, TabM, ResNet)
mirroring the BaseNumeraiEstimator contract used by LightGBMNumeraiEstimator and
MiniRocketNumeraiEstimator. Every estimator:
  * inherits BaseNumeraiEstimator (so NumeraiExtractions, era weighting, prediction
    transforms, bias correction, walk-forward, and sanity evaluation all work unchanged);
  * trains in memory-safe mini-batches with optional early stopping on a held-out
    validation slice;
  * exposes the same sklearn-compatible .fit(X, y, sample_weight, eras) / .predict(X);
  * provides .feature_importances_ via gradient-based input attribution so the shared
    interpretability helpers work out of the box.
"""
from __future__ import annotations
import contextlib
import gc
import math
import os
import random
import threading
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, TensorDataset
    TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover
    torch = None
    nn = None
    F = None
    TORCH_AVAILABLE = False

try:
    import matplotlib.pyplot as plt
except ImportError:  # pragma: no cover
    plt = None

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from baseline_utils import BaseNumeraiEstimator
from utils import (
    NumeraiExtractions,
    build_feature_importance_share_and_group_summary,
    check_memory_budget,
    check_time_budget,
    display_compact_dataframe,
    get_active_fold_start,
    is_cv_time_guard_active,
    plot_interpretability_share_and_groups,
)


# ---------------------------------------------------------------------------
# Device pool, AMP, VRAM budget & reproducibility helpers
# ---------------------------------------------------------------------------
_DL_GPU_POOL_LOCK = threading.Lock()
_DL_GPU_ACTIVE_COUNTS: Dict[int, int] = {}
_DL_GPU_ROUND_ROBIN_CURSOR: int = 0
_GPU_RESIDENT_VRAM_FRACTION: float = 0.35


def _resolve_torch_device(prefer_gpu: bool) -> "torch.device":
    if not TORCH_AVAILABLE:
        raise ImportError("PyTorch is required for dl_utils estimators.")
    if prefer_gpu and torch.cuda.is_available():
        return torch.device("cuda:0")
    if prefer_gpu and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _acquire_dl_device(prefer_gpu: bool) -> "torch.device":
    """Acquire a compute device, distributing concurrent CUDA folds across GPUs."""
    global _DL_GPU_ROUND_ROBIN_CURSOR
    if not TORCH_AVAILABLE:
        raise ImportError("PyTorch is required for dl_utils estimators.")
    if prefer_gpu and torch.cuda.is_available():
        n_devices = max(1, int(torch.cuda.device_count()))
        with _DL_GPU_POOL_LOCK:
            best_idx = 0
            best_load: Optional[int] = None
            for offset in range(n_devices):
                idx = (_DL_GPU_ROUND_ROBIN_CURSOR + offset) % n_devices
                load = _DL_GPU_ACTIVE_COUNTS.get(idx, 0)
                if best_load is None or load < best_load:
                    best_load = load
                    best_idx = idx
            _DL_GPU_ACTIVE_COUNTS[best_idx] = _DL_GPU_ACTIVE_COUNTS.get(best_idx, 0) + 1
            _DL_GPU_ROUND_ROBIN_CURSOR = (best_idx + 1) % n_devices
        return torch.device(f"cuda:{best_idx}")
    if prefer_gpu and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _release_dl_device(device: Optional["torch.device"]) -> None:
    """Release a CUDA device slot acquired via `_acquire_dl_device`."""
    if device is None or device.type != "cuda":
        return
    idx = 0 if device.index is None else int(device.index)
    all_idle = False
    with _DL_GPU_POOL_LOCK:
        current = _DL_GPU_ACTIVE_COUNTS.get(idx, 0)
        _DL_GPU_ACTIVE_COUNTS[idx] = max(0, current - 1)
        all_idle = sum(_DL_GPU_ACTIVE_COUNTS.values()) == 0
    if all_idle and TORCH_AVAILABLE and torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass


def _resolve_use_amp(use_amp: Optional[bool], device: "torch.device") -> bool:
    """Resolve whether FP16 CUDA AMP should be active for the target device."""
    if not TORCH_AVAILABLE or device.type != "cuda":
        return False
    if use_amp is None:
        return True
    return bool(use_amp)


def _make_amp_autocast(amp_enabled: bool) -> Any:
    """Return a CUDA float16 autocast context manager when enabled, else a no-op."""
    if not amp_enabled or not TORCH_AVAILABLE:
        return contextlib.nullcontext()
    return torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=True)


def _build_grad_scaler(amp_enabled: bool) -> Optional[Any]:
    """Instantiate a CUDA GradScaler when AMP is enabled, otherwise return None."""
    if not amp_enabled or not TORCH_AVAILABLE:
        return None
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=True)
    return torch.cuda.amp.GradScaler(enabled=True)


def _check_cuda_vram_fits(
    required_bytes: int,
    device: "torch.device",
    max_free_fraction: float = _GPU_RESIDENT_VRAM_FRACTION,
) -> bool:
    """Return True when required_bytes fits within max_free_fraction of free VRAM on device."""
    if not TORCH_AVAILABLE or device.type != "cuda" or not torch.cuda.is_available():
        return False
    try:
        free_bytes, _total_bytes = torch.cuda.mem_get_info(device)
        cached_free = 0
        try:
            reserved = int(torch.cuda.memory_reserved(device))
            allocated = int(torch.cuda.memory_allocated(device))
            cached_free = max(0, reserved - allocated)
        except Exception:
            cached_free = 0
        available_bytes = int(free_bytes) + cached_free
        return int(required_bytes) <= int(available_bytes * float(max_free_fraction))
    except Exception:
        return False


def _extract_feature_matrix(selected_df: pd.DataFrame) -> np.ndarray:
    """Extract a NumPy matrix preserving uniform int8/uint8 columns, otherwise float32."""
    if selected_df.shape[1] == 0:
        return np.empty((len(selected_df), 0), dtype=np.float32)
    dtypes = selected_df.dtypes
    if all(dt == np.int8 for dt in dtypes):
        return selected_df.to_numpy(dtype=np.int8, copy=False)
    if all(dt == np.uint8 for dt in dtypes):
        return selected_df.to_numpy(dtype=np.uint8, copy=False)
    return selected_df.to_numpy(dtype=np.float32, copy=False)


def _extract_standard_scaler_stats(
    scaler: Any,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Extract float32 (mean, scale) vectors from a fitted StandardScaler, or (None, None)."""
    if (
        isinstance(scaler, StandardScaler)
        and getattr(scaler, "mean_", None) is not None
        and getattr(scaler, "scale_", None) is not None
    ):
        mean_arr = np.asarray(scaler.mean_, dtype=np.float32).reshape(1, -1)
        scale_arr = np.asarray(scaler.scale_, dtype=np.float32).reshape(1, -1)
        scale_arr = np.where(scale_arr == 0.0, 1.0, scale_arr).astype(np.float32, copy=False)
        return mean_arr, scale_arr
    return None, None


def _normalize_feature_batch(
    xb: "torch.Tensor",
    scale_mean_t: Optional["torch.Tensor"],
    scale_std_t: Optional["torch.Tensor"],
) -> "torch.Tensor":
    """Cast a feature batch to float32 and apply optional standard scaling on device."""
    if xb.dtype != torch.float32:
        xb = xb.to(torch.float32)
    if scale_mean_t is not None and scale_std_t is not None:
        xb = (xb - scale_mean_t) / scale_std_t
    return xb


def _maybe_compile_model(net: "nn.Module", use_compile: bool) -> "nn.Module":
    """Optionally wrap a PyTorch module with torch.compile, falling back cleanly on error."""
    if not use_compile or not TORCH_AVAILABLE or not hasattr(torch, "compile"):
        return net
    try:
        return torch.compile(net)
    except Exception as exc:
        warnings.warn(
            f"torch.compile unavailable or failed ({exc}); continuing with eager execution.",
            RuntimeWarning,
            stacklevel=2,
        )
        return net


def _seed_everything(seed: int) -> None:
    if not TORCH_AVAILABLE:
        return
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Small building-block modules
# ---------------------------------------------------------------------------
class _GEGLU(nn.Module):
    """Gated linear unit variant used by modern tabular transformers/MLPs."""
    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        x, gate = x.chunk(2, dim=-1)
        return x * F.gelu(gate)


class _LinearBlock(nn.Module):
    def __init__(self, in_features: int, out_features: int, *,
                 activation: str = "geglu", dropout: float = 0.0,
                 use_batch_norm: bool = False):
        super().__init__()
        fan_out = out_features * 2 if activation == "geglu" else out_features
        self.linear = nn.Linear(in_features, fan_out)
        self.act_name = activation
        self.geglu = _GEGLU() if activation == "geglu" else None
        self.bn = nn.BatchNorm1d(out_features) if use_batch_norm else nn.Identity()
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        h = self.linear(x)
        if self.geglu is not None:
            h = self.geglu(h)
        elif self.act_name == "relu":
            h = F.relu(h)
        elif self.act_name == "silu":
            h = F.silu(h)
        elif self.act_name == "tanh":
            h = torch.tanh(h)
        elif self.act_name == "linear":
            pass
        else:
            h = F.gelu(h)
        # BatchNorm expects (N, C); flatten any extra dims safely
        if isinstance(self.bn, nn.BatchNorm1d) and h.dim() == 3:
            h = self.bn(h.transpose(1, 2)).transpose(1, 2)
        else:
            h = self.bn(h)
        return self.drop(h)


# ---------------------------------------------------------------------------
# 1) Plain MLP
# ---------------------------------------------------------------------------
class _MLPNet(nn.Module):
    def __init__(self, in_features: int, *,
                 hidden_sizes: Sequence[int] = (256, 128),
                 activation: str = "geglu", dropout: float = 0.1,
                 use_batch_norm: bool = False):
        super().__init__()
        layers: List[nn.Module] = []
        prev = in_features
        for h in hidden_sizes:
            layers.append(_LinearBlock(prev, h, activation=activation,
                                       dropout=dropout, use_batch_norm=use_batch_norm))
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        return self.net(x).squeeze(-1)


# ---------------------------------------------------------------------------
# 2) "Real" MLP — batch-norm + dropout + residual + stochastic depth
# ---------------------------------------------------------------------------
class _ResidualMLPBlock(nn.Module):
    def __init__(self, dim: int, *, activation: str = "geglu",
                 dropout: float = 0.1, use_batch_norm: bool = True):
        super().__init__()
        self.block = nn.Sequential(
            _LinearBlock(dim, dim, activation=activation, dropout=0.0,
                         use_batch_norm=use_batch_norm),
            nn.Dropout(dropout),
        )
        self.scale = nn.Parameter(torch.zeros(1))

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        return x + self.scale * self.block(x)


class _RealMLPNet(nn.Module):
    def __init__(self, in_features: int, *,
                 hidden_size: int = 256, n_layers: int = 4,
                 activation: str = "geglu", dropout: float = 0.1,
                 use_batch_norm: bool = True):
        super().__init__()
        self.stem = _LinearBlock(in_features, hidden_size, activation=activation,
                                 dropout=0.0, use_batch_norm=use_batch_norm)
        self.blocks = nn.Sequential(*[
            _ResidualMLPBlock(hidden_size, activation=activation,
                              dropout=dropout, use_batch_norm=use_batch_norm)
            for _ in range(n_layers)
        ])
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        h = self.stem(x)
        h = self.blocks(h)
        return self.head(h).squeeze(-1)


# ---------------------------------------------------------------------------
# 3) TabM — parallel ensemble of MLPs with shared weights + sorted averaging
#    (Gorishniy et al., "TabM: Advancing Deep Learning for Tabular Prediction", 2024)
# ---------------------------------------------------------------------------
class _TabMNet(nn.Module):
    def __init__(self, in_features: int, *,
                 hidden_size: int = 256, n_layers: int = 2,
                 n_ensemble: int = 32, activation: str = "geglu",
                 dropout: float = 0.1, use_batch_norm: bool = False):
        super().__init__()
        self.n_ensemble = int(n_ensemble)
        # Shared stem across ensemble members
        self.stem = _LinearBlock(in_features, hidden_size, activation=activation,
                                 dropout=0.0, use_batch_norm=use_batch_norm)
        layers: List[nn.Module] = []
        for _ in range(n_layers):
            layers.append(_LinearBlock(hidden_size, hidden_size, activation=activation,
                                       dropout=dropout, use_batch_norm=use_batch_norm))
        self.body = nn.Sequential(*layers)
        # Per-member heads (parallel linear projections)
        self.heads = nn.Linear(hidden_size, self.n_ensemble)

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        h = self.stem(x)
        h = self.body(h)
        # (batch, n_ensemble)
        out = self.heads(h)
        # Sorted averaging: sort across ensemble dim per example, then mean
        out_sorted, _ = torch.sort(out, dim=-1)
        return out_sorted.mean(dim=-1)


# ---------------------------------------------------------------------------
# 4) Tabular ResNet — pre-activation residual blocks (Gorishniy et al., 2021)
# ---------------------------------------------------------------------------
class _ResNetBlock(nn.Module):
    def __init__(self, dim: int, *, activation: str = "relu",
                 dropout: float = 0.2, use_batch_norm: bool = True):
        super().__init__()
        self.bn1 = nn.BatchNorm1d(dim) if use_batch_norm else nn.Identity()
        self.lin1 = nn.Linear(dim, dim)
        self.bn2 = nn.BatchNorm1d(dim) if use_batch_norm else nn.Identity()
        self.lin2 = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.act = {"relu": F.relu, "gelu": F.gelu, "silu": F.silu}.get(activation, F.relu)

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        h = x
        if isinstance(self.bn1, nn.BatchNorm1d):
            h = self.bn1(h)
        h = self.act(self.lin1(h))
        if isinstance(self.bn2, nn.BatchNorm1d):
            h = self.bn2(h)
        h = self.drop(self.act(self.lin2(h)))
        return x + h


class _ResNetTabular(nn.Module):
    def __init__(self, in_features: int, *,
                 hidden_size: int = 256, n_layers: int = 4,
                 activation: str = "relu", dropout: float = 0.2,
                 use_batch_norm: bool = True):
        super().__init__()
        self.stem = nn.Linear(in_features, hidden_size)
        self.blocks = nn.Sequential(*[
            _ResNetBlock(hidden_size, activation=activation,
                         dropout=dropout, use_batch_norm=use_batch_norm)
            for _ in range(n_layers)
        ])
        self.head_bn = nn.BatchNorm1d(hidden_size) if use_batch_norm else nn.Identity()
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        h = self.stem(x)
        h = self.blocks(h)
        if isinstance(self.head_bn, nn.BatchNorm1d):
            h = self.head_bn(h)
        return self.head(h).squeeze(-1)


# ---------------------------------------------------------------------------
# Weight initialization & shared training loop (GPU-resident, AMP, fail-safe)
# ---------------------------------------------------------------------------
def _collect_output_head_ids(module: "nn.Module") -> set[int]:
    """Identify output-head nn.Linear module ids so they receive small, stable init."""
    head_ids: set[int] = set()
    for attr in ("head", "heads"):
        candidate = getattr(module, attr, None)
        if isinstance(candidate, nn.Linear):
            head_ids.add(id(candidate))
    if isinstance(module, _MLPNet) and len(module.net) > 0:
        last_layer = module.net[-1]
        if isinstance(last_layer, nn.Linear):
            head_ids.add(id(last_layer))
    return head_ids


def _init_dl_weights(module: "nn.Module", activation: str) -> None:
    """Apply Kaiming/He init (relu/silu/gelu/geglu) or Xavier init (tanh/linear) to nn.Linear layers."""
    if not TORCH_AVAILABLE:
        return
    act = str(activation).strip().lower()
    use_kaiming = act in ("relu", "silu", "gelu", "geglu")
    head_ids = _collect_output_head_ids(module)
    for sub in module.modules():
        if not isinstance(sub, nn.Linear):
            continue
        if id(sub) in head_ids:
            nn.init.xavier_uniform_(sub.weight, gain=0.1)
        elif use_kaiming:
            nn.init.kaiming_normal_(sub.weight, mode="fan_in", nonlinearity="relu")
        else:
            gain = nn.init.calculate_gain("tanh") if act == "tanh" else 1.0
            nn.init.xavier_uniform_(sub.weight, gain=gain)
        if sub.bias is not None:
            nn.init.zeros_(sub.bias)


@dataclass
class _TrainResult:
    model: nn.Module
    n_epochs_run: int
    best_val_loss: float
    train_loss_final: float


def _build_torch_optimizer(
    net: "nn.Module",
    optimizer_name: str,
    lr: float,
    weight_decay: float,
) -> "torch.optim.Optimizer":
    """Instantiate the configured PyTorch optimizer."""
    if optimizer_name == "adamw":
        return torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    if optimizer_name == "sgd":
        return torch.optim.SGD(net.parameters(), lr=lr, weight_decay=weight_decay, momentum=0.9)
    return torch.optim.Adam(net.parameters(), lr=lr, weight_decay=weight_decay)


def _build_torch_scheduler(
    opt: "torch.optim.Optimizer",
    scheduler: str,
    n_epochs: int,
) -> Optional[Any]:
    """Instantiate the configured learning-rate scheduler (or None)."""
    if scheduler == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, n_epochs))
    if scheduler == "reduce_on_plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=3)
    return None


class _LogCoshLoss(nn.Module):
    """Smooth, non-parametric outlier-robust regression loss: log(cosh(pred - target))."""

    def forward(self, pred: "torch.Tensor", target: "torch.Tensor") -> "torch.Tensor":
        abs_diff = torch.abs(pred - target)
        return abs_diff + F.softplus(-2.0 * abs_diff) - math.log(2.0)


def _build_torch_loss(loss_name: str, *, huber_delta: float = 0.25) -> "nn.Module":
    """Instantiate the per-row PyTorch loss module (`mse`, `huber`, `log_cosh`, `l1`)."""
    name = str(loss_name).strip().lower()
    if name == "huber":
        return nn.HuberLoss(reduction="none", delta=max(1e-4, float(huber_delta)))
    if name in ("log_cosh", "logcosh"):
        return _LogCoshLoss()
    if name == "l1":
        return nn.L1Loss(reduction="none")
    return nn.MSELoss(reduction="none")


def _compute_weighted_loss(
    pred: "torch.Tensor",
    target: "torch.Tensor",
    weight: Optional["torch.Tensor"],
    loss_fn: "nn.Module",
    loss_name: str,
) -> "torch.Tensor":
    """Compute a numerically stable float32 (optionally weighted) scalar batch loss."""
    pred_f = pred.float()
    target_f = target.float()
    if loss_name == "corr":
        if weight is not None:
            w_f = weight.float()
            w_sum = torch.clamp(w_f.sum(), min=1e-8)
            p_mean = (pred_f * w_f).sum() / w_sum
            t_mean = (target_f * w_f).sum() / w_sum
            p_c = pred_f - p_mean
            t_c = target_f - t_mean
            cov = (w_f * p_c * t_c).sum() / w_sum
            p_var = (w_f * p_c * p_c).sum() / w_sum
            t_var = (w_f * t_c * t_c).sum() / w_sum
        else:
            p_c = pred_f - pred_f.mean()
            t_c = target_f - target_f.mean()
            cov = (p_c * t_c).mean()
            p_var = (p_c * p_c).mean()
            t_var = (t_c * t_c).mean()
        denom = torch.sqrt(torch.clamp(p_var * t_var, min=1e-12)) + 1e-8
        return -(cov / denom)
    per_row = loss_fn(pred_f, target_f)
    if weight is not None:
        return (per_row * weight.float()).mean()
    return per_row.mean()


def _try_move_train_to_gpu(
    X_train: np.ndarray,
    y_train: np.ndarray,
    w_arr: np.ndarray,
    device: "torch.device",
    scale_mean_t: Optional["torch.Tensor"],
    scale_std_t: Optional["torch.Tensor"],
) -> Optional[Tuple["torch.Tensor", "torch.Tensor", "torch.Tensor", bool]]:
    """Stage training fold tensors on GPU if they fit within 35% of free VRAM."""
    if device.type != "cuda":
        return None
    is_compact_int = X_train.dtype in (np.int8, np.uint8)
    x_raw_bytes = int(X_train.nbytes)
    x_f32_bytes = int(X_train.size) * 4
    yw_bytes = int(len(y_train)) * 8
    full_f32_peak = (x_raw_bytes + x_f32_bytes + yw_bytes) if is_compact_int else (x_f32_bytes + yw_bytes)

    if _check_cuda_vram_fits(full_f32_peak, device):
        x_gpu = None
        y_gpu = None
        w_gpu = None
        try:
            x_src = np.ascontiguousarray(X_train)
            x_gpu = torch.as_tensor(x_src).to(device, non_blocking=False)
            if x_gpu.dtype != torch.float32:
                x_gpu = x_gpu.to(torch.float32)
            if scale_mean_t is not None and scale_std_t is not None:
                x_gpu.sub_(scale_mean_t).div_(scale_std_t)
            y_gpu = torch.as_tensor(np.ascontiguousarray(y_train, dtype=np.float32)).to(device, non_blocking=False)
            w_gpu = torch.as_tensor(np.ascontiguousarray(w_arr, dtype=np.float32)).to(device, non_blocking=False)
            return x_gpu, y_gpu, w_gpu, False
        except RuntimeError:
            del x_gpu, y_gpu, w_gpu
            return None

    if is_compact_int and _check_cuda_vram_fits(x_raw_bytes + yw_bytes, device):
        x_gpu = None
        y_gpu = None
        w_gpu = None
        try:
            x_gpu = torch.as_tensor(np.ascontiguousarray(X_train)).to(device, non_blocking=False)
            y_gpu = torch.as_tensor(np.ascontiguousarray(y_train, dtype=np.float32)).to(device, non_blocking=False)
            w_gpu = torch.as_tensor(np.ascontiguousarray(w_arr, dtype=np.float32)).to(device, non_blocking=False)
            return x_gpu, y_gpu, w_gpu, True
        except RuntimeError:
            del x_gpu, y_gpu, w_gpu
            return None

    return None


def _try_move_val_to_gpu(
    X_val: np.ndarray,
    y_val: np.ndarray,
    device: "torch.device",
    scale_mean_t: Optional["torch.Tensor"],
    scale_std_t: Optional["torch.Tensor"],
) -> Optional[Tuple["torch.Tensor", "torch.Tensor", bool]]:
    """Stage validation fold tensors on GPU if they fit within 35% of remaining free VRAM."""
    if device.type != "cuda" or len(y_val) == 0:
        return None
    is_compact_int = X_val.dtype in (np.int8, np.uint8)
    x_raw_bytes = int(X_val.nbytes)
    x_f32_bytes = int(X_val.size) * 4
    y_bytes = int(len(y_val)) * 4
    full_f32_peak = (x_raw_bytes + x_f32_bytes + y_bytes) if is_compact_int else (x_f32_bytes + y_bytes)

    if _check_cuda_vram_fits(full_f32_peak, device):
        x_gpu = None
        y_gpu = None
        try:
            x_gpu = torch.as_tensor(np.ascontiguousarray(X_val)).to(device, non_blocking=False)
            if x_gpu.dtype != torch.float32:
                x_gpu = x_gpu.to(torch.float32)
            if scale_mean_t is not None and scale_std_t is not None:
                x_gpu.sub_(scale_mean_t).div_(scale_std_t)
            y_gpu = torch.as_tensor(np.ascontiguousarray(y_val, dtype=np.float32)).to(device, non_blocking=False)
            return x_gpu, y_gpu, False
        except RuntimeError:
            del x_gpu, y_gpu
            return None

    if is_compact_int and _check_cuda_vram_fits(x_raw_bytes + y_bytes, device):
        x_gpu = None
        y_gpu = None
        try:
            x_gpu = torch.as_tensor(np.ascontiguousarray(X_val)).to(device, non_blocking=False)
            y_gpu = torch.as_tensor(np.ascontiguousarray(y_val, dtype=np.float32)).to(device, non_blocking=False)
            return x_gpu, y_gpu, True
        except RuntimeError:
            del x_gpu, y_gpu
            return None

    return None


def _train_step_single_batch(
    net: "nn.Module",
    xb: "torch.Tensor",
    yb: "torch.Tensor",
    wb: "torch.Tensor",
    opt: "torch.optim.Optimizer",
    loss_fn: "nn.Module",
    loss_name: str,
    grad_clip: float,
    *,
    amp_enabled: bool,
    grad_scaler: Optional[Any],
) -> Optional["torch.Tensor"]:
    """Execute one forward/backward/step with optional FP16 AMP and NaN/Inf protection."""
    opt.zero_grad(set_to_none=True)
    with _make_amp_autocast(amp_enabled):
        pred = net(xb)
    loss = _compute_weighted_loss(pred, yb, wb, loss_fn, loss_name)
    if grad_scaler is not None:
        grad_scaler.scale(loss).backward()
        if grad_clip > 0.0:
            grad_scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), grad_clip)
        grad_scaler.step(opt)
        grad_scaler.update()
        return loss.detach()
    loss_val = float(loss.item())
    if not math.isfinite(loss_val):
        return None
    loss.backward()
    if grad_clip > 0.0:
        torch.nn.utils.clip_grad_norm_(net.parameters(), grad_clip)
    opt.step()
    return loss.detach()


def _run_train_epoch_gpu_resident(
    net: "nn.Module",
    X_gpu: "torch.Tensor",
    y_gpu: "torch.Tensor",
    w_gpu: "torch.Tensor",
    opt: "torch.optim.Optimizer",
    loss_fn: "nn.Module",
    device: "torch.device",
    grad_clip: float,
    *,
    batch_size: int,
    drop_last_batch: bool,
    batch_normalize: bool,
    scale_mean_t: Optional["torch.Tensor"],
    scale_std_t: Optional["torch.Tensor"],
    loss_name: str,
    amp_enabled: bool,
    grad_scaler: Optional[Any],
    generator: Optional["torch.Generator"],
) -> float:
    """Execute one on-GPU epoch using torch.randperm slicing with zero PCIe batch transfers."""
    net.train()
    n_samples = int(X_gpu.size(0))
    limit = (n_samples // batch_size) * batch_size if drop_last_batch else n_samples
    perm = torch.randperm(n_samples, generator=generator, device=device)
    running_t = torch.zeros((), device=device, dtype=torch.float64)
    seen_t = torch.zeros((), device=device, dtype=torch.int64)
    zero_f64 = torch.zeros((), device=device, dtype=torch.float64)
    zero_i64 = torch.zeros((), device=device, dtype=torch.int64)
    bs_full_t = torch.tensor(batch_size, device=device, dtype=torch.int64)

    for start in range(0, limit, batch_size):
        idx = perm[start : start + batch_size]
        xb = X_gpu.index_select(0, idx)
        if batch_normalize:
            xb = _normalize_feature_batch(xb, scale_mean_t, scale_std_t)
        yb = y_gpu.index_select(0, idx)
        wb = w_gpu.index_select(0, idx)
        loss_t = _train_step_single_batch(
            net, xb, yb, wb, opt, loss_fn, loss_name, grad_clip,
            amp_enabled=amp_enabled, grad_scaler=grad_scaler,
        )
        if loss_t is not None:
            bs = int(xb.size(0))
            bs_t = bs_full_t if bs == batch_size else torch.tensor(bs, device=device, dtype=torch.int64)
            is_fin = torch.isfinite(loss_t)
            running_t = running_t + torch.where(is_fin, loss_t.to(torch.float64) * bs, zero_f64)
            seen_t = seen_t + torch.where(is_fin, bs_t, zero_i64)
    n_seen = int(seen_t.item())
    return float(running_t.item()) / max(1, n_seen) if n_seen > 0 else float("inf")


def _run_train_epoch(
    net: "nn.Module",
    train_loader: "DataLoader",
    opt: "torch.optim.Optimizer",
    loss_fn: "nn.Module",
    device: "torch.device",
    grad_clip: float,
    *,
    scale_mean_t: Optional["torch.Tensor"] = None,
    scale_std_t: Optional["torch.Tensor"] = None,
    loss_name: str = "mse",
    amp_enabled: bool = False,
    grad_scaler: Optional[Any] = None,
) -> float:
    """Execute one mini-batch DataLoader training epoch and return the weighted mean loss."""
    net.train()
    running_t = torch.zeros((), device=device, dtype=torch.float64)
    seen_t = torch.zeros((), device=device, dtype=torch.int64)
    zero_f64 = torch.zeros((), device=device, dtype=torch.float64)
    zero_i64 = torch.zeros((), device=device, dtype=torch.int64)

    for xb, yb, wb in train_loader:
        xb = xb.to(device, non_blocking=True)
        xb = _normalize_feature_batch(xb, scale_mean_t, scale_std_t)
        yb = yb.to(device, non_blocking=True)
        wb = wb.to(device, non_blocking=True)
        loss_t = _train_step_single_batch(
            net, xb, yb, wb, opt, loss_fn, loss_name, grad_clip,
            amp_enabled=amp_enabled, grad_scaler=grad_scaler,
        )
        if loss_t is not None:
            bs = int(xb.size(0))
            is_fin = torch.isfinite(loss_t)
            running_t = running_t + torch.where(is_fin, loss_t.to(torch.float64) * bs, zero_f64)
            seen_t = seen_t + torch.where(is_fin, torch.tensor(bs, device=device, dtype=torch.int64), zero_i64)
    n_seen = int(seen_t.item())
    return float(running_t.item()) / max(1, n_seen) if n_seen > 0 else float("inf")


def _evaluate_val_epoch_gpu_resident(
    net: "nn.Module",
    X_gpu: "torch.Tensor",
    y_gpu: "torch.Tensor",
    loss_fn: "nn.Module",
    device: "torch.device",
    *,
    batch_size: int,
    batch_normalize: bool,
    scale_mean_t: Optional["torch.Tensor"],
    scale_std_t: Optional["torch.Tensor"],
    loss_name: str,
    amp_enabled: bool,
) -> float:
    """Evaluate mean validation loss directly over GPU-resident tensors."""
    net.eval()
    n_val = int(X_gpu.size(0))
    val_run_t = torch.zeros((), device=device, dtype=torch.float64)
    val_seen_t = torch.zeros((), device=device, dtype=torch.int64)
    zero_f64 = torch.zeros((), device=device, dtype=torch.float64)
    zero_i64 = torch.zeros((), device=device, dtype=torch.int64)
    bs_full_t = torch.tensor(batch_size, device=device, dtype=torch.int64)

    with torch.no_grad():
        for start in range(0, n_val, batch_size):
            xb = X_gpu[start : start + batch_size]
            if batch_normalize:
                xb = _normalize_feature_batch(xb, scale_mean_t, scale_std_t)
            yb = y_gpu[start : start + batch_size]
            with _make_amp_autocast(amp_enabled):
                pred = net(xb)
            batch_loss = _compute_weighted_loss(pred, yb, None, loss_fn, loss_name).detach()
            bs = int(xb.size(0))
            bs_t = bs_full_t if bs == batch_size else torch.tensor(bs, device=device, dtype=torch.int64)
            is_fin = torch.isfinite(batch_loss)
            val_run_t = val_run_t + torch.where(is_fin, batch_loss.to(torch.float64) * bs, zero_f64)
            val_seen_t = val_seen_t + torch.where(is_fin, bs_t, zero_i64)
    n_seen = int(val_seen_t.item())
    return float(val_run_t.item()) / max(1, n_seen) if n_seen > 0 else float("inf")


def _evaluate_val_epoch(
    net: "nn.Module",
    val_loader: "DataLoader",
    loss_fn: "nn.Module",
    device: "torch.device",
    *,
    scale_mean_t: Optional["torch.Tensor"] = None,
    scale_std_t: Optional["torch.Tensor"] = None,
    loss_name: str = "mse",
    amp_enabled: bool = False,
) -> float:
    """Evaluate mean validation loss across all validation DataLoader mini-batches."""
    net.eval()
    val_run_t = torch.zeros((), device=device, dtype=torch.float64)
    val_seen_t = torch.zeros((), device=device, dtype=torch.int64)
    zero_f64 = torch.zeros((), device=device, dtype=torch.float64)
    zero_i64 = torch.zeros((), device=device, dtype=torch.int64)

    with torch.no_grad():
        for xb, yb in val_loader:
            xb = xb.to(device, non_blocking=True)
            xb = _normalize_feature_batch(xb, scale_mean_t, scale_std_t)
            yb = yb.to(device, non_blocking=True)
            with _make_amp_autocast(amp_enabled):
                pred = net(xb)
            batch_loss = _compute_weighted_loss(pred, yb, None, loss_fn, loss_name).detach()
            bs = int(xb.size(0))
            is_fin = torch.isfinite(batch_loss)
            val_run_t = val_run_t + torch.where(is_fin, batch_loss.to(torch.float64) * bs, zero_f64)
            val_seen_t = val_seen_t + torch.where(is_fin, torch.tensor(bs, device=device, dtype=torch.int64), zero_i64)
    n_seen = int(val_seen_t.item())
    return float(val_run_t.item()) / max(1, n_seen) if n_seen > 0 else float("inf")


def _train_torch_model(
    net: "nn.Module",
    X_train: np.ndarray,
    y_train: np.ndarray,
    sample_weight: Optional[np.ndarray],
    *,
    X_val: Optional[np.ndarray],
    y_val: Optional[np.ndarray],
    device: "torch.device",
    optimizer_name: str,
    lr: float,
    weight_decay: float,
    batch_size: int,
    n_epochs: int,
    early_stopping_patience: int,
    scheduler: str,
    loss_name: str,
    grad_clip: float,
    context: str,
    fit_start_t: Optional[float],
    scale_mean: Optional[np.ndarray] = None,
    scale_std: Optional[np.ndarray] = None,
    use_amp: Optional[bool] = None,
    use_compile: bool = False,
    random_state: int = 42,
    huber_delta: float = 0.25,
) -> _TrainResult:
    """Mini-batch training loop with GPU-resident fold staging, FP16 AMP, and fail-safe guards."""
    if not TORCH_AVAILABLE:
        raise ImportError("PyTorch is required for training.")

    w_arr = (
        np.asarray(sample_weight, dtype=np.float32)
        if sample_weight is not None
        else np.ones(len(y_train), dtype=np.float32)
    )
    drop_last_batch = len(y_train) > batch_size and (len(y_train) % batch_size) == 1
    has_val = (X_val is not None) and (y_val is not None) and len(y_val) > 0
    val_batch_size = max(1024, batch_size)

    amp_enabled = _resolve_use_amp(use_amp, device)
    grad_scaler = _build_grad_scaler(amp_enabled)
    scale_mean_t = (
        torch.as_tensor(scale_mean, dtype=torch.float32, device=device)
        if scale_mean is not None
        else None
    )
    scale_std_t = (
        torch.as_tensor(scale_std, dtype=torch.float32, device=device)
        if scale_std is not None
        else None
    )

    train_gpu = _try_move_train_to_gpu(X_train, y_train, w_arr, device, scale_mean_t, scale_std_t)
    val_gpu = (
        _try_move_val_to_gpu(X_val, y_val, device, scale_mean_t, scale_std_t)
        if (has_val and X_val is not None and y_val is not None)
        else None
    )

    train_loader: Optional[DataLoader] = None
    val_loader: Optional[DataLoader] = None
    gpu_gen: Optional[torch.Generator] = None
    if train_gpu is None:
        x_tr_tensor = (
            torch.as_tensor(X_train)
            if (X_train.dtype in (np.int8, np.uint8) and scale_mean_t is not None)
            else torch.as_tensor(X_train, dtype=torch.float32)
        )
        train_ds = TensorDataset(
            x_tr_tensor,
            torch.as_tensor(y_train, dtype=torch.float32),
            torch.as_tensor(w_arr, dtype=torch.float32),
        )
        cpu_gen = torch.Generator()
        cpu_gen.manual_seed(int(random_state))
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            drop_last=drop_last_batch,
            pin_memory=(device.type == "cuda"),
            num_workers=0,
            generator=cpu_gen,
        )
    else:
        gpu_gen = torch.Generator(device=device)
        gpu_gen.manual_seed(int(random_state))

    if has_val and val_gpu is None and X_val is not None and y_val is not None:
        x_va_tensor = (
            torch.as_tensor(X_val)
            if (X_val.dtype in (np.int8, np.uint8) and scale_mean_t is not None)
            else torch.as_tensor(X_val, dtype=torch.float32)
        )
        val_loader = DataLoader(
            TensorDataset(x_va_tensor, torch.as_tensor(y_val, dtype=torch.float32)),
            batch_size=val_batch_size,
            shuffle=False,
            pin_memory=(device.type == "cuda"),
            num_workers=0,
        )

    base_net = net.to(device)
    train_net = _maybe_compile_model(base_net, use_compile=use_compile)
    opt = _build_torch_optimizer(base_net, optimizer_name, lr, weight_decay)
    sched = _build_torch_scheduler(opt, scheduler, n_epochs)
    loss_fn = _build_torch_loss(loss_name, huber_delta=huber_delta)

    best_val = float("inf")
    best_state: Optional[Dict[str, Any]] = None
    patience_counter = 0
    last_train_loss = float("inf")
    epochs_run = 0

    try:
        for epoch in range(n_epochs):
            if is_cv_time_guard_active():
                check_time_budget(fit_start_t, context=context)

            try:
                if train_gpu is not None:
                    last_train_loss = _run_train_epoch_gpu_resident(
                        train_net,
                        train_gpu[0],
                        train_gpu[1],
                        train_gpu[2],
                        opt,
                        loss_fn,
                        device,
                        grad_clip,
                        batch_size=batch_size,
                        drop_last_batch=drop_last_batch,
                        batch_normalize=train_gpu[3],
                        scale_mean_t=scale_mean_t,
                        scale_std_t=scale_std_t,
                        loss_name=loss_name,
                        amp_enabled=amp_enabled,
                        grad_scaler=grad_scaler,
                        generator=gpu_gen,
                    )
                else:
                    assert train_loader is not None
                    last_train_loss = _run_train_epoch(
                        train_net,
                        train_loader,
                        opt,
                        loss_fn,
                        device,
                        grad_clip,
                        scale_mean_t=scale_mean_t,
                        scale_std_t=scale_std_t,
                        loss_name=loss_name,
                        amp_enabled=amp_enabled,
                        grad_scaler=grad_scaler,
                    )
            except Exception as exc:
                if train_net is not base_net:
                    warnings.warn(
                        f"torch.compile execution failed ({exc}); falling back to eager mode.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    train_net = base_net
                    if train_gpu is not None:
                        last_train_loss = _run_train_epoch_gpu_resident(
                            train_net,
                            train_gpu[0],
                            train_gpu[1],
                            train_gpu[2],
                            opt,
                            loss_fn,
                            device,
                            grad_clip,
                            batch_size=batch_size,
                            drop_last_batch=drop_last_batch,
                            batch_normalize=train_gpu[3],
                            scale_mean_t=scale_mean_t,
                            scale_std_t=scale_std_t,
                            loss_name=loss_name,
                            amp_enabled=amp_enabled,
                            grad_scaler=grad_scaler,
                            generator=gpu_gen,
                        )
                    else:
                        assert train_loader is not None
                        last_train_loss = _run_train_epoch(
                            train_net,
                            train_loader,
                            opt,
                            loss_fn,
                            device,
                            grad_clip,
                            scale_mean_t=scale_mean_t,
                            scale_std_t=scale_std_t,
                            loss_name=loss_name,
                            amp_enabled=amp_enabled,
                            grad_scaler=grad_scaler,
                        )
                else:
                    raise

            if isinstance(sched, torch.optim.lr_scheduler.CosineAnnealingLR):
                sched.step()

            if has_val:
                if val_gpu is not None:
                    val_loss = _evaluate_val_epoch_gpu_resident(
                        base_net,
                        val_gpu[0],
                        val_gpu[1],
                        loss_fn,
                        device,
                        batch_size=val_batch_size,
                        batch_normalize=val_gpu[2],
                        scale_mean_t=scale_mean_t,
                        scale_std_t=scale_std_t,
                        loss_name=loss_name,
                        amp_enabled=amp_enabled,
                    )
                else:
                    assert val_loader is not None
                    val_loss = _evaluate_val_epoch(
                        base_net,
                        val_loader,
                        loss_fn,
                        device,
                        scale_mean_t=scale_mean_t,
                        scale_std_t=scale_std_t,
                        loss_name=loss_name,
                        amp_enabled=amp_enabled,
                    )
                if isinstance(sched, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    sched.step(val_loss)
                if val_loss + 1e-8 < best_val:
                    best_val = val_loss
                    best_state = {k: v.detach().clone().cpu() for k, v in base_net.state_dict().items()}
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if early_stopping_patience > 0 and patience_counter >= early_stopping_patience:
                        epochs_run = epoch + 1
                        break
            else:
                best_state = {k: v.detach().clone().cpu() for k, v in base_net.state_dict().items()}
                best_val = last_train_loss
            epochs_run = epoch + 1
    finally:
        del train_gpu, val_gpu, scale_mean_t, scale_std_t, train_loader, val_loader

    if best_state is not None:
        base_net.load_state_dict(best_state)
    base_net.eval()
    return _TrainResult(
        model=base_net,
        n_epochs_run=epochs_run,
        best_val_loss=best_val,
        train_loss_final=last_train_loss,
    )


# ---------------------------------------------------------------------------
# Gradient-based input attribution (for feature importance)
# ---------------------------------------------------------------------------
def _gradient_input_importance(
    net: "nn.Module",
    X: np.ndarray,
    device: "torch.device",
    batch_size: int = 4096,
    *,
    scale_mean: Optional[np.ndarray] = None,
    scale_std: Optional[np.ndarray] = None,
) -> np.ndarray:
    if not TORCH_AVAILABLE or len(X) == 0:
        return np.zeros(X.shape[1], dtype=np.float64)
    net = net.to(device).eval()
    scale_mean_t = (
        torch.as_tensor(scale_mean, dtype=torch.float32, device=device)
        if scale_mean is not None
        else None
    )
    scale_std_t = (
        torch.as_tensor(scale_std, dtype=torch.float32, device=device)
        if scale_std is not None
        else None
    )
    imp = np.zeros(X.shape[1], dtype=np.float64)
    n_seen = 0
    try:
        with torch.enable_grad():
            for s in range(0, len(X), batch_size):
                xb_raw = torch.as_tensor(X[s:s + batch_size], device=device)
                xb = _normalize_feature_batch(xb_raw, scale_mean_t, scale_std_t).detach()
                xb.requires_grad_(True)
                pred = net(xb)
                pred.sum().backward()
                g = xb.grad.detach().cpu().numpy()
                imp += np.sum(np.abs(g), axis=0)
                n_seen += g.shape[0]
    finally:
        del scale_mean_t, scale_std_t
    return imp / max(1, n_seen)


# ---------------------------------------------------------------------------
# Base class for all DL estimators
# ---------------------------------------------------------------------------
class _BaseDeepNumeraiEstimator(BaseNumeraiEstimator):
    """Shared plumbing for every PyTorch-backed Numerai estimator."""

    def __init__(
        self,
        extractor: Optional[NumeraiExtractions] = None,
        # BaseNumeraiEstimator shared parameters
        top_k: Optional[int] = None,
        correlation_method: Optional[str] = None,
        abs_corr: bool = True,
        era_weighting: Optional[str] = None,
        recency_decay: Optional[float] = 0.005,
        prediction_transform: Optional[str] = None,
        bias_correction: Optional[str] = None,
        walk_forward_step_eras: Optional[int] = None,
        walk_forward_window: str = "expanding",
        target_horizon_eras: int = 4,
        era_stride: int = 1,
        era_col: str = "era",
        target_col: str = "target",
        verbose: int = 0,
        random_state: int = 42,
        # Deep-learning shared parameters
        hidden_size: int = 256,
        n_layers: int = 3,
        activation: str = "geglu",
        dropout: float = 0.1,
        use_batch_norm: bool = True,
        optimizer: str = "adamw",
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 2048,
        n_epochs: int = 25,
        early_stopping_patience: int = 0,
        scheduler: str = "cosine",
        loss: str = "mse",
        huber_delta: float = 0.25,
        grad_clip: float = 1.0,
        val_fraction: float = 0.10,
        prefer_gpu: bool = True,
        n_jobs: int = -1,
        use_amp: Optional[bool] = None,
        use_compile: bool = False,
    ):
        super().__init__(
            extractor=extractor,
            top_k=top_k,
            correlation_method=correlation_method,
            abs_corr=abs_corr,
            era_weighting=era_weighting,
            recency_decay=recency_decay,
            prediction_transform=prediction_transform,
            bias_correction=bias_correction,
            walk_forward_step_eras=walk_forward_step_eras,
            walk_forward_window=walk_forward_window,
            target_horizon_eras=target_horizon_eras,
            era_stride=era_stride,
            era_col=era_col,
            target_col=target_col,
            verbose=verbose,
            random_state=random_state,
        )
        self.hidden_size = hidden_size
        self.n_layers = n_layers
        self.activation = activation
        self.dropout = dropout
        self.use_batch_norm = use_batch_norm
        self.optimizer = optimizer
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.n_epochs = n_epochs
        self.early_stopping_patience = early_stopping_patience
        self.scheduler = scheduler
        self.loss = loss
        self.huber_delta = huber_delta
        self.grad_clip = grad_clip
        self.val_fraction = val_fraction
        self.prefer_gpu = prefer_gpu
        self.n_jobs = n_jobs
        self.use_amp = use_amp
        self.use_compile = use_compile

    # Subclasses implement _build_net(in_features) -> nn.Module
    def _build_net(self, in_features: int) -> "nn.Module":  # pragma: no cover
        raise NotImplementedError

    def _split_val(self, X: np.ndarray, y: np.ndarray,
                   w: Optional[np.ndarray]) -> Tuple[np.ndarray, np.ndarray,
                                                    Optional[np.ndarray],
                                                    np.ndarray, np.ndarray,
                                                    Optional[np.ndarray]]:
        val_frac = float(np.clip(self.val_fraction, 0.0, 0.5))
        if val_frac <= 0.0 or len(y) < 64:
            return (
                X,
                y,
                w,
                np.empty((0, X.shape[1]), dtype=X.dtype),
                np.empty(0, dtype=np.float32),
                None,
            )
        rng = np.random.RandomState(int(self.random_state))
        n = len(y)
        idx = rng.permutation(n)
        n_val = max(1, int(round(n * val_frac)))
        vi, ti = idx[:n_val], idx[n_val:]
        return (X[ti], y[ti], w[ti] if w is not None else None,
                X[vi], y[vi], w[vi] if w is not None else None)

    def fit(self, X: Any, y: Any, sample_weight: Optional[Any] = None,
            eras: Optional[Any] = None) -> "_BaseDeepNumeraiEstimator":
        return self._fit_with_fail_safe(
            self._fit_impl, X, y,
            sample_weight=sample_weight, eras=eras,
            context=f"{type(self).__name__}.fit",
        )

    def _fit_impl(self, X: Any, y: Any, sample_weight: Optional[Any] = None,
                  eras: Optional[Any] = None) -> "_BaseDeepNumeraiEstimator":
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch is required for dl_utils estimators.")
        fit_start_t = (get_active_fold_start() or time.perf_counter()) \
            if is_cv_time_guard_active() else None

        features_df, _, target_values, _, sample_weights, era_values = \
            self._prepare_fit_inputs(X, y, sample_weight=sample_weight,
                                     eras=eras, return_matrix=False)
        check_time_budget(fit_start_t, context=f"{type(self).__name__}.fit")

        selected_cols = list(self.selected_feature_names_)
        selected_df = (features_df
                       if list(features_df.columns) == selected_cols
                       else features_df[selected_cols])
        X_np = _extract_feature_matrix(selected_df)
        y_np = np.asarray(target_values, dtype=np.float32).ravel()
        w_np = (np.asarray(sample_weights, dtype=np.float32).ravel()
                if sample_weights is not None else None)

        check_memory_budget(X_np.nbytes * 4,
                            context=f"{type(self).__name__}.fit")

        X_tr, y_tr, w_tr, X_va, y_va, w_va = self._split_val(X_np, y_np, w_np)
        scaler = self._build_scaler(X_tr)
        scale_mean, scale_std = _extract_standard_scaler_stats(scaler)
        if scale_mean is not None and scale_std is not None:
            X_tr_in = X_tr
            X_va_in = X_va
        else:
            X_tr_in = np.asarray(scaler.transform(X_tr), dtype=np.float32)
            X_va_in = (
                np.asarray(scaler.transform(X_va), dtype=np.float32)
                if len(X_va) > 0
                else np.empty((0, X_tr_in.shape[1]), dtype=np.float32)
            )

        device = _acquire_dl_device(bool(self.prefer_gpu))
        try:
            _seed_everything(int(self.random_state))
            net = self._build_net(X_tr_in.shape[1])
            _init_dl_weights(net, str(self.activation))
            batch_size = max(1, int(self.batch_size))
            res = _train_torch_model(
                net, X_tr_in, y_tr, w_tr,
                X_val=X_va_in, y_val=y_va,
                device=device,
                optimizer_name=str(self.optimizer),
                lr=float(self.learning_rate),
                weight_decay=float(self.weight_decay),
                batch_size=batch_size,
                n_epochs=max(1, int(self.n_epochs)),
                early_stopping_patience=int(self.early_stopping_patience),
                scheduler=str(self.scheduler),
                loss_name=str(self.loss),
                grad_clip=float(self.grad_clip),
                context=f"{type(self).__name__}.fit",
                fit_start_t=fit_start_t,
                scale_mean=scale_mean,
                scale_std=scale_std,
                use_amp=self.use_amp,
                use_compile=bool(self.use_compile),
                random_state=int(self.random_state),
                huber_delta=float(self.huber_delta),
            )

            self.model_ = res.model.to("cpu").eval()
            self.scaler_ = scaler
            self.device_ = device
            self.n_epochs_run_ = res.n_epochs_run
            self.best_val_loss_ = res.best_val_loss
            self.train_loss_final_ = res.train_loss_final

            # Feature importances via gradient attribution on the scaled training slice
            try:
                if scale_mean is not None and scale_std is not None:
                    imp = _gradient_input_importance(
                        self.model_,
                        X_np,
                        device,
                        batch_size=batch_size,
                        scale_mean=scale_mean,
                        scale_std=scale_std,
                    )
                else:
                    X_np_s = np.asarray(scaler.transform(X_np), dtype=np.float32)
                    imp = _gradient_input_importance(
                        self.model_, X_np_s, device, batch_size=batch_size
                    )
                    del X_np_s
            except Exception:
                imp = np.zeros(len(selected_cols), dtype=np.float64)
            self.model_ = self.model_.to("cpu").eval()
            self.feature_importances_ = np.asarray(imp, dtype=np.float64)
            self.feature_importance_df_ = (
                pd.DataFrame({
                    "feature": selected_cols,
                    "gain_importance": imp,
                    "split_importance": imp,
                    "train_corr": np.asarray(self.selected_corrs_, dtype=np.float64),
                })
                .sort_values(["gain_importance"], ascending=False, kind="stable")
                .reset_index(drop=True)
            )

            if self.bias_correction not in (None, False, "None", "none", ""):
                raw_train_pred = self._raw_predict(X_np, _device=device)
                self._fit_bias_correction(target_values, raw_train_pred, era_values)
                del raw_train_pred
            else:
                self.learned_bias_offset_ = 0.0
        finally:
            _release_dl_device(device)

        del X_np, y_np, X_tr, y_tr, X_va, y_va, X_tr_in, X_va_in
        gc.collect()
        return self

    # Subclasses may override for custom scaling (default: StandardScaler)
    def _build_scaler(self, X_tr: np.ndarray) -> StandardScaler:
        scaler = StandardScaler().fit(X_tr)
        return scaler

    def _raw_predict(
        self,
        X: np.ndarray,
        *,
        _device: Optional["torch.device"] = None,
    ) -> np.ndarray:
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch is required for dl_utils estimators.")
        X_arr = X if (isinstance(X, np.ndarray) and X.dtype in (np.int8, np.uint8, np.float32)) else np.asarray(X, dtype=np.float32)
        if len(X_arr) == 0:
            return np.empty(0, dtype=np.float64)
        scale_mean, scale_std = _extract_standard_scaler_stats(self.scaler_)
        if scale_mean is None or scale_std is None:
            X_in = np.asarray(self.scaler_.transform(np.asarray(X_arr, dtype=np.float32)), dtype=np.float32)
        else:
            X_in = X_arr

        owns_device = _device is None
        device = _acquire_dl_device(bool(self.prefer_gpu)) if owns_device else _device
        assert device is not None
        amp_enabled = _resolve_use_amp(self.use_amp, device)
        batch_size = max(1, int(self.batch_size))
        scale_mean_t = (
            torch.as_tensor(scale_mean, dtype=torch.float32, device=device)
            if scale_mean is not None
            else None
        )
        scale_std_t = (
            torch.as_tensor(scale_std, dtype=torch.float32, device=device)
            if scale_std is not None
            else None
        )
        outs: List[np.ndarray] = []
        try:
            self.model_.to(device).eval()
            with torch.no_grad():
                for s in range(0, len(X_in), batch_size):
                    xb = torch.as_tensor(X_in[s:s + batch_size], device=device)
                    xb = _normalize_feature_batch(xb, scale_mean_t, scale_std_t)
                    with _make_amp_autocast(amp_enabled):
                        pred = self.model_(xb)
                    outs.append(pred.float().detach().cpu().numpy())
        finally:
            self.model_.to("cpu").eval()
            del scale_mean_t, scale_std_t
            if owns_device:
                _release_dl_device(device)
        return np.concatenate(outs, axis=0)

    def predict(self, X: Any) -> np.ndarray:
        aborted = self._aborted_predict(X)
        if aborted is not None:
            return aborted
        if not hasattr(self, "model_"):
            raise ValueError(
                f"{type(self).__name__} must be fitted before calling predict.")
        features_df, era_values = self._prepare_predict_df(X)
        selected_cols = list(self.selected_feature_names_)
        selected_df = (features_df
                       if list(features_df.columns) == selected_cols
                       else features_df[selected_cols])
        X_np = _extract_feature_matrix(selected_df)
        raw_pred = self._raw_predict(X_np)
        del X_np, selected_df, features_df
        return self._apply_prediction_transform(raw_pred, era_values)


# ---------------------------------------------------------------------------
# Concrete estimators
# ---------------------------------------------------------------------------
class MLPNumeraiEstimator(_BaseDeepNumeraiEstimator):
    """Plain MLP with configurable hidden sizes and activation."""

    def __init__(
        self,
        extractor: Optional[NumeraiExtractions] = None,
        top_k: Optional[int] = None,
        correlation_method: Optional[str] = None,
        abs_corr: bool = True,
        era_weighting: Optional[str] = None,
        recency_decay: Optional[float] = 0.005,
        prediction_transform: Optional[str] = None,
        bias_correction: Optional[str] = None,
        walk_forward_step_eras: Optional[int] = None,
        walk_forward_window: str = "expanding",
        target_horizon_eras: int = 4,
        era_stride: int = 1,
        era_col: str = "era",
        target_col: str = "target",
        verbose: int = 0,
        random_state: int = 42,
        hidden_sizes: Sequence[int] = (256, 128),
        activation: str = "geglu",
        dropout: float = 0.1,
        use_batch_norm: bool = True,
        optimizer: str = "adamw",
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 2048,
        n_epochs: int = 25,
        early_stopping_patience: int = 0,
        scheduler: str = "cosine",
        loss: str = "mse",
        huber_delta: float = 0.25,
        grad_clip: float = 1.0,
        val_fraction: float = 0.10,
        prefer_gpu: bool = True,
        n_jobs: int = -1,
        use_amp: Optional[bool] = None,
        use_compile: bool = False,
    ):
        super().__init__(
            extractor=extractor,
            top_k=top_k,
            correlation_method=correlation_method,
            abs_corr=abs_corr,
            era_weighting=era_weighting,
            recency_decay=recency_decay,
            prediction_transform=prediction_transform,
            bias_correction=bias_correction,
            walk_forward_step_eras=walk_forward_step_eras,
            walk_forward_window=walk_forward_window,
            target_horizon_eras=target_horizon_eras,
            era_stride=era_stride,
            era_col=era_col,
            target_col=target_col,
            verbose=verbose,
            random_state=random_state,
            activation=activation,
            dropout=dropout,
            use_batch_norm=use_batch_norm,
            optimizer=optimizer,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            batch_size=batch_size,
            n_epochs=n_epochs,
            early_stopping_patience=early_stopping_patience,
            scheduler=scheduler,
            loss=loss,
            huber_delta=huber_delta,
            grad_clip=grad_clip,
            val_fraction=val_fraction,
            prefer_gpu=prefer_gpu,
            n_jobs=n_jobs,
            use_amp=use_amp,
            use_compile=use_compile,
        )
        self.hidden_sizes = hidden_sizes

    def _build_net(self, in_features: int) -> "nn.Module":
        return _MLPNet(
            in_features,
            hidden_sizes=tuple(int(h) for h in self.hidden_sizes),
            activation=str(self.activation),
            dropout=float(self.dropout),
            use_batch_norm=bool(self.use_batch_norm),
        )


class RealMLPNumeraiEstimator(_BaseDeepNumeraiEstimator):
    """'Real' MLP — batch-norm + dropout + residual connections + learned scale."""

    def _build_net(self, in_features: int) -> "nn.Module":
        return _RealMLPNet(
            in_features,
            hidden_size=int(self.hidden_size),
            n_layers=int(self.n_layers),
            activation=str(self.activation),
            dropout=float(self.dropout),
            use_batch_norm=bool(self.use_batch_norm),
        )


class TabMNumeraiEstimator(_BaseDeepNumeraiEstimator):
    """TabM — parallel ensemble of MLPs with sorted averaging."""

    def __init__(
        self,
        extractor: Optional[NumeraiExtractions] = None,
        top_k: Optional[int] = None,
        correlation_method: Optional[str] = None,
        abs_corr: bool = True,
        era_weighting: Optional[str] = None,
        recency_decay: Optional[float] = 0.005,
        prediction_transform: Optional[str] = None,
        bias_correction: Optional[str] = None,
        walk_forward_step_eras: Optional[int] = None,
        walk_forward_window: str = "expanding",
        target_horizon_eras: int = 4,
        era_stride: int = 1,
        era_col: str = "era",
        target_col: str = "target",
        verbose: int = 0,
        random_state: int = 42,
        hidden_size: int = 256,
        n_layers: int = 2,
        n_ensemble: int = 32,
        activation: str = "geglu",
        dropout: float = 0.1,
        use_batch_norm: bool = True,
        optimizer: str = "adamw",
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 2048,
        n_epochs: int = 25,
        early_stopping_patience: int = 0,
        scheduler: str = "cosine",
        loss: str = "mse",
        huber_delta: float = 0.25,
        grad_clip: float = 1.0,
        val_fraction: float = 0.10,
        prefer_gpu: bool = True,
        n_jobs: int = -1,
        use_amp: Optional[bool] = None,
        use_compile: bool = False,
    ):
        super().__init__(
            extractor=extractor,
            top_k=top_k,
            correlation_method=correlation_method,
            abs_corr=abs_corr,
            era_weighting=era_weighting,
            recency_decay=recency_decay,
            prediction_transform=prediction_transform,
            bias_correction=bias_correction,
            walk_forward_step_eras=walk_forward_step_eras,
            walk_forward_window=walk_forward_window,
            target_horizon_eras=target_horizon_eras,
            era_stride=era_stride,
            era_col=era_col,
            target_col=target_col,
            verbose=verbose,
            random_state=random_state,
            hidden_size=hidden_size,
            n_layers=n_layers,
            activation=activation,
            dropout=dropout,
            use_batch_norm=use_batch_norm,
            optimizer=optimizer,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            batch_size=batch_size,
            n_epochs=n_epochs,
            early_stopping_patience=early_stopping_patience,
            scheduler=scheduler,
            loss=loss,
            huber_delta=huber_delta,
            grad_clip=grad_clip,
            val_fraction=val_fraction,
            prefer_gpu=prefer_gpu,
            n_jobs=n_jobs,
            use_amp=use_amp,
            use_compile=use_compile,
        )
        self.n_ensemble = n_ensemble

    def _build_net(self, in_features: int) -> "nn.Module":
        return _TabMNet(
            in_features,
            hidden_size=int(self.hidden_size),
            n_layers=int(self.n_layers),
            n_ensemble=int(self.n_ensemble),
            activation=str(self.activation),
            dropout=float(self.dropout),
            use_batch_norm=bool(self.use_batch_norm),
        )


class ResNetNumeraiEstimator(_BaseDeepNumeraiEstimator):
    """Tabular ResNet — pre-activation residual blocks."""

    def __init__(
        self,
        extractor: Optional[NumeraiExtractions] = None,
        top_k: Optional[int] = None,
        correlation_method: Optional[str] = None,
        abs_corr: bool = True,
        era_weighting: Optional[str] = None,
        recency_decay: Optional[float] = 0.005,
        prediction_transform: Optional[str] = None,
        bias_correction: Optional[str] = None,
        walk_forward_step_eras: Optional[int] = None,
        walk_forward_window: str = "expanding",
        target_horizon_eras: int = 4,
        era_stride: int = 1,
        era_col: str = "era",
        target_col: str = "target",
        verbose: int = 0,
        random_state: int = 42,
        hidden_size: int = 256,
        n_layers: int = 4,
        activation: str = "relu",
        dropout: float = 0.2,
        use_batch_norm: bool = True,
        optimizer: str = "adamw",
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 2048,
        n_epochs: int = 25,
        early_stopping_patience: int = 0,
        scheduler: str = "cosine",
        loss: str = "mse",
        huber_delta: float = 0.25,
        grad_clip: float = 1.0,
        val_fraction: float = 0.10,
        prefer_gpu: bool = True,
        n_jobs: int = -1,
        use_amp: Optional[bool] = None,
        use_compile: bool = False,
    ):
        super().__init__(
            extractor=extractor,
            top_k=top_k,
            correlation_method=correlation_method,
            abs_corr=abs_corr,
            era_weighting=era_weighting,
            recency_decay=recency_decay,
            prediction_transform=prediction_transform,
            bias_correction=bias_correction,
            walk_forward_step_eras=walk_forward_step_eras,
            walk_forward_window=walk_forward_window,
            target_horizon_eras=target_horizon_eras,
            era_stride=era_stride,
            era_col=era_col,
            target_col=target_col,
            verbose=verbose,
            random_state=random_state,
            hidden_size=hidden_size,
            n_layers=n_layers,
            activation=activation,
            dropout=dropout,
            use_batch_norm=use_batch_norm,
            optimizer=optimizer,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            batch_size=batch_size,
            n_epochs=n_epochs,
            early_stopping_patience=early_stopping_patience,
            scheduler=scheduler,
            loss=loss,
            huber_delta=huber_delta,
            grad_clip=grad_clip,
            val_fraction=val_fraction,
            prefer_gpu=prefer_gpu,
            n_jobs=n_jobs,
            use_amp=use_amp,
            use_compile=use_compile,
        )

    def _build_net(self, in_features: int) -> "nn.Module":
        return _ResNetTabular(
            in_features,
            hidden_size=int(self.hidden_size),
            n_layers=int(self.n_layers),
            activation=str(self.activation),
            dropout=float(self.dropout),
            use_batch_norm=bool(self.use_batch_norm),
        )


# Backwards-compatible aliases
DeepMLPNumeraiEstimator = RealMLPNumeraiEstimator


# ---------------------------------------------------------------------------
# Pipeline & search-space builders (keeps notebooks free of def / lambda)
# ---------------------------------------------------------------------------
DL_ESTIMATOR_CLASSES: Dict[str, type] = {
    "MLP": MLPNumeraiEstimator,
    "RealMLP": RealMLPNumeraiEstimator,
    "TabM": TabMNumeraiEstimator,
    "ResNet": ResNetNumeraiEstimator,
}


def build_dl_pipelines(
    dl_models: Sequence[str],
    extractor: NumeraiExtractions,
    *,
    era_weighting: Optional[str] = None,
    recency_decay: Optional[float] = 0.005,
    walk_forward_window: str = "expanding",
    target_horizon_eras: int = 4,
    era_col: str = "era",
    target_col: str = "target",
    use_amp: Optional[bool] = None,
    use_compile: bool = False,
    verbose: int = 0,
    random_state: int = 42,
) -> Dict[str, Pipeline]:
    """Instantiate one sklearn Pipeline per requested DL model tag."""
    pipelines: Dict[str, Pipeline] = {}
    for tag in dl_models:
        if tag not in DL_ESTIMATOR_CLASSES:
            raise ValueError(
                f"Unknown DL model tag {tag!r}. Expected one of {sorted(DL_ESTIMATOR_CLASSES)}."
            )
        est_cls = DL_ESTIMATOR_CLASSES[tag]
        est = est_cls(extractor=clone(extractor))
        est.set_params(
            top_k=None,
            correlation_method=None,
            abs_corr=True,
            era_weighting=era_weighting,
            recency_decay=recency_decay,
            prediction_transform=None,
            bias_correction=None,
            walk_forward_step_eras=None,
            walk_forward_window=walk_forward_window,
            target_horizon_eras=target_horizon_eras,
            era_stride=1,
            era_col=era_col,
            target_col=target_col,
            use_amp=use_amp,
            use_compile=use_compile,
            verbose=verbose,
            random_state=random_state,
        )
        pipelines[tag] = Pipeline([("estimator", est)])
    return pipelines


# ---------------------------------------------------------------------------
# Interpretability helpers (mirror lgbm_utils / minirocket_utils)
# ---------------------------------------------------------------------------
def extract_dl_interpretability(
    fitted_models: Mapping[str, Any],
    *,
    model_name: str,
    top_n: int = 20,
    feature_groups: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    if model_name not in fitted_models:
        return {}
    fitted = fitted_models[model_name].named_steps["estimator"]
    cap = max(1, int(top_n))
    full_imp_df = getattr(fitted, "feature_importance_df_", pd.DataFrame())
    share_summary = build_feature_importance_share_and_group_summary(
        full_imp_df,
        feature_col="feature",
        importance_col="gain_importance",
        split_col="split_importance",
        feature_groups=feature_groups,
        top_n=cap,
    )
    n_params = sum(p.numel() for p in fitted.model_.parameters()) \
        if hasattr(fitted, "model_") else 0
    return {
        "model_name": str(model_name),
        "estimator_class": type(fitted).__name__,
        "n_parameters": int(n_params),
        "n_epochs_run": int(getattr(fitted, "n_epochs_run_", 0)),
        "best_val_loss": float(getattr(fitted, "best_val_loss_", float("nan"))),
        "selected_features": int(len(fitted.selected_feature_names_)),
        "top_importance_df": full_imp_df.head(cap).copy(),
        "share_summary": share_summary,
    }


def display_dl_interpretability(
    interpretability: Mapping[str, Any],
    *,
    results_dir: Optional[Any] = None,
    timestamp: str = "",
    experiment_name: str = "",
    save_results: bool = False,
) -> None:
    if not interpretability:
        return
    top_imp_df = interpretability.get("top_importance_df", pd.DataFrame())
    print(
        f"3D. {interpretability.get('estimator_class', 'DL')} Fitted Summary | "
        f"params={interpretability.get('n_parameters', 0):,} | "
        f"epochs={interpretability.get('n_epochs_run', 0)} | "
        f"best_val_loss={interpretability.get('best_val_loss', float('nan')):.4f} | "
        f"selected_features={interpretability.get('selected_features', 0)}"
    )
    display_compact_dataframe(
        top_imp_df,
        title=f"3D-i. Top {len(top_imp_df)} Features by Gradient Attribution:",
    )
    if plt is not None and len(top_imp_df):
        plot_imp_df = top_imp_df.sort_values("gain_importance", ascending=True)
        fig_imp, ax_imp = plt.subplots(figsize=(10, 6))
        ax_imp.barh(plot_imp_df["feature"], plot_imp_df["gain_importance"],
                    color="#7c3aed", alpha=0.85)
        ax_imp.set_xlabel("Gradient Attribution Importance")
        ax_imp.set_title(f"3D-i. Top {len(plot_imp_df)} Features — "
                         f"{interpretability.get('estimator_class', 'DL')}")
        fig_imp.tight_layout()
        if save_results and results_dir is not None:
            out_dir = Path(results_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            fig_imp.savefig(out_dir /
                            f"{timestamp}_{experiment_name}_feature_importance.png",
                            dpi=140)
        plt.show()
        plt.close(fig_imp)
        del fig_imp
        gc.collect()
    share_summary = interpretability.get("share_summary")
    if share_summary:
        plot_interpretability_share_and_groups(
            share_summary,
            model_label=str(interpretability.get("estimator_class", "DL")),
            metric_label="Gradient Attribution",
            results_dir=results_dir,
            timestamp=timestamp,
            experiment_name=experiment_name,
            save_results=save_results,
        )