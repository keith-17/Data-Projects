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
import gc
import math
import os
import random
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
# Device + reproducibility helpers
# ---------------------------------------------------------------------------
def _resolve_torch_device(prefer_gpu: bool) -> "torch.device":
    if not TORCH_AVAILABLE:
        raise ImportError("PyTorch is required for dl_utils estimators.")
    if prefer_gpu and torch.cuda.is_available():
        return torch.device("cuda")
    if prefer_gpu and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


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
        self.bn = nn.BatchNorm1d(out_features) if use_batch_norm else nn.Identity()
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        h = self.linear(x)
        if self.act_name == "geglu":
            h = _GEGLU()(h)
        elif self.act_name == "relu":
            h = F.relu(h)
        elif self.act_name == "silu":
            h = F.silu(h)
        elif self.act_name == "tanh":
            h = torch.tanh(h)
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
# Shared training loop (batched, early-stopping, time/memory guarded)
# ---------------------------------------------------------------------------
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


def _build_torch_loss(loss_name: str) -> "nn.Module":
    """Instantiate the per-row PyTorch loss module."""
    if loss_name == "huber":
        return nn.HuberLoss(reduction="none", delta=1.0)
    if loss_name == "l1":
        return nn.L1Loss(reduction="none")
    return nn.MSELoss(reduction="none")


def _run_train_epoch(
    net: "nn.Module",
    train_loader: "DataLoader",
    opt: "torch.optim.Optimizer",
    loss_fn: "nn.Module",
    device: "torch.device",
    grad_clip: float,
) -> float:
    """Execute one mini-batch training epoch and return the weighted mean loss."""
    net.train()
    running = 0.0
    n_seen = 0
    for xb, yb, wb in train_loader:
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        wb = wb.to(device, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        pred = net(xb)
        loss = (loss_fn(pred, yb) * wb).mean()
        loss.backward()
        if grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(net.parameters(), grad_clip)
        opt.step()
        running += float(loss.item()) * xb.size(0)
        n_seen += xb.size(0)
    return running / max(1, n_seen)


def _evaluate_val_epoch(
    net: "nn.Module",
    val_loader: "DataLoader",
    loss_fn: "nn.Module",
    device: "torch.device",
) -> float:
    """Evaluate mean validation loss across all validation mini-batches."""
    net.eval()
    val_run = 0.0
    val_n = 0
    with torch.no_grad():
        for xb, yb in val_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            pred = net(xb)
            val_run += float(loss_fn(pred, yb).mean().item()) * xb.size(0)
            val_n += xb.size(0)
    return val_run / max(1, val_n)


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
) -> _TrainResult:
    """Mini-batch training loop with optional early stopping and fail-safe guards."""
    if not TORCH_AVAILABLE:
        raise ImportError("PyTorch is required for training.")

    train_ds = TensorDataset(
        torch.as_tensor(X_train, dtype=torch.float32),
        torch.as_tensor(y_train, dtype=torch.float32),
        torch.as_tensor(
            sample_weight if sample_weight is not None
            else np.ones(len(y_train), dtype=np.float32),
            dtype=torch.float32,
        ),
    )
    drop_last_batch = len(y_train) > batch_size and (len(y_train) % batch_size) == 1
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=drop_last_batch)

    has_val = (X_val is not None) and (y_val is not None) and len(y_val) > 0
    val_loader = (
        DataLoader(
            TensorDataset(
                torch.as_tensor(X_val, dtype=torch.float32),
                torch.as_tensor(y_val, dtype=torch.float32),
            ),
            batch_size=max(1024, batch_size),
            shuffle=False,
        )
        if has_val
        else None
    )

    net = net.to(device)
    opt = _build_torch_optimizer(net, optimizer_name, lr, weight_decay)
    sched = _build_torch_scheduler(opt, scheduler, n_epochs)
    loss_fn = _build_torch_loss(loss_name)

    best_val = float("inf")
    best_state: Optional[Dict[str, Any]] = None
    patience_counter = 0
    last_train_loss = float("inf")
    epochs_run = 0

    for epoch in range(n_epochs):
        if is_cv_time_guard_active():
            check_time_budget(fit_start_t, context=context)
        last_train_loss = _run_train_epoch(net, train_loader, opt, loss_fn, device, grad_clip)
        if isinstance(sched, torch.optim.lr_scheduler.CosineAnnealingLR):
            sched.step()

        if val_loader is not None:
            val_loss = _evaluate_val_epoch(net, val_loader, loss_fn, device)
            if isinstance(sched, torch.optim.lr_scheduler.ReduceLROnPlateau):
                sched.step(val_loss)
            if val_loss + 1e-8 < best_val:
                best_val = val_loss
                best_state = {k: v.detach().clone().cpu() for k, v in net.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1
                if early_stopping_patience > 0 and patience_counter >= early_stopping_patience:
                    epochs_run = epoch + 1
                    break
        else:
            best_state = {k: v.detach().clone().cpu() for k, v in net.state_dict().items()}
            best_val = last_train_loss
        epochs_run = epoch + 1

    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    return _TrainResult(
        model=net,
        n_epochs_run=epochs_run,
        best_val_loss=best_val,
        train_loss_final=last_train_loss,
    )


# ---------------------------------------------------------------------------
# Gradient-based input attribution (for feature importance)
# ---------------------------------------------------------------------------
def _gradient_input_importance(net: "nn.Module", X: np.ndarray,
                               device: "torch.device",
                               batch_size: int = 4096) -> np.ndarray:
    if not TORCH_AVAILABLE or len(X) == 0:
        return np.zeros(X.shape[1], dtype=np.float64)
    net = net.to(device).eval()
    imp = np.zeros(X.shape[1], dtype=np.float64)
    n_seen = 0
    with torch.enable_grad():
        for s in range(0, len(X), batch_size):
            xb = torch.as_tensor(X[s:s + batch_size], dtype=torch.float32,
                                 device=device)
            xb.requires_grad_(True)
            pred = net(xb)
            pred.sum().backward()
            g = xb.grad.detach().cpu().numpy()
            imp += np.sum(np.abs(g), axis=0)
            n_seen += g.shape[0]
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
        grad_clip: float = 1.0,
        val_fraction: float = 0.10,
        prefer_gpu: bool = True,
        n_jobs: int = -1,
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
        self.grad_clip = grad_clip
        self.val_fraction = val_fraction
        self.prefer_gpu = prefer_gpu
        self.n_jobs = n_jobs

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
                np.empty((0, X.shape[1]), dtype=np.float32),
                np.empty(0, dtype=np.float32),
                None,
            )
        _seed_everything(int(self.random_state))
        n = len(y)
        idx = np.random.permutation(n)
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
        X_np = selected_df.to_numpy(dtype=np.float32, copy=False)
        y_np = np.asarray(target_values, dtype=np.float32).ravel()
        w_np = (np.asarray(sample_weights, dtype=np.float32).ravel()
                if sample_weights is not None else None)

        check_memory_budget(X_np.nbytes * 4,
                            context=f"{type(self).__name__}.fit")

        X_tr, y_tr, w_tr, X_va, y_va, w_va = self._split_val(X_np, y_np, w_np)
        scaler = self._build_scaler(X_tr)
        X_tr_s = scaler.transform(X_tr)
        X_va_s = scaler.transform(X_va) if len(X_va) > 0 else X_va

        device = _resolve_torch_device(bool(self.prefer_gpu))
        _seed_everything(int(self.random_state))
        net = self._build_net(X_tr_s.shape[1])
        batch_size = max(1, int(self.batch_size))
        res = _train_torch_model(
            net, X_tr_s, y_tr, w_tr,
            X_val=X_va_s, y_val=y_va,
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
        )

        self.model_ = res.model.to("cpu").eval()
        self.scaler_ = scaler
        self.device_ = device
        self.n_epochs_run_ = res.n_epochs_run
        self.best_val_loss_ = res.best_val_loss
        self.train_loss_final_ = res.train_loss_final

        # Feature importances via gradient attribution on the scaled training slice
        try:
            X_np_s = scaler.transform(X_np)
            imp = _gradient_input_importance(self.model_, X_np_s, device,
                                             batch_size=batch_size)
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
            raw_train_pred = self._raw_predict(X_np)
            self._fit_bias_correction(target_values, raw_train_pred, era_values)
            del raw_train_pred
        else:
            self.learned_bias_offset_ = 0.0

        del X_np, y_np, X_tr, y_tr, X_va, y_va
        gc.collect()
        return self

    # Subclasses may override for custom scaling (default: StandardScaler)
    def _build_scaler(self, X_tr: np.ndarray) -> StandardScaler:
        scaler = StandardScaler().fit(X_tr)
        return scaler

    def _raw_predict(self, X: np.ndarray) -> np.ndarray:
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch is required for dl_utils estimators.")
        X_arr = np.asarray(X, dtype=np.float32)
        if len(X_arr) == 0:
            return np.empty(0, dtype=np.float64)
        X_s = self.scaler_.transform(X_arr)
        device = getattr(self, "device_", _resolve_torch_device(bool(self.prefer_gpu)))
        batch_size = max(1, int(self.batch_size))
        self.model_.to(device).eval()
        outs: List[np.ndarray] = []
        with torch.no_grad():
            for s in range(0, len(X_s), batch_size):
                xb = torch.as_tensor(X_s[s:s + batch_size],
                                     dtype=torch.float32, device=device)
                outs.append(self.model_(xb).detach().cpu().numpy())
        self.model_.to("cpu").eval()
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
        X_np = selected_df.to_numpy(dtype=np.float32, copy=False)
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
        grad_clip: float = 1.0,
        val_fraction: float = 0.10,
        prefer_gpu: bool = True,
        n_jobs: int = -1,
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
            grad_clip=grad_clip,
            val_fraction=val_fraction,
            prefer_gpu=prefer_gpu,
            n_jobs=n_jobs,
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
        grad_clip: float = 1.0,
        val_fraction: float = 0.10,
        prefer_gpu: bool = True,
        n_jobs: int = -1,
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
            grad_clip=grad_clip,
            val_fraction=val_fraction,
            prefer_gpu=prefer_gpu,
            n_jobs=n_jobs,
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
        grad_clip: float = 1.0,
        val_fraction: float = 0.10,
        prefer_gpu: bool = True,
        n_jobs: int = -1,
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
            grad_clip=grad_clip,
            val_fraction=val_fraction,
            prefer_gpu=prefer_gpu,
            n_jobs=n_jobs,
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