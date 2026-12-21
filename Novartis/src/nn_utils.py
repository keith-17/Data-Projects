"""Neural tabular survival estimators: PyTorch MLP (cosine/onecycle/plateau schedulers, GPU), RealMLP-TD, TabM."""
from __future__ import annotations

import inspect
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline

try:
    from src.config import (
        DEFAULT_RANDOM_STATE,
        EVENT_COL,
        TIME_COL,
        blend_all_nn_name,
        blend_realmlp_tabm_name,
        mlp_name,
        random_shuffle_name,
        realmlp_name,
        scaled_feature_prefix,
        tabm_name,
    )
    from src.utils import SurvivalPreprocessor
    from src.baseline_utils import RandomShuffleBaseline
except ModuleNotFoundError:
    from config import (
        DEFAULT_RANDOM_STATE,
        EVENT_COL,
        TIME_COL,
        blend_all_nn_name,
        blend_realmlp_tabm_name,
        mlp_name,
        random_shuffle_name,
        realmlp_name,
        scaled_feature_prefix,
        tabm_name,
    )
    from utils import SurvivalPreprocessor
    from baseline_utils import RandomShuffleBaseline

try:
    import torch
    from torch import nn
    from torch.optim.swa_utils import AveragedModel
    TORCH_AVAILABLE = True
except ImportError:
    torch = None
    nn = None
    AveragedModel = None
    TORCH_AVAILABLE = False
try:
    from pytabkit import RealMLP_TD_Regressor
    PYTABKIT_AVAILABLE = True
except ImportError:
    RealMLP_TD_Regressor = None
    PYTABKIT_AVAILABLE = False
try:
    from pytabkit import TabM_D_Regressor as TabMRegressor
    TABM_AVAILABLE = True
except ImportError:
    try:
        from tabm import TabMRegressor
        TABM_AVAILABLE = True
    except ImportError:
        TabMRegressor = None
        TABM_AVAILABLE = False


def _select_feature_columns(frame: pd.DataFrame) -> List[str]:
    cols = [c for c in frame.columns if c.startswith(scaled_feature_prefix)]
    cols += [c for c in frame.columns if c.endswith("_na_te") or c.startswith("svd_sparse_")]
    return list(dict.fromkeys(cols))


def build_survival_regression_target(
    y: pd.DataFrame,
    target_mode: str = "censor_adjusted_log_time",
    censor_bonus_days: float = 180.0,
    early_horizon_days: float = 365.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (target, row_mask) mirroring the RF notebook's survival target adaptations."""
    times = pd.to_numeric(y[TIME_COL], errors="coerce").to_numpy(dtype=float)
    events = pd.to_numeric(y[EVENT_COL], errors="coerce").to_numpy(dtype=int)
    if target_mode == "early_event_prob":
        label = ((times <= early_horizon_days) & (events == 1)).astype(int)
        mask = (events == 1) | (times > early_horizon_days)
        return label, mask
    if target_mode == "event_only_log_time":
        return np.log1p(times), events == 1
    return np.log1p(times + float(censor_bonus_days) * (1.0 - events)), np.ones(len(times), dtype=bool)


def _filtered_kwargs(estimator_cls, candidate_kwargs: dict) -> dict:
    """Drop kwargs unsupported by the installed library version (robust across pytabkit/tabm releases)."""
    try:
        params = inspect.signature(estimator_cls).parameters
    except (TypeError, ValueError):
        return dict(candidate_kwargs)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return dict(candidate_kwargs)
    return {k: v for k, v in candidate_kwargs.items() if k in params}


def _make_scheduler(optimizer, scheduler: str, n_epochs: int, steps_per_epoch: int):
    """Learning-rate schedulers: 'cosine' (default), 'onecycle', 'plateau', 'none'."""
    name=str(scheduler).lower()
    if name=="cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1,int(n_epochs)), eta_min=0.0)
    if name=="onecycle":
        return torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=optimizer.param_groups[0]["lr"],
            total_steps=max(1,int(n_epochs)*max(1,int(steps_per_epoch))))
    if name=="plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=10)
    return None


def _build_mlp_network(n_features: int, hidden_layer_sizes, dropout_rate: float = 0.1):
    """Build a sequential PyTorch MLP with GELU activations and dropout."""
    hidden_dims = (
        tuple(int(part) for part in hidden_layer_sizes.split("x"))
        if isinstance(hidden_layer_sizes, str)
        else tuple(hidden_layer_sizes)
    )
    layers, in_dim = [], int(n_features)
    for hidden_dim in hidden_dims:
        layers.extend([nn.Linear(in_dim, int(hidden_dim)), nn.GELU(), nn.Dropout(float(dropout_rate))])
        in_dim = int(hidden_dim)
    layers.append(nn.Linear(in_dim, 1))
    return nn.Sequential(*layers)


def _split_internal_validation(n_rows: int, val_fraction: float, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    """Split training indices into internal train/validation arrays for early stopping."""
    perm = rng.permutation(n_rows)
    n_val = max(1, int(round(n_rows * float(val_fraction))))
    return perm[n_val:], perm[:n_val]


def _step_epoch_batches(network, optimizer, loss_fn, features_t, targets_t, train_idx, batch_size: int, scheduler, scheduler_name: str, rng, device: str, noise_std: float = 0.0) -> float:
    """Run one mini-batch training epoch with optional Gaussian input jittering."""
    network.train()
    shuffled = rng.permutation(train_idx)
    total_loss = 0.0
    jitter_scale = float(noise_std or 0.0)
    for start in range(0, len(shuffled), batch_size):
        batch_idx = torch.tensor(shuffled[start:start + batch_size], device=device)
        batch_x = features_t[batch_idx]
        if jitter_scale > 0.0:
            batch_x = batch_x + torch.randn_like(batch_x) * jitter_scale
        optimizer.zero_grad()
        preds = network(batch_x).squeeze(-1)
        loss = loss_fn(preds, targets_t[batch_idx])
        loss.backward()
        optimizer.step()
        total_loss += float(loss.item()) * len(batch_idx)
        if scheduler_name == "onecycle" and scheduler is not None:
            scheduler.step()
    return total_loss / max(1, len(shuffled))


def _finalize_mlp_weights(network, swa_model, swa_updates: int, best_state, best_val: float, loss_fn, features_t, targets_t, va_idx, device: str) -> None:
    """Load the best weights between early-stopping checkpoint and SWA averaged model."""
    if swa_model is not None and swa_updates > 0:
        if va_idx is None:
            network.load_state_dict(swa_model.module.state_dict())
            return
        swa_model.eval()
        with torch.no_grad():
            val_idx_t = torch.tensor(va_idx, device=device)
            swa_val = float(loss_fn(swa_model(features_t[val_idx_t]).squeeze(-1), targets_t[val_idx_t]).item())
        if swa_val <= best_val:
            network.load_state_dict(swa_model.module.state_dict())
            return
    if best_state is not None:
        network.load_state_dict({k: v.to(device) for k, v in best_state.items()})


def _prepare_mlp_training_arrays(
    features_frame: pd.DataFrame,
    targets_frame: pd.DataFrame,
    feature_columns: List[str],
    target_mode: str,
    censor_bonus_days: float,
    early_horizon_days: float,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Extract clean float32 feature matrix and standardized survival target."""
    raw_matrix = features_frame.loc[:, feature_columns].to_numpy(dtype=np.float32)
    clean_matrix = np.nan_to_num(raw_matrix, nan=0.0, posinf=0.0, neginf=0.0)
    raw_target, valid_mask = build_survival_regression_target(
        targets_frame, target_mode, censor_bonus_days, early_horizon_days,
    )
    train_matrix = clean_matrix[valid_mask]
    train_target = raw_target[valid_mask].astype(np.float32)
    target_mean = float(train_target.mean())
    target_std = float(train_target.std() or 1.0)
    normalized_target = (train_target - target_mean) / target_std
    return train_matrix, normalized_target, target_mean, target_std


def _compute_validation_loss(network, loss_fn, features_tensor, targets_tensor, val_indices, device_name: str) -> float:
    """Evaluate loss on internal validation indices without gradient tracking."""
    network.eval()
    with torch.no_grad():
        val_idx_tensor = torch.tensor(val_indices, device=device_name)
        val_preds = network(features_tensor[val_idx_tensor]).squeeze(-1)
        return float(loss_fn(val_preds, targets_tensor[val_idx_tensor]).item())


def _step_scheduler(scheduler, scheduler_name: str, monitor_loss: float) -> None:
    """Advance epoch-level cosine or plateau LR scheduler."""
    if scheduler is None:
        return
    if scheduler_name == "cosine":
        scheduler.step()
    elif scheduler_name == "plateau":
        scheduler.step(monitor_loss)


def _run_mlp_training_loop(
    network, optimizer, loss_fn, features_tensor, targets_tensor,
    train_indices: np.ndarray, val_indices: Optional[np.ndarray],
    scheduler, scheduler_name: str, generator: np.random.Generator,
    device_name: str, loop_cfg: Dict[str, object],
) -> None:
    """Run epoch loop with Gaussian jitter, SWA weight tracking, and early stopping."""
    n_epochs, batch_size, patience = int(loop_cfg["n_epochs"]), int(loop_cfg["batch_size"]), int(loop_cfg["patience"])
    swa_model = AveragedModel(network) if bool(loop_cfg["use_swa"]) else None
    swa_start = max(1, int(round(n_epochs * float(loop_cfg["swa_start_frac"]))))
    swa_updates, best_val_loss, stale_epochs, best_state = 0, float("inf"), 0, None
    for epoch_index in range(n_epochs):
        monitor_loss = _step_epoch_batches(
            network, optimizer, loss_fn, features_tensor, targets_tensor,
            train_indices, batch_size, scheduler, scheduler_name, generator, device_name, float(loop_cfg["noise_std"]),
        )
        if swa_model is not None and (epoch_index + 1) >= swa_start:
            swa_model.update_parameters(network)
            swa_updates += 1
        if val_indices is not None:
            monitor_loss = _compute_validation_loss(network, loss_fn, features_tensor, targets_tensor, val_indices, device_name)
            if monitor_loss < best_val_loss - 1e-5:
                best_val_loss, stale_epochs = monitor_loss, 0
                best_state = {key: value.detach().cpu().clone() for key, value in network.state_dict().items()}
            else:
                stale_epochs += 1
                if stale_epochs >= patience:
                    break
        _step_scheduler(scheduler, scheduler_name, monitor_loss)
    _finalize_mlp_weights(network, swa_model, swa_updates, best_state, best_val_loss, loss_fn, features_tensor, targets_tensor, val_indices, device_name)


class MLPSurvivalEstimator(BaseEstimator):
    """PyTorch MLP on censor-adjusted log-time target with GPU, Gaussian jitter, SWA, and early stopping."""

    def __init__(self, hidden_layer_sizes=(128, 64), alpha: float = 0.01, learning_rate_init: float = 0.001,
                 n_epochs: int = 40, max_iter: int = None, batch_size: int = 128,
                 scheduler: str = "cosine", early_stopping: bool = True, patience: int = 12,
                 val_fraction: float = 0.15, dropout: float = 0.1,
                 noise_std: float = 0.03, use_swa: bool = True, swa_start_frac: float = 0.5,
                 target_mode: str = "censor_adjusted_log_time",
                 censor_bonus_days: float = 180.0, early_horizon_days: float = 365.0,
                 device: str = "cuda", random_state: int = DEFAULT_RANDOM_STATE) -> None:
        self.hidden_layer_sizes = hidden_layer_sizes
        self.alpha = alpha
        self.learning_rate_init = learning_rate_init
        self.n_epochs = n_epochs
        self.max_iter = max_iter
        self.batch_size = batch_size
        self.scheduler = scheduler
        self.early_stopping = early_stopping
        self.patience = patience
        self.val_fraction = val_fraction
        self.dropout = dropout
        self.noise_std = noise_std
        self.use_swa = use_swa
        self.swa_start_frac = swa_start_frac
        self.target_mode = target_mode
        self.censor_bonus_days = censor_bonus_days
        self.early_horizon_days = early_horizon_days
        self.device = device
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: pd.DataFrame) -> "MLPSurvivalEstimator":
        torch.manual_seed(int(self.random_state))
        np.random.seed(int(self.random_state))
        self.feature_cols_: List[str] = _select_feature_columns(X)
        train_matrix, normalized_target, self.target_mean_, self.target_std_ = _prepare_mlp_training_arrays(
            X, y, self.feature_cols_, self.target_mode, self.censor_bonus_days, self.early_horizon_days,
        )
        device_name = self.device if (self.device == "cuda" and torch.cuda.is_available()) else "cpu"
        self.device_used_ = device_name
        self.net_ = _build_mlp_network(train_matrix.shape[1], self.hidden_layer_sizes, self.dropout).to(device_name)
        optimizer = torch.optim.AdamW(self.net_.parameters(), lr=float(self.learning_rate_init), weight_decay=float(self.alpha))
        n_epochs = int(self.max_iter) if self.max_iter is not None else int(self.n_epochs)
        batch_size = int(self.batch_size)
        generator = np.random.default_rng(int(self.random_state))
        use_early_stop = bool(self.early_stopping) and len(train_matrix) >= 30 and float(self.val_fraction) > 0.0
        train_indices, val_indices = (
            _split_internal_validation(len(train_matrix), self.val_fraction, generator)
            if use_early_stop else (np.arange(len(train_matrix)), None)
        )
        steps_per_epoch = max(1, int(np.ceil(len(train_indices) / batch_size)))
        scheduler_name = str(self.scheduler).lower()
        scheduler = _make_scheduler(optimizer, scheduler_name, n_epochs, steps_per_epoch)
        loss_fn = nn.BCEWithLogitsLoss() if self.target_mode == "early_event_prob" else nn.MSELoss()
        loop_cfg = {
            "n_epochs": n_epochs, "batch_size": batch_size, "patience": int(self.patience),
            "noise_std": float(self.noise_std), "use_swa": bool(self.use_swa), "swa_start_frac": float(self.swa_start_frac),
        }
        _run_mlp_training_loop(
            self.net_, optimizer, loss_fn,
            torch.tensor(train_matrix, device=device_name), torch.tensor(normalized_target, device=device_name),
            train_indices, val_indices, scheduler, scheduler_name, generator, device_name, loop_cfg,
        )
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        matrix = np.nan_to_num(X.loc[:, self.feature_cols_].to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        self.net_.eval()
        with torch.no_grad():
            out = self.net_(torch.tensor(matrix, device=self.device_used_)).squeeze(-1).cpu().numpy()
        if self.target_mode == "early_event_prob":
            risk = 1.0/(1.0+np.exp(-out))
        else:
            risk = -(out*self.target_std_ + self.target_mean_)
        return pd.Series(risk, index=X.index, name=mlp_name)


class RealMLPSurvivalEstimator(BaseEstimator):
    """RealMLP-TD (pytabkit) — tuned-defaults neural tabular model on the survival regression target."""

    def __init__(self, n_epochs: int = 100, lr: float = 0.04, batch_size: int = 256, scheduler: str = "cosine",
                 censor_bonus_days: float = 180.0, device: str = "cuda",
                 random_state: int = DEFAULT_RANDOM_STATE) -> None:
        self.n_epochs = n_epochs
        self.lr = lr
        self.batch_size = batch_size
        self.scheduler = scheduler
        self.censor_bonus_days = censor_bonus_days
        self.device = device
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: pd.DataFrame) -> "RealMLPSurvivalEstimator":
        self.feature_cols_: List[str] = _select_feature_columns(X)
        matrix = X.loc[:, self.feature_cols_].to_numpy(dtype=np.float32)
        target, mask = build_survival_regression_target(y, "censor_adjusted_log_time", self.censor_bonus_days)
        kwargs = _filtered_kwargs(RealMLP_TD_Regressor, {
            "n_epochs": int(self.n_epochs), "lr": float(self.lr), "batch_size": int(self.batch_size),
            "random_state": int(self.random_state), "device": self.device, "verbosity": 0,
            "scheduler": self.scheduler, "lr_scheduler": self.scheduler, "schedule": self.scheduler,
        })
        self.model_ = RealMLP_TD_Regressor(**kwargs)
        self.model_.fit(matrix[mask], target[mask])
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        matrix = X.loc[:, self.feature_cols_].to_numpy(dtype=np.float32)
        risk = -np.asarray(self.model_.predict(matrix), dtype=float)
        return pd.Series(risk, index=X.index, name=realmlp_name)


class TabMSurvivalEstimator(BaseEstimator):
    """TabM — efficient BatchEnsemble-style MLP (k implicit members) on the survival regression target."""

    def __init__(self, n_blocks: int = 2, k: int = 32, d_block: int = 512, dropout: float = 0.1,
                 n_epochs: int = 100, lr: float = 0.001, weight_decay: float = 0.001, batch_size: int = 256, scheduler: str = "cosine",
                 censor_bonus_days: float = 180.0, device: str = "cuda",
                 random_state: int = DEFAULT_RANDOM_STATE) -> None:
        self.n_blocks = n_blocks
        self.k = k
        self.d_block = d_block
        self.dropout = dropout
        self.n_epochs = n_epochs
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.scheduler = scheduler
        self.censor_bonus_days = censor_bonus_days
        self.device = device
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: pd.DataFrame) -> "TabMSurvivalEstimator":
        self.feature_cols_: List[str] = _select_feature_columns(X)
        matrix = X.loc[:, self.feature_cols_].to_numpy(dtype=np.float32)
        target, mask = build_survival_regression_target(y, "censor_adjusted_log_time", self.censor_bonus_days)
        kwargs = _filtered_kwargs(TabMRegressor, {
            "n_blocks": int(self.n_blocks), "k": int(self.k), "d_block": int(self.d_block),
            "dropout": float(self.dropout), "n_epochs": int(self.n_epochs), "lr": float(self.lr),
            "weight_decay": float(self.weight_decay), "batch_size": int(self.batch_size),
            "device": self.device, "random_state": int(self.random_state), "scheduler": self.scheduler, "lr_scheduler": self.scheduler,
        })
        self.model_ = TabMRegressor(**kwargs)
        self.model_.fit(matrix[mask], target[mask].astype(np.float32))
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        matrix = X.loc[:, self.feature_cols_].to_numpy(dtype=np.float32)
        risk = -np.asarray(self.model_.predict(matrix), dtype=float).reshape(len(matrix))
        return pd.Series(risk, index=X.index, name=tabm_name)


def build_nn_pipelines(random_state: int = DEFAULT_RANDOM_STATE, device: str = "cpu") -> Dict[str, Pipeline]:
    """Ordered neural pipelines keyed by model name (optional deps skipped gracefully)."""
    pipelines: Dict[str, Pipeline] = {
        random_shuffle_name: Pipeline([("preprocessor", SurvivalPreprocessor()), ("model", RandomShuffleBaseline(random_state=random_state))]),
        mlp_name: Pipeline([("preprocessor", SurvivalPreprocessor()), ("model", MLPSurvivalEstimator(device=device, random_state=random_state))]),
    }
    if PYTABKIT_AVAILABLE:
        pipelines[realmlp_name] = Pipeline([("preprocessor", SurvivalPreprocessor()), ("model", RealMLPSurvivalEstimator(device=device, random_state=random_state))])
    if TABM_AVAILABLE:
        pipelines[tabm_name] = Pipeline([("preprocessor", SurvivalPreprocessor()), ("model", TabMSurvivalEstimator(device=device, random_state=random_state))])
    return pipelines