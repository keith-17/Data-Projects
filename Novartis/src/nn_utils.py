"""Hexagonal neural & VAE tabular survival estimators (Ports, Domain Specs, Base Parents, Framework Adapters)."""
from __future__ import annotations

from dataclasses import dataclass
import inspect
from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

try:
    from src.config import (
        DEFAULT_RANDOM_STATE,
        EVENT_COL,
        TIME_COL,
        blend_all_nn_name,
        blend_realmlp_tabm_name,
        blend_vae_all_name,
        mlp_name,
        random_shuffle_name,
        realmlp_name,
        scaled_feature_prefix,
        tabm_name,
        tabpfn_name,
        vae_gbm_name,
        vae_linear_name,
        vae_nn_name,
        vae_surv_name,
        vae_transformer_name,
    )
    from src.utils import SurvivalPreprocessor, augment_survival_training_data
    from src.baseline_utils import RandomShuffleBaseline
except ModuleNotFoundError:
    from config import (
        DEFAULT_RANDOM_STATE,
        EVENT_COL,
        TIME_COL,
        blend_all_nn_name,
        blend_realmlp_tabm_name,
        blend_vae_all_name,
        mlp_name,
        random_shuffle_name,
        realmlp_name,
        scaled_feature_prefix,
        tabm_name,
        tabpfn_name,
        vae_gbm_name,
        vae_linear_name,
        vae_nn_name,
        vae_surv_name,
        vae_transformer_name,
    )
    from utils import SurvivalPreprocessor, augment_survival_training_data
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
    from tabpfn import TabPFNRegressor
    TABPFN_AVAILABLE = True
except ImportError:
    TabPFNRegressor = None
    TABPFN_AVAILABLE = False
try:
    from lightgbm import LGBMRegressor, early_stopping as lgb_early_stopping, log_evaluation as lgb_log_evaluation
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LGBMRegressor = None
    lgb_early_stopping = None
    lgb_log_evaluation = None
    LIGHTGBM_AVAILABLE = False
try:
    from lifelines import CoxPHFitter
    LIFELINES_AVAILABLE = True
except ImportError:
    CoxPHFitter = None
    LIFELINES_AVAILABLE = False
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


# ============================================================================
# 1. Domain Value Objects & Application Ports (Hexagonal Core)
# ============================================================================

@dataclass(frozen=True, slots=True)
class SurvivalTargetSpec:
    """Domain value object converting (time, event) frames into regression/classification targets."""

    target_mode: str = "censor_adjusted_log_time"
    censor_bonus_days: float = 180.0
    early_horizon_days: float = 365.0

    def transform(self, survival_frame: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        times = pd.to_numeric(survival_frame[TIME_COL], errors="coerce").to_numpy(dtype=float)
        events = pd.to_numeric(survival_frame[EVENT_COL], errors="coerce").to_numpy(dtype=int)
        if self.target_mode == "early_event_prob":
            labels = ((times <= self.early_horizon_days) & (events == 1)).astype(int)
            valid_mask = (events == 1) | (times > self.early_horizon_days)
            return labels, valid_mask
        if self.target_mode == "event_only_log_time":
            return np.log1p(times), events == 1
        adjusted_time = times + float(self.censor_bonus_days) * (1.0 - events)
        return np.log1p(adjusted_time), np.ones(len(times), dtype=bool)


@dataclass(frozen=True, slots=True)
class TrainingSchedule:
    """Immutable value object describing iterative PyTorch optimization and regularization."""

    n_epochs: int = 40
    batch_size: int = 128
    learning_rate: float = 1e-3
    weight_decay: float = 1e-2
    scheduler: str = "cosine"
    early_stopping: bool = True
    patience: int = 12
    val_fraction: float = 0.15
    noise_std: float = 0.03
    use_swa: bool = True
    swa_start_frac: float = 0.5
    eta_min: float = 1e-5


@dataclass(frozen=True, slots=True)
class VAEArchitectureSpec:
    """Immutable value object validating VAE encoder/decoder layer geometry."""

    latent_dim: int = 16
    hidden_dims: Any = (128, 64)
    dropout: float = 0.1
    beta: float = 1.0
    use_transformer: bool = False
    n_heads: int = 4
    n_layers: int = 2

    def parsed_hidden_dims(self) -> Tuple[int, ...]:
        if isinstance(self.hidden_dims, str):
            return tuple(int(part) for part in self.hidden_dims.split("x") if part.strip())
        return tuple(int(part) for part in self.hidden_dims)

    def safe_num_heads(self, model_dim: int) -> int:
        candidate = max(1, min(int(self.n_heads), int(model_dim)))
        while candidate > 1 and (int(model_dim) % candidate) != 0:
            candidate -= 1
        return candidate


class SurvivalRiskPort(Protocol):
    """Outbound port contract satisfied by all survival risk estimators."""

    def fit(self, X: pd.DataFrame, y: pd.DataFrame) -> "SurvivalRiskPort": ...
    def predict(self, X: pd.DataFrame) -> pd.Series: ...


class LatentEncoderPort(Protocol):
    """Port contract for latent representation encoders consumed by VAE heads."""

    def encode_numpy(self, features: np.ndarray, device_name: str) -> np.ndarray: ...


def build_survival_regression_target(
    y: pd.DataFrame,
    target_mode: str = "censor_adjusted_log_time",
    censor_bonus_days: float = 180.0,
    early_horizon_days: float = 365.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Public compatibility wrapper around SurvivalTargetSpec.transform."""
    return SurvivalTargetSpec(target_mode, censor_bonus_days, early_horizon_days).transform(y)


# ============================================================================
# 2. Parent Base Estimators (Shared Behavior — Tell, Don't Ask)
# ============================================================================

class BaseSurvivalEstimator(BaseEstimator):
    """Root parent for all tabular survival estimators: feature selection, matrix prep, target scaling."""

    model_display_name: str = "SurvivalEstimator"

    @staticmethod
    def select_feature_columns(frame: pd.DataFrame) -> List[str]:
        selected = [col for col in frame.columns if col.startswith(scaled_feature_prefix)]
        selected += [col for col in frame.columns if col.endswith("_na_te") or col.startswith("svd_sparse_")]
        return list(dict.fromkeys(selected))

    @staticmethod
    def parse_layer_dims(dims: Any) -> Tuple[int, ...]:
        if isinstance(dims, str):
            return tuple(int(part) for part in dims.split("x") if part.strip())
        return tuple(int(part) for part in dims)

    @staticmethod
    def filter_adapter_kwargs(estimator_cls: Any, candidate_kwargs: Dict[str, Any]) -> Dict[str, Any]:
        try:
            params = inspect.signature(estimator_cls).parameters
        except (TypeError, ValueError):
            return dict(candidate_kwargs)
        if any(param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values()):
            return dict(candidate_kwargs)
        return {key: value for key, value in candidate_kwargs.items() if key in params}

    def prepare_feature_matrix(self, frame: pd.DataFrame, fit_columns: bool = False) -> np.ndarray:
        if fit_columns:
            self.feature_cols_: List[str] = self.select_feature_columns(frame)
        raw_matrix = frame.loc[:, self.feature_cols_].to_numpy(dtype=np.float32)
        return np.nan_to_num(raw_matrix, nan=0.0, posinf=0.0, neginf=0.0)

    def prepare_standardized_target(
        self,
        features_matrix: np.ndarray,
        survival_frame: pd.DataFrame,
        target_spec: SurvivalTargetSpec,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        raw_target, valid_mask = target_spec.transform(survival_frame)
        valid_features = features_matrix[valid_mask]
        valid_target = raw_target[valid_mask].astype(np.float32)
        self.target_mean_ = float(valid_target.mean())
        self.target_std_ = float(valid_target.std() or 1.0)
        normalized_target = (valid_target - self.target_mean_) / self.target_std_
        return valid_features, normalized_target, valid_mask

    def to_risk_series(self, raw_predictions: np.ndarray, index: pd.Index, target_mode: str = "censor_adjusted_log_time") -> pd.Series:
        if target_mode == "early_event_prob":
            risk_values = 1.0 / (1.0 + np.exp(-raw_predictions))
        else:
            risk_values = -(raw_predictions * self.target_std_ + self.target_mean_)
        return pd.Series(risk_values, index=index, name=self.model_display_name)


class BaseTorchSurvivalEstimator(BaseSurvivalEstimator):
    """Parent class for PyTorch survival estimators: device, MLP builder, scheduler, SWA, early stopping."""

    @staticmethod
    def resolve_device(requested_device: str) -> str:
        if TORCH_AVAILABLE and requested_device == "cuda" and torch.cuda.is_available():
            return "cuda"
        return "cpu"

    @staticmethod
    def build_mlp_network(n_features: int, hidden_layer_sizes: Any, dropout_rate: float = 0.1) -> nn.Module:
        hidden_dims = BaseSurvivalEstimator.parse_layer_dims(hidden_layer_sizes)
        layers: List[nn.Module] = []
        in_dim = int(n_features)
        for hidden_dim in hidden_dims:
            layers.extend([nn.Linear(in_dim, int(hidden_dim)), nn.GELU(), nn.Dropout(float(dropout_rate))])
            in_dim = int(hidden_dim)
        layers.append(nn.Linear(in_dim, 1))
        return nn.Sequential(*layers)

    @staticmethod
    def build_lr_scheduler(optimizer: Any, schedule: TrainingSchedule, steps_per_epoch: int) -> Any:
        name = str(schedule.scheduler).lower()
        if name == "cosine":
            return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, schedule.n_epochs), eta_min=schedule.eta_min)
        if name == "onecycle":
            return torch.optim.lr_scheduler.OneCycleLR(
                optimizer, max_lr=schedule.learning_rate, total_steps=max(1, schedule.n_epochs * max(1, steps_per_epoch)),
            )
        if name == "plateau":
            return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=10)
        return None

    @staticmethod
    def split_validation_indices(n_rows: int, val_fraction: float, generator: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
        permutation = generator.permutation(n_rows)
        val_count = max(1, int(round(n_rows * float(val_fraction))))
        return permutation[val_count:], permutation[:val_count]

    def run_epoch_batches(
        self, network: nn.Module, optimizer: Any, loss_fn: Any, features_tensor: Any, targets_tensor: Any,
        train_indices: np.ndarray, schedule: TrainingSchedule, scheduler: Any, generator: np.random.Generator, device_name: str,
    ) -> float:
        network.train()
        shuffled = generator.permutation(train_indices)
        total_loss = 0.0
        sched_name = str(schedule.scheduler).lower()
        for start in range(0, len(shuffled), schedule.batch_size):
            batch_idx = torch.tensor(shuffled[start:start + schedule.batch_size], device=device_name)
            batch_features = features_tensor[batch_idx]
            if schedule.noise_std > 0.0:
                batch_features = batch_features + torch.randn_like(batch_features) * float(schedule.noise_std)
            optimizer.zero_grad()
            loss = loss_fn(network(batch_features).squeeze(-1), targets_tensor[batch_idx])
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(batch_idx)
            if sched_name == "onecycle" and scheduler is not None:
                scheduler.step()
        return total_loss / max(1, len(shuffled))

    def evaluate_tensor_loss(self, network: nn.Module, loss_fn: Any, features_tensor: Any, targets_tensor: Any, indices: np.ndarray, device_name: str) -> float:
        network.eval()
        with torch.no_grad():
            idx_tensor = torch.tensor(indices, device=device_name)
            return float(loss_fn(network(features_tensor[idx_tensor]).squeeze(-1), targets_tensor[idx_tensor]).item())

    def fit_torch_network(
        self, network: nn.Module, features: np.ndarray, targets: np.ndarray,
        schedule: TrainingSchedule, loss_fn: Any, device_name: str, random_state: int,
        train_indices: Optional[np.ndarray] = None, val_indices: Optional[np.ndarray] = None,
    ) -> nn.Module:
        generator = np.random.default_rng(int(random_state))
        if train_indices is None:
            use_es = schedule.early_stopping and len(features) >= 30 and schedule.val_fraction > 0.0
            train_indices, val_indices = self.split_validation_indices(len(features), schedule.val_fraction, generator) if use_es else (np.arange(len(features)), None)
        optimizer = torch.optim.AdamW(network.parameters(), lr=schedule.learning_rate, weight_decay=schedule.weight_decay)
        scheduler = self.build_lr_scheduler(optimizer, schedule, int(np.ceil(len(train_indices) / schedule.batch_size)))
        swa_model = AveragedModel(network) if schedule.use_swa else None
        swa_start, swa_updates = max(1, int(round(schedule.n_epochs * schedule.swa_start_frac))), 0
        features_t, targets_t = torch.tensor(features, dtype=torch.float32, device=device_name), torch.tensor(targets, dtype=torch.float32, device=device_name)
        best_val, stale_epochs, best_state = float("inf"), 0, None
        for epoch_idx in range(schedule.n_epochs):
            monitor = self.run_epoch_batches(network, optimizer, loss_fn, features_t, targets_t, train_indices, schedule, scheduler, generator, device_name)
            if swa_model is not None and (epoch_idx + 1) >= swa_start:
                swa_model.update_parameters(network)
                swa_updates += 1
            if val_indices is not None:
                monitor = self.evaluate_tensor_loss(network, loss_fn, features_t, targets_t, val_indices, device_name)
                if monitor < best_val - 1e-5:
                    best_val, stale_epochs = monitor, 0
                    best_state = {key: val.detach().cpu().clone() for key, val in network.state_dict().items()}
                else:
                    stale_epochs += 1
                    if stale_epochs >= schedule.patience:
                        break
            if scheduler is not None and str(schedule.scheduler).lower() == "cosine":
                scheduler.step()
            elif scheduler is not None and str(schedule.scheduler).lower() == "plateau":
                scheduler.step(monitor)
        self.restore_best_weights(network, swa_model, swa_updates, best_state, best_val, loss_fn, features_t, targets_t, val_indices, device_name)
        network.eval()
        return network

    def restore_best_weights(
        self, network: nn.Module, swa_model: Any, swa_updates: int, best_state: Any, best_val: float,
        loss_fn: Any, features_t: Any, targets_t: Any, val_indices: Optional[np.ndarray], device_name: str,
    ) -> None:
        if swa_model is not None and swa_updates > 0:
            if val_indices is None or self.evaluate_tensor_loss(swa_model, loss_fn, features_t, targets_t, val_indices, device_name) <= best_val:
                network.load_state_dict(swa_model.module.state_dict())
                return
        if best_state is not None:
            network.load_state_dict({key: val.to(device_name) for key, val in best_state.items()})


class BasePyTabKitEstimator(BaseSurvivalEstimator):
    """Parent adapter for pytabkit regressors (RealMLP-TD, TabM)."""

    adapter_class: Any = None

    def build_adapter_kwargs(self) -> Dict[str, Any]:
        raise NotImplementedError

    def fit(self, X: pd.DataFrame, y: pd.DataFrame) -> "BasePyTabKitEstimator":
        matrix = self.prepare_feature_matrix(X, fit_columns=True)
        target_spec = SurvivalTargetSpec("censor_adjusted_log_time", float(self.censor_bonus_days))
        raw_target, valid_mask = target_spec.transform(y)
        aug_x, aug_y = augment_survival_training_data(
            matrix[valid_mask],
            raw_target[valid_mask].astype(np.float32),
            n_copies=getattr(self, "augment_copies", 0),
            noise_std=getattr(self, "augment_noise_std", 0.05),
            random_state=self.random_state,
        )
        safe_kwargs = self.filter_adapter_kwargs(self.adapter_class, self.build_adapter_kwargs())
        self.model_ = self.adapter_class(**safe_kwargs)
        self.model_.fit(aug_x, aug_y.astype(np.float32))
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        matrix = self.prepare_feature_matrix(X, fit_columns=False)
        risk = -np.asarray(self.model_.predict(matrix), dtype=float).reshape(len(matrix))
        return pd.Series(risk, index=X.index, name=self.model_display_name)


# ============================================================================
# 3. Neural Tabular Adapters (MLP, RealMLP-TD, TabM)
# ============================================================================

class MLPSurvivalEstimator(BaseTorchSurvivalEstimator):
    """PyTorch MLP survival adapter with Gaussian jitter, SWA, and early stopping."""

    model_display_name = mlp_name

    def __init__(
        self, hidden_layer_sizes=(128, 64), alpha: float = 0.01, learning_rate_init: float = 0.001,
        n_epochs: int = 50, max_iter: Optional[int] = None, batch_size: int = 128,
        scheduler: str = "cosine", eta_min: float = 1e-6, early_stopping: bool = False, patience: int = 30,
        val_fraction: float = 0.15, dropout: float = 0.1,
        noise_std: float = 0.03, use_swa: bool = True, swa_start_frac: float = 0.5,
        target_mode: str = "censor_adjusted_log_time",
        censor_bonus_days: float = 180.0, early_horizon_days: float = 365.0,
        device: str = "cuda", random_state: int = DEFAULT_RANDOM_STATE,
    ) -> None:
        self.hidden_layer_sizes = hidden_layer_sizes
        self.alpha = alpha
        self.learning_rate_init = learning_rate_init
        self.n_epochs = n_epochs
        self.max_iter = max_iter
        self.batch_size = batch_size
        self.scheduler = scheduler
        self.eta_min = eta_min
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
        matrix = self.prepare_feature_matrix(X, fit_columns=True)
        target_spec = SurvivalTargetSpec(self.target_mode, self.censor_bonus_days, self.early_horizon_days)
        train_x, norm_y, _ = self.prepare_standardized_target(matrix, y, target_spec)
        self.device_used_ = self.resolve_device(self.device)
        network = self.build_mlp_network(train_x.shape[1], self.hidden_layer_sizes, self.dropout).to(self.device_used_)
        epochs = int(self.max_iter) if self.max_iter is not None else int(self.n_epochs)
        schedule = TrainingSchedule(
            n_epochs=epochs, batch_size=int(self.batch_size), learning_rate=float(self.learning_rate_init),
            weight_decay=float(self.alpha), scheduler=str(self.scheduler), early_stopping=bool(self.early_stopping),
            patience=int(self.patience), val_fraction=float(self.val_fraction), noise_std=float(self.noise_std),
            use_swa=bool(self.use_swa), swa_start_frac=float(self.swa_start_frac), eta_min=float(self.eta_min),
        )
        loss_fn = nn.BCEWithLogitsLoss() if self.target_mode == "early_event_prob" else nn.MSELoss()
        self.net_ = self.fit_torch_network(network, train_x, norm_y, schedule, loss_fn, self.device_used_, int(self.random_state))
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        matrix = self.prepare_feature_matrix(X, fit_columns=False)
        self.net_.eval()
        with torch.no_grad():
            raw_out = self.net_(torch.tensor(matrix, device=self.device_used_)).squeeze(-1).cpu().numpy()
        return self.to_risk_series(raw_out, X.index, self.target_mode)


class RealMLPSurvivalEstimator(BasePyTabKitEstimator):
    """RealMLP-TD (pytabkit) survival adapter."""

    model_display_name = realmlp_name
    adapter_class = RealMLP_TD_Regressor

    def __init__(
        self, n_epochs: int = 100, lr: float = 0.04, batch_size: int = 256, scheduler: str = "cosine",
        censor_bonus_days: float = 180.0, augment_copies: int = 0, augment_noise_std: float = 0.05,
        device: str = "cuda", random_state: int = DEFAULT_RANDOM_STATE,
    ) -> None:
        self.n_epochs = n_epochs
        self.lr = lr
        self.batch_size = batch_size
        self.scheduler = scheduler
        self.censor_bonus_days = censor_bonus_days
        self.augment_copies = augment_copies
        self.augment_noise_std = augment_noise_std
        self.device = device
        self.random_state = random_state

    def build_adapter_kwargs(self) -> Dict[str, Any]:
        return {
            "n_epochs": int(self.n_epochs), "lr": float(self.lr), "batch_size": int(self.batch_size),
            "random_state": int(self.random_state), "device": self.device, "verbosity": 0,
            "scheduler": self.scheduler, "lr_scheduler": self.scheduler, "schedule": self.scheduler,
        }


class TabMSurvivalEstimator(BasePyTabKitEstimator):
    """TabM (pytabkit TabM_D_Regressor) survival adapter."""

    model_display_name = tabm_name
    adapter_class = TabMRegressor

    def __init__(
        self, n_blocks: int = 2, k: int = 32, d_block: int = 512, dropout: float = 0.1,
        n_epochs: int = 100, lr: float = 0.001, weight_decay: float = 0.001, batch_size: int = 256,
        scheduler: str = "cosine", censor_bonus_days: float = 180.0,
        augment_copies: int = 0, augment_noise_std: float = 0.05,
        device: str = "cuda", random_state: int = DEFAULT_RANDOM_STATE,
    ) -> None:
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
        self.augment_copies = augment_copies
        self.augment_noise_std = augment_noise_std
        self.device = device
        self.random_state = random_state

    def build_adapter_kwargs(self) -> Dict[str, Any]:
        return {
            "n_blocks": int(self.n_blocks), "k": int(self.k), "d_block": int(self.d_block),
            "dropout": float(self.dropout), "n_epochs": int(self.n_epochs), "lr": float(self.lr),
            "weight_decay": float(self.weight_decay), "batch_size": int(self.batch_size),
            "device": self.device, "random_state": int(self.random_state),
            "scheduler": self.scheduler, "lr_scheduler": self.scheduler,
        }


# ============================================================================
# 4. VAE Encoder Adapter & Parent-Child VAE Survival Hierarchy
# ============================================================================

class GaussianVAE(nn.Module if TORCH_AVAILABLE else object):
    """Diagonal-Gaussian VAE implementing LatentEncoderPort with optional Transformer encoder."""

    def __init__(self, input_dim: int, spec: VAEArchitectureSpec) -> None:
        super().__init__()
        self.spec = spec
        enc_hidden = list(spec.parsed_hidden_dims())
        dec_hidden = list(reversed(enc_hidden))
        if spec.use_transformer:
            model_dim = enc_hidden[0]
            self.input_proj = nn.Linear(int(input_dim), model_dim)
            enc_layer = nn.TransformerEncoderLayer(
                d_model=model_dim, nhead=spec.safe_num_heads(model_dim),
                dim_feedforward=model_dim * 2, dropout=float(spec.dropout),
                activation="gelu", batch_first=True,
            )
            self.transformer_enc = nn.TransformerEncoder(enc_layer, num_layers=int(spec.n_layers))
            self.pos_embed = nn.Parameter(torch.zeros(1, 1, model_dim))
            self.enc_tail = self.build_stack(enc_hidden, spec.dropout) if len(enc_hidden) > 1 else nn.Identity()
        else:
            self.input_proj = self.transformer_enc = self.pos_embed = None
            self.encoder = self.build_stack([int(input_dim)] + enc_hidden, spec.dropout)
        self.mu_head = nn.Linear(enc_hidden[-1], int(spec.latent_dim))
        self.logvar_head = nn.Linear(enc_hidden[-1], int(spec.latent_dim))
        self.decoder = self.build_stack([int(spec.latent_dim)] + dec_hidden, spec.dropout)
        self.recon_head = nn.Linear(dec_hidden[-1], int(input_dim))
        self.reset_weights()

    @staticmethod
    def build_stack(layer_dims: Sequence[int], dropout: float) -> nn.Sequential:
        layers: List[nn.Module] = []
        for in_dim, out_dim in zip(layer_dims[:-1], layer_dims[1:]):
            layers.extend([nn.Linear(int(in_dim), int(out_dim)), nn.GELU(), nn.Dropout(float(dropout))])
        return nn.Sequential(*layers)

    def reset_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        if self.pos_embed is not None:
            nn.init.normal_(self.pos_embed, std=0.02)

    def encode(self, features: Any) -> Tuple[Any, Any]:
        if self.spec.use_transformer:
            hidden = self.transformer_enc(self.input_proj(features).unsqueeze(1) + self.pos_embed).mean(dim=1)
            hidden = self.enc_tail(hidden)
        else:
            hidden = self.encoder(features)
        return self.mu_head(hidden), self.logvar_head(hidden)

    def forward(self, features: Any) -> Tuple[Any, Any, Any]:
        mu, logvar = self.encode(features)
        latent = mu + torch.randn_like(logvar) * torch.exp(0.5 * logvar)
        return self.recon_head(self.decoder(latent)), mu, logvar

    def compute_loss(self, features: Any) -> Tuple[Any, Any, Any]:
        reconstructed, mu, logvar = self(features)
        recon_loss = nn.functional.mse_loss(reconstructed, features, reduction="mean")
        kl_loss = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - torch.exp(logvar))
        return recon_loss + float(self.spec.beta) * kl_loss, recon_loss, kl_loss

    def encode_numpy(self, features: np.ndarray, device_name: str) -> np.ndarray:
        self.eval()
        with torch.no_grad():
            mu, _ = self.encode(torch.tensor(features, dtype=torch.float32, device=device_name))
        return mu.detach().cpu().numpy()


class BaseVAESurvivalEstimator(BaseTorchSurvivalEstimator):
    """Parent class for all VAE survival heads: owns VAE encoder fitting & latent projection."""

    def __init__(
        self, latent_dim: int = 16, hidden_dims: Any = (128, 64), dropout: float = 0.1,
        n_epochs: int = 50, lr: float = 1e-3, weight_decay: float = 1e-4, batch_size: int = 128,
        beta: float = 0.05, noise_std: float = 0.02, val_fraction: float = 0.15,
        early_stopping: bool = False, patience: int = 30, eta_min: float = 1e-6,
        target_mode: str = "censor_adjusted_log_time", censor_bonus_days: float = 180.0,
        device: str = "cuda", random_state: int = DEFAULT_RANDOM_STATE,
    ) -> None:
        self.latent_dim = latent_dim
        self.hidden_dims = hidden_dims
        self.dropout = dropout
        self.n_epochs = n_epochs
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.beta = beta
        self.noise_std = noise_std
        self.val_fraction = val_fraction
        self.early_stopping = early_stopping
        self.patience = patience
        self.eta_min = eta_min
        self.target_mode = target_mode
        self.censor_bonus_days = censor_bonus_days
        self.device = device
        self.random_state = random_state

    def build_vae_spec(self) -> VAEArchitectureSpec:
        return VAEArchitectureSpec(
            latent_dim=int(self.latent_dim), hidden_dims=self.hidden_dims,
            dropout=float(self.dropout), beta=float(self.beta), use_transformer=False,
        )

    def fit_vae_encoder(self, features: np.ndarray, device_name: str, generator: np.random.Generator) -> Tuple[GaussianVAE, Dict[str, List[float]], np.ndarray, np.ndarray]:
        torch.manual_seed(int(self.random_state))
        train_idx, val_idx = self.split_validation_indices(len(features), float(self.val_fraction), generator)
        features_t = torch.tensor(features, dtype=torch.float32, device=device_name)
        vae = GaussianVAE(features.shape[1], self.build_vae_spec()).to(device_name)
        optimizer = torch.optim.AdamW(vae.parameters(), lr=float(self.lr), weight_decay=float(self.weight_decay))
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, int(self.n_epochs)), eta_min=float(self.eta_min))
        history: Dict[str, List[float]] = {k: [] for k in ("train_total", "train_recon", "train_kl", "val_total", "val_recon", "val_kl")}
        best_val, stale, best_state = float("inf"), 0, None
        for _ in range(int(self.n_epochs)):
            tr_tot, tr_rec, tr_kl = self.step_vae_epoch(vae, optimizer, features_t, train_idx, generator, device_name)
            va_tot, va_rec, va_kl = self.eval_vae_split(vae, features_t, val_idx, device_name)
            for key, val in zip(history.keys(), (tr_tot, tr_rec, tr_kl, va_tot, va_rec, va_kl)):
                history[key].append(val)
            scheduler.step()
            if bool(self.early_stopping):
                if va_tot < best_val - 1e-6:
                    best_val, stale = va_tot, 0
                    best_state = {k: v.detach().cpu().clone() for k, v in vae.state_dict().items()}
                else:
                    stale += 1
                    if stale >= int(self.patience):
                        break
        if bool(self.early_stopping) and best_state is not None:
            vae.load_state_dict({k: v.to(device_name) for k, v in best_state.items()})
        vae.eval()
        return vae, history, train_idx, val_idx

    def step_vae_epoch(self, vae: GaussianVAE, optimizer: Any, features_t: Any, train_idx: np.ndarray, generator: np.random.Generator, device_name: str) -> Tuple[float, float, float]:
        vae.train()
        perm = generator.permutation(train_idx)
        tot, rec, kl_sum, seen = 0.0, 0.0, 0.0, 0
        for start in range(0, len(perm), int(self.batch_size)):
            batch_x = features_t[torch.tensor(perm[start:start + int(self.batch_size)], device=device_name)]
            if float(self.noise_std) > 0.0:
                batch_x = batch_x + torch.randn_like(batch_x) * float(self.noise_std)
            optimizer.zero_grad()
            loss, recon, kl = vae.compute_loss(batch_x)
            loss.backward()
            optimizer.step()
            size = len(batch_x)
            tot, rec, kl_sum, seen = tot + float(loss.item()) * size, rec + float(recon.item()) * size, kl_sum + float(kl.item()) * size, seen + size
        denom = max(1, seen)
        return tot / denom, rec / denom, kl_sum / denom

    @staticmethod
    def eval_vae_split(vae: GaussianVAE, features_t: Any, val_idx: np.ndarray, device_name: str) -> Tuple[float, float, float]:
        vae.eval()
        with torch.no_grad():
            loss, recon, kl = vae.compute_loss(features_t[torch.tensor(val_idx, device=device_name)])
        return float(loss.item()), float(recon.item()), float(kl.item())

    def fit(self, X: pd.DataFrame, y: pd.DataFrame) -> "BaseVAESurvivalEstimator":
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch is required for VAE estimators.")
        generator = np.random.default_rng(int(self.random_state))
        matrix = self.prepare_feature_matrix(X, fit_columns=True)
        target_spec = SurvivalTargetSpec(self.target_mode, float(self.censor_bonus_days))
        valid_x, norm_y, valid_mask = self.prepare_standardized_target(matrix, y, target_spec)
        self.device_used_ = self.resolve_device(self.device)
        self.vae_, self.vae_history_, self.vae_train_idx_, self.vae_val_idx_ = self.fit_vae_encoder(valid_x, self.device_used_, generator)
        latents = self.vae_.encode_numpy(valid_x, self.device_used_)
        self.fit_latent_head(latents, norm_y, y.loc[y.index[valid_mask]], self.vae_train_idx_, self.vae_val_idx_)
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        latents = self.vae_.encode_numpy(self.prepare_feature_matrix(X, fit_columns=False), self.device_used_)
        return self.to_risk_series(self.predict_latent_head(latents), X.index, self.target_mode)

    def fit_latent_head(self, latents: np.ndarray, norm_y: np.ndarray, survival_frame: pd.DataFrame, train_idx: np.ndarray, val_idx: np.ndarray) -> None:
        raise NotImplementedError

    def predict_latent_head(self, latents: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class VAELinearEstimator(BaseVAESurvivalEstimator):
    """Ridge linear head adapter on VAE latents."""

    model_display_name = vae_linear_name

    def __init__(
        self, latent_dim: int = 16, hidden_dims: Any = (128, 64), dropout: float = 0.1,
        n_epochs: int = 50, lr: float = 1e-3, weight_decay: float = 1e-4, batch_size: int = 128,
        beta: float = 0.05, noise_std: float = 0.02, val_fraction: float = 0.15,
        early_stopping: bool = False, patience: int = 30, eta_min: float = 1e-6,
        alpha: float = 1.0, target_mode: str = "censor_adjusted_log_time",
        censor_bonus_days: float = 180.0, device: str = "cuda", random_state: int = DEFAULT_RANDOM_STATE,
    ) -> None:
        super().__init__(latent_dim, hidden_dims, dropout, n_epochs, lr, weight_decay, batch_size, beta, noise_std, val_fraction, early_stopping, patience, eta_min, target_mode, censor_bonus_days, device, random_state)
        self.alpha = alpha

    def fit_latent_head(self, latents: np.ndarray, norm_y: np.ndarray, survival_frame: pd.DataFrame, train_idx: np.ndarray, val_idx: np.ndarray) -> None:
        self.head_ = Ridge(alpha=float(self.alpha)).fit(latents[train_idx], norm_y[train_idx])

    def predict_latent_head(self, latents: np.ndarray) -> np.ndarray:
        return np.asarray(self.head_.predict(latents), dtype=float)


class VAEGbmEstimator(BaseVAESurvivalEstimator):
    """LightGBM head adapter on VAE latents."""

    model_display_name = vae_gbm_name

    def __init__(
        self, latent_dim: int = 16, hidden_dims: Any = (128, 64), dropout: float = 0.1,
        n_epochs: int = 50, lr: float = 1e-3, weight_decay: float = 1e-4, batch_size: int = 128,
        beta: float = 0.05, noise_std: float = 0.02, val_fraction: float = 0.15,
        early_stopping: bool = False, patience: int = 30, eta_min: float = 1e-6,
        n_estimators: int = 200, learning_rate: float = 0.05, num_leaves: int = 31,
        max_depth: int = 6, subsample: float = 0.8, colsample_bytree: float = 0.8, reg_lambda: float = 1.0,
        target_mode: str = "censor_adjusted_log_time", censor_bonus_days: float = 180.0,
        device: str = "cuda", random_state: int = DEFAULT_RANDOM_STATE,
    ) -> None:
        super().__init__(latent_dim, hidden_dims, dropout, n_epochs, lr, weight_decay, batch_size, beta, noise_std, val_fraction, early_stopping, patience, eta_min, target_mode, censor_bonus_days, device, random_state)
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.max_depth = max_depth
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.reg_lambda = reg_lambda

    def fit_latent_head(self, latents: np.ndarray, norm_y: np.ndarray, survival_frame: pd.DataFrame, train_idx: np.ndarray, val_idx: np.ndarray) -> None:
        if not LIGHTGBM_AVAILABLE:
            raise RuntimeError("LightGBM is required for VAE + LightGBM.")
        kwargs = self.filter_adapter_kwargs(LGBMRegressor, {
            "n_estimators": int(self.n_estimators), "learning_rate": float(self.learning_rate),
            "num_leaves": int(self.num_leaves), "max_depth": int(self.max_depth), "min_child_samples": 15,
            "subsample": float(self.subsample), "colsample_bytree": float(self.colsample_bytree),
            "reg_lambda": float(self.reg_lambda), "random_state": int(self.random_state), "verbose": -1, "n_jobs": -1,
        })
        callbacks = [cb for cb in (lgb_early_stopping(40, verbose=False) if lgb_early_stopping else None, lgb_log_evaluation(0) if lgb_log_evaluation else None) if cb is not None]
        self.head_ = LGBMRegressor(**kwargs)
        self.head_.fit(latents[train_idx], norm_y[train_idx], eval_set=[(latents[val_idx], norm_y[val_idx])], callbacks=callbacks)

    def predict_latent_head(self, latents: np.ndarray) -> np.ndarray:
        return np.asarray(self.head_.predict(latents), dtype=float)


class VAENNEstimator(BaseVAESurvivalEstimator):
    """PyTorch MLP head adapter on VAE latents (reuses BaseTorchSurvivalEstimator training loop)."""

    model_display_name = vae_nn_name

    def __init__(
        self, latent_dim: int = 16, hidden_dims: Any = (128, 64), dropout: float = 0.1,
        n_epochs: int = 50, lr: float = 1e-3, weight_decay: float = 1e-4, batch_size: int = 128,
        beta: float = 0.05, noise_std: float = 0.02, val_fraction: float = 0.15,
        early_stopping: bool = False, patience: int = 30, eta_min: float = 1e-6,
        head_hidden: Any = (64, 32), head_dropout: float = 0.1, head_lr: float = 1e-3,
        head_weight_decay: float = 1e-4, head_epochs: int = 50, head_early_stopping: bool = False,
        head_patience: int = 30, head_eta_min: float = 1e-6,
        target_mode: str = "censor_adjusted_log_time", censor_bonus_days: float = 180.0,
        device: str = "cuda", random_state: int = DEFAULT_RANDOM_STATE,
    ) -> None:
        super().__init__(latent_dim, hidden_dims, dropout, n_epochs, lr, weight_decay, batch_size, beta, noise_std, val_fraction, early_stopping, patience, eta_min, target_mode, censor_bonus_days, device, random_state)
        self.head_hidden = head_hidden
        self.head_dropout = head_dropout
        self.head_lr = head_lr
        self.head_weight_decay = head_weight_decay
        self.head_epochs = head_epochs
        self.head_early_stopping = head_early_stopping
        self.head_patience = head_patience
        self.head_eta_min = head_eta_min

    def fit_latent_head(self, latents: np.ndarray, norm_y: np.ndarray, survival_frame: pd.DataFrame, train_idx: np.ndarray, val_idx: np.ndarray) -> None:
        network = self.build_mlp_network(latents.shape[1], self.head_hidden, float(self.head_dropout)).to(self.device_used_)
        use_head_es = bool(self.head_early_stopping)
        schedule = TrainingSchedule(
            n_epochs=int(self.head_epochs), batch_size=max(16, min(256, len(train_idx) // 4)),
            learning_rate=float(self.head_lr), weight_decay=float(self.head_weight_decay),
            scheduler="cosine", early_stopping=use_head_es, patience=int(self.head_patience),
            noise_std=0.0, use_swa=False, eta_min=float(self.head_eta_min),
        )
        self.head_net_ = self.fit_torch_network(
            network, latents, norm_y, schedule, nn.MSELoss(), self.device_used_, int(self.random_state),
            train_idx if use_head_es else np.arange(len(latents)), val_idx if use_head_es else None,
        )

    def predict_latent_head(self, latents: np.ndarray) -> np.ndarray:
        self.head_net_.eval()
        with torch.no_grad():
            return self.head_net_(torch.tensor(latents, dtype=torch.float32, device=self.device_used_)).squeeze(-1).cpu().numpy()


class VAETransformerEstimator(VAENNEstimator):
    """Child of VAENNEstimator swapping only the encoder architecture to a Transformer."""

    model_display_name = vae_transformer_name

    def __init__(
        self, latent_dim: int = 16, hidden_dims: Any = (128, 64), dropout: float = 0.1,
        n_epochs: int = 50, lr: float = 1e-3, weight_decay: float = 1e-4, batch_size: int = 128,
        beta: float = 0.05, noise_std: float = 0.02, val_fraction: float = 0.15,
        early_stopping: bool = False, patience: int = 30, eta_min: float = 1e-6,
        n_heads: int = 4, n_layers: int = 2,
        head_hidden: Any = (64, 32), head_dropout: float = 0.1, head_lr: float = 1e-3,
        head_weight_decay: float = 1e-4, head_epochs: int = 50, head_early_stopping: bool = False,
        head_patience: int = 30, head_eta_min: float = 1e-6,
        target_mode: str = "censor_adjusted_log_time", censor_bonus_days: float = 180.0,
        device: str = "cuda", random_state: int = DEFAULT_RANDOM_STATE,
    ) -> None:
        super().__init__(
            latent_dim, hidden_dims, dropout, n_epochs, lr, weight_decay, batch_size, beta, noise_std,
            val_fraction, early_stopping, patience, eta_min, head_hidden, head_dropout, head_lr,
            head_weight_decay, head_epochs, head_early_stopping, head_patience, head_eta_min,
            target_mode, censor_bonus_days, device, random_state,
        )
        self.n_heads = n_heads
        self.n_layers = n_layers

    def build_vae_spec(self) -> VAEArchitectureSpec:
        return VAEArchitectureSpec(
            latent_dim=int(self.latent_dim), hidden_dims=self.hidden_dims, dropout=float(self.dropout),
            beta=float(self.beta), use_transformer=True, n_heads=int(self.n_heads), n_layers=int(self.n_layers),
        )


class VAESurvivalEstimator(BaseVAESurvivalEstimator):
    """Penalised CoxPH (lifelines) head adapter on VAE latents using true censoring."""

    model_display_name = vae_surv_name

    def __init__(
        self, latent_dim: int = 16, hidden_dims: Any = (128, 64), dropout: float = 0.1,
        n_epochs: int = 50, lr: float = 1e-3, weight_decay: float = 1e-4, batch_size: int = 128,
        beta: float = 0.05, noise_std: float = 0.02, val_fraction: float = 0.15,
        early_stopping: bool = False, patience: int = 30, eta_min: float = 1e-6,
        penalizer: float = 0.1, l1_ratio: float = 0.0,
        device: str = "cuda", random_state: int = DEFAULT_RANDOM_STATE,
    ) -> None:
        super().__init__(latent_dim, hidden_dims, dropout, n_epochs, lr, weight_decay, batch_size, beta, noise_std, val_fraction, early_stopping, patience, eta_min, "censor_adjusted_log_time", 180.0, device, random_state)
        self.penalizer = penalizer
        self.l1_ratio = l1_ratio

    def fit_latent_head(self, latents: np.ndarray, norm_y: np.ndarray, survival_frame: pd.DataFrame, train_idx: np.ndarray, val_idx: np.ndarray) -> None:
        if not LIFELINES_AVAILABLE:
            raise RuntimeError("lifelines is required for VAE + CoxPH.")
        self.z_cols_ = [f"z{i}" for i in range(latents.shape[1])]
        fit_frame = pd.DataFrame(latents[train_idx], columns=self.z_cols_)
        fit_frame[TIME_COL] = np.clip(pd.to_numeric(survival_frame[TIME_COL], errors="coerce").to_numpy(dtype=float)[train_idx], 1e-3, None)
        fit_frame[EVENT_COL] = pd.to_numeric(survival_frame[EVENT_COL], errors="coerce").to_numpy(dtype=int)[train_idx]
        self.head_cph_ = CoxPHFitter(penalizer=float(self.penalizer), l1_ratio=float(self.l1_ratio))
        self.head_cph_.fit(fit_frame, duration_col=TIME_COL, event_col=EVENT_COL)

    def predict(self, X: pd.DataFrame) -> pd.Series:
        latents = self.vae_.encode_numpy(self.prepare_feature_matrix(X, fit_columns=False), self.device_used_)
        risk = self.head_cph_.predict_partial_hazard(pd.DataFrame(latents, columns=self.z_cols_)).to_numpy(dtype=float).reshape(-1)
        return pd.Series(risk, index=X.index, name=self.model_display_name)


# ============================================================================
# 5. Composition Root (Pipeline Factories & Diagnostics)
# ============================================================================

class TabPFNSurvivalEstimator(BaseSurvivalEstimator):
    """TabPFN v2 regressor adapter trained on martingale residuals or censor-adjusted log-time."""

    model_display_name = tabpfn_name

    def __init__(
        self,
        target_mode: str = "martingale",
        censor_bonus_days: float = 180.0,
        n_estimators: int = 8,
        device: str = "cuda",
        random_state: int = DEFAULT_RANDOM_STATE,
    ) -> None:
        self.target_mode = target_mode
        self.censor_bonus_days = censor_bonus_days
        self.n_estimators = n_estimators
        self.device = device
        self.random_state = random_state

    @staticmethod
    def compute_martingale_target(y: pd.DataFrame) -> np.ndarray:
        times = np.clip(pd.to_numeric(y[TIME_COL], errors="coerce").to_numpy(dtype=float), 1e-3, None)
        events = pd.to_numeric(y[EVENT_COL], errors="coerce").fillna(0).to_numpy(dtype=float)
        _, inverse, counts = np.unique(times, return_inverse=True, return_counts=True)
        deaths = np.bincount(inverse, weights=events)
        at_risk = np.cumsum(counts[::-1])[::-1]
        cum_hazard = np.cumsum(deaths / np.maximum(at_risk, 1.0))
        return events - cum_hazard[inverse]

    def fit(self, X: pd.DataFrame, y: pd.DataFrame) -> "TabPFNSurvivalEstimator":
        if not TABPFN_AVAILABLE:
            raise ImportError("tabpfn is required for TabPFNSurvivalEstimator.")
        matrix = self.prepare_feature_matrix(X, fit_columns=True)
        if self.target_mode == "martingale":
            target = self.compute_martingale_target(y).astype(np.float32)
            valid_mask = np.ones(len(target), dtype=bool)
            self.risk_sign_ = 1.0
        else:
            target_spec = SurvivalTargetSpec("censor_adjusted_log_time", float(self.censor_bonus_days))
            target, valid_mask = target_spec.transform(y)
            target = target.astype(np.float32)
            self.risk_sign_ = -1.0
        resolved_device = "cuda" if (self.device == "cuda" and TORCH_AVAILABLE and torch.cuda.is_available()) else "cpu"
        safe_kwargs = self.filter_adapter_kwargs(
            TabPFNRegressor,
            {
                "n_estimators": int(self.n_estimators),
                "device": resolved_device,
                "random_state": int(self.random_state),
                "ignore_pretraining_limits": True,
            },
        )
        self.model_ = TabPFNRegressor(**safe_kwargs)
        self.model_.fit(matrix[valid_mask], target[valid_mask])
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        matrix = self.prepare_feature_matrix(X, fit_columns=False)
        preds = np.asarray(self.model_.predict(matrix), dtype=float).reshape(len(matrix))
        return pd.Series(self.risk_sign_ * preds, index=X.index, name=self.model_display_name)


def build_nn_pipelines(random_state: int = DEFAULT_RANDOM_STATE, device: str = "cpu") -> Dict[str, Pipeline]:
    """Composition root wiring SurvivalPreprocessor + neural survival adapters."""
    pipelines: Dict[str, Pipeline] = {
        random_shuffle_name: Pipeline([("preprocessor", SurvivalPreprocessor()), ("model", RandomShuffleBaseline(random_state=random_state))]),
        mlp_name: Pipeline([("preprocessor", SurvivalPreprocessor()), ("model", MLPSurvivalEstimator(device=device, random_state=random_state))]),
    }
    if PYTABKIT_AVAILABLE:
        pipelines[realmlp_name] = Pipeline([("preprocessor", SurvivalPreprocessor()), ("model", RealMLPSurvivalEstimator(device=device, random_state=random_state))])
    if TABM_AVAILABLE:
        pipelines[tabm_name] = Pipeline([("preprocessor", SurvivalPreprocessor()), ("model", TabMSurvivalEstimator(device=device, random_state=random_state))])
    if TABPFN_AVAILABLE:
        pipelines[tabpfn_name] = Pipeline([("preprocessor", SurvivalPreprocessor()), ("model", TabPFNSurvivalEstimator(device=device, random_state=random_state))])
    return pipelines


def build_vae_pipelines(random_state: int = DEFAULT_RANDOM_STATE, device: str = "cpu") -> Dict[str, Pipeline]:
    """Composition root wiring SurvivalPreprocessor + all five VAE survival adapters."""
    pipelines: Dict[str, Pipeline] = {
        random_shuffle_name: Pipeline([("preprocessor", SurvivalPreprocessor()), ("model", RandomShuffleBaseline(random_state=random_state))]),
    }
    if not TORCH_AVAILABLE:
        return pipelines
    shared = {"device": device, "random_state": random_state}
    pipelines[vae_linear_name] = Pipeline([("preprocessor", SurvivalPreprocessor()), ("model", VAELinearEstimator(**shared))])
    if LIGHTGBM_AVAILABLE:
        pipelines[vae_gbm_name] = Pipeline([("preprocessor", SurvivalPreprocessor()), ("model", VAEGbmEstimator(**shared))])
    pipelines[vae_nn_name] = Pipeline([("preprocessor", SurvivalPreprocessor()), ("model", VAENNEstimator(**shared))])
    if LIFELINES_AVAILABLE:
        pipelines[vae_surv_name] = Pipeline([("preprocessor", SurvivalPreprocessor()), ("model", VAESurvivalEstimator(**shared))])
    pipelines[vae_transformer_name] = Pipeline([("preprocessor", SurvivalPreprocessor()), ("model", VAETransformerEstimator(**shared))])
    return pipelines


def run_vae_training_validation_curves(
    master_train: pd.DataFrame,
    y_survival: pd.DataFrame,
    cv_splits: Sequence[Tuple[np.ndarray, np.ndarray]],
    experiment_results: Dict[str, Dict[str, Any]],
    tuned_model_names: Sequence[str],
    n_epochs: int = 80,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> None:
    """Plot VAE reconstruction/KL curves and head validation C-index inline."""
    vae_models = [name for name in tuned_model_names if name.startswith("VAE")]
    if not vae_models:
        return
    figure, axes = plt.subplots(len(vae_models), 2, figsize=(13, 3.4 * len(vae_models)), squeeze=False)
    for row, model_name in enumerate(vae_models):
        result = experiment_results.get(model_name)
        history = getattr(result["best_estimator"].named_steps["model"], "vae_history_", None) if result else None
        if history is None:
            continue
        epochs = np.arange(1, len(history["train_total"]) + 1)
        ax_vae, ax_head = axes[row, 0], axes[row, 1]
        ax_vae.plot(epochs, history["train_recon"], label="Train Recon", color="#1F5A96")
        ax_vae.plot(epochs, history["val_recon"], label="Val Recon", color="#C44E52")
        ax_vae.plot(epochs, history["train_kl"], label="Train KL", color="#1F5A96", linestyle="--")
        ax_vae.plot(epochs, history["val_kl"], label="Val KL", color="#C44E52", linestyle="--")
        ax_vae.set(xlabel="VAE Epoch", ylabel="Loss", title=f"{model_name} — VAE Loss Curves")
        ax_vae.legend(loc="upper right", frameon=False, fontsize=8)
        ax_vae.grid(alpha=0.3)
        ax_head.bar([model_name], [result["Val_C"]], color="#2A9D8F")
        ax_head.set(ylim=(0.45, 0.80), ylabel="Val C-index", title=f"{model_name} — Head Val C (OOF)")
        ax_head.grid(alpha=0.3, axis="y")
    plt.suptitle("VAE Family: Reconstruction/KL Training Dynamics & Head Performance", fontweight="bold")
    plt.tight_layout()
    plt.show()
