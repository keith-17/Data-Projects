"""Neural tabular survival estimators: sklearn MLP, RealMLP-TD (pytabkit), TabM (efficient MLP ensemble)."""
from __future__ import annotations

import inspect
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline

try:
    from src.config import DEFAULT_RANDOM_STATE, EVENT_COL, TIME_COL, random_shuffle_name, scaled_feature_prefix
    from src.utils import SurvivalPreprocessor
    from src.baseline_utils import RandomShuffleBaseline
except ModuleNotFoundError:
    from config import DEFAULT_RANDOM_STATE, EVENT_COL, TIME_COL, random_shuffle_name, scaled_feature_prefix
    from utils import SurvivalPreprocessor
    from baseline_utils import RandomShuffleBaseline

try:
    import torch  # noqa: F401
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
try:
    from pytabkit import RealMLP_TD_Regressor
    PYTABKIT_AVAILABLE = True
except ImportError:
    RealMLP_TD_Regressor = None
    PYTABKIT_AVAILABLE = False
try:
    from tabm import TabMRegressor
    TABM_AVAILABLE = True
except ImportError:
    TabMRegressor = None
    TABM_AVAILABLE = False

mlp_name = "MLP"
realmlp_name = "RealMLP-TD"
tabm_name = "TabM"
blend_realmlp_tabm_name = "Blend (RealMLP+TabM)"
blend_all_nn_name = "Blend (All NN)"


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


class MLPSurvivalEstimator(BaseEstimator):
    """sklearn MLP on the censor-adjusted log-time survival target (risk = -predicted log-time)."""

    def __init__(self, hidden_layer_sizes=(128, 64), alpha: float = 0.01, learning_rate_init: float = 0.001,
                 max_iter: int = 300, batch_size: int = 128, target_mode: str = "censor_adjusted_log_time",
                 censor_bonus_days: float = 180.0, early_horizon_days: float = 365.0,
                 random_state: int = DEFAULT_RANDOM_STATE) -> None:
        self.hidden_layer_sizes = hidden_layer_sizes
        self.alpha = alpha
        self.learning_rate_init = learning_rate_init
        self.max_iter = max_iter
        self.batch_size = batch_size
        self.target_mode = target_mode
        self.censor_bonus_days = censor_bonus_days
        self.early_horizon_days = early_horizon_days
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: pd.DataFrame) -> "MLPSurvivalEstimator":
        self.feature_cols_: List[str] = _select_feature_columns(X)
        matrix = X.loc[:, self.feature_cols_].to_numpy(dtype=float)
        target, mask = build_survival_regression_target(y, self.target_mode, self.censor_bonus_days, self.early_horizon_days)
        hidden_dims = (
            tuple(int(part) for part in self.hidden_layer_sizes.split("x"))
            if isinstance(self.hidden_layer_sizes, str)
            else tuple(self.hidden_layer_sizes)
        )
        common = dict(
            hidden_layer_sizes=hidden_dims, alpha=float(self.alpha),
            learning_rate_init=float(self.learning_rate_init), max_iter=int(self.max_iter),
            batch_size=int(self.batch_size), early_stopping=True, random_state=self.random_state,
        )
        if self.target_mode == "early_event_prob":
            self.model_ = MLPClassifier(**common)
        else:
            self.model_ = MLPRegressor(**common)
        self.model_.fit(matrix[mask], target[mask])
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        matrix = X.loc[:, self.feature_cols_].to_numpy(dtype=float)
        if self.target_mode == "early_event_prob":
            risk = self.model_.predict_proba(matrix)[:, 1]
        else:
            risk = -self.model_.predict(matrix)
        return pd.Series(risk, index=X.index, name=mlp_name)


class RealMLPSurvivalEstimator(BaseEstimator):
    """RealMLP-TD (pytabkit) — tuned-defaults neural tabular model on the survival regression target."""

    def __init__(self, n_epochs: int = 256, lr: float = 0.04, batch_size: int = 256,
                 censor_bonus_days: float = 180.0, device: str = "cpu",
                 random_state: int = DEFAULT_RANDOM_STATE) -> None:
        self.n_epochs = n_epochs
        self.lr = lr
        self.batch_size = batch_size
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
                 n_epochs: int = 100, lr: float = 0.001, weight_decay: float = 0.001, batch_size: int = 256,
                 censor_bonus_days: float = 180.0, device: str = "cpu",
                 random_state: int = DEFAULT_RANDOM_STATE) -> None:
        self.n_blocks = n_blocks
        self.k = k
        self.d_block = d_block
        self.dropout = dropout
        self.n_epochs = n_epochs
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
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
            "device": self.device, "random_state": int(self.random_state),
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
        mlp_name: Pipeline([("preprocessor", SurvivalPreprocessor()), ("model", MLPSurvivalEstimator(random_state=random_state))]),
    }
    if PYTABKIT_AVAILABLE:
        pipelines[realmlp_name] = Pipeline([("preprocessor", SurvivalPreprocessor()), ("model", RealMLPSurvivalEstimator(device=device, random_state=random_state))])
    if TABM_AVAILABLE:
        pipelines[tabm_name] = Pipeline([("preprocessor", SurvivalPreprocessor()), ("model", TabMSurvivalEstimator(device=device, random_state=random_state))])
    return pipelines