"""Gradient-boosting survival estimators: XGBoost / LightGBM (custom Cox) / CatBoost / sksurv componentwise."""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.pipeline import Pipeline

try:
    from src.config import (
        DEFAULT_RANDOM_STATE,
        EVENT_COL,
        TIME_COL,
        blend_all_gbm_name,
        blend_gbm_trees_name,
        catboost_cox_name,
        componentwise_gbm_name,
        deep_lightgbm_name,
        lightgbm_cox_name,
        random_shuffle_name,
        scaled_feature_prefix,
        xgboost_cox_name,
    )
    from src.utils import SurvivalPreprocessor, compute_lifelines_c_index
    from src.baseline_utils import RandomShuffleBaseline
except ModuleNotFoundError:
    from config import (
        DEFAULT_RANDOM_STATE,
        EVENT_COL,
        TIME_COL,
        blend_all_gbm_name,
        blend_gbm_trees_name,
        catboost_cox_name,
        componentwise_gbm_name,
        deep_lightgbm_name,
        lightgbm_cox_name,
        random_shuffle_name,
        scaled_feature_prefix,
        xgboost_cox_name,
    )
    from utils import SurvivalPreprocessor, compute_lifelines_c_index
    from baseline_utils import RandomShuffleBaseline

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    xgb = None
    XGBOOST_AVAILABLE = False
try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except ImportError:
    lgb = None
    LIGHTGBM_AVAILABLE = False
try:
    from catboost import CatBoostRegressor
    CATBOOST_AVAILABLE = True
except ImportError:
    CatBoostRegressor = None
    CATBOOST_AVAILABLE = False
try:
    from sksurv.linear_model import ComponentwiseGradientBoostingSurvivalAnalysis
    from sksurv.util import Surv
    SKSURV_AVAILABLE = True
except ImportError:
    ComponentwiseGradientBoostingSurvivalAnalysis = None
    Surv = None
    SKSURV_AVAILABLE = False


def _select_feature_columns(frame: pd.DataFrame) -> List[str]:
    """Fold-scaled candidates + fold-safe SVD / NA-TE extras."""
    cols = [c for c in frame.columns if c.startswith(scaled_feature_prefix)]
    cols += [c for c in frame.columns if c.endswith("_na_te") or c.startswith("svd_sparse_")]
    return list(dict.fromkeys(cols))


def _to_sksurv_target(y: pd.DataFrame):
    return Surv.from_arrays(
        event=pd.to_numeric(y[EVENT_COL], errors="coerce").to_numpy(dtype=bool),
        time=pd.to_numeric(y[TIME_COL], errors="coerce").to_numpy(dtype=float),
    )


def _orient_risk_sign(y: pd.DataFrame, raw_scores) -> float:
    """Auto-calibrate orientation on TRAIN ONLY: +1 if higher score already means earlier event."""
    c = compute_lifelines_c_index(y, raw_scores)
    return 1.0 if (np.isfinite(c) and c >= 0.5) else -1.0


def _cox_breslow_grad_hess(signed_time: np.ndarray, margin: np.ndarray):
    """Vectorized Breslow Cox partial-likelihood gradient/hessian (signed time: +event / -censored)."""
    times = np.abs(np.asarray(signed_time, dtype=float))
    events = (np.asarray(signed_time) > 0).astype(float)
    n = len(times)
    order = np.argsort(-times, kind="mergesort")
    inverse = np.empty(n, dtype=int)
    inverse[order] = np.arange(n)
    t_sorted = times[order]
    e_sorted = events[order]
    w = np.exp(margin[order] - float(np.max(margin)))
    risk = np.cumsum(w)
    last_idx = np.searchsorted(-t_sorted, -t_sorted, side="right") - 1
    risk_at = np.maximum(risk[last_idx], 1e-12)
    d_events = np.zeros(n)
    np.add.at(d_events, last_idx, e_sorted)
    s1 = np.cumsum((d_events / risk_at)[::-1])[::-1]
    s2 = np.cumsum((d_events / (risk_at ** 2))[::-1])[::-1]
    grad_sorted = w * s1 - e_sorted
    hess_sorted = np.maximum(w * s1 - w * w * s2, 1e-6)
    return grad_sorted[inverse], hess_sorted[inverse]


def cox_breslow_objective(y_true, y_pred):
    """LightGBM custom objective: minimises negative Cox partial log-likelihood (Breslow ties)."""
    return _cox_breslow_grad_hess(np.asarray(y_true), np.asarray(y_pred, dtype=float))


class XGBoostCoxEstimator(BaseEstimator):
    """XGBoost survival boosting: objective_mode='cox' (risk = hazard ratio) or 'aft' (risk = -time)."""

    def __init__(self, objective_mode: str = "cox", n_estimators: int = 100, max_depth: int = 4,
                 learning_rate: float = 0.05, subsample: float = 0.8, colsample_bytree: float = 0.8,
                 min_child_weight: int = 5, reg_lambda: float = 1.0, reg_alpha: float = 0.0,
                 aft_sigma: float = 1.0, random_state: int = DEFAULT_RANDOM_STATE) -> None:
        self.objective_mode = objective_mode
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.min_child_weight = min_child_weight
        self.reg_lambda = reg_lambda
        self.reg_alpha = reg_alpha
        self.aft_sigma = aft_sigma
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: pd.DataFrame) -> "XGBoostCoxEstimator":
        self.feature_cols_: List[str] = _select_feature_columns(X)
        matrix = X.loc[:, self.feature_cols_].to_numpy(dtype=np.float32)
        times = pd.to_numeric(y[TIME_COL], errors="coerce").to_numpy(dtype=float)
        events = pd.to_numeric(y[EVENT_COL], errors="coerce").to_numpy(dtype=int)
        params = {
            "eta": float(self.learning_rate), "max_depth": int(self.max_depth), "subsample": float(self.subsample),
            "colsample_bytree": float(self.colsample_bytree), "min_child_weight": float(self.min_child_weight),
            "lambda": float(self.reg_lambda), "alpha": float(self.reg_alpha),
            "tree_method": "hist", "device": "cuda", "seed": int(self.random_state), "verbosity": 0,
        }
        if self.objective_mode == "aft":
            dtrain = xgb.DMatrix(matrix)
            dtrain.set_float_info("label_lower_bound", times)
            dtrain.set_float_info("label_upper_bound", np.where(events == 1, times, np.inf))
            params.update({"objective": "survival:aft", "eval_metric": "aft-nloglik",
                           "aft_loss_distribution": "normal", "aft_loss_distribution_scale": float(self.aft_sigma)})
        else:
            dtrain = xgb.DMatrix(matrix, label=np.where(events == 1, times, -times))
            params.update({"objective": "survival:cox", "eval_metric": "cox-nloglik"})
        try:
            self.booster_ = xgb.train(params, dtrain, num_boost_round=int(self.n_estimators))
            print("XGBoost device=cuda", flush=True)
        except Exception as exc:
            print(f"XGBoost GPU failed ({exc}); falling back to CPU", flush=True)
            params.pop("device", None)
            self.booster_ = xgb.train(params, dtrain, num_boost_round=int(self.n_estimators))
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        dmat = xgb.DMatrix(X.loc[:, self.feature_cols_].to_numpy(dtype=np.float32))
        pred = self.booster_.predict(dmat)
        risk = -pred if self.objective_mode == "aft" else pred
        return pd.Series(risk, index=X.index, name=xgboost_cox_name)


class LightGBMCoxEstimator(BaseEstimator):
    """LightGBM with a custom Breslow Cox objective; predict returns the log-risk margin."""

    def __init__(self, n_estimators: int = 50, learning_rate: float = 0.05, num_leaves: int = 15,
                 max_depth: int = 6, min_child_samples: int = 20, subsample: float = 0.8,
                 colsample_bytree: float = 0.8, reg_lambda: float = 1.0, reg_alpha: float = 0.0,
                 boosting_type: str = "gbdt", drop_rate: float = 0.1, skip_drop: float = 0.5, max_drop: int = 50,
                 random_state: int = DEFAULT_RANDOM_STATE) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.max_depth = max_depth
        self.min_child_samples = min_child_samples
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.reg_lambda = reg_lambda
        self.reg_alpha = reg_alpha
        self.boosting_type = boosting_type
        self.drop_rate = drop_rate
        self.skip_drop = skip_drop
        self.max_drop = max_drop
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: pd.DataFrame) -> "LightGBMCoxEstimator":
        self.feature_cols_: List[str] = _select_feature_columns(X)
        matrix = X.loc[:, self.feature_cols_].to_numpy(dtype=float)
        times = pd.to_numeric(y[TIME_COL], errors="coerce").to_numpy(dtype=float)
        events = pd.to_numeric(y[EVENT_COL], errors="coerce").to_numpy(dtype=int)
        signed = np.where(events == 1, times, -times)
        common = dict(objective=cox_breslow_objective, n_estimators=int(self.n_estimators),
            learning_rate=float(self.learning_rate), num_leaves=int(self.num_leaves), max_depth=int(self.max_depth),
            min_child_samples=int(self.min_child_samples), subsample=float(self.subsample), subsample_freq=1,
            colsample_bytree=float(self.colsample_bytree), reg_lambda=float(self.reg_lambda),
            reg_alpha=float(self.reg_alpha), boosting_type=self.boosting_type, drop_rate=float(self.drop_rate), skip_drop=float(self.skip_drop), max_drop=int(self.max_drop), random_state=self.random_state, n_jobs=1, verbosity=-1)
        try:
            self.model_ = lgb.LGBMRegressor(device_type="gpu", **common)
            self.model_.fit(matrix, signed); print("LightGBM device=gpu", flush=True)
        except Exception as exc:
            print(f"LightGBM GPU failed ({exc}); falling back to CPU", flush=True)
            self.model_ = lgb.LGBMRegressor(**common); self.model_.fit(matrix, signed)
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        risk = self.model_.predict(X.loc[:, self.feature_cols_].to_numpy(dtype=float))
        return pd.Series(risk, index=X.index, name=lightgbm_cox_name)


class DeepLightGBMCoxEstimator(LightGBMCoxEstimator):
    """Deep LightGBM variant via lightgbm import: DART boosting, deep trees (num_leaves/depth searched wider).

    Note: the separate DeepGBM library (GBDT+NN, deepgbm package) is not available on PyPI/Kaggle,
    so this is a clearly labelled LightGBM DART/deep variant, not the DeepGBM library.
    """
    def __init__(self, n_estimators: int = 250, learning_rate: float = 0.03, num_leaves: int = 127,
                 max_depth: int = 10, min_child_samples: int = 10, subsample: float = 0.8,
                 colsample_bytree: float = 0.8, reg_lambda: float = 1.0, reg_alpha: float = 0.0,
                 boosting_type: str = "dart", drop_rate: float = 0.1, skip_drop: float = 0.5, max_drop: int = 50,
                 random_state: int = DEFAULT_RANDOM_STATE) -> None:
        super().__init__(n_estimators=n_estimators, learning_rate=learning_rate, num_leaves=num_leaves,
            max_depth=max_depth, min_child_samples=min_child_samples, subsample=subsample,
            colsample_bytree=colsample_bytree, reg_lambda=reg_lambda, reg_alpha=reg_alpha,
            boosting_type=boosting_type, drop_rate=drop_rate, skip_drop=skip_drop, max_drop=max_drop,
            random_state=random_state)


class CatBoostCoxEstimator(BaseEstimator):
    """CatBoost native Cox loss (signed-time labels); orientation auto-calibrated on train.

    Fallback loss_mode='censor_adjusted_log_time' mirrors the RF notebook's regression adaptation.
    """

    def __init__(self, loss_mode: str = "cox", iterations: int = 100, learning_rate: float = 0.05,
                 depth: int = 5, l2_leaf_reg: float = 3.0, subsample: float = 0.8,
                 censor_bonus_days: float = 180.0, random_state: int = DEFAULT_RANDOM_STATE) -> None:
        self.loss_mode = loss_mode
        self.iterations = iterations
        self.learning_rate = learning_rate
        self.depth = depth
        self.l2_leaf_reg = l2_leaf_reg
        self.subsample = subsample
        self.censor_bonus_days = censor_bonus_days
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: pd.DataFrame) -> "CatBoostCoxEstimator":
        self.feature_cols_: List[str] = _select_feature_columns(X)
        matrix = X.loc[:, self.feature_cols_].to_numpy(dtype=float)
        times = pd.to_numeric(y[TIME_COL], errors="coerce").to_numpy(dtype=float)
        events = pd.to_numeric(y[EVENT_COL], errors="coerce").to_numpy(dtype=int)
        if self.loss_mode == "cox":
            label = np.where(events == 1, times, -times)
            loss_function = "Cox"
        else:
            label = np.log1p(times + float(self.censor_bonus_days) * (1.0 - events))
            loss_function = "RMSE"
        common = dict(loss_function=loss_function, iterations=int(self.iterations),
            learning_rate=float(self.learning_rate), depth=int(self.depth), l2_leaf_reg=float(self.l2_leaf_reg),
            subsample=float(self.subsample), bootstrap_type="Bernoulli", allow_writing_files=False,
            verbose=False, random_seed=int(self.random_state))
        try:
            self.model_ = CatBoostRegressor(task_type="GPU", devices="0", **common)
            self.model_.fit(matrix, label); print("CatBoost task_type=GPU", flush=True)
        except Exception as exc:
            print(f"CatBoost GPU failed ({exc}); falling back to CPU", flush=True)
            self.model_ = CatBoostRegressor(thread_count=-1, **common); self.model_.fit(matrix, label)
        self.sign_ = _orient_risk_sign(y, self.model_.predict(matrix)) if self.loss_mode == "cox" else -1.0
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        risk = self.sign_ * self.model_.predict(X.loc[:, self.feature_cols_].to_numpy(dtype=float))
        return pd.Series(risk, index=X.index, name=catboost_cox_name)


class ComponentwiseGBMEstimator(BaseEstimator):
    """sksurv component-wise (per-feature) CoxPH boosting — sparse, interpretable selection."""

    def __init__(self, loss: str = "coxph", n_estimators: int = 200, learning_rate: float = 0.1,
                 subsample: float = 0.8, dropout_rate: float = 0.0,
                 random_state: int = DEFAULT_RANDOM_STATE) -> None:
        self.loss = loss
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.dropout_rate = dropout_rate
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: pd.DataFrame) -> "ComponentwiseGBMEstimator":
        self.feature_cols_: List[str] = _select_feature_columns(X)
        matrix = X.loc[:, self.feature_cols_].to_numpy(dtype=float)
        self.model_ = ComponentwiseGradientBoostingSurvivalAnalysis(
            loss=self.loss, n_estimators=int(self.n_estimators), learning_rate=float(self.learning_rate),
            subsample=float(self.subsample), dropout_rate=float(self.dropout_rate), random_state=self.random_state,
        )
        self.model_.fit(matrix, _to_sksurv_target(y))
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        risk = self.model_.predict(X.loc[:, self.feature_cols_].to_numpy(dtype=float))
        return pd.Series(risk, index=X.index, name=componentwise_gbm_name)


def build_gbm_pipelines(random_state: int = DEFAULT_RANDOM_STATE, include_sksurv_models: bool = True) -> Dict[str, Pipeline]:
    """Ordered GBM pipelines keyed by model name (optional deps skipped gracefully)."""
    pipelines: Dict[str, Pipeline] = {
        random_shuffle_name: Pipeline([("preprocessor", SurvivalPreprocessor()), ("model", RandomShuffleBaseline(random_state=random_state))]),
    }
    if XGBOOST_AVAILABLE:
        pipelines[xgboost_cox_name] = Pipeline([("preprocessor", SurvivalPreprocessor()), ("model", XGBoostCoxEstimator(random_state=random_state))])
    if LIGHTGBM_AVAILABLE:
        pipelines[lightgbm_cox_name] = Pipeline([("preprocessor", SurvivalPreprocessor()), ("model", LightGBMCoxEstimator(random_state=random_state))])
        pipelines[deep_lightgbm_name] = Pipeline([("preprocessor", SurvivalPreprocessor()), ("model", DeepLightGBMCoxEstimator(random_state=random_state))])
    if CATBOOST_AVAILABLE:
        pipelines[catboost_cox_name] = Pipeline([("preprocessor", SurvivalPreprocessor()), ("model", CatBoostCoxEstimator(random_state=random_state))])
    if include_sksurv_models and SKSURV_AVAILABLE:
        pipelines[componentwise_gbm_name] = Pipeline([("preprocessor", SurvivalPreprocessor()), ("model", ComponentwiseGBMEstimator(random_state=random_state))])
    return pipelines