"""Hexagonal gradient-boosting survival adapters built on BaseGBMSurvivalEstimator."""
from __future__ import annotations

from typing import Dict, List, Tuple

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
        lightgbm_ipcw_name,
        random_shuffle_name,
        scaled_feature_prefix,
        xgboost_aft_name,
        xgboost_cox_name,
    )
    from src.utils import SurvivalPreprocessor, augment_survival_training_data, compute_lifelines_c_index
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
        lightgbm_ipcw_name,
        random_shuffle_name,
        scaled_feature_prefix,
        xgboost_aft_name,
        xgboost_cox_name,
    )
    from utils import SurvivalPreprocessor, augment_survival_training_data, compute_lifelines_c_index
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


class BaseGBMSurvivalEstimator(BaseEstimator):
    """Parent class for all GBM survival adapters: feature selection, survival unpacking, Cox Breslow grad, sign calibration."""

    model_display_name: str = "GBMSurvival"

    @staticmethod
    def select_feature_columns(frame: pd.DataFrame) -> List[str]:
        cols = [col for col in frame.columns if col.startswith(scaled_feature_prefix)]
        cols += [col for col in frame.columns if col.endswith("_na_te") or col.startswith("svd_sparse_")]
        return list(dict.fromkeys(cols))

    def prepare_matrix(self, frame: pd.DataFrame, fit_columns: bool = False) -> np.ndarray:
        if fit_columns:
            self.feature_cols_: List[str] = self.select_feature_columns(frame)
        return frame.loc[:, self.feature_cols_].to_numpy(dtype=float)

    @staticmethod
    def unpack_survival(y: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        times = np.clip(pd.to_numeric(y[TIME_COL], errors="coerce").to_numpy(dtype=float), 1e-3, None)
        events = pd.to_numeric(y[EVENT_COL], errors="coerce").to_numpy(dtype=int)
        return times, events

    @staticmethod
    def to_signed_time(y: pd.DataFrame) -> np.ndarray:
        times, events = BaseGBMSurvivalEstimator.unpack_survival(y)
        return np.where(events == 1, times, -times)

    @staticmethod
    def to_sksurv_target(y: pd.DataFrame):
        times, events = BaseGBMSurvivalEstimator.unpack_survival(y)
        return Surv.from_arrays(event=events.astype(bool), time=times)

    @staticmethod
    def orient_risk_sign(y: pd.DataFrame, raw_scores: np.ndarray) -> float:
        concordance = compute_lifelines_c_index(y, raw_scores)
        return 1.0 if (np.isfinite(concordance) and concordance >= 0.5) else -1.0

    @staticmethod
    def cox_breslow_objective(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Vectorized Breslow Cox partial-likelihood gradient and hessian."""
        times = np.abs(np.asarray(y_true, dtype=float))
        events = (np.asarray(y_true) > 0).astype(float)
        margin = np.asarray(y_pred, dtype=float)
        n_rows = len(times)
        order = np.argsort(-times, kind="mergesort")
        inverse = np.empty(n_rows, dtype=int)
        inverse[order] = np.arange(n_rows)
        sorted_times, sorted_events = times[order], events[order]
        weights = np.exp(margin[order] - float(np.max(margin)))
        risk_set = np.cumsum(weights)
        last_idx = np.searchsorted(-sorted_times, -sorted_times, side="right") - 1
        risk_at = np.maximum(risk_set[last_idx], 1e-12)
        tied_events = np.zeros(n_rows)
        np.add.at(tied_events, last_idx, sorted_events)
        sum_1 = np.cumsum((tied_events / risk_at)[::-1])[::-1]
        sum_2 = np.cumsum((tied_events / (risk_at ** 2))[::-1])[::-1]
        grad_sorted = weights * sum_1 - sorted_events
        hess_sorted = np.maximum(weights * sum_1 - weights * weights * sum_2, 1e-6)
        return grad_sorted[inverse], hess_sorted[inverse]

    @staticmethod
    def compute_nelson_aalen_hazard(times: np.ndarray, events: np.ndarray) -> np.ndarray:
        """Compute per-patient Nelson-Aalen cumulative hazard H0(T)."""
        _, inverse, counts = np.unique(times, return_inverse=True, return_counts=True)
        deaths = np.bincount(inverse, weights=events.astype(float))
        at_risk = np.cumsum(counts[::-1])[::-1]
        return np.cumsum(deaths / np.maximum(at_risk, 1.0))[inverse]

    @staticmethod
    def compute_ipcw_censor_weights(times: np.ndarray, events: np.ndarray, clip_max: float = 10.0) -> np.ndarray:
        """Compute normalized Inverse Probability of Censoring Weights via Kaplan-Meier."""
        _, inverse, counts = np.unique(times, return_inverse=True, return_counts=True)
        censored = np.bincount(inverse, weights=(1 - events).astype(float))
        at_risk = np.cumsum(counts[::-1])[::-1]
        surv_c = np.cumprod(1.0 - censored / np.maximum(at_risk, 1.0))
        g_t = np.clip(surv_c[inverse], 1.0 / float(clip_max), 1.0)
        weights = np.where(events == 1, 1.0 / g_t, 0.25)
        return weights / max(float(np.mean(weights)), 1e-6)

    def to_risk_series(self, raw_scores: np.ndarray, index: pd.Index, sign: float = 1.0) -> pd.Series:
        return pd.Series(float(sign) * np.asarray(raw_scores, dtype=float), index=index, name=self.model_display_name)


cox_breslow_objective = BaseGBMSurvivalEstimator.cox_breslow_objective


class XGBoostCoxEstimator(BaseGBMSurvivalEstimator):
    """XGBoost survival adapter: objective_mode='cox' (hazard ratio) or 'aft' (-predicted time)."""

    model_display_name = xgboost_cox_name

    def __init__(
        self, objective_mode: str = "cox", n_estimators: int = 100, max_depth: int = 4,
        learning_rate: float = 0.05, subsample: float = 0.8, colsample_bytree: float = 0.8,
        min_child_weight: int = 5, reg_lambda: float = 1.0, reg_alpha: float = 0.0,
        aft_sigma: float = 1.0, aft_loss_distribution: str = "normal",
        augment_copies: int = 0, augment_noise_std: float = 0.05,
        random_state: int = DEFAULT_RANDOM_STATE,
    ) -> None:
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
        self.aft_loss_distribution = aft_loss_distribution
        self.augment_copies = augment_copies
        self.augment_noise_std = augment_noise_std
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: pd.DataFrame) -> "XGBoostCoxEstimator":
        matrix = self.prepare_matrix(X, fit_columns=True)
        times, events = self.unpack_survival(y)
        matrix, times, events = augment_survival_training_data(
            matrix, times, events, n_copies=self.augment_copies, noise_std=self.augment_noise_std, random_state=self.random_state
        )
        params = {
            "max_depth": int(self.max_depth), "eta": float(self.learning_rate),
            "subsample": float(self.subsample), "colsample_bytree": float(self.colsample_bytree),
            "min_child_weight": float(self.min_child_weight), "lambda": float(self.reg_lambda),
            "alpha": float(self.reg_alpha), "tree_method": "hist", "device": "cuda",
            "seed": int(self.random_state), "verbosity": 0,
        }
        if self.objective_mode == "aft":
            dtrain = xgb.DMatrix(matrix)
            dtrain.set_float_info("label_lower_bound", times)
            dtrain.set_float_info("label_upper_bound", np.where(events == 1, times, np.inf))
            params.update({
                "objective": "survival:aft",
                "eval_metric": "aft-nloglik",
                "aft_loss_distribution": str(self.aft_loss_distribution),
                "aft_loss_distribution_scale": float(self.aft_sigma),
                "base_score": float(np.median(times)),
            })
        else:
            dtrain = xgb.DMatrix(matrix, label=np.where(events == 1, times, -times))
            params.update({"objective": "survival:cox", "eval_metric": "cox-nloglik"})
        try:
            self.booster_ = xgb.train(params, dtrain, num_boost_round=int(self.n_estimators))
        except Exception:
            params.pop("device", None)
            self.booster_ = xgb.train(params, dtrain, num_boost_round=int(self.n_estimators))
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        raw = self.booster_.predict(xgb.DMatrix(self.prepare_matrix(X, fit_columns=False)))
        return self.to_risk_series(raw, X.index, sign=-1.0 if self.objective_mode == "aft" else 1.0)


class XGBoostAFTEstimator(XGBoostCoxEstimator):
    """Child of XGBoostCoxEstimator using Accelerated Failure Time (Normal or Logistic)."""

    model_display_name = xgboost_aft_name

    def __init__(
        self, n_estimators: int = 150, max_depth: int = 3, learning_rate: float = 0.03,
        subsample: float = 0.8, colsample_bytree: float = 0.7, min_child_weight: int = 3,
        reg_lambda: float = 5.0, reg_alpha: float = 0.5, aft_sigma: float = 1.2,
        aft_loss_distribution: str = "normal", random_state: int = DEFAULT_RANDOM_STATE,
    ) -> None:
        super().__init__(
            objective_mode="aft", n_estimators=n_estimators, max_depth=max_depth,
            learning_rate=learning_rate, subsample=subsample, colsample_bytree=colsample_bytree,
            min_child_weight=min_child_weight, reg_lambda=reg_lambda, reg_alpha=reg_alpha,
            aft_sigma=aft_sigma, aft_loss_distribution=aft_loss_distribution, random_state=random_state,
        )


class LightGBMIPCWEstimator(BaseGBMSurvivalEstimator):
    """LightGBM regressor on Nelson-Aalen cumulative hazard with IPCW weights & Tikhonov L2."""

    model_display_name = lightgbm_ipcw_name

    def __init__(
        self, n_estimators: int = 120, learning_rate: float = 0.03, num_leaves: int = 15,
        max_depth: int = 4, min_child_samples: int = 25, subsample: float = 0.8,
        colsample_bytree: float = 0.7, reg_lambda: float = 10.0, reg_alpha: float = 0.5,
        ipcw_clip_max: float = 10.0, random_state: int = DEFAULT_RANDOM_STATE,
    ) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.max_depth = max_depth
        self.min_child_samples = min_child_samples
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.reg_lambda = reg_lambda
        self.reg_alpha = reg_alpha
        self.ipcw_clip_max = ipcw_clip_max
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: pd.DataFrame) -> "LightGBMIPCWEstimator":
        matrix = self.prepare_matrix(X, fit_columns=True)
        times, events = self.unpack_survival(y)
        target_hazard = self.compute_nelson_aalen_hazard(times, events)
        sample_weights = self.compute_ipcw_censor_weights(times, events, float(self.ipcw_clip_max))
        self.model_ = lgb.LGBMRegressor(
            objective="regression", n_estimators=int(self.n_estimators),
            learning_rate=float(self.learning_rate), num_leaves=int(self.num_leaves),
            max_depth=int(self.max_depth), min_child_samples=int(self.min_child_samples),
            subsample=float(self.subsample), subsample_freq=1,
            colsample_bytree=float(self.colsample_bytree), reg_lambda=float(self.reg_lambda),
            reg_alpha=float(self.reg_alpha), random_state=self.random_state, n_jobs=1, verbosity=-1,
        ).fit(matrix, target_hazard, sample_weight=sample_weights)
        self.sign_ = self.orient_risk_sign(y, self.model_.predict(matrix))
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        return self.to_risk_series(self.model_.predict(self.prepare_matrix(X, fit_columns=False)), X.index, sign=self.sign_)


class LightGBMCoxEstimator(BaseGBMSurvivalEstimator):
    """LightGBM survival adapter with custom vectorized Breslow Cox partial-likelihood objective."""

    model_display_name = lightgbm_cox_name

    def __init__(
        self, n_estimators: int = 50, learning_rate: float = 0.05, num_leaves: int = 15,
        max_depth: int = 6, min_child_samples: int = 20, subsample: float = 0.8,
        colsample_bytree: float = 0.8, reg_lambda: float = 1.0, reg_alpha: float = 0.0,
        boosting_type: str = "gbdt", drop_rate: float = 0.1, skip_drop: float = 0.5, max_drop: int = 50,
        augment_copies: int = 0, augment_noise_std: float = 0.05,
        random_state: int = DEFAULT_RANDOM_STATE,
    ) -> None:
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
        self.augment_copies = augment_copies
        self.augment_noise_std = augment_noise_std
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: pd.DataFrame) -> "LightGBMCoxEstimator":
        matrix = self.prepare_matrix(X, fit_columns=True)
        signed_time = self.to_signed_time(y)
        matrix, signed_time = augment_survival_training_data(
            matrix, signed_time, n_copies=self.augment_copies, noise_std=self.augment_noise_std, random_state=self.random_state
        )
        common = dict(
            objective=self.cox_breslow_objective, n_estimators=int(self.n_estimators),
            learning_rate=float(self.learning_rate), num_leaves=int(self.num_leaves), max_depth=int(self.max_depth),
            min_child_samples=int(self.min_child_samples), subsample=float(self.subsample), subsample_freq=1,
            colsample_bytree=float(self.colsample_bytree), reg_lambda=float(self.reg_lambda),
            reg_alpha=float(self.reg_alpha), boosting_type=self.boosting_type, drop_rate=float(self.drop_rate),
            skip_drop=float(self.skip_drop), max_drop=int(self.max_drop),
            random_state=self.random_state, n_jobs=1, verbosity=-1,
        )
        try:
            self.model_ = lgb.LGBMRegressor(device_type="gpu", **common)
            self.model_.fit(matrix, signed_time)
        except Exception:
            self.model_ = lgb.LGBMRegressor(**common)
            self.model_.fit(matrix, signed_time)
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        return self.to_risk_series(self.model_.predict(self.prepare_matrix(X, fit_columns=False)), X.index)


class DeepLightGBMCoxEstimator(LightGBMCoxEstimator):
    """Child of LightGBMCoxEstimator using DART boosting and deeper trees."""

    model_display_name = deep_lightgbm_name

    def __init__(
        self, n_estimators: int = 250, learning_rate: float = 0.03, num_leaves: int = 127,
        max_depth: int = 10, min_child_samples: int = 10, subsample: float = 0.8,
        colsample_bytree: float = 0.8, reg_lambda: float = 1.0, reg_alpha: float = 0.0,
        boosting_type: str = "dart", drop_rate: float = 0.1, skip_drop: float = 0.5, max_drop: int = 50,
        augment_copies: int = 0, augment_noise_std: float = 0.05,
        random_state: int = DEFAULT_RANDOM_STATE,
    ) -> None:
        super().__init__(
            n_estimators, learning_rate, num_leaves, max_depth, min_child_samples, subsample,
            colsample_bytree, reg_lambda, reg_alpha, boosting_type, drop_rate, skip_drop, max_drop,
            augment_copies, augment_noise_std, random_state,
        )


class CatBoostCoxEstimator(BaseGBMSurvivalEstimator):
    """CatBoost survival adapter with native Cox loss or censor-adjusted log-time RMSE."""

    model_display_name = catboost_cox_name

    def __init__(
        self, loss_mode: str = "cox", iterations: int = 100, learning_rate: float = 0.05,
        depth: int = 5, l2_leaf_reg: float = 3.0, subsample: float = 0.8,
        censor_bonus_days: float = 180.0, augment_copies: int = 0, augment_noise_std: float = 0.05,
        random_state: int = DEFAULT_RANDOM_STATE,
    ) -> None:
        self.loss_mode = loss_mode
        self.iterations = iterations
        self.learning_rate = learning_rate
        self.depth = depth
        self.l2_leaf_reg = l2_leaf_reg
        self.subsample = subsample
        self.censor_bonus_days = censor_bonus_days
        self.augment_copies = augment_copies
        self.augment_noise_std = augment_noise_std
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: pd.DataFrame) -> "CatBoostCoxEstimator":
        matrix = self.prepare_matrix(X, fit_columns=True)
        times, events = self.unpack_survival(y)
        matrix, times, events = augment_survival_training_data(
            matrix, times, events, n_copies=self.augment_copies, noise_std=self.augment_noise_std, random_state=self.random_state
        )
        if self.loss_mode == "cox":
            label, loss_function = np.where(events == 1, times, -times), "Cox"
        else:
            label, loss_function = np.log1p(times + float(self.censor_bonus_days) * (1.0 - events)), "RMSE"
        common = dict(
            loss_function=loss_function, iterations=int(self.iterations), learning_rate=float(self.learning_rate),
            depth=int(self.depth), l2_leaf_reg=float(self.l2_leaf_reg), subsample=float(self.subsample),
            bootstrap_type="Bernoulli", allow_writing_files=False, verbose=False, random_seed=int(self.random_state),
        )
        try:
            self.model_ = CatBoostRegressor(task_type="GPU", devices="0", **common)
            self.model_.fit(matrix, label)
        except Exception:
            self.model_ = CatBoostRegressor(thread_count=-1, **common)
            self.model_.fit(matrix, label)
        self.sign_ = self.orient_risk_sign(y, self.model_.predict(matrix)) if self.loss_mode == "cox" else -1.0
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        return self.to_risk_series(self.model_.predict(self.prepare_matrix(X, fit_columns=False)), X.index, sign=self.sign_)


class ComponentwiseGBMEstimator(BaseGBMSurvivalEstimator):
    """sksurv ComponentwiseGradientBoostingSurvivalAnalysis adapter (sparse additive Cox boosting)."""

    model_display_name = componentwise_gbm_name

    def __init__(
        self, loss: str = "coxph", n_estimators: int = 200, learning_rate: float = 0.1,
        subsample: float = 0.8, dropout_rate: float = 0.0, random_state: int = DEFAULT_RANDOM_STATE,
    ) -> None:
        self.loss = loss
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.dropout_rate = dropout_rate
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: pd.DataFrame) -> "ComponentwiseGBMEstimator":
        matrix = self.prepare_matrix(X, fit_columns=True)
        self.model_ = ComponentwiseGradientBoostingSurvivalAnalysis(
            loss=self.loss, n_estimators=int(self.n_estimators), learning_rate=float(self.learning_rate),
            subsample=float(self.subsample), dropout_rate=float(self.dropout_rate), random_state=self.random_state,
        ).fit(matrix, self.to_sksurv_target(y))
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        return self.to_risk_series(self.model_.predict(self.prepare_matrix(X, fit_columns=False)), X.index)


def build_gbm_pipelines(random_state: int = DEFAULT_RANDOM_STATE, include_sksurv: bool = True) -> Dict[str, Pipeline]:
    """Composition root wiring SurvivalPreprocessor + GBM survival adapters."""
    pipelines: Dict[str, Pipeline] = {
        random_shuffle_name: Pipeline([("preprocessor", SurvivalPreprocessor()), ("model", RandomShuffleBaseline(random_state=random_state))]),
    }
    if XGBOOST_AVAILABLE:
        pipelines[xgboost_cox_name] = Pipeline([("preprocessor", SurvivalPreprocessor()), ("model", XGBoostCoxEstimator(random_state=random_state))])
        pipelines[xgboost_aft_name] = Pipeline([("preprocessor", SurvivalPreprocessor()), ("model", XGBoostAFTEstimator(random_state=random_state))])
    if LIGHTGBM_AVAILABLE:
        pipelines[lightgbm_cox_name] = Pipeline([("preprocessor", SurvivalPreprocessor()), ("model", LightGBMCoxEstimator(random_state=random_state))])
        pipelines[deep_lightgbm_name] = Pipeline([("preprocessor", SurvivalPreprocessor()), ("model", DeepLightGBMCoxEstimator(random_state=random_state))])
        pipelines[lightgbm_ipcw_name] = Pipeline([("preprocessor", SurvivalPreprocessor()), ("model", LightGBMIPCWEstimator(random_state=random_state))])
    if CATBOOST_AVAILABLE:
        pipelines[catboost_cox_name] = Pipeline([("preprocessor", SurvivalPreprocessor()), ("model", CatBoostCoxEstimator(random_state=random_state))])
    if include_sksurv and SKSURV_AVAILABLE:
        pipelines[componentwise_gbm_name] = Pipeline([("preprocessor", SurvivalPreprocessor()), ("model", ComponentwiseGBMEstimator(random_state=random_state))])
    return pipelines
