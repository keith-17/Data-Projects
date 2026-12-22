"""Hexagonal baseline survival adapters built on BaseZeroFitBaseline and BaseLifelinesEstimator."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, WeibullAFTFitter
from scipy.optimize import minimize
from sklearn.base import BaseEstimator
from sklearn.pipeline import Pipeline

try:
    from src.config import (
        DEFAULT_RANDOM_STATE,
        EVENT_COL,
        TIME_COL,
        block_adverse_events_column,
        block_disease_column,
        block_physical_column,
        block_prior_column,
        block_weight_qol_column,
        cox_ridge_name,
        dayzero_static_name,
        default_dayzero_weight,
        default_five_block_scaled_columns,
        default_five_block_weights_dict,
        five_block_clinical_name,
        histgrad_clean_column,
        latest_ecog_name,
        n_meta_sites_column,
        n_therapies_column,
        penalised_coxph_name,
        random_shuffle_name,
        raw_ecog_column,
        scaled_feature_prefix,
        stage_bsl_column,
        weibull_aft_name,
    )
    from src.utils import SurvivalPreprocessor, rank_normalize_series
except ModuleNotFoundError:
    from config import (
        DEFAULT_RANDOM_STATE,
        EVENT_COL,
        TIME_COL,
        block_adverse_events_column,
        block_disease_column,
        block_physical_column,
        block_prior_column,
        block_weight_qol_column,
        cox_ridge_name,
        dayzero_static_name,
        default_dayzero_weight,
        default_five_block_scaled_columns,
        default_five_block_weights_dict,
        five_block_clinical_name,
        histgrad_clean_column,
        latest_ecog_name,
        n_meta_sites_column,
        n_therapies_column,
        penalised_coxph_name,
        random_shuffle_name,
        raw_ecog_column,
        scaled_feature_prefix,
        stage_bsl_column,
        weibull_aft_name,
    )
    from utils import SurvivalPreprocessor, rank_normalize_series


class BaseZeroFitBaseline(BaseEstimator):
    """Parent class for zero-fit handcrafted clinical baselines."""

    model_display_name: str = "Baseline"

    def fit(self, X: pd.DataFrame, y: Optional[pd.DataFrame] = None) -> "BaseZeroFitBaseline":
        self.is_fitted_ = True
        return self

    @staticmethod
    def weighted_average(frame: pd.DataFrame, weights: pd.Series, name: str) -> pd.Series:
        total_weight = max(1e-8, float(weights.sum()))
        return frame.mul(weights, axis="columns").sum(axis="columns").div(total_weight).rename(name)


class RandomShuffleBaseline(BaseZeroFitBaseline):
    """Zero-skill sanity baseline generating reproducible random risk scores (~0.50 C-index)."""

    model_display_name = random_shuffle_name

    def __init__(self, random_state: int = DEFAULT_RANDOM_STATE) -> None:
        self.random_state = random_state

    def predict(self, X: pd.DataFrame) -> pd.Series:
        generator = np.random.default_rng(self.random_state)
        return pd.Series(generator.random(len(X)), index=X.index, name=self.model_display_name)


class LatestEcogBaseline(BaseZeroFitBaseline):
    """Zero-fit floor: ranks patients strictly by latest Day 0-99 ECOG score."""

    model_display_name = latest_ecog_name

    def __init__(self, ecog_column: str = raw_ecog_column, missing_fill: float = 0.5) -> None:
        self.ecog_column = ecog_column
        self.missing_fill = missing_fill

    def predict(self, X: pd.DataFrame) -> pd.Series:
        return pd.to_numeric(X[self.ecog_column], errors="coerce").fillna(self.missing_fill).rename(self.model_display_name)


class DayZeroStaticBaseline(BaseZeroFitBaseline):
    """Zero-fit, no joins: weighted Day-Zero static clinical risk score."""

    model_display_name = dayzero_static_name

    def __init__(
        self,
        weight_metaloc: float = default_dayzero_weight,
        weight_stage: float = default_dayzero_weight,
        weight_histgrad: float = default_dayzero_weight,
        weight_therapy: float = default_dayzero_weight,
        meta_sites_col: str = n_meta_sites_column,
        stage_col: str = stage_bsl_column,
        histgrad_col: str = histgrad_clean_column,
        therapies_col: str = n_therapies_column,
    ) -> None:
        self.weight_metaloc = weight_metaloc
        self.weight_stage = weight_stage
        self.weight_histgrad = weight_histgrad
        self.weight_therapy = weight_therapy
        self.meta_sites_col = meta_sites_col
        self.stage_col = stage_col
        self.histgrad_col = histgrad_col
        self.therapies_col = therapies_col

    def predict(self, X: pd.DataFrame) -> pd.Series:
        ranked = pd.DataFrame(
            {
                self.meta_sites_col: rank_normalize_series(X[self.meta_sites_col], higher_is_worse=True),
                self.stage_col: rank_normalize_series(X[self.stage_col], higher_is_worse=True),
                self.histgrad_col: rank_normalize_series(X[self.histgrad_col], higher_is_worse=True),
                self.therapies_col: rank_normalize_series(X[self.therapies_col], higher_is_worse=True),
            },
            index=X.index,
        )
        weights = pd.Series(
            {self.meta_sites_col: self.weight_metaloc, self.stage_col: self.weight_stage, self.histgrad_col: self.weight_histgrad, self.therapies_col: self.weight_therapy},
            dtype=float,
        )
        return self.weighted_average(ranked, weights, self.model_display_name)


class FiveBlockClinicalBaseline(BaseZeroFitBaseline):
    """Zero-fit, 5 joins: domain-weighted 5-block clinical risk score."""

    model_display_name = five_block_clinical_name

    def __init__(
        self,
        weight_physical: float = default_five_block_weights_dict["weight_physical"],
        weight_disease: float = default_five_block_weights_dict["weight_disease"],
        weight_prior: float = default_five_block_weights_dict["weight_prior"],
        weight_weight_qol: float = default_five_block_weights_dict["weight_weight_qol"],
        weight_adverse_events: float = default_five_block_weights_dict["weight_adverse_events"],
        physical_col: str = block_physical_column,
        disease_col: str = block_disease_column,
        prior_col: str = block_prior_column,
        weight_qol_col: str = block_weight_qol_column,
        adverse_events_col: str = block_adverse_events_column,
    ) -> None:
        self.weight_physical = weight_physical
        self.weight_disease = weight_disease
        self.weight_prior = weight_prior
        self.weight_weight_qol = weight_weight_qol
        self.weight_adverse_events = weight_adverse_events
        self.physical_col = physical_col
        self.disease_col = disease_col
        self.prior_col = prior_col
        self.weight_qol_col = weight_qol_col
        self.adverse_events_col = adverse_events_col

    def predict(self, X: pd.DataFrame) -> pd.Series:
        weights = pd.Series(
            {
                self.physical_col: self.weight_physical,
                self.disease_col: self.weight_disease,
                self.prior_col: self.weight_prior,
                self.weight_qol_col: self.weight_weight_qol,
                self.adverse_events_col: self.weight_adverse_events,
            },
            dtype=float,
        )
        return self.weighted_average(X.loc[:, list(weights.index)], weights, self.model_display_name)


class BaseLifelinesEstimator(BaseEstimator):
    """Parent adapter for penalised lifelines survival models (CoxPH and Weibull AFT)."""

    model_display_name: str = "LifelinesSurvival"
    lifelines_cls: Any = None
    clip_positive_duration: bool = False

    def __init__(
        self,
        penalizer: float = 0.1,
        l1_ratio: float = 0.0,
        use_only_five_blocks: bool = True,
        feature_columns: Sequence[str] = default_five_block_scaled_columns,
        feature_prefix: str = scaled_feature_prefix,
        duration_col: str = TIME_COL,
        event_col: str = EVENT_COL,
    ) -> None:
        self.penalizer = penalizer
        self.l1_ratio = l1_ratio
        self.use_only_five_blocks = use_only_five_blocks
        self.feature_columns = feature_columns
        self.feature_prefix = feature_prefix
        self.duration_col = duration_col
        self.event_col = event_col

    def resolve_feature_columns(self, frame: pd.DataFrame) -> List[str]:
        if self.use_only_five_blocks:
            return [col for col in self.feature_columns if col in frame.columns]
        return [col for col in frame.columns if col.startswith(self.feature_prefix)]

    def fit(self, X: pd.DataFrame, y: pd.DataFrame) -> "BaseLifelinesEstimator":
        self.feature_cols_: List[str] = self.resolve_feature_columns(X)
        target_frame = y if isinstance(y, pd.DataFrame) else pd.DataFrame(y, index=X.index, columns=[self.duration_col, self.event_col])
        fit_frame = X.loc[:, self.feature_cols_].copy()
        durations = pd.to_numeric(target_frame[self.duration_col], errors="coerce")
        if self.clip_positive_duration:
            durations = durations.clip(lower=1e-3)
        fit_frame[self.duration_col] = durations.to_numpy(dtype=float)
        fit_frame[self.event_col] = pd.to_numeric(target_frame[self.event_col], errors="coerce").to_numpy(dtype=int)
        self.model_ = self.lifelines_cls(penalizer=self.penalizer, l1_ratio=self.l1_ratio)
        self.model_.fit(fit_frame, duration_col=self.duration_col, event_col=self.event_col)
        return self


class CoxPHSurvivalEstimator(BaseLifelinesEstimator):
    """Penalised semi-parametric lifelines.CoxPHFitter adapter."""

    model_display_name = penalised_coxph_name
    lifelines_cls = CoxPHFitter
    clip_positive_duration = False

    def predict(self, X: pd.DataFrame) -> pd.Series:
        return self.model_.predict_partial_hazard(X.loc[:, self.feature_cols_]).rename(self.model_display_name)


class WeibullAFTSurvivalEstimator(BaseLifelinesEstimator):
    """Penalised parametric lifelines.WeibullAFTFitter adapter returning -predict_median."""

    model_display_name = weibull_aft_name
    lifelines_cls = WeibullAFTFitter
    clip_positive_duration = True

    def predict(self, X: pd.DataFrame) -> pd.Series:
        median_time = self.model_.predict_median(X.loc[:, self.feature_cols_])
        filled_median = median_time.fillna(float(median_time.median()))
        return (-filled_median).rename(self.model_display_name)


class CoxRidgeEstimator(BaseEstimator):
    """Direct L2-penalised Breslow Cox partial-likelihood estimator solved via L-BFGS-B."""

    model_display_name = cox_ridge_name

    def __init__(
        self,
        l2_penalty: float = 0.5,
        max_iter: int = 500,
        feature_prefix: str = scaled_feature_prefix,
        duration_col: str = TIME_COL,
        event_col: str = EVENT_COL,
    ) -> None:
        self.l2_penalty = l2_penalty
        self.max_iter = max_iter
        self.feature_prefix = feature_prefix
        self.duration_col = duration_col
        self.event_col = event_col

    @staticmethod
    def breslow_ridge_objective(
        beta: np.ndarray,
        matrix: np.ndarray,
        times: np.ndarray,
        events: np.ndarray,
        l2_penalty: float,
    ) -> tuple[float, np.ndarray]:
        """Compute Breslow negative log partial likelihood + L2 penalty and its gradient."""
        eta = matrix @ beta
        shift = float(np.max(eta))
        weights = np.exp(eta - shift)
        risk_set = np.cumsum(weights)
        weighted_x = np.cumsum(weights[:, None] * matrix, axis=0)
        last_idx = np.searchsorted(-times, -times, side="right") - 1
        s0 = np.maximum(risk_set[last_idx], 1e-12)
        s1 = weighted_x[last_idx]
        ev_mask = events == 1
        n_events = max(int(ev_mask.sum()), 1)
        log_lik = float(np.sum(eta[ev_mask] - np.log(s0[ev_mask]) - shift))
        grad = matrix[ev_mask].sum(axis=0) - (s1[ev_mask] / s0[ev_mask, None]).sum(axis=0)
        loss = -log_lik / n_events + 0.5 * float(l2_penalty) * float(beta @ beta)
        grad_out = -grad / n_events + float(l2_penalty) * beta
        return loss, grad_out

    def fit(self, X: pd.DataFrame, y: pd.DataFrame) -> "CoxRidgeEstimator":
        self.feature_cols_: List[str] = [col for col in X.columns if col.startswith(self.feature_prefix)]
        matrix = X.loc[:, self.feature_cols_].to_numpy(dtype=float)
        times = np.clip(pd.to_numeric(y[self.duration_col], errors="coerce").to_numpy(dtype=float), 1e-3, None)
        events = pd.to_numeric(y[self.event_col], errors="coerce").fillna(0).to_numpy(dtype=int)
        order = np.argsort(-times, kind="mergesort")
        res = minimize(
            self.breslow_ridge_objective,
            np.zeros(matrix.shape[1], dtype=float),
            args=(matrix[order], times[order], events[order], float(self.l2_penalty)),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": int(self.max_iter)},
        )
        self.coef_ = res.x
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        risk = X.loc[:, self.feature_cols_].to_numpy(dtype=float) @ self.coef_
        return pd.Series(risk, index=X.index, name=self.model_display_name)


def build_baseline_pipelines(
    random_state: int = DEFAULT_RANDOM_STATE,
    five_block_columns: Sequence[str] = default_five_block_scaled_columns,
) -> Dict[str, Pipeline]:
    """Composition root wiring SurvivalPreprocessor + ordered baseline adapters."""
    return {
        random_shuffle_name: Pipeline([("preprocessor", SurvivalPreprocessor()), ("model", RandomShuffleBaseline(random_state=random_state))]),
        latest_ecog_name: Pipeline([("preprocessor", SurvivalPreprocessor()), ("model", LatestEcogBaseline())]),
        dayzero_static_name: Pipeline([("preprocessor", SurvivalPreprocessor()), ("model", DayZeroStaticBaseline())]),
        five_block_clinical_name: Pipeline([("preprocessor", SurvivalPreprocessor()), ("model", FiveBlockClinicalBaseline())]),
        penalised_coxph_name: Pipeline([("preprocessor", SurvivalPreprocessor()), ("model", CoxPHSurvivalEstimator(feature_columns=five_block_columns))]),
        weibull_aft_name: Pipeline([("preprocessor", SurvivalPreprocessor()), ("model", WeibullAFTSurvivalEstimator(feature_columns=five_block_columns))]),
        cox_ridge_name: Pipeline([("preprocessor", SurvivalPreprocessor()), ("model", CoxRidgeEstimator())]),
    }
