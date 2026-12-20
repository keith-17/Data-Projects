"""Baseline-only survival estimators (Random Shuffle + ordered clinical/statistical baselines)."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, WeibullAFTFitter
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


class RandomShuffleBaseline(BaseEstimator):
    """Zero-skill sanity baseline generating reproducible random risk scores (~0.50 C-index)."""

    def __init__(self, random_state: int = DEFAULT_RANDOM_STATE) -> None:
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Optional[pd.DataFrame] = None) -> "RandomShuffleBaseline":
        self.is_fitted_ = True
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        rng = np.random.default_rng(self.random_state)
        return pd.Series(rng.random(len(X)), index=X.index, name=random_shuffle_name)


class LatestEcogBaseline(BaseEstimator):
    """Zero-fit floor: ranks patients strictly by latest Day 0-99 ECOG score."""

    def __init__(
        self,
        ecog_column: str = raw_ecog_column,
        missing_fill: float = 0.5,
    ) -> None:
        self.ecog_column = ecog_column
        self.missing_fill = missing_fill

    def fit(self, X: pd.DataFrame, y: Optional[pd.DataFrame] = None) -> "LatestEcogBaseline":
        self.is_fitted_ = True
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        return pd.to_numeric(X[self.ecog_column], errors="coerce").fillna(self.missing_fill).rename(latest_ecog_name)


class DayZeroStaticBaseline(BaseEstimator):
    """Zero-fit, no joins: equal-weighted Day-Zero static clinical score."""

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

    def fit(self, X: pd.DataFrame, y: Optional[pd.DataFrame] = None) -> "DayZeroStaticBaseline":
        self.is_fitted_ = True
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        ranked_frame = pd.DataFrame(
            {
                self.meta_sites_col: rank_normalize_series(X[self.meta_sites_col], higher_is_worse=True),
                self.stage_col: rank_normalize_series(X[self.stage_col], higher_is_worse=True),
                self.histgrad_col: rank_normalize_series(X[self.histgrad_col], higher_is_worse=True),
                self.therapies_col: rank_normalize_series(X[self.therapies_col], higher_is_worse=True),
            },
            index=X.index,
        )
        weights = pd.Series(
            {
                self.meta_sites_col: self.weight_metaloc,
                self.stage_col: self.weight_stage,
                self.histgrad_col: self.weight_histgrad,
                self.therapies_col: self.weight_therapy,
            },
            dtype=float,
        )
        total_weight = max(1e-8, float(weights.sum()))
        return ranked_frame.mul(weights, axis="columns").sum(axis="columns").div(total_weight).rename(dayzero_static_name)


class FiveBlockClinicalBaseline(BaseEstimator):
    """Zero-fit, 5 joins: domain-weighted 5-block clinical risk score."""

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

    def fit(self, X: pd.DataFrame, y: Optional[pd.DataFrame] = None) -> "FiveBlockClinicalBaseline":
        self.is_fitted_ = True
        return self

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
        total_weight = max(1e-8, float(weights.sum()))
        block_frame = X.loc[:, list(weights.index)]
        return block_frame.mul(weights, axis="columns").sum(axis="columns").div(total_weight).rename(five_block_clinical_name)


class CoxPHSurvivalEstimator(BaseEstimator):
    """Penalised semi-parametric lifelines.CoxPHFitter wrapper."""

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

    def fit(self, X: pd.DataFrame, y: pd.DataFrame) -> "CoxPHSurvivalEstimator":
        if self.use_only_five_blocks:
            self.feature_cols_: List[str] = [col for col in self.feature_columns if col in X.columns]
        else:
            self.feature_cols_ = [col for col in X.columns if col.startswith(self.feature_prefix)]

        target_frame = y if isinstance(y, pd.DataFrame) else pd.DataFrame(y, index=X.index, columns=[self.duration_col, self.event_col])
        fit_frame = X.loc[:, self.feature_cols_].copy()
        fit_frame[self.duration_col] = pd.to_numeric(target_frame[self.duration_col], errors="coerce").to_numpy(dtype=float)
        fit_frame[self.event_col] = pd.to_numeric(target_frame[self.event_col], errors="coerce").to_numpy(dtype=int)

        self.model_ = CoxPHFitter(penalizer=self.penalizer, l1_ratio=self.l1_ratio)
        self.model_.fit(fit_frame, duration_col=self.duration_col, event_col=self.event_col)
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        return self.model_.predict_partial_hazard(X.loc[:, self.feature_cols_]).rename(penalised_coxph_name)


class WeibullAFTSurvivalEstimator(BaseEstimator):
    """Penalised parametric lifelines.WeibullAFTFitter returning -predict_median."""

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

    def fit(self, X: pd.DataFrame, y: pd.DataFrame) -> "WeibullAFTSurvivalEstimator":
        if self.use_only_five_blocks:
            self.feature_cols_: List[str] = [col for col in self.feature_columns if col in X.columns]
        else:
            self.feature_cols_ = [col for col in X.columns if col.startswith(self.feature_prefix)]

        target_frame = y if isinstance(y, pd.DataFrame) else pd.DataFrame(y, index=X.index, columns=[self.duration_col, self.event_col])
        fit_frame = X.loc[:, self.feature_cols_].copy()
        fit_frame[self.duration_col] = pd.to_numeric(target_frame[self.duration_col], errors="coerce").clip(lower=1e-3).to_numpy(dtype=float)
        fit_frame[self.event_col] = pd.to_numeric(target_frame[self.event_col], errors="coerce").to_numpy(dtype=int)

        self.model_ = WeibullAFTFitter(penalizer=self.penalizer, l1_ratio=self.l1_ratio)
        self.model_.fit(fit_frame, duration_col=self.duration_col, event_col=self.event_col)
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        median_time = self.model_.predict_median(X.loc[:, self.feature_cols_])
        filled_median = median_time.fillna(float(median_time.median()))
        return (-filled_median).rename(weibull_aft_name)


def build_baseline_pipelines(
    random_state: int = DEFAULT_RANDOM_STATE,
    five_block_columns: Sequence[str] = default_five_block_scaled_columns,
) -> Dict[str, Pipeline]:
    """Construct the ordered baseline sklearn Pipelines keyed by config baseline names."""
    return {
        random_shuffle_name: Pipeline(
            [("preprocessor", SurvivalPreprocessor()), ("model", RandomShuffleBaseline(random_state=random_state))]
        ),
        latest_ecog_name: Pipeline([("preprocessor", SurvivalPreprocessor()), ("model", LatestEcogBaseline())]),
        dayzero_static_name: Pipeline([("preprocessor", SurvivalPreprocessor()), ("model", DayZeroStaticBaseline())]),
        five_block_clinical_name: Pipeline(
            [("preprocessor", SurvivalPreprocessor()), ("model", FiveBlockClinicalBaseline())]
        ),
        penalised_coxph_name: Pipeline(
            [("preprocessor", SurvivalPreprocessor()), ("model", CoxPHSurvivalEstimator(feature_columns=five_block_columns))]
        ),
        weibull_aft_name: Pipeline(
            [("preprocessor", SurvivalPreprocessor()), ("model", WeibullAFTSurvivalEstimator(feature_columns=five_block_columns))]
        ),
    }
