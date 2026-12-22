"""Shared model-agnostic utilities: pandas-first feature pipeline, CV, search, and SWD visuals."""

from __future__ import annotations

from functools import partial
import os
import re
import signal as _signal
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from lifelines import NelsonAalenFitter
from lifelines.utils import concordance_index
from scipy import signal, stats
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.decomposition import TruncatedSVD
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.model_selection import (
    GridSearchCV,
    ParameterGrid,
    RepeatedStratifiedKFold,
    StratifiedShuffleSplit,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer, StandardScaler

try:
    from skopt import BayesSearchCV
    SKOPT_AVAILABLE = True
except ImportError:
    BayesSearchCV = None
    SKOPT_AVAILABLE = False

try:
    from src.config import (
        AEACNRIB_CATEGORIES,
        CLINICAL_COMPACT_CORE_COLUMNS,
        DEFAULT_BASELINE_END_DAY,
        DEFAULT_CLIP_SD,
        DEFAULT_COLLINEARITY_THRESHOLD,
        DEFAULT_CV_REPEATS,
        DEFAULT_CV_SPLITS,
        DEFAULT_EARLY_END_DAY,
        DEFAULT_HIGH_COMPLETENESS_QUANTILE,
        DEFAULT_HOLDOUT_SIZE,
        DEFAULT_LONGITUDINAL_STATS,
        DEFAULT_MIN_MOMENT_OBS,
        DEFAULT_MIN_NONZERO_PATIENTS,
        DEFAULT_MISSING_RANK_FILL,
        DEFAULT_RANDOM_STATE,
        DEFAULT_SPARSE_SVD_COMPONENTS,
        DEFAULT_SPIKE_MIN_OBS,
        DEFAULT_SPIKE_PROMINENCE_STD_MULT,
        DEFAULT_TARGET_ENC_SMOOTHING,
        DEFAULT_WINDOW_AGG_METHOD,
        LONGITUDINAL_SIGNAL_SPECS,
        RECENCY_DECAY_SCALES_YEARS,
        SUPPORTED_LONGITUDINAL_STATS,
        VALID_FEATURE_PROFILES,
        recency_decay_feature_columns,
        autocorr_cadence_feature_columns,
        cross_modal_coupling_feature_columns,
        dist_moment_feature_columns,
        recovery_feature_columns,
        spike_feature_columns,
        time_window_max_feature_columns,
        time_window_median_feature_columns,
        ETHNIC_UNKNOWN_SENTINEL,
        EVENT_COL,
        HIGH_RISK_QTC_CAT_THRESHOLD,
        HISTGRAD_UNKNOWN_SENTINEL,
        ID_COL,
        LANDMARK_DAY,
        PLAUSIBILITY_SPECS,
        PROTOCOL_COUNT_COLUMNS,
        SPARSE_STRUCTURAL_ZERO_PREFIXES,
        STUDYTYPE_COL,
        SURGERY_RESIDIS_SENTINELS,
        TFI_RECENT_CUTOFF_DAYS,
        TIME_COL,
        aeacnrib_column,
        agegroup_column,
        block_adverse_events_column,
        block_disease_column,
        block_physical_column,
        block_prior_column,
        block_weight_qol_column,
        clinical_flag_feature_columns,
        ctccount_column,
        diabp_column,
        ecg_day_column,
        ecg_feature_columns,
        ecg_hr_column,
        ecg_interval_feature_columns,
        ecg_risk_feature_columns,
        ecog_column,
        ecog_day_column,
        ethnic_column,
        height_column,
        histgrad_clean_column,
        histgrad_column,
        hrtrate_column,
        individual_baseline_clinical_columns,
        interaction_feature_columns,
        latest_ecog_name,
        metaloc_columns,
        n_meta_sites_column,
        n_therapies_column,
        organ_breadth_feature_columns,
        organ_breadth_prefixes,
        printerv_column,
        prior_detail_columns,
        prior_setting_code_map,
        prior_timing_feature_columns,
        ptmedbresp_column,
        ptmedendday_column,
        ptmedreas_column,
        ptmedset_column,
        ptmedstartday_column,
        qol_delta_feature_columns,
        qol_gap_feature_columns,
        qrsinterv_column,
        qs1_score_columns,
        qs2_score_columns,
        qs_day_column,
        qtcf_column,
        qtintercat_column,
        radiation_site_code_map,
        radioendday_column,
        radioloc_column,
        radioset_column,
        raw_ecog_column,
        recency_staleness_feature_columns,
        recstatus_columns,
        rrinterv_column,
        saecount_column,
        saesoc_prefix,
        scaled_feature_prefix,
        score1_column,
        score2_column,
        score3_column,
        score4_column,
        score5_column,
        stage_bsl_column,
        stage_bsl_raw_column,
        stage_init_column,
        stage_init_day_column,
        surgeryday_column,
        surgeryresidis_column,
        sysbp_column,
        target_encode_candidate_columns,
        therapy4_column,
        therapy_columns,
        time_window_feature_columns,
        trajectory_shape_feature_columns,
        visit_count_columns,
        vitals_derived_columns,
        volatility_slope_feature_columns,
        vs_day_column,
        weight_column,
    )
    from src.metrics import kaplan_meier, logrank_test_k_groups
except ModuleNotFoundError:
    from config import (
        AEACNRIB_CATEGORIES,
        CLINICAL_COMPACT_CORE_COLUMNS,
        DEFAULT_BASELINE_END_DAY,
        DEFAULT_CLIP_SD,
        DEFAULT_COLLINEARITY_THRESHOLD,
        DEFAULT_CV_REPEATS,
        DEFAULT_CV_SPLITS,
        DEFAULT_EARLY_END_DAY,
        DEFAULT_HIGH_COMPLETENESS_QUANTILE,
        DEFAULT_HOLDOUT_SIZE,
        DEFAULT_LONGITUDINAL_STATS,
        DEFAULT_MIN_MOMENT_OBS,
        DEFAULT_MIN_NONZERO_PATIENTS,
        DEFAULT_MISSING_RANK_FILL,
        DEFAULT_RANDOM_STATE,
        DEFAULT_SPARSE_SVD_COMPONENTS,
        DEFAULT_SPIKE_MIN_OBS,
        DEFAULT_SPIKE_PROMINENCE_STD_MULT,
        DEFAULT_TARGET_ENC_SMOOTHING,
        DEFAULT_WINDOW_AGG_METHOD,
        LONGITUDINAL_SIGNAL_SPECS,
        RECENCY_DECAY_SCALES_YEARS,
        SUPPORTED_LONGITUDINAL_STATS,
        VALID_FEATURE_PROFILES,
        recency_decay_feature_columns,
        autocorr_cadence_feature_columns,
        cross_modal_coupling_feature_columns,
        dist_moment_feature_columns,
        recovery_feature_columns,
        spike_feature_columns,
        time_window_max_feature_columns,
        time_window_median_feature_columns,
        ETHNIC_UNKNOWN_SENTINEL,
        EVENT_COL,
        HIGH_RISK_QTC_CAT_THRESHOLD,
        HISTGRAD_UNKNOWN_SENTINEL,
        ID_COL,
        LANDMARK_DAY,
        PLAUSIBILITY_SPECS,
        PROTOCOL_COUNT_COLUMNS,
        SPARSE_STRUCTURAL_ZERO_PREFIXES,
        STUDYTYPE_COL,
        SURGERY_RESIDIS_SENTINELS,
        TFI_RECENT_CUTOFF_DAYS,
        TIME_COL,
        aeacnrib_column,
        agegroup_column,
        block_adverse_events_column,
        block_disease_column,
        block_physical_column,
        block_prior_column,
        block_weight_qol_column,
        clinical_flag_feature_columns,
        ctccount_column,
        diabp_column,
        ecg_day_column,
        ecg_feature_columns,
        ecg_hr_column,
        ecg_interval_feature_columns,
        ecg_risk_feature_columns,
        ecog_column,
        ecog_day_column,
        ethnic_column,
        height_column,
        histgrad_clean_column,
        histgrad_column,
        hrtrate_column,
        individual_baseline_clinical_columns,
        interaction_feature_columns,
        latest_ecog_name,
        metaloc_columns,
        n_meta_sites_column,
        n_therapies_column,
        organ_breadth_feature_columns,
        organ_breadth_prefixes,
        printerv_column,
        prior_detail_columns,
        prior_setting_code_map,
        prior_timing_feature_columns,
        ptmedbresp_column,
        ptmedendday_column,
        ptmedreas_column,
        ptmedset_column,
        ptmedstartday_column,
        qol_delta_feature_columns,
        qol_gap_feature_columns,
        qrsinterv_column,
        qs1_score_columns,
        qs2_score_columns,
        qs_day_column,
        qtcf_column,
        qtintercat_column,
        radiation_site_code_map,
        radioendday_column,
        radioloc_column,
        radioset_column,
        raw_ecog_column,
        recency_staleness_feature_columns,
        recstatus_columns,
        rrinterv_column,
        saecount_column,
        saesoc_prefix,
        scaled_feature_prefix,
        score1_column,
        score2_column,
        score3_column,
        score4_column,
        score5_column,
        stage_bsl_column,
        stage_bsl_raw_column,
        stage_init_column,
        stage_init_day_column,
        surgeryday_column,
        surgeryresidis_column,
        sysbp_column,
        target_encode_candidate_columns,
        therapy4_column,
        therapy_columns,
        time_window_feature_columns,
        trajectory_shape_feature_columns,
        visit_count_columns,
        vitals_derived_columns,
        volatility_slope_feature_columns,
        vs_day_column,
        weight_column,
    )
    from metrics import kaplan_meier, logrank_test_k_groups


# ==============================================================================
# 1. Survival Target, Scorer & Rank Normalization (Pandas-First)
# ==============================================================================
def pack_survival_target(
    dataframe: pd.DataFrame,
    time_col: str = TIME_COL,
    event_col: str = EVENT_COL,
) -> pd.DataFrame:
    """Return a 2-column pandas DataFrame [time_col, event_col] for survival estimators."""
    target = dataframe.loc[:, [time_col, event_col]].copy()
    target[time_col] = pd.to_numeric(target[time_col], errors="coerce").astype(float)
    target[event_col] = pd.to_numeric(target[event_col], errors="coerce").astype(int)
    return target


def compute_lifelines_c_index(
    y_survival: pd.DataFrame | np.ndarray,
    risk_predictions: pd.Series | np.ndarray,
    time_col: str = TIME_COL,
    event_col: str = EVENT_COL,
) -> float:
    """Evaluate Harrell's C-index via lifelines using pandas alignment (higher risk => earlier event)."""
    target_frame = (
        y_survival.loc[:, [time_col, event_col]]
        if isinstance(y_survival, pd.DataFrame)
        else pd.DataFrame(y_survival, columns=[time_col, event_col])
    )
    eval_frame = target_frame.copy()
    eval_frame["risk"] = pd.to_numeric(pd.Series(risk_predictions, index=eval_frame.index), errors="coerce")
    eval_frame = eval_frame.replace([np.inf, -np.inf], np.nan).dropna()
    if len(eval_frame) < 2 or int(eval_frame[event_col].sum()) == 0:
        return np.nan
    return float(concordance_index(eval_frame[time_col], -eval_frame["risk"], eval_frame[event_col]))


def survival_concordance_scorer(estimator: BaseEstimator, features: pd.DataFrame, y_survival: pd.DataFrame) -> float:
    """Sklearn-compatible scorer returning lifelines Harrell's C-index."""
    return compute_lifelines_c_index(y_survival, estimator.predict(features))


def rank_normalize_series(
    values: pd.Series,
    group_series: Optional[pd.Series] = None,
    missing_fill: float = DEFAULT_MISSING_RANK_FILL,
    higher_is_worse: bool = True,
) -> pd.Series:
    """Rank-normalize values to (0, 1] where higher = higher risk, filling NaNs neutrally."""
    numeric = pd.to_numeric(values, errors="coerce")
    if group_series is not None:
        ranked = numeric.groupby(group_series).rank(pct=True, ascending=higher_is_worse)
    else:
        ranked = numeric.rank(pct=True, ascending=higher_is_worse)
    return ranked.fillna(missing_fill).astype(float)


# ==============================================================================
# 2. Stage-1 Stateless Clinical Feature Builder (Pandas-First, Short Helpers)
# ==============================================================================
def clip_frame_to_plausibility_bounds(
    dataframe: pd.DataFrame,
    bounds_map: Mapping[str, Tuple[float, float, str]],
) -> pd.DataFrame:
    """Vectorized pandas bounds check: null out readings outside configured physical ranges."""
    cleaned = dataframe.copy()
    present_cols = [col for col in bounds_map if col in cleaned.columns]
    if not present_cols:
        return cleaned
    numeric = cleaned.loc[:, present_cols].apply(pd.to_numeric, errors="coerce")
    lower_bounds = pd.Series({col: bounds_map[col][0] for col in present_cols})
    upper_bounds = pd.Series({col: bounds_map[col][1] for col in present_cols})
    in_range = numeric.ge(lower_bounds) & numeric.le(upper_bounds)
    cleaned.loc[:, present_cols] = numeric.where(in_range)
    return cleaned


def clean_patient_spine(base_frame: pd.DataFrame) -> pd.DataFrame:
    """Clean sentinel codes (HISTGRAD=99, ETHNIC=97) and fill structural zeros on sparse blocks."""
    cleaned = base_frame.copy()
    if histgrad_column in cleaned.columns:
        cleaned[histgrad_column] = pd.to_numeric(cleaned[histgrad_column], errors="coerce").replace(
            HISTGRAD_UNKNOWN_SENTINEL, np.nan
        )
    if ethnic_column in cleaned.columns:
        cleaned[ethnic_column] = pd.to_numeric(cleaned[ethnic_column], errors="coerce").replace(
            ETHNIC_UNKNOWN_SENTINEL, np.nan
        )
    sparse_cols = [col for col in cleaned.columns if col.startswith(SPARSE_STRUCTURAL_ZERO_PREFIXES)]
    if sparse_cols:
        cleaned.loc[:, sparse_cols] = cleaned.loc[:, sparse_cols].fillna(0.0)
    return cleaned


def deduplicate_same_day_readings(
    dataframe: pd.DataFrame,
    id_col: str,
    day_col: str,
    value_columns: Sequence[str],
    max_columns: Sequence[str] = (),
    landmark_day: int = LANDMARK_DAY,
) -> pd.DataFrame:
    """Filter to day <= landmark and collapse same-day duplicate readings (mean default, max for specified cols)."""
    present_values = [col for col in value_columns if col in dataframe.columns]
    filtered = dataframe.copy()
    filtered[day_col] = pd.to_numeric(filtered[day_col], errors="coerce")
    filtered = filtered.loc[filtered[day_col] <= landmark_day].copy()
    if not present_values:
        return filtered.drop_duplicates(subset=[id_col, day_col])
    filtered.loc[:, present_values] = filtered.loc[:, present_values].apply(pd.to_numeric, errors="coerce")
    max_set = frozenset(max_columns)
    agg_rules = {col: ("max" if col in max_set else "mean") for col in present_values}
    return filtered.groupby([id_col, day_col], as_index=False).agg(agg_rules)


def compute_time_window_features(
    dataframe: pd.DataFrame,
    id_col: str,
    day_col: str,
    value_columns: Sequence[str],
    baseline_end_day: int = DEFAULT_BASELINE_END_DAY,
    early_end_day: int = DEFAULT_EARLY_END_DAY,
    landmark_day: int = LANDMARK_DAY,
) -> pd.DataFrame:
    """Compute matched Baseline/Early/Late window mean, median, max, and (late - baseline) deltas."""
    present_values = [col for col in value_columns if col in dataframe.columns]
    if not present_values:
        return pd.DataFrame(columns=[id_col])
    day_series = pd.to_numeric(dataframe[day_col], errors="coerce")
    window_masks = {
        "win_base": day_series <= baseline_end_day,
        "win_early": (day_series > baseline_end_day) & (day_series <= early_end_day),
        "win_late": (day_series > early_end_day) & (day_series <= landmark_day),
    }
    frames: List[pd.DataFrame] = []
    for label, mask in window_masks.items():
        subset = dataframe.loc[mask, [id_col, *present_values]]
        grouped_obj = subset.groupby(id_col)[present_values]
        frames.append(grouped_obj.mean().add_suffix(f"_{label}"))
        frames.append(grouped_obj.median().add_suffix(f"_{label}_median"))
        frames.append(grouped_obj.max().add_suffix(f"_{label}_max"))
    combined = pd.concat(frames, axis=1)
    for col in present_values:
        combined[f"{col}_win_delta"] = combined[f"{col}_win_late"] - combined[f"{col}_win_base"]
        combined[f"{col}_win_delta_median"] = combined[f"{col}_win_late_median"] - combined[f"{col}_win_base_median"]
        combined[f"{col}_win_delta_max"] = combined[f"{col}_win_late_max"] - combined[f"{col}_win_base_max"]
    return combined.reset_index()


def compute_vectorized_slope_30d(
    dataframe: pd.DataFrame,
    id_col: str,
    day_col: str,
    value_col: str,
) -> pd.Series:
    """Compute per-patient OLS linear slope scaled to 30 days using vectorized pandas ops."""
    valid = dataframe.loc[:, [id_col, day_col, value_col]].copy()
    valid[day_col] = pd.to_numeric(valid[day_col], errors="coerce")
    valid[value_col] = pd.to_numeric(valid[value_col], errors="coerce")
    valid = valid.dropna(subset=[day_col, value_col])
    if valid.empty:
        return pd.Series(dtype=float, name=f"{value_col}_lin_slope_30d")
    day_centered = valid[day_col] - valid.groupby(id_col)[day_col].transform("mean")
    value_centered = valid[value_col] - valid.groupby(id_col)[value_col].transform("mean")
    covariance = (day_centered * value_centered).groupby(valid[id_col]).sum()
    variance = (day_centered * day_centered).groupby(valid[id_col]).sum().replace(0.0, np.nan)
    return (30.0 * covariance / variance).rename(f"{value_col}_lin_slope_30d")


def compute_volatility_and_slope_features(
    dataframe: pd.DataFrame,
    id_col: str,
    day_col: str,
    value_columns: Sequence[str],
) -> pd.DataFrame:
    """Compute per-patient range (max - min), std, and 30-day OLS linear slope."""
    present_values = [col for col in value_columns if col in dataframe.columns]
    if not present_values:
        return pd.DataFrame(columns=[id_col])
    grouped = dataframe.groupby(id_col)[present_values]
    ranges = grouped.max().sub(grouped.min()).add_suffix("_range")
    stds = grouped.std().add_suffix("_std")
    slopes = [compute_vectorized_slope_30d(dataframe, id_col, day_col, col) for col in present_values]
    return pd.concat([ranges, stds, *slopes], axis=1).reset_index()


def compute_organ_breadth_features(
    cleaned_spine: pd.DataFrame,
    prefixes: Sequence[str] = organ_breadth_prefixes,
) -> pd.DataFrame:
    """Count distinct positive (>0) indicator columns per MedDRA/ATC prefix."""
    breadth_data: Dict[str, pd.Series] = {}
    for prefix in prefixes:
        matching_cols = [col for col in cleaned_spine.columns if col.startswith(prefix)]
        if matching_cols:
            numeric = cleaned_spine.loc[:, matching_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
            breadth_data[f"{prefix}breadth"] = numeric.gt(0.0).sum(axis=1).astype(float)
        else:
            breadth_data[f"{prefix}breadth"] = pd.Series(0.0, index=cleaned_spine.index, dtype=float)
    return pd.DataFrame(breadth_data, index=cleaned_spine.index)


def compute_single_trajectory_shape(
    dataframe: pd.DataFrame,
    id_col: str,
    day_col: str,
    value_col: str,
    higher_is_worse: bool,
) -> pd.DataFrame:
    """Compute span-normalized trapezoidal AUC, max step, trend consistency, and worst-value day."""
    valid = dataframe.loc[:, [id_col, day_col, value_col]].copy()
    valid[day_col] = pd.to_numeric(valid[day_col], errors="coerce")
    valid[value_col] = pd.to_numeric(valid[value_col], errors="coerce")
    valid = valid.dropna(subset=[day_col, value_col]).sort_values([id_col, day_col])
    empty_cols = [
        f"{value_col}_auc_norm", f"{value_col}_max_abs_step",
        f"{value_col}_trend_consistency", f"{value_col}_worst_day",
    ]
    if valid.empty:
        return pd.DataFrame(columns=[id_col, *empty_cols])

    grouped = valid.groupby(id_col)
    prev_day = grouped[day_col].shift(1)
    prev_val = grouped[value_col].shift(1)
    day_delta = valid[day_col] - prev_day
    val_delta = valid[value_col] - prev_val
    trap_area = 0.5 * (valid[value_col] + prev_val) * day_delta
    span = (grouped[day_col].max() - grouped[day_col].min()).replace(0.0, np.nan)
    auc_norm = trap_area.groupby(valid[id_col]).sum(min_count=1) / span
    max_abs_step = val_delta.abs().groupby(valid[id_col]).max()

    overall_sign = np.sign(grouped[value_col].last() - grouped[value_col].first()).replace(0.0, np.nan)
    mapped_sign = valid[id_col].map(overall_sign)
    step_matches = (np.sign(val_delta) == mapped_sign).where(val_delta.notna() & mapped_sign.notna())
    trend_consistency = step_matches.astype(float).groupby(valid[id_col]).mean()

    worst_idx = grouped[value_col].idxmax() if higher_is_worse else grouped[value_col].idxmin()
    worst_day = valid.loc[worst_idx].set_index(id_col)[day_col]

    return pd.DataFrame(
        {
            f"{value_col}_auc_norm": auc_norm,
            f"{value_col}_max_abs_step": max_abs_step,
            f"{value_col}_trend_consistency": trend_consistency,
            f"{value_col}_worst_day": worst_day,
        }
    ).reset_index()


def compute_single_dist_moments(
    dataframe: pd.DataFrame,
    id_col: str,
    value_col: str,
    min_obs: int = DEFAULT_MIN_MOMENT_OBS,
) -> pd.DataFrame:
    """Compute per-patient distribution skewness and excess kurtosis via scipy.stats."""
    work = dataframe.loc[:, [id_col, value_col]].copy()
    work[value_col] = pd.to_numeric(work[value_col], errors="coerce")
    work = work.dropna(subset=[value_col])
    if work.empty:
        return pd.DataFrame(columns=[id_col, f"{value_col}_dist_skew", f"{value_col}_dist_kurt"])

    skew_vals: Dict[Any, float] = {}
    kurt_vals: Dict[Any, float] = {}
    for patient_id, group in work.groupby(id_col, sort=False):
        arr = group[value_col].to_numpy(dtype=float)
        if len(arr) >= min_obs and np.nanstd(arr) > 1e-8:
            skew_vals[patient_id] = float(stats.skew(arr, bias=False))
            kurt_vals[patient_id] = float(stats.kurtosis(arr, bias=False))
        else:
            skew_vals[patient_id] = np.nan
            kurt_vals[patient_id] = np.nan

    return pd.DataFrame(
        {
            id_col: list(skew_vals.keys()),
            f"{value_col}_dist_skew": list(skew_vals.values()),
            f"{value_col}_dist_kurt": list(kurt_vals.values()),
        }
    )


def compute_single_spike_excursions(
    dataframe: pd.DataFrame,
    id_col: str,
    day_col: str,
    value_col: str,
    min_obs: int = DEFAULT_SPIKE_MIN_OBS,
    prominence_std_mult: float = DEFAULT_SPIKE_PROMINENCE_STD_MULT,
) -> pd.DataFrame:
    """Detect prominent adverse excursions via scipy.signal.find_peaks on sorted trajectories."""
    work = dataframe.loc[:, [id_col, day_col, value_col]].copy()
    work[day_col] = pd.to_numeric(work[day_col], errors="coerce")
    work[value_col] = pd.to_numeric(work[value_col], errors="coerce")
    work = work.dropna(subset=[day_col, value_col]).sort_values([id_col, day_col])
    if work.empty:
        return pd.DataFrame(columns=[id_col, f"{value_col}_spike_count", f"{value_col}_spike_max_prom"])

    higher_is_worse = value_col in {ecog_column, qtcf_column, hrtrate_column}
    spike_counts: Dict[Any, float] = {}
    spike_max_proms: Dict[Any, float] = {}
    for patient_id, group in work.groupby(id_col, sort=False):
        arr = group[value_col].to_numpy(dtype=float)
        oriented = arr if higher_is_worse else -arr
        spread = float(np.nanstd(oriented)) if len(oriented) >= min_obs else 0.0
        if len(oriented) < min_obs or spread <= 1e-8:
            spike_counts[patient_id] = 0.0 if len(oriented) >= 1 else np.nan
            spike_max_proms[patient_id] = 0.0 if len(oriented) >= 1 else np.nan
            continue
        prom_threshold = max(1e-8, prominence_std_mult * spread)
        peaks, props = signal.find_peaks(oriented, prominence=prom_threshold)
        spike_counts[patient_id] = float(len(peaks))
        spike_max_proms[patient_id] = float(np.max(props["prominences"])) if len(peaks) > 0 else 0.0

    return pd.DataFrame(
        {
            id_col: list(spike_counts.keys()),
            f"{value_col}_spike_count": list(spike_counts.values()),
            f"{value_col}_spike_max_prom": list(spike_max_proms.values()),
        }
    )


def compute_single_recovery_and_autocorr(
    dataframe: pd.DataFrame,
    id_col: str,
    day_col: str,
    value_col: str,
    higher_is_worse: bool,
) -> pd.DataFrame:
    """Compute baseline-relative recovery fraction, time-to-worst, lag-1 autocorr, and IQR/range."""
    work = dataframe.loc[:, [id_col, day_col, value_col]].copy()
    work[day_col] = pd.to_numeric(work[day_col], errors="coerce")
    work[value_col] = pd.to_numeric(work[value_col], errors="coerce")
    work = work.dropna(subset=[day_col, value_col]).sort_values([id_col, day_col])
    out_cols = [
        id_col,
        f"{value_col}_recovery_frac",
        f"{value_col}_time_to_worst",
        f"{value_col}_lag1_autocorr",
        f"{value_col}_iqr_to_range",
    ]
    if work.empty:
        return pd.DataFrame(columns=out_cols)

    records: List[Dict[str, Any]] = []
    for patient_id, group in work.groupby(id_col, sort=False):
        vals = group[value_col].to_numpy(dtype=float)
        days = group[day_col].to_numpy(dtype=float)
        oriented = vals if higher_is_worse else -vals
        worst_idx = int(np.argmax(oriented))
        baseline_val, worst_val, latest_val = oriented[0], oriented[worst_idx], oriented[-1]
        denom = worst_val - baseline_val
        rec_frac = float(np.clip((worst_val - latest_val) / denom, -2.0, 2.0)) if denom > 1e-8 else np.nan
        time_to_worst = float(days[worst_idx] - days[0])
        lag1 = np.nan
        if len(vals) >= 4:
            left = vals[:-1] - float(np.mean(vals[:-1]))
            right = vals[1:] - float(np.mean(vals[1:]))
            denom_ac = float(np.sqrt(np.sum(left * left) * np.sum(right * right)))
            if denom_ac > 1e-8:
                lag1 = float(np.sum(left * right) / denom_ac)
        val_range = float(np.max(vals) - np.min(vals))
        iqr_ratio = (
            float((np.quantile(vals, 0.75) - np.quantile(vals, 0.25)) / val_range)
            if len(vals) >= 3 and val_range > 1e-8
            else np.nan
        )
        records.append(
            {
                id_col: patient_id,
                f"{value_col}_recovery_frac": rec_frac,
                f"{value_col}_time_to_worst": time_to_worst,
                f"{value_col}_lag1_autocorr": lag1,
                f"{value_col}_iqr_to_range": iqr_ratio,
            }
        )
    return pd.DataFrame(records, columns=out_cols)


def compute_cross_modal_coupling_features(
    supplementary_tables: Mapping[str, pd.DataFrame],
    patient_ids: pd.Series,
    id_col: str = ID_COL,
    landmark_day: int = LANDMARK_DAY,
) -> pd.DataFrame:
    """Compute within-patient VS correlations and conditional VS stats when ECOG >= 1."""
    vs_clean = deduplicate_same_day_readings(
        supplementary_tables["VS"], id_col, vs_day_column, [hrtrate_column, weight_column, sysbp_column], (), landmark_day
    )
    ecog_clean = deduplicate_same_day_readings(
        supplementary_tables["ECOG"], id_col, ecog_day_column, [ecog_column], [ecog_column], landmark_day
    )
    hr_wt_corr: Dict[Any, float] = {}
    hr_bp_corr: Dict[Any, float] = {}
    for patient_id, group in vs_clean.groupby(id_col, sort=False):
        pair_hw = group.loc[:, [hrtrate_column, weight_column]].dropna()
        if len(pair_hw) >= 3 and pair_hw[hrtrate_column].std() > 1e-8 and pair_hw[weight_column].std() > 1e-8:
            hr_wt_corr[patient_id] = float(pair_hw[hrtrate_column].corr(pair_hw[weight_column]))
        pair_hb = group.loc[:, [hrtrate_column, sysbp_column]].dropna()
        if len(pair_hb) >= 3 and pair_hb[hrtrate_column].std() > 1e-8 and pair_hb[sysbp_column].std() > 1e-8:
            hr_bp_corr[patient_id] = float(pair_hb[hrtrate_column].corr(pair_hb[sysbp_column]))

    vs_ecog = vs_clean.merge(
        ecog_clean.rename(columns={ecog_day_column: vs_day_column}),
        on=[id_col, vs_day_column],
        how="inner",
    )
    impaired = vs_ecog.loc[vs_ecog[ecog_column] >= 1.0]
    hr_cond = impaired.groupby(id_col)[hrtrate_column].mean() if not impaired.empty else pd.Series(dtype=float)
    wt_cond = impaired.groupby(id_col)[weight_column].mean() if not impaired.empty else pd.Series(dtype=float)

    return pd.DataFrame(
        {
            id_col: patient_ids.to_numpy(),
            "hr_weight_corr": pd.Series(hr_wt_corr).reindex(patient_ids).to_numpy(dtype=float),
            "hr_sysbp_corr": pd.Series(hr_bp_corr).reindex(patient_ids).to_numpy(dtype=float),
            "hr_when_ecog_ge1_mean": hr_cond.reindex(patient_ids).to_numpy(dtype=float),
            "weight_when_ecog_ge1_mean": wt_cond.reindex(patient_ids).to_numpy(dtype=float),
        }
    )


def compute_trajectory_shape_features(
    dataframe: pd.DataFrame,
    id_col: str,
    day_col: str,
    value_columns: Sequence[str],
    windows_frame: pd.DataFrame,
) -> pd.DataFrame:
    """Compute trajectory shape metrics, dist moments, spikes, recovery, autocorr, and window curvature."""
    present_values = [col for col in value_columns if col in dataframe.columns]
    if not present_values:
        return pd.DataFrame(columns=[id_col])
    higher_is_worse_set = frozenset({ecog_column, qtcf_column, hrtrate_column})
    merged = compute_single_trajectory_shape(dataframe, id_col, day_col, present_values[0], present_values[0] in higher_is_worse_set)
    for col in present_values[1:]:
        part = compute_single_trajectory_shape(dataframe, id_col, day_col, col, col in higher_is_worse_set)
        merged = merged.merge(part, on=id_col, how="outer")

    for col in present_values:
        moments = compute_single_dist_moments(dataframe, id_col, col)
        spikes = compute_single_spike_excursions(dataframe, id_col, day_col, col)
        rec_ac = compute_single_recovery_and_autocorr(dataframe, id_col, day_col, col, col in higher_is_worse_set)
        merged = merged.merge(moments, on=id_col, how="outer").merge(spikes, on=id_col, how="outer").merge(rec_ac, on=id_col, how="outer")

    curvature_data: Dict[str, pd.Series] = {}
    for col in present_values:
        base_col, early_col, late_col = f"{col}_win_base", f"{col}_win_early", f"{col}_win_late"
        if {base_col, early_col, late_col}.issubset(windows_frame.columns):
            curvature_data[f"{col}_win_curvature"] = (
                (windows_frame[late_col] - windows_frame[early_col])
                - (windows_frame[early_col] - windows_frame[base_col])
            )
    if curvature_data:
        curv_frame = pd.DataFrame(curvature_data, index=windows_frame.index)
        curv_frame[id_col] = windows_frame[id_col]
        merged = merged.merge(curv_frame, on=id_col, how="outer")
    return merged


def compute_prior_timing_features(
    supplementary_tables: Mapping[str, pd.DataFrame],
    patient_ids: pd.Series,
    id_col: str = ID_COL,
    landmark_day: int = LANDMARK_DAY,
) -> pd.DataFrame:
    """Compute prior-therapy progression stop flags, duration, TFI recency, best response, and surgery residual."""
    prior_med = supplementary_tables["PriorMED"].drop_duplicates().copy()
    prior_sur = supplementary_tables["PriorSUR"].drop_duplicates().copy()
    start_day = pd.to_numeric(prior_med[ptmedstartday_column], errors="coerce")
    end_day = pd.to_numeric(prior_med[ptmedendday_column], errors="coerce")
    duration = (end_day - start_day).clip(lower=0.0)
    prog_stop = pd.to_numeric(prior_med[ptmedreas_column], errors="coerce").eq(1.0).astype(float)
    bresp = pd.to_numeric(prior_med[ptmedbresp_column], errors="coerce")

    med_ids = prior_med[id_col]
    prog_count = prog_stop.groupby(med_ids).sum().reindex(patient_ids).fillna(0.0)
    last_med_end = end_day.groupby(med_ids).max().reindex(patient_ids)
    tfi_raw = -last_med_end
    has_prior_med = patient_ids.isin(set(med_ids)).to_numpy(dtype=bool)

    residis = pd.to_numeric(prior_sur[surgeryresidis_column], errors="coerce").replace(
        list(SURGERY_RESIDIS_SENTINELS), np.nan
    )
    sur_ids = prior_sur[id_col]
    sur_residis_max = residis.groupby(sur_ids).max().reindex(patient_ids)
    last_sur_day = pd.to_numeric(prior_sur[surgeryday_column], errors="coerce").groupby(sur_ids).max().reindex(patient_ids)

    return pd.DataFrame(
        {
            id_col: patient_ids.to_numpy(),
            "stopped_for_progression_flag": prog_count.gt(0.0).astype(float).to_numpy(),
            "stopped_for_progression_count": prog_count.to_numpy(),
            "prior_med_dur_min": duration.groupby(med_ids).min().reindex(patient_ids).to_numpy(),
            "prior_med_dur_max": duration.groupby(med_ids).max().reindex(patient_ids).to_numpy(),
            "prior_med_dur_mean": duration.groupby(med_ids).mean().reindex(patient_ids).to_numpy(),
            "days_since_last_prior_med": (landmark_day - last_med_end).to_numpy(),
            "log_tfi_last_prior_med": np.log1p(tfi_raw.clip(lower=0.0)).to_numpy(),
            "tfi_le_365_flag": (tfi_raw.ge(0.0) & tfi_raw.le(TFI_RECENT_CUTOFF_DAYS)).astype(float).to_numpy(),
            "no_prior_med_flag": (~has_prior_med).astype(float),
            "prior_med_bresp_min": bresp.groupby(med_ids).min().reindex(patient_ids).to_numpy(),
            "prior_med_bresp_max": bresp.groupby(med_ids).max().reindex(patient_ids).to_numpy(),
            "prior_sur_residis_max": sur_residis_max.to_numpy(),
            "sur_residis_x_recency": (sur_residis_max * (-last_sur_day)).to_numpy(),
        }
    )


def compute_table_visit_timing(
    dataframe: pd.DataFrame,
    patient_ids: pd.Series,
    id_col: str,
    day_col: str,
    prefix: str,
    landmark_day: int,
    include_first: bool = False,
    include_gaps: bool = False,
) -> pd.DataFrame:
    """Compute per-table availability, recency since last visit, optional first day and inter-visit gaps."""
    days = dataframe.loc[:, [id_col, day_col]].copy()
    days[day_col] = pd.to_numeric(days[day_col], errors="coerce")
    days = days.dropna(subset=[day_col])
    days = days.loc[days[day_col] <= landmark_day].drop_duplicates([id_col, day_col]).sort_values([id_col, day_col])

    present_ids = set(days[id_col])
    last_day = days.groupby(id_col)[day_col].max().reindex(patient_ids)
    result: Dict[str, Any] = {
        f"has_{prefix}": patient_ids.isin(present_ids).astype(float).to_numpy(),
        f"days_since_last_{prefix}": (landmark_day - last_day).to_numpy(),
    }
    if include_first:
        result[f"first_{prefix}_day"] = days.groupby(id_col)[day_col].min().reindex(patient_ids).to_numpy()
    if include_gaps:
        gaps = days.groupby(id_col)[day_col].diff()
        result[f"{prefix}_gap_mean"] = gaps.groupby(days[id_col]).mean().reindex(patient_ids).to_numpy()
        result[f"{prefix}_gap_std"] = gaps.groupby(days[id_col]).std().reindex(patient_ids).to_numpy()
    return pd.DataFrame(result)


def compute_recency_staleness_features(
    supplementary_tables: Mapping[str, pd.DataFrame],
    patient_ids: pd.Series,
    id_col: str = ID_COL,
    landmark_day: int = LANDMARK_DAY,
) -> pd.DataFrame:
    """Combine recency, presence flags, first visit day, and inter-visit gap stats across 5 tables."""
    specs = (
        ("VS", vs_day_column, "vs", True, True),
        ("ECOG", ecog_day_column, "ecog", True, True),
        ("ECG", ecg_day_column, "ecg", False, False),
        ("QS1", qs_day_column, "qs1", False, True),
        ("QS2", qs_day_column, "qs2", False, False),
    )
    parts = [
        compute_table_visit_timing(
            supplementary_tables[table_name], patient_ids, id_col, day_col, prefix, landmark_day, inc_first, inc_gaps
        )
        for table_name, day_col, prefix, inc_first, inc_gaps in specs
    ]
    combined = pd.concat(parts, axis=1)
    has_cols = [f"has_{prefix}" for _, _, prefix, _, _ in specs]
    combined["n_supp_tables_present"] = combined.loc[:, has_cols].sum(axis=1)
    combined[id_col] = patient_ids.to_numpy()
    return combined


def compute_clinical_flags(master_frame: pd.DataFrame) -> pd.DataFrame:
    """Build fixed one-hot AEACNRIB flags, multi-organ metastasis, de-novo flag, and receptor x chemo."""
    aeacnrib_num = pd.to_numeric(master_frame[aeacnrib_column], errors="coerce")
    flag_data: Dict[str, pd.Series] = {
        f"aeacnrib_cat_{code}": aeacnrib_num.eq(code).astype(float) for code in AEACNRIB_CATEGORIES
    }
    flag_data["aeacnrib_cat_missing"] = aeacnrib_num.isna().astype(float)
    flag_data["meta_multi_organ"] = pd.to_numeric(master_frame[n_meta_sites_column], errors="coerce").ge(2).astype(float)
    stage_bsl = pd.to_numeric(master_frame[stage_bsl_raw_column], errors="coerce")
    stage_init = pd.to_numeric(master_frame[stage_init_column], errors="coerce")
    flag_data["de_novo_meta"] = stage_bsl.eq(stage_init).astype(float)
    flag_data["rec_x_chemo"] = (
        pd.to_numeric(master_frame["n_rec_pos"], errors="coerce")
        * pd.to_numeric(master_frame["is_chemo"], errors="coerce")
    )
    return pd.DataFrame(flag_data, index=master_frame.index)


def compute_clinical_interactions(master_frame: pd.DataFrame) -> pd.DataFrame:
    """Build simple interpretable clinical interaction features."""
    meta_sites = pd.to_numeric(master_frame[n_meta_sites_column], errors="coerce")
    ecog_latest = pd.to_numeric(master_frame["ecog_latest"], errors="coerce")
    weight_change = pd.to_numeric(master_frame["weight_pct_change"], errors="coerce")
    rib_action = pd.to_numeric(master_frame["has_rib_dose_action"], errors="coerce")
    is_chemo = pd.to_numeric(master_frame["is_chemo"], errors="coerce")
    return pd.DataFrame(
        {
            "meta_x_ecog": meta_sites * ecog_latest,
            "weight_change_x_ecog": weight_change * ecog_latest,
            "rib_action_x_chemo": rib_action * is_chemo,
        },
        index=master_frame.index,
    )


def engineer_patient_level_features(cleaned_spine: pd.DataFrame) -> pd.DataFrame:
    """Derive patient-level disease burden, receptor profile, regimen, organ breadth, and safety features."""
    receptors = cleaned_spine.loc[:, list(recstatus_columns)].apply(pd.to_numeric, errors="coerce").eq(1)
    saesoc_cols = [col for col in cleaned_spine.columns if col.startswith(saesoc_prefix)]
    no_saesoc_recorded = cleaned_spine.loc[:, saesoc_cols].sum(axis=1).eq(0) if saesoc_cols else True
    sae_positive = pd.to_numeric(cleaned_spine[saecount_column], errors="coerce").fillna(0.0).gt(0)

    core_features = pd.DataFrame(
        {
            n_meta_sites_column: cleaned_spine.loc[:, list(metaloc_columns)].fillna(0.0).sum(axis=1),
            "stage_jump": pd.to_numeric(cleaned_spine[stage_bsl_raw_column], errors="coerce")
            - pd.to_numeric(cleaned_spine[stage_init_column], errors="coerce"),
            "days_since_initial_dx": -pd.to_numeric(cleaned_spine[stage_init_day_column], errors="coerce"),
            "n_rec_pos": receptors.sum(axis=1).astype(float),
            "rec_combo_code": receptors.astype(int).dot([4, 2, 1]).astype(float),
            n_therapies_column: cleaned_spine.loc[:, list(therapy_columns)].fillna(0.0).sum(axis=1),
            "is_chemo": pd.to_numeric(cleaned_spine[therapy4_column], errors="coerce").fillna(0.0),
            "has_rib_dose_action": cleaned_spine[aeacnrib_column].notna().astype(float),
            "has_rare_sae": (sae_positive & no_saesoc_recorded).astype(float),
        },
        index=cleaned_spine.index,
    )
    breadth_features = compute_organ_breadth_features(cleaned_spine)
    return pd.concat([core_features, breadth_features], axis=1)


def aggregate_vitals_table(
    vitals_frame: pd.DataFrame,
    id_col: str = ID_COL,
    landmark_day: int = LANDMARK_DAY,
    clip_implausible: bool = True,
    baseline_end_day: int = DEFAULT_BASELINE_END_DAY,
    early_end_day: int = DEFAULT_EARLY_END_DAY,
) -> pd.DataFrame:
    """Aggregate deduplicated Day <= landmark vitals, matched windows, volatility, and slopes."""
    filtered = vitals_frame.loc[pd.to_numeric(vitals_frame[vs_day_column], errors="coerce") <= landmark_day].copy()
    filtered[vs_day_column] = pd.to_numeric(filtered[vs_day_column], errors="coerce")
    if clip_implausible:
        filtered = clip_frame_to_plausibility_bounds(filtered, PLAUSIBILITY_SPECS["VS"])
        filtered.loc[filtered[diabp_column] > filtered[sysbp_column], [sysbp_column, diabp_column]] = np.nan

    vital_cols = [weight_column, height_column, hrtrate_column, sysbp_column, diabp_column]
    deduped = deduplicate_same_day_readings(filtered, id_col, vs_day_column, vital_cols, landmark_day=landmark_day)
    agg_spec = {
        "weight_baseline": (weight_column, "first"),
        "weight_latest": (weight_column, "last"),
        "weight_first_day": (vs_day_column, "first"),
        "weight_last_day": (vs_day_column, "last"),
        "median_height": (height_column, "median"),
        "baseline_hr": (hrtrate_column, "first"),
        "latest_hr": (hrtrate_column, "last"),
        "sysbp_latest": (sysbp_column, "last"),
        "diabp_latest": (diabp_column, "last"),
        "n_vs_rows": (vs_day_column, "count"),
    }
    agg = deduped.sort_values([id_col, vs_day_column]).groupby(id_col).agg(**agg_spec)
    day_span = (agg["weight_last_day"] - agg["weight_first_day"]).replace(0.0, np.nan)
    base_agg = agg.assign(
        bmi=agg["weight_latest"] / ((agg["median_height"] / 100.0) ** 2),
        weight_pct_change=(agg["weight_latest"] - agg["weight_baseline"]) / agg["weight_baseline"],
        weight_slope_30d=30.0 * (agg["weight_latest"] - agg["weight_baseline"]) / day_span,
        hr_delta=agg["latest_hr"] - agg["baseline_hr"],
        pulse_pressure=agg["sysbp_latest"] - agg["diabp_latest"],
        map=agg["diabp_latest"] + (agg["sysbp_latest"] - agg["diabp_latest"]) / 3.0,
    ).reset_index()
    window_cols = [weight_column, hrtrate_column]
    windows = compute_time_window_features(deduped, id_col, vs_day_column, window_cols, baseline_end_day, early_end_day, landmark_day)
    volatility = compute_volatility_and_slope_features(deduped, id_col, vs_day_column, window_cols)
    shape = compute_trajectory_shape_features(deduped, id_col, vs_day_column, window_cols, windows)
    return base_agg.merge(windows, on=id_col, how="left").merge(volatility, on=id_col, how="left").merge(shape, on=id_col, how="left")


def aggregate_ecog_table(
    ecog_frame: pd.DataFrame,
    id_col: str = ID_COL,
    landmark_day: int = LANDMARK_DAY,
    baseline_end_day: int = DEFAULT_BASELINE_END_DAY,
    early_end_day: int = DEFAULT_EARLY_END_DAY,
) -> pd.DataFrame:
    """Aggregate deduplicated (max same-day) Day <= landmark ECOG summaries, windows, volatility, and slope."""
    deduped = deduplicate_same_day_readings(
        ecog_frame, id_col, ecog_day_column, [ecog_column], max_columns=(ecog_column,), landmark_day=landmark_day
    )
    agg_spec = {
        "ecog_baseline": (ecog_column, "first"),
        "ecog_latest": (ecog_column, "last"),
        "ecog_max": (ecog_column, "max"),
        "ecog_mean": (ecog_column, "mean"),
        "n_ecog_rows": (ecog_column, "count"),
    }
    agg = deduped.sort_values([id_col, ecog_day_column]).groupby(id_col).agg(**agg_spec)
    delta = agg["ecog_latest"] - agg["ecog_baseline"]
    base_agg = agg.assign(ecog_delta=delta, ecog_worsened=delta.gt(0).astype(float)).reset_index()
    windows = compute_time_window_features(deduped, id_col, ecog_day_column, [ecog_column], baseline_end_day, early_end_day, landmark_day)
    volatility = compute_volatility_and_slope_features(deduped, id_col, ecog_day_column, [ecog_column])
    shape = compute_trajectory_shape_features(deduped, id_col, ecog_day_column, [ecog_column], windows)
    return base_agg.merge(windows, on=id_col, how="left").merge(volatility, on=id_col, how="left").merge(shape, on=id_col, how="left")


def aggregate_ecg_table(
    ecg_frame: pd.DataFrame,
    id_col: str = ID_COL,
    landmark_day: int = LANDMARK_DAY,
    clip_implausible: bool = True,
    baseline_end_day: int = DEFAULT_BASELINE_END_DAY,
    early_end_day: int = DEFAULT_EARLY_END_DAY,
) -> pd.DataFrame:
    """Aggregate deduplicated (max QTCFTIME, mean HR) ECG summaries, windows, volatility, and slope."""
    filtered = ecg_frame.loc[pd.to_numeric(ecg_frame[ecg_day_column], errors="coerce") <= landmark_day].copy()
    if clip_implausible:
        filtered = clip_frame_to_plausibility_bounds(filtered, PLAUSIBILITY_SPECS["ECG"])
    deduped = deduplicate_same_day_readings(
        filtered,
        id_col,
        ecg_day_column,
        [qtcf_column, ecg_hr_column, qtintercat_column, qrsinterv_column, printerv_column, rrinterv_column],
        max_columns=(qtcf_column, qtintercat_column),
        landmark_day=landmark_day,
    ).sort_values([id_col, ecg_day_column])
    agg_spec = {
        "qtcf_max": (qtcf_column, "max"),
        "qtcf_mean": (qtcf_column, "mean"),
        "ecg_hr_mean": (ecg_hr_column, "mean"),
        "n_ecg_rows": (ecg_day_column, "count"),
        "qtintercat_max": (qtintercat_column, "max"),
        "qtintercat_latest": (qtintercat_column, "last"),
        "qrs_mean": (qrsinterv_column, "mean"),
        "pr_mean": (printerv_column, "mean"),
        "rr_mean": (rrinterv_column, "mean"),
    }
    base_agg = deduped.groupby(id_col).agg(**agg_spec).reset_index()
    base_agg["high_risk_qtc_flag"] = base_agg["qtintercat_max"].ge(HIGH_RISK_QTC_CAT_THRESHOLD).astype(float)
    windows = compute_time_window_features(deduped, id_col, ecg_day_column, [qtcf_column], baseline_end_day, early_end_day, landmark_day)
    volatility = compute_volatility_and_slope_features(deduped, id_col, ecg_day_column, [qtcf_column])
    shape = compute_trajectory_shape_features(deduped, id_col, ecg_day_column, [qtcf_column], windows)
    return base_agg.merge(windows, on=id_col, how="left").merge(volatility, on=id_col, how="left").merge(shape, on=id_col, how="left")


def aggregate_qol_tables(
    qs1_frame: pd.DataFrame,
    qs2_frame: pd.DataFrame,
    id_col: str = ID_COL,
    landmark_day: int = LANDMARK_DAY,
    baseline_end_day: int = DEFAULT_BASELINE_END_DAY,
    early_end_day: int = DEFAULT_EARLY_END_DAY,
) -> pd.DataFrame:
    """Vectorized deduplicated QS1/QS2 aggregation: latest, deltas, gaps, windows, volatility, and slopes."""
    qs1 = deduplicate_same_day_readings(
        qs1_frame, id_col, qs_day_column, qs1_score_columns, landmark_day=landmark_day
    ).sort_values([id_col, qs_day_column])
    qs2 = deduplicate_same_day_readings(
        qs2_frame, id_col, qs_day_column, qs2_score_columns, landmark_day=landmark_day
    ).sort_values([id_col, qs_day_column])

    first_scores = qs1.groupby(id_col)[list(qs1_score_columns)].first().join(
        qs2.groupby(id_col)[list(qs2_score_columns)].first(), how="outer"
    )
    last_scores = qs1.groupby(id_col)[list(qs1_score_columns)].last().join(
        qs2.groupby(id_col)[list(qs2_score_columns)].last(), how="outer"
    )
    deltas = last_scores.sub(first_scores).add_suffix("_delta")
    gaps = pd.DataFrame(
        {
            "qol_gap": last_scores[score3_column] - last_scores[score1_column],
            "br23_gap": last_scores[score4_column] - last_scores[score5_column],
        },
        index=last_scores.index,
    )
    base_agg = pd.concat([last_scores.add_suffix("_last"), deltas, gaps], axis=1).reset_index()
    qs1_win = compute_time_window_features(qs1, id_col, qs_day_column, qs1_score_columns, baseline_end_day, early_end_day, landmark_day)
    qs2_win = compute_time_window_features(qs2, id_col, qs_day_column, qs2_score_columns, baseline_end_day, early_end_day, landmark_day)
    qs1_vol = compute_volatility_and_slope_features(qs1, id_col, qs_day_column, qs1_score_columns)
    qs2_vol = compute_volatility_and_slope_features(qs2, id_col, qs_day_column, qs2_score_columns)
    qs1_shape = compute_trajectory_shape_features(qs1, id_col, qs_day_column, qs1_score_columns, qs1_win)
    qs2_shape = compute_trajectory_shape_features(qs2, id_col, qs_day_column, qs2_score_columns, qs2_win)
    return (
        base_agg.merge(qs1_win, on=id_col, how="left")
        .merge(qs2_win, on=id_col, how="left")
        .merge(qs1_vol, on=id_col, how="left")
        .merge(qs2_vol, on=id_col, how="left")
        .merge(qs1_shape, on=id_col, how="left")
        .merge(qs2_shape, on=id_col, how="left")
    )


def aggregate_prior_tables(
    supplementary_tables: Mapping[str, pd.DataFrame],
    patient_ids: pd.Series,
    id_col: str = ID_COL,
) -> pd.DataFrame:
    """Vectorized deduplicated prior-treatment counts, radiation site flags, setting flags, and recency."""
    prior_med = supplementary_tables["PriorMED"].drop_duplicates()
    prior_rad = supplementary_tables["PriorRAD"].drop_duplicates()
    prior_sur = supplementary_tables["PriorSUR"].drop_duplicates()

    counts = pd.DataFrame(
        {
            "n_prior_meds": prior_med[id_col].value_counts(),
            "n_prior_rad": prior_rad[id_col].value_counts(),
            "n_prior_sur": prior_sur[id_col].value_counts(),
        }
    ).reindex(patient_ids).fillna(0.0)
    counts["n_prior_any"] = counts.sum(axis=1)

    rad_sites = (
        pd.crosstab(prior_rad[id_col], pd.to_numeric(prior_rad[radioloc_column], errors="coerce"))
        .reindex(index=patient_ids, columns=list(radiation_site_code_map.keys()), fill_value=0)
        .gt(0)
        .astype(float)
        .rename(columns=radiation_site_code_map)
    )
    med_settings = pd.crosstab(prior_med[id_col], pd.to_numeric(prior_med[ptmedset_column], errors="coerce")).reindex(
        index=patient_ids, columns=list(prior_setting_code_map.keys()), fill_value=0
    )
    rad_settings = pd.crosstab(prior_rad[id_col], pd.to_numeric(prior_rad[radioset_column], errors="coerce")).reindex(
        index=patient_ids, columns=list(prior_setting_code_map.keys()), fill_value=0
    )
    settings = med_settings.add(rad_settings).gt(0).astype(float).rename(columns=prior_setting_code_map)

    last_rad_day = pd.to_numeric(prior_rad[radioendday_column], errors="coerce").groupby(prior_rad[id_col]).max()
    recency = (-last_rad_day).reindex(patient_ids).rename("days_since_last_rad")

    return pd.concat([counts, rad_sites, settings, recency], axis=1).reset_index().rename(columns={"index": id_col})


def compute_completeness_score(
    base_frame: pd.DataFrame,
    supplementary_tables: Mapping[str, pd.DataFrame],
    id_col: str = ID_COL,
) -> pd.Series:
    """Compute a [0, 1] completeness proxy combining core baseline and longitudinal table coverage."""
    core_cols = [agegroup_column, "MENOSTAT", stage_bsl_raw_column, "META", histgrad_column, aeacnrib_column]
    core_coverage = base_frame.loc[:, core_cols].notna().mean(axis=1)
    supp_coverage = pd.DataFrame(
        {name: base_frame[id_col].isin(set(frame[id_col])).astype(float) for name, frame in supplementary_tables.items()},
        index=base_frame.index,
    ).mean(axis=1)
    return (0.5 * core_coverage + 0.5 * supp_coverage).rename("completeness_score")


def parse_longitudinal_stat_spec(stat_spec: str | Sequence[str]) -> List[str]:
    """Parse pipe-delimited or sequence stat spec (e.g. 'skew|mean|max') into validated stat names."""
    raw_tokens = stat_spec.split("|") if isinstance(stat_spec, str) else list(stat_spec)
    parsed: List[str] = []
    for token in raw_tokens:
        cleaned = str(token).strip().lower()
        if cleaned and cleaned in SUPPORTED_LONGITUDINAL_STATS and cleaned not in parsed:
            parsed.append(cleaned)
    return parsed


def compute_group_rms(clean_frame: pd.DataFrame, id_col: str, val_col: str) -> pd.Series:
    """Compute root-mean-square per patient group without deprecated GroupBy.grouper."""
    squared = pd.DataFrame({id_col: clean_frame[id_col], val_col: clean_frame[val_col].pow(2)})
    return np.sqrt(squared.groupby(id_col)[val_col].mean())


def compute_group_iqr(grouped_values: pd.core.groupby.SeriesGroupBy) -> pd.Series:
    """Compute interquartile range (Q75 - Q25) per patient group."""
    return grouped_values.quantile(0.75) - grouped_values.quantile(0.25)


def compute_group_range(grouped_values: pd.core.groupby.SeriesGroupBy) -> pd.Series:
    """Compute peak-to-peak range (max - min) per patient group."""
    return grouped_values.max() - grouped_values.min()


def compute_group_skew(grouped_values: pd.core.groupby.SeriesGroupBy) -> pd.Series:
    """Compute sample skewness per patient group (requires >= 3 observations)."""
    return grouped_values.skew()


def compute_group_kurtosis(grouped_values: pd.core.groupby.SeriesGroupBy) -> pd.Series:
    """Compute Fisher excess kurtosis per patient group (requires >= 4 observations)."""
    return grouped_values.apply(pd.Series.kurt)


def compute_single_signal_stat(
    clean_frame: pd.DataFrame,
    grouped_values: pd.core.groupby.SeriesGroupBy,
    id_col: str,
    val_col: str,
    stat_name: str,
) -> pd.Series:
    """Dispatch a single named statistical summary over a patient-grouped longitudinal Series."""
    if stat_name == "mean":
        return grouped_values.mean()
    if stat_name == "std":
        return grouped_values.std()
    if stat_name == "min":
        return grouped_values.min()
    if stat_name == "max":
        return grouped_values.max()
    if stat_name == "skew":
        return compute_group_skew(grouped_values)
    if stat_name == "kurt":
        return compute_group_kurtosis(grouped_values)
    if stat_name == "iqr":
        return compute_group_iqr(grouped_values)
    if stat_name == "rms":
        return compute_group_rms(clean_frame, id_col, val_col)
    if stat_name == "range":
        return compute_group_range(grouped_values)
    raise ValueError(f"Unsupported longitudinal stat '{stat_name}'.")


def compute_longitudinal_signal_stats(
    supplementary_tables: Mapping[str, pd.DataFrame],
    patient_ids: pd.Series,
    stat_spec: str | Sequence[str] = DEFAULT_LONGITUDINAL_STATS,
    id_col: str = ID_COL,
    landmark_day: int = LANDMARK_DAY,
) -> pd.DataFrame:
    """Compute vibration-style configurable stats (e.g. 'skew|mean|max') across longitudinal tables."""
    stats_to_compute = parse_longitudinal_stat_spec(stat_spec)
    out = pd.DataFrame({id_col: patient_ids.to_numpy()}).set_index(id_col)
    if not stats_to_compute:
        return out.reset_index()
    stat_frames: List[pd.DataFrame] = []
    for table_name, day_col, value_cols in LONGITUDINAL_SIGNAL_SPECS:
        table = supplementary_tables.get(table_name)
        if table is None or table.empty or day_col not in table.columns:
            continue
        day_vals = pd.to_numeric(table[day_col], errors="coerce")
        valid_table = table.loc[day_vals.le(landmark_day) & day_vals.ge(-365)].copy()
        if valid_table.empty:
            continue
        for val_col in value_cols:
            if val_col not in valid_table.columns:
                continue
            numeric_series = pd.to_numeric(valid_table[val_col], errors="coerce")
            clean_frame = pd.DataFrame({id_col: valid_table[id_col], val_col: numeric_series}).dropna()
            if clean_frame.empty:
                continue
            grouped = clean_frame.groupby(id_col)[val_col]
            col_dict = {
                f"sig_{table_name.lower()}_{val_col.lower()}_{stat_name}": compute_single_signal_stat(
                    clean_frame, grouped, id_col, val_col, stat_name
                )
                for stat_name in stats_to_compute
            }
            stat_frames.append(pd.DataFrame(col_dict))
    if stat_frames:
        out = out.join(pd.concat(stat_frames, axis=1), how="left")
    return out.reset_index()


def compute_exponential_decay_score(
    day_series: pd.Series,
    patient_index: pd.Index,
    scale_years: float,
) -> pd.Series:
    """Map negative history days to exponential recency score exp(-years / scale_years) in [0, 1]."""
    years_ago = (-pd.to_numeric(day_series, errors="coerce")).clip(lower=0.0) / 365.25
    decayed = np.exp(-years_ago / float(scale_years))
    return decayed.reindex(patient_index).fillna(0.0)


def compute_exponential_recency_features(
    spine_frame: pd.DataFrame,
    supplementary_tables: Mapping[str, pd.DataFrame],
    id_col: str = ID_COL,
) -> pd.DataFrame:
    """Compute exponential recency decay (1y, 3y) and endocrine-resistance flags from prior history."""
    indexed = spine_frame.set_index(id_col)
    patient_index = indexed.index
    out = pd.DataFrame(index=patient_index)

    stage_init = pd.to_numeric(indexed.get(stage_init_column, pd.Series(np.nan, index=patient_index)), errors="coerce")
    dx_days = (-pd.to_numeric(indexed.get(stage_init_day_column, pd.Series(np.nan, index=patient_index)), errors="coerce")).clip(lower=0.0)
    out["is_denovo_stage4"] = (stage_init == 8).astype(float)
    out["log_dx_days"] = np.log1p(dx_days)
    out["recur_log_dx_days"] = np.where(stage_init == 8, 0.0, np.log1p(dx_days))

    prior_med = supplementary_tables.get("PriorMED", pd.DataFrame())
    prior_rad = supplementary_tables.get("PriorRAD", pd.DataFrame())
    prior_sur = supplementary_tables.get("PriorSUR", pd.DataFrame())

    med_end = pd.Series(dtype=float)
    med_start = pd.Series(dtype=float)
    if not prior_med.empty and id_col in prior_med.columns:
        med_end_col = pd.to_numeric(prior_med.get(ptmedendday_column), errors="coerce")
        med_start_col = pd.to_numeric(prior_med.get(ptmedstartday_column), errors="coerce")
        med_end = med_end_col.groupby(prior_med[id_col]).max().fillna(med_start_col.groupby(prior_med[id_col]).max())
        med_start = med_start_col.groupby(prior_med[id_col]).max()
        med_reas = pd.to_numeric(prior_med.get(ptmedreas_column), errors="coerce")
        med_set = pd.to_numeric(prior_med.get(ptmedset_column), errors="coerce")
        out["flag_prior_recent_or_ongoing"] = patient_index.isin(
            prior_med.loc[med_end_col.gt(-365.0) | med_end_col.isna(), id_col]
        ).astype(float)
        out["flag_prior_recent_6m"] = patient_index.isin(
            prior_med.loc[med_end_col.gt(-183.0) | med_end_col.isna(), id_col]
        ).astype(float)
        out["flag_prior_prog_1y"] = patient_index.isin(
            prior_med.loc[med_reas.eq(1) & med_end_col.gt(-365.0), id_col]
        ).astype(float)
        adv_flag = patient_index.isin(prior_med.loc[med_set.eq(3), id_col]).astype(float)
        out["flag_prior_adv_or_prog"] = np.maximum(adv_flag, out["flag_prior_prog_1y"].to_numpy(dtype=float))
    else:
        for flag_col in ("flag_prior_recent_or_ongoing", "flag_prior_recent_6m", "flag_prior_prog_1y", "flag_prior_adv_or_prog"):
            out[flag_col] = 0.0

    rad_end = (
        pd.to_numeric(prior_rad[radioendday_column], errors="coerce").groupby(prior_rad[id_col]).max()
        if (not prior_rad.empty and id_col in prior_rad.columns and radioendday_column in prior_rad.columns)
        else pd.Series(dtype=float)
    )
    sur_day = (
        pd.to_numeric(prior_sur[surgeryday_column], errors="coerce").groupby(prior_sur[id_col]).max()
        if (not prior_sur.empty and id_col in prior_sur.columns and surgeryday_column in prior_sur.columns)
        else pd.Series(dtype=float)
    )
    recur_dx_day = pd.to_numeric(indexed.get(stage_init_day_column, pd.Series(np.nan, index=patient_index)), errors="coerce").where(stage_init != 8)
    any_prior_day = pd.concat([med_end, rad_end, sur_day], axis=1).max(axis=1)

    for scale in RECENCY_DECAY_SCALES_YEARS:
        tag = f"{int(scale)}y"
        out[f"recency_med_end_{tag}"] = compute_exponential_decay_score(med_end, patient_index, scale)
        out[f"recency_med_start_{tag}"] = compute_exponential_decay_score(med_start, patient_index, scale)
        out[f"recency_rad_end_{tag}"] = compute_exponential_decay_score(rad_end, patient_index, scale)
        out[f"recency_sur_{tag}"] = compute_exponential_decay_score(sur_day, patient_index, scale)
        out[f"recency_dx_recur_{tag}"] = compute_exponential_decay_score(recur_dx_day, patient_index, scale)
        out[f"recency_any_prior_{tag}"] = compute_exponential_decay_score(any_prior_day, patient_index, scale)

    return out.reset_index()


class PatientFeatureBuilder(BaseEstimator, TransformerMixin):
    """Stateless transformer: cleans raw spine, aggregates 8 tables (day <= 99), and merges 1:1."""

    def __init__(
        self,
        supplementary_tables: Optional[Mapping[str, pd.DataFrame]] = None,
        id_col: str = ID_COL,
        landmark_day: int = LANDMARK_DAY,
        clip_implausible: bool = True,
        longitudinal_stats: str = DEFAULT_LONGITUDINAL_STATS,
    ) -> None:
        self.supplementary_tables = supplementary_tables
        self.id_col = id_col
        self.landmark_day = landmark_day
        self.clip_implausible = clip_implausible
        self.longitudinal_stats = longitudinal_stats

    def fit(self, X: pd.DataFrame, y: Optional[pd.DataFrame] = None) -> "PatientFeatureBuilder":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        cleaned = clean_patient_spine(X)
        master = pd.concat([cleaned, engineer_patient_level_features(cleaned)], axis=1)
        if self.supplementary_tables is None:
            return master

        aggregates = [
            aggregate_vitals_table(self.supplementary_tables["VS"], self.id_col, self.landmark_day, self.clip_implausible),
            aggregate_ecog_table(self.supplementary_tables["ECOG"], self.id_col, self.landmark_day),
            aggregate_ecg_table(self.supplementary_tables["ECG"], self.id_col, self.landmark_day, self.clip_implausible),
            aggregate_qol_tables(
                self.supplementary_tables["QS1"], self.supplementary_tables["QS2"], self.id_col, self.landmark_day
            ),
            aggregate_prior_tables(self.supplementary_tables, X[self.id_col], self.id_col),
            compute_prior_timing_features(self.supplementary_tables, X[self.id_col], self.id_col, self.landmark_day),
            compute_recency_staleness_features(self.supplementary_tables, X[self.id_col], self.id_col, self.landmark_day),
            compute_cross_modal_coupling_features(self.supplementary_tables, X[self.id_col], self.id_col, self.landmark_day),
            compute_exponential_recency_features(cleaned, self.supplementary_tables, self.id_col),
            compute_longitudinal_signal_stats(
                self.supplementary_tables, X[self.id_col], self.longitudinal_stats, self.id_col, self.landmark_day
            ),
        ]
        expected_rows = len(master)
        for agg_frame in aggregates:
            master = master.merge(agg_frame, on=self.id_col, how="left", validate="one_to_one")
        if len(master) != expected_rows or not master[self.id_col].is_unique:
            raise ValueError(f"1:1 merge invariant violated: expected {expected_rows} unique rows.")

        present_counts = [col for col in visit_count_columns if col in master.columns]
        if present_counts:
            master.loc[:, present_counts] = master.loc[:, present_counts].fillna(0.0)
        interactions = compute_clinical_interactions(master)
        clinical_flags = compute_clinical_flags(master)
        master = pd.concat([master, interactions, clinical_flags], axis=1)
        master["completeness_score"] = compute_completeness_score(X, self.supplementary_tables, id_col=self.id_col)
        return master


def select_non_collinear_columns(candidates: pd.DataFrame, threshold: float) -> List[str]:
    """Keep 1 column per Spearman-correlated cluster above threshold, preferring fewer NaNs."""
    if threshold >= 1.0 or candidates.shape[1] <= 1:
        return list(candidates.columns)
    corr_abs = candidates.corr(method="spearman").abs().fillna(0.0)
    missing_counts = candidates.isna().sum(axis=0)
    ordered_cols = list(missing_counts.sort_values(kind="mergesort").index)
    kept_cols: List[str] = []
    for candidate_col in ordered_cols:
        if not kept_cols:
            kept_cols.append(candidate_col)
            continue
        max_corr = float(corr_abs.loc[candidate_col, kept_cols].max())
        if max_corr <= threshold:
            kept_cols.append(candidate_col)
    return kept_cols


def fit_nelson_aalen_target_encoder(
    dataframe: pd.DataFrame,
    y_survival: pd.DataFrame,
    candidate_columns: Sequence[str],
    smoothing: float,
    time_col: str = TIME_COL,
    event_col: str = EVENT_COL,
) -> Dict[str, Tuple[Dict[Any, float], float]]:
    """Fit smoothed Nelson-Aalen cumulative-hazard encodings at median follow-up time per category."""
    times = pd.to_numeric(y_survival[time_col], errors="coerce").to_numpy(dtype=float)
    events = pd.to_numeric(y_survival[event_col], errors="coerce").to_numpy(dtype=int)
    eval_day = float(np.nanmedian(times))
    global_naf = NelsonAalenFitter().fit(times, event_observed=events)
    global_risk = float(global_naf.cumulative_hazard_at_times(eval_day).to_numpy()[0])

    encoders: Dict[str, Tuple[Dict[Any, float], float]] = {}
    for col in candidate_columns:
        if col not in dataframe.columns:
            continue
        series = dataframe[col]
        mapping: Dict[Any, float] = {}
        for category in series.dropna().unique():
            mask = (series == category).to_numpy(dtype=bool)
            n_cat = int(mask.sum())
            if n_cat < 2:
                mapping[category] = global_risk
                continue
            cat_naf = NelsonAalenFitter().fit(times[mask], event_observed=events[mask])
            cat_risk = float(cat_naf.cumulative_hazard_at_times(eval_day).to_numpy()[0])
            mapping[category] = (n_cat * cat_risk + smoothing * global_risk) / (n_cat + smoothing)
        encoders[col] = (mapping, global_risk)
    return encoders


def apply_nelson_aalen_target_encoder(
    dataframe: pd.DataFrame,
    encoders: Mapping[str, Tuple[Dict[Any, float], float]],
) -> pd.DataFrame:
    """Apply fitted Nelson-Aalen risk encoders to produce {col}_na_te columns."""
    encoded: Dict[str, pd.Series] = {}
    for col, (mapping, global_risk) in encoders.items():
        if col in dataframe.columns:
            encoded[f"{col}_na_te"] = dataframe[col].map(mapping).fillna(global_risk).astype(float)
    return pd.DataFrame(encoded, index=dataframe.index)


def build_imputer(impute_strategy: str) -> BaseEstimator:
    """Return a SimpleImputer or IterativeImputer based on configured strategy name."""
    if impute_strategy == "iterative":
        return IterativeImputer(random_state=DEFAULT_RANDOM_STATE, max_iter=5)
    return SimpleImputer(strategy=impute_strategy)


class SurvivalPreprocessor(BaseEstimator, TransformerMixin):
    """Stateful fold-safe preprocessor: domain blocks, pruning, SVD, NA-TE, collinearity, impute, clip, scale."""

    def __init__(
        self,
        ecog_agg: str = "latest",
        missing_rank_fill: float = DEFAULT_MISSING_RANK_FILL,
        rank_norm_counts_by_studytype: bool = True,
        include_vitals_derived: bool = True,
        include_qol_gaps: bool = True,
        include_qol_deltas: bool = True,
        include_ecg_features: bool = True,
        include_individual_clinical: bool = True,
        include_prior_detail: bool = True,
        include_visit_counts: bool = False,
        include_sparse_flags: bool = False,
        min_nonzero_patients: int = DEFAULT_MIN_NONZERO_PATIENTS,
        impute_strategy: str = "median",
        clip_sd: float = DEFAULT_CLIP_SD,
        scale_features: bool = True,
        studytype_col: str = STUDYTYPE_COL,
        include_time_windows: bool = True,
        include_volatility_slopes: bool = True,
        include_organ_breadth: bool = True,
        include_interactions: bool = True,
        use_sparse_svd: bool = False,
        sparse_svd_components: int = DEFAULT_SPARSE_SVD_COMPONENTS,
        use_survival_target_encoding: bool = False,
        target_enc_smoothing: float = DEFAULT_TARGET_ENC_SMOOTHING,
        use_quantile_transform: bool = False,
        collinearity_threshold: float = DEFAULT_COLLINEARITY_THRESHOLD,
        include_prior_timing: bool = True,
        include_ecg_risk: bool = True,
        include_ecg_intervals: bool = False,
        include_recency_staleness: bool = True,
        include_trajectory_shape: bool = True,
        include_clinical_flags: bool = True,
        include_dist_moments: bool = False,
        include_spike_features: bool = False,
        window_agg_method: str = DEFAULT_WINDOW_AGG_METHOD,
        include_cross_modal_coupling: bool = False,
        include_recovery_features: bool = False,
        include_autocorr_cadence: bool = False,
        include_recency_decay: bool = False,
        include_longitudinal_signal_stats: bool = False,
        longitudinal_stat_subset: str = DEFAULT_LONGITUDINAL_STATS,
        feature_profile: str = "full",
    ) -> None:
        self.ecog_agg = ecog_agg
        self.missing_rank_fill = missing_rank_fill
        self.rank_norm_counts_by_studytype = rank_norm_counts_by_studytype
        self.include_vitals_derived = include_vitals_derived
        self.include_qol_gaps = include_qol_gaps
        self.include_qol_deltas = include_qol_deltas
        self.include_ecg_features = include_ecg_features
        self.include_individual_clinical = include_individual_clinical
        self.include_prior_detail = include_prior_detail
        self.include_visit_counts = include_visit_counts
        self.include_sparse_flags = include_sparse_flags
        self.min_nonzero_patients = min_nonzero_patients
        self.impute_strategy = impute_strategy
        self.clip_sd = clip_sd
        self.scale_features = scale_features
        self.studytype_col = studytype_col
        self.include_time_windows = include_time_windows
        self.include_volatility_slopes = include_volatility_slopes
        self.include_organ_breadth = include_organ_breadth
        self.include_interactions = include_interactions
        self.use_sparse_svd = use_sparse_svd
        self.sparse_svd_components = sparse_svd_components
        self.use_survival_target_encoding = use_survival_target_encoding
        self.target_enc_smoothing = target_enc_smoothing
        self.use_quantile_transform = use_quantile_transform
        self.collinearity_threshold = collinearity_threshold
        self.include_prior_timing = include_prior_timing
        self.include_ecg_risk = include_ecg_risk
        self.include_ecg_intervals = include_ecg_intervals
        self.include_recency_staleness = include_recency_staleness
        self.include_trajectory_shape = include_trajectory_shape
        self.include_clinical_flags = include_clinical_flags
        self.include_dist_moments = include_dist_moments
        self.include_spike_features = include_spike_features
        self.window_agg_method = window_agg_method
        self.include_cross_modal_coupling = include_cross_modal_coupling
        self.include_recovery_features = include_recovery_features
        self.include_autocorr_cadence = include_autocorr_cadence
        self.include_recency_decay = include_recency_decay
        self.include_longitudinal_signal_stats = include_longitudinal_signal_stats
        self.longitudinal_stat_subset = longitudinal_stat_subset
        self.feature_profile = feature_profile

    def _get_study_groups(self, dataframe: pd.DataFrame) -> Optional[pd.Series]:
        if self.rank_norm_counts_by_studytype and self.studytype_col in dataframe.columns:
            return dataframe[self.studytype_col]
        return None

    def _compute_clinical_blocks(self, dataframe: pd.DataFrame) -> pd.DataFrame:
        """Build the 5 clinical blocks and Day-Zero static columns."""
        study_groups = self._get_study_groups(dataframe)
        ecog_col = f"ecog_{self.ecog_agg}" if f"ecog_{self.ecog_agg}" in dataframe.columns else "ecog_latest"
        raw_ecog = pd.to_numeric(dataframe[ecog_col], errors="coerce")
        meta_sites = pd.to_numeric(dataframe[n_meta_sites_column], errors="coerce")
        stage_bsl = pd.to_numeric(dataframe[stage_bsl_raw_column], errors="coerce")
        histgrad = pd.to_numeric(dataframe[histgrad_column], errors="coerce")

        return pd.DataFrame(
            {
                raw_ecog_column: raw_ecog,
                block_physical_column: rank_normalize_series(raw_ecog, study_groups, self.missing_rank_fill, True),
                n_meta_sites_column: meta_sites,
                stage_bsl_column: stage_bsl,
                histgrad_clean_column: histgrad,
                n_therapies_column: pd.to_numeric(dataframe[n_therapies_column], errors="coerce"),
                block_disease_column: pd.concat(
                    [
                        rank_normalize_series(meta_sites, study_groups, self.missing_rank_fill, True),
                        rank_normalize_series(stage_bsl, study_groups, self.missing_rank_fill, True),
                        rank_normalize_series(histgrad, study_groups, self.missing_rank_fill, True),
                    ],
                    axis=1,
                ).mean(axis=1),
                block_prior_column: rank_normalize_series(dataframe["n_prior_any"], study_groups, self.missing_rank_fill, True),
                block_weight_qol_column: pd.concat(
                    [
                        rank_normalize_series(dataframe["weight_pct_change"], study_groups, self.missing_rank_fill, False),
                        rank_normalize_series(dataframe[f"{score2_column}_last"], study_groups, self.missing_rank_fill, False),
                    ],
                    axis=1,
                ).mean(axis=1),
                block_adverse_events_column: pd.concat(
                    [
                        rank_normalize_series(dataframe[saecount_column], study_groups, self.missing_rank_fill, True),
                        rank_normalize_series(dataframe[ctccount_column], study_groups, self.missing_rank_fill, True),
                        rank_normalize_series(dataframe["qtcf_max"], study_groups, self.missing_rank_fill, True),
                    ],
                    axis=1,
                ).mean(axis=1),
            },
            index=dataframe.index,
        )

    def _assemble_candidate_matrix(self, dataframe: pd.DataFrame, blocks: pd.DataFrame) -> pd.DataFrame:
        """Select enabled feature groups in one vectorized pandas frame."""
        study_groups = self._get_study_groups(dataframe)
        block_cols = [
            block_physical_column,
            block_disease_column,
            block_prior_column,
            block_weight_qol_column,
            block_adverse_events_column,
            n_meta_sites_column,
        ]
        direct_cols: List[str] = [
            "stage_jump", "days_since_initial_dx", "n_rec_pos", "is_chemo",
            "has_rib_dose_action", "has_rare_sae", agegroup_column, "ecog_delta", "ecog_worsened",
        ]
        if self.window_agg_method == "median":
            selected_window_cols = time_window_median_feature_columns
        elif self.window_agg_method == "max":
            selected_window_cols = time_window_max_feature_columns
        else:
            selected_window_cols = time_window_feature_columns
        optional_groups = [
            (self.include_individual_clinical, individual_baseline_clinical_columns),
            (self.include_vitals_derived, vitals_derived_columns),
            (self.include_qol_gaps, qol_gap_feature_columns),
            (self.include_qol_deltas, qol_delta_feature_columns),
            (self.include_ecg_features, ecg_feature_columns),
            (self.include_prior_detail, prior_detail_columns),
            (self.include_visit_counts, visit_count_columns),
            (self.include_time_windows, selected_window_cols),
            (self.include_volatility_slopes, volatility_slope_feature_columns),
            (self.include_organ_breadth, organ_breadth_feature_columns),
            (self.include_interactions, interaction_feature_columns),
            (self.include_prior_timing, prior_timing_feature_columns),
            (self.include_ecg_risk, ecg_risk_feature_columns),
            (self.include_ecg_intervals, ecg_interval_feature_columns),
            (self.include_recency_staleness, recency_staleness_feature_columns),
            (self.include_trajectory_shape, trajectory_shape_feature_columns),
            (self.include_clinical_flags, clinical_flag_feature_columns),
            (self.include_dist_moments, dist_moment_feature_columns),
            (self.include_spike_features, spike_feature_columns),
            (self.include_cross_modal_coupling, cross_modal_coupling_feature_columns),
            (self.include_recovery_features, recovery_feature_columns),
            (self.include_autocorr_cadence, autocorr_cadence_feature_columns),
            (self.include_recency_decay, recency_decay_feature_columns),
        ]
        for enabled, group_cols in optional_groups:
            if enabled:
                direct_cols.extend(col for col in group_cols if col in dataframe.columns)
        if self.include_longitudinal_signal_stats:
            allowed_stats = tuple(f"_{s}" for s in parse_longitudinal_stat_spec(self.longitudinal_stat_subset))
            direct_cols.extend(
                col for col in dataframe.columns
                if col.startswith("sig_") and col.endswith(allowed_stats)
            )
        if self.include_sparse_flags:
            breadth_set = frozenset(organ_breadth_feature_columns)
            direct_cols.extend(
                col
                for col in dataframe.columns
                if col.startswith(SPARSE_STRUCTURAL_ZERO_PREFIXES) and col not in breadth_set
            )
        direct_cols = list(dict.fromkeys(direct_cols))

        direct_frame = dataframe.loc[:, [col for col in direct_cols if col in dataframe.columns]].apply(
            pd.to_numeric, errors="coerce"
        )
        protocol_cols = [col for col in PROTOCOL_COUNT_COLUMNS if col in dataframe.columns]
        protocol_frame = pd.DataFrame(
            {
                f"prot_{col}": (
                    rank_normalize_series(dataframe[col], study_groups, self.missing_rank_fill, True)
                    if self.rank_norm_counts_by_studytype
                    else pd.to_numeric(dataframe[col], errors="coerce")
                )
                for col in protocol_cols
            },
            index=dataframe.index,
        )
        assembled = pd.concat([blocks.loc[:, block_cols], direct_frame, protocol_frame], axis=1)
        return self.apply_feature_profile(assembled)

    def apply_feature_profile(self, assembled: pd.DataFrame) -> pd.DataFrame:
        """Filter assembled features by domain-shift profile ('full', 'nosched', 'clinical_compact')."""
        profile = str(self.feature_profile).lower()
        if profile not in VALID_FEATURE_PROFILES:
            raise ValueError(f"Unsupported feature_profile='{self.feature_profile}'; expected one of {VALID_FEATURE_PROFILES}.")
        if profile == "full":
            return assembled
        if profile == "nosched":
            drop_cols = set(visit_count_columns) | set(ecg_interval_feature_columns)
            keep_cols = [col for col in assembled.columns if col not in drop_cols and not col.startswith("prot_")]
            return assembled.loc[:, keep_cols]
        compact_set = frozenset(CLINICAL_COMPACT_CORE_COLUMNS)
        keep_cols = [col for col in assembled.columns if col in compact_set]
        return assembled.loc[:, keep_cols] if keep_cols else assembled

    def _fit_sparse_svd(self, dataframe: pd.DataFrame) -> None:
        self.svd_source_columns_: List[str] = []
        self.sparse_svd_: Optional[TruncatedSVD] = None
        if not self.use_sparse_svd:
            return
        breadth_set = frozenset(organ_breadth_feature_columns)
        sparse_cols = [
            col
            for col in dataframe.columns
            if col.startswith(SPARSE_STRUCTURAL_ZERO_PREFIXES) and col not in breadth_set
        ]
        if len(sparse_cols) < 2:
            return
        sparse_matrix = dataframe.loc[:, sparse_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
        n_components = min(self.sparse_svd_components, max(1, len(sparse_cols) - 1))
        self.svd_source_columns_ = sparse_cols
        self.sparse_svd_ = TruncatedSVD(n_components=n_components, random_state=DEFAULT_RANDOM_STATE).fit(sparse_matrix)

    def _transform_sparse_svd(self, dataframe: pd.DataFrame) -> pd.DataFrame:
        if self.sparse_svd_ is None or not self.svd_source_columns_:
            return pd.DataFrame(index=dataframe.index)
        sparse_matrix = dataframe.loc[:, self.svd_source_columns_].apply(pd.to_numeric, errors="coerce").fillna(0.0)
        components = self.sparse_svd_.transform(sparse_matrix)
        svd_cols = [f"svd_sparse_{idx}" for idx in range(components.shape[1])]
        return pd.DataFrame(components, index=dataframe.index, columns=svd_cols)

    def fit(self, X: pd.DataFrame, y: Optional[pd.DataFrame] = None) -> "SurvivalPreprocessor":
        """Prune near-constant/collinear columns, fit SVD, NA-TE, imputer, ±SD clippers, quantile & scaler."""
        blocks = self._compute_clinical_blocks(X)
        candidates = self._assemble_candidate_matrix(X, blocks)

        keep_mask = (candidates.nunique(dropna=True) > 1) & (
            candidates.fillna(0.0).ne(0.0).sum(axis=0) >= self.min_nonzero_patients
        )
        pruned_candidates = candidates.loc[:, candidates.columns[keep_mask]]
        self.kept_columns_ = select_non_collinear_columns(pruned_candidates, self.collinearity_threshold)

        self.imputer_ = build_imputer(self.impute_strategy)
        imputed = pd.DataFrame(
            self.imputer_.fit_transform(candidates.loc[:, self.kept_columns_]),
            columns=self.kept_columns_,
        )
        self.col_means_ = imputed.mean(axis=0)
        self.col_stds_ = imputed.std(axis=0).where(imputed.std(axis=0) > 1e-8, 1.0)
        clipped = imputed.clip(
            lower=self.col_means_ - self.clip_sd * self.col_stds_,
            upper=self.col_means_ + self.clip_sd * self.col_stds_,
            axis="columns",
        )
        n_quantiles = max(2, min(100, len(X)))
        self.quantile_transformer_ = (
            QuantileTransformer(output_distribution="normal", random_state=DEFAULT_RANDOM_STATE, n_quantiles=n_quantiles).fit(clipped)
            if self.use_quantile_transform
            else None
        )
        transformed = (
            pd.DataFrame(
                self.quantile_transformer_.transform(clipped),
                index=clipped.index,
                columns=self.kept_columns_,
            )
            if self.quantile_transformer_ is not None
            else clipped
        )
        self.scaler_ = StandardScaler().fit(transformed) if self.scale_features else None

        self._fit_sparse_svd(X)
        self.target_encoders_ = (
            fit_nelson_aalen_target_encoder(X, y, target_encode_candidate_columns, self.target_enc_smoothing)
            if self.use_survival_target_encoding and y is not None
            else {}
        )
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply fold-fitted pruning, imputation, ±SD clipping, quantile/scaling, SVD, and NA-TE."""
        blocks = self._compute_clinical_blocks(X)
        candidates = self._assemble_candidate_matrix(X, blocks)
        imputed = pd.DataFrame(
            self.imputer_.transform(candidates.loc[:, self.kept_columns_]),
            index=blocks.index,
            columns=self.kept_columns_,
        )
        clipped = imputed.clip(
            lower=self.col_means_ - self.clip_sd * self.col_stds_,
            upper=self.col_means_ + self.clip_sd * self.col_stds_,
            axis="columns",
        )
        if self.quantile_transformer_ is not None:
            clipped = pd.DataFrame(
                self.quantile_transformer_.transform(clipped),
                index=blocks.index,
                columns=self.kept_columns_,
            )
        scaled = self.scaler_.transform(clipped) if self.scaler_ is not None else clipped.to_numpy()
        scaled_frame = pd.DataFrame(
            scaled,
            index=blocks.index,
            columns=[f"{scaled_feature_prefix}{col}" for col in self.kept_columns_],
        )
        extra_frames = [blocks, scaled_frame]
        if self.sparse_svd_ is not None:
            extra_frames.append(self._transform_sparse_svd(X))
        if self.target_encoders_:
            extra_frames.append(apply_nelson_aalen_target_encoder(X, self.target_encoders_))
        return pd.concat(extra_frames, axis=1)


# ==============================================================================
# 3. Model-Agnostic CV Splitting, Search, Reference Bounds & Slice Evaluation
# ==============================================================================
def build_cv_splits(
    events: np.ndarray,
    cv_mode: str = "cv",
    n_splits: int = DEFAULT_CV_SPLITS,
    n_repeats: int = 1,
    holdout_size: float = DEFAULT_HOLDOUT_SIZE,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Build deterministic stratified train/val index splits for single-split or (repeated) K-fold CV."""
    event_flags = np.asarray(events, dtype=int)
    dummy_x = np.zeros((len(event_flags), 1))
    if cv_mode == "single_split" or n_splits == 1:
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=holdout_size, random_state=random_state)
    elif cv_mode == "cv":
        if n_splits < 2:
            raise ValueError("n_splits must be >= 2 when cv_mode == 'cv'.")
        splitter = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=random_state)
    else:
        raise ValueError(f"Unsupported cv_mode='{cv_mode}'. Use 'single_split' or 'cv'.")
    return list(splitter.split(dummy_x, event_flags))


def compute_reference_benchmarks(
    master_frame: pd.DataFrame,
    y_survival: pd.DataFrame,
    high_completeness_quantile: float = DEFAULT_HIGH_COMPLETENESS_QUANTILE,
    noisy_oracle_std: float = 0.65,
    random_state: int = DEFAULT_RANDOM_STATE,
    time_col: str = TIME_COL,
    event_col: str = EVENT_COL,
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    """Compute Oracle, Noisy Oracle, and Anti-Oracle reference bounds for survival ranking."""
    times = y_survival[time_col]
    events = y_survival[event_col]
    completeness = master_frame["completeness_score"]
    high_mask = completeness >= float(completeness.quantile(high_completeness_quantile))

    oracle_risk = (-times + pd.Series(np.where(events == 1, 0.25, -0.25), index=times.index)).to_numpy(dtype=float)
    oracle_scale = float(np.nanstd(oracle_risk)) or 1.0
    oracle_z = (oracle_risk - float(np.nanmean(oracle_risk))) / oracle_scale

    rng = np.random.default_rng(random_state)
    ref_map = {
        "Ref_Oracle": oracle_risk,
        "Ref_Noisy_Oracle": oracle_z + rng.normal(0.0, noisy_oracle_std, size=len(oracle_z)),
        "Ref_Anti_Oracle": -oracle_risk,
    }
    records = {
        ref_name: {
            "Overall_C": round(compute_lifelines_c_index(y_survival, risk_vec, time_col=time_col, event_col=event_col), 4),
            "High_Comp_C": round(compute_lifelines_c_index(y_survival.loc[high_mask], risk_vec[high_mask], time_col=time_col, event_col=event_col), 4),
            "Low_Comp_C": round(compute_lifelines_c_index(y_survival.loc[~high_mask], risk_vec[~high_mask], time_col=time_col, event_col=event_col), 4),
        }
        for ref_name, risk_vec in ref_map.items()
    }
    return pd.DataFrame.from_dict(records, orient="index").reset_index().rename(columns={"index": "Benchmark"}), ref_map


def evaluate_estimator_across_splits(
    estimator: BaseEstimator,
    master_frame: pd.DataFrame,
    y_survival: pd.DataFrame,
    cv_splits: Sequence[Tuple[np.ndarray, np.ndarray]],
    high_completeness_quantile: float = DEFAULT_HIGH_COMPLETENESS_QUANTILE,
) -> Dict[str, Any]:
    """Evaluate Train C-index, Val C-index, Overfit Gap, and High/Low-Completeness slice C-indices."""
    completeness = master_frame["completeness_score"].to_numpy(dtype=float)
    threshold = float(np.nanquantile(completeness, high_completeness_quantile))

    train_scores: List[float] = []
    val_scores: List[float] = []
    high_slice_scores: List[float] = []
    low_slice_scores: List[float] = []
    oof_sum = np.zeros(len(master_frame), dtype=float)
    oof_counts = np.zeros(len(master_frame), dtype=float)

    for train_idx, val_idx in cv_splits:
        fold_model = clone(estimator)
        x_train = master_frame.loc[master_frame.index[train_idx]]
        x_val = master_frame.loc[master_frame.index[val_idx]]
        y_train = y_survival.loc[y_survival.index[train_idx]]
        y_val = y_survival.loc[y_survival.index[val_idx]]

        fold_model.fit(x_train, y_train)
        train_pred = np.asarray(fold_model.predict(x_train), dtype=float)
        val_pred = np.asarray(fold_model.predict(x_val), dtype=float)

        train_scores.append(compute_lifelines_c_index(y_train, train_pred))
        val_scores.append(compute_lifelines_c_index(y_val, val_pred))

        high_mask = completeness[val_idx] >= threshold
        high_slice_scores.append(compute_lifelines_c_index(y_val.loc[high_mask], val_pred[high_mask]))
        low_slice_scores.append(compute_lifelines_c_index(y_val.loc[~high_mask], val_pred[~high_mask]))

        oof_sum[val_idx] += pd.Series(val_pred).rank(pct=True).to_numpy(dtype=float)
        oof_counts[val_idx] += 1.0

    oof_rank_pred = np.where(oof_counts > 0, oof_sum / np.maximum(oof_counts, 1.0), np.nan)
    mean_train = float(np.nanmean(train_scores))
    mean_val = float(np.nanmean(val_scores))
    return {
        "train_c_index": round(mean_train, 4),
        "val_c_index": round(mean_val, 4),
        "val_c_std": round(float(np.nanstd(val_scores)), 4),
        "overfit_gap": round(mean_train - mean_val, 4),
        "high_comp_c_index": round(float(np.nanmean(high_slice_scores)), 4),
        "low_comp_c_index": round(float(np.nanmean(low_slice_scores)), 4),
        "oof_rank_pred": oof_rank_pred,
    }


class CandidateTimeoutError(TimeoutError):
    pass


class CandidateCsvRepository:
    """Hexagonal outbound repository persisting all notebook model candidates into one CSV."""

    def __init__(self, filename: str = "all_candidates.csv") -> None:
        self.filename = filename

    def resolve_path(self) -> str:
        output_dir = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
        return os.path.join(output_dir, self.filename)

    def upsert(self, cv_results_frame: pd.DataFrame, model_name: str) -> str:
        csv_path = self.resolve_path()
        labeled = cv_results_frame.copy()
        labeled.insert(0, "model_name", str(model_name))
        labeled["skipped_timeout_or_error"] = (
            labeled["mean_test_score"].isna() if "mean_test_score" in labeled else False
        )
        skipped_count = int(labeled["skipped_timeout_or_error"].sum())
        if os.path.exists(csv_path):
            existing = pd.read_csv(csv_path)
            if "model_name" in existing.columns:
                existing = existing.loc[existing["model_name"] != str(model_name)]
            combined = pd.concat([existing, labeled], ignore_index=True)
        else:
            combined = labeled
        combined.to_csv(csv_path, index=False)
        print(
            f"Saved {len(labeled)} candidates for {model_name} into {csv_path} "
            f"(total rows={len(combined)}, skipped={skipped_count})",
            flush=True,
        )
        return csv_path


class TimedCandidateEstimator(BaseEstimator):
    """Wrap a pipeline; hard-interrupt a candidate fold fit after max_candidate_seconds."""

    @staticmethod
    def raise_timeout(limit_seconds: float, signum: int, frame) -> None:
        raise CandidateTimeoutError(f"candidate fold exceeded max_candidate_seconds={limit_seconds:.0f}s, skipped")

    def __init__(self, pipeline=None, max_candidate_seconds: float = 300.0):
        self.pipeline = pipeline
        self.max_candidate_seconds = max_candidate_seconds

    def get_params(self, deep=True):
        if not deep:
            return {"pipeline": self.pipeline, "max_candidate_seconds": self.max_candidate_seconds}
        params = {"pipeline": self.pipeline, "max_candidate_seconds": self.max_candidate_seconds}
        if self.pipeline is not None:
            params.update(self.pipeline.get_params(deep=True))
        return params

    def set_params(self, **params):
        if "max_candidate_seconds" in params:
            self.max_candidate_seconds = params.pop("max_candidate_seconds")
        if "pipeline" in params:
            self.pipeline = params.pop("pipeline")
        if params:
            self.pipeline.set_params(**params)
        return self

    def fit(self, X, y=None, **kwargs):
        limit = float(self.max_candidate_seconds or 0)
        if limit <= 0:
            self.pipeline.fit(X, y, **kwargs); return self
        try:
            old = _signal.signal(_signal.SIGALRM, partial(self.raise_timeout, limit))
            _signal.setitimer(_signal.ITIMER_REAL, limit)
        except (ValueError, OSError, AttributeError) as exc:
            print(f"Candidate timeout unavailable in this thread ({exc}); fitting without hard timeout", flush=True)
            self.pipeline.fit(X, y, **kwargs); return self
        try:
            self.pipeline.fit(X, y, **kwargs)
        except CandidateTimeoutError:
            print(f"SKIPPED candidate: fold fit exceeded {limit:.0f}s", flush=True)
            raise
        finally:
            _signal.setitimer(_signal.ITIMER_REAL, 0)
            _signal.signal(_signal.SIGALRM, old)
        return self

    def predict(self, X):
        return self.pipeline.predict(X)

    def __getattr__(self, name):
        if name in ("pipeline", "max_candidate_seconds"):
            raise AttributeError(name)
        return getattr(self.pipeline, name)


def run_model_experiment(
    model_name: str,
    pipeline: Pipeline,
    master_frame: pd.DataFrame,
    y_survival: pd.DataFrame,
    cv_splits: Sequence[Tuple[np.ndarray, np.ndarray]],
    search_mode: str,
    grid_param_space: Dict[str, List[Any]],
    bayes_param_space: Dict[str, Any],
    bayes_n_iter: int = 12,
    max_candidate_seconds: float = 300.0,
    high_completeness_quantile: float = DEFAULT_HIGH_COMPLETENESS_QUANTILE,
    random_state: int = DEFAULT_RANDOM_STATE,
    verbose: int = 1,
) -> Dict[str, Any]:
    """Run GridSearchCV or BayesSearchCV for any survival pipeline and compute full slice metrics."""
    start_time = time.perf_counter()
    _gpu_models = {"XGBoost Cox", "LightGBM Cox", "Deep LightGBM Cox", "CatBoost Cox", "MLP", "RealMLP-TD", "TabM"}
    n_jobs = 1 if (os.name == "nt" or model_name in _gpu_models) else -1
    pipeline = TimedCandidateEstimator(pipeline=pipeline, max_candidate_seconds=max_candidate_seconds)
    print(f"{model_name}: max_candidate_seconds={max_candidate_seconds:.0f} n_jobs={n_jobs}", flush=True)
    use_bayes = search_mode == "bayesian" and SKOPT_AVAILABLE and bool(bayes_param_space)

    if use_bayes:
        searcher = BayesSearchCV(
            estimator=pipeline,
            search_spaces=bayes_param_space,
            n_iter=bayes_n_iter,
            scoring=survival_concordance_scorer,
            cv=cv_splits,
            n_jobs=n_jobs,
            refit=True,
            random_state=random_state,
            verbose=verbose,
            error_score=np.nan,
        )
        effective_mode = "bayesian"
    else:
        searcher = GridSearchCV(
            estimator=pipeline,
            param_grid=grid_param_space if grid_param_space else [{}],
            scoring=survival_concordance_scorer,
            cv=cv_splits,
            n_jobs=n_jobs,
            refit=True,
            verbose=verbose,
            error_score=np.nan,
        )
        effective_mode = "grid"

    searcher.fit(master_frame, y_survival)
    elapsed_sec = round(time.perf_counter() - start_time, 2)
    best_estimator = searcher.best_estimator_
    metrics = evaluate_estimator_across_splits(
        best_estimator, master_frame, y_survival, cv_splits=cv_splits, high_completeness_quantile=high_completeness_quantile
    )
    cv_full = pd.DataFrame(searcher.cv_results_)
    try:
        CandidateCsvRepository().upsert(cv_full, model_name=model_name)
    except Exception as save_exc:
        print(f"Candidate CSV save failed for {model_name}: {save_exc}", flush=True)
    cv_table = cv_full.sort_values("rank_test_score").head(10)

    return {
        "Model": model_name,
        "Search_Mode": effective_mode,
        "Train_C": metrics["train_c_index"],
        "Val_C": metrics["val_c_index"],
        "Val_Std": metrics["val_c_std"],
        "Overfit_Gap": metrics["overfit_gap"],
        "High_Comp_C": metrics["high_comp_c_index"],
        "Low_Comp_C": metrics["low_comp_c_index"],
        "Fit_Sec": elapsed_sec,
        "Best_Params": searcher.best_params_,
        "best_estimator": best_estimator,
        "oof_rank_pred": metrics["oof_rank_pred"],
        "cv_results_top": cv_table,
        "cv_results_full": cv_full,
    }


def compute_within_study_ranks(
    predictions: np.ndarray,
    study_types: Optional[Sequence[Any]] = None,
) -> np.ndarray:
    """Rank-normalize risk predictions to (0, 1) globally or within each STUDYTYPE cohort."""
    values = np.asarray(predictions, dtype=float)
    if study_types is None:
        return stats.rankdata(values, method="average") / (len(values) + 1.0)
    study_arr = np.asarray(study_types)
    ranked = np.empty(len(values), dtype=float)
    for group_val in np.unique(study_arr):
        mask = study_arr == group_val
        ranked[mask] = stats.rankdata(values[mask], method="average") / (int(mask.sum()) + 1.0)
    return ranked


def compute_probit_scores(ranks: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    """Transform uniform (0, 1) ranks to Gaussian probit z-scores via inverse normal CDF."""
    clipped = np.clip(np.asarray(ranks, dtype=float), float(eps), 1.0 - float(eps))
    return stats.norm.ppf(clipped)


def augment_survival_training_data(
    matrix: np.ndarray,
    *target_arrays: np.ndarray,
    n_copies: int = 0,
    noise_std: float = 0.05,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> Tuple[np.ndarray, ...]:
    """Fold-safe training augmentation: append n_copies Gaussian-jittered feature copies with identical targets."""
    copies = int(n_copies)
    if copies <= 0 or float(noise_std) <= 0.0 or len(matrix) == 0:
        return (matrix, *target_arrays)
    rng = np.random.default_rng(int(random_state))
    col_scale = np.nanstd(matrix, axis=0, keepdims=True)
    col_scale = np.where(np.isfinite(col_scale) & (col_scale > 1e-8), col_scale, 1.0)
    aug_matrices = [matrix]
    for _ in range(copies):
        jitter = rng.normal(0.0, float(noise_std), size=matrix.shape) * col_scale
        aug_matrices.append(matrix + jitter)
    aug_x = np.vstack(aug_matrices)
    aug_targets = tuple(np.tile(np.asarray(arr), copies + 1) for arr in target_arrays)
    return (aug_x, *aug_targets)


def combine_weighted_predictions(
    transformed: Mapping[str, np.ndarray],
    model_names: Sequence[str],
    weight_map: Mapping[str, float],
    mask: np.ndarray,
) -> np.ndarray:
    """Compute normalized weighted sum of transformed risk arrays over a boolean row mask."""
    total_w = sum(float(weight_map.get(name, 0.0)) for name in model_names)
    effective_weights = weight_map if total_w > 0.0 else {name: 1.0 for name in model_names}
    norm_denom = total_w if total_w > 0.0 else float(len(model_names))
    acc = np.zeros(int(mask.sum()), dtype=float)
    for name in model_names:
        acc += (float(effective_weights.get(name, 0.0)) / norm_denom) * transformed[name][mask]
    return acc


def blend_studytype_predictions(
    predictions_by_model: Mapping[str, np.ndarray],
    study_types: Optional[Sequence[Any]] = None,
    weights_trial: Optional[Mapping[str, float]] = None,
    weights_registry: Optional[Mapping[str, float]] = None,
    use_studytype_blend: bool = True,
    method: str = "probit",
) -> np.ndarray:
    """Optional two-study rank/probit blender: routes STUDYTYPE==1 and STUDYTYPE==2 to separate weights."""
    model_names = list(predictions_by_model.keys())
    if not model_names:
        raise ValueError("predictions_by_model must contain at least one model.")
    n_rows = len(predictions_by_model[model_names[0]])
    default_w = {name: 1.0 / len(model_names) for name in model_names}
    reg_w = dict(weights_registry) if weights_registry is not None else default_w
    trial_w = dict(weights_trial) if weights_trial is not None else reg_w

    transformed = {}
    for name in model_names:
        ranks = compute_within_study_ranks(
            predictions_by_model[name],
            study_types=study_types if use_studytype_blend else None,
        )
        transformed[name] = compute_probit_scores(ranks) if method == "probit" else ranks

    if not use_studytype_blend or study_types is None:
        return combine_weighted_predictions(transformed, model_names, reg_w, np.ones(n_rows, dtype=bool))

    study_arr = np.asarray(study_types)
    blended = np.zeros(n_rows, dtype=float)
    trial_mask = study_arr == 1
    reg_mask = ~trial_mask
    if trial_mask.any():
        blended[trial_mask] = combine_weighted_predictions(transformed, model_names, trial_w, trial_mask)
    if reg_mask.any():
        blended[reg_mask] = combine_weighted_predictions(transformed, model_names, reg_w, reg_mask)
    return blended


def evaluate_rank_blend(
    blend_name: str,
    oof_predictions: Sequence[np.ndarray],
    master_frame: pd.DataFrame,
    y_survival: pd.DataFrame,
    high_completeness_quantile: float = DEFAULT_HIGH_COMPLETENESS_QUANTILE,
) -> Dict[str, Any]:
    """Evaluate an equal-weight rank blend of out-of-fold risk scores."""
    blended = pd.DataFrame(oof_predictions).mean(axis=0).to_numpy(dtype=float)
    completeness = master_frame["completeness_score"]
    high_mask = completeness >= float(completeness.quantile(high_completeness_quantile))
    return {
        "Model": blend_name,
        "Search_Mode": "blend",
        "Train_C": np.nan,
        "Val_C": round(compute_lifelines_c_index(y_survival, blended), 4),
        "Val_Std": np.nan,
        "Overfit_Gap": np.nan,
        "High_Comp_C": round(compute_lifelines_c_index(y_survival.loc[high_mask], blended[high_mask]), 4),
        "Low_Comp_C": round(compute_lifelines_c_index(y_survival.loc[~high_mask], blended[~high_mask]), 4),
        "Fit_Sec": 0.0,
        "Best_Params": {},
        "oof_rank_pred": blended,
    }


def append_rank_blend_if_ready(
    blend_name: str,
    member_names: Sequence[str],
    oof_predictions_map: Dict[str, np.ndarray],
    scorecard_rows: List[Dict[str, Any]],
    scorecard_keys: Sequence[str],
    master_frame: pd.DataFrame,
    y_survival: pd.DataFrame,
    high_completeness_quantile: float = DEFAULT_HIGH_COMPLETENESS_QUANTILE,
) -> None:
    """Evaluate and append an equal-weight OOF rank blend when at least 2 member models ran."""
    members = [name for name in member_names if name in oof_predictions_map]
    if len(members) < 2:
        return
    result = evaluate_rank_blend(
        blend_name=blend_name,
        oof_predictions=[oof_predictions_map[name] for name in members],
        master_frame=master_frame,
        y_survival=y_survival,
        high_completeness_quantile=high_completeness_quantile,
    )
    oof_predictions_map[blend_name] = result["oof_rank_pred"]
    scorecard_rows.append({key: result[key] for key in scorecard_keys})


# ==============================================================================
# 4. Storytelling With Data (SWD) Shared Evaluation Visuals
# ==============================================================================
def plot_model_progression_ladder(
    scorecard_frame: pd.DataFrame,
    reference_frame: Optional[pd.DataFrame] = None,
    floor_model_name: str = latest_ecog_name,
    show: bool = True,
) -> plt.Figure:
    """SWD horizontal progression chart highlighting lift from floor against sanity/oracle bounds."""
    ordered = scorecard_frame.reset_index(drop=True)
    winner_idx = int(ordered["Val_C"].idxmax())
    bar_colors = [
        "#1F5A96" if idx == winner_idx else ("#D9DEE3" if "Random" in str(ordered.loc[idx, "Model"]) else "#A6B0BA")
        for idx in ordered.index
    ]

    figure, axis = plt.subplots(figsize=(11.2, 5.0))
    y_positions = np.arange(len(ordered))
    axis.barh(y_positions, ordered["Val_C"], color=bar_colors, height=0.58)
    axis.axvline(0.50, color="#666666", linestyle="--", linewidth=1, label="Random Chance (0.50)")

    floor_rows = ordered.loc[ordered["Model"] == floor_model_name, "Val_C"]
    floor_val = float(floor_rows.to_numpy()[0]) if not floor_rows.empty else float(ordered.loc[0, "Val_C"])
    axis.axvline(floor_val, color="#C44E52", linestyle=":", linewidth=1.3, label=f"ECOG Floor ({floor_val:.4f})")

    max_x = float(ordered["Val_C"].max())
    if reference_frame is not None and not reference_frame.empty:
        noisy_rows = reference_frame.loc[reference_frame["Benchmark"] == "Ref_Noisy_Oracle", "Overall_C"]
        if not noisy_rows.empty:
            noisy_val = float(noisy_rows.to_numpy()[0])
            axis.axvline(noisy_val, color="#2A9D8F", linestyle="-.", linewidth=1.3, label=f"Noisy Oracle ({noisy_val:.4f})")
            max_x = max(max_x, noisy_val)

    for idx, row in ordered.iterrows():
        lift = row["Val_C"] - floor_val
        lift_label = (
            " (ECOG floor)"
            if row["Model"] == floor_model_name
            else (" (zero-skill)" if "Random" in str(row["Model"]) else f" ({lift:+.4f} vs ECOG)")
        )
        axis.text(row["Val_C"] + 0.003, idx, f"{row['Val_C']:.4f}{lift_label}", va="center", fontsize=9.2, fontweight=("bold" if idx == winner_idx else "normal"))

    axis.set_yticks(y_positions)
    axis.set_yticklabels(ordered["Model"])
    axis.invert_yaxis()
    axis.set_xlim(0.45, min(1.02, max(0.70, max_x + 0.07)))
    axis.set_xlabel("Out-of-Fold Harrell's C-Index (Higher = Better Risk Ranking)")
    axis.set_title("Model Progression Ladder: Lift Over RandomShuffle & ECOG Floor")
    sns.despine(ax=axis, top=True, right=True)
    axis.legend(loc="lower right", frameon=False)
    plt.tight_layout()
    if show:
        plt.show()
    return figure


def plot_generalization_and_slice_stress(scorecard_frame: pd.DataFrame, show: bool = True) -> plt.Figure:
    """SWD paired dumbbell chart: Train vs. Val (Overfit Gap) and High- vs. Low-Completeness slices."""
    plot_frame = scorecard_frame.dropna(subset=["Val_C"]).reset_index(drop=True)
    y_positions = np.arange(len(plot_frame))

    figure, axes = plt.subplots(1, 2, figsize=(14, 4.6), sharey=True)
    for idx, row in plot_frame.iterrows():
        if pd.notna(row["Train_C"]):
            axes[0].plot([row["Val_C"], row["Train_C"]], [idx, idx], color="#9AA5B1", linewidth=2, zorder=1)
            axes[0].scatter(row["Train_C"], idx, color="#C44E52", s=65, zorder=2, label="Train C-index" if idx == 0 else "")
        axes[0].scatter(row["Val_C"], idx, color="#1F5A96", s=75, zorder=3, label="Val OOF C-index" if idx == 0 else "")
    axes[0].set_yticks(y_positions)
    axes[0].set_yticklabels(plot_frame["Model"])
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Harrell's C-Index")
    axes[0].set_title("Overfitting Check: Train vs. Validation C-Index")
    axes[0].legend(loc="lower right", frameon=False)
    sns.despine(ax=axes[0], top=True, right=True)

    for idx, row in plot_frame.iterrows():
        axes[1].plot([row["Low_Comp_C"], row["High_Comp_C"]], [idx, idx], color="#9AA5B1", linewidth=2, zorder=1)
        axes[1].scatter(row["High_Comp_C"], idx, color="#2A9D8F", s=75, zorder=3, label="High-Completeness (Trial Proxy)" if idx == 0 else "")
        axes[1].scatter(row["Low_Comp_C"], idx, color="#E76F51", s=65, zorder=2, label="Low-Completeness (Sparse Registry)" if idx == 0 else "")
    axes[1].set_xlabel("Harrell's C-Index")
    axes[1].set_title("Domain-Shift Stress Test: High vs. Low Completeness Slice")
    axes[1].legend(loc="lower right", frameon=False)
    sns.despine(ax=axes[1], top=True, right=True)
    plt.tight_layout()
    if show:
        plt.show()
    return figure


def plot_risk_tertile_km_comparison(
    train_frame: pd.DataFrame,
    model_oof_map: Mapping[str, np.ndarray],
    model_names: Sequence[str],
    event_col: str = EVENT_COL,
    time_col: str = TIME_COL,
    show: bool = True,
) -> plt.Figure:
    """Compare Kaplan-Meier PFS separation across Low / Medium / High predicted risk tertiles."""
    figure, axes = plt.subplots(1, len(model_names), figsize=(6.5 * len(model_names), 4.5), sharey=True)
    if len(model_names) == 1:
        axes = [axes]

    tertile_colors = {"Low Risk": "#2A9D8F", "Medium Risk": "#E9C46A", "High Risk": "#C44E52"}
    times = train_frame[time_col].to_numpy()
    events = train_frame[event_col].to_numpy()

    for axis, name in zip(axes, model_names):
        risk_scores = pd.Series(model_oof_map[name], index=train_frame.index)
        valid = risk_scores.notna()
        tertiles = pd.qcut(risk_scores.loc[valid].rank(method="first"), q=3, labels=["Low Risk", "Medium Risk", "High Risk"])
        _, p_value, _ = logrank_test_k_groups(times[valid], events[valid], tertiles.to_numpy())

        for label, color in tertile_colors.items():
            mask = tertiles == label
            km = kaplan_meier(times[valid][mask], events[valid][mask])
            axis.step(km["time"], km["survival"], where="post", linewidth=2, color=color, label=f"{label} (n={int(mask.sum())})")

        axis.set_ylim(0, 1.03)
        axis.set_xlabel("Days from Treatment Start")
        axis.set_title(f"{name}\n(Log-rank p = {p_value:.3g})")
        axis.legend(loc="lower left", frameon=False, fontsize=8.5)
        sns.despine(ax=axis, top=True, right=True)

    axes[0].set_ylabel("Progression-Free Survival Probability")
    plt.suptitle("Clinical Risk Stratification: Predicted Risk Tertiles (OOF)", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    if show:
        plt.show()
    return figure


def plot_survival_coefficients_and_diversity(
    cox_estimator: Pipeline,
    model_oof_map: Mapping[str, np.ndarray],
    top_n_coefs: int = 15,
    show: bool = True,
) -> plt.Figure:
    """Plot top CoxPH standardized log-hazard coefficients and OOF rank correlation across models."""
    figure, axes = plt.subplots(1, 2, figsize=(14, 5.0))

    cox_summary = cox_estimator.named_steps["model"].model_.summary.copy()
    cox_top = cox_summary.assign(abs_coef=cox_summary["coef"].abs()).nlargest(top_n_coefs, "abs_coef").sort_values("coef", ascending=True)
    y_pos = np.arange(len(cox_top))
    colors = ["#C44E52" if coef > 0 else "#1F5A96" for coef in cox_top["coef"]]
    axes[0].barh(y_pos, cox_top["coef"], xerr=1.96 * cox_top["se(coef)"], color=colors, alpha=0.88, capsize=3)
    axes[0].axvline(0.0, color="black", linestyle="--", linewidth=1)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels([name.replace(scaled_feature_prefix, "") for name in cox_top.index], fontsize=8.5)
    axes[0].set_xlabel("Log-Hazard Coefficient (+/- 95% CI)")
    axes[0].set_title(f"Penalised CoxPH: Top {len(cox_top)} Feature Effects")
    sns.despine(ax=axes[0], top=True, right=True)

    sns.heatmap(pd.DataFrame(model_oof_map).corr(method="spearman"), annot=True, fmt=".2f", cmap="Blues", vmin=-0.2, vmax=1.0, square=True, ax=axes[1])
    axes[1].set_title("OOF Risk Rank Correlation (Model Diversity Check)")
    plt.tight_layout()
    if show:
        plt.show()
    return figure
