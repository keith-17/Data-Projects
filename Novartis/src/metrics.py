"""Vectorized survival analysis metrics, Kaplan-Meier estimation, and log-rank tests."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd
from scipy import stats


def harrell_c_index(event_times: np.ndarray, events: np.ndarray, risk_scores: np.ndarray) -> float:
    """Compute vectorized Harrell's Concordance Index (higher risk_score => earlier event)."""
    times = np.asarray(event_times, dtype=float)
    event_flags = np.asarray(events, dtype=int)
    risks = np.asarray(risk_scores, dtype=float)

    valid_mask = np.isfinite(times) & np.isfinite(event_flags) & np.isfinite(risks)
    times = times[valid_mask]
    event_flags = event_flags[valid_mask]
    risks = risks[valid_mask]

    if len(times) < 2:
        return np.nan

    event_indices = np.flatnonzero(event_flags == 1)
    if len(event_indices) == 0:
        return np.nan

    event_t = times[event_indices][:, None]
    event_r = risks[event_indices][:, None]

    comparable = (times[None, :] > event_t) | ((times[None, :] == event_t) & (event_flags[None, :] == 0))
    comparable[np.arange(len(event_indices)), event_indices] = False

    total_comparable = float(comparable.sum())
    if total_comparable == 0.0:
        return np.nan

    concordant = float(np.sum((event_r > risks[None, :]) & comparable))
    tied_risk = float(np.sum((event_r == risks[None, :]) & comparable))
    return (concordant + 0.5 * tied_risk) / total_comparable


def stratified_c_index(
    event_times: np.ndarray,
    events: np.ndarray,
    risk_scores: np.ndarray,
    strata: np.ndarray,
) -> Tuple[float, Dict[object, float]]:
    """Compute mean Harrell's C-index across strata (e.g., STUDYTYPE)."""
    strata_values = np.asarray(strata)
    per_stratum: Dict[object, float] = {}
    for stratum_label in pd.unique(strata_values):
        stratum_mask = strata_values == stratum_label
        per_stratum[stratum_label] = harrell_c_index(
            event_times[stratum_mask],
            events[stratum_mask],
            risk_scores[stratum_mask],
        )
    valid_scores = [score for score in per_stratum.values() if np.isfinite(score)]
    mean_score = float(np.mean(valid_scores)) if valid_scores else np.nan
    return mean_score, per_stratum


def kaplan_meier(event_times: np.ndarray, events: np.ndarray) -> pd.DataFrame:
    """Compute vectorized Kaplan-Meier survival curve with Greenwood 95% confidence intervals."""
    times = np.asarray(event_times, dtype=float)
    event_flags = np.asarray(events, dtype=int)
    valid_mask = np.isfinite(times) & np.isfinite(event_flags)
    times = times[valid_mask]
    event_flags = event_flags[valid_mask]

    unique_event_times = np.sort(np.unique(times[event_flags == 1]))
    if len(unique_event_times) == 0:
        return pd.DataFrame(
            [{"time": 0.0, "at_risk": len(times), "events": 0, "survival": 1.0, "ci_low": 1.0, "ci_high": 1.0}]
        )

    at_risk = np.sum(times[None, :] >= unique_event_times[:, None], axis=1)
    event_counts = np.sum((times[None, :] == unique_event_times[:, None]) & (event_flags[None, :] == 1), axis=1)

    survival = np.cumprod(1.0 - event_counts / at_risk)
    denom = np.where(at_risk > event_counts, at_risk * (at_risk - event_counts), np.nan)
    greenwood_terms = np.where(np.isfinite(denom), event_counts / denom, 0.0)
    standard_error = survival * np.sqrt(np.cumsum(greenwood_terms))

    curve_frame = pd.DataFrame(
        {
            "time": np.concatenate(([0.0], unique_event_times)),
            "at_risk": np.concatenate(([len(times)], at_risk)),
            "events": np.concatenate(([0], event_counts)),
            "survival": np.concatenate(([1.0], survival)),
            "ci_low": np.concatenate(([1.0], np.clip(survival - 1.96 * standard_error, 0.0, 1.0))),
            "ci_high": np.concatenate(([1.0], np.clip(survival + 1.96 * standard_error, 0.0, 1.0))),
        }
    )
    return curve_frame


def logrank_test_k_groups(
    event_times: np.ndarray,
    events: np.ndarray,
    groups: np.ndarray,
) -> Tuple[float, float, int]:
    """Perform a vectorized k-group Mantel-Haenszel log-rank test (chi2, p_value, dof)."""
    times = np.asarray(event_times, dtype=float)
    event_flags = np.asarray(events, dtype=int)
    group_labels = np.asarray(groups)
    valid_mask = np.isfinite(times) & np.isfinite(event_flags) & pd.notna(group_labels)
    times = times[valid_mask]
    event_flags = event_flags[valid_mask]
    group_labels = group_labels[valid_mask]

    unique_groups = sorted(pd.unique(group_labels).tolist(), key=str)
    num_groups = len(unique_groups)
    if num_groups < 2:
        return np.nan, np.nan, 0

    unique_event_times = np.sort(np.unique(times[event_flags == 1]))
    group_indicators = np.column_stack([group_labels == label for label in unique_groups]).astype(float)

    observed = np.zeros(num_groups)
    expected = np.zeros(num_groups)
    covariance = np.zeros((num_groups, num_groups))

    for current_time in unique_event_times:
        at_risk_mask = times >= current_time
        event_mask = (times == current_time) & (event_flags == 1)
        at_risk_total = float(at_risk_mask.sum())
        events_total = float(event_mask.sum())
        if at_risk_total <= 1.0 or events_total == 0.0:
            continue

        at_risk_by_group = group_indicators[at_risk_mask].sum(axis=0)
        events_by_group = group_indicators[event_mask].sum(axis=0)

        observed += events_by_group
        expected += events_total * (at_risk_by_group / at_risk_total)

        variance_factor = events_total * (at_risk_total - events_total) / (at_risk_total ** 2 * (at_risk_total - 1.0))
        covariance += variance_factor * (
            np.diag(at_risk_by_group * at_risk_total) - np.outer(at_risk_by_group, at_risk_by_group)
        )

    diff_reduced = (observed - expected)[:-1]
    cov_reduced = covariance[:-1, :-1]
    try:
        chi2_stat = float(diff_reduced.T @ np.linalg.pinv(cov_reduced) @ diff_reduced)
        p_value = float(1.0 - stats.chi2.cdf(chi2_stat, df=num_groups - 1))
    except np.linalg.LinAlgError:
        chi2_stat, p_value = np.nan, np.nan
    return chi2_stat, p_value, num_groups - 1
