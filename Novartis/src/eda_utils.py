"""Short, single-purpose, pandas-first clinical EDA analytics and plotting utilities."""

from __future__ import annotations

import copy
import os
import time
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from IPython.display import display

try:
    import torch
    from torch import nn
except ImportError:
    torch = None
    nn = None

try:
    from src.config import (
        DAY_COLUMNS,
        DAYS_PER_MONTH,
        DEFAULT_AUDIT_COLUMNS,
        DEFAULT_RANDOM_STATE,
        DEFAULT_DAY_BINS,
        DEFAULT_DAY_LABELS,
        DEFAULT_PFS_HORIZONS_DAYS,
        DEFAULT_SENTINEL_NUMBERS,
        DEFAULT_SENTINEL_STRINGS,
        DEFAULT_SHIFT_PREVIEW_COLUMNS,
        DEFAULT_SUBGROUP_COLUMNS,
        EARLY_PROGRESSION_CUTOFF_DAYS,
        EVENT_COL,
        ID_COL,
        LANDMARK_DAY,
        ON_TREATMENT_DAY_SPECS,
        OUTCOME_GROUP_COL,
        OUTCOME_PALETTE,
        PLAUSIBILITY_SPECS,
        SPARSE_INDICATOR_FAMILIES,
        STUDYTYPE_COL,
        TIME_COL,
        TRAJECTORY_SPECS,
        diabp_column,
        ecg_day_column,
        ecog_column,
        ecog_day_column,
        hrtrate_column,
        prior_table_names,
        qs1_score_columns,
        qs2_score_columns,
        qtcf_column,
        sysbp_column,
        vs_day_column,
        mlp_name,
        scaled_feature_prefix,
        weight_column,
    )
    from src.data_utils import scan_hidden_nulls
    from src.metrics import harrell_c_index, kaplan_meier, logrank_test_k_groups
    from src.utils import SurvivalPreprocessor, build_cv_splits
except ModuleNotFoundError:
    from config import (
        DAY_COLUMNS,
        DAYS_PER_MONTH,
        DEFAULT_AUDIT_COLUMNS,
        DEFAULT_RANDOM_STATE,
        DEFAULT_DAY_BINS,
        DEFAULT_DAY_LABELS,
        DEFAULT_PFS_HORIZONS_DAYS,
        DEFAULT_SENTINEL_NUMBERS,
        DEFAULT_SENTINEL_STRINGS,
        DEFAULT_SHIFT_PREVIEW_COLUMNS,
        DEFAULT_SUBGROUP_COLUMNS,
        EARLY_PROGRESSION_CUTOFF_DAYS,
        EVENT_COL,
        ID_COL,
        LANDMARK_DAY,
        ON_TREATMENT_DAY_SPECS,
        OUTCOME_GROUP_COL,
        OUTCOME_PALETTE,
        PLAUSIBILITY_SPECS,
        SPARSE_INDICATOR_FAMILIES,
        STUDYTYPE_COL,
        TIME_COL,
        TRAJECTORY_SPECS,
        diabp_column,
        ecg_day_column,
        ecog_column,
        ecog_day_column,
        hrtrate_column,
        prior_table_names,
        qs1_score_columns,
        qs2_score_columns,
        qtcf_column,
        sysbp_column,
        vs_day_column,
        mlp_name,
        scaled_feature_prefix,
        weight_column,
    )
    from data_utils import scan_hidden_nulls
    from metrics import harrell_c_index, kaplan_meier, logrank_test_k_groups
    from utils import SurvivalPreprocessor, build_cv_splits

try:
    from src.nn_utils import _build_mlp_network, build_survival_regression_target
except ImportError:
    try:
        from nn_utils import _build_mlp_network, build_survival_regression_target
    except ImportError:
        _build_mlp_network = None
        build_survival_regression_target = None


# ==============================================================================
# 1. Visual Theme
# ==============================================================================
def configure_plot_theme() -> None:
    """Apply consistent matplotlib and seaborn styling."""
    sns.set_theme(style="whitegrid", context="notebook", palette="muted")
    plt.rcParams.update(
        {
            "figure.figsize": (11, 4.5),
            "figure.dpi": 110,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
        }
    )


# ==============================================================================
# 2. Grain, Keys & Join Cardinality
# ==============================================================================
def summarize_schema_alignment(
    train_frame: pd.DataFrame,
    test_frame: pd.DataFrame,
    sample_submission: pd.DataFrame,
    id_col: str = ID_COL,
) -> pd.DataFrame:
    """Verify entity uniqueness, train/test overlap, and submission ID alignment."""
    train_ids = set(train_frame[id_col])
    test_ids = set(test_frame[id_col])
    return pd.DataFrame(
        [
            {
                "train_unique_ids": int(train_frame[id_col].nunique()),
                "train_rows": int(len(train_frame)),
                "train_exact_dupes": int(train_frame.duplicated().sum()),
                "test_unique_ids": int(test_frame[id_col].nunique()),
                "test_rows": int(len(test_frame)),
                "train_test_overlap": int(len(train_ids & test_ids)),
                "train_only_cols": sorted(set(train_frame.columns) - set(test_frame.columns)),
                "test_only_cols": sorted(set(test_frame.columns) - set(train_frame.columns)),
                "submission_id_aligned": bool(test_ids == set(sample_submission[id_col])),
            }
        ]
    )


def summarize_single_table_grain(
    table_frame: pd.DataFrame,
    master_ids: set,
    is_master: bool = False,
    id_col: str = ID_COL,
) -> Dict[str, object]:
    """Compute grain, coverage, orphan count, and join cardinality for one table."""
    id_counts = table_frame[id_col].value_counts()
    unique_patients = int(table_frame[id_col].nunique())
    max_rows = int(id_counts.max()) if not id_counts.empty else 0
    return {
        "Rows": int(len(table_frame)),
        "Cols": int(table_frame.shape[1]),
        "Unique_Patients": unique_patients,
        "Patient_Coverage_%": round(100.0 * unique_patients / max(1, len(master_ids)), 1),
        "Mean_Rows_Per_Covered_Patient": round(len(table_frame) / max(1, unique_patients), 2),
        "Max_Rows_Per_Patient": max_rows,
        "Orphan_IDs": 0 if is_master else int(len(set(table_frame[id_col]) - master_ids)),
        "Exact_Dup_Rows": int(table_frame.duplicated().sum()),
        "Join_Cardinality": "1:1 (master)" if is_master else ("1:many" if max_rows > 1 else "1:1"),
    }


def build_table_cardinality_audit(
    train_frame: pd.DataFrame,
    supplementary_tables: Mapping[str, pd.DataFrame],
    id_col: str = ID_COL,
) -> pd.DataFrame:
    """Build grain and cardinality audit frame across master and supplementary tables."""
    master_ids = set(train_frame[id_col])
    records: Dict[str, Dict[str, object]] = {
        "train.csv (master)": summarize_single_table_grain(train_frame, master_ids, is_master=True, id_col=id_col),
        **{
            f"train/{table_name}.csv": summarize_single_table_grain(table_frame, master_ids, is_master=False, id_col=id_col)
            for table_name, table_frame in supplementary_tables.items()
        },
    }
    return pd.DataFrame.from_dict(records, orient="index").reset_index().rename(columns={"index": "Table"})


def plot_table_coverage(cardinality_frame: pd.DataFrame, show: bool = True) -> plt.Figure:
    """Plot patient coverage (%) and longitudinal depth across supplementary tables."""
    supplementary = cardinality_frame.loc[cardinality_frame["Table"] != "train.csv (master)"].sort_values(
        "Patient_Coverage_%", ascending=True
    )
    labels = supplementary["Table"].str.replace("train/", "", regex=False)

    figure, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    axes[0].barh(labels, supplementary["Patient_Coverage_%"], color="#4C72B0")
    axes[0].set_xlim(0, 108)
    axes[0].set_xlabel("Covered Training Patients (%)")
    axes[0].set_title("Patient Coverage Across Supplementary Tables")
    for row_index, coverage_pct in enumerate(supplementary["Patient_Coverage_%"].to_numpy()):
        axes[0].text(coverage_pct + 1.2, row_index, f"{coverage_pct:.1f}%", va="center", fontsize=9)

    axes[1].barh(labels, supplementary["Mean_Rows_Per_Covered_Patient"], color="#DD8452")
    axes[1].set_xlabel("Mean Records per Covered Patient")
    axes[1].set_title("Longitudinal Depth (1:many Cardinality)")
    for row_index, (mean_val, max_val) in enumerate(
        zip(supplementary["Mean_Rows_Per_Covered_Patient"].to_numpy(), supplementary["Max_Rows_Per_Patient"].to_numpy())
    ):
        axes[1].text(mean_val + 0.08, row_index, f"{mean_val:.2f} (max {int(max_val)})", va="center", fontsize=9)

    plt.tight_layout()
    if show:
        plt.show()
    return figure


# ==============================================================================
# 3. Survival Target & Edge-Case Audit (Vectorized merge_asof)
# ==============================================================================
def compute_survival_milestones(
    km_frame: pd.DataFrame,
    horizons_days: Sequence[int] = DEFAULT_PFS_HORIZONS_DAYS,
) -> Dict[str, float]:
    """Compute KM median PFS and horizon survival probabilities via vectorized pd.merge_asof."""
    below_half = km_frame.loc[km_frame["survival"] <= 0.5, "time"]
    median_days = float(below_half.min()) if not below_half.empty else np.nan

    horizon_query = pd.DataFrame({"time": sorted(float(day) for day in horizons_days)})
    matched = pd.merge_asof(horizon_query, km_frame.loc[:, ["time", "survival"]].sort_values("time"), on="time", direction="backward")
    horizon_dict = {
        f"pfs_{int(row_time)}d_pct": round(100.0 * float(surv_val), 1)
        for row_time, surv_val in zip(matched["time"].to_numpy(), matched["survival"].to_numpy())
    }
    return {
        "median_pfs_days": median_days,
        "median_pfs_months": round(median_days / DAYS_PER_MONTH, 1) if np.isfinite(median_days) else np.nan,
        **horizon_dict,
    }


def summarize_survival_target(
    train_frame: pd.DataFrame,
    event_col: str = EVENT_COL,
    time_col: str = TIME_COL,
    landmark_day: int = LANDMARK_DAY,
    horizons_days: Sequence[int] = DEFAULT_PFS_HORIZONS_DAYS,
) -> Tuple[Dict[str, object], pd.DataFrame, pd.DataFrame]:
    """Return readable survival headline metrics, KM curve frame, and time summary by event status."""
    events = train_frame[event_col]
    times = train_frame[time_col]
    km_frame = kaplan_meier(times.to_numpy(), events.to_numpy())
    milestones = compute_survival_milestones(km_frame, horizons_days=horizons_days)
    by_status = train_frame.groupby(event_col)[time_col].describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]).round(1)

    event_rate = float(events.mean())
    headline: Dict[str, object] = {
        "target_nulls": train_frame.loc[:, [event_col, time_col]].isna().sum().to_dict(),
        "n_progressed": int((events == 1).sum()),
        "pct_progressed": round(100.0 * event_rate, 1),
        "n_censored": int((events == 0).sum()),
        "pct_censored": round(100.0 * (1.0 - event_rate), 1),
        "n_before_landmark": int((times <= landmark_day).sum()),
        "min_time_day": float(times.min()),
        **milestones,
    }
    return headline, km_frame, by_status


def extract_target_edge_cases(
    train_frame: pd.DataFrame,
    audit_columns: Sequence[str] = DEFAULT_AUDIT_COLUMNS,
    event_col: str = EVENT_COL,
    time_col: str = TIME_COL,
    top_k: int = 5,
) -> Dict[str, pd.DataFrame]:
    """Extract earliest progressors, earliest censored patients, and longest survivors."""
    selected = list(audit_columns)
    return {
        "earliest_progressors": train_frame.loc[train_frame[event_col] == 1, selected].nsmallest(top_k, time_col),
        "earliest_censored": train_frame.loc[train_frame[event_col] == 0, selected].nsmallest(top_k, time_col),
        "longest_survivors": train_frame.loc[:, selected].nlargest(top_k, time_col),
    }


def plot_survival_target_overview(
    train_frame: pd.DataFrame,
    km_frame: pd.DataFrame,
    median_pfs_days: float,
    event_col: str = EVENT_COL,
    time_col: str = TIME_COL,
    landmark_day: int = LANDMARK_DAY,
    show: bool = True,
) -> plt.Figure:
    """Plot event/censoring time histogram alongside overall Kaplan-Meier PFS curve."""
    figure, axes = plt.subplots(1, 2, figsize=(13.5, 4.5))
    sns.histplot(
        data=train_frame,
        x=time_col,
        hue=event_col,
        bins=35,
        kde=True,
        stat="count",
        alpha=0.45,
        ax=axes[0],
        palette={0: "#4C72B0", 1: "#C44E52"},
    )
    axes[0].axvline(landmark_day + 1, color="black", linestyle="--", linewidth=1)
    axes[0].set_title(f"{time_col} Distribution by {event_col}")
    axes[0].set_xlabel("Days from Treatment Start")

    axes[1].step(km_frame["time"], km_frame["survival"], where="post", color="#2B5C8F", linewidth=2, label="KM PFS")
    axes[1].fill_between(km_frame["time"], km_frame["ci_low"], km_frame["ci_high"], step="post", color="#2B5C8F", alpha=0.18, label="95% CI")
    axes[1].axhline(0.5, color="gray", linestyle=":", linewidth=1)
    axes[1].axvline(median_pfs_days, color="#C44E52", linestyle="--", linewidth=1.2, label=f"Median = {median_pfs_days:.0f}d")
    axes[1].set_ylim(0, 1.03)
    axes[1].set_xlabel("Days from Treatment Start")
    axes[1].set_ylabel("Progression-Free Survival Probability")
    axes[1].set_title(f"Overall Kaplan-Meier PFS (n={len(train_frame):,})")
    axes[1].legend()
    plt.tight_layout()
    if show:
        plt.show()
    return figure


# ==============================================================================
# 4. Data Veracity & Informative Missingness (Pandas-First)
# ==============================================================================
def summarize_column_missingness(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Return vectorized missing count and percentage for columns with >0 missing values."""
    missing = dataframe.isna().agg(["sum", "mean"]).T.rename(columns={"sum": "Missing_Count", "mean": "Missing_%"})
    missing["Missing_Count"] = missing["Missing_Count"].astype(int)
    missing["Missing_%"] = (missing["Missing_%"] * 100.0).round(2)
    return missing.loc[missing["Missing_Count"] > 0].sort_values("Missing_%", ascending=False)


def summarize_supplementary_missingness(supplementary_tables: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Concatenate vectorized per-table missingness summaries via dict-keyed pd.concat."""
    per_table = {name: summarize_column_missingness(frame) for name, frame in supplementary_tables.items()}
    non_empty = {name: summary for name, summary in per_table.items() if not summary.empty}
    if not non_empty:
        return pd.DataFrame(columns=["Table", "Column", "Missing_Count", "Missing_%"])
    combined = pd.concat(non_empty, names=["Table", "Column"]).reset_index()
    return combined.sort_values("Missing_%", ascending=False).reset_index(drop=True)


def scan_supplementary_hidden_nulls(
    supplementary_tables: Mapping[str, pd.DataFrame],
    sentinel_strings: Iterable[str] = DEFAULT_SENTINEL_STRINGS,
    sentinel_numbers: Iterable[float] = DEFAULT_SENTINEL_NUMBERS,
) -> pd.DataFrame:
    """Run configurable sentinel scans across supplementary tables via dict-keyed pd.concat."""
    scans = {
        name: scan_hidden_nulls(frame, sentinel_strings=sentinel_strings, sentinel_numbers=sentinel_numbers)
        for name, frame in supplementary_tables.items()
    }
    non_empty = {name: found for name, found in scans.items() if not found.empty}
    if not non_empty:
        return pd.DataFrame()
    return pd.concat(non_empty, names=["Table"]).reset_index(level=0).reset_index(drop=True)


def evaluate_single_indicator_logrank(
    train_frame: pd.DataFrame,
    flag_series: pd.Series,
    event_col: str = EVENT_COL,
    time_col: str = TIME_COL,
) -> Dict[str, object]:
    """Compute survival summary and Mantel-Haenszel log-rank p-value for one binary indicator."""
    flag_int = flag_series.astype(int)
    _, p_value, _ = logrank_test_k_groups(
        train_frame[time_col].to_numpy(), train_frame[event_col].to_numpy(), flag_int.to_numpy()
    )
    grouped = train_frame.groupby(flag_int).agg(
        count=(event_col, "size"),
        prog_rate=(event_col, "mean"),
        median_day=(time_col, "median"),
    )
    return {
        "Flag_1_n": int(grouped.loc[1, "count"]),
        "Flag_0_n": int(grouped.loc[0, "count"]),
        "ProgRate_Flag1_%": round(100.0 * float(grouped.loc[1, "prog_rate"]), 1),
        "ProgRate_Flag0_%": round(100.0 * float(grouped.loc[0, "prog_rate"]), 1),
        "MedianDay_Flag1": round(float(grouped.loc[1, "median_day"]), 1),
        "MedianDay_Flag0": round(float(grouped.loc[0, "median_day"]), 1),
        "LogRank_p": round(float(p_value), 5),
        "Signal_Flag": "INFORMATIVE (p<0.05)" if p_value < 0.05 else "ns",
    }


def test_binary_indicator_survival_signal(
    train_frame: pd.DataFrame,
    indicators: Mapping[str, pd.Series],
    label_column_name: str,
    event_col: str = EVENT_COL,
    time_col: str = TIME_COL,
    min_group_size: int = 10,
) -> pd.DataFrame:
    """Run log-rank survival checks for all binary indicators meeting minimum group size."""
    eligible = {
        name: series
        for name, series in indicators.items()
        if min_group_size <= int(series.astype(int).sum()) <= len(series) - min_group_size
    }
    if not eligible:
        return pd.DataFrame()
    results = {
        name: evaluate_single_indicator_logrank(train_frame, series, event_col=event_col, time_col=time_col)
        for name, series in eligible.items()
    }
    frame = pd.DataFrame.from_dict(results, orient="index").reset_index().rename(columns={"index": label_column_name})
    return frame.sort_values("LogRank_p").reset_index(drop=True)


def test_table_presence_signal(
    train_frame: pd.DataFrame,
    supplementary_tables: Mapping[str, pd.DataFrame],
    id_col: str = ID_COL,
    event_col: str = EVENT_COL,
    time_col: str = TIME_COL,
) -> pd.DataFrame:
    """Test whether having at least one record in each supplementary table predicts survival."""
    presence_flags = {
        table_name: train_frame[id_col].isin(set(table_frame[id_col]))
        for table_name, table_frame in supplementary_tables.items()
    }
    return test_binary_indicator_survival_signal(
        train_frame, presence_flags, label_column_name="Table", event_col=event_col, time_col=time_col
    )


def test_column_missingness_signal(
    train_frame: pd.DataFrame,
    columns: Iterable[str],
    event_col: str = EVENT_COL,
    time_col: str = TIME_COL,
    min_missing: int = 10,
) -> pd.DataFrame:
    """Test whether column-level NaN missingness carries survival signal (MAR/MNAR)."""
    missing_flags = {column_name: train_frame[column_name].isna() for column_name in columns}
    return test_binary_indicator_survival_signal(
        train_frame,
        missing_flags,
        label_column_name="Column",
        event_col=event_col,
        time_col=time_col,
        min_group_size=min_missing,
    )


# ==============================================================================
# 5. Schema Taxonomy, Sparsity & Clinical Plausibility (Vectorized Pandas)
# ==============================================================================
def summarize_feature_families(
    train_frame: pd.DataFrame,
    feature_groups: Mapping[str, Sequence[str]],
) -> pd.DataFrame:
    """Summarize counts, dtypes, missingness, and zero rates per family via vectorized groupby."""
    col_to_family = {col: family for family, cols in feature_groups.items() for col in cols}
    numeric_cols = set(train_frame.select_dtypes(include=[np.number]).columns)
    col_stats = pd.DataFrame(
        {
            "Feature_Family": pd.Series(col_to_family),
            "is_numeric": pd.Series({col: col in numeric_cols for col in col_to_family}),
            "missing_pct": train_frame.isna().mean() * 100.0,
            "zero_pct": (train_frame.select_dtypes(include=[np.number]) == 0).mean() * 100.0,
        }
    )
    summary = col_stats.groupby("Feature_Family", sort=False).agg(
        Num_Cols=("is_numeric", "size"),
        Numeric=("is_numeric", "sum"),
        Avg_Missing_pct=("missing_pct", "mean"),
        Avg_Zero_Rate_pct=("zero_pct", "mean"),
    )
    summary["Non_Numeric"] = summary["Num_Cols"] - summary["Numeric"]
    summary = summary.rename(columns={"Avg_Missing_pct": "Avg_Missing_%", "Avg_Zero_Rate_pct": "Avg_Zero_Rate_%"})
    return summary.loc[:, ["Num_Cols", "Numeric", "Non_Numeric", "Avg_Missing_%", "Avg_Zero_Rate_%"]].round(2).reset_index()


def summarize_core_columns(train_frame: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """Summarize dtype, cardinality, missingness, and top values via vectorized pandas."""
    subset = train_frame.loc[:, list(columns)]
    summary = pd.DataFrame(
        {
            "Dtype": subset.dtypes.astype(str),
            "N_Unique": subset.nunique(dropna=True),
            "Missing_%": (subset.isna().mean() * 100.0).round(1),
            "Top_Values": pd.Series({col: str(subset[col].value_counts(dropna=False).head(4).to_dict()) for col in subset.columns}),
        }
    )
    return summary.reset_index().rename(columns={"index": "Column"})


def summarize_column_plausibility(
    table_name: str,
    column_name: str,
    series: pd.Series,
    lower_bound: float,
    upper_bound: float,
    unit_label: str,
) -> Dict[str, object]:
    """Compute vectorized percentiles and out-of-range counts for one clinical measurement."""
    numeric = pd.to_numeric(series, errors="coerce").dropna()
    quantiles = numeric.quantile([0.01, 0.50, 0.99])
    return {
        "Table": table_name,
        "Column": column_name,
        "Unit/Scale": unit_label,
        "N_Valid": int(len(numeric)),
        "Min": round(float(numeric.min()), 1),
        "p01": round(float(quantiles.loc[0.01]), 1),
        "p50": round(float(quantiles.loc[0.50]), 1),
        "p99": round(float(quantiles.loc[0.99]), 1),
        "Max": round(float(numeric.max()), 1),
        "Expected_Range": f"[{lower_bound}, {upper_bound}]",
        "Out_of_Range_n": int((~numeric.between(lower_bound, upper_bound)).sum()),
    }


def audit_clinical_plausibility(
    supplementary_tables: Mapping[str, pd.DataFrame],
    plausibility_specs: Mapping[str, Mapping[str, Tuple[float, float, str]]] = PLAUSIBILITY_SPECS,
) -> pd.DataFrame:
    """Check clinical measurement percentiles and out-of-range counts across configured specs."""
    flat_specs = [
        (table_name, col_name, bounds)
        for table_name, col_map in plausibility_specs.items()
        for col_name, bounds in col_map.items()
        if col_name in supplementary_tables[table_name].columns
    ]
    records = [
        summarize_column_plausibility(table_name, col_name, supplementary_tables[table_name][col_name], *bounds)
        for table_name, col_name, bounds in flat_specs
        if pd.to_numeric(supplementary_tables[table_name][col_name], errors="coerce").notna().any()
    ]
    return pd.DataFrame(records)


def count_inverted_blood_pressure(
    vitals_frame: pd.DataFrame,
    sysbp_col: str = sysbp_column,
    diabp_col: str = diabp_column,
) -> Tuple[int, int]:
    """Count rows where systolic BP is less than or equal to diastolic BP."""
    valid_bp = vitals_frame.dropna(subset=[sysbp_col, diabp_col])
    return int((valid_bp[sysbp_col] <= valid_bp[diabp_col]).sum()), int(len(valid_bp))


def plot_sparse_flag_prevalence(
    train_frame: pd.DataFrame,
    feature_groups: Mapping[str, Sequence[str]],
    families: Sequence[str] = SPARSE_INDICATOR_FAMILIES,
    show: bool = True,
) -> plt.Figure:
    """Plot prevalence rank curves for sparse binary/count indicator families."""
    figure, axes = plt.subplots(2, 2, figsize=(13, 7))
    for axis, family_name in zip(axes.flat, families):
        indicator_cols = [col for col in feature_groups[family_name] if not col.endswith("COUNT")]
        prevalence = (train_frame.loc[:, indicator_cols] > 0).mean().mul(100.0).sort_values(ascending=False)
        axis.plot(range(1, len(prevalence) + 1), prevalence.to_numpy(), marker="o", markersize=3, linewidth=1.5)
        axis.axhline(1.0, color="#C44E52", linestyle="--", linewidth=1, label="1% prevalence")
        axis.set_title(f"{family_name} ({len(indicator_cols)} flags; {int((prevalence < 1.0).sum())} below 1%)")
        axis.set_xlabel("Flag Rank (Most -> Least Frequent)")
        axis.set_ylabel("Patient Prevalence (%)")
        axis.legend()

    plt.tight_layout()
    if show:
        plt.show()
    return figure


# ==============================================================================
# 6. Temporal & Measurement Velocity Audits (Pandas-First)
# ==============================================================================
def summarize_single_day_column(
    table_name: str,
    day_column: str,
    series: pd.Series,
    landmark_day: int = LANDMARK_DAY,
) -> Dict[str, object]:
    """Summarize temporal distribution and landmark compliance for a single day column."""
    numeric_days = pd.to_numeric(series, errors="coerce").dropna()
    quantiles = numeric_days.quantile([0.05, 0.50, 0.95]) if not numeric_days.empty else None
    return {
        "Table": table_name,
        "Day_Column": day_column,
        "N_Valid": int(len(numeric_days)),
        "Min_Day": round(float(numeric_days.min()), 1) if not numeric_days.empty else np.nan,
        "p05": round(float(quantiles.loc[0.05]), 1) if quantiles is not None else np.nan,
        "Median": round(float(quantiles.loc[0.50]), 1) if quantiles is not None else np.nan,
        "p95": round(float(quantiles.loc[0.95]), 1) if quantiles is not None else np.nan,
        "Max_Day": round(float(numeric_days.max()), 1) if not numeric_days.empty else np.nan,
        "Count_Neg (<0)": int((numeric_days < 0).sum()),
        f"Count_After_{landmark_day}": int((numeric_days > landmark_day).sum()),
    }


def audit_day_columns(
    train_frame: pd.DataFrame,
    supplementary_tables: Mapping[str, pd.DataFrame],
    day_columns: Mapping[str, Sequence[str]] = DAY_COLUMNS,
    landmark_day: int = LANDMARK_DAY,
) -> pd.DataFrame:
    """Audit temporal distributions and landmark compliance across all configured day columns."""
    table_lookup = {"train": train_frame, **supplementary_tables}
    flat_pairs = [(tbl, col) for tbl, cols in day_columns.items() for col in cols]
    records = [
        summarize_single_day_column(tbl, col, table_lookup[tbl][col], landmark_day=landmark_day)
        for tbl, col in flat_pairs
    ]
    return pd.DataFrame(records)


def audit_measurement_velocity(
    train_frame: pd.DataFrame,
    supplementary_tables: Mapping[str, pd.DataFrame],
    id_col: str = ID_COL,
    event_col: str = EVENT_COL,
    time_col: str = TIME_COL,
) -> pd.DataFrame:
    """Score per-patient record counts across all tables via vectorized pandas count matrix."""
    count_matrix = pd.DataFrame(
        {name: frame.groupby(id_col).size() for name, frame in supplementary_tables.items()}
    ).reindex(train_frame[id_col]).fillna(0.0)

    summary = count_matrix.agg(["mean", "median", "max"]).T.rename(
        columns={"mean": "Mean_Count", "median": "Median_Count", "max": "Max_Count"}
    )
    times = train_frame[time_col].to_numpy()
    events = train_frame[event_col].to_numpy()
    c_scores = pd.Series(
        {col: harrell_c_index(times, events, count_matrix[col].to_numpy()) for col in count_matrix.columns}
    )
    summary["Mean_Count"] = summary["Mean_Count"].round(2)
    summary["Median_Count"] = summary["Median_Count"].round(1)
    summary["Max_Count"] = summary["Max_Count"].astype(int)
    summary["C_Index"] = c_scores.round(4)
    summary["Signal_Strength |C-0.5|"] = (c_scores - 0.5).abs().round(4)
    return summary.reset_index().rename(columns={"index": "Table"}).sort_values("Signal_Strength |C-0.5|", ascending=False).reset_index(drop=True)


def plot_on_treatment_day_density(
    supplementary_tables: Mapping[str, pd.DataFrame],
    day_specs: Sequence[Tuple[str, str]] = ON_TREATMENT_DAY_SPECS,
    landmark_day: int = LANDMARK_DAY,
    show: bool = True,
) -> plt.Figure:
    """Plot temporal density histograms of on-treatment measurement days."""
    figure, axes = plt.subplots(1, len(day_specs), figsize=(16, 3.3), sharey=False)
    for axis, (table_name, day_column) in zip(axes, day_specs):
        clipped = pd.to_numeric(supplementary_tables[table_name][day_column], errors="coerce").dropna().clip(-60, 110)
        axis.hist(clipped, bins=30, color="#4C72B0", alpha=0.85, edgecolor="white")
        axis.axvline(0, color="green", linestyle="--", linewidth=1, label="Day 0")
        axis.axvline(landmark_day, color="#C44E52", linestyle="--", linewidth=1, label=f"Day {landmark_day}")
        axis.set_title(f"{table_name}: {day_column}")
        axis.set_xlabel("Day (clipped [-60, 110])")
    axes[0].set_ylabel("Record Count")
    axes[0].legend(fontsize=8)
    plt.tight_layout()
    if show:
        plt.show()
    return figure


# ==============================================================================
# 7. Longitudinal Trajectories (Decomposed Into Short, Readable Helpers)
# ==============================================================================
def assign_outcome_groups(
    train_frame: pd.DataFrame,
    early_cutoff_days: int = EARLY_PROGRESSION_CUTOFF_DAYS,
    event_col: str = EVENT_COL,
    time_col: str = TIME_COL,
    output_col: str = OUTCOME_GROUP_COL,
) -> pd.Series:
    """Classify patients into Early Progressor, Late Progressor, or Censored."""
    conditions = [
        (train_frame[event_col] == 1) & (train_frame[time_col] < early_cutoff_days),
        (train_frame[event_col] == 1) & (train_frame[time_col] >= early_cutoff_days),
    ]
    labels = [f"Early Progressor (<{early_cutoff_days}d)", f"Late Progressor (>={early_cutoff_days}d)"]
    return pd.Series(np.select(conditions, labels, default="Censored"), index=train_frame.index, name=output_col)


def prepare_trajectory_frame(
    table_frame: pd.DataFrame,
    outcome_lookup: pd.DataFrame,
    id_col: str,
    day_col: str,
    value_col: str,
    day_bins: Sequence[int],
    day_labels: Sequence[str],
    landmark_day: int,
) -> pd.DataFrame:
    """Join one longitudinal table to outcomes with orphan sanity check and bin treatment days."""
    merged = table_frame.loc[:, [id_col, day_col, value_col]].merge(outcome_lookup, on=id_col, how="left", indicator=True)
    unmatched = int((merged["_merge"] != "both").sum())
    if unmatched > 0:
        raise ValueError(f"Found {unmatched} orphan patient records in trajectory merge on '{id_col}'.")
    merged = merged.drop(columns=["_merge"])
    merged[day_col] = pd.to_numeric(merged[day_col], errors="coerce")
    merged[value_col] = pd.to_numeric(merged[value_col], errors="coerce")
    valid = merged.dropna(subset=[day_col, value_col])
    valid = valid.loc[valid[day_col] <= landmark_day].copy()
    valid["Day_Bin"] = pd.cut(valid[day_col], bins=list(day_bins), labels=list(day_labels))
    return valid


def draw_trajectory_panel(
    axis: plt.Axes,
    trajectory_frame: pd.DataFrame,
    value_col: str,
    outcome_col: str,
    title: str,
    show_legend: bool,
) -> None:
    """Render one cohort-level pointplot panel onto the supplied matplotlib axis."""
    sns.pointplot(
        data=trajectory_frame,
        x="Day_Bin",
        y=value_col,
        hue=outcome_col,
        palette=OUTCOME_PALETTE,
        errorbar=("ci", 95),
        dodge=0.2,
        markers="o",
        ax=axis,
    )
    axis.set_title(title)
    axis.set_xlabel("")
    axis.tick_params(axis="x", rotation=20)
    if show_legend:
        axis.legend(title="", fontsize=8, loc="best")
    elif axis.get_legend() is not None:
        axis.get_legend().remove()


def plot_cohort_trajectories(
    train_frame: pd.DataFrame,
    supplementary_tables: Mapping[str, pd.DataFrame],
    trajectory_specs: Sequence[Tuple[str, str, str, str]] = TRAJECTORY_SPECS,
    id_col: str = ID_COL,
    outcome_col: str = OUTCOME_GROUP_COL,
    day_bins: Sequence[int] = DEFAULT_DAY_BINS,
    day_labels: Sequence[str] = DEFAULT_DAY_LABELS,
    landmark_day: int = LANDMARK_DAY,
    show: bool = True,
) -> plt.Figure:
    """Plot cohort-level mean (+/- 95% CI) Day 0->99 trajectories by outcome group."""
    figure, axes = plt.subplots(2, 3, figsize=(15, 8))
    outcome_lookup = train_frame.loc[:, [id_col, outcome_col]]
    for panel_idx, (axis, (table_name, day_col, value_col, title)) in enumerate(zip(axes.flat, trajectory_specs)):
        panel_data = prepare_trajectory_frame(
            supplementary_tables[table_name], outcome_lookup, id_col, day_col, value_col, day_bins, day_labels, landmark_day
        )
        draw_trajectory_panel(axis, panel_data, value_col, outcome_col, title, show_legend=(panel_idx == 0))

    plt.suptitle("Cohort-Level Day 0 -> 99 Trajectories by Outcome (Mean +/- 95% CI)", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    if show:
        plt.show()
    return figure


def select_rich_sample_patients(
    train_frame: pd.DataFrame,
    supplementary_tables: Mapping[str, pd.DataFrame],
    id_col: str = ID_COL,
    outcome_col: str = OUTCOME_GROUP_COL,
    min_vitals: int = 5,
    min_ecog: int = 4,
    per_group: int = 2,
) -> pd.DataFrame:
    """Select representative patients with dense VS and ECOG records across each outcome group."""
    vitals_counts = supplementary_tables["VS"].groupby(id_col).size()
    ecog_counts = supplementary_tables["ECOG"].groupby(id_col).size()
    rich_ids = vitals_counts.loc[vitals_counts >= min_vitals].index.intersection(ecog_counts.loc[ecog_counts >= min_ecog].index)
    rich_patients = train_frame.loc[train_frame[id_col].isin(rich_ids)]
    return pd.concat([rich_patients.loc[rich_patients[outcome_col] == label].head(per_group) for label in OUTCOME_PALETTE])


def draw_patient_dual_axis_panel(
    axis: plt.Axes,
    patient_row: pd.Series,
    patient_vitals: pd.DataFrame,
    patient_ecog: pd.DataFrame,
    id_col: str = ID_COL,
    event_col: str = EVENT_COL,
    time_col: str = TIME_COL,
    outcome_col: str = OUTCOME_GROUP_COL,
) -> None:
    """Plot Weight (left axis) and ECOG (right axis) over treatment days for one patient."""
    axis.plot(patient_vitals[vs_day_column], patient_vitals[weight_column], marker="o", color="#4C72B0")
    axis.set_ylabel("Weight (kg)", color="#4C72B0")
    axis.tick_params(axis="y", labelcolor="#4C72B0")
    axis.axvline(0, color="gray", linestyle=":", linewidth=0.9)

    twin_axis = axis.twinx()
    twin_axis.step(patient_ecog[ecog_day_column], patient_ecog[ecog_column], where="post", marker="s", color="#C44E52", linestyle="--")
    twin_axis.set_ylim(-0.3, 4.3)
    twin_axis.set_ylabel("ECOG", color="#C44E52")
    twin_axis.tick_params(axis="y", labelcolor="#C44E52")
    axis.set_title(
        f"{str(patient_row[id_col])[:10]}... | {patient_row[outcome_col]}\n"
        f"{event_col}={patient_row[event_col]}, Day={patient_row[time_col]}",
        fontsize=9.5,
    )
    axis.set_xlabel("Treatment Day")


def plot_individual_patient_sequences(
    train_frame: pd.DataFrame,
    supplementary_tables: Mapping[str, pd.DataFrame],
    id_col: str = ID_COL,
    event_col: str = EVENT_COL,
    time_col: str = TIME_COL,
    outcome_col: str = OUTCOME_GROUP_COL,
    min_vitals: int = 5,
    min_ecog: int = 4,
    show: bool = True,
) -> plt.Figure:
    """Plot 6 representative individual patient Weight and ECOG sequences up to Day 99."""
    sampled = select_rich_sample_patients(train_frame, supplementary_tables, id_col, outcome_col, min_vitals, min_ecog)
    vitals_sorted = supplementary_tables["VS"].sort_values(vs_day_column)
    ecog_sorted = supplementary_tables["ECOG"].sort_values(ecog_day_column)

    figure, axes = plt.subplots(2, 3, figsize=(15, 6.8), sharex=True)
    for axis, (_, patient_row) in zip(axes.flat, sampled.iterrows()):
        patient_id = patient_row[id_col]
        draw_patient_dual_axis_panel(
            axis,
            patient_row,
            vitals_sorted.loc[vitals_sorted[id_col] == patient_id],
            ecog_sorted.loc[ecog_sorted[id_col] == patient_id],
            id_col=id_col,
            event_col=event_col,
            time_col=time_col,
            outcome_col=outcome_col,
        )
    plt.suptitle("Individual Patient Longitudinal Sequences (Weight & ECOG up to Day 99)", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    if show:
        plt.show()
    return figure


# ==============================================================================
# 8. Subgroups, Univariate C-Index & Domain Shift
# ==============================================================================
def plot_subgroup_km_curves(
    train_frame: pd.DataFrame,
    subgroup_columns: Sequence[str] = DEFAULT_SUBGROUP_COLUMNS,
    event_col: str = EVENT_COL,
    time_col: str = TIME_COL,
    max_categories: int = 5,
    show: bool = True,
) -> plt.Figure:
    """Plot Kaplan-Meier PFS curves with k-group log-rank p-values across clinical subgroups."""
    figure, axes = plt.subplots(2, 3, figsize=(15.5, 8.2))
    for axis, column_name in zip(axes.flat, subgroup_columns):
        labels = train_frame[column_name].fillna("Missing").astype(str)
        top_categories = labels.value_counts().head(max_categories).index.tolist()
        mask = labels.isin(top_categories)
        _, p_value, _ = logrank_test_k_groups(
            train_frame.loc[mask, time_col].to_numpy(),
            train_frame.loc[mask, event_col].to_numpy(),
            labels.loc[mask].to_numpy(),
        )
        for category in top_categories:
            subgroup_frame = train_frame.loc[labels == category]
            km_curve = kaplan_meier(subgroup_frame[time_col].to_numpy(), subgroup_frame[event_col].to_numpy())
            axis.step(km_curve["time"], km_curve["survival"], where="post", linewidth=1.8, label=f"{category} (n={len(subgroup_frame)})")
        axis.set_ylim(0, 1.03)
        axis.set_title(f"{column_name} (log-rank p = {p_value:.4g})")
        axis.set_xlabel("Days")
        axis.set_ylabel("PFS Probability")
        axis.legend(fontsize=7.5, loc="lower left")

    plt.suptitle("Kaplan-Meier Progression-Free Survival Across Clinical Subgroups", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    if show:
        plt.show()
    return figure


def build_longitudinal_summary_features(
    train_frame: pd.DataFrame,
    supplementary_tables: Mapping[str, pd.DataFrame],
    id_col: str = ID_COL,
) -> pd.DataFrame:
    """Aggregate concise patient-level Day 0->99 longitudinal summaries via pandas groupby."""
    ecog_agg = supplementary_tables["ECOG"].sort_values([id_col, ecog_day_column]).groupby(id_col)[ecog_column].agg(
        ECOG_max="max", ECOG_last="last", ECOG_mean="mean", ECOG_n="count"
    )
    vitals_agg = supplementary_tables["VS"].sort_values([id_col, vs_day_column]).groupby(id_col).agg(
        WEIGHT_first=(weight_column, "first"), WEIGHT_last=(weight_column, "last"),
        HRTRATE_mean=(hrtrate_column, "mean"), SYSBP_mean=(sysbp_column, "mean"), VS_n=(vs_day_column, "count"),
    )
    vitals_agg["WEIGHT_pct_chg"] = 100.0 * (vitals_agg["WEIGHT_last"] - vitals_agg["WEIGHT_first"]) / vitals_agg["WEIGHT_first"]
    ecg_agg = supplementary_tables["ECG"].sort_values([id_col, ecg_day_column]).groupby(id_col)[qtcf_column].agg(
        QTCF_max="max", QTCF_mean="mean"
    )
    qs1_agg = supplementary_tables["QS1"].groupby(id_col)[list(qs1_score_columns)].mean().add_prefix("QS1_mean_")
    qs2_agg = supplementary_tables["QS2"].groupby(id_col)[list(qs2_score_columns)].mean().add_prefix("QS2_mean_")
    prior_agg = pd.DataFrame(
        {f"{tbl}_n": supplementary_tables[tbl].groupby(id_col).size() for tbl in prior_table_names}
    ).reindex(train_frame[id_col]).fillna(0.0)
    return pd.concat([ecog_agg, vitals_agg, ecg_agg, qs1_agg, qs2_agg, prior_agg], axis=1).reindex(train_frame[id_col]).reset_index()


def screen_univariate_c_index(
    train_frame: pd.DataFrame,
    supplementary_tables: Mapping[str, pd.DataFrame],
    id_col: str = ID_COL,
    studytype_col: str = STUDYTYPE_COL,
    event_col: str = EVENT_COL,
    time_col: str = TIME_COL,
    min_valid_patients: int = 50,
) -> pd.DataFrame:
    """Rank baseline numeric features and longitudinal summaries by directed Harrell's C-index."""
    excluded = {id_col, studytype_col, event_col, time_col}
    numeric_base_cols = [c for c in train_frame.columns if c not in excluded and pd.api.types.is_numeric_dtype(train_frame[c])]
    longitudinal = build_longitudinal_summary_features(train_frame, supplementary_tables, id_col=id_col)
    feature_matrix = train_frame.loc[:, [id_col, *numeric_base_cols]].merge(longitudinal, on=id_col, how="left")

    times = train_frame[time_col].to_numpy()
    events = train_frame[event_col].to_numpy()
    records = {}
    for col in feature_matrix.columns:
        if col == id_col:
            continue
        values = feature_matrix[col].to_numpy(dtype=float)
        valid = np.isfinite(values)
        if int(valid.sum()) < min_valid_patients or float(np.nanstd(values)) == 0.0:
            continue
        raw_c = harrell_c_index(times[valid], events[valid], values[valid])
        records[col] = {
            "N_Valid": int(valid.sum()),
            "C_Index_Raw": round(float(raw_c), 4),
            "C_Index_Directed": round(float(max(raw_c, 1.0 - raw_c)), 4),
            "Direction": "Risk (+)" if raw_c >= 0.5 else "Protective (-)",
        }
    return pd.DataFrame.from_dict(records, orient="index").reset_index().rename(columns={"index": "Feature"}).sort_values(
        "C_Index_Directed", ascending=False
    ).reset_index(drop=True)


def plot_univariate_c_index(univariate_scores: pd.DataFrame, top_n: int = 15, show: bool = True) -> plt.Figure:
    """Plot horizontal bar chart of top univariate Harrell's C-index predictors."""
    top_frame = univariate_scores.head(top_n).sort_values("C_Index_Directed", ascending=True)
    bar_colors = ["#C44E52" if direction == "Risk (+)" else "#4C72B0" for direction in top_frame["Direction"]]

    figure, axis = plt.subplots(figsize=(10.5, 5.2))
    axis.barh(top_frame["Feature"], top_frame["C_Index_Directed"], color=bar_colors)
    axis.axvline(0.50, color="black", linestyle="--", linewidth=1, label="Random Baseline (0.50)")
    axis.set_xlim(0.48, max(0.65, float(top_frame["C_Index_Directed"].max()) + 0.02))
    axis.set_xlabel("Directed Harrell's C-Index")
    axis.set_title(f"Top {top_n} Single-Feature Survival Predictors (Red = Risk, Blue = Protective)")
    for row_index, score_val in enumerate(top_frame["C_Index_Directed"].to_numpy()):
        axis.text(score_val + 0.002, row_index, f"{score_val:.4f}", va="center", fontsize=8.5)
    axis.legend(loc="lower right")
    plt.tight_layout()
    if show:
        plt.show()
    return figure


def summarize_domain_shift(
    train_frame: pd.DataFrame,
    test_frame: pd.DataFrame,
    id_col: str = ID_COL,
    studytype_col: str = STUDYTYPE_COL,
    preview_columns: Sequence[str] = DEFAULT_SHIFT_PREVIEW_COLUMNS,
) -> Tuple[Dict[str, object], pd.DataFrame]:
    """Compare STUDYTYPE distributions and missingness rates between train (registry) and test."""
    feature_columns = [col for col in test_frame.columns if col not in (id_col, studytype_col)]
    test_trial = test_frame.loc[test_frame[studytype_col] == 1, feature_columns]
    test_registry = test_frame.loc[test_frame[studytype_col] == 2, feature_columns]
    summary = {
        "train_studytype": train_frame[studytype_col].value_counts().to_dict(),
        "test_studytype": test_frame[studytype_col].value_counts().to_dict(),
        "miss_rate_train_st2_pct": round(100.0 * float(train_frame.loc[:, feature_columns].isna().to_numpy().mean()), 2),
        "miss_rate_test_st2_pct": round(100.0 * float(test_registry.isna().to_numpy().mean()), 2) if not test_registry.empty else np.nan,
        "miss_rate_test_st1_pct": round(100.0 * float(test_trial.isna().to_numpy().mean()), 2) if not test_trial.empty else np.nan,
    }
    return summary, test_frame.loc[:, list(preview_columns)]


# ==============================================================================
# Training & Validation Diagnostic Curves
# ==============================================================================
def _output_directory() -> str:
    """Return Kaggle working directory when running on Kaggle, else current directory."""
    return "/kaggle/working" if os.path.isdir("/kaggle/working") else "."


def _slice_by_positions(frame: pd.DataFrame, positions: np.ndarray) -> pd.DataFrame:
    """Label-based row selection from integer split positions without positional .iloc."""
    selected_labels = frame.index.to_numpy()[positions]
    return frame.loc[selected_labels]


def _score_predictions(survival_frame: pd.DataFrame, predictions) -> float:
    """Compute Harrell's C-index for survival_frame and risk predictions."""
    risk_array = (
        predictions.to_numpy(dtype=float)
        if hasattr(predictions, "to_numpy")
        else np.asarray(predictions, dtype=float)
    )
    times = survival_frame[TIME_COL].to_numpy(dtype=float)
    events = survival_frame[EVENT_COL].to_numpy(dtype=int)
    return float(harrell_c_index(times, events, risk_array))


def _stratified_subsample_positions(events: np.ndarray, fraction: float, random_state: int) -> np.ndarray:
    """Stratified subsample of local training positions for sample-size learning curves."""
    if fraction >= 1.0:
        return np.arange(len(events))
    generator = np.random.default_rng(int(random_state))
    selected_groups = []
    for event_value in np.unique(events):
        group_positions = np.flatnonzero(events == event_value)
        generator.shuffle(group_positions)
        keep_count = max(10, int(round(fraction * len(group_positions))))
        selected_groups.append(group_positions[:keep_count])
    return np.sort(np.concatenate(selected_groups))


def _save_and_plot_curve(
    rows: List[Dict[str, object]],
    csv_filename: str,
    png_filename: str,
    x_column: str,
    x_label: str,
    chart_title: str,
    output_dir: str,
) -> pd.DataFrame:
    """Save curve metrics to CSV, render train/val C-index plot, and display summary."""
    curve_frame = pd.DataFrame(rows)
    curve_frame.to_csv(os.path.join(output_dir, csv_filename), index=False)
    display(curve_frame)
    figure, axis = plt.subplots(figsize=(9, 5))
    for model_label, group_frame in curve_frame.groupby("model"):
        ordered_frame = group_frame.sort_values(x_column)
        axis.plot(ordered_frame[x_column], ordered_frame["train_c"], marker="o", linestyle="--", label=f"{model_label} train")
        axis.plot(ordered_frame[x_column], ordered_frame["val_c"], marker="s", label=f"{model_label} val")
    axis.axhline(0.5, color="#666666", linestyle=":", label="Random (0.50)")
    axis.set_xlabel(x_label)
    axis.set_ylabel("Harrell C-index")
    axis.set_title(chart_title)
    axis.grid(True, alpha=0.3)
    axis.legend(fontsize=8, ncol=2)
    figure.tight_layout()
    figure.savefig(os.path.join(output_dir, png_filename), dpi=150)
    plt.show()
    print(f"Saved {csv_filename} and {png_filename} to {output_dir}", flush=True)
    return curve_frame


def _noop_param_setter(estimator, model_label: str, point_value) -> None:
    """No-op parameter hook for sample-size learning curves."""
    return None


def _set_gbm_tree_count(estimator, model_label: str, tree_count) -> None:
    """Set boosting iterations on CatBoost or tree count on XGBoost/LightGBM."""
    param_name = "model__iterations" if "CatBoost" in model_label else "model__n_estimators"
    estimator.set_params(**{param_name: int(tree_count)})


def _set_gbm_complexity(estimator, model_label: str, param_value) -> None:
    """Set tree complexity parameter appropriate for the GBM model family."""
    if "LightGBM" in model_label:
        estimator.set_params(model__num_leaves=int(param_value))
    elif "CatBoost" in model_label:
        estimator.set_params(model__depth=int(param_value))
    elif "XGBoost" in model_label:
        estimator.set_params(model__max_depth=int(param_value))


def _set_rf_min_samples_leaf(estimator, model_label: str, leaf_size) -> None:
    """Set min_samples_leaf on a forest pipeline."""
    estimator.set_params(model__min_samples_leaf=int(leaf_size))


def _set_rf_tree_count(estimator, model_label: str, tree_count) -> None:
    """Set n_estimators on a forest pipeline."""
    estimator.set_params(model__n_estimators=int(tree_count))


def _evaluate_curve_points(
    model_names: Sequence[str],
    points: Sequence[object],
    x_key: str,
    apply_point: Callable,
    experiment_results: Dict[str, dict],
    train_features: pd.DataFrame,
    val_features: pd.DataFrame,
    train_targets: pd.DataFrame,
    val_targets: pd.DataFrame,
    random_state: int,
) -> List[Dict[str, object]]:
    """Refit cloned best estimators across diagnostic curve points."""
    rows: List[Dict[str, object]] = []
    train_events = train_targets[EVENT_COL].to_numpy(dtype=int)
    for model_label in model_names:
        result_entry = experiment_results.get(model_label, {})
        if "best_estimator" not in result_entry:
            print(f"SKIPPED curve {model_label}: no best estimator", flush=True)
            continue
        for point_value in points:
            row = _fit_single_curve_point(
                model_label, point_value, x_key, apply_point, result_entry["best_estimator"],
                train_features, val_features, train_targets, val_targets, train_events, random_state,
            )
            rows.append(row)
            print(row, flush=True)
    return rows


def _fit_single_curve_point(
    model_label: str,
    point_value,
    x_key: str,
    apply_point: Callable,
    base_estimator,
    train_features: pd.DataFrame,
    val_features: pd.DataFrame,
    train_targets: pd.DataFrame,
    val_targets: pd.DataFrame,
    train_events: np.ndarray,
    random_state: int,
) -> Dict[str, object]:
    """Fit one diagnostic curve point and return its metrics row."""
    row: Dict[str, object] = {"model": model_label, x_key: point_value, "train_c": np.nan, "val_c": np.nan, "fit_sec": np.nan, "status": "ok"}
    try:
        estimator = copy.deepcopy(base_estimator)
        apply_point(estimator, model_label, point_value)
        fit_features, fit_targets = train_features, train_targets
        if x_key == "train_frac":
            sub_positions = _stratified_subsample_positions(train_events, float(point_value), random_state)
            fit_features = _slice_by_positions(train_features, sub_positions)
            fit_targets = _slice_by_positions(train_targets, sub_positions)
            row["n_train"] = len(sub_positions)
        start_time = time.perf_counter()
        estimator.fit(fit_features, fit_targets)
        row["train_c"] = _score_predictions(fit_targets, estimator.predict(fit_features))
        row["val_c"] = _score_predictions(val_targets, estimator.predict(val_features))
        row["fit_sec"] = round(time.perf_counter() - start_time, 1)
    except Exception as exc:
        row["status"] = f"skipped: {type(exc).__name__}: {exc}"[:300]
        print(f"SKIPPED curve fit {model_label} {x_key}={point_value}: {exc}", flush=True)
    return row


def _select_best_model_name(model_names: Sequence[str], experiment_results: Dict[str, dict]) -> Optional[str]:
    """Return the model name with the highest Val_C in experiment_results."""
    best_name, best_score = None, -float("inf")
    for model_label in model_names:
        val_score = float(experiment_results.get(model_label, {}).get("Val_C", -float("inf")))
        if val_score > best_score:
            best_name, best_score = model_label, val_score
    return best_name


def run_gbm_training_validation_curves(
    master_train: pd.DataFrame,
    y_survival: pd.DataFrame,
    experiment_results: Dict[str, dict],
    tuned_model_names: Sequence[str],
    holdout_size: float = 0.2,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> None:
    """Run and save boosting-iteration, learning, and complexity validation curves for GBMs."""
    output_dir = _output_directory()
    train_pos, val_pos = build_cv_splits(y_survival[EVENT_COL].to_numpy(), "single_split", 1, holdout_size, random_state)[0]
    train_features, val_features = _slice_by_positions(master_train, train_pos), _slice_by_positions(master_train, val_pos)
    train_targets, val_targets = _slice_by_positions(y_survival, train_pos), _slice_by_positions(y_survival, val_pos)
    gbm_models = [name for name in tuned_model_names if name in experiment_results]
    best_gbm = _select_best_model_name(gbm_models, experiment_results)
    print(f"Curve diagnostics | models={gbm_models} best={best_gbm} split train={len(train_pos)} val={len(val_pos)}", flush=True)
    iter_rows = _evaluate_curve_points(gbm_models, [25, 50, 100, 200, 350, 500], "n_trees", _set_gbm_tree_count, experiment_results, train_features, val_features, train_targets, val_targets, random_state)
    if iter_rows:
        _save_and_plot_curve(iter_rows, "gbm_boosting_iteration_curves.csv", "gbm_boosting_iteration_curves.png", "n_trees", "Boosting rounds (trees)", "Boosting Iteration Curves: Train vs Validation C-index", output_dir)
    if best_gbm is None:
        return
    learn_rows = _evaluate_curve_points([best_gbm], [0.1, 0.3, 0.5, 0.7, 1.0], "train_frac", _noop_param_setter, experiment_results, train_features, val_features, train_targets, val_targets, random_state)
    if learn_rows:
        _save_and_plot_curve(learn_rows, "gbm_learning_curve.csv", "gbm_learning_curve.png", "train_frac", "Fraction of training rows", f"Sample-Size Learning Curve: {best_gbm}", output_dir)
    complexity_points = [7, 15, 31, 63, 127] if "LightGBM" in best_gbm else [2, 3, 4, 6, 8]
    complexity_label = "model__num_leaves" if "LightGBM" in best_gbm else "model__depth"
    val_rows = _evaluate_curve_points([best_gbm], complexity_points, "param_value", _set_gbm_complexity, experiment_results, train_features, val_features, train_targets, val_targets, random_state)
    if val_rows:
        _save_and_plot_curve(val_rows, "gbm_validation_curve.csv", "gbm_validation_curve.png", "param_value", complexity_label, f"Validation Curve ({complexity_label}): {best_gbm}", output_dir)


def run_rf_training_validation_curves(
    master_train: pd.DataFrame,
    y_survival: pd.DataFrame,
    experiment_results: Dict[str, dict],
    tuned_model_names: Sequence[str],
    holdout_size: float = 0.2,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> None:
    """Run and save learning, leaf-size validation, and tree-count curves for forest models."""
    output_dir = _output_directory()
    train_pos, val_pos = build_cv_splits(y_survival[EVENT_COL].to_numpy(), "single_split", 1, holdout_size, random_state)[0]
    train_features, val_features = _slice_by_positions(master_train, train_pos), _slice_by_positions(master_train, val_pos)
    train_targets, val_targets = _slice_by_positions(y_survival, train_pos), _slice_by_positions(y_survival, val_pos)
    rf_models = [name for name in tuned_model_names if name in experiment_results]
    best_rf = _select_best_model_name(rf_models, experiment_results)
    print(f"Curve diagnostics | models={rf_models} best={best_rf} split train={len(train_pos)} val={len(val_pos)}", flush=True)
    learn_rows = _evaluate_curve_points(rf_models, [0.1, 0.3, 0.5, 0.7, 1.0], "train_frac", _noop_param_setter, experiment_results, train_features, val_features, train_targets, val_targets, random_state)
    if learn_rows:
        _save_and_plot_curve(learn_rows, "rf_learning_curves.csv", "rf_learning_curves.png", "train_frac", "Fraction of training rows", "Sample-Size Learning Curves: Train vs Validation C-index", output_dir)
    if best_rf is None:
        return
    leaf_rows = _evaluate_curve_points([best_rf], [1, 3, 5, 10, 20, 30], "param_value", _set_rf_min_samples_leaf, experiment_results, train_features, val_features, train_targets, val_targets, random_state)
    if leaf_rows:
        _save_and_plot_curve(leaf_rows, "rf_validation_curve.csv", "rf_validation_curve.png", "param_value", "model__min_samples_leaf", f"Validation Curve (min_samples_leaf): {best_rf}", output_dir)
    tree_rows = _evaluate_curve_points([best_rf], [50, 100, 250, 500, 1000], "n_trees", _set_rf_tree_count, experiment_results, train_features, val_features, train_targets, val_targets, random_state)
    if tree_rows:
        _save_and_plot_curve(tree_rows, "rf_trees_curve.csv", "rf_trees_curve.png", "n_trees", "Trees (n_estimators)", f"Trees Curve: {best_rf}", output_dir)


def _plot_mlp_history(history: Dict[str, List[float]], output_dir: str) -> None:
    """Save MLP training history CSV and dual loss/C-index curve figure."""
    pd.DataFrame(history).to_csv(os.path.join(output_dir, "mlp_training_history.csv"), index=False)
    figure, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history["epoch"], history["train_loss"], label="train")
    axes[0].plot(history["epoch"], history["val_loss"], label="val")
    axes[0].set_title("MLP loss")
    axes[0].set_xlabel("epoch")
    axes[0].legend()
    axes[1].plot(history["epoch"], history["train_c"], label="train")
    axes[1].plot(history["epoch"], history["val_c"], label="val")
    axes[1].axhline(0.5, color="grey", linestyle="--")
    axes[1].set_title("MLP C-index")
    axes[1].set_xlabel("epoch")
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(os.path.join(output_dir, "mlp_training_validation.png"), dpi=150)
    plt.show()
    print("Saved mlp_training_validation.png and mlp_training_history.csv", flush=True)


def _record_mlp_epoch_history(
    network,
    train_tensor,
    val_tensor,
    norm_train_y: np.ndarray,
    norm_val_y: np.ndarray,
    train_targets: pd.DataFrame,
    val_targets: pd.DataFrame,
    epoch_number: int,
    history: Dict[str, List[float]],
) -> None:
    """Append one epoch's train/val MSE loss and Harrell C-index to history."""
    network.eval()
    with torch.no_grad():
        pred_train = network(train_tensor).squeeze(-1).numpy()
        pred_val = network(val_tensor).squeeze(-1).numpy()
    history["epoch"].append(epoch_number)
    history["train_loss"].append(float(((pred_train - norm_train_y) ** 2).mean()))
    history["val_loss"].append(float(((pred_val - norm_val_y) ** 2).mean()))
    history["train_c"].append(_score_predictions(train_targets, -pred_train))
    history["val_c"].append(_score_predictions(val_targets, -pred_val))


def _prepare_mlp_curve_tensors(
    master_train: pd.DataFrame,
    y_survival: pd.DataFrame,
    cv_splits: Sequence[Tuple[np.ndarray, np.ndarray]],
    experiment_results: Dict[str, dict],
):
    """Preprocess split 0 for MLP curve diagnostics without positional .iloc."""
    train_pos, val_pos = cv_splits[0]
    train_frame, val_frame = _slice_by_positions(master_train, train_pos), _slice_by_positions(master_train, val_pos)
    train_targets, val_targets = _slice_by_positions(y_survival, train_pos), _slice_by_positions(y_survival, val_pos)
    best_params = experiment_results.get(mlp_name, {}).get("Best_Params", {})
    prep_kwargs = {k.replace("preprocessor__", ""): v for k, v in best_params.items() if k.startswith("preprocessor__")}
    preprocessor = SurvivalPreprocessor(**prep_kwargs)
    transformed_train = preprocessor.fit_transform(train_frame, train_targets)
    transformed_val = preprocessor.transform(val_frame)
    feature_cols = [col for col in transformed_train.columns if col.startswith(scaled_feature_prefix)]
    train_matrix = np.nan_to_num(transformed_train[feature_cols].to_numpy(dtype=np.float32))
    val_matrix = np.nan_to_num(transformed_val[feature_cols].to_numpy(dtype=np.float32))
    y_train, _ = build_survival_regression_target(train_targets, "censor_adjusted_log_time", 180.0)
    y_val, _ = build_survival_regression_target(val_targets, "censor_adjusted_log_time", 180.0)
    target_mean, target_std = float(y_train.mean()), float(y_train.std() or 1.0)
    norm_train_y = ((y_train - target_mean) / target_std).astype(np.float32)
    norm_val_y = ((y_val - target_mean) / target_std).astype(np.float32)
    return train_matrix, val_matrix, norm_train_y, norm_val_y, train_targets, val_targets


def run_mlp_training_validation_curves(
    master_train: pd.DataFrame,
    y_survival: pd.DataFrame,
    cv_splits: Sequence[Tuple[np.ndarray, np.ndarray]],
    experiment_results: Dict[str, dict],
    n_epochs: int = 50,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> None:
    """Run diagnostic per-epoch train/val loss and C-index curves for the PyTorch MLP."""
    train_matrix, val_matrix, norm_train_y, norm_val_y, train_targets, val_targets = _prepare_mlp_curve_tensors(
        master_train, y_survival, cv_splits, experiment_results,
    )
    torch.manual_seed(int(random_state))
    network = _build_mlp_network(train_matrix.shape[1], (256, 128), dropout_rate=0.1)
    optimizer = torch.optim.AdamW(network.parameters(), lr=0.001, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=int(n_epochs))
    train_tensor, target_tensor, val_tensor = torch.tensor(train_matrix), torch.tensor(norm_train_y), torch.tensor(val_matrix)
    generator = np.random.default_rng(int(random_state))
    history: Dict[str, List[float]] = {"epoch": [], "train_loss": [], "val_loss": [], "train_c": [], "val_c": []}
    for epoch_index in range(int(n_epochs)):
        network.train()
        permutation = generator.permutation(len(train_matrix))
        for start in range(0, len(train_matrix), 256):
            batch_idx = torch.tensor(permutation[start:start + 256])
            optimizer.zero_grad()
            nn.MSELoss()(network(train_tensor[batch_idx]).squeeze(-1), target_tensor[batch_idx]).backward()
            optimizer.step()
        scheduler.step()
        _record_mlp_epoch_history(network, train_tensor, val_tensor, norm_train_y, norm_val_y, train_targets, val_targets, epoch_index + 1, history)
    _plot_mlp_history(history, _output_directory())
