"""Reusable data loading, feature-family mapping, and sentinel scanning utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import pandas as pd

try:
    from src.config import (
        DEFAULT_DATA_SEARCH_PATHS,
        DEFAULT_FALLBACK_FEATURE_FAMILY,
        DEFAULT_SENTINEL_NUMBERS,
        DEFAULT_SENTINEL_STRINGS,
        FEATURE_GROUP_RULES,
        SUPP_TABLES,
    )
except ModuleNotFoundError:
    from config import (
        DEFAULT_DATA_SEARCH_PATHS,
        DEFAULT_FALLBACK_FEATURE_FAMILY,
        DEFAULT_SENTINEL_NUMBERS,
        DEFAULT_SENTINEL_STRINGS,
        FEATURE_GROUP_RULES,
        SUPP_TABLES,
    )


def resolve_data_dir(
    data_dir: Path | str | None = None,
    search_paths: Sequence[Path | str] = DEFAULT_DATA_SEARCH_PATHS,
) -> Path:
    """Resolve the competition data directory from an explicit path or ordered candidate paths."""
    if data_dir is not None:
        explicit_path = Path(data_dir)
        if explicit_path.exists():
            return explicit_path.resolve()
        raise FileNotFoundError(f"Explicit data directory does not exist: {explicit_path}")

    for candidate in search_paths:
        candidate_path = Path(candidate)
        if candidate_path.exists():
            return candidate_path.resolve()

    raise FileNotFoundError(f"Could not locate data directory in search_paths={list(search_paths)}.")


def load_all_tables(
    data_dir: Path | str,
    supplementary_tables: Sequence[str] = SUPP_TABLES,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, pd.DataFrame], Dict[str, pd.DataFrame]]:
    """Load train, test, sample_submission, and all supplementary CSV tables."""
    root_dir = Path(data_dir)
    train_frame = pd.read_csv(root_dir / "train.csv")
    test_frame = pd.read_csv(root_dir / "test.csv")
    sample_submission = pd.read_csv(root_dir / "sample_submission.csv")

    train_supplementary = {
        table_name: pd.read_csv(root_dir / "train" / f"{table_name}.csv")
        for table_name in supplementary_tables
    }
    test_supplementary = {
        table_name: pd.read_csv(root_dir / "test" / f"{table_name}.csv")
        for table_name in supplementary_tables
    }
    return train_frame, test_frame, sample_submission, train_supplementary, test_supplementary


def classify_feature_column(
    column_name: str,
    group_rules: Sequence[Tuple[str, frozenset[str], Tuple[str, ...]]] = FEATURE_GROUP_RULES,
    fallback_family: str = DEFAULT_FALLBACK_FEATURE_FAMILY,
) -> str:
    """Assign a single column name to its configured clinical feature family."""
    for family_name, exact_columns, prefixes in group_rules:
        if column_name in exact_columns or (prefixes and column_name.startswith(prefixes)):
            return family_name
    return fallback_family


def get_feature_groups(
    columns: Iterable[str],
    group_rules: Sequence[Tuple[str, frozenset[str], Tuple[str, ...]]] = FEATURE_GROUP_RULES,
    fallback_family: str = DEFAULT_FALLBACK_FEATURE_FAMILY,
) -> Dict[str, List[str]]:
    """Group column names into clinically meaningful feature families defined in config."""
    grouped: Dict[str, List[str]] = {family_name: [] for family_name, _, _ in group_rules}
    grouped.setdefault(fallback_family, [])
    for column_name in columns:
        family_name = classify_feature_column(column_name, group_rules=group_rules, fallback_family=fallback_family)
        grouped[family_name].append(column_name)
    return grouped


def scan_hidden_nulls(
    dataframe: pd.DataFrame,
    sentinel_strings: Iterable[str] = DEFAULT_SENTINEL_STRINGS,
    sentinel_numbers: Iterable[float] = DEFAULT_SENTINEL_NUMBERS,
) -> pd.DataFrame:
    """Detect user-configurable sentinel encodings across string and numeric columns."""
    normalized_strings = {str(token).strip().lower() for token in sentinel_strings}
    numeric_sentinels = set(sentinel_numbers)
    findings = []

    for column_name in dataframe.columns:
        series = dataframe[column_name]
        if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
            cleaned = series.dropna().astype(str).str.strip()
            matched = cleaned.loc[cleaned.str.lower().isin(normalized_strings)]
        elif pd.api.types.is_numeric_dtype(series):
            numeric_values = series.dropna()
            matched = numeric_values.loc[numeric_values.isin(numeric_sentinels)]
        else:
            continue

        if not matched.empty:
            findings.append(
                {
                    "column": column_name,
                    "dtype": str(series.dtype),
                    "sentinel_count": int(len(matched)),
                    "sentinel_pct": round(100.0 * len(matched) / max(1, len(dataframe)), 2),
                    "examples": matched.value_counts().head(5).to_dict(),
                }
            )

    return pd.DataFrame(findings)
