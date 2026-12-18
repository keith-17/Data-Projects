"""eda_data_utils.py — Two-tier Polars-backed data store, compute profiles, and macro scan engine for Numerai v6.0 Unity EDA."""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from functools import partial
import gc
import json
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union
import warnings

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.stattools import acf as statsmodels_acf, pacf as statsmodels_pacf

try:
    import polars as pl
    POLARS_AVAILABLE = True
except ImportError:
    pl = None  # type: ignore[assignment]
    POLARS_AVAILABLE = False

try:
    from numerai_tools.scoring import numerai_corr
    NUMERAI_TOOLS_AVAILABLE = True
except ImportError:
    numerai_corr = None  # type: ignore[assignment]
    NUMERAI_TOOLS_AVAILABLE = False

try:
    from data_utils import (
        FORBIDDEN_FEATURE_COLS,
        KAGGLE_DATASET_SLUG,
        _acquire_dataset_root,
        _build_unified_era_mapping,
        _find_local_contribution_file,
        _resolve_numerai_paths,
        _resolve_workspace_root,
        _scan_parquet_polars,
    )
    from quant_utils import (
        cluster_features_onc,
        compute_drawdown_and_tuw,
        compute_lo_adjusted_sharpe,
    )
    from utils import (
        NumeraiExtractions,
        check_memory_budget,
        compute_eda_era_stationarity,
        compute_feature_exposure,
        get_available_memory_bytes,
        get_tf_backend,
    )
except ImportError:
    from .data_utils import (
        FORBIDDEN_FEATURE_COLS,
        KAGGLE_DATASET_SLUG,
        _acquire_dataset_root,
        _build_unified_era_mapping,
        _find_local_contribution_file,
        _resolve_numerai_paths,
        _resolve_workspace_root,
        _scan_parquet_polars,
    )
    from .quant_utils import (
        cluster_features_onc,
        compute_drawdown_and_tuw,
        compute_lo_adjusted_sharpe,
    )
    from .utils import (
        NumeraiExtractions,
        check_memory_budget,
        compute_eda_era_stationarity,
        compute_feature_exposure,
        get_available_memory_bytes,
        get_tf_backend,
    )


UNITY_RPG_GROUPS: Tuple[str, ...] = (
    "constitution",
    "charisma",
    "wisdom",
    "dexterity",
    "strength",
    "endurance",
    "agility",
    "intelligence",
)

BENCHMARK_CANDIDATE_FILES: Tuple[Tuple[str, str], ...] = (
    ("validation_benchmark_models.parquet", "lgbm_jupiter_60"),
    ("validation_example_preds.parquet", "signal"),
)


# ---------------------------------------------------------------------------
# 1. Hardware & Compute Profile Detection (Laptop vs. Kaggle)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ComputeProfile:
    """Adaptive resource limits separating Tier 1 micro-slices from Tier 2 macro-scale compute."""

    mode: str
    is_kaggle: bool
    cpu_count: int
    available_ram_gb: float
    has_gpu: bool
    micro_default_eras: int
    micro_max_rows: int
    micro_default_feature_set: str
    micro_max_features: int
    macro_era_batch_size: int
    macro_max_workers: int
    macro_default_feature_set: str
    macro_default_era_stride: int
    memory_guard_min_free_gb: float
    lru_cache_entries: int

    def to_summary_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable summary dictionary of this compute profile."""
        return asdict(self)


def _detect_kaggle_runtime() -> bool:
    """Return True when running inside a Kaggle notebook container."""
    return (
        Path("/kaggle/input").is_dir()
        or Path("/kaggle/working").is_dir()
        or bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE"))
    )


def detect_compute_profile(
    mode: str = "auto",
    *,
    available_ram_gb: Optional[float] = None,
    probe_gpu: bool = True,
) -> ComputeProfile:
    """Auto-detect laptop vs. Kaggle compute resources and build safe Tier 1 / Tier 2 budgets."""
    is_kaggle = _detect_kaggle_runtime()
    cpu_count = max(1, int(os.cpu_count() or 2))

    if available_ram_gb is not None:
        ram_gb = max(1.0, float(available_ram_gb))
    else:
        avail_bytes = get_available_memory_bytes()
        ram_gb = float(avail_bytes) / float(1024 ** 3) if avail_bytes is not None else (24.0 if is_kaggle else 8.0)

    has_gpu = bool(probe_gpu and (get_tf_backend() is not None))
    clean_mode = str(mode or "auto").strip().lower()
    if clean_mode == "auto":
        resolved_mode = "kaggle" if (is_kaggle or ram_gb >= 18.0) else "laptop"
    elif clean_mode in ("kaggle", "laptop"):
        resolved_mode = clean_mode
    else:
        raise ValueError(f"Unsupported compute profile mode {mode!r}; expected 'auto', 'laptop', or 'kaggle'.")

    if resolved_mode == "kaggle":
        return ComputeProfile(
            mode="kaggle",
            is_kaggle=is_kaggle,
            cpu_count=cpu_count,
            available_ram_gb=round(ram_gb, 2),
            has_gpu=has_gpu,
            micro_default_eras=40,
            micro_max_rows=100_000,
            micro_default_feature_set="small",
            micro_max_features=120,
            macro_era_batch_size=60,
            macro_max_workers=min(8, max(2, cpu_count)),
            macro_default_feature_set="all",
            macro_default_era_stride=1,
            memory_guard_min_free_gb=3.0,
            lru_cache_entries=10,
        )

    return ComputeProfile(
        mode="laptop",
        is_kaggle=is_kaggle,
        cpu_count=cpu_count,
        available_ram_gb=round(ram_gb, 2),
        has_gpu=has_gpu,
        micro_default_eras=16,
        micro_max_rows=25_000,
        micro_default_feature_set="small",
        micro_max_features=60,
        macro_era_batch_size=24,
        macro_max_workers=min(4, max(1, cpu_count // 2)),
        macro_default_feature_set="medium",
        macro_default_era_stride=4,
        memory_guard_min_free_gb=2.0,
        lru_cache_entries=6,
    )


# ---------------------------------------------------------------------------
# 2. Feature Group Parsing & Memory Estimation Helpers
# ---------------------------------------------------------------------------

def classify_unity_feature_group(feature_name: str, signals_set: set[str]) -> str:
    """Assign a Numerai v6.0 feature column to its RPG thematic group or `'signals'`/`'other'`."""
    clean_name = str(feature_name)
    if clean_name in signals_set:
        return "signals"
    lowered = clean_name.lower()
    for group_name in UNITY_RPG_GROUPS:
        if lowered.startswith(f"feature_{group_name}_"):
            return group_name
    if lowered.endswith("_factor") or "country_ranknorm" in lowered:
        return "signals"
    return "other"


def extract_unity_feature_groups(
    feature_metadata: Mapping[str, Any],
    available_features: Sequence[str],
    *,
    exclude_non_numeric: Sequence[str] = ("feature_country",),
) -> Dict[str, List[str]]:
    """Build ordered `group_name -> [feature_cols]` mapping for Numerai v6.0 Unity features."""
    excluded = {str(col) for col in exclude_non_numeric}
    raw_sets = feature_metadata.get("feature_sets", {}) if isinstance(feature_metadata, Mapping) else {}
    signals_raw = raw_sets.get("signals", []) if isinstance(raw_sets, Mapping) else []
    signals_set = {str(c) for c in signals_raw if str(c) not in excluded}

    groups: Dict[str, List[str]] = {}
    for col in available_features:
        col_str = str(col)
        if col_str in excluded or col_str in FORBIDDEN_FEATURE_COLS or col_str.startswith("target"):
            continue
        group_name = classify_unity_feature_group(col_str, signals_set)
        groups.setdefault(group_name, []).append(col_str)
    return dict(sorted(groups.items(), key=_feature_group_sort_key))


def _feature_group_sort_key(item: Tuple[str, List[str]]) -> Tuple[int, str]:
    """Deterministic ordering placing RPG groups and signals ahead of `'other'`."""
    group_name, cols = item
    if group_name == "signals":
        return (1, group_name)
    if group_name == "other":
        return (2, group_name)
    return (0, f"{-len(cols):06d}_{group_name}")


def estimate_slice_memory_mb(
    n_rows: int,
    n_int8_features: int,
    n_float_features: int = 0,
    n_targets: int = 1,
) -> float:
    """Estimate in-memory Pandas footprint (MB) for a candidate slice including metadata overhead."""
    rows = max(0, int(n_rows))
    bytes_per_row = (
        max(0, int(n_int8_features)) * 1
        + max(0, int(n_float_features)) * 4
        + max(1, int(n_targets)) * 4
        + 48  # era, date, numerai_ticker, feature_country, data_type pointers
    )
    return float(rows * bytes_per_row) / float(1024 ** 2)


def _is_arrow_string_type(arrow_type: Any) -> bool:
    """Return True if a PyArrow field type represents string/categorical text."""
    type_str = str(arrow_type).lower()
    return ("string" in type_str) or ("utf8" in type_str) or ("dictionary" in type_str)


def _is_arrow_float_type(arrow_type: Any) -> bool:
    """Return True if a PyArrow field type represents floating-point values."""
    type_str = str(arrow_type).lower()
    return ("float" in type_str) or ("double" in type_str)


def _is_constant_array(values: np.ndarray) -> bool:
    """Return True when a 1D array has fewer than 2 finite elements or zero variance."""
    finite = values[np.isfinite(values)]
    if len(finite) < 2:
        return True
    return bool(float(np.std(finite)) <= 1e-12)


def _safe_pearson_corr_matrix(X_mat: np.ndarray, y_vec: np.ndarray) -> np.ndarray:
    """Vectorized Pearson correlation between every column of `X_mat` and 1D vector `y_vec`."""
    n_rows, n_cols = X_mat.shape
    if n_rows < 3 or n_cols == 0:
        return np.zeros(n_cols, dtype=np.float64)
    y_finite = np.isfinite(y_vec)
    if int(np.sum(y_finite)) < 3:
        return np.zeros(n_cols, dtype=np.float64)
    y_clean = y_vec[y_finite].astype(np.float64, copy=False)
    y_centered = y_clean - float(np.mean(y_clean))
    y_norm = float(np.linalg.norm(y_centered))
    if y_norm <= 1e-12:
        return np.zeros(n_cols, dtype=np.float64)

    x_sub = X_mat[y_finite].astype(np.float64, copy=False)
    col_means = np.nanmean(x_sub, axis=0)
    col_means = np.where(np.isfinite(col_means), col_means, 0.0)
    x_filled = np.where(np.isfinite(x_sub), x_sub, col_means[None, :])
    x_centered = x_filled - col_means[None, :]
    x_norms = np.linalg.norm(x_centered, axis=0)
    denom = x_norms * y_norm
    numer = x_centered.T @ y_centered
    out = np.zeros(n_cols, dtype=np.float64)
    valid = denom > 1e-12
    out[valid] = numer[valid] / denom[valid]
    return np.where(np.isfinite(out), out, 0.0)


def _safe_numerai_corr_matrix(X_mat: np.ndarray, y_vec: np.ndarray, col_names: Sequence[str]) -> np.ndarray:
    """Compute official `numerai_corr` across columns with clean Pearson fallback when unavailable."""
    if not NUMERAI_TOOLS_AVAILABLE or numerai_corr is None or len(col_names) == 0:
        return _safe_pearson_corr_matrix(X_mat, y_vec)
    y_finite = np.isfinite(y_vec)
    if int(np.sum(y_finite)) < 4:
        return np.zeros(len(col_names), dtype=np.float64)
    y_sub = pd.Series(y_vec[y_finite], dtype=np.float64)
    if _is_constant_array(y_sub.to_numpy(dtype=np.float64)):
        return np.zeros(len(col_names), dtype=np.float64)
    x_sub = pd.DataFrame(X_mat[y_finite].astype(np.float64, copy=False), columns=list(col_names))
    x_sub = x_sub.fillna(x_sub.mean()).fillna(0.0)
    try:
        scores = numerai_corr(x_sub, y_sub)
        arr = scores.reindex(list(col_names)).to_numpy(dtype=np.float64)
        return np.where(np.isfinite(arr), arr, 0.0)
    except Exception:
        return _safe_pearson_corr_matrix(X_mat, y_vec)


# ---------------------------------------------------------------------------
# 3. Lazy Polars Parquet Store (Zero-Copy Metadata + Pushdown Micro-Slices)
# ---------------------------------------------------------------------------

class NumeraiParquetStore:
    """Lazy metadata catalog and predicate-pushdown Parquet slice loader for Numerai v6.0 Unity."""

    def __init__(
        self,
        *,
        data_version: str = "v6.0",
        data_folder: str = "data_folder",
        kaggle_dataset: str = KAGGLE_DATASET_SLUG,
        workspace_root: Optional[Any] = None,
        auto_download: bool = False,
        use_numerapi_fallback: bool = False,
        primary_target: str = "target",
        max_cache_entries: int = 8,
    ):
        self.data_version = str(data_version)
        self.data_folder = str(data_folder)
        self.kaggle_dataset = str(kaggle_dataset)
        self.workspace_dir = _resolve_workspace_root(workspace_root)
        self.primary_target = str(primary_target)
        self.max_cache_entries = max(1, int(max_cache_entries))
        self._slice_cache: OrderedDict[str, pd.DataFrame] = OrderedDict()

        self.data_root = _acquire_dataset_root(
            self.data_version,
            self.data_folder,
            self.kaggle_dataset,
            self.workspace_dir,
            auto_download=auto_download,
            use_numerapi_fallback=use_numerapi_fallback,
        )
        self.train_path, self.validation_path, self.features_path = _resolve_numerai_paths(self.data_root)
        self.benchmark_files = self._discover_benchmark_files()
        self.feature_metadata = self._load_feature_metadata()
        self._inspect_schemas()
        self._build_metadata_index()

    def _discover_benchmark_files(self) -> Dict[str, Tuple[Path, str]]:
        """Locate optional `validation_benchmark_models.parquet` and `validation_example_preds.parquet`."""
        found: Dict[str, Tuple[Path, str]] = {}
        for filename, default_col in BENCHMARK_CANDIDATE_FILES:
            hit = _find_local_contribution_file(
                filename,
                self.data_root,
                self.workspace_dir,
                self.data_folder,
            )
            if hit is not None and hit.is_file():
                pf = pq.ParquetFile(hit)
                names = pf.schema_arrow.names
                pred_col = default_col if default_col in names else next(
                    (c for c in names if c not in ("numerai_ticker", "date", "era", "id", "data_type")),
                    default_col,
                )
                found[pred_col] = (hit, pred_col)
        return found

    def _load_feature_metadata(self) -> Dict[str, Any]:
        """Read `features.json` metadata dictionary."""
        with self.features_path.open("r", encoding="utf-8") as handle:
            return dict(json.load(handle))

    def _inspect_schemas(self) -> None:
        """Inspect train and validation Parquet schemas without materializing feature columns."""
        train_pf = pq.ParquetFile(self.train_path)
        val_pf = pq.ParquetFile(self.validation_path)
        self.train_total_rows = int(train_pf.metadata.num_rows)
        self.val_total_rows = int(val_pf.metadata.num_rows)
        self.train_schema_cols = list(train_pf.schema_arrow.names)
        self.val_schema_cols = list(val_pf.schema_arrow.names)
        common_cols = set(self.train_schema_cols) & set(self.val_schema_cols)

        self.key_col = "era" if ("era" in common_cols) else "date"
        self.has_date = "date" in common_cols
        self.has_ticker = "numerai_ticker" in common_cols
        self.has_country = "feature_country" in common_cols
        self.has_data_type = "data_type" in common_cols

        self.available_targets = [
            str(t)
            for t in self.feature_metadata.get("targets", [])
            if str(t) in common_cols
        ]
        if not self.available_targets:
            self.available_targets = [c for c in self.train_schema_cols if c.startswith("target") and c in common_cols]
        if self.primary_target not in self.available_targets and self.available_targets:
            self.primary_target = self.available_targets[0]

        raw_sets = self.feature_metadata.get("feature_sets", {})
        self.feature_sets: Dict[str, List[str]] = {}
        self.float_features: set[str] = set()
        self.string_features: set[str] = set()
        for col in common_cols:
            arrow_type = train_pf.schema_arrow.field(col).type
            if _is_arrow_string_type(arrow_type):
                self.string_features.add(col)
            elif _is_arrow_float_type(arrow_type):
                self.float_features.add(col)

        for set_name, cols in raw_sets.items():
            if not isinstance(cols, list):
                continue
            cleaned = [
                str(c)
                for c in cols
                if str(c) in common_cols
                and str(c) not in FORBIDDEN_FEATURE_COLS
                and not str(c).startswith("target")
                and str(c) not in self.string_features
            ]
            if cleaned:
                self.feature_sets[str(set_name)] = cleaned

        all_numeric = self.feature_sets.get("all")
        if not all_numeric:
            all_numeric = sorted(
                c
                for c in common_cols
                if c.startswith("feature") and c not in self.string_features and c not in FORBIDDEN_FEATURE_COLS
            )
            self.feature_sets["all"] = all_numeric
        self.all_numeric_features = list(all_numeric)
        self.feature_groups = extract_unity_feature_groups(
            self.feature_metadata,
            self.all_numeric_features,
            exclude_non_numeric=tuple(self.string_features),
        )

    def _metadata_columns_for_split(self, split_label: str) -> List[str]:
        """Return lightweight metadata column list present in `split_label`."""
        schema_cols = self.train_schema_cols if split_label == "train" else self.val_schema_cols
        meta_cols = [self.key_col]
        for optional_col in ("date", "data_type", "numerai_ticker", "feature_country", self.primary_target):
            if optional_col not in meta_cols and optional_col in schema_cols:
                meta_cols.append(optional_col)
        return meta_cols

    def _scan_split_metadata_polars(self, path: Path, split_label: str) -> Any:
        """Scan only lightweight metadata columns as a Polars DataFrame without converting 7M rows to Pandas."""
        meta_cols = self._metadata_columns_for_split(split_label)
        lf = _scan_parquet_polars(path)
        if split_label == "validation" and "data_type" in meta_cols:
            lf = lf.filter(pl.col("data_type").cast(pl.Utf8).str.to_lowercase() != "live")
        return lf.select(meta_cols).with_columns(pl.lit(split_label).alias("split")).collect()

    def _scan_split_metadata_pandas(self, path: Path, split_label: str) -> pd.DataFrame:
        """Pandas fallback metadata reader when Polars is unavailable."""
        meta_cols = self._metadata_columns_for_split(split_label)
        meta_df = pd.read_parquet(path, columns=meta_cols)
        if split_label == "validation" and "data_type" in meta_cols:
            meta_df = meta_df.loc[meta_df["data_type"].astype(str).str.lower() != "live"].copy()
        meta_df["split"] = split_label
        return meta_df

    def _build_metadata_index(self) -> None:
        """Build lightweight era/country/ticker summary tables without reading any of the 1,040 features."""
        if POLARS_AVAILABLE and pl is not None:
            self._build_metadata_index_polars()
        else:
            self._build_metadata_index_pandas()

    def _build_metadata_index_polars(self) -> None:
        """Native multi-threaded Polars metadata aggregation (~1s and <100 MB on full 7M-row v6.0 Unity)."""
        train_pl = self._scan_split_metadata_polars(self.train_path, "train")
        val_pl = self._scan_split_metadata_polars(self.validation_path, "validation")

        key_to_era, era_is_native_int, key_order_matches = _build_unified_era_mapping(
            train_pl.get_column(self.key_col).unique(),
            val_pl.get_column(self.key_col).unique(),
            key_col=self.key_col,
        )
        self.key_to_era = {k: int(v) for k, v in key_to_era.items()}
        self.era_is_native_int = bool(era_is_native_int)
        self.key_order_matches_era_order = bool(key_order_matches)
        self.era_to_key: Dict[int, Any] = {int(era_id): raw_k for raw_k, era_id in self.key_to_era.items()}

        if era_is_native_int and self.key_col == "era":
            era_expr = pl.col("era").cast(pl.Int32).alias("era")
        else:
            era_expr = pl.col(self.key_col).replace_strict(self.key_to_era, return_dtype=pl.Int32).alias("era")

        train_pl = train_pl.with_columns(era_expr)
        val_pl = val_pl.with_columns(era_expr)
        self.train_eras = sorted(int(e) for e in train_pl.get_column("era").drop_nulls().unique().to_list())
        self.val_eras = sorted(int(e) for e in val_pl.get_column("era").drop_nulls().unique().to_list())
        self.all_eras = sorted(set(self.train_eras) | set(self.val_eras))
        self.train_val_boundary_era = int(self.val_eras[0]) if self.val_eras else int(self.all_eras[-1])

        common_meta_cols = [c for c in train_pl.columns if c in val_pl.columns]
        combined_pl = pl.concat([train_pl.select(common_meta_cols), val_pl.select(common_meta_cols)], how="vertical")
        self.total_rows = int(len(combined_pl))

        era_aggs: List[Any] = [
            pl.len().alias("rows"),
            pl.col("split").first().alias("split"),
        ]
        if "date" in common_meta_cols:
            era_aggs.append(pl.col("date").cast(pl.Utf8).first().alias("date"))
        if "numerai_ticker" in common_meta_cols:
            era_aggs.append(pl.col("numerai_ticker").n_unique().alias("n_tickers"))
        if "feature_country" in common_meta_cols:
            era_aggs.append(pl.col("feature_country").n_unique().alias("n_countries"))
        if self.primary_target in common_meta_cols:
            t_col = pl.col(self.primary_target).cast(pl.Float64, strict=False)
            era_aggs.append(t_col.filter(t_col.is_finite()).len().alias("target_non_null"))
            era_aggs.append(t_col.filter(t_col.is_finite()).mean().alias("target_mean"))

        era_summary = combined_pl.group_by("era").agg(era_aggs).sort("era").to_pandas()
        if "target_non_null" in era_summary.columns:
            era_summary["target_null_pct"] = (
                (1.0 - (era_summary["target_non_null"] / era_summary["rows"].clip(lower=1))) * 100.0
            ).round(2)
        if "date" not in era_summary.columns:
            era_summary["date"] = era_summary["era"].astype(str)
        self.era_index_df = era_summary.sort_values("era", kind="stable").reset_index(drop=True)
        self.era_to_date: Dict[int, str] = dict(
            zip(self.era_index_df["era"].astype(int).tolist(), self.era_index_df["date"].astype(str).tolist())
        )

        if "feature_country" in common_meta_cols:
            c_clean = pl.col("feature_country").cast(pl.Utf8).fill_null("UNKNOWN").alias("feature_country")
            c_pl = combined_pl.select(["era", "split", c_clean])
            c_tot = c_pl.group_by("feature_country").agg(pl.len().alias("rows")).sort("rows", descending=True).to_pandas()
            self.country_counts = pd.Series(c_tot["rows"].to_numpy(dtype=np.int64), index=c_tot["feature_country"].tolist())
            self.countries = self.country_counts.index.tolist()
            self.era_country_counts_df = (
                c_pl.group_by(["era", "split", "feature_country"])
                .agg(pl.len().alias("rows"))
                .sort(["era", "split", "feature_country"])
                .to_pandas()
            )
        else:
            self.country_counts = pd.Series(dtype=np.int64)
            self.countries = []
            self.era_country_counts_df = pd.DataFrame(columns=["era", "split", "feature_country", "rows"])

        if "numerai_ticker" in common_meta_cols:
            tk_aggs: List[Any] = [
                pl.col("era").n_unique().alias("n_eras"),
                pl.col("era").min().alias("first_era"),
                pl.col("era").max().alias("last_era"),
            ]
            if "feature_country" in common_meta_cols:
                tk_aggs.append(pl.col("feature_country").cast(pl.Utf8).first().alias("country"))
            self.ticker_index_df = (
                combined_pl.group_by("numerai_ticker")
                .agg(tk_aggs)
                .sort(["n_eras", "last_era"], descending=[True, True])
                .to_pandas()
            )
            self.top_tickers = self.ticker_index_df["numerai_ticker"].head(500).astype(str).tolist()
        else:
            self.ticker_index_df = pd.DataFrame(columns=["numerai_ticker", "n_eras", "first_era", "last_era"])
            self.top_tickers = []

        del train_pl, val_pl, combined_pl
        gc.collect()

    def _build_metadata_index_pandas(self) -> None:
        """Pandas fallback metadata indexer when Polars is not installed."""
        train_meta = self._scan_split_metadata_pandas(self.train_path, "train")
        val_meta = self._scan_split_metadata_pandas(self.validation_path, "validation")

        all_keys = sorted(set(train_meta[self.key_col].dropna().unique()) | set(val_meta[self.key_col].dropna().unique()))
        if self.key_col == "era" and pd.to_numeric(pd.Series(all_keys), errors="coerce").notna().all():
            self.key_to_era = {k: int(k) for k in all_keys}
            self.era_is_native_int = True
        else:
            self.key_to_era = {k: int(idx + 1) for idx, k in enumerate(all_keys)}
            self.era_is_native_int = False
        self.key_order_matches_era_order = True
        self.era_to_key = {int(era_id): raw_k for raw_k, era_id in self.key_to_era.items()}

        train_meta["era"] = train_meta[self.key_col].map(self.key_to_era).astype(np.int32)
        val_meta["era"] = val_meta[self.key_col].map(self.key_to_era).astype(np.int32)
        self.train_eras = sorted(int(e) for e in train_meta["era"].dropna().unique())
        self.val_eras = sorted(int(e) for e in val_meta["era"].dropna().unique())
        self.all_eras = sorted(set(self.train_eras) | set(self.val_eras))
        self.train_val_boundary_era = int(self.val_eras[0]) if self.val_eras else int(self.all_eras[-1])

        combined_meta = pd.concat([train_meta, val_meta], ignore_index=True)
        self.total_rows = int(len(combined_meta))

        agg_spec: Dict[str, Tuple[str, str]] = {"rows": ("era", "size"), "split": ("split", "first")}
        if self.has_date:
            agg_spec["date"] = ("date", "first")
        if self.has_ticker:
            agg_spec["n_tickers"] = ("numerai_ticker", "nunique")
        if self.has_country:
            agg_spec["n_countries"] = ("feature_country", "nunique")
        if self.primary_target in combined_meta.columns:
            agg_spec["target_non_null"] = (self.primary_target, "count")
            agg_spec["target_mean"] = (self.primary_target, "mean")

        era_summary = combined_meta.groupby("era", sort=True).agg(**agg_spec).reset_index()
        if "target_non_null" in era_summary.columns:
            era_summary["target_null_pct"] = (
                (1.0 - (era_summary["target_non_null"] / era_summary["rows"].clip(lower=1))) * 100.0
            ).round(2)
        if "date" not in era_summary.columns:
            era_summary["date"] = era_summary["era"].astype(str)
        self.era_index_df = era_summary.sort_values("era", kind="stable").reset_index(drop=True)
        self.era_to_date = dict(
            zip(self.era_index_df["era"].astype(int).tolist(), self.era_index_df["date"].astype(str).tolist())
        )

        if self.has_country:
            country_counts = combined_meta["feature_country"].fillna("UNKNOWN").astype(str).value_counts()
            self.country_counts = country_counts
            self.countries = country_counts.index.tolist()
            self.era_country_counts_df = (
                combined_meta.assign(feature_country=combined_meta["feature_country"].fillna("UNKNOWN").astype(str))
                .groupby(["era", "split", "feature_country"], sort=True)
                .size()
                .rename("rows")
                .reset_index()
            )
        else:
            self.country_counts = pd.Series(dtype=np.int64)
            self.countries = []
            self.era_country_counts_df = pd.DataFrame(columns=["era", "split", "feature_country", "rows"])

        if self.has_ticker:
            ticker_agg: Dict[str, Tuple[str, str]] = {
                "n_eras": ("era", "nunique"),
                "first_era": ("era", "min"),
                "last_era": ("era", "max"),
            }
            if self.has_country:
                ticker_agg["country"] = ("feature_country", "first")
            self.ticker_index_df = (
                combined_meta.groupby("numerai_ticker", sort=False)
                .agg(**ticker_agg)
                .sort_values(["n_eras", "last_era"], ascending=[False, False], kind="stable")
                .reset_index()
            )
            self.top_tickers = self.ticker_index_df["numerai_ticker"].head(500).astype(str).tolist()
        else:
            self.ticker_index_df = pd.DataFrame(columns=["numerai_ticker", "n_eras", "first_era", "last_era"])
            self.top_tickers = []

        del train_meta, val_meta, combined_meta
        gc.collect()

    def available_eras_for_split(self, split: str) -> List[int]:
        """Return sorted era IDs for `'train'`, `'validation'`, or `'both'`."""
        clean_split = str(split or "both").strip().lower()
        if clean_split == "train":
            return list(self.train_eras)
        if clean_split == "validation":
            return list(self.val_eras)
        return list(self.all_eras)

    def resolve_feature_columns(
        self,
        *,
        feature_set: str = "small",
        feature_groups: Optional[Sequence[str]] = None,
        max_features: Optional[int] = None,
    ) -> List[str]:
        """Resolve numeric feature columns filtered by `feature_set`, optional `feature_groups`, and `max_features`."""
        base_cols = list(self.feature_sets.get(str(feature_set), self.all_numeric_features))
        if feature_groups:
            allowed: set[str] = set()
            for grp in feature_groups:
                allowed.update(self.feature_groups.get(str(grp), []))
            filtered = [c for c in base_cols if c in allowed]
            if filtered:
                base_cols = filtered
        if max_features is not None and int(max_features) > 0:
            base_cols = base_cols[: int(max_features)]
        return base_cols

    def preview_slice_budget(
        self,
        *,
        split: str = "validation",
        era_range: Optional[Tuple[int, int]] = None,
        era_stride: int = 1,
        countries: Optional[Sequence[str]] = None,
        tickers: Optional[Sequence[str]] = None,
        feature_cols: Sequence[str] = (),
        target_cols: Sequence[str] = ("target",),
        max_rows: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Compute exact selected era count, estimated row count, and RAM footprint without reading features."""
        split_eras = self.available_eras_for_split(split)
        if era_range is not None and len(era_range) == 2:
            lo, hi = int(min(era_range)), int(max(era_range))
            split_eras = [e for e in split_eras if lo <= e <= hi]
        stride = max(1, int(era_stride))
        selected_eras = split_eras[::stride]

        if countries and not self.era_country_counts_df.empty:
            c_mask = (
                self.era_country_counts_df["era"].isin(selected_eras)
                & self.era_country_counts_df["feature_country"].isin(list(countries))
            )
            if split in ("train", "validation"):
                c_mask &= self.era_country_counts_df["split"] == split
            est_rows = int(self.era_country_counts_df.loc[c_mask, "rows"].sum())
        else:
            e_mask = self.era_index_df["era"].isin(selected_eras)
            if split in ("train", "validation"):
                e_mask &= self.era_index_df["split"] == split
            est_rows = int(self.era_index_df.loc[e_mask, "rows"].sum())

        if tickers:
            est_rows = min(est_rows, max(1, len(selected_eras)) * len(tickers))

        capped_rows = min(est_rows, int(max_rows)) if (max_rows is not None and int(max_rows) > 0) else est_rows
        n_float = sum(1 for c in feature_cols if c in self.float_features)
        n_int8 = max(0, len(feature_cols) - n_float)
        est_mb = estimate_slice_memory_mb(capped_rows, n_int8, n_float, max(1, len(target_cols)))
        avail_bytes = get_available_memory_bytes()
        free_gb = float(avail_bytes) / float(1024 ** 3) if avail_bytes is not None else float("nan")

        return {
            "split": split,
            "selected_eras": selected_eras,
            "n_selected_eras": len(selected_eras),
            "total_eras": len(self.all_eras),
            "est_rows_uncapped": est_rows,
            "est_rows": capped_rows,
            "total_rows": self.total_rows,
            "row_pct": (100.0 * capped_rows / self.total_rows) if self.total_rows else 0.0,
            "era_pct": (100.0 * len(selected_eras) / len(self.all_eras)) if self.all_eras else 0.0,
            "n_features": len(feature_cols),
            "total_features": len(self.all_numeric_features),
            "est_mb": round(est_mb, 2),
            "free_ram_gb": round(free_gb, 2) if np.isfinite(free_gb) else None,
        }

    def _read_split_slice(
        self,
        path: Path,
        split_label: str,
        selected_eras: Sequence[int],
        req_cols: Sequence[str],
        *,
        countries: Optional[Sequence[str]] = None,
        tickers: Optional[Sequence[str]] = None,
        drop_null_target: Optional[str] = None,
    ) -> pd.DataFrame:
        """Read one split's requested eras & columns via Polars predicate/projection pushdown."""
        if not selected_eras:
            return pd.DataFrame()
        schema_set = set(self.train_schema_cols if split_label == "train" else self.val_schema_cols)
        load_cols = list(dict.fromkeys([c for c in req_cols if c in schema_set]))
        if self.key_col not in load_cols and self.key_col in schema_set:
            load_cols.insert(0, self.key_col)

        raw_keys = [self.era_to_key[int(e)] for e in selected_eras if int(e) in self.era_to_key]
        if not raw_keys:
            return pd.DataFrame()

        if POLARS_AVAILABLE and pl is not None:
            lf = _scan_parquet_polars(path)
            schema = lf.collect_schema() if hasattr(lf, "collect_schema") else lf.schema
            key_dtype = schema.get(self.key_col)
            key_series = pl.Series(raw_keys, dtype=key_dtype)
            rhs = key_series.implode() if hasattr(key_series, "implode") else key_series
            pred = pl.col(self.key_col).is_in(rhs)
            if self.key_order_matches_era_order:
                pred = pl.col(self.key_col).is_between(
                    pl.lit(min(raw_keys), dtype=key_dtype),
                    pl.lit(max(raw_keys), dtype=key_dtype),
                ) & pred
            if split_label == "validation" and "data_type" in schema_set:
                pred = pred & (pl.col("data_type").cast(pl.Utf8).str.to_lowercase() != "live")
            if countries and "feature_country" in schema_set:
                c_series = pl.Series([str(c) for c in countries], dtype=pl.Utf8)
                c_rhs = c_series.implode() if hasattr(c_series, "implode") else c_series
                pred = pred & pl.col("feature_country").cast(pl.Utf8).is_in(c_rhs)
            if tickers and "numerai_ticker" in schema_set:
                t_series = pl.Series([str(t) for t in tickers], dtype=pl.Utf8)
                t_rhs = t_series.implode() if hasattr(t_series, "implode") else t_series
                pred = pred & pl.col("numerai_ticker").cast(pl.Utf8).is_in(t_rhs)
            if drop_null_target and drop_null_target in schema_set:
                t_expr = pl.col(drop_null_target)
                pred = pred & t_expr.is_not_null() & t_expr.cast(pl.Float32, strict=False).is_not_nan()

            df = lf.filter(pred).select(load_cols).collect().to_pandas()
        else:
            df = pd.read_parquet(path, columns=load_cols)
            df = df.loc[df[self.key_col].isin(raw_keys)].copy()
            if split_label == "validation" and "data_type" in df.columns:
                df = df.loc[df["data_type"].astype(str).str.lower() != "live"].copy()
            if countries and "feature_country" in df.columns:
                df = df.loc[df["feature_country"].astype(str).isin(list(countries))].copy()
            if tickers and "numerai_ticker" in df.columns:
                df = df.loc[df["numerai_ticker"].astype(str).isin(list(tickers))].copy()
            if drop_null_target and drop_null_target in df.columns:
                df = df.dropna(subset=[drop_null_target]).copy()

        if df.empty:
            return df
        df["era"] = df[self.key_col].map(self.key_to_era).astype(np.int32)
        df["split"] = split_label
        return df

    def _merge_benchmark_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Left-join local validation benchmark/example predictions onto validation rows when available."""
        if df.empty or not self.benchmark_files or not self.has_ticker or not self.has_date:
            return df
        val_mask = df["split"] == "validation"
        if not bool(val_mask.any()):
            return df

        val_dates = sorted(df.loc[val_mask, "date"].astype(str).unique().tolist())
        out_df = df.copy()
        for pred_name, (bench_path, col_name) in self.benchmark_files.items():
            try:
                if POLARS_AVAILABLE and pl is not None:
                    d_ser = pl.Series(val_dates, dtype=pl.Utf8)
                    d_rhs = d_ser.implode() if hasattr(d_ser, "implode") else d_ser
                    b_df = (
                        _scan_parquet_polars(bench_path)
                        .filter(pl.col("date").cast(pl.Utf8).is_in(d_rhs))
                        .select(["numerai_ticker", "date", col_name])
                        .collect()
                        .to_pandas()
                    )
                else:
                    b_df = pd.read_parquet(bench_path, columns=["numerai_ticker", "date", col_name])
                    b_df = b_df.loc[b_df["date"].astype(str).isin(val_dates)].copy()
                if b_df.empty:
                    continue
                bench_col_out = f"benchmark_{pred_name}"
                b_df = b_df.rename(columns={col_name: bench_col_out})
                b_df = b_df.drop_duplicates(subset=["numerai_ticker", "date"])
                out_df = out_df.merge(b_df, how="left", on=["numerai_ticker", "date"])
                out_df[bench_col_out] = pd.to_numeric(out_df[bench_col_out], errors="coerce").astype(np.float32)
            except Exception as exc:
                warnings.warn(f"Could not attach benchmark '{pred_name}': {exc}")
        return out_df

    def load_micro_slice(
        self,
        *,
        split: str = "validation",
        era_range: Optional[Tuple[int, int]] = None,
        era_stride: int = 1,
        countries: Optional[Sequence[str]] = None,
        tickers: Optional[Sequence[str]] = None,
        feature_cols: Optional[Sequence[str]] = None,
        target_cols: Optional[Sequence[str]] = None,
        max_rows: Optional[int] = 40_000,
        drop_null_primary_target: bool = False,
        include_benchmark: bool = True,
        random_state: int = 42,
    ) -> pd.DataFrame:
        """Load a memory-guarded, LRU-cached micro-slice using Polars predicate and column pushdown."""
        chosen_features = list(feature_cols) if feature_cols is not None else self.resolve_feature_columns(feature_set="small", max_features=40)
        chosen_targets = list(target_cols) if target_cols is not None else [self.primary_target]
        chosen_targets = [t for t in chosen_targets if t in self.available_targets] or [self.primary_target]

        budget = self.preview_slice_budget(
            split=split,
            era_range=era_range,
            era_stride=era_stride,
            countries=countries,
            tickers=tickers,
            feature_cols=chosen_features,
            target_cols=chosen_targets,
            max_rows=max_rows,
        )
        est_bytes = int(budget["est_mb"] * (1024 ** 2) * 2.5)
        check_memory_budget(est_bytes, context="NumeraiParquetStore.load_micro_slice")

        cache_key = json.dumps(
            {
                "split": str(split),
                "eras": budget["selected_eras"],
                "countries": sorted(str(c) for c in (countries or ())),
                "tickers": sorted(str(t) for t in (tickers or ())),
                "features": chosen_features,
                "targets": chosen_targets,
                "max_rows": int(max_rows) if max_rows is not None else None,
                "drop_null": bool(drop_null_primary_target),
                "bench": bool(include_benchmark),
                "seed": int(random_state),
            },
            sort_keys=True,
        )
        if cache_key in self._slice_cache:
            self._slice_cache.move_to_end(cache_key)
            return self._slice_cache[cache_key]

        meta_req = [self.key_col]
        for meta_name in ("date", "data_type", "numerai_ticker", "feature_country"):
            if meta_name not in meta_req:
                meta_req.append(meta_name)
        req_cols = list(dict.fromkeys(meta_req + chosen_targets + chosen_features))

        selected_eras = budget["selected_eras"]
        train_era_set = set(self.train_eras)
        val_era_set = set(self.val_eras)
        parts: List[pd.DataFrame] = []
        drop_col = self.primary_target if drop_null_primary_target else None

        if split in ("train", "both"):
            tr_eras = [e for e in selected_eras if e in train_era_set]
            tr_part = self._read_split_slice(
                self.train_path,
                "train",
                tr_eras,
                req_cols,
                countries=countries,
                tickers=tickers,
                drop_null_target=drop_col,
            )
            if not tr_part.empty:
                parts.append(tr_part)

        if split in ("validation", "both"):
            va_eras = [e for e in selected_eras if e in val_era_set]
            va_part = self._read_split_slice(
                self.validation_path,
                "validation",
                va_eras,
                req_cols,
                countries=countries,
                tickers=tickers,
                drop_null_target=drop_col,
            )
            if not va_part.empty:
                parts.append(va_part)

        if not parts:
            return pd.DataFrame()

        df = pd.concat(parts, ignore_index=True)
        if max_rows is not None and int(max_rows) > 0 and len(df) > int(max_rows):
            df = _stratified_era_row_cap(df, max_rows=int(max_rows), era_col="era", random_state=random_state)

        df = df.sort_values(["era", "numerai_ticker"] if "numerai_ticker" in df.columns else ["era"], kind="stable").reset_index(drop=True)
        for t_col in chosen_targets:
            if t_col in df.columns:
                df[t_col] = pd.to_numeric(df[t_col], errors="coerce").astype(np.float32)

        if include_benchmark:
            df = self._merge_benchmark_columns(df)

        self._slice_cache[cache_key] = df
        while len(self._slice_cache) > self.max_cache_entries:
            self._slice_cache.popitem(last=False)
        return df

    def clear_cache(self) -> None:
        """Clear the in-memory micro-slice LRU cache and collect garbage."""
        self._slice_cache.clear()
        gc.collect()


def _stratified_era_row_cap(
    df: pd.DataFrame,
    *,
    max_rows: int,
    era_col: str = "era",
    random_state: int = 42,
) -> pd.DataFrame:
    """Proportionally cap rows across eras so every selected era stays represented for cross-sectional EDA."""
    n_total = len(df)
    if n_total <= max_rows or era_col not in df.columns:
        return df
    rng = np.random.default_rng(int(random_state))
    era_counts = df[era_col].value_counts(sort=False)
    frac = float(max_rows) / float(n_total)
    picked_labels: List[Any] = []
    for era_id, grp in df.groupby(era_col, sort=True):
        target_k = max(5, int(round(len(grp) * frac)))
        target_k = min(len(grp), target_k)
        idx_arr = grp.index.to_numpy()
        if target_k < len(idx_arr):
            chosen = rng.choice(idx_arr, size=target_k, replace=False)
            picked_labels.extend(chosen.tolist())
        else:
            picked_labels.extend(idx_arr.tolist())
    if len(picked_labels) > max_rows:
        picked_labels = rng.choice(np.asarray(picked_labels), size=max_rows, replace=False).tolist()
    return df.loc[picked_labels].copy()


# ---------------------------------------------------------------------------
# 4. Numerai-Specific Statistical EDA Compute Helpers (Pure Functions)
# ---------------------------------------------------------------------------

def compute_slice_hygiene_summary(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    feature_groups: Mapping[str, Sequence[str]],
    *,
    target_col: str = "target",
    era_col: str = "era",
) -> Dict[str, Any]:
    """Compute era sizes, missingness by era & group, bin balance (0..4), country share, and target counts."""
    valid_feats = [c for c in feature_cols if c in df.columns]
    if df.empty or era_col not in df.columns:
        return {
            "era_sizes_df": pd.DataFrame(),
            "missing_by_era_group_df": pd.DataFrame(),
            "bin_distribution_df": pd.DataFrame(),
            "target_distribution_df": pd.DataFrame(),
            "country_distribution_df": pd.DataFrame(),
            "headline": {},
        }

    era_sizes = (
        df.groupby([era_col, "split"] if "split" in df.columns else [era_col], sort=True)
        .size()
        .rename("rows")
        .reset_index()
    )
    if "date" in df.columns:
        era_date_map = df.drop_duplicates(subset=[era_col]).set_index(era_col)["date"].to_dict()
        era_sizes["date"] = era_sizes[era_col].map(era_date_map).astype(str)

    # Missingness by era x feature group (critical for Numerai v5/v6 early-era sparsity)
    group_miss_records: Dict[str, pd.Series] = {}
    for grp_name, grp_cols in feature_groups.items():
        active_grp = [c for c in grp_cols if c in valid_feats]
        if not active_grp:
            continue
        row_miss = df[active_grp].isna().mean(axis=1)
        group_miss_records[grp_name] = row_miss.groupby(df[era_col], sort=True).mean() * 100.0
    missing_by_era_group_df = pd.DataFrame(group_miss_records).sort_index() if group_miss_records else pd.DataFrame()

    # Classic 0..4 bin balance check across int8 features
    int8_feats = [
        c for c in valid_feats
        if pd.api.types.is_integer_dtype(df[c].dtype)
    ]
    bin_counts = np.zeros(5, dtype=np.int64)
    if int8_feats:
        mat = df[int8_feats].to_numpy(copy=False)
        for b_val in range(5):
            bin_counts[b_val] = int(np.sum(mat == b_val))
    total_bins = max(1, int(np.sum(bin_counts)))
    bin_distribution_df = pd.DataFrame({
        "bin": [0, 1, 2, 3, 4],
        "count": bin_counts,
        "pct": np.round(100.0 * bin_counts / float(total_bins), 2),
    })

    # Target distribution
    if target_col in df.columns:
        t_clean = pd.to_numeric(df[target_col], errors="coerce").dropna().round(4)
        t_vc = t_clean.value_counts().sort_index()
        target_distribution_df = pd.DataFrame({
            "target_value": t_vc.index.astype(float),
            "count": t_vc.to_numpy(dtype=np.int64),
            "pct": np.round(100.0 * t_vc.to_numpy(dtype=np.float64) / max(1.0, float(len(t_clean))), 2),
        })
        target_null_pct = float(df[target_col].isna().mean() * 100.0)
    else:
        target_distribution_df = pd.DataFrame(columns=["target_value", "count", "pct"])
        target_null_pct = 100.0

    # Country share
    if "feature_country" in df.columns:
        c_vc = df["feature_country"].fillna("UNKNOWN").astype(str).value_counts().head(20)
        country_distribution_df = pd.DataFrame({
            "country": c_vc.index.tolist(),
            "rows": c_vc.to_numpy(dtype=np.int64),
            "pct": np.round(100.0 * c_vc.to_numpy(dtype=np.float64) / max(1.0, float(len(df))), 2),
        })
    else:
        country_distribution_df = pd.DataFrame(columns=["country", "rows", "pct"])

    overall_feat_miss_pct = float(df[valid_feats].isna().mean().mean() * 100.0) if valid_feats else 0.0
    headline = {
        "n_rows": int(len(df)),
        "n_eras": int(df[era_col].nunique()),
        "n_features": int(len(valid_feats)),
        "n_int8_features": int(len(int8_feats)),
        "n_float_features": int(len(valid_feats) - len(int8_feats)),
        "feature_missing_pct": round(overall_feat_miss_pct, 3),
        "target_null_pct": round(target_null_pct, 3),
        "n_tickers": int(df["numerai_ticker"].nunique()) if "numerai_ticker" in df.columns else 0,
        "n_countries": int(df["feature_country"].nunique()) if "feature_country" in df.columns else 0,
    }
    return {
        "era_sizes_df": era_sizes,
        "missing_by_era_group_df": missing_by_era_group_df,
        "bin_distribution_df": bin_distribution_df,
        "target_distribution_df": target_distribution_df,
        "country_distribution_df": country_distribution_df,
        "headline": headline,
    }


def compute_per_era_feature_corr_matrix(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    *,
    target_col: str = "target",
    era_col: str = "era",
    method: str = "pearson",
) -> pd.DataFrame:
    """Compute an `era × feature` DataFrame of per-era feature-to-target correlations (`'pearson'` or `'numerai'`)."""
    valid_feats = [c for c in feature_cols if c in df.columns]
    if df.empty or not valid_feats or target_col not in df.columns or era_col not in df.columns:
        return pd.DataFrame(columns=valid_feats, dtype=np.float64)

    clean_method = str(method or "pearson").strip().lower()
    use_numerai = clean_method in ("numerai", "numerai_corr", "numerai_mean")
    rows_by_era: Dict[int, np.ndarray] = {}

    for era_key, era_df in df.groupby(era_col, sort=True):
        y_vec = pd.to_numeric(era_df[target_col], errors="coerce").to_numpy(dtype=np.float64, copy=False)
        X_mat = era_df[valid_feats].to_numpy(dtype=np.float64, copy=False)
        if use_numerai:
            rows_by_era[int(era_key)] = _safe_numerai_corr_matrix(X_mat, y_vec, valid_feats)
        else:
            rows_by_era[int(era_key)] = _safe_pearson_corr_matrix(X_mat, y_vec)

    if not rows_by_era:
        return pd.DataFrame(columns=valid_feats, dtype=np.float64)
    era_ids = sorted(rows_by_era.keys())
    matrix = np.vstack([rows_by_era[e] for e in era_ids])
    return pd.DataFrame(matrix, index=pd.Index(era_ids, name=era_col), columns=valid_feats, dtype=np.float64)


def compute_feature_signal_diagnostics(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    feature_groups: Mapping[str, Sequence[str]],
    *,
    target_col: str = "target",
    era_col: str = "era",
    method: str = "pearson",
    adf_top_n: int = 12,
) -> Dict[str, Any]:
    """Compute per-era correlation matrix, mean CORR, Sharpe, Lo (2002) Sharpe, drawdown, and ADF stationarity."""
    per_era_df = compute_per_era_feature_corr_matrix(
        df,
        feature_cols,
        target_col=target_col,
        era_col=era_col,
        method=method,
    )
    if per_era_df.empty:
        return {
            "per_era_corr_df": per_era_df,
            "summary_df": pd.DataFrame(),
            "adf_df": pd.DataFrame(),
        }

    feat_to_group: Dict[str, str] = {}
    for g_name, cols in feature_groups.items():
        for col in cols:
            feat_to_group[str(col)] = str(g_name)

    records: List[Dict[str, Any]] = []
    for col in per_era_df.columns:
        series = per_era_df[col].dropna()
        arr = series.to_numpy(dtype=np.float64)
        mean_c = float(np.mean(arr)) if len(arr) else 0.0
        std_c = float(np.std(arr, ddof=1)) if len(arr) >= 2 else 0.0
        sharpe = (mean_c / std_c) if std_c > 1e-12 else 0.0
        lo_info = compute_lo_adjusted_sharpe(arr)
        dd_info = compute_drawdown_and_tuw(arr if mean_c >= 0.0 else -arr, is_returns=True)
        hit_rate = float(np.mean(arr > 0.0)) if len(arr) else 0.0
        records.append({
            "feature": str(col),
            "group": feat_to_group.get(str(col), "other"),
            "mean_corr": round(mean_c, 5),
            "abs_mean_corr": round(abs(mean_c), 5),
            "std_corr": round(std_c, 5),
            "sharpe": round(sharpe, 4),
            "abs_sharpe": round(abs(sharpe), 4),
            "lo_sharpe": round(float(lo_info["sr_lo"]), 4),
            "max_drawdown": round(float(dd_info["max_drawdown"]), 4),
            "hit_rate_pos": round(hit_rate, 4),
            "n_eras": int(len(arr)),
        })

    summary_df = (
        pd.DataFrame(records)
        .sort_values("abs_mean_corr", ascending=False, kind="stable")
        .reset_index(drop=True)
    )
    top_adf_feats = summary_df["feature"].head(max(1, int(adf_top_n))).tolist()
    adf_df = compute_eda_era_stationarity(df, top_adf_feats, era_col=era_col)
    if not adf_df.empty:
        summary_df = summary_df.merge(adf_df, how="left", on="feature")
    return {
        "per_era_corr_df": per_era_df,
        "summary_df": summary_df,
        "adf_df": adf_df,
    }


def compute_multi_target_and_benchmark_diagnostics(
    df: pd.DataFrame,
    target_cols: Sequence[str],
    feature_cols: Sequence[str],
    *,
    primary_target: str = "target",
    era_col: str = "era",
) -> Dict[str, Any]:
    """Compute cross-target correlation matrix, per-era target nullness, and validation benchmark diagnostics."""
    valid_targets = [t for t in target_cols if t in df.columns]
    if df.empty or not valid_targets:
        return {
            "target_corr_matrix": pd.DataFrame(),
            "target_null_by_era": pd.DataFrame(),
            "benchmark_era_corrs": pd.DataFrame(),
            "benchmark_summary_df": pd.DataFrame(),
        }

    t_frame = df[valid_targets].apply(pd.to_numeric, errors="coerce")
    target_corr_matrix = t_frame.corr(method="pearson").fillna(0.0)
    target_null_by_era = t_frame.isna().groupby(df[era_col], sort=True).mean() * 100.0

    bench_cols = [c for c in df.columns if c.startswith("benchmark_")]
    bench_era_series: Dict[str, pd.Series] = {}
    bench_rows: List[Dict[str, Any]] = []
    if bench_cols and primary_target in df.columns:
        valid_feats = [c for c in feature_cols if c in df.columns][:80]
        for b_col in bench_cols:
            sub = df.dropna(subset=[b_col, primary_target])
            if len(sub) < 10:
                continue
            era_scores: Dict[int, float] = {}
            for era_k, grp in sub.groupby(era_col, sort=True):
                y_arr = grp[primary_target].to_numpy(dtype=np.float64)
                p_arr = grp[b_col].to_numpy(dtype=np.float64)
                if len(grp) < 4 or _is_constant_array(y_arr) or _is_constant_array(p_arr):
                    era_scores[int(era_k)] = 0.0
                else:
                    era_scores[int(era_k)] = float(_safe_numerai_corr_matrix(p_arr[:, None], y_arr, [b_col])[0])
            s = pd.Series(era_scores, dtype=np.float64, name=b_col).sort_index()
            bench_era_series[b_col] = s
            arr = s.to_numpy(dtype=np.float64)
            mean_c = float(np.mean(arr)) if len(arr) else 0.0
            std_c = float(np.std(arr, ddof=1)) if len(arr) >= 2 else 0.0
            sr = (mean_c / std_c) if std_c > 1e-12 else 0.0
            lo_sr = float(compute_lo_adjusted_sharpe(arr)["sr_lo"])
            dd = float(compute_drawdown_and_tuw(arr, is_returns=True)["max_drawdown"])
            fe = (
                float(compute_feature_exposure(sub, sub[b_col].to_numpy(), valid_feats, eras=sub[era_col].to_numpy()))
                if valid_feats
                else float("nan")
            )
            bench_rows.append({
                "benchmark": b_col.replace("benchmark_", ""),
                "mean_corr": round(mean_c, 5),
                "sharpe": round(sr, 4),
                "lo_sharpe": round(lo_sr, 4),
                "max_drawdown": round(dd, 4),
                "feature_exposure": round(fe, 4) if np.isfinite(fe) else None,
                "n_eras": int(len(arr)),
            })

    benchmark_era_corrs = pd.DataFrame(bench_era_series).sort_index() if bench_era_series else pd.DataFrame()
    benchmark_summary_df = pd.DataFrame(bench_rows)
    return {
        "target_corr_matrix": target_corr_matrix,
        "target_null_by_era": target_null_by_era,
        "benchmark_era_corrs": benchmark_era_corrs,
        "benchmark_summary_df": benchmark_summary_df,
    }


def compute_feature_group_collinearity_and_drift(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    feature_groups: Mapping[str, Sequence[str]],
    *,
    target_col: str = "target",
    era_col: str = "era",
    max_corr_features: int = 35,
    use_onc: bool = True,
) -> Dict[str, Any]:
    """Compute group-level signal stats, feature collinearity + ONC clusters, and early-vs-late / train-vs-val drift."""
    valid_feats = [c for c in feature_cols if c in df.columns]
    if df.empty or len(valid_feats) < 2:
        return {
            "group_summary_df": pd.DataFrame(),
            "corr_matrix_df": pd.DataFrame(),
            "onc_cluster_map": {},
            "drift_df": pd.DataFrame(),
            "drift_label": "Early vs. Late",
        }

    per_era_corr = compute_per_era_feature_corr_matrix(df, valid_feats, target_col=target_col, era_col=era_col)
    group_rows: List[Dict[str, Any]] = []
    for g_name, g_cols in feature_groups.items():
        active = [c for c in g_cols if c in per_era_corr.columns]
        if not active:
            continue
        sub_c = per_era_corr[active]
        mean_per_feat = sub_c.mean(axis=0)
        std_per_feat = sub_c.std(axis=0).replace(0.0, np.nan)
        sharpe_per_feat = (mean_per_feat / std_per_feat).fillna(0.0)
        group_rows.append({
            "group": g_name,
            "n_features": len(active),
            "mean_abs_corr": round(float(mean_per_feat.abs().mean()), 5),
            "max_abs_corr": round(float(mean_per_feat.abs().max()), 5),
            "mean_abs_sharpe": round(float(sharpe_per_feat.abs().mean()), 4),
            "missing_pct": round(float(df[active].isna().mean().mean() * 100.0), 3),
        })
    group_summary_df = (
        pd.DataFrame(group_rows).sort_values("mean_abs_corr", ascending=False, kind="stable").reset_index(drop=True)
        if group_rows
        else pd.DataFrame()
    )

    # Collinearity matrix + optional ONC ordering
    ranked_feats = (
        per_era_corr.mean(axis=0).abs().sort_values(ascending=False, kind="stable").index.tolist()
        if not per_era_corr.empty
        else list(valid_feats)
    )
    corr_feats = ranked_feats[: max(2, min(int(max_corr_features), len(ranked_feats)))]
    sample_df = df[corr_feats].apply(pd.to_numeric, errors="coerce")
    sample_df = sample_df.fillna(sample_df.mean()).fillna(2.0)

    onc_cluster_map: Dict[str, int] = {}
    ordered_corr_feats = list(corr_feats)
    if use_onc and len(corr_feats) >= 4:
        try:
            onc_res = cluster_features_onc(
                sample_df,
                corr_feats,
                metric="correlation",
                max_clusters=min(8, len(corr_feats) - 1),
                max_samples=min(20_000, len(sample_df)),
                random_state=42,
            )
            clusters_dict = onc_res.get("clusters", {})
            reordered: List[str] = []
            for cid in sorted(clusters_dict.keys()):
                for feat_name in clusters_dict[cid]:
                    onc_cluster_map[str(feat_name)] = int(cid)
                    reordered.append(str(feat_name))
            if len(reordered) == len(corr_feats):
                ordered_corr_feats = reordered
        except Exception:
            onc_cluster_map = {}

    corr_matrix_df = sample_df[ordered_corr_feats].corr().fillna(0.0)

    # Drift: Train vs. Validation when both splits are present; otherwise Early half vs. Late half of eras
    has_both_splits = "split" in df.columns and set(df["split"].unique()) >= {"train", "validation"}
    if has_both_splits:
        left_df = df.loc[df["split"] == "train"]
        right_df = df.loc[df["split"] == "validation"]
        drift_label = "Train vs. Validation"
    else:
        sorted_eras = sorted(df[era_col].unique())
        mid = max(1, len(sorted_eras) // 2)
        early_set = set(sorted_eras[:mid])
        left_df = df.loc[df[era_col].isin(early_set)]
        right_df = df.loc[~df[era_col].isin(early_set)]
        drift_label = f"Early ({len(early_set)} eras) vs. Late ({len(sorted_eras) - len(early_set)} eras)"

    feat_to_group: Dict[str, str] = {}
    for g_name, g_cols in feature_groups.items():
        for col in g_cols:
            feat_to_group[str(col)] = str(g_name)

    drift_rows: List[Dict[str, Any]] = []
    if not left_df.empty and not right_df.empty:
        rng = np.random.default_rng(42)
        left_idx = left_df.index.to_numpy()
        right_idx = right_df.index.to_numpy()
        if len(left_idx) > 15_000:
            left_idx = rng.choice(left_idx, size=15_000, replace=False)
        if len(right_idx) > 15_000:
            right_idx = rng.choice(right_idx, size=15_000, replace=False)
        l_sub = left_df.loc[left_idx]
        r_sub = right_df.loc[right_idx]

        for col in valid_feats:
            a = pd.to_numeric(l_sub[col], errors="coerce").dropna().to_numpy(dtype=np.float64)
            b = pd.to_numeric(r_sub[col], errors="coerce").dropna().to_numpy(dtype=np.float64)
            if len(a) < 5 or len(b) < 5:
                continue
            ks_stat = float(stats.ks_2samp(a, b).statistic)
            w_dist = float(stats.wasserstein_distance(a, b))
            mean_a, mean_b = float(np.mean(a)), float(np.mean(b))
            std_a, std_b = float(np.std(a)), float(np.std(b))
            miss_delta = float(r_sub[col].isna().mean() - l_sub[col].isna().mean()) * 100.0
            drift_rows.append({
                "feature": col,
                "group": feat_to_group.get(col, "other"),
                "mean_left": round(mean_a, 4),
                "mean_right": round(mean_b, 4),
                "mean_shift": round(mean_b - mean_a, 4),
                "std_left": round(std_a, 4),
                "std_right": round(std_b, 4),
                "std_ratio": round(std_b / max(std_a, 1e-6), 4),
                "ks_stat": round(ks_stat, 4),
                "wasserstein": round(w_dist, 4),
                "missing_delta_pct": round(miss_delta, 3),
            })
    drift_df = (
        pd.DataFrame(drift_rows).sort_values("ks_stat", ascending=False, kind="stable").reset_index(drop=True)
        if drift_rows
        else pd.DataFrame()
    )

    return {
        "group_summary_df": group_summary_df,
        "corr_matrix_df": corr_matrix_df,
        "onc_cluster_map": onc_cluster_map,
        "drift_df": drift_df,
        "drift_label": drift_label,
    }


def compute_ticker_trajectory_and_extraction(
    df: pd.DataFrame,
    ticker: str,
    feature_cols: Sequence[str],
    *,
    target_col: str = "target",
    era_col: str = "era",
    ticker_col: str = "numerai_ticker",
    extractor_params: Optional[Mapping[str, Any]] = None,
    feature_groups_tuple: Optional[Tuple[Tuple[str, Tuple[str, ...]], ...]] = None,
    max_acf_lag: int = 12,
) -> Dict[str, Any]:
    """Run the actual `utils.NumeraiExtractions` on the slice and inspect a ticker's raw vs. extracted trajectory + ACF/PACF."""
    valid_feats = [c for c in feature_cols if c in df.columns]
    if df.empty or not valid_feats or era_col not in df.columns:
        return {
            "ticker_raw_df": pd.DataFrame(),
            "ticker_extracted_df": pd.DataFrame(),
            "derived_cols": [],
            "acf_df": pd.DataFrame(),
            "extractor_summary": {},
        }

    # Build clean input frame for the actual production NumeraiExtractions transformer
    input_cols = [era_col]
    if ticker_col in df.columns:
        input_cols.append(ticker_col)
    input_cols.extend(valid_feats)

    X_in = df[input_cols].copy()
    y_in = pd.to_numeric(df[target_col], errors="coerce").fillna(0.5).astype(np.float32) if target_col in df.columns else None

    params = dict(extractor_params or {})
    params.setdefault("era_col", era_col)
    params.setdefault("target_col", target_col)
    params.setdefault("ticker_col", ticker_col)
    if feature_groups_tuple is not None:
        params["feature_groups"] = feature_groups_tuple

    extractor = NumeraiExtractions(**params)
    extracted_df = extractor.fit_transform(X_in, y_in)
    extracted_df.index = df.index

    raw_set = set(valid_feats)
    derived_cols = [str(c) for c in extracted_df.columns if str(c) not in raw_set]

    if ticker_col in df.columns and ticker:
        t_mask = df[ticker_col].astype(str) == str(ticker)
        ticker_raw = df.loc[t_mask].sort_values(era_col, kind="stable")
        ticker_ext = extracted_df.loc[ticker_raw.index].copy()
        ticker_ext[era_col] = ticker_raw[era_col].to_numpy()
    else:
        ticker_raw = df.groupby(era_col, sort=True)[valid_feats[:5] + ([target_col] if target_col in df.columns else [])].mean().reset_index()
        ticker_ext = extracted_df.groupby(df[era_col], sort=True).mean().reset_index()

    # Compute ACF & PACF on primary feature & target across eras
    acf_rows: List[Dict[str, Any]] = []
    if len(ticker_raw) >= 6:
        acf_candidates = [valid_feats[0]] + ([target_col] if target_col in ticker_raw.columns else [])
        for col_name in acf_candidates:
            vals = pd.to_numeric(ticker_raw[col_name], errors="coerce").dropna().to_numpy(dtype=np.float64)
            if len(vals) < 6 or _is_constant_array(vals):
                continue
            nlags = min(int(max_acf_lag), max(1, (len(vals) // 2) - 1))
            try:
                acf_vals = statsmodels_acf(vals, nlags=nlags, fft=False)
                pacf_vals = statsmodels_pacf(vals, nlags=nlags, method="ywm")
                for lag_i in range(1, nlags + 1):
                    acf_rows.append({
                        "series": col_name,
                        "lag": lag_i,
                        "acf": round(float(acf_vals[lag_i]), 4),
                        "pacf": round(float(pacf_vals[lag_i]), 4),
                    })
            except Exception:
                continue

    return {
        "ticker_raw_df": ticker_raw,
        "ticker_extracted_df": ticker_ext,
        "derived_cols": derived_cols,
        "acf_df": pd.DataFrame(acf_rows),
        "extractor_summary": {
            "n_input_features": len(valid_feats),
            "n_output_features": int(extracted_df.shape[1]),
            "n_derived_features": len(derived_cols),
            "ticker_n_eras": int(len(ticker_raw)),
        },
    }


def prepare_clustering_matrix(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    feature_groups: Mapping[str, Sequence[str]],
    *,
    target_col: str = "target",
    era_col: str = "era",
    unit: str = "features",
    max_samples: int = 1500,
    random_state: int = 42,
) -> Tuple[np.ndarray, List[str], pd.DataFrame]:
    """Build standardized `(matrix, column_names, entity_meta_df)` for clustering `'features'`, `'eras'`, or `'rows'`."""
    valid_feats = [c for c in feature_cols if c in df.columns]
    if df.empty or len(valid_feats) < 2:
        return np.empty((0, 0), dtype=np.float64), [], pd.DataFrame()

    clean_unit = str(unit or "features").strip().lower()
    feat_to_group: Dict[str, str] = {}
    for g_name, cols in feature_groups.items():
        for col in cols:
            feat_to_group[str(col)] = str(g_name)

    if clean_unit == "features":
        per_era_corr = compute_per_era_feature_corr_matrix(df, valid_feats, target_col=target_col, era_col=era_col)
        if per_era_corr.shape[0] < 2:
            # Fallback to raw standardized feature columns transposed on sampled rows
            sub = df[valid_feats].apply(pd.to_numeric, errors="coerce")
            sub = sub.fillna(sub.mean()).fillna(2.0)
            if len(sub) > 500:
                rng = np.random.default_rng(int(random_state))
                pick = rng.choice(sub.index.to_numpy(), size=500, replace=False)
                sub = sub.loc[pick]
            raw_mat = sub.to_numpy(dtype=np.float64).T
            col_names = [f"row_{i}" for i in range(raw_mat.shape[1])]
        else:
            raw_mat = per_era_corr.to_numpy(dtype=np.float64).T
            col_names = [f"era_{e}" for e in per_era_corr.index.tolist()]

        meta_df = pd.DataFrame({
            "entity": list(valid_feats),
            "group": [feat_to_group.get(c, "other") for c in valid_feats],
            "mean_corr": per_era_corr.mean(axis=0).reindex(valid_feats).fillna(0.0).to_numpy(dtype=np.float64)
            if not per_era_corr.empty
            else np.zeros(len(valid_feats)),
        })
        scaled = StandardScaler().fit_transform(np.nan_to_num(raw_mat, nan=0.0))
        return scaled, col_names, meta_df

    if clean_unit == "eras":
        era_means = df[valid_feats].apply(pd.to_numeric, errors="coerce").groupby(df[era_col], sort=True).mean()
        era_means = era_means.fillna(era_means.mean()).fillna(2.0)
        era_ids = era_means.index.astype(int).tolist()
        split_map = (
            df.drop_duplicates(subset=[era_col]).set_index(era_col)["split"].to_dict()
            if "split" in df.columns
            else {}
        )
        t_mean_map = (
            df.groupby(era_col, sort=True)[target_col].mean().to_dict()
            if target_col in df.columns
            else {}
        )
        meta_df = pd.DataFrame({
            "entity": [f"era_{e}" for e in era_ids],
            "era": era_ids,
            "split": [str(split_map.get(e, "all")) for e in era_ids],
            "target_mean": [float(t_mean_map.get(e, 0.5)) for e in era_ids],
        })
        scaled = StandardScaler().fit_transform(era_means.to_numpy(dtype=np.float64))
        return scaled, list(era_means.columns), meta_df

    # Default: 'rows' (sampled stocks/observations)
    sub_df = df
    if len(sub_df) > int(max_samples):
        sub_df = _stratified_era_row_cap(sub_df, max_rows=int(max_samples), era_col=era_col, random_state=random_state)
    num = sub_df[valid_feats].apply(pd.to_numeric, errors="coerce")
    num = num.fillna(num.mean()).fillna(2.0)
    meta_dict: Dict[str, Any] = {
        "entity": sub_df["numerai_ticker"].astype(str).to_numpy() if "numerai_ticker" in sub_df.columns else np.arange(len(sub_df)).astype(str),
        "era": sub_df[era_col].astype(int).to_numpy() if era_col in sub_df.columns else np.zeros(len(sub_df), dtype=int),
    }
    if "feature_country" in sub_df.columns:
        meta_dict["country"] = sub_df["feature_country"].fillna("UNKNOWN").astype(str).to_numpy()
    if "split" in sub_df.columns:
        meta_dict["split"] = sub_df["split"].astype(str).to_numpy()
    if target_col in sub_df.columns:
        meta_dict["target"] = pd.to_numeric(sub_df[target_col], errors="coerce").fillna(0.5).to_numpy(dtype=np.float64)
    scaled = StandardScaler().fit_transform(num.to_numpy(dtype=np.float64))
    return scaled, list(num.columns), pd.DataFrame(meta_dict)


# ---------------------------------------------------------------------------
# 5. Tier 2 Secondary Big-Data Macro Compute Engine (Chunked & Parallel)
# ---------------------------------------------------------------------------

def _compute_batch_era_stats(
    batch_df: pd.DataFrame,
    feature_cols: Sequence[str],
    target_cols: Sequence[str],
    primary_target: str,
    era_col: str,
) -> Dict[str, Any]:
    """Compute era moments, missingness accumulators, ticker sets, and target samples for one era batch."""
    valid_feats = [c for c in feature_cols if c in batch_df.columns]
    valid_targets = [t for t in target_cols if t in batch_df.columns]

    era_means_df = batch_df[valid_feats].apply(pd.to_numeric, errors="coerce").groupby(batch_df[era_col], sort=True).mean()
    era_disp_series = era_means_df.std(axis=1).rename("cross_feature_dispersion")

    # Running sums for exact full-split mean/std & missingness without holding all rows in RAM
    feat_vals = batch_df[valid_feats].to_numpy(dtype=np.float64, copy=False)
    finite_mask = np.isfinite(feat_vals)
    count_arr = np.sum(finite_mask, axis=0).astype(np.int64)
    missing_arr = np.sum(~finite_mask, axis=0).astype(np.int64)
    clean_vals = np.where(finite_mask, feat_vals, 0.0)
    sum_arr = np.sum(clean_vals, axis=0, dtype=np.float64)
    sum_sq_arr = np.sum(clean_vals ** 2, axis=0, dtype=np.float64)

    # Era-level summary rows (rows, ticker turnover set, target mean/std, feature missing %)
    era_meta_rows: List[Dict[str, Any]] = []
    era_ticker_sets: Dict[int, set[str]] = {}
    for era_k, grp in batch_df.groupby(era_col, sort=True):
        era_id = int(era_k)
        row_info: Dict[str, Any] = {
            "era": era_id,
            "split": str(grp["split"].to_numpy()[0]) if "split" in grp.columns else "unknown",
            "date": str(grp["date"].to_numpy()[0]) if "date" in grp.columns else str(era_id),
            "rows": int(len(grp)),
            "feature_missing_pct": float(grp[valid_feats].isna().mean().mean() * 100.0) if valid_feats else 0.0,
        }
        if primary_target in grp.columns:
            t_vals = pd.to_numeric(grp[primary_target], errors="coerce").dropna().to_numpy(dtype=np.float64)
            row_info["target_mean"] = float(np.mean(t_vals)) if len(t_vals) else float("nan")
            row_info["target_std"] = float(np.std(t_vals)) if len(t_vals) else float("nan")
            row_info["target_null_pct"] = float(grp[primary_target].isna().mean() * 100.0)
        if "numerai_ticker" in grp.columns:
            tk_set = set(grp["numerai_ticker"].dropna().astype(str).tolist())
            era_ticker_sets[era_id] = tk_set
            row_info["n_tickers"] = len(tk_set)
        if "feature_country" in grp.columns:
            c_shares = grp["feature_country"].fillna("UNKNOWN").value_counts(normalize=True).to_numpy(dtype=np.float64)
            row_info["n_countries"] = int(len(c_shares))
            row_info["country_hhi"] = float(np.sum(c_shares ** 2))
        era_meta_rows.append(row_info)

    # Target-by-target pairwise sums for exact full-dataset multi-target correlation
    t_df = batch_df[valid_targets].apply(pd.to_numeric, errors="coerce") if valid_targets else pd.DataFrame()
    t_null_by_era = t_df.isna().groupby(batch_df[era_col], sort=True).mean() * 100.0 if not t_df.empty else pd.DataFrame()
    t_sample = t_df.dropna(how="all")
    if len(t_sample) > 8_000:
        t_sample = t_sample.sample(n=8_000, random_state=42)

    return {
        "era_means_df": era_means_df,
        "era_disp_series": era_disp_series,
        "count_arr": count_arr,
        "missing_arr": missing_arr,
        "sum_arr": sum_arr,
        "sum_sq_arr": sum_sq_arr,
        "era_meta_rows": era_meta_rows,
        "era_ticker_sets": era_ticker_sets,
        "target_null_by_era": t_null_by_era,
        "target_sample": t_sample,
    }


def _compute_feature_chunk_batch_corr(
    batch_df: pd.DataFrame,
    target_col: str,
    era_col: str,
    corr_method: str,
    feat_chunk: List[str],
) -> pd.DataFrame:
    """Worker helper computing per-era feature-target correlations for one feature column chunk."""
    return compute_per_era_feature_corr_matrix(
        batch_df,
        feat_chunk,
        target_col=target_col,
        era_col=era_col,
        method=corr_method,
    )


def _finalize_split_moments(
    feature_cols: Sequence[str],
    count_arr: np.ndarray,
    missing_arr: np.ndarray,
    sum_arr: np.ndarray,
    sum_sq_arr: np.ndarray,
) -> pd.DataFrame:
    """Convert streaming `(count, missing, sum, sum_sq)` accumulators into per-feature mean/std/missing%."""
    total_obs = np.maximum(1, count_arr + missing_arr)
    safe_cnt = np.maximum(1, count_arr)
    means = np.where(count_arr > 0, sum_arr / safe_cnt, np.nan)
    variances = np.where(count_arr > 1, np.maximum(0.0, (sum_sq_arr / safe_cnt) - (means ** 2)), 0.0)
    stds = np.sqrt(variances)
    miss_pct = 100.0 * missing_arr.astype(np.float64) / total_obs.astype(np.float64)
    return pd.DataFrame({
        "feature": list(feature_cols),
        "count": count_arr,
        "mean": means,
        "std": stds,
        "missing_pct": miss_pct,
    })


class NumeraiMacroRunner:
    """Tier 2 full-scale out-of-core macro EDA runner supporting blocking and background-thread execution."""

    def __init__(
        self,
        store: NumeraiParquetStore,
        *,
        profile: Optional[ComputeProfile] = None,
        output_dir: Optional[Union[str, Path]] = None,
    ):
        self.store = store
        self.profile = profile if profile is not None else detect_compute_profile(mode="auto")
        if output_dir is not None:
            self.output_dir = Path(output_dir)
        elif self.profile.is_kaggle:
            self.output_dir = Path("/kaggle/working/eda_unity_macro")
        else:
            self.output_dir = self.store.workspace_dir / "results" / "eda_unity_macro"

        self._lock = threading.Lock()
        self._cancel_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None
        self._status: Dict[str, Any] = {
            "state": "idle",
            "progress_pct": 0.0,
            "message": "Ready to run Tier 2 macro scan.",
            "batches_done": 0,
            "batches_total": 0,
            "rows_processed": 0,
            "elapsed_s": 0.0,
            "error": None,
        }
        self.last_results: Optional[Dict[str, Any]] = None

    def get_status(self) -> Dict[str, Any]:
        """Return a thread-safe snapshot of background/macro execution progress."""
        with self._lock:
            return dict(self._status)

    def _update_status(self, **updates: Any) -> None:
        """Update execution telemetry safely from the worker thread."""
        with self._lock:
            self._status.update(updates)

    def cancel(self) -> None:
        """Signal any active background macro scan to stop gracefully after the current batch."""
        self._cancel_event.set()
        self._update_status(message="Cancellation requested...")

    def _partition_eras(
        self,
        split: str,
        era_stride: int,
        batch_size: int,
        era_range: Optional[Tuple[int, int]] = None,
    ) -> List[Tuple[str, List[int]]]:
        """Build ordered `(split_name, era_chunk)` batches for chunked streaming execution."""
        batches: List[Tuple[str, List[int]]] = []
        stride = max(1, int(era_stride))
        b_size = max(1, int(batch_size))

        split_pairs: List[Tuple[str, List[int]]] = []
        if split in ("train", "both"):
            split_pairs.append(("train", list(self.store.train_eras)))
        if split in ("validation", "both"):
            split_pairs.append(("validation", list(self.store.val_eras)))

        for s_name, eras in split_pairs:
            if era_range is not None and len(era_range) == 2:
                lo, hi = int(min(era_range)), int(max(era_range))
                eras = [e for e in eras if lo <= e <= hi]
            strided = eras[::stride]
            for idx in range(0, len(strided), b_size):
                chunk = strided[idx : idx + b_size]
                if chunk:
                    batches.append((s_name, chunk))
        return batches

    def run_macro_scan(
        self,
        *,
        split: str = "both",
        feature_set: Optional[str] = None,
        feature_groups: Optional[Sequence[str]] = None,
        era_stride: Optional[int] = None,
        era_range: Optional[Tuple[int, int]] = None,
        batch_size: Optional[int] = None,
        max_workers: Optional[int] = None,
        primary_target: Optional[str] = None,
        include_all_targets: bool = True,
        corr_method: str = "pearson",
        n_regimes: int = 4,
        save_artifacts: bool = True,
        progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Dict[str, Any]:
        """Execute a full-scale chunked macro EDA scan across train and/or validation splits."""
        self._cancel_event.clear()
        t0 = time.perf_counter()

        chosen_set = feature_set or self.profile.macro_default_feature_set
        chosen_stride = self.profile.macro_default_era_stride if era_stride is None else max(1, int(era_stride))
        chosen_batch = self.profile.macro_era_batch_size if batch_size is None else max(2, int(batch_size))
        chosen_workers = self.profile.macro_max_workers if max_workers is None else max(1, int(max_workers))
        target_name = primary_target or self.store.primary_target

        feature_cols = self.store.resolve_feature_columns(
            feature_set=chosen_set,
            feature_groups=feature_groups,
        )
        target_cols = list(self.store.available_targets) if include_all_targets else [target_name]
        if target_name not in target_cols:
            target_cols.insert(0, target_name)

        batches = self._partition_eras(split, chosen_stride, chosen_batch, era_range=era_range)
        if not batches:
            raise ValueError(f"No eras matched split={split!r}, era_range={era_range!r}.")

        n_feats = len(feature_cols)
        self._update_status(
            state="running",
            progress_pct=0.0,
            message=f"Starting macro scan: {len(batches)} batches | {n_feats} features | {len(target_cols)} targets",
            batches_done=0,
            batches_total=len(batches),
            rows_processed=0,
            elapsed_s=0.0,
            error=None,
        )
        if progress_callback is not None:
            progress_callback(self.get_status())

        era_corr_parts: List[pd.DataFrame] = []
        era_means_parts: List[pd.DataFrame] = []
        era_meta_all: List[Dict[str, Any]] = []
        era_ticker_sets_all: Dict[int, set[str]] = {}
        target_null_parts: List[pd.DataFrame] = []
        target_samples: List[pd.DataFrame] = []
        bench_parts: List[pd.DataFrame] = []

        accumulators: Dict[str, Dict[str, np.ndarray]] = {
            "train": {
                "count": np.zeros(n_feats, dtype=np.int64),
                "missing": np.zeros(n_feats, dtype=np.int64),
                "sum": np.zeros(n_feats, dtype=np.float64),
                "sum_sq": np.zeros(n_feats, dtype=np.float64),
            },
            "validation": {
                "count": np.zeros(n_feats, dtype=np.int64),
                "missing": np.zeros(n_feats, dtype=np.int64),
                "sum": np.zeros(n_feats, dtype=np.float64),
                "sum_sq": np.zeros(n_feats, dtype=np.float64),
            },
        }

        meta_req = [self.store.key_col]
        for m_col in ("date", "data_type", "numerai_ticker", "feature_country"):
            if m_col not in meta_req:
                meta_req.append(m_col)
        req_cols = list(dict.fromkeys(meta_req + target_cols + feature_cols))
        total_rows_seen = 0

        for b_idx, (s_name, era_chunk) in enumerate(batches, start=1):
            if self._cancel_event.is_set():
                self._update_status(state="cancelled", message=f"Cancelled at batch {b_idx - 1}/{len(batches)}.")
                break

            path = self.store.train_path if s_name == "train" else self.store.validation_path
            est_rows_batch = int(self.store.era_index_df.loc[self.store.era_index_df["era"].isin(era_chunk), "rows"].sum())
            est_mb = estimate_slice_memory_mb(est_rows_batch, n_feats, 0, len(target_cols))
            check_memory_budget(int(est_mb * (1024 ** 2) * 2.5), context=f"MacroRunner batch {b_idx}/{len(batches)}")

            batch_df = self.store._read_split_slice(
                path,
                s_name,
                era_chunk,
                req_cols,
                drop_null_target=None,
            )
            if batch_df.empty:
                continue
            total_rows_seen += int(len(batch_df))

            # Parallelize per-era correlation computation across feature chunks when many features & workers
            if chosen_workers > 1 and n_feats >= 120:
                chunks = [feature_cols[i::chosen_workers] for i in range(chosen_workers) if feature_cols[i::chosen_workers]]
                with ThreadPoolExecutor(max_workers=len(chunks)) as pool:
                    corr_chunks = list(
                        pool.map(
                            partial(_compute_feature_chunk_batch_corr, batch_df, target_name, "era", corr_method),
                            chunks,
                        )
                    )
                batch_corr_df = pd.concat(corr_chunks, axis=1).reindex(columns=feature_cols)
            else:
                batch_corr_df = compute_per_era_feature_corr_matrix(
                    batch_df,
                    feature_cols,
                    target_col=target_name,
                    era_col="era",
                    method=corr_method,
                )

            batch_stats = _compute_batch_era_stats(
                batch_df,
                feature_cols,
                target_cols,
                target_name,
                "era",
            )
            era_corr_parts.append(batch_corr_df.astype(np.float32))
            era_means_parts.append(batch_stats["era_means_df"].astype(np.float32))
            era_meta_all.extend(batch_stats["era_meta_rows"])
            era_ticker_sets_all.update(batch_stats["era_ticker_sets"])
            if not batch_stats["target_null_by_era"].empty:
                target_null_parts.append(batch_stats["target_null_by_era"])
            if not batch_stats["target_sample"].empty:
                target_samples.append(batch_stats["target_sample"])

            acc = accumulators[s_name]
            acc["count"] += batch_stats["count_arr"]
            acc["missing"] += batch_stats["missing_arr"]
            acc["sum"] += batch_stats["sum_arr"]
            acc["sum_sq"] += batch_stats["sum_sq_arr"]

            if s_name == "validation" and self.store.benchmark_files:
                bench_sub = self.store._merge_benchmark_columns(
                    batch_df[["era", "split", "date", "numerai_ticker", target_name]]
                    if all(c in batch_df.columns for c in ("date", "numerai_ticker", target_name))
                    else batch_df[["era", "split"]]
                )
                b_cols = [c for c in bench_sub.columns if c.startswith("benchmark_")]
                if b_cols and target_name in bench_sub.columns:
                    b_era_res: Dict[int, Dict[str, float]] = {}
                    for ek, grp in bench_sub.groupby("era", sort=True):
                        y_v = pd.to_numeric(grp[target_name], errors="coerce").to_numpy(dtype=np.float64)
                        row_scores: Dict[str, float] = {}
                        for bc in b_cols:
                            p_v = pd.to_numeric(grp[bc], errors="coerce").to_numpy(dtype=np.float64)
                            valid = np.isfinite(y_v) & np.isfinite(p_v)
                            if int(np.sum(valid)) >= 4 and not _is_constant_array(y_v[valid]) and not _is_constant_array(p_v[valid]):
                                row_scores[bc.replace("benchmark_", "")] = float(
                                    _safe_numerai_corr_matrix(p_v[valid, None], y_v[valid], [bc])[0]
                                )
                            else:
                                row_scores[bc.replace("benchmark_", "")] = np.nan
                        b_era_res[int(ek)] = row_scores
                    if b_era_res:
                        bench_parts.append(pd.DataFrame.from_dict(b_era_res, orient="index"))

            del batch_df
            gc.collect()

            elapsed_now = time.perf_counter() - t0
            pct = round(100.0 * b_idx / float(len(batches)), 1)
            self._update_status(
                progress_pct=pct,
                batches_done=b_idx,
                rows_processed=total_rows_seen,
                elapsed_s=round(elapsed_now, 2),
                message=f"Batch {b_idx}/{len(batches)} ({s_name}, eras {era_chunk[0]}..{era_chunk[-1]}) | {total_rows_seen:,} rows | {elapsed_now:.1f}s",
            )
            if progress_callback is not None:
                progress_callback(self.get_status())

        era_feature_corrs_df = pd.concat(era_corr_parts).sort_index() if era_corr_parts else pd.DataFrame()
        era_means_df = pd.concat(era_means_parts).sort_index() if era_means_parts else pd.DataFrame()
        era_summary_df = (
            pd.DataFrame(era_meta_all).sort_values("era", kind="stable").reset_index(drop=True)
            if era_meta_all
            else pd.DataFrame()
        )

        # Compute era-to-era ticker turnover (entry/exit Jaccard churn) across full universe
        if not era_summary_df.empty and era_ticker_sets_all:
            turnover_vals: List[float] = []
            prev_set: Optional[set[str]] = None
            for era_id in era_summary_df["era"].astype(int).tolist():
                cur_set = era_ticker_sets_all.get(era_id, set())
                if prev_set is None or not cur_set or not prev_set:
                    turnover_vals.append(0.0)
                else:
                    union_size = len(prev_set | cur_set)
                    overlap_size = len(prev_set & cur_set)
                    turnover_vals.append(round(1.0 - (overlap_size / float(max(1, union_size))), 4))
                prev_set = cur_set
            era_summary_df["ticker_turnover"] = turnover_vals

        # Build full Train vs Validation feature leaderboard (detecting regime flips & decay!)
        feature_leaderboard_df = _build_macro_feature_leaderboard(
            era_feature_corrs_df,
            era_summary_df,
            self.store.feature_groups,
        )

        # Build Train vs Validation feature drift table from exact streaming moments
        train_moments = _finalize_split_moments(
            feature_cols,
            accumulators["train"]["count"],
            accumulators["train"]["missing"],
            accumulators["train"]["sum"],
            accumulators["train"]["sum_sq"],
        )
        val_moments = _finalize_split_moments(
            feature_cols,
            accumulators["validation"]["count"],
            accumulators["validation"]["missing"],
            accumulators["validation"]["sum"],
            accumulators["validation"]["sum_sq"],
        )
        feature_drift_df = _build_macro_drift_table(train_moments, val_moments, self.store.feature_groups)

        # Cross-target correlation matrix
        if target_samples:
            t_all = pd.concat(target_samples, ignore_index=True)
            target_corr_matrix_df = t_all.corr(method="pearson").fillna(0.0)
        else:
            target_corr_matrix_df = pd.DataFrame()
        target_null_by_era_df = pd.concat(target_null_parts).sort_index() if target_null_parts else pd.DataFrame()

        # Market regime discovery (PCA + KMeans on per-era feature mean profiles + benchmark overlay)
        benchmark_era_df = pd.concat(bench_parts).sort_index() if bench_parts else pd.DataFrame()
        era_regimes_df = _build_macro_era_regimes(
            era_means_df,
            era_summary_df,
            benchmark_era_df,
            n_regimes=n_regimes,
        )

        elapsed_total = round(time.perf_counter() - t0, 2)
        manifest: Dict[str, Any] = {
            "profile": self.profile.to_summary_dict(),
            "split": split,
            "feature_set": chosen_set,
            "era_stride": chosen_stride,
            "primary_target": target_name,
            "corr_method": corr_method,
            "n_rows_processed": int(total_rows_seen),
            "n_eras_processed": int(len(era_summary_df)),
            "n_features_processed": int(n_feats),
            "n_targets_processed": int(len(target_cols)),
            "elapsed_s": elapsed_total,
            "output_dir": str(self.output_dir),
        }

        results: Dict[str, Any] = {
            "manifest": manifest,
            "era_summary_df": era_summary_df,
            "era_feature_corrs_df": era_feature_corrs_df,
            "feature_leaderboard_df": feature_leaderboard_df,
            "feature_drift_df": feature_drift_df,
            "target_corr_matrix_df": target_corr_matrix_df,
            "target_null_by_era_df": target_null_by_era_df,
            "era_regimes_df": era_regimes_df,
            "benchmark_era_df": benchmark_era_df,
        }

        if save_artifacts:
            self.save_results(results)

        self.last_results = results
        final_state = "cancelled" if self._cancel_event.is_set() else "completed"
        self._update_status(
            state=final_state,
            progress_pct=100.0 if final_state == "completed" else self.get_status()["progress_pct"],
            elapsed_s=elapsed_total,
            message=(
                f"Done ({final_state}): {total_rows_seen:,} rows · {len(era_summary_df)} eras · "
                f"{n_feats} features in {elapsed_total:.1f}s"
            ),
        )
        if progress_callback is not None:
            progress_callback(self.get_status())
        return results

    def _background_worker_entry(self, kwargs: Dict[str, Any]) -> None:
        """Top-level bound worker target for `start_background_scan` (no nested defs)."""
        try:
            self.run_macro_scan(**kwargs)
        except Exception as exc:
            self._update_status(state="failed", error=str(exc), message=f"Macro scan failed: {exc}")

    def start_background_scan(self, **kwargs: Any) -> threading.Thread:
        """Launch `run_macro_scan` in a daemon background worker thread so Tier 1 stays responsive."""
        if self._worker_thread is not None and self._worker_thread.is_alive():
            raise RuntimeError("A background macro scan is already running; call cancel() or wait for completion.")
        worker = threading.Thread(
            target=self._background_worker_entry,
            args=(dict(kwargs),),
            name="numerai_macro_eda_worker",
            daemon=True,
        )
        self._worker_thread = worker
        worker.start()
        return worker

    def save_results(self, results: Mapping[str, Any]) -> Path:
        """Persist compact Tier 2 macro tables as Parquet + `macro_manifest.json`."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        table_keys = (
            "era_summary_df",
            "era_feature_corrs_df",
            "feature_leaderboard_df",
            "feature_drift_df",
            "target_corr_matrix_df",
            "target_null_by_era_df",
            "era_regimes_df",
            "benchmark_era_df",
        )
        for key in table_keys:
            frame = results.get(key)
            if isinstance(frame, pd.DataFrame) and not frame.empty:
                frame.to_parquet(self.output_dir / f"{key}.parquet", index=True)
        manifest = results.get("manifest", {})
        with (self.output_dir / "macro_manifest.json").open("w", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2)
        return self.output_dir

    def load_saved_results(self) -> Optional[Dict[str, Any]]:
        """Reload previously saved Tier 2 macro Parquet artifacts from `output_dir` if present."""
        manifest_path = self.output_dir / "macro_manifest.json"
        if not manifest_path.is_file():
            return None
        with manifest_path.open("r", encoding="utf-8") as handle:
            manifest = json.load(handle)
        loaded: Dict[str, Any] = {"manifest": manifest}
        table_keys = (
            "era_summary_df",
            "era_feature_corrs_df",
            "feature_leaderboard_df",
            "feature_drift_df",
            "target_corr_matrix_df",
            "target_null_by_era_df",
            "era_regimes_df",
            "benchmark_era_df",
        )
        for key in table_keys:
            p = self.output_dir / f"{key}.parquet"
            loaded[key] = pd.read_parquet(p) if p.is_file() else pd.DataFrame()
        self.last_results = loaded
        return loaded


def _build_macro_feature_leaderboard(
    era_feature_corrs_df: pd.DataFrame,
    era_summary_df: pd.DataFrame,
    feature_groups: Mapping[str, Sequence[str]],
) -> pd.DataFrame:
    """Summarize every feature across Train, Validation, Lo-adjusted Sharpe, and Train->Val sign flip."""
    if era_feature_corrs_df.empty:
        return pd.DataFrame()

    feat_to_group: Dict[str, str] = {}
    for g_name, cols in feature_groups.items():
        for col in cols:
            feat_to_group[str(col)] = str(g_name)

    split_by_era = (
        dict(zip(era_summary_df["era"].astype(int).tolist(), era_summary_df["split"].astype(str).tolist()))
        if not era_summary_df.empty and "split" in era_summary_df.columns
        else {}
    )
    era_splits = pd.Series(
        [split_by_era.get(int(e), "all") for e in era_feature_corrs_df.index.tolist()],
        index=era_feature_corrs_df.index,
    )
    train_corrs = era_feature_corrs_df.loc[era_splits == "train"]
    val_corrs = era_feature_corrs_df.loc[era_splits == "validation"]

    rows: List[Dict[str, Any]] = []
    for col in era_feature_corrs_df.columns:
        all_arr = era_feature_corrs_df[col].dropna().to_numpy(dtype=np.float64)
        mean_all = float(np.mean(all_arr)) if len(all_arr) else 0.0
        std_all = float(np.std(all_arr, ddof=1)) if len(all_arr) >= 2 else 0.0
        sr_all = (mean_all / std_all) if std_all > 1e-12 else 0.0
        lo_sr = float(compute_lo_adjusted_sharpe(all_arr)["sr_lo"])
        dd_all = float(compute_drawdown_and_tuw(all_arr if mean_all >= 0.0 else -all_arr, is_returns=True)["max_drawdown"])

        tr_arr = train_corrs[col].dropna().to_numpy(dtype=np.float64) if not train_corrs.empty else np.empty(0)
        va_arr = val_corrs[col].dropna().to_numpy(dtype=np.float64) if not val_corrs.empty else np.empty(0)
        tr_mean = float(np.mean(tr_arr)) if len(tr_arr) else float("nan")
        va_mean = float(np.mean(va_arr)) if len(va_arr) else float("nan")
        tr_std = float(np.std(tr_arr, ddof=1)) if len(tr_arr) >= 2 else 0.0
        va_std = float(np.std(va_arr, ddof=1)) if len(va_arr) >= 2 else 0.0
        tr_sr = (tr_mean / tr_std) if (np.isfinite(tr_mean) and tr_std > 1e-12) else float("nan")
        va_sr = (va_mean / va_std) if (np.isfinite(va_mean) and va_std > 1e-12) else float("nan")
        sign_flipped = bool(np.isfinite(tr_mean) and np.isfinite(va_mean) and (tr_mean * va_mean < 0.0))

        rows.append({
            "feature": str(col),
            "group": feat_to_group.get(str(col), "other"),
            "mean_corr": round(mean_all, 5),
            "abs_mean_corr": round(abs(mean_all), 5),
            "sharpe": round(sr_all, 4),
            "lo_sharpe": round(lo_sr, 4),
            "max_drawdown": round(dd_all, 4),
            "train_mean_corr": round(tr_mean, 5) if np.isfinite(tr_mean) else np.nan,
            "val_mean_corr": round(va_mean, 5) if np.isfinite(va_mean) else np.nan,
            "train_sharpe": round(tr_sr, 4) if np.isfinite(tr_sr) else np.nan,
            "val_sharpe": round(va_sr, 4) if np.isfinite(va_sr) else np.nan,
            "corr_decay": round(va_mean - tr_mean, 5) if (np.isfinite(tr_mean) and np.isfinite(va_mean)) else np.nan,
            "sign_flipped": sign_flipped,
        })

    return pd.DataFrame(rows).sort_values("abs_mean_corr", ascending=False, kind="stable").reset_index(drop=True)


def _build_macro_drift_table(
    train_moments: pd.DataFrame,
    val_moments: pd.DataFrame,
    feature_groups: Mapping[str, Sequence[str]],
) -> pd.DataFrame:
    """Compare streaming Train vs. Validation feature moments (mean shift, std ratio, Cohen's d, missingness delta)."""
    if train_moments.empty and val_moments.empty:
        return pd.DataFrame()
    feat_to_group: Dict[str, str] = {}
    for g_name, cols in feature_groups.items():
        for col in cols:
            feat_to_group[str(col)] = str(g_name)

    merged = train_moments.merge(val_moments, on="feature", suffixes=("_train", "_val"), how="outer")
    merged["group"] = merged["feature"].map(feat_to_group).fillna("other")
    merged["mean_shift"] = (merged["mean_val"] - merged["mean_train"]).round(5)
    merged["std_ratio"] = (merged["std_val"] / merged["std_train"].clip(lower=1e-6)).round(4)
    pooled_std = np.sqrt(0.5 * (merged["std_train"].fillna(0.0) ** 2 + merged["std_val"].fillna(0.0) ** 2)).clip(lower=1e-6)
    merged["cohens_d"] = ((merged["mean_val"] - merged["mean_train"]) / pooled_std).round(4)
    merged["abs_cohens_d"] = merged["cohens_d"].abs()
    merged["missing_delta_pct"] = (merged["missing_pct_val"] - merged["missing_pct_train"]).round(3)
    return merged.sort_values("abs_cohens_d", ascending=False, kind="stable").reset_index(drop=True)


def _build_macro_era_regimes(
    era_means_df: pd.DataFrame,
    era_summary_df: pd.DataFrame,
    benchmark_era_df: pd.DataFrame,
    *,
    n_regimes: int = 4,
) -> pd.DataFrame:
    """Cluster eras into macro market regimes using PCA + KMeans over era-mean feature vectors."""
    if era_means_df.empty or len(era_means_df) < 3:
        return era_summary_df.copy()

    clean = era_means_df.apply(pd.to_numeric, errors="coerce")
    clean = clean.fillna(clean.mean()).fillna(2.0)
    scaled = StandardScaler().fit_transform(clean.to_numpy(dtype=np.float64))
    n_comp = min(3, scaled.shape[0], scaled.shape[1])
    if float(np.sum(scaled ** 2)) <= 1e-12:
        proj = np.zeros((len(clean), n_comp), dtype=np.float64)
        regime_labels = np.zeros(len(clean), dtype=int)
    else:
        proj = PCA(n_components=n_comp, random_state=42).fit_transform(scaled)
        k_eff = min(max(2, int(n_regimes)), max(2, len(clean) - 1))
        regime_labels = KMeans(n_clusters=k_eff, random_state=42, n_init=10).fit_predict(proj)
    turbulence = np.linalg.norm(scaled, axis=1) / np.sqrt(max(1, scaled.shape[1]))

    regime_df = pd.DataFrame({
        "era": era_means_df.index.astype(int).to_numpy(),
        "pc1": proj[:, 0],
        "pc2": proj[:, 1] if n_comp > 1 else np.zeros(len(proj)),
        "pc3": proj[:, 2] if n_comp > 2 else np.zeros(len(proj)),
        "regime_id": regime_labels.astype(int),
        "feature_turbulence": np.round(turbulence, 4),
    })
    out = era_summary_df.merge(regime_df, on="era", how="left") if not era_summary_df.empty else regime_df
    if not benchmark_era_df.empty:
        b_reset = benchmark_era_df.copy()
        b_reset["era"] = b_reset.index.astype(int)
        out = out.merge(b_reset, on="era", how="left")
    return out.sort_values("era", kind="stable").reset_index(drop=True)


def _subsample_split_for_drift(
    df: pd.DataFrame,
    max_rows: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Uniformly subsample a DataFrame without replacement to bound adversarial drift runtime."""
    cap = max(10, int(max_rows))
    if len(df) <= cap:
        return df.reset_index(drop=True)
    idx = np.sort(rng.choice(len(df), size=cap, replace=False))
    return df.take(idx).reset_index(drop=True)


def compute_adversarial_era_drift(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feature_cols: Sequence[str],
    *,
    era_col: str = "era",
    max_rows_per_split: int = 30000,
    max_features: int = 200,
    n_splits: int = 3,
    top_n: int = 25,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Detect multivariate covariate shift via proxy-labeling (label=1 train vs label=0 val).

    Trains a regularized tree classifier on stacked `(train, val)` feature rows using stratified CV.
    An Adversarial ROC-AUC near 0.50 indicates stable joint feature distributions; values above
    0.65 flag structural covariate shift and feature importances pinpoint the drifting columns.
    """
    shared_cols = [str(c) for c in feature_cols if c in train_df.columns and c in val_df.columns]
    empty_payload: Dict[str, Any] = {
        "adversarial_auc": float("nan"),
        "severity": "insufficient_data",
        "n_train_rows": int(len(train_df)),
        "n_val_rows": int(len(val_df)),
        "n_features_evaluated": 0,
        "top_drifting_features_df": pd.DataFrame(),
        "era_shift_df": pd.DataFrame(),
        "plain_english_summary": "Insufficient shared features or rows to run adversarial drift analysis.",
    }
    if not shared_cols or len(train_df) < 20 or len(val_df) < 20:
        return empty_payload

    rng = np.random.default_rng(int(random_state))
    tr_sub = _subsample_split_for_drift(train_df, max_rows_per_split, rng)
    va_sub = _subsample_split_for_drift(val_df, max_rows_per_split, rng)

    if len(shared_cols) > int(max_features):
        keep_idx = np.sort(rng.choice(len(shared_cols), size=int(max_features), replace=False))
        eval_cols = [shared_cols[int(i)] for i in keep_idx]
    else:
        eval_cols = shared_cols

    X_tr = tr_sub[eval_cols].apply(pd.to_numeric, errors="coerce").fillna(0.5).to_numpy(dtype=np.float32)
    X_va = va_sub[eval_cols].apply(pd.to_numeric, errors="coerce").fillna(0.5).to_numpy(dtype=np.float32)
    X_all = np.vstack([X_tr, X_va])
    y_all = np.concatenate([
        np.ones(len(X_tr), dtype=np.int32),
        np.zeros(len(X_va), dtype=np.int32),
    ])

    k_splits = min(max(2, int(n_splits)), int(min(len(X_tr), len(X_va))))
    skf = StratifiedKFold(n_splits=k_splits, shuffle=True, random_state=int(random_state))
    oof_prob_train = np.full(len(y_all), 0.5, dtype=np.float64)
    imp_acc = np.zeros(len(eval_cols), dtype=np.float64)

    for tr_idx, te_idx in skf.split(X_all, y_all):
        clf = RandomForestClassifier(
            n_estimators=60,
            max_depth=6,
            min_samples_leaf=20,
            max_features="sqrt",
            n_jobs=-1,
            random_state=int(random_state),
        )
        clf.fit(X_all[tr_idx], y_all[tr_idx])
        probs = clf.predict_proba(X_all[te_idx])
        pos_col = int(np.where(clf.classes_ == 1)[0][0]) if 1 in clf.classes_ else probs.shape[1] - 1
        oof_prob_train[te_idx] = probs[:, pos_col]
        imp_acc += np.asarray(clf.feature_importances_, dtype=np.float64)

    auc = float(roc_auc_score(y_all, oof_prob_train))
    imp_mean = imp_acc / float(k_splits)
    imp_total = float(np.sum(imp_mean))
    imp_share = (100.0 * imp_mean / imp_total) if imp_total > 1e-12 else np.zeros_like(imp_mean)

    mean_tr = np.mean(X_tr, axis=0)
    mean_va = np.mean(X_va, axis=0)
    std_tr = np.std(X_tr, axis=0)
    std_va = np.std(X_va, axis=0)
    drift_df = (
        pd.DataFrame({
            "feature": eval_cols,
            "drift_importance": np.round(imp_mean, 6),
            "importance_share_pct": np.round(imp_share, 2),
            "mean_train": np.round(mean_tr, 4),
            "mean_val": np.round(mean_va, 4),
            "mean_shift": np.round(mean_va - mean_tr, 4),
            "std_ratio": np.round(std_va / np.maximum(std_tr, 1e-6), 4),
        })
        .sort_values("drift_importance", ascending=False, kind="stable")
        .reset_index(drop=True)
    )

    era_shift_df = pd.DataFrame()
    if era_col in tr_sub.columns and era_col in va_sub.columns:
        eras_all = np.concatenate([
            pd.to_numeric(tr_sub[era_col], errors="coerce").fillna(-1).to_numpy(dtype=np.int64),
            pd.to_numeric(va_sub[era_col], errors="coerce").fillna(-1).to_numpy(dtype=np.int64),
        ])
        split_labels = np.concatenate([
            np.repeat("train", len(tr_sub)),
            np.repeat("validation", len(va_sub)),
        ])
        tmp_era = pd.DataFrame({
            "era": eras_all,
            "split": split_labels,
            "prob_val_regime": 1.0 - oof_prob_train,
        })
        era_shift_df = (
            tmp_era.groupby(["era", "split"], sort=True)["prob_val_regime"]
            .mean()
            .reset_index()
            .sort_values("era", kind="stable")
            .reset_index(drop=True)
        )

    if auc >= 0.75:
        severity = "severe_shift"
    elif auc >= 0.65:
        severity = "moderate_shift"
    elif auc >= 0.57:
        severity = "mild_shift"
    else:
        severity = "stable"

    top_feat = str(drift_df["feature"].tolist()[0]) if not drift_df.empty else "n/a"
    summary = (
        f"Adversarial Proxy-Label Drift AUC={auc:.4f} ({severity}) across {len(eval_cols)} features "
        f"({len(tr_sub):,} train vs {len(va_sub):,} val rows); top drifting feature: {top_feat}."
    )
    return {
        "adversarial_auc": round(auc, 4),
        "severity": severity,
        "n_train_rows": int(len(tr_sub)),
        "n_val_rows": int(len(va_sub)),
        "n_features_evaluated": int(len(eval_cols)),
        "top_drifting_features_df": drift_df.head(max(1, int(top_n))).copy(),
        "all_drifting_features_df": drift_df,
        "era_shift_df": era_shift_df,
        "plain_english_summary": summary,
    }
