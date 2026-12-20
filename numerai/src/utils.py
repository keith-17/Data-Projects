"""utils.py — Shared NumeraiExtractions, per-ticker time-series extraction, diagnostics Parquet export, and CORR sanity-checked evaluation suite."""

from __future__ import annotations

import ctypes
import ctypes.util
import functools
import gc
import hashlib
import importlib
import inspect
import json
import os
import queue
import shutil
import subprocess
import sys
import textwrap
import threading
import time
import tracemalloc
import warnings
from collections import deque
from collections.abc import Mapping as MappingABC
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field, fields as dataclass_fields, replace as dataclass_replace
from datetime import datetime
from functools import partial
from operator import itemgetter
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, NullFormatter
import numpy as np
import pandas as pd
import psutil
from numerai_tools.scoring import (
    correlation_contribution,
    numerai_corr,
    sharpe_ratio as numerai_sharpe_ratio,
    spearman_correlation as numerai_spearman_correlation,
)

try:
    from numereval import numereval as _numereval_mod
    NUMEREVAL_AVAILABLE = True
except ImportError:
    _numereval_mod = None
    NUMEREVAL_AVAILABLE = False
try:
    import numerapi
except ImportError:
    numerapi = None
try:
    import seaborn as sns
except ImportError:
    sns = None
try:
    from IPython.display import display as ipython_display
except ImportError:
    ipython_display = None
try:
    import threadpoolctl as _threadpoolctl_mod
except ImportError:
    _threadpoolctl_mod = None
try:
    import numba as _numba_mod
except ImportError:
    _numba_mod = None
from scipy import special, stats
from scipy.stats import norm, spearmanr
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectFromModel, VarianceThreshold, r_regression
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Lasso
from sklearn.metrics import check_scoring, mean_absolute_error
from sklearn.model_selection import ParameterGrid, check_cv
from sklearn.preprocessing import KBinsDiscretizer, StandardScaler
from statsmodels.stats.diagnostic import acorr_ljungbox, acorr_lm
from statsmodels.tsa.stattools import adfuller

from quant_utils import (
    compute_drawdown_and_tuw,
    compute_hhi_concentration,
    compute_lo_adjusted_sharpe,
    compute_min_track_record_length,
    compute_per_era_fnc,
    compute_probabilistic_sharpe_ratio,
    compute_regime_structural_break,
    summarize_afml_backtest_diagnostics,
)
from visual_utils import resolve_reference_ladder_style

_ADFULLER_HAS_RESULT_OBJECT = "result_object" in inspect.signature(adfuller).parameters
_ACORR_LM_HAS_RESULT_OBJECT = "result_object" in inspect.signature(acorr_lm).parameters


def _run_adfuller(series_vals: np.ndarray, maxlag: int) -> Tuple[float, float]:
    """Run `adfuller` using `result_object=True` when supported, falling back to tuple indexing on older statsmodels."""
    if _ADFULLER_HAS_RESULT_OBJECT:
        adf_res = adfuller(series_vals, maxlag=maxlag, autolag=None, result_object=True)
        return float(adf_res.statistic), float(adf_res.pvalue)
    adf_res = adfuller(series_vals, maxlag=maxlag, autolag=None)
    return float(adf_res[0]), float(adf_res[1])


def _run_arch_lm_pvalue(corrs_arr: np.ndarray, nlags: int) -> float:
    """Compute Engle's ARCH-LM p-value via `acorr_lm(resid ** 2, ..., result_object=True)` with older-statsmodels fallback."""
    resid = corrs_arr - float(np.mean(corrs_arr))
    resid_sq = resid ** 2
    if _ACORR_LM_HAS_RESULT_OBJECT:
        lm_res = acorr_lm(resid_sq, nlags=nlags, result_object=True)
        return float(lm_res.lm_pvalue)
    lm_res = acorr_lm(resid_sq, nlags=nlags)
    return float(lm_res[1])

try:
    from skopt import Optimizer as SkOptimizer
    from skopt.space import Categorical as SkCategorical, Dimension as SkDimension
    SKOPT_AVAILABLE = True
except ImportError:
    SkOptimizer = None
    SkCategorical = None
    SkDimension = None
    SKOPT_AVAILABLE = False

try:
    from config import (
        CLASSIC_CONCURRENT_ROUNDS,
        CLASSIC_DAILY_CONCURRENT_ROUNDS,
        CLASSIC_SETTLEMENT_ROUNDS,
        CLASSIC_TRADING_DAYS_PER_WEEK,
        CLASSIC_WEEKLY_EFFECTIVE_ROUNDS,
        CORR_SANITY_HIGH_THRESHOLD,
        CORR_SANITY_LOW_THRESHOLD,
        DEFAULT_HEADLINE_STAKING_BASIS,
        DEFAULT_PAYOUT_FACTOR,
        DEFAULT_RISK_FREE_RATE_ANNUAL,
        DEFAULT_ROUND_TRIP_FRICTION_PCT,
        DEFAULT_START_CAPITAL_GBP,
        LIVE_PAYOUT_FACTOR,
        OFFICIAL_V3_CONTRACT_PAYOUT_FACTOR,
        PRE_1393_CLIP_MAX,
        PRE_1393_CLIP_MIN,
        PRE_1393_CORR_WEIGHT,
        PRE_1393_MMC_WEIGHT,
        R1393_CLIP_MAX,
        R1393_CLIP_MIN,
        R1393_CORR_WEIGHT,
        R1393_MMC_WEIGHT,
        R1393_START_DATE,
        R1393_START_ERA,
        R1399_START_DATE,
        R1399_START_ERA,
        REALISTIC_BMC_PROXY_HAIRCUT,
        SHARPE_OFFICIAL_CEILING,
        STAKING_BASIS_PRE_1393,
        STAKING_BASIS_REALISTIC_LIVE,
        STAKING_BASIS_SCORE_ONLY,
        STAKING_BASIS_TEXTBOOK,
        STAKING_BASIS_V3_CONTRACT,
        STRESS_LOW_PAYOUT_FACTOR,
        UNREALISTIC_CAGR_WARNING_PCT,
        StakingBasis,
    )
except ImportError:
    from .config import (
        CLASSIC_CONCURRENT_ROUNDS,
        CLASSIC_DAILY_CONCURRENT_ROUNDS,
        CLASSIC_SETTLEMENT_ROUNDS,
        CLASSIC_TRADING_DAYS_PER_WEEK,
        CLASSIC_WEEKLY_EFFECTIVE_ROUNDS,
        CORR_SANITY_HIGH_THRESHOLD,
        CORR_SANITY_LOW_THRESHOLD,
        DEFAULT_HEADLINE_STAKING_BASIS,
        DEFAULT_PAYOUT_FACTOR,
        DEFAULT_RISK_FREE_RATE_ANNUAL,
        DEFAULT_ROUND_TRIP_FRICTION_PCT,
        DEFAULT_START_CAPITAL_GBP,
        LIVE_PAYOUT_FACTOR,
        OFFICIAL_V3_CONTRACT_PAYOUT_FACTOR,
        PRE_1393_CLIP_MAX,
        PRE_1393_CLIP_MIN,
        PRE_1393_CORR_WEIGHT,
        PRE_1393_MMC_WEIGHT,
        R1393_CLIP_MAX,
        R1393_CLIP_MIN,
        R1393_CORR_WEIGHT,
        R1393_MMC_WEIGHT,
        R1393_START_DATE,
        R1393_START_ERA,
        R1399_START_DATE,
        R1399_START_ERA,
        REALISTIC_BMC_PROXY_HAIRCUT,
        SHARPE_OFFICIAL_CEILING,
        STAKING_BASIS_PRE_1393,
        STAKING_BASIS_REALISTIC_LIVE,
        STAKING_BASIS_SCORE_ONLY,
        STAKING_BASIS_TEXTBOOK,
        STAKING_BASIS_V3_CONTRACT,
        STRESS_LOW_PAYOUT_FACTOR,
        UNREALISTIC_CAGR_WARNING_PCT,
        StakingBasis,
    )

FORBIDDEN_FEATURE_COLS = frozenset({
    "era",
    "date",
    "data_type",
    "id",
    "numerai_ticker",
    "week_no",
    "year_horizon",
    "target",
})

_MEMORY_GUARD_CONFIG: Dict[str, Any] = {
    "enabled": True,
    "min_free_gb": 3.0,
    "max_fraction": 0.80,
}

_TIME_GUARD_CONFIG: Dict[str, Any] = {
    "enabled": True,
    "max_candidate_seconds": 1800.0,
    "cv_active": False,
}
_TIME_GUARD_TLS = threading.local()
_ABORTED_CANDIDATE_LOCK = threading.Lock()
_ABORTED_CANDIDATE_KEYS: set[str] = set()
_INNER_CORR_MAX_WORKERS: Optional[int] = None
_INNER_CORR_WORKERS_LOCK = threading.Lock()

_TF_BACKEND_CACHE: Dict[str, Any] = {
    "checked": False,
    "module": None,
}

TF_GPU_DISABLE_ENV_VAR = "NUMERAI_DISABLE_TF_GPU"


def is_tf_gpu_backend_disabled() -> bool:
    """Return True when `NUMERAI_DISABLE_TF_GPU` is set to a truthy value (`1`, `true`, `yes`, `on`)."""
    return str(os.environ.get(TF_GPU_DISABLE_ENV_VAR, "")).strip().lower() in ("1", "true", "yes", "on")


def get_tf_backend() -> Optional[Any]:
    """Lazily import TensorFlow once per process ONLY when a GPU is available.

    On CPU-only environments, returns `None` immediately without importing TensorFlow (avoiding
    ~20s import/CUDA init overhead, extra RAM, and slower CPU dispatch vs. NumPy BLAS).

    Set `NUMERAI_DISABLE_TF_GPU=1` in GPU model notebooks (XGBoost / CatBoost / PyTorch) so TensorFlow
    never claims VRAM: its BFC allocator does not release memory back to CUDA (even with memory growth),
    which starves other GPU libraries in the same process. All callers fall back to NumPy.
    """
    if is_tf_gpu_backend_disabled():
        return None
    if _TF_BACKEND_CACHE["checked"]:
        return _TF_BACKEND_CACHE["module"]
    _TF_BACKEND_CACHE["checked"] = True
    try:
        has_nvidia_smi = shutil.which("nvidia-smi") is not None
        if not has_nvidia_smi:
            _TF_BACKEND_CACHE["module"] = None
            return None
        probe = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=3)
        if probe.returncode != 0 or "GPU " not in (probe.stdout or ""):
            _TF_BACKEND_CACHE["module"] = None
            return None

        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        tf_mod = importlib.import_module("tensorflow")

        gpus = tf_mod.config.list_physical_devices("GPU")
        if not gpus:
            _TF_BACKEND_CACHE["module"] = None
            return None
        for gpu in gpus:
            try:
                tf_mod.config.experimental.set_memory_growth(gpu, True)
            except Exception:
                pass
        _TF_BACKEND_CACHE["module"] = tf_mod
    except Exception:
        _TF_BACKEND_CACHE["module"] = None
    return _TF_BACKEND_CACHE["module"]


def configure_memory_guard(
    enabled: bool = True,
    min_free_gb: float = 3.0,
    max_fraction: float = 0.80,
) -> Dict[str, Any]:
    """Configure the explicit RAM fail-safe guard (`enabled=False` turns it off completely)."""
    _MEMORY_GUARD_CONFIG["enabled"] = bool(enabled)
    _MEMORY_GUARD_CONFIG["min_free_gb"] = max(0.0, float(min_free_gb))
    _MEMORY_GUARD_CONFIG["max_fraction"] = float(np.clip(float(max_fraction), 0.10, 0.99))
    return dict(_MEMORY_GUARD_CONFIG)


def configure_time_guard(
    enabled: bool = True,
    max_candidate_seconds: float = 1800.0,
) -> Dict[str, Any]:
    """Configure the explicit per-candidate wall-clock time fail-safe (`enabled=False` turns it off completely)."""
    _TIME_GUARD_CONFIG["enabled"] = bool(enabled)
    _TIME_GUARD_CONFIG["max_candidate_seconds"] = max(0.0, float(max_candidate_seconds))
    return dict(_TIME_GUARD_CONFIG)


def is_cv_time_guard_active() -> bool:
    """Return True only when time guard is enabled AND a CV search (`BayesSearchCV`/`GridSearchCV`) is active."""
    return bool(_TIME_GUARD_CONFIG.get("enabled", True)) and bool(_TIME_GUARD_CONFIG.get("cv_active", False))


def set_active_fold_start(start_time: Optional[float]) -> None:
    """Set or clear the current thread's CV fold start timestamp."""
    _TIME_GUARD_TLS.fold_start_t = None if start_time is None else float(start_time)


def clear_active_fold_start() -> None:
    """Clear the current thread's CV fold start timestamp."""
    set_active_fold_start(None)


def get_active_fold_start() -> Optional[float]:
    """Return the current thread's CV fold start timestamp, or None outside CV folds."""
    return getattr(_TIME_GUARD_TLS, "fold_start_t", None)


def _resolve_inner_corr_max_workers(default_cap: int = 4) -> int:
    """Return the effective thread cap for inner correlation computation."""
    base_workers = min(max(1, int(default_cap)), os.cpu_count() or 1)
    with _INNER_CORR_WORKERS_LOCK:
        limit = _INNER_CORR_MAX_WORKERS
    if limit is None:
        return base_workers
    return max(1, min(base_workers, int(limit)))


class limit_inner_parallelism:
    """Context manager capping inner correlation workers and BLAS/OpenMP threadpools."""

    def __init__(self, n_threads: int = 1) -> None:
        self.n_threads = max(1, int(n_threads))
        self._prev_corr_workers: Optional[int] = None
        self._tp_controller: Optional[Any] = None

    def __enter__(self) -> "limit_inner_parallelism":
        global _INNER_CORR_MAX_WORKERS
        with _INNER_CORR_WORKERS_LOCK:
            self._prev_corr_workers = _INNER_CORR_MAX_WORKERS
            _INNER_CORR_MAX_WORKERS = self.n_threads
        if _threadpoolctl_mod is not None:
            try:
                ctrl = _threadpoolctl_mod.threadpool_limits(limits=self.n_threads)
                ctrl.__enter__()
                self._tp_controller = ctrl
            except Exception:
                self._tp_controller = None
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        global _INNER_CORR_MAX_WORKERS
        try:
            if self._tp_controller is not None:
                try:
                    self._tp_controller.__exit__(exc_type, exc_val, exc_tb)
                finally:
                    self._tp_controller = None
        finally:
            with _INNER_CORR_WORKERS_LOCK:
                _INNER_CORR_MAX_WORKERS = self._prev_corr_workers
        return False


def candidate_param_key(estimator: Any) -> str:
    """Build a deterministic key for a CV candidate's hyperparameters."""
    try:
        params = estimator.get_params(deep=True)
        items = sorted((str(k), repr(v)) for k, v in params.items())
        return "|".join(f"{k}={v}" for k, v in items)
    except Exception:
        return repr(estimator)


def mark_candidate_aborted(candidate_key: str) -> None:
    """Record a candidate parameter signature as aborted so remaining CV folds are skipped immediately."""
    if not candidate_key:
        return
    with _ABORTED_CANDIDATE_LOCK:
        _ABORTED_CANDIDATE_KEYS.add(candidate_key)


def is_candidate_aborted(candidate_key: str) -> bool:
    """Return True if any earlier fold of this candidate already aborted."""
    if not candidate_key:
        return False
    with _ABORTED_CANDIDATE_LOCK:
        return candidate_key in _ABORTED_CANDIDATE_KEYS


def check_time_budget(
    start_time: Optional[float] = None,
    *,
    context: str = "",
    max_seconds: Optional[float] = None,
) -> bool:
    """Fail-safe wall-clock check: raises `TimeoutError` if elapsed time exceeds `max_candidate_seconds`.

    When `_TIME_GUARD_CONFIG['enabled']` is `False` (or `start_time` is None and no active CV fold
    start is set, or limit <= 0), returns `True`. When an active CV fold start timestamp is set and
    `max_seconds` is None, uses the earlier of `start_time` and the fold start so sub-loops cannot
    reset the fold's wall-clock budget.
    """
    if not bool(_TIME_GUARD_CONFIG.get("enabled", True)):
        return True
    active_fold_start = get_active_fold_start()
    if start_time is None:
        if active_fold_start is None:
            return True
        effective_start = float(active_fold_start)
    elif active_fold_start is not None and max_seconds is None:
        effective_start = min(float(start_time), float(active_fold_start))
    else:
        effective_start = float(start_time)
    limit_s = float(_TIME_GUARD_CONFIG["max_candidate_seconds"] if max_seconds is None else max_seconds)
    if limit_s <= 0.0:
        return True
    elapsed_s = float(time.perf_counter() - effective_start)
    if elapsed_s > limit_s:
        ctx = f"[{context}] " if context else ""
        msg = (
            f"[TIME FAIL-SAFE] {ctx}Aborting candidate: elapsed {elapsed_s:.1f}s "
            f"exceeds max_candidate_seconds={limit_s:.1f}s."
        )
        print(msg)
        _reclaim_cached_memory()
        raise TimeoutError(msg)
    return True


def _read_cgroup_available_bytes() -> Optional[int]:
    """Read remaining container RAM from Linux cgroup v2 or v1 (used on Kaggle CPU/GPU VMs)."""
    cgroup_pairs = (
        (Path("/sys/fs/cgroup/memory.max"), Path("/sys/fs/cgroup/memory.current")),
        (Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"), Path("/sys/fs/cgroup/memory/memory.usage_in_bytes")),
    )
    for limit_path, usage_path in cgroup_pairs:
        try:
            if limit_path.is_file() and usage_path.is_file():
                raw_limit = limit_path.read_text(encoding="utf-8").strip()
                if raw_limit.isdigit():
                    cgroup_limit_bytes = int(raw_limit)
                    cgroup_used_bytes = int(usage_path.read_text(encoding="utf-8").strip())
                    if 0 < cgroup_limit_bytes < (1 << 60):
                        return max(0, cgroup_limit_bytes - cgroup_used_bytes)
        except (OSError, ValueError):
            continue
    return None


def _read_host_available_bytes() -> Optional[int]:
    """Read host available RAM cross-platform via `psutil.virtual_memory().available`."""
    try:
        return int(psutil.virtual_memory().available)
    except Exception:
        return None


def get_available_memory_bytes() -> Optional[int]:
    """Return conservative available RAM in bytes (minimum of container cgroup headroom and host available RAM)."""
    candidates = [value for value in (_read_cgroup_available_bytes(), _read_host_available_bytes()) if value is not None]
    return min(candidates) if candidates else None


def _reclaim_cached_memory() -> None:
    """Clear per-process extraction/LightGBM caches (if loaded) and run garbage collection."""
    baseline_module = sys.modules.get("baseline_utils")
    if baseline_module is not None and hasattr(baseline_module, "clear_extraction_cache"):
        baseline_module.clear_extraction_cache()
    lgbm_module = sys.modules.get("lgbm_utils")
    if lgbm_module is not None and hasattr(lgbm_module, "clear_lgb_dataset_cache"):
        lgbm_module.clear_lgb_dataset_cache()
    gc.collect()


def _exceeds_memory_budget(
    estimated_allocation_bytes: int,
    available_memory_bytes: int,
    minimum_free_bytes: int,
    max_memory_fraction: float,
) -> bool:
    """Return True if allocating `estimated_allocation_bytes` breaches either the free-RAM floor or fraction cap."""
    breaches_free_floor = (available_memory_bytes - estimated_allocation_bytes) < minimum_free_bytes
    breaches_fraction_limit = estimated_allocation_bytes > int(available_memory_bytes * max_memory_fraction)
    return bool(breaches_free_floor or breaches_fraction_limit)


_MEMORY_GUARD_LOCK = threading.Lock()


def get_process_memory_rss_bytes() -> Optional[int]:
    """Return current process resident set size (RSS) in bytes, or None if unavailable."""
    try:
        return int(psutil.Process(os.getpid()).memory_info().rss)
    except Exception:
        return None


def log_memory_snapshot(label: str, *, quiet: bool = False) -> Dict[str, Optional[float]]:
    """Capture and optionally print current process RSS and available RAM in GB."""
    rss_bytes = get_process_memory_rss_bytes()
    avail_bytes = get_available_memory_bytes()
    rss_gb = None if rss_bytes is None else float(rss_bytes) / (1024 ** 3)
    avail_gb = None if avail_bytes is None else float(avail_bytes) / (1024 ** 3)
    if not quiet:
        rss_str = f"{rss_gb:.2f} GB" if rss_gb is not None else "n/a"
        avail_str = f"{avail_gb:.2f} GB" if avail_gb is not None else "n/a"
        print(f"[MEM | {label}] rss={rss_str} | avail={avail_str}")
    return {"rss_gb": rss_gb, "avail_gb": avail_gb}


def resolve_cv_parallelism(
    n_rows: int,
    n_cols: int,
    *,
    avail_cpus: Optional[int] = None,
    avail_memory_bytes: Optional[int] = None,
    requested_n_jobs: int = -1,
    n_splits: int = 5,
    linear_tree: bool = False,
    bytes_per_cell: float = 4.0,
    safety_fraction: float = 0.50,
    min_free_gb: float = 3.0,
    large_matrix_cell_threshold: int = 250_000 * 500,
) -> Tuple[int, int]:
    """Choose RAM-safe `(cv_n_jobs, inner_threads)` for outer CV vs. inner estimator threading."""
    cpus = max(1, int(avail_cpus if avail_cpus is not None else (os.cpu_count() or 1)))
    if int(requested_n_jobs) == 1:
        return 1, 1
    max_outer = min(2, cpus, max(1, int(n_splits)))
    if max_outer <= 1:
        return 1, cpus

    cells = max(0, int(n_rows)) * max(0, int(n_cols))
    if cells >= int(large_matrix_cell_threshold):
        return 1, cpus

    effective_bpc = max(float(bytes_per_cell), 12.0 if bool(linear_tree) else 4.0)
    per_fold_bytes = int(cells * effective_bpc * 2.5)
    avail_bytes = get_available_memory_bytes() if avail_memory_bytes is None else int(avail_memory_bytes)
    if avail_bytes is not None and per_fold_bytes > 0:
        min_free_bytes = int(max(0.0, float(min_free_gb)) * (1024 ** 3))
        two_fold_bytes = per_fold_bytes * max_outer
        if (avail_bytes - two_fold_bytes) < min_free_bytes or two_fold_bytes > int(avail_bytes * float(safety_fraction)):
            return 1, cpus

    return max_outer, max(1, cpus // max_outer)


def check_memory_budget(
    estimated_bytes: int,
    *,
    context: str = "",
    min_free_gb: Optional[float] = None,
    max_fraction: Optional[float] = None,
    min_check_mb: float = 64.0,
) -> bool:
    """Fail-safe RAM preflight check: raises `MemoryError` if a candidate allocation would breach the safety floor."""
    if not bool(_MEMORY_GUARD_CONFIG.get("enabled", True)):
        return True
    estimated_allocation_bytes = max(0, int(estimated_bytes))
    minimum_check_bytes = int(max(0.0, float(min_check_mb)) * (1024 ** 2))
    if estimated_allocation_bytes == 0 or estimated_allocation_bytes < minimum_check_bytes:
        return True

    minimum_free_gb = float(_MEMORY_GUARD_CONFIG["min_free_gb"] if min_free_gb is None else min_free_gb)
    max_memory_fraction = float(_MEMORY_GUARD_CONFIG["max_fraction"] if max_fraction is None else max_fraction)
    minimum_free_bytes = int(max(0.0, minimum_free_gb) * (1024 ** 3))
    with _MEMORY_GUARD_LOCK:
        available_memory_bytes = get_available_memory_bytes()
        if available_memory_bytes is None:
            return True

        if _exceeds_memory_budget(estimated_allocation_bytes, available_memory_bytes, minimum_free_bytes, max_memory_fraction):
            _reclaim_cached_memory()
            available_memory_bytes = get_available_memory_bytes()
            if available_memory_bytes is None:
                return True
            if _exceeds_memory_budget(estimated_allocation_bytes, available_memory_bytes, minimum_free_bytes, max_memory_fraction):
                estimated_allocation_gb = estimated_allocation_bytes / (1024 ** 3)
                available_memory_gb = available_memory_bytes / (1024 ** 3)
                context_label = f" [{context}]" if context else ""
                message = (
                    f"[MEMORY FAIL-SAFE]{context_label} Aborting candidate: estimated allocation "
                    f"{estimated_allocation_gb:.2f} GB exceeds safe budget (available={available_memory_gb:.2f} GB, "
                    f"min_free_gb={minimum_free_gb:.2f} GB, max_fraction={max_memory_fraction:.0%})."
                )
                print(message)
                raise MemoryError(message)
    return True


def _decode_structured(value: Any) -> Any:
    """Decode JSON-encoded tuples/lists/dicts used inside `skopt.space.Categorical`."""
    if isinstance(value, str):
        stripped = value.strip()
        if stripped in ("None", "none", "null"):
            return None
        if (stripped.startswith("[") and stripped.endswith("]")) or (
            stripped.startswith("{") and stripped.endswith("}")
        ):
            try:
                parsed = json.loads(stripped)
                return tuple(parsed) if isinstance(parsed, list) else parsed
            except (ValueError, TypeError):
                return value
    return value


def _encode_skopt_item(val: Any) -> Any:
    if isinstance(val, (tuple, list, dict)):
        return json.dumps(val, sort_keys=True)
    return val


def _quantize_1d_array(
    arr: np.ndarray,
    strategy: str = "zscore",
    fitted_scaler: Optional[StandardScaler] = None,
) -> np.ndarray:
    """Quantize a 1D float array into `0..4` (`np.int8`) using frozen `fitted_scaler`, `KBinsDiscretizer`, or sample z-score."""
    if len(arr) == 0:
        return np.empty(0, dtype=np.int8)
    finite = np.isfinite(arr)
    if not finite.any():
        return np.full(len(arr), 2, dtype=np.int8)
    clean = np.where(finite, arr, np.nanmedian(arr[finite]))
    if fitted_scaler is not None:
        scale_val = float(fitted_scaler.scale_[0]) if hasattr(fitted_scaler, "scale_") and fitted_scaler.scale_ is not None else 1.0
        if scale_val <= 1e-12:
            return np.full(len(arr), 2, dtype=np.int8)
        z_scores = fitted_scaler.transform(clean.reshape(-1, 1)).ravel()
        binned = np.rint(np.clip(z_scores, -2.0, 2.0) + 2.0)
        return np.clip(binned, 0, 4).astype(np.int8)
    std = float(np.std(clean))
    if std <= 1e-12:
        return np.full(len(arr), 2, dtype=np.int8)
    if strategy == "quantile" and len(np.unique(clean)) >= 5:
        raw_edges = np.quantile(clean, (0.2, 0.4, 0.6, 0.8))
        # Deduplicate collapsed quantile edges (ties) cleanly without KBinsDiscretizer UserWarnings
        unique_edges = raw_edges[np.concatenate(([True], np.diff(raw_edges) > 1e-8))]
        if len(unique_edges) > 0:
            binned = np.searchsorted(unique_edges, clean, side="right")
            return np.clip(binned, 0, 4).astype(np.int8)
    z_scores = (clean - float(np.mean(clean))) / std
    binned = np.rint(np.clip(z_scores, -2.0, 2.0) + 2.0)
    return np.clip(binned, 0, 4).astype(np.int8)


def _safe_autocorr(values: Any, lag: int = 1) -> float:
    """Zero-division-safe lag-k autocorrelation (avoids numpy `c /= stddev` RuntimeWarning on constant slices)."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    arr = arr[np.isfinite(arr)]
    k = max(1, int(lag))
    if len(arr) <= k + 1:
        return 0.0
    x0 = arr[:-k]
    x1 = arr[k:]
    c0 = x0 - float(np.mean(x0))
    c1 = x1 - float(np.mean(x1))
    denom = float(np.sqrt(np.dot(c0, c0) * np.dot(c1, c1)))
    if not np.isfinite(denom) or denom <= 1e-12:
        return 0.0
    val = float(np.dot(c0, c1) / denom)
    return val if np.isfinite(val) else 0.0


def _quantize_era_series_group(group: pd.Series, *, strategy: str) -> np.ndarray:
    """Quantize one era's numeric Series slice into `0..4` `np.int8` bins."""
    return _quantize_1d_array(group.to_numpy(dtype=np.float64, copy=False), strategy=strategy)


def quantize_to_5bins(
    values: np.ndarray,
    strategy: str = "zscore",
    *,
    eras: Optional[Any] = None,
    quantize_scope: str = "era",
    fitted_scaler: Optional[StandardScaler] = None,
) -> np.ndarray:
    """Centralized 5-bin (`0..4` `np.int8`) quantizer supporting `'era'` (per-era cross-sectional), `'train_fit'` (frozen `StandardScaler`), and `'global'` scopes."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    if len(arr) == 0:
        return np.empty(0, dtype=np.int8)
    scope = str(quantize_scope or "era").strip().lower()
    if scope == "train_fit" and fitted_scaler is not None:
        return _quantize_1d_array(arr, strategy=strategy, fitted_scaler=fitted_scaler)
    if scope == "era" and eras is not None:
        era_arr = np.asarray(eras).ravel()
        if len(era_arr) == len(arr):
            s = pd.Series(arr)
            out = s.groupby(era_arr, sort=False).transform(
                partial(_quantize_era_series_group, strategy=strategy)
            )
            return out.to_numpy(dtype=np.int8)
    return _quantize_1d_array(arr, strategy=strategy)


_quantize_to_5bins = quantize_to_5bins


def _parse_pipe_tokens(option: Any, valid_tokens: Sequence[str]) -> set:
    """Parse a `'|'`-delimited string option (or boolean `True` for all valid tokens) into a set of active tokens."""
    if option in (None, False, "None", "none", "null", ""):
        return set()
    if option is True:
        return set(valid_tokens)
    tokens: set = set()
    for part in str(option).lower().replace(",", "|").split("|"):
        part = part.strip()
        if part in valid_tokens:
            tokens.add(part)
        elif part in ("all", "both", "true"):
            tokens.update(valid_tokens)
    return tokens


def _all_integer_dtypes(df: pd.DataFrame) -> bool:
    """True when every column in `df` has a non-nullable NumPy integer dtype (guaranteed no NaNs)."""
    return all(
        isinstance(dt, np.dtype) and np.issubdtype(dt, np.integer)
        for dt in df.dtypes
    )


def _all_numeric_dtypes(df: pd.DataFrame) -> bool:
    """True when every column in `df` is already numeric (`int8`, `int16`, `int32`, `float32`, etc.)."""
    return all(pd.api.types.is_numeric_dtype(dt) for dt in df.dtypes)


def _impute_era_series_group(series: pd.Series, *, agg_fn: str) -> pd.Series:
    """Impute missing values in one era group using its within-era mean or median."""
    fill_value = series.mean() if agg_fn == "mean" else series.median()
    return series.fillna(fill_value)


def _fill_missing_features(
    df: pd.DataFrame,
    missing_fill_value: Any = 2.0,
    era_series: Optional[pd.Series] = None,
    learned_fill_map: Optional[pd.Series] = None,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Impute missing values using `sklearn.impute.SimpleImputer` for constant/mean/median and `groupby(era)` for `'era_mean'`/`'era_median'`.

    Fast-paths already-numeric DataFrames (`int8`/`int16`/`int32`/`float32`) with no missing values without
    copying or upcasting to `float64`. When imputation is required, operates in `np.float32`.
    """
    cols = df.columns
    if len(cols) == 0:
        return df, pd.Series(dtype=np.float32)

    all_numeric = _all_numeric_dtypes(df)
    if all_numeric:
        numeric_df = df
    else:
        numeric_df = df.copy()
        for col in cols:
            if not pd.api.types.is_numeric_dtype(numeric_df[col].dtype):
                numeric_df[col] = pd.to_numeric(numeric_df[col], errors="coerce").astype(np.float32)

    has_missing = False if _all_integer_dtypes(numeric_df) else bool(numeric_df.isna().any().any())

    mode = "2.0" if missing_fill_value is None else str(missing_fill_value).strip().lower()
    const_val: Optional[float] = None
    if missing_fill_value is None or mode in ("middle", "2", "2.0"):
        const_val = 2.0
    elif mode in ("zero", "min", "0", "0.0"):
        const_val = 0.0
    elif mode in ("max", "4", "4.0"):
        const_val = 4.0
    elif isinstance(missing_fill_value, (int, float, np.number)):
        const_val = float(missing_fill_value)

    if const_val is not None:
        col_defaults = pd.Series(np.float32(const_val), index=cols, dtype=np.float32)
        if not has_missing:
            return numeric_df, col_defaults
        imputer = SimpleImputer(strategy="constant", fill_value=np.float32(const_val), keep_empty_features=True)
        imputed_arr = imputer.fit_transform(numeric_df.to_numpy(dtype=np.float32, copy=False))
        return pd.DataFrame(np.asarray(imputed_arr, dtype=np.float32), index=numeric_df.index, columns=cols), col_defaults

    if learned_fill_map is not None:
        col_defaults = learned_fill_map.reindex(cols).fillna(2.0).astype(np.float32)
    else:
        if not has_missing:
            stats_series = (
                numeric_df.median(numeric_only=True)
                if mode in ("median", "era_median")
                else numeric_df.mean(numeric_only=True)
            )
            col_defaults = stats_series.reindex(cols).fillna(2.0).astype(np.float32)
        else:
            base_strategy = "median" if mode in ("median", "era_median") else "mean"
            imputer = SimpleImputer(strategy=base_strategy, keep_empty_features=True)
            imputer.fit(numeric_df.to_numpy(dtype=np.float32, copy=False))
            stats_arr = np.where(np.isfinite(imputer.statistics_), imputer.statistics_, 2.0).astype(np.float32)
            col_defaults = pd.Series(stats_arr, index=cols, dtype=np.float32)

    if not has_missing:
        return numeric_df, col_defaults

    if mode in ("era_mean", "era_median") and era_series is not None:
        agg_fn = "mean" if mode == "era_mean" else "median"
        era_filled = numeric_df.astype(np.float32, copy=False).groupby(era_series).transform(
            partial(_impute_era_series_group, agg_fn=agg_fn)
        )
        return era_filled.fillna(col_defaults).fillna(np.float32(2.0)).astype(np.float32, copy=False), col_defaults

    return numeric_df.astype(np.float32, copy=False).fillna(col_defaults).fillna(np.float32(2.0)), col_defaults


def extract_pinned_params(space: Mapping[str, Any]) -> Dict[str, Any]:
    """Return decoded `{param: value}` pairs for every single-category dimension in `space`."""
    pinned: Dict[str, Any] = {}
    for key, dim in space.items():
        if hasattr(dim, "categories") and len(dim.categories) == 1:
            pinned[key] = _decode_structured(dim.categories[0])
        elif isinstance(dim, (list, tuple)) and len(dim) == 1:
            pinned[key] = _decode_structured(dim[0])
    return pinned


def drop_constant_dims(space: Mapping[str, Any], pipeline: Any) -> Dict[str, Any]:
    """Pin any single-category search dimension onto `pipeline` and remove it from the active Bayesian search space."""
    active: Dict[str, Any] = {}
    pinned = extract_pinned_params(space)
    for key, dim in space.items():
        if key not in pinned:
            active[key] = dim
    if pinned and pipeline is not None:
        pipeline.set_params(**pinned)
    return active


def prepare_bayesian_space(space: Mapping[str, Any]) -> Dict[str, Any]:
    """Normalize a Bayesian search dictionary so lists/tuples/dicts are skopt-compatible."""
    if not SKOPT_AVAILABLE or SkCategorical is None:
        return dict(space)
    out: Dict[str, Any] = {}
    for key, val in space.items():
        if isinstance(val, (list, tuple)):
            out[key] = SkCategorical([_encode_skopt_item(item) for item in val])
        elif hasattr(val, "categories"):
            out[key] = SkCategorical([_encode_skopt_item(item) for item in val.categories])
        else:
            out[key] = val
    return out


def _is_inactive(val: Any) -> bool:
    return val in (None, False, 0, "None", "none", "null", "")


def _canonicalize_candidate_params(candidate: Mapping[str, Any]) -> Dict[str, Any]:
    """Canonicalize inactive conditional parameters to a sentinel so `deduplicate_param_grid` prunes no-op combinations."""
    canon = dict(candidate)
    if _is_inactive(canon.get("estimator__extractor__sparse_selector")):
        if "estimator__extractor__sparse_alpha" in canon:
            canon["estimator__extractor__sparse_alpha"] = "__INACTIVE__"
    if not bool(canon.get("estimator__extractor__include_rolling_era", False)):
        if "estimator__extractor__rolling_era_windows" in canon:
            canon["estimator__extractor__rolling_era_windows"] = "__INACTIVE__"
    if not bool(canon.get("estimator__extractor__include_lag_diff", False)):
        if "estimator__extractor__era_lag_scales" in canon:
            canon["estimator__extractor__era_lag_scales"] = "__INACTIVE__"
    if _is_inactive(canon.get("estimator__extractor__fourier_order")):
        if "estimator__extractor__fourier_period_eras" in canon:
            canon["estimator__extractor__fourier_period_eras"] = "__INACTIVE__"
    tk_feat = canon.get("estimator__extractor__ticker_features")
    if _is_inactive(tk_feat):
        if "estimator__extractor__ticker_windows" in canon:
            canon["estimator__extractor__ticker_windows"] = "__INACTIVE__"
        if "estimator__extractor__ticker_lag_steps" in canon:
            canon["estimator__extractor__ticker_lag_steps"] = "__INACTIVE__"
    elif tk_feat is not True and "raw_lags" not in str(tk_feat).lower() and "all" not in str(tk_feat).lower():
        if "estimator__extractor__ticker_lag_steps" in canon:
            canon["estimator__extractor__ticker_lag_steps"] = "__INACTIVE__"
    if _is_inactive(canon.get("estimator__extractor__correlation_method")):
        if "estimator__extractor__abs_corr" in canon:
            canon["estimator__extractor__abs_corr"] = "__INACTIVE__"
    if str(canon.get("estimator__era_weighting") or "").strip().lower() != "recency_exp":
        if "estimator__recency_decay" in canon:
            canon["estimator__recency_decay"] = "__INACTIVE__"
    if _is_inactive(canon.get("estimator__correlation_method")):
        if "estimator__abs_corr" in canon:
            canon["estimator__abs_corr"] = "__INACTIVE__"
    if _is_inactive(canon.get("estimator__walk_forward_step_eras")):
        if "estimator__walk_forward_window" in canon:
            canon["estimator__walk_forward_window"] = "__INACTIVE__"
    p_mode = canon.get("estimator__persistence_mode")
    if str(p_mode or "").strip().lower() != "rolling_mean":
        if "estimator__persistence_window" in canon:
            canon["estimator__persistence_window"] = "__INACTIVE__"
    if _is_inactive(p_mode) or str(p_mode).strip().lower() == "zero_rule":
        for p_key in ("estimator__persistence_lag", "estimator__persistence_window", "estimator__smoothing"):
            if p_key in canon:
                canon[p_key] = "__INACTIVE__"
    return canon


def _extract_skopt_dimension_categories(dim: Any) -> List[Any]:
    """Return the category list from a skopt categorical dimension, or an empty list."""
    return list(dim.categories) if hasattr(dim, "categories") else []


def build_conditional_bayesian_spaces(
    space: Mapping[str, Any],
    total_n_iter: int = 12,
) -> Any:
    """Split a Bayesian search space into conditional `(subspace, n_iter)` tuples so inactive child parameters are not wasted."""
    prepared = prepare_bayesian_space(space)
    if not SKOPT_AVAILABLE or SkCategorical is None or int(total_n_iter) < 4:
        return prepared

    # 1. PersistenceEstimator conditional split (`None` vs `last`/`expanding_mean` vs `rolling_mean`)
    if "estimator__persistence_mode" in prepared:
        modes = _extract_skopt_dimension_categories(prepared["estimator__persistence_mode"])
        if len(modes) >= 2:
            subspaces: List[Tuple[Dict[str, Any], int]] = []
            zero_modes = [m for m in modes if _is_inactive(m) or str(m).strip().lower() == "zero_rule"]
            non_roll_modes = [m for m in modes if str(m).strip().lower() in ("last", "expanding_mean")]
            roll_modes = [m for m in modes if str(m).strip().lower() == "rolling_mean"]
            remaining_iter = int(total_n_iter)
            if zero_modes:
                sub = dict(prepared)
                sub["estimator__persistence_mode"] = SkCategorical(zero_modes)
                if "estimator__persistence_lag" in sub:
                    sub["estimator__persistence_lag"] = SkCategorical([None])
                if "estimator__persistence_window" in sub:
                    sub["estimator__persistence_window"] = SkCategorical([None])
                if "estimator__smoothing" in sub:
                    sub["estimator__smoothing"] = SkCategorical([0.0])
                budget = 1
                subspaces.append((sub, budget))
                remaining_iter = max(1, remaining_iter - budget)
            if non_roll_modes and roll_modes:
                half = max(1, remaining_iter // 2)
                sub_nr = dict(prepared)
                sub_nr["estimator__persistence_mode"] = SkCategorical(non_roll_modes)
                if "estimator__persistence_window" in sub_nr:
                    sub_nr["estimator__persistence_window"] = SkCategorical([None])
                subspaces.append((sub_nr, half))
                sub_r = dict(prepared)
                sub_r["estimator__persistence_mode"] = SkCategorical(roll_modes)
                subspaces.append((sub_r, max(1, remaining_iter - half)))
            elif non_roll_modes:
                sub_nr = dict(prepared)
                sub_nr["estimator__persistence_mode"] = SkCategorical(non_roll_modes)
                if "estimator__persistence_window" in sub_nr:
                    sub_nr["estimator__persistence_window"] = SkCategorical([None])
                subspaces.append((sub_nr, remaining_iter))
            elif roll_modes:
                sub_r = dict(prepared)
                sub_r["estimator__persistence_mode"] = SkCategorical(roll_modes)
                subspaces.append((sub_r, remaining_iter))
            if len(subspaces) >= 2:
                return subspaces

    # 2. Extractor-backed estimators: gate `sparse_alpha` on `sparse_selector` so continuous alpha trials aren't wasted when off
    if "estimator__extractor__sparse_selector" in prepared and "estimator__extractor__sparse_alpha" in prepared:
        sel_cats = _extract_skopt_dimension_categories(prepared["estimator__extractor__sparse_selector"])
        off_cats = [c for c in sel_cats if _is_inactive(c)]
        on_cats = [c for c in sel_cats if not _is_inactive(c)]
        if off_cats and on_cats:
            half = max(2, int(total_n_iter) // 2)
            sub_off = dict(prepared)
            sub_off["estimator__extractor__sparse_selector"] = SkCategorical(off_cats)
            sub_off["estimator__extractor__sparse_alpha"] = SkCategorical([0.01])
            sub_on = dict(prepared)
            sub_on["estimator__extractor__sparse_selector"] = SkCategorical(on_cats)
            return [(sub_off, half), (sub_on, max(2, int(total_n_iter) - half))]

    return prepared


def deduplicate_param_grid(
    param_grid: Mapping[str, Sequence[Any]],
    *,
    base_params: Optional[Mapping[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Deduplicate a `GridSearchCV` parameter dictionary, pruning conditionally inactive no-op combinations."""
    del base_params
    grid = list(ParameterGrid(dict(param_grid)))
    seen: set = set()
    kept: List[Dict[str, Any]] = []
    for candidate in grid:
        canonical = _canonicalize_candidate_params(candidate)
        sig = hashlib.md5(
            json.dumps({k: repr(v) for k, v in sorted(canonical.items())}, sort_keys=True).encode()
        ).hexdigest()
        if sig not in seen:
            seen.add(sig)
            kept.append(candidate)
    return [{key: [val] for key, val in candidate.items()} for candidate in kept]


def _pandas_mean_corr_vectorized(
    X: Any,
    y: Any,
    era_values: Any,
) -> Optional[np.ndarray]:
    """Vectorized per-era Pearson correlation mean using stable argsort + `np.add.reduceat` in float64.

    Replicates legacy `groupby(eras)` + `corrwith` semantics: skips eras with `< 3` rows or target
    sample std (`ddof=1`) `<= 1e-12`, zeroes correlations where per-era denominator `<= 1e-12`, and
    averages over valid eras only. Returns `None` when no valid eras exist.
    """
    era_arr = np.asarray(era_values).ravel()
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    n_rows = len(y_arr)
    if n_rows < 3 or len(era_arr) != n_rows:
        return None

    is_df = isinstance(X, pd.DataFrame)
    n_cols = X.shape[1]
    if n_cols == 0:
        return np.empty(0, dtype=np.float64)

    order = np.argsort(era_arr, kind="mergesort")
    sorted_eras = era_arr[order]
    y_sorted = y_arr[order]

    era_change = np.empty(n_rows, dtype=bool)
    era_change[0] = True
    era_change[1:] = sorted_eras[1:] != sorted_eras[:-1]
    starts = np.flatnonzero(era_change)
    counts = np.diff(np.append(starts, n_rows))

    y_sum = np.add.reduceat(y_sorted, starts)
    y_mean = y_sum / counts
    y_centered = y_sorted - np.repeat(y_mean, counts)
    y_ss = np.add.reduceat(y_centered * y_centered, starts)
    y_std = np.sqrt(np.where(counts > 1, y_ss / np.maximum(counts - 1, 1), 0.0))

    valid_era_mask = (counts >= 3) & (y_std > 1e-12)
    if not np.any(valid_era_mask):
        return None

    result = np.zeros(n_cols, dtype=np.float64)
    col_names = list(X.columns) if is_df else None
    # Bound per-chunk working set (~250 MB in float64) so 4 concurrent correlation workers never exceed ~2 GB total
    chunk_size = max(8, min(64, int(256_000_000 // max(1, n_rows * 16))))
    tf_mod = (
        get_tf_backend()
        if (n_rows * n_cols >= 100_000 and os.environ.get("NUMERAI_DISABLE_TF_GPU") != "1")
        else None
    )

    if tf_mod is not None:
        n_eras = len(starts)
        seg_ids = np.repeat(np.arange(n_eras, dtype=np.int32), counts)
        seg_ids_t = tf_mod.constant(seg_ids, dtype=tf_mod.int32)
        counts_t = tf_mod.constant(counts.astype(np.float64), dtype=tf_mod.float64)[:, None]
        y_c_t = tf_mod.constant(y_centered, dtype=tf_mod.float64)[:, None]
        y_ss_t = tf_mod.constant(y_ss, dtype=tf_mod.float64)[:, None]
        for c0 in range(0, n_cols, chunk_size):
            c1 = min(n_cols, c0 + chunk_size)
            if is_df and col_names is not None:
                x_chunk = X[col_names[c0:c1]].to_numpy(dtype=np.float64, copy=False)
            else:
                x_chunk = np.asarray(X[:, c0:c1], dtype=np.float64)
            x_sorted_t = tf_mod.constant(x_chunk[order], dtype=tf_mod.float64)
            del x_chunk
            x_sum_t = tf_mod.math.unsorted_segment_sum(x_sorted_t, seg_ids_t, n_eras)
            x_mean_t = x_sum_t / counts_t
            x_centered_t = x_sorted_t - tf_mod.gather(x_mean_t, seg_ids_t)
            x_ss_t = tf_mod.math.unsorted_segment_sum(x_centered_t * x_centered_t, seg_ids_t, n_eras)
            xy_cov_t = tf_mod.math.unsorted_segment_sum(x_centered_t * y_c_t, seg_ids_t, n_eras)
            denom_t = tf_mod.sqrt(tf_mod.maximum(x_ss_t * y_ss_t, 0.0))
            era_corrs = tf_mod.where(
                denom_t > 1e-12,
                tf_mod.math.divide_no_nan(xy_cov_t, denom_t),
                tf_mod.zeros_like(xy_cov_t),
            ).numpy()
            era_corrs = np.nan_to_num(era_corrs, nan=0.0, posinf=0.0, neginf=0.0)
            result[c0:c1] = era_corrs[valid_era_mask].mean(axis=0)
            del x_sorted_t, x_sum_t, x_mean_t, x_centered_t, x_ss_t, xy_cov_t, denom_t, era_corrs
        del seg_ids_t, counts_t, y_c_t, y_ss_t
        return result

    for c0 in range(0, n_cols, chunk_size):
        c1 = min(n_cols, c0 + chunk_size)
        if is_df and col_names is not None:
            x_sorted = X[col_names[c0:c1]].to_numpy(dtype=np.float64, copy=False)[order]
        else:
            x_sorted = np.asarray(X[:, c0:c1], dtype=np.float64)[order]
        x_sum = np.add.reduceat(x_sorted, starts, axis=0)
        x_mean = x_sum / counts[:, None]
        x_sorted -= np.repeat(x_mean, counts, axis=0)
        x_ss = np.add.reduceat(x_sorted * x_sorted, starts, axis=0)
        xy_cov = np.add.reduceat(x_sorted * y_centered[:, None], starts, axis=0)
        del x_sorted
        denom = np.sqrt(x_ss * y_ss[:, None])
        era_corrs = np.divide(xy_cov, denom, out=np.zeros_like(xy_cov), where=denom > 1e-12)
        era_corrs = np.nan_to_num(era_corrs, nan=0.0, posinf=0.0, neginf=0.0)
        result[c0:c1] = era_corrs[valid_era_mask].mean(axis=0)
        del x_sum, x_mean, x_ss, xy_cov, denom, era_corrs
    return result


def _pooled_pearson_corr(
    df: pd.DataFrame,
    target_values: np.ndarray,
    *,
    rank_columns: bool = False,
    chunk_size: int = 64,
) -> np.ndarray:
    """Cancellation-free, memory-bounded pooled Pearson/Spearman correlation in float64 chunks (never calls `sqrt` on negative variance)."""
    cols = list(df.columns)
    n_features = len(cols)
    if n_features == 0:
        return np.empty(0, dtype=np.float64)

    y_f64 = np.asarray(target_values, dtype=np.float64).ravel()
    if rank_columns:
        y_f64 = stats.rankdata(y_f64).astype(np.float64, copy=False)
    y_centered = y_f64 - float(np.mean(y_f64))
    y_ss = float(np.dot(y_centered, y_centered))
    if y_ss <= 1e-12:
        return np.zeros(n_features, dtype=np.float64)

    corrs = np.zeros(n_features, dtype=np.float64)
    n_rows = len(y_f64)
    tf_mod = get_tf_backend() if (n_rows * n_features >= 100_000) else None
    if tf_mod is not None:
        y_c_t = tf_mod.constant(y_centered, dtype=tf_mod.float64)
        y_ss_t = tf_mod.constant(y_ss, dtype=tf_mod.float64)
        tf_chunk = max(int(chunk_size), 256)
        for start in range(0, n_features, tf_chunk):
            chunk_cols = cols[start : start + tf_chunk]
            x_chunk = df[chunk_cols].to_numpy(dtype=np.float64, copy=False)
            if rank_columns:
                x_chunk = np.apply_along_axis(stats.rankdata, 0, x_chunk).astype(np.float64, copy=False)
            x_t = tf_mod.constant(x_chunk, dtype=tf_mod.float64)
            x_c_t = x_t - tf_mod.reduce_mean(x_t, axis=0, keepdims=True)
            x_ss_t = tf_mod.reduce_sum(x_c_t * x_c_t, axis=0)
            denom_t = tf_mod.sqrt(tf_mod.maximum(x_ss_t * y_ss_t, 0.0))
            xy_cov_t = tf_mod.linalg.matvec(x_c_t, y_c_t, transpose_a=True)
            chunk_corrs = tf_mod.where(
                denom_t > 1e-12,
                tf_mod.math.divide_no_nan(xy_cov_t, denom_t),
                tf_mod.zeros_like(xy_cov_t),
            ).numpy()
            corrs[start : start + len(chunk_cols)] = np.nan_to_num(chunk_corrs, nan=0.0, posinf=0.0, neginf=0.0)
            del x_t, x_c_t, x_ss_t, denom_t, xy_cov_t, chunk_corrs
        del y_c_t, y_ss_t
        return corrs

    for start in range(0, n_features, chunk_size):
        chunk_cols = cols[start : start + chunk_size]
        x_chunk = df[chunk_cols].to_numpy(dtype=np.float64, copy=False)
        if rank_columns:
            x_chunk = np.apply_along_axis(stats.rankdata, 0, x_chunk).astype(np.float64, copy=False)
        x_centered = x_chunk - np.mean(x_chunk, axis=0)
        x_ss = np.sum(x_centered * x_centered, axis=0)
        denom = np.sqrt(np.maximum(x_ss * y_ss, 0.0))
        xy_cov = x_centered.T @ y_centered
        chunk_corrs = np.divide(xy_cov, denom, out=np.zeros(len(chunk_cols), dtype=np.float64), where=denom > 1e-12)
        corrs[start : start + len(chunk_cols)] = np.nan_to_num(chunk_corrs, nan=0.0, posinf=0.0, neginf=0.0)
    return corrs


def _is_constant_1d(arr: np.ndarray) -> bool:
    """True when a 1D numeric array has fewer than 2 finite elements or zero variance."""
    a = np.asarray(arr, dtype=np.float64).ravel()
    a = a[np.isfinite(a)]
    if len(a) < 2:
        return True
    if bool(np.all(a == a[0])):
        return True
    return float(np.nanstd(a)) <= 1e-12


def _vectorized_numerai_corr_single_col(x_col: np.ndarray, y_vec: np.ndarray) -> float:
    """Compute exact Numerai correlation for a single 1D column that may contain non-finite entries."""
    finite_mask = np.isfinite(x_col) & np.isfinite(y_vec)
    n_valid = int(np.sum(finite_mask))
    if n_valid < 3:
        return 0.0
    xv = x_col[finite_mask].astype(np.float64, copy=False)
    if float(np.max(xv) - np.min(xv)) <= 1e-12:
        return 0.0
    yv = y_vec[finite_mask].astype(np.float64, copy=False)
    yc = yv - float(np.mean(yv))
    y_pow = np.sign(yc) * (np.abs(yc) ** 1.5)
    y_pow_c = y_pow - float(np.mean(y_pow))
    y_ss = float(np.dot(y_pow_c, y_pow_c))
    if y_ss <= 1e-12:
        return 0.0
    ranks = (stats.rankdata(xv, method="average") - 0.5) / float(n_valid)
    gauss = special.ndtri(ranks)
    g_pow = np.sign(gauss) * (np.abs(gauss) ** 1.5)
    g_pow_c = g_pow - float(np.mean(g_pow))
    g_ss = float(np.dot(g_pow_c, g_pow_c))
    denom = float(np.sqrt(max(g_ss * y_ss, 0.0)))
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(y_pow_c, g_pow_c) / denom)


def _vectorized_numerai_corr_matrix(
    x_mat: np.ndarray,
    y_vec: np.ndarray,
    *,
    col_chunk_size: int = 128,
) -> np.ndarray:
    """Vectorized exact Numerai correlation across all columns of `x_mat` against 1D `y_vec`."""
    arr = np.asarray(x_mat)
    if arr.ndim != 2 or arr.shape[1] == 0:
        return np.empty(0, dtype=np.float64)
    n_rows, n_cols = arr.shape
    corrs = np.zeros(n_cols, dtype=np.float64)
    if n_rows < 3:
        return corrs

    y_f64 = np.asarray(y_vec, dtype=np.float64).ravel()
    if len(y_f64) != n_rows:
        return corrs
    valid_y = np.isfinite(y_f64)
    if not np.all(valid_y):
        if int(np.sum(valid_y)) < 3:
            return corrs
        y_f64 = y_f64[valid_y]
        arr = arr[valid_y]
        n_rows = len(y_f64)

    y_c = y_f64 - float(np.mean(y_f64))
    y_pow = np.sign(y_c) * (np.abs(y_c) ** 1.5)
    y_pow_c = y_pow - float(np.mean(y_pow))
    y_ss = float(np.dot(y_pow_c, y_pow_c))
    if y_ss <= 1e-12:
        return corrs

    inv_n = 1.0 / float(n_rows)
    step = max(1, int(col_chunk_size))
    for start in range(0, n_cols, step):
        end = min(start + step, n_cols)
        x_chunk = np.asarray(arr[:, start:end], dtype=np.float64)
        col_all_finite = np.all(np.isfinite(x_chunk), axis=0)

        if np.all(col_all_finite):
            active = (np.max(x_chunk, axis=0) - np.min(x_chunk, axis=0)) > 1e-12
            if np.any(active):
                x_act = x_chunk[:, active]
                ranks = (stats.rankdata(x_act, method="average", axis=0) - 0.5) * inv_n
                gauss = special.ndtri(ranks)
                g_pow = np.sign(gauss) * (np.abs(gauss) ** 1.5)
                g_pow -= np.mean(g_pow, axis=0, keepdims=True)
                g_ss = np.einsum("ij,ij->j", g_pow, g_pow)
                cov = y_pow_c @ g_pow
                denom = np.sqrt(np.maximum(g_ss * y_ss, 0.0))
                safe_denom = np.where(denom > 1e-12, denom, 1.0)
                active_corrs = np.where(denom > 1e-12, cov / safe_denom, 0.0)
                corrs[start:end][active] = active_corrs
        else:
            finite_idx = np.flatnonzero(col_all_finite)
            if len(finite_idx) > 0:
                x_fin = x_chunk[:, finite_idx]
                active_fin = (np.max(x_fin, axis=0) - np.min(x_fin, axis=0)) > 1e-12
                if np.any(active_fin):
                    target_cols = finite_idx[active_fin]
                    x_act = x_chunk[:, target_cols]
                    ranks = (stats.rankdata(x_act, method="average", axis=0) - 0.5) * inv_n
                    gauss = special.ndtri(ranks)
                    g_pow = np.sign(gauss) * (np.abs(gauss) ** 1.5)
                    g_pow -= np.mean(g_pow, axis=0, keepdims=True)
                    g_ss = np.einsum("ij,ij->j", g_pow, g_pow)
                    cov = y_pow_c @ g_pow
                    denom = np.sqrt(np.maximum(g_ss * y_ss, 0.0))
                    safe_denom = np.where(denom > 1e-12, denom, 1.0)
                    corrs[start + target_cols] = np.where(denom > 1e-12, cov / safe_denom, 0.0)
            for local_j in np.flatnonzero(~col_all_finite):
                corrs[start + int(local_j)] = _vectorized_numerai_corr_single_col(x_chunk[:, int(local_j)], y_f64)
    return corrs


def _safe_numerai_corr_frame(features_df: pd.DataFrame, target_series: pd.Series) -> pd.Series:
    """Compute exact `numerai_corr` vectorized in NumPy/SciPy while masking zero-variance columns."""
    cols = list(features_df.columns)
    if len(cols) == 0:
        return pd.Series(dtype=np.float64)
    y_arr = np.asarray(target_series, dtype=np.float64).ravel()
    if len(y_arr) < 3 or _is_constant_1d(y_arr):
        return pd.Series(0.0, index=cols, dtype=np.float64)
    mat = features_df.to_numpy(copy=False)
    corrs = _vectorized_numerai_corr_matrix(mat, y_arr)
    return pd.Series(corrs, index=cols, dtype=np.float64)


def _compute_era_slice_numerai_corr(
    x_raw: np.ndarray,
    y_arr: np.ndarray,
    era_row_indices: np.ndarray,
) -> np.ndarray:
    """Compute vectorized Numerai correlation vector for one era's row indices."""
    return _vectorized_numerai_corr_matrix(x_raw[era_row_indices], y_arr[era_row_indices])


def _numerai_mean_corr_vectorized(
    clean_df: pd.DataFrame,
    y_arr: np.ndarray,
    era_values: Any,
) -> Optional[np.ndarray]:
    """Vectorized per-era Numerai correlation mean without pandas `.apply()` overhead."""
    era_arr = np.asarray(era_values).ravel()
    y_f64 = np.asarray(y_arr, dtype=np.float64).ravel()
    n_rows = len(y_f64)
    n_cols = clean_df.shape[1]
    if n_cols == 0:
        return np.empty(0, dtype=np.float64)
    if n_rows < 3 or len(era_arr) != n_rows:
        return None

    order = np.argsort(era_arr, kind="mergesort")
    sorted_eras = era_arr[order]
    era_change = np.empty(n_rows, dtype=bool)
    era_change[0] = True
    era_change[1:] = sorted_eras[1:] != sorted_eras[:-1]
    starts = np.flatnonzero(era_change)
    ends = np.append(starts[1:], n_rows)

    era_slices: List[np.ndarray] = []
    for s_idx, e_idx in zip(starts, ends):
        if int(e_idx - s_idx) < 3:
            continue
        row_idx = order[int(s_idx) : int(e_idx)]
        if not _is_constant_1d(y_f64[row_idx]):
            era_slices.append(row_idx)
    if not era_slices:
        return None

    x_raw = clean_df.to_numpy(copy=False)
    n_workers = min(_resolve_inner_corr_max_workers(4), len(era_slices))
    if n_workers > 1:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            per_era_corrs = list(
                pool.map(partial(_compute_era_slice_numerai_corr, x_raw, y_f64), era_slices)
            )
    else:
        per_era_corrs = [_compute_era_slice_numerai_corr(x_raw, y_f64, idx) for idx in era_slices]
    return np.mean(np.vstack(per_era_corrs), axis=0, dtype=np.float64)


def _compute_corr_chunk_series(
    clean_df: pd.DataFrame,
    y_arr_f64: np.ndarray,
    era_series: pd.Series,
    cols_sub: Sequence[str],
) -> Optional[pd.Series]:
    """Compute per-era Pearson correlation series for a column subset."""
    vec_corrs = _pandas_mean_corr_vectorized(clean_df[list(cols_sub)], y_arr_f64, era_series)
    if vec_corrs is None:
        return None
    return pd.Series(vec_corrs, index=cols_sub, dtype=np.float64)


def _compute_era_group_numerai_corr(group_pair: Tuple[pd.DataFrame, pd.Series]) -> pd.Series:
    """Compute official Numerai correlation for one `(era_features, era_target)` pair."""
    return _safe_numerai_corr_frame(group_pair[0], group_pair[1])


def _format_gbp_tick(value: float, _pos: Any = None) -> str:
    """Format matplotlib axis tick values as GBP currency."""
    return f"£{value:,.0f}"


def compute_feature_target_correlations(
    features_df: pd.DataFrame,
    target_series: pd.Series,
    correlation_method: Optional[str] = "pandas_mean",
    era_series: Optional[pd.Series] = None,
) -> pd.Series:
    """Compute feature-target correlations with `None`, `'pandas_mean'`, `'numerai_mean'`, `'pearson'`, or `'spearman'`."""
    feature_cols = list(features_df.columns)
    n_features = len(feature_cols)
    if n_features == 0:
        return pd.Series(dtype=np.float64)

    method = "none" if correlation_method is None else str(correlation_method).strip().lower()
    if method in ("none", ""):
        return pd.Series(np.ones(n_features, dtype=np.float64), index=feature_cols)

    clean_df, _ = _fill_missing_features(features_df, missing_fill_value=2.0)
    clean_target = pd.Series(np.asarray(target_series, dtype=np.float32).ravel(), index=clean_df.index, name="target")

    if method == "pandas_mean":
        if era_series is not None and len(era_series) == len(clean_df):
            n_workers = _resolve_inner_corr_max_workers(4)
            if n_features >= 128 and n_workers > 1:
                col_chunks = [feature_cols[i::n_workers] for i in range(n_workers) if feature_cols[i::n_workers]]
                y_arr_f64 = clean_target.to_numpy(dtype=np.float64)
                with ThreadPoolExecutor(max_workers=len(col_chunks)) as pool:
                    chunk_res = list(
                        pool.map(
                            partial(_compute_corr_chunk_series, clean_df, y_arr_f64, era_series),
                            col_chunks,
                        )
                    )
                if all(r is not None for r in chunk_res):
                    return pd.concat(chunk_res).reindex(feature_cols).astype(np.float64)
            vec_corrs = _pandas_mean_corr_vectorized(clean_df, clean_target.to_numpy(dtype=np.float64), era_series)
            if vec_corrs is not None:
                return pd.Series(vec_corrs, index=feature_cols, dtype=np.float64)
        corrs = _pooled_pearson_corr(clean_df, clean_target.to_numpy(dtype=np.float64), rank_columns=False)
        return pd.Series(corrs, index=feature_cols, dtype=np.float64)

    if method == "numerai_mean":
        if era_series is not None and len(era_series) == len(clean_df):
            vec_corrs = _numerai_mean_corr_vectorized(
                clean_df,
                clean_target.to_numpy(dtype=np.float64),
                era_series,
            )
            if vec_corrs is not None:
                return pd.Series(vec_corrs, index=feature_cols, dtype=np.float64).fillna(0.0)
        return _safe_numerai_corr_frame(clean_df, clean_target).reindex(feature_cols).fillna(0.0)

    target_values = clean_target.to_numpy(dtype=np.float64, copy=False)
    if _is_constant_1d(target_values):
        return pd.Series(0.0, index=feature_cols, dtype=np.float64)
    if method == "spearman":
        corrs = _pooled_pearson_corr(clean_df, target_values, rank_columns=True)
        return pd.Series(corrs, index=feature_cols, dtype=np.float64)

    corrs = _pooled_pearson_corr(clean_df, target_values, rank_columns=False)
    return pd.Series(corrs, index=feature_cols, dtype=np.float64)


def _extractor_needs_feature_correlations(extractor: "NumeraiExtractions") -> bool:
    """Return True only when an active extractor option consumes feature-target correlation ranking."""
    corr_method = getattr(extractor, "correlation_method", None)
    if corr_method in (None, False, "none", "None", "null", ""):
        return False

    raw_pct = getattr(extractor, "feature_selection_percentile", None)
    if raw_pct is not None and raw_pct is not False and str(raw_pct).strip().lower() not in ("none", "null", ""):
        try:
            if float(raw_pct) < 100.0:
                return True
        except (TypeError, ValueError):
            return True

    raw_top_k = getattr(extractor, "top_k", None)
    if raw_top_k is not None and raw_top_k is not False and str(raw_top_k).strip().lower() not in ("none", "null", ""):
        return True

    raw_ticker_feats = getattr(extractor, "ticker_features", None)
    if raw_ticker_feats not in (None, False, "None", "none", "null", ""):
        return True

    raw_windows = _decode_structured(getattr(extractor, "rolling_era_windows", None))
    if bool(getattr(extractor, "include_rolling_era", False)) and raw_windows not in (None, "none", "None", "", False):
        return True

    raw_lags = _decode_structured(getattr(extractor, "era_lag_scales", None))
    if bool(getattr(extractor, "include_lag_diff", False)) and raw_lags not in (None, "none", "None", "", False):
        return True

    if (
        bool(getattr(extractor, "include_garch_features", False))
        or bool(getattr(extractor, "include_markov_features", False))
        or bool(getattr(extractor, "include_hmm_regime", False))
        or bool(getattr(extractor, "include_kalman_state", False))
    ):
        return True

    return False


def _row_group_stats_numba_impl(
    arr: np.ndarray,
    need_mean: bool,
    need_std: bool,
    need_skew: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute row-wise mean, sample std (ddof=1), and unbiased Fisher-Pearson skew directly on compact arrays."""
    n_rows, n_cols = arr.shape
    mean_out = np.empty(n_rows, dtype=np.float32) if need_mean else np.empty(0, dtype=np.float32)
    std_out = np.empty(n_rows, dtype=np.float32) if need_std else np.empty(0, dtype=np.float32)
    skew_out = np.empty(n_rows, dtype=np.float32) if need_skew else np.empty(0, dtype=np.float32)
    for i in _numba_mod.prange(n_rows):
        cnt = 0
        s1 = 0.0
        for j in range(n_cols):
            v = float(arr[i, j])
            if v == v:
                s1 += v
                cnt += 1
        if cnt == 0:
            if need_mean:
                mean_out[i] = np.nan
            if need_std:
                std_out[i] = np.nan
            if need_skew:
                skew_out[i] = 0.0
            continue
        mu = s1 / float(cnt)
        if need_mean:
            mean_out[i] = np.float32(mu)
        if need_std or need_skew:
            m2 = 0.0
            m3 = 0.0
            for j in range(n_cols):
                v = float(arr[i, j])
                if v == v:
                    d = v - mu
                    d2 = d * d
                    m2 += d2
                    if need_skew:
                        m3 += d2 * d
            if need_std:
                std_out[i] = np.float32(np.sqrt(m2 / float(cnt - 1))) if cnt > 1 else np.float32(np.nan)
            if need_skew:
                if cnt < 3 or m2 <= 0.0:
                    skew_out[i] = np.float32(0.0)
                else:
                    var_sample = m2 / float(cnt - 1)
                    denom = (var_sample ** 1.5) * float(cnt - 2)
                    if denom <= 0.0:
                        skew_out[i] = np.float32(0.0)
                    else:
                        g1 = (float(cnt) / float(cnt - 1)) * (m3 / denom)
                        skew_out[i] = np.float32(g1) if (g1 == g1) else np.float32(0.0)
    return mean_out, std_out, skew_out


_ROW_GROUP_STATS_NUMBA_KERNEL = (
    _numba_mod.njit(parallel=True)(_row_group_stats_numba_impl)
    if _numba_mod is not None
    else None
)


def compute_row_group_stats_chunked(
    base_features: pd.DataFrame,
    grp_cols: Sequence[str],
    *,
    need_mean: bool,
    need_std: bool,
    need_skew: bool,
    batch_size: int = 65_536,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    """Compute row-wise group mean/std/skew via zero-copy Numba (primary) or 65k-row float32 SciPy (fallback)."""
    n_rows = len(base_features)
    cols = list(grp_cols)
    if n_rows == 0 or not cols:
        empty = np.empty(0, dtype=np.float32)
        return (
            empty if need_mean else None,
            empty if need_std else None,
            empty if need_skew else None,
        )

    if _ROW_GROUP_STATS_NUMBA_KERNEL is not None:
        try:
            sub_arr = base_features[cols].to_numpy(copy=False)
            if sub_arr.ndim == 2 and sub_arr.dtype.kind in ("i", "u", "f"):
                m_out, s_out, k_out = _ROW_GROUP_STATS_NUMBA_KERNEL(
                    sub_arr, bool(need_mean), bool(need_std), bool(need_skew)
                )
                return (
                    m_out if need_mean else None,
                    s_out if need_std else None,
                    k_out if need_skew else None,
                )
        except Exception:
            pass

    mean_out = np.empty(n_rows, dtype=np.float32) if need_mean else None
    std_out = np.empty(n_rows, dtype=np.float32) if need_std else None
    skew_out = np.empty(n_rows, dtype=np.float32) if need_skew else None
    step = max(1, int(batch_size))
    sub_view = base_features[cols]
    for start_r in range(0, n_rows, step):
        end_r = min(n_rows, start_r + step)
        chunk_mat = sub_view[start_r:end_r].to_numpy(dtype=np.float32, copy=False)
        if mean_out is not None:
            mean_out[start_r:end_r] = np.nanmean(chunk_mat, axis=1)
        if std_out is not None:
            std_out[start_r:end_r] = np.nanstd(chunk_mat, axis=1, ddof=1)
        if skew_out is not None:
            sk_chunk = np.asarray(
                stats.skew(chunk_mat, axis=1, bias=False, nan_policy="omit"),
                dtype=np.float32,
            )
            skew_out[start_r:end_r] = np.where(np.isfinite(sk_chunk), sk_chunk, np.float32(0.0))
        del chunk_mat
    return mean_out, std_out, skew_out


class NumeraiExtractions(TransformerMixin, BaseEstimator):
    """Fold-safe Numerai tabular/era/ticker feature extractor (`estimator__extractor__*` or `extractor__*`)."""

    def __init__(
        self,
        era_col: str = "era",
        target_col: str = "target",
        ticker_col: str = "numerai_ticker",
        year_horizon_filter: Optional[Any] = None,
        variance_threshold: Optional[float] = None,
        correlation_method: Optional[str] = "pandas_mean",
        abs_corr: bool = True,
        top_k: Optional[int] = None,
        feature_selection_percentile: Optional[float] = None,
        sparse_selector: Optional[str] = None,
        sparse_alpha: float = 0.01,
        pca_n_components: Optional[Any] = None,
        quantize_scope: str = "era",
        quantize_strategy: str = "zscore",
        sequence_top_n: int = 4,
        feature_groups: Optional[Any] = None,
        basic_group_stats: Optional[str] = None,
        fourier_period_eras: int = 52,
        fourier_order: Optional[int] = None,
        rolling_era_windows: Any = (4, 12),
        include_rolling_era: bool = False,
        era_lag_scales: Any = (1, 2, 4),
        include_lag_diff: bool = False,
        ticker_features: Optional[str] = None,
        ticker_windows: Any = (4, 12),
        ticker_lag_steps: Optional[Any] = None,
        era_dispersion_features: Optional[str] = None,
        missing_fill_value: Any = 2.0,
        include_garch_features: bool = False,
        include_markov_features: bool = False,
        markov_n_states: int = 3,
        include_hmm_regime: bool = False,
        hmm_n_states: int = 3,
        include_kalman_state: bool = False,
        kalman_process_noise: float = 1e-4,
        kalman_obs_noise: float = 1.0,
        factor_n_components: Optional[Any] = None,
    ):
        self.era_col = era_col
        self.target_col = target_col
        self.ticker_col = ticker_col
        self.year_horizon_filter = year_horizon_filter
        self.variance_threshold = variance_threshold
        self.correlation_method = correlation_method
        self.abs_corr = abs_corr
        self.top_k = top_k
        self.feature_selection_percentile = feature_selection_percentile
        self.sparse_selector = sparse_selector
        self.sparse_alpha = sparse_alpha
        self.pca_n_components = pca_n_components
        self.quantize_scope = quantize_scope
        self.quantize_strategy = quantize_strategy
        self.sequence_top_n = sequence_top_n
        self.feature_groups = feature_groups
        self.basic_group_stats = basic_group_stats
        self.fourier_period_eras = fourier_period_eras
        self.fourier_order = fourier_order
        self.rolling_era_windows = rolling_era_windows
        self.include_rolling_era = include_rolling_era
        self.era_lag_scales = era_lag_scales
        self.include_lag_diff = include_lag_diff
        self.ticker_features = ticker_features
        self.ticker_windows = ticker_windows
        self.ticker_lag_steps = ticker_lag_steps
        self.era_dispersion_features = era_dispersion_features
        self.missing_fill_value = missing_fill_value
        self.include_garch_features = include_garch_features
        self.include_markov_features = include_markov_features
        self.markov_n_states = markov_n_states
        self.include_hmm_regime = include_hmm_regime
        self.hmm_n_states = hmm_n_states
        self.include_kalman_state = include_kalman_state
        self.kalman_process_noise = kalman_process_noise
        self.kalman_obs_noise = kalman_obs_noise
        self.factor_n_components = factor_n_components

    def set_params(self, **params: Any) -> "NumeraiExtractions":
        clean = {key: _decode_structured(val) for key, val in params.items()}
        if "lag_scales" in clean and "era_lag_scales" not in clean:
            clean["era_lag_scales"] = clean.pop("lag_scales")
        return super().set_params(**clean)

    def _candidate_feature_cols(self, df: pd.DataFrame) -> List[str]:
        t_col = str(self.target_col or "target")
        tk_col = str(self.ticker_col or "numerai_ticker")
        return [
            str(col)
            for col in df.columns
            if str(col) not in FORBIDDEN_FEATURE_COLS
            and str(col) != t_col
            and str(col) != tk_col
            and not str(col).startswith("target")
        ]

    def _quantize_signal(self, values: np.ndarray, era_vals: Optional[pd.Series], signal_key: str) -> np.ndarray:
        """Quantize a 1D signal according to `self.quantize_scope` (`'era'`, `'train_fit'`, or `'global'`) and `self.quantize_strategy` (`'zscore'` or `'quantile'`)."""
        scope = str(self.quantize_scope or "era").strip().lower()
        q_strat = str(self.quantize_strategy or "zscore").strip().lower()
        arr = np.asarray(values, dtype=np.float64).ravel()
        if scope == "train_fit":
            return self._quantize_signal_frozen(arr, signal_key)
        return quantize_to_5bins(
            arr,
            strategy=q_strat,
            eras=era_vals.to_numpy() if era_vals is not None else None,
            quantize_scope=scope,
        )

    def _quantize_signal_frozen(self, values: np.ndarray, signal_key: str) -> np.ndarray:
        """Leak-free quantization using a StandardScaler frozen strictly during `fit()` (never looks ahead across val eras)."""
        q_strat = str(self.quantize_strategy or "zscore").strip().lower()
        arr = np.asarray(values, dtype=np.float64).ravel()
        scalers: Dict[str, StandardScaler] = getattr(self, "signal_scalers_", {})
        scaler = scalers.get(signal_key)
        if scaler is None and getattr(self, "_is_fitting_", False):
            finite = np.isfinite(arr)
            clean = np.where(finite, arr, np.nanmedian(arr[finite]) if finite.any() else 0.0)
            scaler = StandardScaler().fit(clean.reshape(-1, 1))
            scalers[signal_key] = scaler
            self.signal_scalers_ = scalers
        if scaler is not None:
            return quantize_to_5bins(arr, strategy=q_strat, quantize_scope="train_fit", fitted_scaler=scaler)
        # Fallback if transform was called without fitting this signal: causal constant-center zscore without refitting
        finite = np.isfinite(arr)
        if not finite.any():
            return np.full(len(arr), 2, dtype=np.int8)
        return quantize_to_5bins(arr, strategy=q_strat, quantize_scope="global")

    def fit(self, X: pd.DataFrame, y: Any = None) -> "NumeraiExtractions":
        X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        raw_cols = self._candidate_feature_cols(X_df)
        if not raw_cols:
            raise ValueError("NumeraiExtractions found no feature columns in X.")

        era_series = (
            pd.to_numeric(X_df[self.era_col], errors="coerce").fillna(1).astype(np.int32)
            if self.era_col in X_df.columns
            else None
        )
        clean_df, self.learned_fill_map_ = _fill_missing_features(
            X_df[raw_cols],
            missing_fill_value=self.missing_fill_value,
            era_series=era_series,
        )

        # Optional `year_horizon_filter` during fit (training-era filter only — never added as a feature)
        use_filter = False
        fit_mask = pd.Series(True, index=clean_df.index)
        decoded_horizons = _decode_structured(self.year_horizon_filter)
        if era_series is not None and decoded_horizons not in (None, "none", "None", ""):
            if isinstance(decoded_horizons, (int, float)):
                horizons = [int(decoded_horizons)]
            else:
                horizons = [int(h) for h in decoded_horizons]
            candidate_mask = ((era_series - 1) // 52 + 1).isin(horizons)
            if bool(candidate_mask.any()) and not bool(candidate_mask.all()):
                fit_mask = candidate_mask
                use_filter = True
            elif not bool(candidate_mask.any()):
                warnings.warn(
                    f"NumeraiExtractions year_horizon_filter={horizons} matched 0 rows in loaded eras "
                    f"[{int(era_series.min())}..{int(era_series.max())}]; falling back to all loaded training rows.",
                    UserWarning,
                    stacklevel=2,
                )

        fit_clean_df = clean_df.loc[fit_mask] if use_filter else clean_df
        fit_era_series = (era_series.loc[fit_mask] if use_filter else era_series) if era_series is not None else None

        var_thresh = max(0.0, float(self.variance_threshold or 0.0))
        if var_thresh > 0.0:
            col_variances = fit_clean_df.var(axis=0, ddof=0, numeric_only=True)
            kept_cols = [
                col for col in raw_cols
                if col in col_variances.index and np.isfinite(col_variances[col]) and float(col_variances[col]) > var_thresh
            ] or raw_cols
        else:
            kept_cols = raw_cols

        fit_clean_df = fit_clean_df if kept_cols == raw_cols else fit_clean_df[kept_cols]

        target_vec: Optional[pd.Series] = None
        if self.target_col and self.target_col in X_df.columns:
            target_vec = pd.to_numeric(X_df[self.target_col], errors="coerce").fillna(0.5).astype(np.float32)
        elif y is not None:
            target_vec = pd.Series(np.asarray(y, dtype=np.float32).ravel(), index=clean_df.index)

        if target_vec is not None and _extractor_needs_feature_correlations(self):
            target_series = target_vec.loc[fit_mask] if use_filter else target_vec
            corr_series = compute_feature_target_correlations(
                fit_clean_df,
                target_series,
                correlation_method=self.correlation_method,
                era_series=fit_era_series,
            )
            ranking = corr_series.abs() if bool(self.abs_corr) else corr_series
            ordered_cols = list(ranking.sort_values(ascending=False, kind="stable").index)
        else:
            corr_series = pd.Series(dtype=np.float64)
            ordered_cols = list(kept_cols)

        if self.feature_selection_percentile is not None and str(self.feature_selection_percentile) not in ("None", "none", ""):
            pct = float(self.feature_selection_percentile)
            n_keep = max(1, min(len(ordered_cols), int(round(len(ordered_cols) * pct / 100.0))))
            selected_cols = ordered_cols[:n_keep]
        elif self.top_k is not None and str(self.top_k) not in ("None", "none", ""):
            k = max(1, min(len(ordered_cols), int(self.top_k)))
            selected_cols = ordered_cols[:k]
        else:
            selected_cols = ordered_cols

        # Optional sparse multivariate selector (`SelectFromModel` with `Lasso` or `ElasticNet`)
        self.sparse_selector_: Optional[SelectFromModel] = None
        self.sparse_scaler_: Optional[StandardScaler] = None
        if (
            self.sparse_selector not in (None, False, "None", "none", "null", "")
            and target_vec is not None
            and len(selected_cols) >= 2
            and len(fit_clean_df) >= 3
        ):
            sel_mode = str(self.sparse_selector).strip().lower()
            alpha_val = max(1e-6, float(self.sparse_alpha if self.sparse_alpha is not None else 0.01))
            if sel_mode == "lasso":
                base_sparse = Lasso(alpha=alpha_val, random_state=42, max_iter=500)
            elif sel_mode == "elasticnet":
                base_sparse = ElasticNet(alpha=alpha_val, l1_ratio=0.5, random_state=42, max_iter=500)
            else:
                raise ValueError(f"Unsupported sparse_selector '{self.sparse_selector}'; use None, 'lasso', or 'elasticnet'.")
            sfm = SelectFromModel(base_sparse)
            check_memory_budget(
                len(fit_clean_df) * len(selected_cols) * 4 * 2,
                context=f"NumeraiExtractions.sparse_selector({sel_mode})",
            )
            fit_target_arr = (target_vec.loc[fit_mask] if use_filter else target_vec).to_numpy(dtype=np.float32, copy=False)
            sparse_raw = fit_clean_df[selected_cols].to_numpy(dtype=np.float32, copy=False)
            self.sparse_scaler_ = StandardScaler().fit(sparse_raw)
            sfm.fit(
                self.sparse_scaler_.transform(sparse_raw),
                fit_target_arr,
            )
            sparse_support = sfm.get_support()
            sparse_kept = [col for col, keep in zip(selected_cols, sparse_support) if keep]
            if sparse_kept:
                selected_cols = sparse_kept
            self.sparse_selector_ = sfm

        self.pca_: Optional[PCA] = None
        self.pca_scaler_: Optional[StandardScaler] = None
        if (
            self.pca_n_components not in (None, False, "None", "none", "null", "", 0)
            and len(selected_cols) >= 2
            and len(fit_clean_df) >= 2
        ):
            raw_pca = self.pca_n_components
            if isinstance(raw_pca, float) and 0.0 < raw_pca < 1.0:
                n_comp: Any = float(raw_pca)
            else:
                n_comp = min(max(1, int(raw_pca)), len(selected_cols), len(fit_clean_df))
            check_memory_budget(
                len(fit_clean_df) * len(selected_cols) * 4 * 2,
                context=f"NumeraiExtractions.pca(n_components={n_comp})",
            )
            pca_raw = fit_clean_df[selected_cols].to_numpy(dtype=np.float32, copy=False)
            self.pca_scaler_ = StandardScaler().fit(pca_raw)
            self.pca_ = PCA(n_components=n_comp, random_state=42)
            self.pca_.fit(self.pca_scaler_.transform(pca_raw))

        self.factor_scaler_: Optional[StandardScaler] = None
        self.factor_model_: Optional[Any] = None
        if (
            self.factor_n_components not in (None, False, "None", "none", "null", "", 0)
            and len(selected_cols) >= 2
            and len(fit_clean_df) >= 2
        ):
            regime_mod = importlib.import_module("regime_features")
            n_fact = min(max(1, int(self.factor_n_components)), len(selected_cols), len(fit_clean_df))
            check_memory_budget(
                len(fit_clean_df) * len(selected_cols) * 4 * 2,
                context=f"NumeraiExtractions.factor_analysis(n_components={n_fact})",
            )
            fa_raw = fit_clean_df[selected_cols].to_numpy(dtype=np.float32, copy=False)
            self.factor_scaler_, self.factor_model_ = regime_mod.fit_factor_analysis_model(
                fa_raw,
                n_components=n_fact,
                random_state=42,
            )

        self.feature_names_in_ = np.asarray(raw_cols, dtype=object)
        self.n_features_in_ = len(raw_cols)
        self.feature_corrs_series_ = corr_series
        self.selected_feature_names_ = selected_cols
        self.selected_corrs_ = corr_series.reindex(selected_cols).fillna(0.0).to_numpy(dtype=np.float64)
        self.signal_scalers_ = {}
        self.era_means_tail_: Optional[pd.DataFrame] = None
        self.ticker_tail_df_: Optional[pd.DataFrame] = None
        self.markov_model_: Optional[Dict[str, Any]] = None
        self.hmm_model_: Optional[Dict[str, Any]] = None

        if (bool(self.include_markov_features) or bool(self.include_hmm_regime)) and fit_era_series is not None:
            regime_mod = importlib.import_module("regime_features")
            seq_top_n_fit = max(1, int(self.sequence_top_n or 4))
            fit_top_cols = selected_cols[: min(seq_top_n_fit, len(selected_cols))]
            if fit_top_cols:
                fit_era_means = fit_clean_df[fit_top_cols].groupby(fit_era_series, sort=True).mean()
                agg_fit_signal = fit_era_means.mean(axis=1).to_numpy(dtype=np.float64, copy=False)
                if bool(self.include_markov_features):
                    self.markov_model_ = regime_mod.fit_markov_regime_model(
                        agg_fit_signal,
                        n_states=int(self.markov_n_states or 3),
                    )
                if bool(self.include_hmm_regime):
                    self.hmm_model_ = regime_mod.fit_gaussian_hmm_model(
                        agg_fit_signal,
                        n_states=int(self.hmm_n_states or 3),
                        random_state=42,
                    )

        # Always run a strictly training-only fitting pass whenever frozen scalers or causal tail buffers are needed
        need_fit_pass = (
            str(self.quantize_scope or "era").strip().lower() == "train_fit"
            or bool(self.include_rolling_era)
            or bool(self.include_lag_diff)
            or bool(self.include_garch_features)
            or bool(self.include_markov_features)
            or bool(self.include_hmm_regime)
            or bool(self.include_kalman_state)
            or (self.ticker_features not in (None, False, "None", "none", "null", ""))
        )
        if need_fit_pass:
            self._is_fitting_ = True
            try:
                _ = self.transform(X_df.loc[fit_mask])
            finally:
                self._is_fitting_ = False
        return self

    def _resolve_feature_groups_map(self) -> Dict[str, List[str]]:
        selected_set = set(self.selected_feature_names_)
        decoded_groups = _decode_structured(self.feature_groups)
        if isinstance(decoded_groups, (list, tuple)):
            try:
                decoded_groups = {str(k): list(v) for k, v in decoded_groups}
            except (TypeError, ValueError):
                decoded_groups = None
        groups_map: Dict[str, List[str]] = {}
        if isinstance(decoded_groups, Mapping):
            groups_map = {
                str(grp): [str(c) for c in cols if str(c) in selected_set]
                for grp, cols in decoded_groups.items()
                if isinstance(cols, (list, tuple, set))
            }
            groups_map = {grp: cols for grp, cols in groups_map.items() if len(cols) >= 2}
        if not groups_map:
            prefix_groups: Dict[str, List[str]] = {}
            for col in self.selected_feature_names_:
                parts = col.split("_")
                grp_key = parts[1] if len(parts) > 2 and parts[0] == "feature" else parts[0]
                grp_key = "".join(ch for ch in grp_key if not ch.isdigit()) or "group"
                prefix_groups.setdefault(grp_key, []).append(col)
            groups_map = {grp: cols for grp, cols in prefix_groups.items() if len(cols) >= 2}
        return groups_map

    def _add_group_stat_columns(
        self,
        base_features: pd.DataFrame,
        era_vals: Optional[pd.Series],
        extra_cols: Dict[str, Any],
    ) -> None:
        group_stat_tokens = _parse_pipe_tokens(self.basic_group_stats, ("mean", "std", "skew"))
        if not group_stat_tokens:
            return
        need_mean = "mean" in group_stat_tokens
        need_std = "std" in group_stat_tokens
        need_skew = "skew" in group_stat_tokens
        for grp, grp_cols in self._resolve_feature_groups_map().items():
            if is_cv_time_guard_active():
                check_time_budget(None, context="NumeraiExtractions.transform")
            row_mean, row_std, row_skew = compute_row_group_stats_chunked(
                base_features,
                grp_cols,
                need_mean=need_mean,
                need_std=need_std,
                need_skew=need_skew,
            )
            if row_mean is not None:
                extra_cols[f"feature_{grp}_mean"] = np.clip(np.rint(row_mean), 0, 4).astype(np.int8)
            if row_std is not None:
                extra_cols[f"feature_{grp}_std"] = self._quantize_signal(
                    row_std, era_vals, f"feature_{grp}_std"
                )
            if row_skew is not None:
                extra_cols[f"feature_{grp}_skew"] = self._quantize_signal(
                    row_skew, era_vals, f"feature_{grp}_skew"
                )
            del row_mean, row_std, row_skew

    def _add_dispersion_columns(
        self,
        base_features: pd.DataFrame,
        era_vals: Optional[pd.Series],
        extra_cols: Dict[str, Any],
    ) -> None:
        dispersion_tokens = _parse_pipe_tokens(self.era_dispersion_features, ("mean", "std", "extreme_frac"))
        if not dispersion_tokens:
            return
        n_rows_disp = len(base_features)
        disp_batch = 65_536
        row_mean_out = np.empty(n_rows_disp, dtype=np.float32) if "mean" in dispersion_tokens else None
        row_std_out = np.empty(n_rows_disp, dtype=np.float32) if "std" in dispersion_tokens else None
        row_ext_out = np.empty(n_rows_disp, dtype=np.float32) if "extreme_frac" in dispersion_tokens else None
        for start_r in range(0, n_rows_disp, disp_batch):
            end_r = min(n_rows_disp, start_r + disp_batch)
            chunk_mat = base_features[start_r:end_r].to_numpy(dtype=np.float32, copy=False)
            if row_mean_out is not None:
                row_mean_out[start_r:end_r] = chunk_mat.mean(axis=1)
            if row_std_out is not None:
                row_std_out[start_r:end_r] = chunk_mat.std(axis=1)
            if row_ext_out is not None:
                row_ext_out[start_r:end_r] = ((chunk_mat == 0) | (chunk_mat == 4)).mean(axis=1)
            del chunk_mat
        if row_mean_out is not None:
            extra_cols["row_feat_mean_bin"] = np.clip(np.rint(row_mean_out), 0, 4).astype(np.int8)
        if row_std_out is not None:
            extra_cols["row_feat_std_bin"] = self._quantize_signal(row_std_out, era_vals, "row_feat_std_bin")
        if row_ext_out is not None:
            extra_cols["row_extreme_frac_bin"] = np.clip(np.rint(row_ext_out * 4.0), 0, 4).astype(np.int8)
        del row_mean_out, row_std_out, row_ext_out

    def _add_ticker_sequence_columns(
        self,
        X_df: pd.DataFrame,
        base_features: pd.DataFrame,
        era_vals: Optional[pd.Series],
        seq_top_n: int,
        scope: str,
        extra_cols: Dict[str, Any],
    ) -> None:
        if (
            self.ticker_features in (None, False, "None", "none", "null", "")
            or era_vals is None
            or self.ticker_col not in X_df.columns
        ):
            return
        raw_tw = _decode_structured(self.ticker_windows)
        t_windows = [int(w) for w in raw_tw] if isinstance(raw_tw, (list, tuple)) else [4, 12]
        raw_tlags = _decode_structured(self.ticker_lag_steps)
        t_lags = [int(k) for k in raw_tlags] if isinstance(raw_tlags, (list, tuple)) else None
        top_ticker_cols = [c for c in self.selected_feature_names_ if "_ticker_" not in c][:seq_top_n]
        if not top_ticker_cols:
            return
        already_precomputed = all(
            any(f"{col}_ticker_" in existing for existing in self.selected_feature_names_)
            for col in top_ticker_cols[:1]
        )
        if already_precomputed:
            return
        temp_ticker_in = base_features[top_ticker_cols].copy()
        temp_ticker_in[self.era_col] = era_vals
        temp_ticker_in[self.ticker_col] = X_df[self.ticker_col].astype(str)
        is_fit_call = bool(getattr(self, "_is_fitting_", False))
        max_t_lookback = max(t_windows + (t_lags if t_lags else []) + [12])

        if is_fit_call:
            uniq_fit_eras = sorted(era_vals.unique())
            keep_tail_eras = set(uniq_fit_eras[-max_t_lookback:])
            self.ticker_tail_df_ = temp_ticker_in.loc[era_vals.isin(keep_tail_eras)].copy()
            ticker_work_in = temp_ticker_in
            used_tail = False
        else:
            saved_tail = getattr(self, "ticker_tail_df_", None)
            if saved_tail is not None and len(saved_tail) > 0 and len(era_vals) > 0:
                min_cur_era = int(era_vals.min())
                causal_tail = saved_tail.loc[saved_tail[self.era_col] < min_cur_era]
                if len(causal_tail) > 0:
                    tail_part = causal_tail.copy()
                    tail_part["_is_query_row_"] = False
                    query_part = temp_ticker_in.copy()
                    query_part["_is_query_row_"] = True
                    ticker_work_in = pd.concat([tail_part, query_part], axis=0, ignore_index=True)
                    used_tail = True
                else:
                    ticker_work_in = temp_ticker_in
                    used_tail = False
            else:
                ticker_work_in = temp_ticker_in
                used_tail = False

        eff_ticker_qscope = "global" if scope == "global" else "era"
        data_utils_mod = importlib.import_module("data_utils")
        temp_ticker_out, added_ticker_cols = data_utils_mod.compute_per_ticker_timeseries_features(
            ticker_work_in,
            top_ticker_cols,
            ticker_col=self.ticker_col,
            era_col=self.era_col,
            ticker_features=self.ticker_features,
            ticker_windows=t_windows,
            ticker_lag_steps=t_lags,
            top_n_cols=len(top_ticker_cols),
            quantize_scope=eff_ticker_qscope,
        )
        if used_tail:
            temp_ticker_out = temp_ticker_out.loc[temp_ticker_out["_is_query_row_"]]
        for col_name in added_ticker_cols:
            extra_cols[col_name] = temp_ticker_out[col_name].to_numpy(dtype=np.int8)

    def _quantize_for_regime(
        self,
        values: np.ndarray,
        era_vals: Optional[pd.Series],
        signal_key: str,
        scope: str,
    ) -> np.ndarray:
        """Quantize a regime or factor feature consistently with `quantize_scope`."""
        if scope == "global":
            return quantize_to_5bins(values, quantize_scope="global")
        if scope == "era":
            return self._quantize_signal(values, era_vals, signal_key)
        return self._quantize_signal_frozen(values, signal_key)

    def _add_era_sequence_columns(
        self,
        base_features: pd.DataFrame,
        era_vals: pd.Series,
        seq_top_n: int,
        scope: str,
        extra_cols: Dict[str, Any],
    ) -> None:
        extra_cols[self.era_col] = era_vals
        if self.fourier_order not in (None, "none", "None", "", 0, False) and int(self.fourier_order) > 0:
            period = max(2.0, float(self.fourier_period_eras or 52.0))
            era_float = era_vals.to_numpy(dtype=np.float64)
            for harmonic in range(1, int(self.fourier_order) + 1):
                angle = 2.0 * np.pi * float(harmonic) * era_float / period
                extra_cols[f"fourier_sin_k{harmonic}"] = np.round(np.sin(angle) * 2.0 + 2.0).clip(0, 4).astype(np.int8)
                extra_cols[f"fourier_cos_k{harmonic}"] = np.round(np.cos(angle) * 2.0 + 2.0).clip(0, 4).astype(np.int8)

        raw_windows = _decode_structured(self.rolling_era_windows)
        rolling_active = bool(self.include_rolling_era) and (raw_windows not in (None, "none", "None", "", False))
        raw_lags = _decode_structured(self.era_lag_scales)
        lag_active = bool(self.include_lag_diff) and (raw_lags not in (None, "none", "None", "", False))
        garch_active = bool(self.include_garch_features)
        markov_active = bool(self.include_markov_features) and (getattr(self, "markov_model_", None) is not None)
        hmm_active = bool(self.include_hmm_regime) and (getattr(self, "hmm_model_", None) is not None)
        kalman_active = bool(self.include_kalman_state)
        top_cols = self.selected_feature_names_[: min(seq_top_n, len(self.selected_feature_names_))]
        need_era_means = rolling_active or lag_active or garch_active or markov_active or hmm_active or kalman_active
        era_means = base_features[top_cols].groupby(era_vals, sort=True).mean() if (need_era_means and top_cols) else None
        if not need_era_means or era_means is None:
            return

        windows = [int(w) for w in raw_windows] if isinstance(raw_windows, (list, tuple)) else [4, 12]
        lags = [int(l_val) for l_val in raw_lags] if isinstance(raw_lags, (list, tuple)) else [1, 2, 4]
        max_era_hist = max(windows + lags + [1])
        if bool(getattr(self, "_is_fitting_", False)):
            self.era_means_tail_ = era_means.tail(max_era_hist).copy()
            combined_era_means = era_means
        else:
            saved_em = getattr(self, "era_means_tail_", None)
            if saved_em is not None and len(saved_em) > 0 and len(era_means) > 0:
                min_cur_e = era_means.index.min()
                causal_em = saved_em.loc[saved_em.index < min_cur_e]
                combined_era_means = pd.concat([causal_em, era_means], axis=0).sort_index() if len(causal_em) > 0 else era_means
            else:
                combined_era_means = era_means

        if rolling_active:
            for window in windows:
                if window <= 1:
                    continue
                rolling_means = combined_era_means.rolling(window=window, min_periods=1).mean()
                for col in top_cols:
                    mapped = era_vals.map(rolling_means[col]).to_numpy(dtype=np.float64)
                    extra_cols[f"{col}_era_roll{window}"] = (
                        quantize_to_5bins(mapped, quantize_scope="global")
                        if scope == "global"
                        else self._quantize_signal_frozen(mapped, f"{col}_era_roll{window}")
                    )

        if lag_active:
            for lag_step in lags:
                if lag_step <= 0:
                    continue
                diff_means = combined_era_means.diff(periods=lag_step).fillna(0.0)
                for col in top_cols:
                    mapped = era_vals.map(diff_means[col]).to_numpy(dtype=np.float64)
                    extra_cols[f"{col}_era_diff{lag_step}"] = (
                        quantize_to_5bins(mapped, quantize_scope="global")
                        if scope == "global"
                        else self._quantize_signal_frozen(mapped, f"{col}_era_diff{lag_step}")
                    )

        if garch_active or markov_active or hmm_active or kalman_active:
            regime_mod = importlib.import_module("regime_features")
            if garch_active:
                extra_cols.update(
                    regime_mod.build_garch_era_features(
                        combined_era_means, era_vals, top_cols, self._quantize_for_regime, scope
                    )
                )
            if markov_active and self.markov_model_ is not None:
                extra_cols.update(
                    regime_mod.build_markov_era_features(
                        combined_era_means, era_vals, top_cols, self.markov_model_, self._quantize_for_regime, scope
                    )
                )
            if hmm_active and self.hmm_model_ is not None:
                extra_cols.update(
                    regime_mod.build_hmm_era_features(
                        combined_era_means, era_vals, top_cols, self.hmm_model_, self._quantize_for_regime, scope
                    )
                )
            if kalman_active:
                extra_cols.update(
                    regime_mod.build_kalman_era_features(
                        combined_era_means,
                        era_vals,
                        top_cols,
                        float(self.kalman_process_noise),
                        float(self.kalman_obs_noise),
                        self._quantize_for_regime,
                        scope,
                    )
                )

    def _apply_pca_projection(
        self,
        base_features: pd.DataFrame,
        era_vals: Optional[pd.Series],
    ) -> pd.DataFrame:
        n_rows_pca = len(base_features)
        n_comp_out = int(getattr(self.pca_, "n_components_", self.pca_.components_.shape[0]))
        pca_scores = np.empty((n_rows_pca, n_comp_out), dtype=np.float32)
        pca_batch = 65_536
        pca_scaler = getattr(self, "pca_scaler_", None)
        for start_r in range(0, n_rows_pca, pca_batch):
            end_r = min(n_rows_pca, start_r + pca_batch)
            pca_chunk = base_features[start_r:end_r].to_numpy(dtype=np.float32, copy=False)
            if pca_scaler is not None:
                pca_chunk = pca_scaler.transform(pca_chunk)
            pca_scores[start_r:end_r] = self.pca_.transform(pca_chunk)
            del pca_chunk
        pca_cols = {
            f"pca_comp_{comp_idx}": self._quantize_signal(
                pca_scores[:, comp_idx], era_vals, f"pca_comp_{comp_idx}"
            )
            for comp_idx in range(pca_scores.shape[1])
        }
        del pca_scores
        return pd.DataFrame(pca_cols, index=base_features.index)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X, columns=list(self.feature_names_in_))
        era_vals = (
            pd.to_numeric(X_df[self.era_col], errors="coerce").fillna(1).astype(np.int32)
            if self.era_col in X_df.columns
            else None
        )
        base_features, _ = _fill_missing_features(
            X_df[self.selected_feature_names_],
            missing_fill_value=self.missing_fill_value,
            era_series=era_vals,
            learned_fill_map=getattr(self, "learned_fill_map_", None),
        )
        extra_cols: Dict[str, Any] = {}
        scope = str(self.quantize_scope or "era").strip().lower()
        seq_top_n = max(1, int(self.sequence_top_n or 4))

        self._add_group_stat_columns(base_features, era_vals, extra_cols)
        self._add_dispersion_columns(base_features, era_vals, extra_cols)
        if is_cv_time_guard_active():
            check_time_budget(None, context="NumeraiExtractions.transform")
        self._add_ticker_sequence_columns(X_df, base_features, era_vals, seq_top_n, scope, extra_cols)
        if era_vals is not None:
            self._add_era_sequence_columns(base_features, era_vals, seq_top_n, scope, extra_cols)
        if getattr(self, "factor_model_", None) is not None and getattr(self, "factor_scaler_", None) is not None:
            regime_mod = importlib.import_module("regime_features")
            extra_cols.update(
                regime_mod.transform_factor_analysis_features(
                    base_features,
                    era_vals,
                    self.factor_scaler_,
                    self.factor_model_,
                    self._quantize_for_regime,
                    scope,
                )
            )
        if getattr(self, "pca_", None) is not None:
            base_features = self._apply_pca_projection(base_features, era_vals)
        if extra_cols:
            return pd.concat([base_features, pd.DataFrame(extra_cols, index=base_features.index)], axis=1)
        return base_features


NumeraiFeatureExtractor = NumeraiExtractions
NumeraiSequenceExtractor = NumeraiExtractions


# ---------------------------------------------------------------------------
# Numerai Evaluation Helpers (`numerai_corr`, Spearman, Payout, Sharpe, MAE, Feature Exposure, Sanity Tripwire, Diagnostics Export)
# ---------------------------------------------------------------------------

def sharpe_ratio(corrs: pd.Series) -> float:
    """Calculate the Numerai Sharpe ratio across per-era correlations via `numerai_tools.scoring.sharpe_ratio` (with zero-variance guard)."""
    clean = pd.Series(corrs, dtype=np.float64).dropna()
    if len(clean) == 0 or float(np.std(clean)) <= 1e-12:
        return 0.0
    val = float(numerai_sharpe_ratio(clean))
    return val if np.isfinite(val) else 0.0


def compute_per_era_spearman_corr(y_true: Any, y_pred: Any, eras: Optional[Any] = None) -> pd.Series:
    """Compute per-era Spearman rank correlation via `numerai_tools.scoring.spearman_correlation`."""
    targets = np.asarray(y_true, dtype=np.float64).ravel()
    preds = np.asarray(y_pred, dtype=np.float64).ravel()
    era_arr = np.ones(len(targets), dtype=np.int32) if eras is None else np.asarray(eras).ravel()

    frame = pd.DataFrame({"era": era_arr, "target": targets, "prediction": preds})
    era_scores: Dict[Any, float] = {}
    for era_key, era_df in frame.groupby("era", sort=True):
        valid_df = era_df.dropna(subset=["target", "prediction"])
        if len(valid_df) < 3:
            era_scores[era_key] = 0.0
            continue
        t_arr = valid_df["target"].to_numpy(dtype=np.float64, copy=False)
        p_arr = valid_df["prediction"].to_numpy(dtype=np.float64, copy=False)
        if _is_constant_1d(p_arr) or _is_constant_1d(t_arr):
            era_scores[era_key] = 0.0
        else:
            corr_val = float(numerai_spearman_correlation(valid_df["target"], valid_df["prediction"]))
            era_scores[era_key] = corr_val if np.isfinite(corr_val) else 0.0
    return pd.Series(era_scores, dtype=np.float64)


def compute_per_era_numerai_corr(y_true: Any, y_pred: Any, eras: Optional[Any] = None) -> pd.Series:
    """Compute official `numerai_tools.scoring.numerai_corr` per era and return the era Series."""
    targets = np.asarray(y_true, dtype=np.float64).ravel()
    preds = np.asarray(y_pred, dtype=np.float64).ravel()
    era_arr = np.ones(len(targets), dtype=np.int32) if eras is None else np.asarray(eras).ravel()

    frame = pd.DataFrame({"era": era_arr, "target": targets, "prediction": preds})
    era_scores: Dict[Any, float] = {}
    for era_key, era_df in frame.groupby("era", sort=True):
        valid_df = era_df.dropna(subset=["target", "prediction"])
        if len(valid_df) < 3:
            era_scores[era_key] = 0.0
            continue
        t_arr = valid_df["target"].to_numpy(dtype=np.float64, copy=False)
        p_arr = valid_df["prediction"].to_numpy(dtype=np.float64, copy=False)
        if _is_constant_1d(p_arr) or _is_constant_1d(t_arr):
            era_scores[era_key] = 0.0
        else:
            score_val = float(numerai_corr(valid_df[["prediction"]], valid_df["target"])["prediction"])
            era_scores[era_key] = score_val if np.isfinite(score_val) else 0.0
    return pd.Series(era_scores, dtype=np.float64)


def compute_feature_exposure(
    features_df: pd.DataFrame,
    predictions: Any,
    feature_columns: Optional[Sequence[str]] = None,
    *,
    eras: Optional[Any] = None,
    return_per_era: bool = False,
) -> Union[float, Tuple[float, pd.Series]]:
    """Compute Feature Exposure (`std([spearman(pred, f)])`): per-era mean when `eras` is supplied, pooled otherwise."""
    if feature_columns is not None and len(feature_columns) == 0:
        return (float(np.nan), pd.Series(dtype=np.float64)) if return_per_era else float(np.nan)
    preds = np.asarray(predictions, dtype=np.float64).ravel()
    if len(preds) < 3 or _is_constant_1d(preds):
        return (0.0, pd.Series(dtype=np.float64)) if return_per_era else 0.0
    cols = (
        list(feature_columns)
        if feature_columns is not None
        else [str(col) for col in features_df.columns if str(col) not in FORBIDDEN_FEATURE_COLS]
    )
    valid_cols = [col for col in cols if col in features_df.columns]
    if not valid_cols:
        return (float(np.nan), pd.Series(dtype=np.float64)) if return_per_era else float(np.nan)

    if eras is not None:
        era_arr = np.asarray(eras).ravel()
        if len(era_arr) == len(preds) and len(np.unique(era_arr)) >= 1:
            era_exposures: Dict[Any, float] = {}
            sub_df = features_df[valid_cols]
            order = np.argsort(era_arr, kind="stable")
            sorted_eras = era_arr[order]
            change = np.empty(len(era_arr), dtype=bool)
            change[0] = True
            if len(era_arr) > 1:
                change[1:] = sorted_eras[1:] != sorted_eras[:-1]
            starts = np.flatnonzero(change)
            ends = np.append(starts[1:], len(era_arr))
            row_labels = sub_df.index.to_numpy()
            for s, e in zip(starts, ends):
                idx = order[s:e]
                era_key = sorted_eras[s]
                p_e = preds[idx]
                if len(idx) < 3 or _is_constant_1d(p_e):
                    era_exposures[era_key] = 0.0
                    continue
                fc = _pooled_pearson_corr(sub_df.loc[row_labels[idx]], p_e, rank_columns=True)
                era_exposures[era_key] = float(np.std(fc)) if len(fc) else 0.0
            per_era_s = pd.Series(era_exposures, dtype=np.float64, name="feature_exposure")
            mean_fe = float(np.round(per_era_s.mean(), 4)) if len(per_era_s) else 0.0
            return (mean_fe, per_era_s) if return_per_era else mean_fe

    feature_corrs = _pooled_pearson_corr(features_df[valid_cols], preds, rank_columns=True)
    pooled_fe = float(np.round(np.std(feature_corrs), 4)) if len(feature_corrs) else 0.0
    return (pooled_fe, pd.Series([pooled_fe], dtype=np.float64)) if return_per_era else pooled_fe


def _compute_era_corr_ts_diagnostics(numerai_era_corrs: pd.Series) -> Dict[str, float]:
    """Compute white-noise, regime, and tail-risk diagnostics on per-era Numerai CORR series."""
    corrs_arr = numerai_era_corrs.to_numpy(dtype=np.float64)
    corrs_std = float(np.std(corrs_arr)) if len(corrs_arr) else 0.0
    lb_lag = min(10, max(1, int(np.log(max(2, len(corrs_arr))))))
    ljung_box_pvalue = 1.0
    if len(corrs_arr) > lb_lag + 1 and corrs_std > 1e-12:
        try:
            lb_df = acorr_ljungbox(corrs_arr, lags=[lb_lag], return_df=True)
            raw_lb_p = float(lb_df["lb_pvalue"].to_numpy()[0])
            if np.isfinite(raw_lb_p):
                ljung_box_pvalue = float(np.round(raw_lb_p, 4))
        except Exception:
            ljung_box_pvalue = 1.0

    arch_lm_pvalue = 1.0
    if len(corrs_arr) >= 6 and corrs_std > 1e-12:
        try:
            nlags_arch = min(4, max(1, (len(corrs_arr) - 2) // 3))
            raw_arch_p = _run_arch_lm_pvalue(corrs_arr, nlags=nlags_arch)
            if np.isfinite(raw_arch_p):
                arch_lm_pvalue = float(np.round(raw_arch_p, 4))
        except Exception:
            arch_lm_pvalue = 1.0

    adf_pvalue = 1.0
    if len(corrs_arr) >= 6 and corrs_std > 1e-12:
        try:
            _, raw_adf_p = _run_adfuller(corrs_arr, maxlag=min(4, max(0, len(corrs_arr) // 4 - 1)))
            if np.isfinite(raw_adf_p):
                adf_pvalue = float(np.round(raw_adf_p, 4))
        except Exception:
            adf_pvalue = 1.0

    era_corr_skew = 0.0
    if len(corrs_arr) >= 3 and corrs_std > 1e-12:
        raw_skew = float(stats.skew(corrs_arr, bias=False))
        if np.isfinite(raw_skew):
            era_corr_skew = float(np.round(raw_skew, 4))

    era_corr_kurtosis = 0.0
    jarque_bera_pvalue = 1.0
    if len(corrs_arr) >= 4 and corrs_std > 1e-12:
        raw_kurt = float(stats.kurtosis(corrs_arr, fisher=True, bias=False))
        if np.isfinite(raw_kurt):
            era_corr_kurtosis = float(np.round(raw_kurt, 4))
        raw_jb_p = float(stats.jarque_bera(corrs_arr).pvalue)
        if np.isfinite(raw_jb_p):
            jarque_bera_pvalue = float(np.round(raw_jb_p, 4))

    return {
        "ljung_box_pvalue": ljung_box_pvalue,
        "arch_lm_pvalue": arch_lm_pvalue,
        "adf_pvalue": adf_pvalue,
        "era_corr_skew": era_corr_skew,
        "era_corr_kurtosis": era_corr_kurtosis,
        "jarque_bera_pvalue": jarque_bera_pvalue,
    }


def _compute_directional_hit_rate(targets: np.ndarray, preds: np.ndarray) -> float:
    """Compute sign agreement of predictions vs. targets around 0.5 (or median if unscaled)."""
    if len(targets) == 0:
        return 0.0
    in_unit_scale = (float(np.nanmin(preds)) >= -0.05) and (float(np.nanmax(preds)) <= 1.05) and (0.15 <= float(np.mean(preds)) <= 0.85)
    pred_center = 0.5 if in_unit_scale else float(np.nanmedian(preds))
    non_neutral_mask = np.abs(targets - 0.5) > 1e-9
    if not np.any(non_neutral_mask):
        return 0.5
    return float(np.round(np.mean(np.sign(targets[non_neutral_mask] - 0.5) == np.sign(preds[non_neutral_mask] - pred_center)), 4))


def _format_eval_sanity_status(numerai_corr_mean: float) -> Tuple[str, str]:
    """Classify mean Numerai CORR against the [0.005, 0.04] sanity thresholds."""
    if numerai_corr_mean > CORR_SANITY_HIGH_THRESHOLD:
        return (
            "LEAKAGE_WARNING",
            f"[SANITY WARNING — LIKELY LEAKAGE] numerai_corr={numerai_corr_mean:.4f} > {CORR_SANITY_HIGH_THRESHOLD:.3f} ceiling "
            "(check for future era/target leakage or in-sample overfitting).",
        )
    if numerai_corr_mean < CORR_SANITY_LOW_THRESHOLD:
        return (
            "LOW_SIGNAL_WARNING",
            f"[SANITY WARNING — WEAK/BROKEN SIGNAL] numerai_corr={numerai_corr_mean:.4f} < {CORR_SANITY_LOW_THRESHOLD:.3f} floor "
            "(check alignment, target, or over-regularization).",
        )
    return (
        "OK",
        f"[SANITY CHECK PASSED] numerai_corr={numerai_corr_mean:.4f} is within healthy "
        f"[{CORR_SANITY_LOW_THRESHOLD:.3f}, {CORR_SANITY_HIGH_THRESHOLD:.3f}] Numerai range.",
    )


def _print_evaluation_report(
    res: Mapping[str, Any],
    *,
    label: Optional[str],
    tuw_info: Mapping[str, Any],
    sanity_msg: str,
) -> None:
    """Print formatted Numerai evaluation metrics and sanity check summary."""
    if label:
        print(f"--- {label} ---")
    print(
        f"Percentage Summary | Numerai CORR: {res['numerai_corr_pct']:+.2f}% | "
        f"Positive Eras: {res['positive_era_pct']:.1f}% | Era Consistency (>0.002): {res['era_consistency_pct']:.1f}% | "
        f"Directional Accuracy: {res['directional_accuracy_pct']:.1f}%"
    )
    print(f"Numerai CORR: {res['numerai_corr']:.4f}")
    print(f"Spearman Correlation: {res['spearman']:.4f}")
    print(f"Average Payout (Legacy Spearman Proxy): {res['payout']:.4f}")
    print(
        f"Sharpe Ratio (Numerai / Lo-Adj / Spearman): {res['numerai_sharpe']:.4f} / {res['lo_sharpe']:.4f} / {res['spearman_sharpe']:.4f} | "
        f"PSR (SR > 0): {res['validation_psr']:.4f} | MinTRL: {res['min_trl']} eras"
    )
    print(
        f"Cumulative CORR Drawdown: {res['corr_drawdown']:.4f} pts | Max TuW: {tuw_info['tuw_max_eras']} eras "
        f"({tuw_info['tuw_max_years']:.2f} yr) | HHI (+ / -): {res['hhi_pos']:.4f} / {res['hhi_neg']:.4f}"
    )
    if res.get("prediction_scale_mismatch", False):
        print(
            f"Mean Absolute Error (MAE, target-aligned): {res['mae']:.4f} "
            f"(raw={res.get('raw_mae', res['mae']):.4f})"
        )
        print(
            f"Forecast Bias (target-aligned mean(y - y_hat)): {res['forecast_bias']:.4f} "
            f"(raw={res.get('raw_forecast_bias', res['forecast_bias']):.4f})"
        )
    else:
        print(f"Mean Absolute Error (MAE): {res['mae']:.4f}")
        print(f"Forecast Bias (mean(y - y_hat)): {res['forecast_bias']:.4f}")
    print(f"Directional Hit Rate: {res['directional_hit_rate']:.4f} ({res['directional_accuracy_pct']:.1f}%)")
    print(
        f"Era CORR White-Noise & Regime Tests | Lag-1 ACF: {res['era_corr_lag1_acf']:.4f} | "
        f"Ljung-Box p: {res['ljung_box_pvalue']:.4f} | ARCH-LM p: {res['arch_lm_pvalue']:.4f} | ADF p: {res['adf_pvalue']:.4f}"
    )
    print(
        f"Era CORR Tail Risk | Skew: {res['era_corr_skew']:.4f} | Excess Kurtosis: {res['era_corr_kurtosis']:.4f} | "
        f"Jarque-Bera p: {res['jarque_bera_pvalue']:.4f}"
    )
    if np.isfinite(res["feature_exposure"]):
        fe_max_str = f" (max era: {res['max_feature_exposure']:.4f})" if np.isfinite(res["max_feature_exposure"]) else ""
        print(f"Feature Exposure (Per-Era Mean): {res['feature_exposure']:.4f}{fe_max_str}")
    if np.isfinite(res["feature_neutral_corr"]):
        print(f"Feature Neutral Correlation (FNC): {res['feature_neutral_corr']:.4f} (FNC Sharpe: {res['fnc_sharpe']:.4f})")
    print(sanity_msg)


def _compute_target_scaled_error_metrics(
    targets: np.ndarray,
    preds: np.ndarray,
) -> Dict[str, Any]:
    """Compute target-scale-aligned MAE/RMSE/Bias and detect prediction-vs-target scale mismatches (e.g. era_gauss)."""
    mask = np.isfinite(targets) & np.isfinite(preds)
    if not np.any(mask):
        return {
            "raw_rmse": 0.0,
            "scaled_mae": 0.0,
            "scaled_rmse": 0.0,
            "scaled_bias": 0.0,
            "prediction_scale_mismatch": False,
        }
    t_v = targets[mask]
    p_v = preds[mask]
    raw_rmse = float(np.sqrt(np.mean((t_v - p_v) ** 2)))
    t_min, t_max = float(np.min(t_v)), float(np.max(t_v))
    p_min, p_max = float(np.min(p_v)), float(np.max(p_v))
    t_span = max(t_max - t_min, 1e-6)
    mismatch = bool((p_min < t_min - 0.15 * t_span) or (p_max > t_max + 0.15 * t_span))
    if not mismatch:
        scaled_p = p_v
    else:
        p_std = float(np.std(p_v))
        t_mean = float(np.mean(t_v))
        t_std = float(np.std(t_v))
        if p_std > 1e-12 and t_std > 1e-12:
            scaled_p = t_mean + ((p_v - float(np.mean(p_v))) / p_std) * t_std
            scaled_p = np.clip(scaled_p, t_min, t_max)
        else:
            scaled_p = np.full_like(t_v, t_mean)
    return {
        "raw_rmse": float(np.round(raw_rmse, 4)),
        "scaled_mae": float(np.round(float(np.mean(np.abs(t_v - scaled_p))), 4)),
        "scaled_rmse": float(np.round(float(np.sqrt(np.mean((t_v - scaled_p) ** 2))), 4)),
        "scaled_bias": float(np.round(float(np.mean(t_v - scaled_p)), 4)),
        "prediction_scale_mismatch": mismatch,
    }


def _compute_era_sortino_ratio(
    era_corrs: pd.Series,
    target_floor: float = 0.0,
) -> float:
    """Compute downside-only Sortino ratio on per-era CORR series (penalizing only eras below `target_floor`)."""
    vals = pd.Series(era_corrs, dtype=np.float64).dropna().to_numpy(dtype=np.float64)
    if len(vals) < 2:
        return 0.0
    excess = vals - float(target_floor)
    downside = np.minimum(0.0, excess)
    downside_dev = float(np.sqrt(np.mean(downside ** 2)))
    if downside_dev <= 1e-12:
        mean_ex = float(np.mean(excess))
        return 0.0 if abs(mean_ex) <= 1e-12 else float(np.sign(mean_ex) * 10.0)
    return float(np.mean(excess) / downside_dev)


def evaluate_numerai_predictions(
    y_true: Any,
    y_pred: Any,
    eras: Optional[Any] = None,
    *,
    features_df: Optional[pd.DataFrame] = None,
    feature_columns: Optional[Sequence[str]] = None,
    compute_fnc: Optional[bool] = None,
    label: Optional[str] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Evaluate predictions using official `numerai_corr`, Numerai Forum #1454 diagnostics (Era Consistency > 0.002, FNC, per-era Feature Exposure), AFML risk stats (PSR, Lo-Sharpe, MinTRL, TuW, HHI), Sortino, annualized Lo t-stat, target-scaled error checks, and the `[0.005, 0.04]` CORR sanity tripwire."""
    targets = np.asarray(y_true, dtype=np.float64).ravel()
    preds = np.asarray(y_pred, dtype=np.float64).ravel()

    spearman_era_corrs = compute_per_era_spearman_corr(targets, preds, eras=eras)
    numerai_era_corrs = compute_per_era_numerai_corr(targets, preds, eras=eras)
    n_eras = int(len(numerai_era_corrs))
    payout_raw = (spearman_era_corrs / 0.2).clip(-1.0, 1.0)
    spearman_mean = float(np.round(spearman_era_corrs.mean(), 4)) if len(spearman_era_corrs) else 0.0
    numerai_corr_mean = float(np.round(numerai_era_corrs.mean(), 4)) if n_eras else 0.0
    payout_mean = float(np.round(payout_raw.mean(), 4)) if len(payout_raw) else 0.0
    spearman_sharpe = float(np.round(sharpe_ratio(spearman_era_corrs), 4))
    numerai_sharpe = float(np.round(sharpe_ratio(numerai_era_corrs), 4))
    era_sortino = float(np.round(_compute_era_sortino_ratio(numerai_era_corrs, target_floor=0.0), 4))
    validation_psr = float(np.round(compute_probabilistic_sharpe_ratio(numerai_era_corrs, benchmark_sr=0.0, adjust_autocorr=False), 4))
    validation_psr_lo = float(np.round(compute_probabilistic_sharpe_ratio(numerai_era_corrs, benchmark_sr=0.0, adjust_autocorr=True), 4))
    lo_info = compute_lo_adjusted_sharpe(numerai_era_corrs)
    lo_sharpe = float(np.round(lo_info["sr_lo"], 4))
    ann_scale = float(np.sqrt(52.0))
    annualized_sharpe = float(np.round(numerai_sharpe * ann_scale, 4))
    annualized_lo_sharpe = float(np.round(lo_sharpe * ann_scale, 4))
    lo_t_stat = float(np.round(lo_sharpe * np.sqrt(float(max(1, n_eras))), 4)) if n_eras > 1 else 0.0
    lo_p_value = float(np.round(float(2.0 * stats.norm.sf(abs(lo_t_stat))), 4)) if n_eras > 1 else 1.0
    min_trl = compute_min_track_record_length(numerai_era_corrs, benchmark_sr=0.0, confidence=0.95)
    min_trl_out = float(np.round(min_trl, 1)) if np.isfinite(min_trl) else float(np.inf)
    hhi_info = compute_hhi_concentration(numerai_era_corrs)
    tuw_info = compute_drawdown_and_tuw(numerai_era_corrs, is_returns=True)
    raw_mae = float(np.round(mean_absolute_error(targets, preds), 4)) if len(targets) else 0.0
    raw_forecast_bias = float(np.round(np.mean(targets - preds), 4)) if len(targets) else 0.0
    scale_errs = _compute_target_scaled_error_metrics(targets, preds)
    if scale_errs["prediction_scale_mismatch"]:
        mae_val = float(scale_errs["scaled_mae"])
        forecast_bias = float(scale_errs["scaled_bias"])
    else:
        mae_val = raw_mae
        forecast_bias = raw_forecast_bias
    raw_lag1_acf = _safe_autocorr(numerai_era_corrs.to_numpy(dtype=np.float64), lag=1) if n_eras >= 3 else 0.0
    era_corr_lag1_acf = float(np.round(raw_lag1_acf, 4)) if np.isfinite(raw_lag1_acf) else 0.0

    ts_diag = _compute_era_corr_ts_diagnostics(numerai_era_corrs)
    directional_hit_rate = _compute_directional_hit_rate(targets, preds)
    corrs_arr = numerai_era_corrs.to_numpy(dtype=np.float64)
    numerai_corr_pct = float(np.round(numerai_corr_mean * 100.0, 2))
    positive_era_pct = float(np.round(float(np.mean(corrs_arr > 0.0)) * 100.0, 2)) if len(corrs_arr) else 0.0
    era_consistency_pct = float(np.round(float(np.mean(corrs_arr > 0.002)) * 100.0, 2)) if len(corrs_arr) else 0.0
    directional_accuracy_pct = float(np.round(directional_hit_rate * 100.0, 2))

    cumulative_corr = numerai_era_corrs.cumsum()
    if len(cumulative_corr):
        running_peak = pd.Series(np.maximum.accumulate(np.insert(cumulative_corr.to_numpy(), 0, 0.0))[1:], index=cumulative_corr.index)
        corr_drawdown = float(np.round((running_peak - cumulative_corr).max(), 4))
    else:
        corr_drawdown = 0.0

    feature_exposure = float(np.nan)
    max_feature_exposure = float(np.nan)
    fnc_mean = float(np.nan)
    fnc_sharpe = float(np.nan)
    fnc_era_corrs = pd.Series(dtype=np.float64)
    if features_df is not None and (feature_columns is None or len(feature_columns) > 0):
        fe_mean, fe_per_era = compute_feature_exposure(features_df, preds, feature_columns=feature_columns, eras=eras, return_per_era=True)
        feature_exposure = float(fe_mean)
        if len(fe_per_era) > 0:
            max_feature_exposure = float(np.round(float(fe_per_era.max()), 4))
        if (compute_fnc is True) or (compute_fnc is None and len(preds) <= 250_000):
            fnc_res = compute_per_era_fnc(
                targets, preds, features_df, eras=eras, feature_columns=feature_columns, proportion=1.0, max_neutralize_features=100
            )
            fnc_mean = float(fnc_res["fnc_mean"])
            fnc_sharpe = float(fnc_res["fnc_sharpe"])
            fnc_era_corrs = fnc_res["fnc_era_corrs"]

    sanity_status, sanity_msg = _format_eval_sanity_status(numerai_corr_mean)
    result = {
        "numerai_corr": numerai_corr_mean,
        "numerai_corr_pct": numerai_corr_pct,
        "n_validation_eras": n_eras,
        "positive_era_pct": positive_era_pct,
        "era_consistency_pct": era_consistency_pct,
        "directional_accuracy_pct": directional_accuracy_pct,
        "spearman": spearman_mean,
        "payout": payout_mean,
        "legacy_spearman_payout": payout_mean,
        "numerai_sharpe": numerai_sharpe,
        "era_sortino": era_sortino,
        "lo_sharpe": lo_sharpe,
        "annualized_sharpe": annualized_sharpe,
        "annualized_lo_sharpe": annualized_lo_sharpe,
        "lo_t_stat": lo_t_stat,
        "lo_p_value": lo_p_value,
        "spearman_sharpe": spearman_sharpe,
        "validation_psr": validation_psr,
        "validation_psr_lo": validation_psr_lo,
        "min_trl": min_trl_out,
        "tuw_max_eras": int(tuw_info["tuw_max_eras"]),
        "hhi_pos": float(hhi_info["hhi_pos"]),
        "hhi_neg": float(hhi_info["hhi_neg"]),
        "mae": mae_val,
        "forecast_bias": forecast_bias,
        "raw_mae": raw_mae,
        "raw_forecast_bias": raw_forecast_bias,
        **scale_errs,
        "directional_hit_rate": directional_hit_rate,
        "era_corr_lag1_acf": era_corr_lag1_acf,
        **ts_diag,
        "corr_drawdown": corr_drawdown,
        "feature_exposure": feature_exposure,
        "max_feature_exposure": max_feature_exposure,
        "feature_neutral_corr": fnc_mean,
        "fnc_sharpe": fnc_sharpe,
        "fnc_era_corrs": fnc_era_corrs,
        "sanity_status": sanity_status,
        "numerai_era_corrs": numerai_era_corrs,
        "spearman_era_corrs": spearman_era_corrs,
    }
    if verbose:
        _print_evaluation_report(result, label=label, tuw_info=tuw_info, sanity_msg=sanity_msg)
    return result


def aggregate_chunked_fnc_series(
    fnc_chunks: Sequence[pd.Series],
) -> Tuple[float, float, pd.Series]:
    """Combine per-era FNC Series collected across streaming validation chunks into `(fnc_mean, fnc_sharpe, fnc_era_corrs)`."""
    valid_chunks = [
        pd.Series(chunk, dtype=np.float64).dropna()
        for chunk in (fnc_chunks or [])
        if chunk is not None and len(chunk) > 0
    ]
    if not valid_chunks:
        return float(np.nan), float(np.nan), pd.Series(dtype=np.float64, name="fnc")
    combined = pd.concat(valid_chunks)
    combined = combined.groupby(level=0).mean().sort_index()
    combined.name = "fnc"
    if len(combined) == 0:
        return float(np.nan), float(np.nan), pd.Series(dtype=np.float64, name="fnc")
    fnc_mean = float(np.round(float(combined.mean()), 4))
    raw_sharpe = float(numerai_sharpe_ratio(combined)) if len(combined) > 1 else 0.0
    fnc_sharpe = float(np.round(raw_sharpe, 4)) if np.isfinite(raw_sharpe) else 0.0
    return fnc_mean, fnc_sharpe, combined


def compute_eda_era_stationarity(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    era_col: str = "era",
) -> pd.DataFrame:
    """Run Augmented Dickey-Fuller (`adfuller`) stationarity check on per-era means of top correlated features."""
    if era_col not in df.columns or not feature_cols:
        return pd.DataFrame(columns=["feature", "adf_stat", "adf_pvalue", "stationary_at_5pct"])
    valid_cols = [str(c) for c in feature_cols if c in df.columns]
    era_means = df[valid_cols].apply(pd.to_numeric, errors="coerce").groupby(df[era_col], sort=True).mean()
    rows: List[Dict[str, Any]] = []
    for col in valid_cols:
        series_vals = era_means[col].dropna().to_numpy(dtype=np.float64)
        if len(series_vals) >= 6 and float(np.std(series_vals)) > 1e-12:
            try:
                raw_stat, raw_pval = _run_adfuller(
                    series_vals, maxlag=min(4, max(0, len(series_vals) // 4 - 1))
                )
                stat_val = float(np.round(raw_stat, 4))
                pval = float(np.round(raw_pval, 4)) if np.isfinite(raw_pval) else 1.0
            except Exception:
                stat_val, pval = 0.0, 1.0
        else:
            stat_val, pval = 0.0, 1.0
        rows.append({
            "feature": col,
            "adf_stat": stat_val,
            "adf_pvalue": pval,
            "stationary_at_5pct": bool(pval < 0.05),
        })
    return pd.DataFrame(rows)


def _run_walk_forward_step(
    start_idx: int,
    *,
    estimator: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    y_train_s: pd.Series,
    train_era_arr: np.ndarray,
    X_validation: Optional[pd.DataFrame],
    y_val_s: Optional[pd.Series],
    val_era_arr: np.ndarray,
    unique_val_eras: np.ndarray,
    step: int,
    horizon: int,
    buf: int,
    stride: int,
    mode: str,
    train_era_span: int,
    balance_era_density: bool,
    median_train_era_rows: int,
    rng: np.random.Generator,
    rng_lock: threading.Lock,
    enforce_time_budget: bool,
    wf_start_t: float,
    inner_threads: Optional[int],
    val_loader: Optional[Any],
) -> Tuple[np.ndarray, np.ndarray]:
    """Execute one chronological walk-forward refit and chunk prediction step."""
    if enforce_time_budget and is_cv_time_guard_active():
        check_time_budget(wf_start_t, context="walk_forward_predict")
    chunk_eras = unique_val_eras[start_idx : start_idx + step]
    forecast_origin_era = int(chunk_eras[0])
    settled_cutoff_era = forecast_origin_era - horizon - buf
    min_sliding_era = (settled_cutoff_era - max(1, train_era_span)) if mode == "sliding" else None

    train_mask = train_era_arr <= settled_cutoff_era
    if min_sliding_era is not None:
        train_mask = train_mask & (train_era_arr >= min_sliding_era)

    settled_val_eras = unique_val_eras[unique_val_eras <= settled_cutoff_era]
    if min_sliding_era is not None:
        settled_val_eras = settled_val_eras[settled_val_eras >= min_sliding_era]
    if stride > 1 and len(settled_val_eras) > 0:
        settled_val_eras = settled_val_eras[::stride]

    has_train = bool(np.any(train_mask))
    has_val_settled = len(settled_val_eras) > 0
    val_chunk_mask = np.isin(val_era_arr, chunk_eras)
    if not has_train and not has_val_settled:
        return val_chunk_mask, np.full(int(np.sum(val_chunk_mask)), float(np.mean(y_train_s)) if len(y_train_s) else 0.5, dtype=np.float64)

    gap_eras = unique_val_eras[(unique_val_eras > settled_cutoff_era) & (unique_val_eras < forecast_origin_era)]
    if val_loader is not None and X_validation is None:
        needed_eras = sorted({int(e) for e in np.concatenate([settled_val_eras, gap_eras, chunk_eras])})
        sub_val_df = val_loader(needed_eras)
        sub_eras = pd.to_numeric(sub_val_df["era"], errors="coerce").to_numpy(dtype=np.int32)
        target_name = getattr(y_train, "name", None) or "target"
        sub_y = pd.Series(pd.to_numeric(sub_val_df[target_name], errors="coerce").to_numpy(dtype=np.float32), index=sub_val_df.index)
        X_val_src = sub_val_df[[c for c in X_train.columns if c in sub_val_df.columns]]
        y_val_src = sub_y
        src_era_arr = sub_eras
    else:
        sub_val_df, sub_y = None, None
        X_val_src, y_val_src, src_era_arr = X_validation, y_val_s, val_era_arr

    val_fit_mask = np.isin(src_era_arr, settled_val_eras) if has_val_settled else np.zeros(len(src_era_arr), dtype=bool)
    if balance_era_density and has_train and has_val_settled and median_train_era_rows > 0:
        val_fit_indices = np.flatnonzero(val_fit_mask)
        _, vf_counts = np.unique(src_era_arr[val_fit_indices], return_counts=True)
        if len(vf_counts) > 0 and float(np.median(vf_counts)) > 1.5 * float(median_train_era_rows):
            balanced_mask = np.zeros(len(src_era_arr), dtype=bool)
            for e_id in settled_val_eras:
                e_pos = np.flatnonzero(src_era_arr == e_id)
                if len(e_pos) > median_train_era_rows:
                    with rng_lock:
                        pick = rng.choice(e_pos, size=median_train_era_rows, replace=False)
                    balanced_mask[pick] = True
                else:
                    balanced_mask[e_pos] = True
            val_fit_mask = balanced_mask

    if has_train and not has_val_settled:
        X_fit = X_train if bool(np.all(train_mask)) else X_train.loc[train_mask]
        y_fit = y_train_s if bool(np.all(train_mask)) else y_train_s.loc[train_mask]
    elif not has_train and has_val_settled:
        X_fit, y_fit = X_val_src.loc[val_fit_mask], y_val_src.loc[val_fit_mask]
    else:
        X_tr_part = X_train if bool(np.all(train_mask)) else X_train.loc[train_mask]
        y_tr_part = y_train_s if bool(np.all(train_mask)) else y_train_s.loc[train_mask]
        X_fit = pd.concat([X_tr_part, X_val_src.loc[val_fit_mask]], axis=0, ignore_index=True)
        y_fit = pd.concat([y_tr_part.reset_index(drop=True), y_val_src.loc[val_fit_mask].reset_index(drop=True)], axis=0, ignore_index=True)
        del X_tr_part, y_tr_part

    if isinstance(X_fit, pd.DataFrame) and "era" in X_fit.columns and len(X_fit) > 0:
        max_fit_era = int(pd.to_numeric(X_fit["era"], errors="coerce").max())
        if max_fit_era > settled_cutoff_era:
            raise ValueError(f"Walk-forward leakage detected: max fit era ({max_fit_era}) > settled_cutoff_era ({settled_cutoff_era}).")

    step_model = clone(estimator)
    chunk_params = step_model.get_params(deep=True)
    set_overrides: Dict[str, Any] = {}
    if "estimator__walk_forward_step_eras" in chunk_params:
        set_overrides["estimator__walk_forward_step_eras"] = None
    elif "walk_forward_step_eras" in chunk_params:
        set_overrides["walk_forward_step_eras"] = None
    if stride > 1:
        if "estimator__era_stride" in chunk_params:
            set_overrides["estimator__era_stride"] = 1
        elif "era_stride" in chunk_params:
            set_overrides["era_stride"] = 1
    if inner_threads is not None:
        for k in ("estimator__lgbm_n_jobs", "lgbm_n_jobs", "estimator__n_jobs", "n_jobs"):
            if k in chunk_params:
                set_overrides[k] = inner_threads
    if set_overrides:
        step_model.set_params(**set_overrides)
    step_model.fit(X_fit, y_fit)

    src_chunk_mask = np.isin(src_era_arr, chunk_eras)
    gap_mask = (src_era_arr > settled_cutoff_era) & (src_era_arr < forecast_origin_era)
    if bool(np.any(gap_mask)) and isinstance(X_val_src, pd.DataFrame):
        non_target_cols = [c for c in X_val_src.columns if not str(c).startswith("target")]
        X_gap = X_val_src.loc[gap_mask, non_target_cols]
        X_chunk = X_val_src.loc[src_chunk_mask, non_target_cols]
        X_pred_in = pd.concat([X_gap, X_chunk], axis=0, ignore_index=True)
        chunk_preds_full = np.asarray(step_model.predict(X_pred_in), dtype=np.float64).ravel()
        out_preds = chunk_preds_full[len(X_gap) :]
        del X_gap, X_chunk, X_pred_in, chunk_preds_full
    else:
        out_preds = np.asarray(step_model.predict(X_val_src.loc[src_chunk_mask]), dtype=np.float64).ravel()

    del X_fit, y_fit, step_model, sub_val_df, sub_y, X_val_src
    gc.collect()
    return val_chunk_mask, out_preds


@contextmanager
def timed_stage(label: str, track_peak: bool = False):
    """Log wall-clock duration, free RAM, and optional peak allocation/RSS for a pipeline stage."""

    started_tm = bool(track_peak) and not tracemalloc.is_tracing()
    if started_tm:
        tracemalloc.start()
    t0 = time.perf_counter()
    try:
        yield
    finally:
        avail = _get_available_ram_gb()
        ram_str = f" | avail_ram={avail:.1f}GB" if avail is not None else ""
        peak_str = ""
        if track_peak:
            _, peak_bytes = tracemalloc.get_traced_memory()
            peak_str = f" | stage_peak={peak_bytes / float(1024 ** 2):.1f}MB"
            if started_tm:
                tracemalloc.stop()
        print(f"[Stage] {label} finished in {time.perf_counter() - t0:.1f}s{ram_str}{peak_str}")


def _prefetch_producer(
    q: Any,
    loader_fn: Callable[[Any], Any],
    items: Sequence[Any],
    sentinel: object,
) -> None:
    """Populate a bounded prefetch queue with `(ok, payload)` tuples."""
    try:
        for item in items:
            q.put((True, loader_fn(item)))
    except BaseException as exc:
        q.put((False, exc))
    finally:
        q.put((True, sentinel))


def iter_prefetched_chunks(loader_fn: Callable[[Any], Any], items: Sequence[Any], maxsize: int = 1):
    """Yield `loader_fn(item)` results using a bounded stdlib Queue for backpressure."""

    q: queue.Queue = queue.Queue(maxsize=max(1, int(maxsize)))
    sentinel = object()
    t = threading.Thread(target=_prefetch_producer, args=(q, loader_fn, items, sentinel), daemon=True)
    t.start()
    while True:
        ok, payload = q.get()
        if not ok:
            raise payload
        if payload is sentinel:
            break
        yield payload


def max_extractor_lookback(model_obj: Any) -> int:
    """Return the maximum lookback window (in eras) configured on a fitted pipeline's extractor."""
    if model_obj is None or not hasattr(model_obj, "named_steps"):
        return 0
    est = model_obj.named_steps.get("estimator")
    ext = getattr(est, "extractor_", None)
    if ext is None:
        return 0
    wins: List[int] = []
    for attr in ("rolling_era_windows", "era_lag_scales", "ticker_windows", "ticker_lag_steps"):
        vals = getattr(ext, attr, None)
        if vals:
            wins.extend(int(v) for v in vals)
    return max(wins) if wins else 0


def release_process_memory() -> None:
    """Run Python garbage collection and call glibc malloc_trim(0) on Linux to return freed arenas to the OS."""
    gc.collect()
    try:
        libc_name = ctypes.util.find_library("c")
        if libc_name:
            libc = ctypes.CDLL(libc_name)
            trim_fn = getattr(libc, "malloc_trim", None)
            if trim_fn is not None:
                trim_fn(0)
    except Exception:
        pass


def _get_available_ram_gb() -> Optional[float]:
    """Return currently available container/system RAM in GiB via `get_available_memory_bytes`."""
    available_bytes = get_available_memory_bytes()
    if available_bytes is not None and available_bytes > 0:
        return float(available_bytes) / float(1024 ** 3)
    return None


def _compute_ram_budgeted_wf_jobs(
    req_jobs: int,
    n_rows: int,
    n_features: int,
    n_steps: int,
    *,
    has_inner_threads: bool,
    safety_fraction: float = 0.65,
) -> int:
    """Maximize walk-forward workers (`1..req_jobs`) without exceeding available RAM."""
    if req_jobs <= 1 or n_steps <= 1:
        return 1
    cap = min(2, req_jobs, n_steps) if has_inner_threads else min(req_jobs, n_steps)
    avail_gb = _get_available_ram_gb()
    if avail_gb is None or avail_gb <= 0.0:
        return cap
    n_feat_eff = max(1, int(n_features))
    est = estimate_chunk_memory_floor_gb(
        n_rows=max(1, int(n_rows)),
        n_features=n_feat_eff,
        input_dtype_bytes=1,
        work_dtype_bytes=4,
        copy_multiplier=2.0,
        overhead_gb=1.5,
    )
    per_worker_gb = max(1.0, float(est["projected_peak_gb"]))
    budget_gb = float(avail_gb) * float(safety_fraction)
    ram_cap = max(1, int(budget_gb // per_worker_gb))
    return max(1, min(cap, ram_cap))


def walk_forward_predict(
    estimator: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    train_eras: pd.Series,
    X_validation: Optional[pd.DataFrame],
    y_validation: Optional[pd.Series],
    validation_eras: pd.Series,
    *,
    step_eras: int = 20,
    window_mode: str = "expanding",
    target_horizon_eras: int = 4,
    era_stride: int = 1,
    settlement_buffer_eras: int = 0,
    balance_era_density: bool = True,
    random_state: int = 42,
    enforce_time_budget: bool = False,
    n_jobs: int = 1,
    val_loader: Optional[Any] = None,
) -> np.ndarray:
    """Chronological walk-forward holdout evaluation respecting `target_horizon_eras` settlement lag,
    optional `settlement_buffer_eras`, era-density equalization, double-stride prevention, causal
    feature-only gap context for rolling/sequence predictors, optional chunked `val_loader`, and
    parallel step execution via `n_jobs`."""

    train_era_arr = np.asarray(train_eras, dtype=np.int32).ravel()
    val_era_arr = np.asarray(validation_eras, dtype=np.int32).ravel()
    unique_val_eras = np.array(sorted(np.unique(val_era_arr)), dtype=np.int32)
    step = max(1, int(step_eras))
    horizon = max(1, int(target_horizon_eras))
    buf = max(0, int(settlement_buffer_eras))
    stride = max(1, int(era_stride))
    mode = str(window_mode or "expanding").strip().lower()
    train_era_span = int(np.max(train_era_arr) - np.min(train_era_arr)) if len(train_era_arr) else 52
    rng = np.random.default_rng(int(random_state))
    rng_lock = threading.Lock()
    median_train_era_rows = int(np.median(np.unique(train_era_arr, return_counts=True)[1])) if len(train_era_arr) > 0 else 0

    y_train_s = pd.Series(np.asarray(y_train, dtype=np.float32).ravel(), index=X_train.index)
    y_val_s = (
        pd.Series(np.asarray(y_validation, dtype=np.float32).ravel(), index=X_validation.index)
        if (X_validation is not None and y_validation is not None)
        else None
    )

    _bu_mod = sys.modules.get("baseline_utils")
    _lgb_mod = sys.modules.get("lgbm_utils")
    _prev_ext_suspended = bool(getattr(_bu_mod, "_EXTRACTION_CACHE_SUSPENDED", False)) if _bu_mod is not None else False
    _prev_lgb_suspended = bool(getattr(_lgb_mod, "_LGB_DATASET_CACHE_SUSPENDED", False)) if _lgb_mod is not None else False
    if _bu_mod is not None and hasattr(_bu_mod, "set_extraction_cache_suspended"):
        _bu_mod.set_extraction_cache_suspended(True)
    if _lgb_mod is not None and hasattr(_lgb_mod, "set_lgb_dataset_cache_suspended"):
        _lgb_mod.set_lgb_dataset_cache_suspended(True)

    n_val_total = len(X_validation) if X_validation is not None else len(val_era_arr)
    wf_preds = np.full(n_val_total, float(np.mean(y_train_s)) if len(y_train_s) else 0.5, dtype=np.float64)
    wf_start_t = time.perf_counter()
    start_indices = list(range(0, len(unique_val_eras), step))

    cpu_cnt = os.cpu_count() or 1
    req_jobs = cpu_cnt if int(n_jobs) < 0 else max(1, int(n_jobs))
    base_params = estimator.get_params(deep=True)
    has_inner_threads = ("estimator__lgbm_n_jobs" in base_params) or ("lgbm_n_jobs" in base_params) or ("estimator__n_jobs" in base_params) or ("n_jobs" in base_params)
    n_feat_wf = X_train.shape[1] if hasattr(X_train, "shape") and len(X_train.shape) > 1 else 1
    eff_val_fit_rows = int(np.ceil(float(n_val_total) / float(max(1, stride))))
    worst_case_wf_rows = max(1, len(X_train) + eff_val_fit_rows)
    eff_wf_jobs = _compute_ram_budgeted_wf_jobs(
        req_jobs,
        worst_case_wf_rows,
        n_feat_wf,
        len(start_indices),
        has_inner_threads=has_inner_threads,
    )
    inner_threads = max(1, cpu_cnt // eff_wf_jobs) if (has_inner_threads and eff_wf_jobs > 1) else None

    step_fn = partial(
        _run_walk_forward_step,
        estimator=estimator,
        X_train=X_train,
        y_train=y_train,
        y_train_s=y_train_s,
        train_era_arr=train_era_arr,
        X_validation=X_validation,
        y_val_s=y_val_s,
        val_era_arr=val_era_arr,
        unique_val_eras=unique_val_eras,
        step=step,
        horizon=horizon,
        buf=buf,
        stride=stride,
        mode=mode,
        train_era_span=train_era_span,
        balance_era_density=balance_era_density,
        median_train_era_rows=median_train_era_rows,
        rng=rng,
        rng_lock=rng_lock,
        enforce_time_budget=enforce_time_budget,
        wf_start_t=wf_start_t,
        inner_threads=inner_threads,
        val_loader=val_loader,
    )
    try:
        if eff_wf_jobs > 1:
            n_feat = max(1, int(n_feat_wf))
            per_worker_gb = max(
                1.0,
                float(
                    estimate_chunk_memory_floor_gb(
                        n_rows=worst_case_wf_rows,
                        n_features=n_feat,
                        input_dtype_bytes=1,
                        work_dtype_bytes=4,
                        copy_multiplier=2.0,
                        overhead_gb=1.5,
                    )["projected_peak_gb"]
                ),
            )
            pending = deque(start_indices)
            in_flight = set()
            done_cnt = 0
            total_steps = len(start_indices)
            with ThreadPoolExecutor(max_workers=eff_wf_jobs) as pool:
                try:
                    while pending or in_flight:
                        avail_gb = _get_available_ram_gb()
                        if avail_gb is not None:
                            if avail_gb < max(3.5, per_worker_gb * 1.10):
                                allowed_workers = 1
                                if not in_flight:
                                    gc.collect()
                            else:
                                allowed_workers = min(eff_wf_jobs, max(1, int((avail_gb * 0.65) // per_worker_gb) + len(in_flight)))
                        else:
                            allowed_workers = eff_wf_jobs
                        while pending and len(in_flight) < allowed_workers:
                            in_flight.add(pool.submit(step_fn, pending.popleft()))
                        if in_flight:
                            done, in_flight = wait(in_flight, return_when=FIRST_COMPLETED)
                            for fut in done:
                                val_chunk_mask, out_preds = fut.result()
                                wf_preds[val_chunk_mask] = out_preds
                                done_cnt += 1
                            ram_now = _get_available_ram_gb()
                            ram_tag = f" | avail_ram={ram_now:.1f}GB" if ram_now is not None else ""
                            print(f"  [WF {done_cnt}/{total_steps} | elapsed={time.perf_counter() - wf_start_t:.1f}s | workers={allowed_workers}{ram_tag}]")
                except BaseException:
                    for fut in in_flight:
                        fut.cancel()
                    raise
        else:
            for start_idx in start_indices:
                val_chunk_mask, out_preds = step_fn(start_idx)
                wf_preds[val_chunk_mask] = out_preds
                gc.collect()
    finally:
        if _bu_mod is not None and hasattr(_bu_mod, "set_extraction_cache_suspended"):
            _bu_mod.set_extraction_cache_suspended(_prev_ext_suspended)
        if _lgb_mod is not None and hasattr(_lgb_mod, "set_lgb_dataset_cache_suspended"):
            _lgb_mod.set_lgb_dataset_cache_suspended(_prev_lgb_suspended)
        gc.collect()
    return wf_preds


def export_diagnostics_predictions(
    validation_df: pd.DataFrame,
    preds: Any,
    output_path: Any,
    era_col: str = "era",
) -> Path:
    """Rank-normalize predictions per era to `(0, 1)` and write `validation_predictions.parquet` for Numerai Diagnostics (MMC & FNC)."""
    pred_arr = np.asarray(preds, dtype=np.float64).ravel()
    if len(pred_arr) != len(validation_df):
        raise ValueError(f"preds length ({len(pred_arr)}) must match validation_df rows ({len(validation_df)}).")

    pred_series = pd.Series(pred_arr, index=validation_df.index)
    if era_col in validation_df.columns:
        ranked_preds = pred_series.groupby(validation_df[era_col], sort=False).rank(pct=True).astype(np.float32)
    else:
        ranked_preds = pred_series.rank(pct=True).astype(np.float32)

    out_cols: Dict[str, Any] = {}
    if "id" in validation_df.columns:
        out_cols["id"] = validation_df["id"].to_numpy()
    else:
        if "numerai_ticker" in validation_df.columns:
            out_cols["numerai_ticker"] = validation_df["numerai_ticker"].to_numpy()
        if "date" in validation_df.columns:
            out_cols["date"] = validation_df["date"].to_numpy()
        if era_col in validation_df.columns and "date" not in out_cols:
            out_cols[era_col] = validation_df[era_col].to_numpy()

    out_cols["prediction"] = ranked_preds.to_numpy(dtype=np.float32)
    diag_df = pd.DataFrame(out_cols, index=validation_df.index)
    if "id" in diag_df.columns:
        diag_df = diag_df.reset_index(drop=True)

    target_path = Path(output_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    diag_df.to_parquet(target_path, index=False)
    return target_path


_CV_FOLD_METRIC_LOG: List[Dict[str, Any]] = []
_CV_METRIC_LOG_LOCK = threading.Lock()

ERROR_BIN_LABELS: Tuple[str, ...] = (
    "Extreme Underforecast",
    "Underforecast",
    "Accurate",
    "Overforecast",
    "Extreme Overforecast",
)

_ERROR_BIN_CONFIG: Dict[str, Any] = {
    "mode": "pct",
    "pct_bins": (5.0, 10.0),
    "zero_tols": (0.01, 0.10),
    "abs_bins": (0.125, 0.375),
}


def infer_target_horizon_eras(target_col: str) -> int:
    """Infer target settlement horizon in weekly eras from a Numerai Unity v6.0 target name (`target` / `*_60` -> 12, `*_4` -> 1, `*_20` / other -> 4)."""
    name = str(target_col or "target").strip().lower()
    if name == "target" or name.endswith("_60"):
        return 12
    if name.endswith("_4"):
        return 1
    return 4


VALID_DOWNSAMPLE_MODES = (None, "recent", "earliest", "uniform")
VALID_VAL_DOWNSAMPLE_MODES = VALID_DOWNSAMPLE_MODES + ("same",)
VALID_SCORE_VERSIONS = ("v0_default", "v1_skepta", "v2_skepta_mmc", "v2_staking")
CANONICAL_BASELINES: Tuple[str, ...] = (
    "best_bin_lookup",
    "autocorr_flip",
    "local_ticker_target",
    "global_ticker_target",
    "single_best_feature",
    "ridge",
    "kalman_filter",
    "random_shuffle",
)
BASELINE_DISPLAY_NAMES: Dict[str, str] = {
    "best_bin_lookup": "BestBinLookup",
    "autocorr_flip": "AutoCorrFlip",
    "local_ticker_target": "LocalTickerTarget",
    "global_ticker_target": "GlobalTickerTarget",
    "single_best_feature": "SingleBestFeature",
    "ridge": "RidgeBaseline",
    "kalman_filter": "KalmanFilter",
    "random_shuffle": "RandomShuffle",
}
_BASELINE_ALIASES: Dict[str, Tuple[str, ...]] = {
    "best_bin_lookup": ("best_bin_lookup",),
    "best-bin-lookup": ("best_bin_lookup",),
    "bestbinlookup": ("best_bin_lookup",),
    "autocorr_flip": ("autocorr_flip",),
    "autocorr-flip": ("autocorr_flip",),
    "autocorrflip": ("autocorr_flip",),
    "local_ticker_target": ("local_ticker_target",),
    "local-ticker-target": ("local_ticker_target",),
    "localtickertarget": ("local_ticker_target",),
    "global_ticker_target": ("global_ticker_target",),
    "global-ticker-target": ("global_ticker_target",),
    "globaltickertarget": ("global_ticker_target",),
    "single_best_feature": ("single_best_feature",),
    "single-best-feature": ("single_best_feature",),
    "singlebestfeature": ("single_best_feature",),
    "ridge": ("ridge",),
    "ridge_baseline": ("ridge",),
    "ridgebaseline": ("ridge",),
    "kalman": ("kalman_filter",),
    "kalman_filter": ("kalman_filter",),
    "kalman-filter": ("kalman_filter",),
    "kalmanfilter": ("kalman_filter",),
    "random_shuffle": ("random_shuffle",),
    "random-shuffle": ("random_shuffle",),
    "randomshuffle": ("random_shuffle",),
    "all": CANONICAL_BASELINES,
}


def normalize_baseline_mode(baseline_mode: Any) -> Optional[Tuple[str, ...]]:
    """Normalize `baseline_mode` into a deduplicated tuple of canonical names."""
    if baseline_mode is None:
        return None
    if isinstance(baseline_mode, str):
        raw_tokens = [tok.strip().lower() for tok in baseline_mode.replace("|", ",").split(",") if tok.strip()]
    elif isinstance(baseline_mode, (list, tuple, set)):
        raw_tokens = []
        for item in baseline_mode:
            for tok in str(item).replace("|", ",").split(","):
                if tok.strip():
                    raw_tokens.append(tok.strip().lower())
    else:
        raise ValueError(
            f"baseline_mode must be a baseline name, comma-separated string, or list/tuple of {list(CANONICAL_BASELINES)} (or 'all')."
        )
    if not raw_tokens:
        raise ValueError(
            f"baseline_mode cannot be empty; choose from {list(CANONICAL_BASELINES)} or 'all'."
        )
    resolved: List[str] = []
    for tok in raw_tokens:
        if tok not in _BASELINE_ALIASES:
            raise ValueError(
                f"Unknown baseline {tok!r}; choose from {list(CANONICAL_BASELINES)} or 'all' "
                "(as a string, comma-separated string, or list)."
            )
        for canon in _BASELINE_ALIASES[tok]:
            if canon not in resolved:
                resolved.append(canon)
    return tuple(resolved)


def _validate_experiment_knobs(
    *,
    search_mode: str,
    score_version: str,
    cv_strategy: str,
    eval_mode: str,
    walk_forward_window: str,
    era_weighting: Optional[str],
    baseline_mode: Optional[Any],
    downsample_mode: Optional[str],
    downsample_frac: float,
    val_downsample_mode: Optional[str],
    val_downsample_frac: Optional[float],
    cv_split: float,
) -> Dict[str, Any]:
    """Validate and normalize categorical/numeric experiment configuration knobs."""
    clean_search = str(search_mode).strip().lower()
    clean_score_version = str(score_version or "v0_default").strip().lower()
    clean_cv = str(cv_strategy).strip().lower()
    clean_eval = str(eval_mode).strip().lower()
    clean_wf_win = str(walk_forward_window).strip().lower()
    clean_weight = str(era_weighting).strip().lower() if era_weighting is not None else None
    resolved_baselines = normalize_baseline_mode(baseline_mode)
    if resolved_baselines is None:
        clean_baseline: Any = None
    elif resolved_baselines == CANONICAL_BASELINES and isinstance(baseline_mode, str) and baseline_mode.strip().lower() == "all":
        clean_baseline = "all"
    elif len(resolved_baselines) == 1 and isinstance(baseline_mode, str):
        clean_baseline = resolved_baselines[0]
    else:
        clean_baseline = list(resolved_baselines)
    clean_downsample_mode = None if downsample_mode in (None, False, "None", "none", "null", "") else str(downsample_mode).strip().lower()
    clean_val_downsample_mode = None if val_downsample_mode in (None, False, "None", "none", "null", "") else str(val_downsample_mode).strip().lower()
    cv_split_val = float(cv_split)
    downsample_frac_val = float(downsample_frac)
    val_downsample_frac_raw = None if val_downsample_frac is None else float(val_downsample_frac)

    if clean_search not in ("grid", "bayes"):
        raise ValueError("search_mode must be 'grid' or 'bayes'")
    if clean_score_version not in VALID_SCORE_VERSIONS:
        raise ValueError(f"score_version must be one of {VALID_SCORE_VERSIONS}, got {score_version!r}")
    if clean_cv not in ("timeseries", "purged_kfold", "cpcv"):
        raise ValueError("cv_strategy must be 'timeseries', 'purged_kfold', or 'cpcv' (unpurged/non-temporal CV strategies rejected to prevent leakage)")
    if not (0.0 < cv_split_val < 1.0):
        raise ValueError(f"cv_split must be strictly in (0.0, 1.0), got {cv_split!r}")
    if clean_downsample_mode not in VALID_DOWNSAMPLE_MODES:
        raise ValueError(f"downsample_mode must be a whole-era mode in {VALID_DOWNSAMPLE_MODES}, got {downsample_mode!r}")
    if not (0.0 < downsample_frac_val <= 1.0):
        raise ValueError(f"downsample_frac must be in (0.0, 1.0], got {downsample_frac!r}")
    if clean_val_downsample_mode not in VALID_VAL_DOWNSAMPLE_MODES:
        raise ValueError(f"val_downsample_mode must be a whole-era mode in {VALID_VAL_DOWNSAMPLE_MODES}, got {val_downsample_mode!r}")
    if val_downsample_frac_raw is not None and not (0.0 < val_downsample_frac_raw <= 1.0):
        raise ValueError(f"val_downsample_frac must be in (0.0, 1.0], got {val_downsample_frac!r}")
    if clean_val_downsample_mode is None:
        resolved_val_downsample_mode = None
        resolved_val_downsample_frac = 1.0 if val_downsample_frac_raw is None else val_downsample_frac_raw
    else:
        resolved_val_downsample_mode = clean_downsample_mode if clean_val_downsample_mode == "same" else clean_val_downsample_mode
        resolved_val_downsample_frac = downsample_frac_val if val_downsample_frac_raw is None else val_downsample_frac_raw
    if clean_eval not in ("static", "walk_forward", "both"):
        raise ValueError("eval_mode must be 'static', 'walk_forward', or 'both'")
    if clean_wf_win not in ("expanding", "sliding"):
        raise ValueError("walk_forward_window must be 'expanding' or 'sliding'")
    if clean_weight not in (None, "equal_era", "recency_linear", "recency_exp", "uniqueness", "uniqueness_decay"):
        raise ValueError("era_weighting must be None, 'equal_era', 'recency_linear', 'recency_exp', 'uniqueness', or 'uniqueness_decay'")

    return {
        "clean_search": clean_search,
        "clean_score_version": clean_score_version,
        "clean_cv": clean_cv,
        "clean_eval": clean_eval,
        "clean_wf_win": clean_wf_win,
        "clean_weight": clean_weight,
        "resolved_baselines": resolved_baselines,
        "clean_baseline": clean_baseline,
        "clean_downsample_mode": clean_downsample_mode,
        "downsample_frac_val": downsample_frac_val,
        "resolved_val_downsample_mode": resolved_val_downsample_mode,
        "resolved_val_downsample_frac": resolved_val_downsample_frac,
        "cv_split_val": cv_split_val,
    }


def _resolve_era_stride_and_horizon(
    target_col: str,
    target_horizon_eras: Optional[int],
    era_stride: Union[str, int, None],
) -> Tuple[int, int, bool, int]:
    """Infer target horizon, era stride, auto-stride flag, and embargo length."""
    horizon = int(target_horizon_eras) if target_horizon_eras is not None else infer_target_horizon_eras(target_col)
    if era_stride is None or (isinstance(era_stride, str) and era_stride.strip().lower() in ("auto", "none", "")):
        resolved_era_stride = max(1, int(horizon))
        era_stride_auto = True
    else:
        if isinstance(era_stride, bool):
            raise ValueError(f"era_stride must be 'auto' or an integer >= 1, got {era_stride!r}")
        try:
            resolved_era_stride = int(era_stride)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"era_stride must be 'auto' or an integer >= 1, got {era_stride!r}") from exc
        if resolved_era_stride < 1:
            raise ValueError(f"era_stride must be >= 1, got {era_stride!r}")
        era_stride_auto = False
    embargo = max(1, int(np.ceil(horizon / resolved_era_stride)))
    return horizon, resolved_era_stride, era_stride_auto, embargo


def build_experiment_setup(
    *,
    target_col: str = "target",
    feature_set: str = "small",
    era_stride: Union[str, int, None] = "auto",
    model_tag: str = "baselines",
    baseline_mode: Optional[Any] = None,
    search_mode: str = "bayes",
    score_version: str = "v0_default",
    eval_mode: str = "both",
    n_splits: int = 1,
    cv_split: float = 0.8,
    downsample_mode: Optional[str] = None,
    downsample_frac: float = 1.0,
    val_downsample_mode: Optional[str] = None,
    val_downsample_frac: Optional[float] = None,
    n_iter: int = 37,
    n_jobs: int = -1,
    save_results: bool = True,
    save_plots: bool = False,
    workspace_root: Any = ".",
    data_version: str = "v6.0",
    era_tag: Optional[str] = None,
    era_col: str = "era",
    ticker_col: str = "numerai_ticker",
    ticker_timeseries_features: Optional[str] = None,
    ticker_rolling_windows: Tuple[int, ...] = (4, 12),
    ticker_lag_steps: Optional[Tuple[int, ...]] = None,
    data_folder: str = "data_folder",
    kaggle_dataset: str = "svendaj/numerai-data-v6-0-unity",
    cv_strategy: str = "timeseries",
    target_horizon_eras: Optional[int] = None,
    walk_forward_step_eras: int = 52,
    walk_forward_window: str = "expanding",
    era_weighting: Optional[str] = None,
    recency_decay: float = 0.005,
    random_state: int = 42,
    verbose: int = 3,
    error_score: float = 0.0,
    export_diagnostics: bool = False,
    error_bin_mode: str = "pct",
    error_pct_bins: Tuple[float, float] = (5.0, 10.0),
    error_zero_tols: Tuple[float, float] = (0.01, 0.10),
    error_abs_bins: Tuple[float, float] = (0.125, 0.375),
    extraction_cache_enabled: bool = True,
    extraction_cache_max_entries: int = 4,
    memory_guard_enabled: bool = True,
    memory_guard_min_free_gb: float = 3.0,
    time_guard_enabled: bool = True,
    max_candidate_seconds: float = 1800.0,
    force_reload_data_cache: bool = False,
    use_wandb: bool = False,
    wandb_project: str = "numerai-baselines",
    lgbm_n_jobs: int = -1,
    lgbm_verbosity: int = -1,
) -> Dict[str, Any]:
    """Validate experiment knobs, auto-infer horizon/embargo, configure binning & caches, and return full Setup namespace."""
    knobs = _validate_experiment_knobs(
        search_mode=search_mode,
        score_version=score_version,
        cv_strategy=cv_strategy,
        eval_mode=eval_mode,
        walk_forward_window=walk_forward_window,
        era_weighting=era_weighting,
        baseline_mode=baseline_mode,
        downsample_mode=downsample_mode,
        downsample_frac=downsample_frac,
        val_downsample_mode=val_downsample_mode,
        val_downsample_frac=val_downsample_frac,
        cv_split=cv_split,
    )
    horizon, resolved_era_stride, era_stride_auto, embargo = _resolve_era_stride_and_horizon(
        target_col, target_horizon_eras, era_stride
    )
    resolved_era_tag = era_tag if era_tag is not None else f"all_eras_stride{resolved_era_stride}"
    experiment_name = f"numerai_{data_version}_{resolved_era_tag}_{model_tag}"
    workspace_path = Path(workspace_root)
    results_dir = workspace_path / f"results_{experiment_name}_{target_col}_{knobs['clean_search']}"
    results_root = workspace_path / "results"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    configure_error_binning(mode=error_bin_mode, pct_bins=error_pct_bins, zero_tols=error_zero_tols, abs_bins=error_abs_bins)
    try:
        baseline_mod = importlib.import_module("baseline_utils")
        baseline_mod.configure_extraction_cache(enabled=extraction_cache_enabled, max_entries=extraction_cache_max_entries)
    except ImportError:
        pass
    configure_memory_guard(enabled=bool(memory_guard_enabled), min_free_gb=float(memory_guard_min_free_gb))
    configure_time_guard(enabled=bool(time_guard_enabled), max_candidate_seconds=float(max_candidate_seconds))

    validation_param_space = {
        "validation_mode": [knobs["clean_cv"]],
        "eval_mode": [knobs["clean_eval"]],
        "group_column": [era_col],
        "target_column": [target_col],
        "target_horizon_eras": [horizon],
        "era_stride": [resolved_era_stride],
        "embargo_eras": [embargo],
        "cv_split": [knobs["cv_split_val"]],
        "downsample_mode": [knobs["clean_downsample_mode"]],
        "downsample_frac": [knobs["downsample_frac_val"]],
        "val_downsample_mode": [knobs["resolved_val_downsample_mode"]],
        "val_downsample_frac": [knobs["resolved_val_downsample_frac"]],
    }
    mode_str = f"baseline_mode={knobs['clean_baseline']}" if knobs["clean_baseline"] is not None else f"model={model_tag}"
    ds_parts = []
    if knobs["clean_downsample_mode"] is not None and knobs["downsample_frac_val"] < 1.0:
        ds_parts.append(f"train={knobs['clean_downsample_mode']}@{knobs['downsample_frac_val']:.2f}")
    if knobs["resolved_val_downsample_mode"] is not None and knobs["resolved_val_downsample_frac"] < 1.0:
        ds_parts.append(f"val={knobs['resolved_val_downsample_mode']}@{knobs['resolved_val_downsample_frac']:.2f}")
    ds_str = f" | downsample({', '.join(ds_parts)})" if ds_parts else ""
    stride_str = f"era_stride={resolved_era_stride} (auto-matched to horizon={horizon})" if era_stride_auto else f"era_stride={resolved_era_stride}"
    print(
        f"Experiment: {experiment_name} | {mode_str} | search_mode={knobs['clean_search']} | "
        f"cv_strategy={knobs['clean_cv']} (cv_split={knobs['cv_split_val']}) | ERA_COL={era_col} | TARGET_COL={target_col} | "
        f"{stride_str} | horizon={horizon} | embargo={embargo}{ds_str}"
    )
    if resolved_era_stride < horizon:
        print(
            f"[Overlap Notice] TARGET_COL='{target_col}' has horizon={horizon} eras while "
            f"era_stride={resolved_era_stride} (~{horizon / resolved_era_stride:.1f}x label overlap). "
            f"Consider era_stride={horizon} or era_weighting='uniqueness'."
        )

    cfg: Dict[str, Any] = {
        "data_version": data_version,
        "era_tag": resolved_era_tag,
        "model_tag": model_tag,
        "experiment_name": experiment_name,
        "ERA_COL": era_col,
        "TICKER_COL": ticker_col,
        "TARGET_COL": target_col,
        "feature_set": feature_set,
        "era_stride": resolved_era_stride,
        "ticker_timeseries_features": ticker_timeseries_features,
        "ticker_rolling_windows": ticker_rolling_windows,
        "ticker_lag_steps": ticker_lag_steps,
        "data_folder": data_folder,
        "kaggle_dataset": kaggle_dataset,
        "search_mode": knobs["clean_search"],
        "score_version": knobs["clean_score_version"],
        "cv_strategy": knobs["clean_cv"],
        "n_splits": int(n_splits),
        "cv_split": knobs["cv_split_val"],
        "downsample_mode": knobs["clean_downsample_mode"],
        "downsample_frac": knobs["downsample_frac_val"],
        "val_downsample_mode": knobs["resolved_val_downsample_mode"],
        "val_downsample_frac": knobs["resolved_val_downsample_frac"],
        "target_horizon_eras": horizon,
        "embargo_eras": embargo,
        "eval_mode": knobs["clean_eval"],
        "walk_forward_step_eras": int(walk_forward_step_eras),
        "walk_forward_window": knobs["clean_wf_win"],
        "era_weighting": knobs["clean_weight"],
        "recency_decay": float(recency_decay),
        "random_state": int(random_state),
        "n_iter": int(n_iter),
        "verbose": int(verbose),
        "error_score": float(error_score),
        "n_jobs": int(n_jobs),
        "save_results": bool(save_results),
        "save_plots": bool(save_plots),
        "export_diagnostics": bool(export_diagnostics),
        "error_bin_mode": str(error_bin_mode).strip().lower(),
        "error_pct_bins": error_pct_bins,
        "error_zero_tols": error_zero_tols,
        "error_abs_bins": error_abs_bins,
        "extraction_cache_enabled": bool(extraction_cache_enabled),
        "extraction_cache_max_entries": int(extraction_cache_max_entries),
        "memory_guard_enabled": bool(memory_guard_enabled),
        "memory_guard_min_free_gb": float(memory_guard_min_free_gb),
        "time_guard_enabled": bool(time_guard_enabled),
        "max_candidate_seconds": float(max_candidate_seconds),
        "force_reload_data_cache": bool(force_reload_data_cache),
        "use_wandb": bool(use_wandb),
        "wandb_project": wandb_project,
        "lgbm_n_jobs": int(lgbm_n_jobs),
        "lgbm_verbosity": int(lgbm_verbosity),
        "workspace_root": workspace_path,
        "results_root": results_root,
        "results_dir": results_dir,
        "timestamp": timestamp,
        "VALIDATION_PARAM_SPACE": validation_param_space,
    }
    if knobs["clean_baseline"] is not None:
        cfg["baseline_mode"] = knobs["clean_baseline"]
        cfg["selected_baselines"] = list(knobs["resolved_baselines"]) if knobs["resolved_baselines"] is not None else []
    return cfg


def configure_error_binning(
    mode: str = "pct",
    pct_bins: Tuple[float, float] = (5.0, 10.0),
    zero_tols: Tuple[float, float] = (0.01, 0.10),
    abs_bins: Tuple[float, float] = (0.125, 0.375),
) -> Dict[str, Any]:
    """Set module-wide error-binning parameters used by `candidate_score` and waterfall analysis."""
    clean_mode = str(mode or "pct").strip().lower()
    if clean_mode not in ("pct", "abs"):
        raise ValueError("error_bin_mode must be 'pct' or 'abs'.")
    p_acc, p_ext = sorted((abs(float(pct_bins[0])), abs(float(pct_bins[1]))))
    z_acc, z_ext = sorted((abs(float(zero_tols[0])), abs(float(zero_tols[1]))))
    a_acc, a_ext = sorted((abs(float(abs_bins[0])), abs(float(abs_bins[1]))))
    _ERROR_BIN_CONFIG["mode"] = clean_mode
    _ERROR_BIN_CONFIG["pct_bins"] = (p_acc, p_ext)
    _ERROR_BIN_CONFIG["zero_tols"] = (z_acc, z_ext)
    _ERROR_BIN_CONFIG["abs_bins"] = (a_acc, a_ext)
    return dict(_ERROR_BIN_CONFIG)


def classify_error_bins(
    y_true: Any,
    y_pred: Any,
    *,
    mode: Optional[str] = None,
    pct_bins: Optional[Tuple[float, float]] = None,
    zero_tols: Optional[Tuple[float, float]] = None,
    abs_bins: Optional[Tuple[float, float]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized classification of every data point into 5 error bins (`0..4` `int8`).

    Sign convention: `residual = y_pred - y_true` (negative = Underforecast, positive = Overforecast).
    Returns `(bin_codes_int8, residual_float32, finite_mask_bool)` where invalid rows receive code `-1`.
    """
    targets = np.asarray(y_true, dtype=np.float32).ravel()
    preds = np.asarray(y_pred, dtype=np.float32).ravel()
    if len(targets) != len(preds):
        raise ValueError(f"Length mismatch: y_true={len(targets)}, y_pred={len(preds)}.")

    cfg_mode = str(mode if mode is not None else _ERROR_BIN_CONFIG["mode"]).strip().lower()
    p_acc, p_ext = pct_bins if pct_bins is not None else _ERROR_BIN_CONFIG["pct_bins"]
    z_acc, z_ext = zero_tols if zero_tols is not None else _ERROR_BIN_CONFIG["zero_tols"]
    a_acc, a_ext = abs_bins if abs_bins is not None else _ERROR_BIN_CONFIG["abs_bins"]

    finite_mask = np.isfinite(targets) & np.isfinite(preds)
    residual = np.where(finite_mask, preds - targets, np.float32(0.0)).astype(np.float32, copy=False)
    codes = np.full(len(targets), -1, dtype=np.int8)

    if not np.any(finite_mask):
        return codes, residual, finite_mask

    if cfg_mode == "abs":
        r = residual[finite_mask]
        c = np.full(len(r), 2, dtype=np.int8)
        c[r <= -a_ext] = 0
        c[(r > -a_ext) & (r <= -a_acc)] = 1
        c[(r >= a_acc) & (r < a_ext)] = 3
        c[r >= a_ext] = 4
        codes[finite_mask] = c
        return codes, residual, finite_mask

    # Default 'pct' mode (matching legacy/blind_attempt.ipynb with consistent `pred - target` sign)
    t_f = targets[finite_mask]
    p_f = preds[finite_mask]
    r_f = residual[finite_mask]
    c = np.full(len(r_f), 2, dtype=np.int8)

    zero_mask = np.abs(t_f) <= 1e-12
    nonzero_mask = ~zero_mask

    if np.any(nonzero_mask):
        pct_err = (r_f[nonzero_mask] / t_f[nonzero_mask]) * np.float32(100.0)
        cnz = np.full(len(pct_err), 2, dtype=np.int8)
        cnz[pct_err <= -p_ext] = 0
        cnz[(pct_err > -p_ext) & (pct_err <= -p_acc)] = 1
        cnz[(pct_err >= p_acc) & (pct_err < p_ext)] = 3
        cnz[pct_err >= p_ext] = 4
        c[nonzero_mask] = cnz

    if np.any(zero_mask):
        pz = p_f[zero_mask]
        cz = np.full(len(pz), 2, dtype=np.int8)
        cz[pz < -z_ext] = 0
        cz[(pz >= -z_ext) & (pz < -z_acc)] = 1
        cz[(pz > z_acc) & (pz <= z_ext)] = 3
        cz[pz > z_ext] = 4
        c[zero_mask] = cz

    codes[finite_mask] = c
    return codes, residual, finite_mask


def compute_error_bin_shares(
    y_true: Any,
    y_pred: Any,
    *,
    mode: Optional[str] = None,
    pct_bins: Optional[Tuple[float, float]] = None,
    zero_tols: Optional[Tuple[float, float]] = None,
    abs_bins: Optional[Tuple[float, float]] = None,
) -> Dict[str, float]:
    """Vectorized percentage share of each of the 5 error bins (`0..100` scale)."""
    codes, _, finite_mask = classify_error_bins(
        y_true, y_pred, mode=mode, pct_bins=pct_bins, zero_tols=zero_tols, abs_bins=abs_bins
    )
    valid_codes = codes[finite_mask]
    n_valid = len(valid_codes)
    if n_valid == 0:
        return {
            "extreme_underforecast_pct": 0.0,
            "underforecast_pct": 0.0,
            "accurate_pct": 0.0,
            "overforecast_pct": 0.0,
            "extreme_overforecast_pct": 0.0,
        }
    counts = np.bincount(valid_codes, minlength=5)
    pcts = counts.astype(np.float64) * (100.0 / float(n_valid))
    return {
        "extreme_underforecast_pct": float(pcts[0]),
        "underforecast_pct": float(pcts[1]),
        "accurate_pct": float(pcts[2]),
        "overforecast_pct": float(pcts[3]),
        "extreme_overforecast_pct": float(pcts[4]),
    }


def prepare_tuned_pipeline(pipeline: Any, best_params: Mapping[str, Any]) -> Any:
    """Clone `pipeline`, apply `best_params`, and clear `walk_forward_step_eras` so full-train refit stays RAM-lean."""
    tuned = clone(pipeline)
    if best_params:
        tuned.set_params(**dict(best_params))
    tuned_params = tuned.get_params(deep=True)
    if "estimator__walk_forward_step_eras" in tuned_params:
        tuned.set_params(estimator__walk_forward_step_eras=None)
    elif "walk_forward_step_eras" in tuned_params:
        tuned.set_params(walk_forward_step_eras=None)
    return tuned


def reset_cv_metric_log() -> None:
    """Clear the per-fold CV metric buffer before starting a new `GridSearchCV` / `BayesSearchCV` run."""
    with _CV_METRIC_LOG_LOCK:
        _CV_FOLD_METRIC_LOG.clear()
    with _ABORTED_CANDIDATE_LOCK:
        _ABORTED_CANDIDATE_KEYS.clear()
    set_active_fold_start(None)
    _TIME_GUARD_CONFIG["cv_active"] = True


def compute_versioned_candidate_score(
    era_corrs: Union[pd.Series, np.ndarray, Sequence[float]],
    era_mmcs: Optional[Union[pd.Series, np.ndarray, Sequence[float]]] = None,
    score_version: str = "v0_default",
) -> Tuple[float, str, bool]:
    """Compute a versioned CV selection score from per-era CORR and optional per-era MMC.

    Versions:
    - `v0_default`: `mean(era_corrs)` (legacy behavior)
    - `v1_skepta`: `mean(era_corrs) - 0.5 * std(era_corrs)` (rewards mean + stability)
    - `v2_skepta_mmc`: `mean(era_corrs) + 2.0 * mean(era_mmcs) - 0.5 * std(era_corrs)`
      Only used when real `era_mmcs` is available; if MMC is missing, falls back to `v1_skepta`
      and sets `mmc_missing_fallback=True`.

    Returns `(score_value, effective_score_version, mmc_missing_fallback)`.
    """
    req_version = str(score_version or "v0_default").strip().lower()
    if req_version not in VALID_SCORE_VERSIONS:
        raise ValueError(f"Unsupported score_version {score_version!r}; expected one of {VALID_SCORE_VERSIONS}.")

    corr_s = pd.Series(era_corrs, dtype=np.float64).dropna()
    if len(corr_s) == 0:
        eff_ver = "v1_skepta" if req_version == "v2_skepta_mmc" and era_mmcs is None else req_version
        return 0.0, eff_ver, bool(req_version == "v2_skepta_mmc" and era_mmcs is None)

    mean_corr = float(corr_s.mean())
    if not np.isfinite(mean_corr):
        mean_corr = 0.0
    std_corr = float(corr_s.std(ddof=1)) if len(corr_s) >= 2 else 0.0
    if not np.isfinite(std_corr):
        std_corr = 0.0

    if req_version == "v0_default":
        return mean_corr, "v0_default", False

    if req_version == "v1_skepta":
        return float(mean_corr - 0.5 * std_corr), "v1_skepta", False

    if req_version == "v2_staking":
        cum = corr_s.cumsum()
        corr_dd = float((cum.cummax() - cum).max()) if len(cum) > 0 else 0.0
        sharpe_val = (mean_corr / std_corr) if std_corr > 1e-12 else (mean_corr * 10.0)
        return float(sharpe_val - 0.5 * corr_dd), "v2_staking", False

    # v2_skepta_mmc
    mmc_s = pd.Series(era_mmcs, dtype=np.float64).dropna() if era_mmcs is not None else pd.Series(dtype=np.float64)
    if len(mmc_s) == 0:
        print("  [Score Warning] score_version='v2_skepta_mmc' requested but MMC is missing; falling back to 'v1_skepta'.")
        return float(mean_corr - 0.5 * std_corr), "v1_skepta", True

    mean_mmc = float(mmc_s.mean())
    if not np.isfinite(mean_mmc):
        print("  [Score Warning] score_version='v2_skepta_mmc' requested but MMC is non-finite; falling back to 'v1_skepta'.")
        return float(mean_corr - 0.5 * std_corr), "v1_skepta", True

    return float(mean_corr + 2.0 * mean_mmc - 0.5 * std_corr), "v2_skepta_mmc", False


def candidate_score(
    estimator: Any,
    X: pd.DataFrame,
    y: Any,
    *,
    score_version: str = "v0_default",
    era_mmcs: Optional[pd.Series] = None,
) -> float:
    """Versioned per-era scorer for `GridSearchCV` / `BayesSearchCV`, logging extended fold metrics for `build_quick_results_df`.

    Defaults to `score_version='v0_default'` (`mean(era_corrs)`) for backwards compatibility.
    Supports `'v1_skepta'` (`mean_corr - 0.5 * std_corr`) and `'v2_skepta_mmc'`
    (`mean_corr + 2 * mean_mmc - 0.5 * std_corr`, falling back to `'v1_skepta'` when MMC is missing).
    """
    targets = np.asarray(y, dtype=np.float64).ravel()
    eras = X["era"].to_numpy() if isinstance(X, pd.DataFrame) and "era" in X.columns else None

    inner_est = (
        estimator.named_steps["estimator"]
        if hasattr(estimator, "named_steps") and "estimator" in estimator.named_steps
        else estimator
    )
    wf_step = getattr(inner_est, "walk_forward_step_eras", None)
    wf_train_X = getattr(inner_est, "_wf_train_X_", None)
    wf_train_y = getattr(inner_est, "_wf_train_y_", None)
    wf_train_eras = getattr(inner_est, "_wf_train_eras_", None)

    if (
        wf_step not in (None, False, "None", "none", "null", "", 0)
        and int(wf_step) > 0
        and wf_train_X is not None
        and wf_train_y is not None
        and wf_train_eras is not None
        and eras is not None
    ):
        try:
            preds = np.asarray(
                walk_forward_predict(
                    estimator,
                    wf_train_X,
                    pd.Series(wf_train_y),
                    pd.Series(wf_train_eras),
                    X,
                    pd.Series(targets),
                    pd.Series(eras),
                    step_eras=int(wf_step),
                    window_mode=str(getattr(inner_est, "walk_forward_window", "expanding") or "expanding"),
                    target_horizon_eras=int(getattr(inner_est, "target_horizon_eras", 4) or 4),
                    era_stride=int(getattr(inner_est, "era_stride", 1) or 1),
                    enforce_time_budget=True,
                ),
                dtype=np.float64,
            ).ravel()
        except (TimeoutError, MemoryError) as exc:
            mark_candidate_aborted(candidate_param_key(inner_est))
            warnings.warn(
                f"[FAIL-SAFE ABORT | walk_forward_predict] {exc}",
                RuntimeWarning,
                stacklevel=2,
            )
            print(f"  [FAIL-SAFE ABORT | walk_forward_predict] Returning constant fallback so CV assigns -1.0: {exc}")
            preds = np.full(len(targets), 0.5, dtype=np.float64)
    else:
        try:
            preds = np.asarray(estimator.predict(X), dtype=np.float64).ravel()
        except (TimeoutError, MemoryError) as exc:
            mark_candidate_aborted(candidate_param_key(inner_est))
            warnings.warn(
                f"[FAIL-SAFE ABORT | candidate_score.predict] {exc}",
                RuntimeWarning,
                stacklevel=2,
            )
            print(f"  [FAIL-SAFE ABORT | candidate_score.predict] Returning constant fallback so CV assigns -1.0: {exc}")
            preds = np.full(len(targets), 0.5, dtype=np.float64)
    set_active_fold_start(None)
    era_corrs = compute_per_era_numerai_corr(targets, preds, eras=eras)
    spearman_era_corrs = compute_per_era_spearman_corr(targets, preds, eras=eras)

    fold_mmcs: Optional[pd.Series] = None
    if era_mmcs is not None and len(era_mmcs) > 0:
        fold_mmcs = pd.Series(era_mmcs, dtype=np.float64).reindex(era_corrs.index).dropna()
        if len(fold_mmcs) == 0:
            fold_mmcs = None

    era_corrs_arr = era_corrs.to_numpy(dtype=np.float64) if len(era_corrs) else np.empty(0, dtype=np.float64)
    all_zero_era_corrs = bool(len(era_corrs_arr) == 0 or float(np.max(np.abs(era_corrs_arr))) <= 1e-12)
    is_const_pred = bool(_is_constant_1d(preds) or all_zero_era_corrs)
    cold_start_fn = getattr(inner_est, "is_causal_cold_start_fold", None)
    is_cold_start_fold = bool(callable(cold_start_fn) and cold_start_fn(X, eras=eras))
    if is_const_pred and is_cold_start_fold:
        _, effective_version, mmc_fallback = compute_versioned_candidate_score(
            era_corrs,
            era_mmcs=fold_mmcs,
            score_version=score_version,
        )
        score_val = 0.0
        mean_corr = 0.0
        std_corr = 0.0
        spearman_mean = 0.0
        sharpe_val = 0.0
        pos_era_pct = 0.0
        era_consistency_pct = 0.0
    elif is_const_pred:
        _, effective_version, mmc_fallback = compute_versioned_candidate_score(
            era_corrs,
            era_mmcs=fold_mmcs,
            score_version=score_version,
        )
        score_val = -1.0
        mean_corr = 0.0
        std_corr = 0.0
        spearman_mean = 0.0
        sharpe_val = 0.0
        pos_era_pct = 0.0
        era_consistency_pct = 0.0
    else:
        score_val, effective_version, mmc_fallback = compute_versioned_candidate_score(
            era_corrs,
            era_mmcs=fold_mmcs,
            score_version=score_version,
        )
        mean_corr = float(era_corrs.mean()) if len(era_corrs) else 0.0
        mean_corr = mean_corr if np.isfinite(mean_corr) else 0.0
        std_corr = float(era_corrs.std(ddof=1)) if len(era_corrs) >= 2 else 0.0
        std_corr = std_corr if np.isfinite(std_corr) else 0.0
        spearman_mean = float(spearman_era_corrs.mean()) if len(spearman_era_corrs) else 0.0
        spearman_mean = spearman_mean if np.isfinite(spearman_mean) else 0.0
        sharpe_val = float(sharpe_ratio(era_corrs))
        pos_era_pct = float(np.mean(era_corrs.to_numpy(dtype=np.float64) > 0.0) * 100.0) if len(era_corrs) else 0.0
        era_consistency_pct = float(np.mean(era_corrs.to_numpy(dtype=np.float64) > 0.002) * 100.0) if len(era_corrs) else 0.0

    if len(targets):
        scale_errs = _compute_target_scaled_error_metrics(targets, preds)
        if scale_errs["prediction_scale_mismatch"]:
            mae_val = float(scale_errs["scaled_mae"])
            bias_val = float(scale_errs["scaled_bias"])
        else:
            mae_val = float(mean_absolute_error(targets, preds))
            bias_val = float(np.mean(targets - preds))
        in_unit_scale = (float(np.nanmin(preds)) >= -0.05) and (float(np.nanmax(preds)) <= 1.05) and (0.15 <= float(np.mean(preds)) <= 0.85)
        pred_center = 0.5 if in_unit_scale else float(np.nanmedian(preds))
        non_neutral = np.abs(targets - 0.5) > 1e-9
        dir_acc_pct = (
            float(np.mean(np.sign(targets[non_neutral] - 0.5) == np.sign(preds[non_neutral] - pred_center)) * 100.0)
            if np.any(non_neutral)
            else 50.0
        )
    else:
        mae_val = 0.0
        bias_val = 0.0
        dir_acc_pct = 0.0

    cumulative_corr = era_corrs.cumsum()
    if len(cumulative_corr):
        running_peak = pd.Series(
            np.maximum.accumulate(np.insert(cumulative_corr.to_numpy(), 0, 0.0))[1:],
            index=cumulative_corr.index,
        )
        corr_dd = float((running_peak - cumulative_corr).max())
    else:
        corr_dd = 0.0

    bin_shares = compute_error_bin_shares(targets, preds)

    _fold_metric_entry = {
        "score_version": effective_version,
        "requested_score_version": str(score_version or "v0_default").strip().lower(),
        "mmc_missing_fallback": bool(mmc_fallback),
        "is_constant_pred": bool(is_const_pred and not is_cold_start_fold),
        "is_cold_start_fold": bool(is_cold_start_fold),
        "score_value": float(score_val),
        "numerai_corr": mean_corr,
        "era_corr_std": std_corr,
        "positive_era_pct": pos_era_pct,
        "era_consistency_pct": era_consistency_pct,
        "directional_accuracy_pct": dir_acc_pct,
        "sharpe": sharpe_val,
        "spearman": spearman_mean,
        "mae": mae_val,
        "forecast_bias": bias_val,
        "corr_drawdown": corr_dd,
        "era_corrs": era_corrs,
        **bin_shares,
    }
    with _CV_METRIC_LOG_LOCK:
        _CV_FOLD_METRIC_LOG.append(_fold_metric_entry)

    fold_pnl = (
        simulate_stake_pnl(era_corrs)
        if len(era_corrs) > 0
        else {"end_capital": 1000.0, "total_return_pct": 0.0, "money_drawdown_pct": 0.0}
    )
    acc_pct = float(bin_shares.get("accurate_pct", np.nan))
    acc_tag = f", Acc {acc_pct:.1f}%" if np.isfinite(acc_pct) else ""
    if is_const_pred and is_cold_start_fold:
        const_tag = " [CAUSAL COLD-START FOLD -> 0.0000 (unpenalized)]"
    elif is_const_pred:
        const_tag = " [CONSTANT PRED PENALIZED -> -1.0000]"
    else:
        const_tag = ""
    print(
        f"  [Fold Score | {effective_version}] Score: {score_val:.4f}{const_tag} | "
        f"Science: CORR {mean_corr * 100.0:+.2f}% (std={std_corr:.4f}), Sharpe {sharpe_val:.2f}, "
        f"CORR DD {corr_dd:.4f}, MAE {mae_val:.4f} | "
        f"Business: £{fold_pnl['end_capital']:,.2f} ({fold_pnl['total_return_pct']:+.2f}%, "
        f"Dip {fold_pnl['money_drawdown_pct']:.2f}%), Pos Eras {pos_era_pct:.1f}%, "
        f"Dir Acc {dir_acc_pct:.1f}%{acc_tag}"
    )
    # Per-iteration / per-fold teardown: release heavy CV fold state on the scored trial clone and run GC
    for _attr in ("_wf_train_X_", "_wf_train_y_", "_wf_train_eras_"):
        if hasattr(inner_est, _attr):
            setattr(inner_est, _attr, None)
    del preds, targets
    gc.collect()
    return float(score_val)


def make_candidate_scorer(
    score_version: str = "v0_default",
    *,
    era_mmcs: Optional[pd.Series] = None,
) -> Any:
    """Create a picklable `GridSearchCV`/`BayesSearchCV` scorer bound to `score_version`."""
    clean_ver = str(score_version or "v0_default").strip().lower()
    if clean_ver not in VALID_SCORE_VERSIONS:
        raise ValueError(f"Unsupported score_version {score_version!r}; expected one of {VALID_SCORE_VERSIONS}.")
    if clean_ver == "v0_default" and era_mmcs is None:
        return candidate_score
    return partial(candidate_score, score_version=clean_ver, era_mmcs=era_mmcs)


@dataclass
class AsyncBayesSearchResult:
    """Result container returned by `run_async_bayes_cv`, API-compatible with `BayesSearchCV`."""

    best_params_: Dict[str, Any]
    best_score_: float
    best_index_: int
    cv_results_: Dict[str, Any]
    n_iter: int
    n_splits_: int
    scorer_: Any
    scoring: Any
    optimizer_results_: List[Any] = field(default_factory=list)
    best_estimator_: Optional[Any] = None


@dataclass
class _AsyncSubspaceState:
    """Mutable ask/tell tracking state for one conditional Bayesian search subspace."""

    param_names: List[str]
    optimizer: Optional[Any]
    budget: int
    dispatched: int = 0
    in_flight_by_cand: Dict[int, List[Any]] = field(default_factory=dict)
    last_opt_result: Optional[Any] = None


@dataclass
class _AsyncCandidateState:
    """Per-candidate fold completion buffer for asynchronous Bayesian CV."""

    candidate_idx: int
    subspace_idx: int
    x_vec: List[Any]
    params: Dict[str, Any]
    scores: np.ndarray
    fit_times: np.ndarray
    score_times: np.ndarray
    completed_splits: int = 0


def _to_native_param_scalar(value: Any) -> Any:
    """Convert NumPy scalar values returned by `skopt` into native Python scalars."""
    if isinstance(value, np.generic):
        return value.item()
    return value


def _slice_cv_rows(data: Any, indices: np.ndarray) -> Any:
    """Slice rows of a DataFrame, Series, ndarray, or sequence by integer row positions."""
    if data is None:
        return None
    if isinstance(data, pd.DataFrame):
        return data.take(indices, axis=0)
    if isinstance(data, pd.Series):
        return data.take(indices)
    if isinstance(data, np.ndarray):
        return data[indices]
    if hasattr(data, "take"):
        return data.take(indices, axis=0)
    return [data[int(i)] for i in indices]


def _normalize_subspace_dict(space_dict: Mapping[str, Any]) -> Dict[str, Any]:
    """Normalize a single parameter search-space dictionary into sorted skopt dimensions."""
    prepared = prepare_bayesian_space(space_dict)
    normalized: Dict[str, Any] = {}
    for key in sorted(prepared.keys()):
        val = prepared[key]
        if SkDimension is not None and isinstance(val, SkDimension):
            normalized[str(key)] = val
        elif SkCategorical is not None:
            normalized[str(key)] = SkCategorical([_encode_skopt_item(val)])
        else:
            normalized[str(key)] = val
    return normalized


def _normalize_async_bayes_spaces(
    search_spaces: Any,
    default_n_iter: int,
) -> List[Tuple[Dict[str, Any], int]]:
    """Normalize a single search space dict or conditional `(subspace, n_iter)` list."""
    base_iter = max(1, int(default_n_iter))
    if isinstance(search_spaces, Mapping):
        return [(_normalize_subspace_dict(search_spaces), base_iter)]
    if isinstance(search_spaces, (list, tuple)):
        specs: List[Tuple[Dict[str, Any], int]] = []
        for entry in search_spaces:
            if isinstance(entry, Mapping):
                specs.append((_normalize_subspace_dict(entry), base_iter))
            elif isinstance(entry, (list, tuple)) and len(entry) == 2 and isinstance(entry[0], Mapping):
                specs.append((_normalize_subspace_dict(entry[0]), max(1, int(entry[1]))))
            else:
                raise ValueError(
                    "Each entry of search_spaces must be a dict or a (subspace_dict, sub_n_iter) tuple."
                )
        if specs:
            return specs
    raise ValueError("search_spaces must be a non-empty dict or list of (subspace_dict, sub_n_iter) tuples.")


def _build_subspace_optimizer(
    subspace_dict: Mapping[str, Any],
    sub_n_iter: int,
    optimizer_kwargs: Optional[Mapping[str, Any]],
    random_state: int,
) -> Tuple[List[str], Optional[Any]]:
    """Construct a `skopt.Optimizer` for one normalized parameter subspace."""
    param_names = sorted(subspace_dict.keys())
    if not param_names:
        return [], None
    dimensions = [subspace_dict[name] for name in param_names]
    opt_kw: Dict[str, Any] = dict(optimizer_kwargs) if optimizer_kwargs is not None else {}
    opt_kw.setdefault("base_estimator", "ET")
    opt_kw.setdefault("acq_func", "EI")
    opt_kw.setdefault("random_state", int(random_state))
    if "n_initial_points" not in opt_kw:
        opt_kw["n_initial_points"] = min(4, max(1, int(sub_n_iter) // 3))
    else:
        opt_kw["n_initial_points"] = max(1, min(int(opt_kw["n_initial_points"]), max(1, int(sub_n_iter))))
    opt_kw["dimensions"] = dimensions
    opt = SkOptimizer(**opt_kw)
    for idx, name in enumerate(param_names):
        if opt.space.dimensions[idx].name is None:
            opt.space.dimensions[idx].name = name
    return param_names, opt


def _ask_next_async_point(
    opt: Optional[Any],
    in_flight_xs: Sequence[List[Any]],
    rng: np.random.Generator,
) -> List[Any]:
    """Propose the next candidate vector via `opt.ask()`, using Constant Liar for in-flight points."""
    if opt is None:
        return []
    if not in_flight_xs:
        return [_to_native_param_scalar(val) for val in opt.ask()]
    seed = int(rng.integers(0, np.iinfo(np.int32).max))
    opt_copy = opt.copy(random_state=seed)
    y_lie = float(np.mean(opt_copy.yi)) if opt_copy.yi else 0.0
    last_idx = len(in_flight_xs) - 1
    for idx, pending_x in enumerate(in_flight_xs):
        opt_copy.tell(list(pending_x), y_lie, fit=(idx == last_idx))
    return [_to_native_param_scalar(val) for val in opt_copy.ask()]


def _resolve_error_score_fallback(error_score: Any) -> float:
    """Resolve `error_score` into a float (or NaN) for failed folds and non-finite BO tells."""
    if isinstance(error_score, str) and error_score.strip().lower() == "nan":
        return float(np.nan)
    if isinstance(error_score, (int, float, np.number)):
        return float(error_score)
    return float(np.nan)


def _tell_async_optimizer_safely(
    opt: Optional[Any],
    x_vec: Sequence[Any],
    mean_score: float,
    error_score: Any,
) -> Optional[Any]:
    """Report a completed candidate's negated score to `skopt.Optimizer`, guarding non-finite values."""
    if opt is None:
        return None
    if np.isfinite(mean_score):
        tell_score = float(mean_score)
    else:
        fallback = _resolve_error_score_fallback(error_score)
        tell_score = float(fallback) if np.isfinite(fallback) else -1.0
    return opt.tell(list(x_vec), -tell_score)


def _estimate_cv_fold_worker_gb(X: Any, max_train_rows: int) -> float:
    """Estimate conservative per-worker RAM footprint in GiB for one CV fold."""
    n_feat = int(X.shape[1]) if hasattr(X, "shape") and len(X.shape) > 1 else 1
    est = estimate_chunk_memory_floor_gb(
        n_rows=max(1, int(max_train_rows)),
        n_features=max(1, n_feat),
        input_dtype_bytes=1,
        work_dtype_bytes=8 if n_feat > 300 else 4,
        copy_multiplier=2.5,
        overhead_gb=0.5,
    )
    return max(0.5, float(est["projected_peak_gb"]))


def _compute_async_cv_allowed_workers(
    eff_workers: int,
    per_worker_gb: float,
    in_flight_count: int,
) -> int:
    """Dynamically throttle concurrent CV fold workers when available RAM is low."""
    if eff_workers <= 1:
        return 1
    avail_gb = _get_available_ram_gb()
    if avail_gb is None or avail_gb <= 0.0:
        return eff_workers
    min_free_gb = (
        float(_MEMORY_GUARD_CONFIG.get("min_free_gb", 3.0))
        if bool(_MEMORY_GUARD_CONFIG.get("enabled", True))
        else 1.0
    )
    ram_floor_gb = max(min_free_gb + 0.5, per_worker_gb * 1.10)
    if avail_gb < ram_floor_gb:
        if in_flight_count == 0:
            gc.collect()
        return 1
    extra_slots = int((avail_gb * 0.65) // max(0.25, per_worker_gb))
    return min(eff_workers, max(1, extra_slots + in_flight_count))


def _run_async_cv_fold(
    candidate_idx: int,
    split_idx: int,
    params: Mapping[str, Any],
    estimator_clone: Any,
    X: Any,
    y: Any,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    scorer: Any,
    error_score: Any,
    per_fold_est_bytes: int,
) -> Tuple[int, int, float, float, float]:
    """Fit and score a single `(candidate_idx, split_idx)` fold inside an async BO worker thread."""
    fit_time = 0.0
    score_time = 0.0
    X_train = None
    y_train = None
    X_test = None
    y_test = None
    set_active_fold_start(time.perf_counter())
    try:
        if params:
            estimator_clone.set_params(**dict(params))
        check_memory_budget(
            per_fold_est_bytes,
            context=f"run_async_bayes_cv.fold(cand={candidate_idx}, split={split_idx})",
        )
        X_train = _slice_cv_rows(X, train_idx)
        y_train = _slice_cv_rows(y, train_idx)
        X_test = _slice_cv_rows(X, test_idx)
        y_test = _slice_cv_rows(y, test_idx)

        fit_t0 = time.perf_counter()
        estimator_clone.fit(X_train, y_train)
        fit_time = float(time.perf_counter() - fit_t0)

        score_t0 = time.perf_counter()
        score_val = float(scorer(estimator_clone, X_test, y_test))
        score_time = float(time.perf_counter() - score_t0)
        return candidate_idx, split_idx, fit_time, score_time, score_val
    except Exception as exc:
        if error_score == "raise":
            raise
        if isinstance(exc, (MemoryError, TimeoutError)):
            _reclaim_cached_memory()
            mark_candidate_aborted(candidate_param_key(estimator_clone))
        warnings.warn(
            f"[run_async_bayes_cv] Fold (cand={candidate_idx}, split={split_idx}) failed with "
            f"{type(exc).__name__}: {exc}. Assigning error_score={error_score!r}.",
            RuntimeWarning,
            stacklevel=2,
        )
        return candidate_idx, split_idx, fit_time, score_time, _resolve_error_score_fallback(error_score)
    finally:
        clear_active_fold_start()
        del estimator_clone, X_train, y_train, X_test, y_test


def _enqueue_next_async_candidates(
    subspace_states: Sequence[_AsyncSubspaceState],
    all_candidates: List[_AsyncCandidateState],
    active_candidates: Dict[int, _AsyncCandidateState],
    pending_folds: deque,
    *,
    n_splits: int,
    max_in_flight: int,
    rng: np.random.Generator,
) -> None:
    """Keep up to `max_in_flight` candidates queued across conditional subspaces."""
    while len(active_candidates) < max_in_flight:
        next_sub_idx: Optional[int] = None
        for idx, sub in enumerate(subspace_states):
            if sub.dispatched < sub.budget:
                next_sub_idx = idx
                break
        if next_sub_idx is None:
            break
        sub = subspace_states[next_sub_idx]
        x_vec = _ask_next_async_point(sub.optimizer, list(sub.in_flight_by_cand.values()), rng)
        params = {name: val for name, val in zip(sub.param_names, x_vec)}
        cand_idx = len(all_candidates)
        cand_state = _AsyncCandidateState(
            candidate_idx=cand_idx,
            subspace_idx=next_sub_idx,
            x_vec=x_vec,
            params=params,
            scores=np.full(n_splits, np.nan, dtype=np.float64),
            fit_times=np.zeros(n_splits, dtype=np.float64),
            score_times=np.zeros(n_splits, dtype=np.float64),
        )
        all_candidates.append(cand_state)
        active_candidates[cand_idx] = cand_state
        sub.in_flight_by_cand[cand_idx] = x_vec
        sub.dispatched += 1
        for split_idx in range(n_splits):
            pending_folds.append((cand_idx, split_idx))


def _finalize_async_candidate(
    cand: _AsyncCandidateState,
    sub: _AsyncSubspaceState,
    active_candidates: Dict[int, _AsyncCandidateState],
    error_score: Any,
    *,
    completed_count: int,
    total_budget: int,
    start_time: float,
    allowed_workers: int,
    verbose: int,
    best_tracker: Dict[str, float],
) -> None:
    """Record a fully scored candidate into its subspace optimizer and log optional progress."""
    mean_score = float(np.mean(cand.scores))
    sub.in_flight_by_cand.pop(cand.candidate_idx, None)
    active_candidates.pop(cand.candidate_idx, None)
    opt_res = _tell_async_optimizer_safely(sub.optimizer, cand.x_vec, mean_score, error_score)
    if opt_res is not None:
        sub.last_opt_result = opt_res
    if np.isfinite(mean_score) and (
        not np.isfinite(best_tracker["best_score"]) or mean_score > best_tracker["best_score"]
    ):
        best_tracker["best_score"] = mean_score
    if int(verbose) > 0:
        elapsed = time.perf_counter() - start_time
        ram_now = _get_available_ram_gb()
        ram_tag = f" | avail_ram={ram_now:.1f}GB" if ram_now is not None else ""
        print(
            f"  [AsyncBO {completed_count}/{total_budget} | score={mean_score:.4f} | "
            f"best={best_tracker['best_score']:.4f} | elapsed={elapsed:.1f}s | workers={allowed_workers}{ram_tag}]"
        )


def _build_async_cv_results(
    all_candidates: Sequence[_AsyncCandidateState],
    subspace_states: Sequence[_AsyncSubspaceState],
    *,
    n_splits: int,
    resolved_scorer: Any,
    scoring: Any,
) -> AsyncBayesSearchResult:
    """Assemble scikit-learn-compatible `cv_results_` and `AsyncBayesSearchResult`."""
    n_cands = len(all_candidates)
    mean_scores = np.empty(n_cands, dtype=np.float64)
    std_scores = np.empty(n_cands, dtype=np.float64)
    mean_fit_times = np.empty(n_cands, dtype=np.float64)
    std_fit_times = np.empty(n_cands, dtype=np.float64)
    mean_score_times = np.empty(n_cands, dtype=np.float64)
    std_score_times = np.empty(n_cands, dtype=np.float64)
    split_score_arrays = [np.empty(n_cands, dtype=np.float64) for _ in range(n_splits)]
    params_list: List[Dict[str, Any]] = []

    for idx, cand in enumerate(all_candidates):
        mean_scores[idx] = float(np.mean(cand.scores))
        std_scores[idx] = float(np.std(cand.scores, ddof=0))
        mean_fit_times[idx] = float(np.mean(cand.fit_times))
        std_fit_times[idx] = float(np.std(cand.fit_times, ddof=0))
        mean_score_times[idx] = float(np.mean(cand.score_times))
        std_score_times[idx] = float(np.std(cand.score_times, ddof=0))
        for split_idx in range(n_splits):
            split_score_arrays[split_idx][idx] = float(cand.scores[split_idx])
        params_list.append(dict(cand.params))

    finite_mask = np.isfinite(mean_scores)
    if n_cands > 0 and np.any(finite_mask):
        fill_worst = float(np.min(mean_scores[finite_mask])) - 1.0
        rank_input = np.where(finite_mask, mean_scores, fill_worst)
        ranks = stats.rankdata(-rank_input, method="min").astype(np.int32)
        best_index = int(np.flatnonzero(ranks == 1)[0])
        best_score = float(mean_scores[best_index])
        best_params = dict(params_list[best_index])
    elif n_cands > 0:
        ranks = np.ones(n_cands, dtype=np.int32)
        best_index = 0
        best_score = float(mean_scores[0])
        best_params = dict(params_list[0])
    else:
        ranks = np.empty(0, dtype=np.int32)
        best_index = -1
        best_score = float(np.nan)
        best_params = {}

    cv_results: Dict[str, Any] = {
        "mean_fit_time": mean_fit_times,
        "std_fit_time": std_fit_times,
        "mean_score_time": mean_score_times,
        "std_score_time": std_score_times,
        "params": params_list,
    }
    all_param_keys = sorted({k for p_dict in params_list for k in p_dict.keys()})
    for key in all_param_keys:
        col_arr = np.empty(n_cands, dtype=object)
        for idx, p_dict in enumerate(params_list):
            col_arr[idx] = p_dict.get(key, None)
        cv_results[f"param_{key}"] = col_arr
    for split_idx in range(n_splits):
        cv_results[f"split{split_idx}_test_score"] = split_score_arrays[split_idx]
    cv_results["mean_test_score"] = mean_scores
    cv_results["std_test_score"] = std_scores
    cv_results["rank_test_score"] = ranks

    opt_results = [sub.last_opt_result for sub in subspace_states if sub.last_opt_result is not None]
    return AsyncBayesSearchResult(
        best_params_=best_params,
        best_score_=best_score,
        best_index_=best_index,
        cv_results_=cv_results,
        n_iter=n_cands,
        n_splits_=n_splits,
        scorer_=resolved_scorer,
        scoring=scoring,
        optimizer_results_=opt_results,
    )


def run_async_bayes_cv(
    estimator: Any,
    search_spaces: Any,
    X: Any,
    y: Any,
    *,
    groups: Optional[Any] = None,
    cv: Any = None,
    scoring: Any = None,
    n_iter: int = 12,
    n_jobs: int = 2,
    max_in_flight: int = 2,
    random_state: int = 42,
    verbose: int = 0,
    error_score: Any = 0.0,
    optimizer_kwargs: Optional[Dict[str, Any]] = None,
) -> AsyncBayesSearchResult:
    """Run asynchronous Bayesian optimization across CV folds with a persistent thread pool.

    Keeps up to `max_in_flight` candidates' folds continuously queued so worker threads stay busy
    across odd fold counts and never block on slow straggler candidates, while capturing all fold
    records in-process in `_CV_FOLD_METRIC_LOG` for `build_quick_results_df`.
    """
    if not SKOPT_AVAILABLE or SkOptimizer is None:
        raise ImportError("scikit-optimize is required for run_async_bayes_cv.")

    cv_splitter = check_cv(cv, y, classifier=False)
    splits = [
        (np.asarray(tr_idx, dtype=np.intp), np.asarray(te_idx, dtype=np.intp))
        for tr_idx, te_idx in cv_splitter.split(X, y, groups)
    ]
    n_splits = len(splits)
    if n_splits == 0:
        raise ValueError("cv produced 0 splits.")

    resolved_scorer = check_scoring(estimator, scoring=scoring)
    subspace_specs = _normalize_async_bayes_spaces(search_spaces, default_n_iter=n_iter)
    subspace_states: List[_AsyncSubspaceState] = []
    for sub_idx, (sub_dict, sub_budget) in enumerate(subspace_specs):
        param_names, opt = _build_subspace_optimizer(
            sub_dict,
            sub_budget,
            optimizer_kwargs,
            random_state=int(random_state) + sub_idx,
        )
        subspace_states.append(
            _AsyncSubspaceState(
                param_names=param_names,
                optimizer=opt,
                budget=sub_budget,
            )
        )

    total_budget = sum(sub.budget for sub in subspace_states)
    cpu_cnt = os.cpu_count() or 1
    req_workers = cpu_cnt if int(n_jobs) < 0 else max(1, int(n_jobs))
    eff_workers = max(1, min(req_workers, total_budget * n_splits))
    eff_max_in_flight = max(1, min(int(max_in_flight), total_budget))

    max_train_rows = max((len(tr_idx) for tr_idx, _ in splits), default=1)
    n_feat = int(X.shape[1]) if hasattr(X, "shape") and len(X.shape) > 1 else 1
    per_fold_est_bytes = int(max_train_rows * max(1, n_feat) * 4)
    per_worker_gb = _estimate_cv_fold_worker_gb(X, max_train_rows)

    rng = np.random.default_rng(int(random_state))
    all_candidates: List[_AsyncCandidateState] = []
    active_candidates: Dict[int, _AsyncCandidateState] = {}
    pending_folds: deque = deque()
    in_flight_futs: Dict[Any, Tuple[int, int]] = {}
    best_tracker: Dict[str, float] = {"best_score": float(np.nan)}
    completed_candidates = 0
    search_start_t = time.perf_counter()

    reset_cv_metric_log()
    _enqueue_next_async_candidates(
        subspace_states,
        all_candidates,
        active_candidates,
        pending_folds,
        n_splits=n_splits,
        max_in_flight=eff_max_in_flight,
        rng=rng,
    )

    inner_thread_ctx: Any = (
        limit_inner_parallelism(max(1, cpu_cnt // eff_workers))
        if eff_workers > 1
        else nullcontext()
    )
    try:
        with inner_thread_ctx:
            with ThreadPoolExecutor(max_workers=eff_workers) as pool:
                try:
                    while pending_folds or in_flight_futs:
                        allowed_workers = _compute_async_cv_allowed_workers(
                            eff_workers,
                            per_worker_gb,
                            len(in_flight_futs),
                        )
                        while pending_folds and len(in_flight_futs) < allowed_workers:
                            cand_idx, split_idx = pending_folds.popleft()
                            cand = all_candidates[cand_idx]
                            est_clone = clone(estimator)
                            tr_idx, te_idx = splits[split_idx]
                            fut = pool.submit(
                                _run_async_cv_fold,
                                cand_idx,
                                split_idx,
                                cand.params,
                                est_clone,
                                X,
                                y,
                                tr_idx,
                                te_idx,
                                resolved_scorer,
                                error_score,
                                per_fold_est_bytes,
                            )
                            in_flight_futs[fut] = (cand_idx, split_idx)
                        if not in_flight_futs:
                            break
                        done_futs, _ = wait(tuple(in_flight_futs.keys()), return_when=FIRST_COMPLETED)
                        finished_any_candidate = False
                        for fut in done_futs:
                            in_flight_futs.pop(fut, None)
                            done_cand_idx, done_split_idx, fit_t, score_t, fold_score = fut.result()
                            cand = all_candidates[done_cand_idx]
                            cand.scores[done_split_idx] = fold_score
                            cand.fit_times[done_split_idx] = fit_t
                            cand.score_times[done_split_idx] = score_t
                            cand.completed_splits += 1
                            if cand.completed_splits == n_splits:
                                completed_candidates += 1
                                _finalize_async_candidate(
                                    cand,
                                    subspace_states[cand.subspace_idx],
                                    active_candidates,
                                    error_score,
                                    completed_count=completed_candidates,
                                    total_budget=total_budget,
                                    start_time=search_start_t,
                                    allowed_workers=allowed_workers,
                                    verbose=verbose,
                                    best_tracker=best_tracker,
                                )
                                finished_any_candidate = True
                        if finished_any_candidate:
                            _enqueue_next_async_candidates(
                                subspace_states,
                                all_candidates,
                                active_candidates,
                                pending_folds,
                                n_splits=n_splits,
                                max_in_flight=eff_max_in_flight,
                                rng=rng,
                            )
                except BaseException:
                    for pending_fut in in_flight_futs:
                        pending_fut.cancel()
                    raise
    finally:
        _TIME_GUARD_CONFIG["cv_active"] = False
        clear_active_fold_start()

    return _build_async_cv_results(
        all_candidates,
        subspace_states,
        n_splits=n_splits,
        resolved_scorer=resolved_scorer,
        scoring=scoring,
    )


def _infer_non_overlapping_stride(era_index: pd.Index, default_stride: int = 4) -> int:
    """Infer stride so non-overlapping 4-week target eras are not double-strided on pre-strided CV folds."""
    step = max(1, int(default_stride))
    if len(era_index) < 2:
        return 1
    numeric_idx = pd.to_numeric(pd.Index(era_index), errors="coerce")
    if numeric_idx.isna().any():
        return step
    diffs = np.diff(numeric_idx.to_numpy(dtype=np.float64))
    pos_diffs = diffs[diffs > 0.0]
    if len(pos_diffs) == 0:
        return step
    median_step = float(np.median(pos_diffs))
    return max(1, int(round(float(step) / median_step)))


def compute_per_era_mmc(
    validation_df: pd.DataFrame,
    preds: Union[pd.Series, np.ndarray],
    meta_model_path: Optional[Union[str, Path]] = None,
    era_col: str = "era",
    target_col: str = "target",
    *,
    benchmark_path: Optional[Union[str, Path]] = None,
    is_benchmark_proxy: bool = False,
) -> Optional[pd.Series]:
    """Compute per-era MMC (against true `meta_model.parquet`) or BMC proxy (against v6 benchmark/example preds).

    Supports joining by `id` (classic v4/v5) OR by `('date', 'numerai_ticker')` (v6.0 Unity Parquets, which
    use `numerai_ticker` + `date` + `signal` without an `id` column). Returns `None` gracefully when no
    reference file is available. Never relabels a BMC proxy series as true MMC.
    """
    active_path_raw = meta_model_path if meta_model_path is not None else benchmark_path
    use_proxy = bool(is_benchmark_proxy or (meta_model_path is None and benchmark_path is not None))
    if active_path_raw is None:
        return None
    meta_path = Path(active_path_raw)
    if not meta_path.is_file():
        return None
    if era_col not in validation_df.columns or target_col not in validation_df.columns:
        return None

    pred_arr = np.asarray(preds, dtype=np.float64).ravel()
    if len(pred_arr) != len(validation_df):
        raise ValueError(f"preds length ({len(pred_arr)}) must match validation_df rows ({len(validation_df)}).")

    meta_df = pd.read_parquet(meta_path)
    if meta_df.empty:
        return None

    meta_ignore = {"id", era_col, "date", "data_type", "numerai_ticker"}
    numeric_candidates = [
        str(c)
        for c in meta_df.columns
        if str(c) not in meta_ignore and pd.api.types.is_numeric_dtype(meta_df[c])
    ]
    if "numerai_meta_model" in meta_df.columns:
        ref_series = pd.to_numeric(meta_df["numerai_meta_model"], errors="coerce")
    elif "signal" in meta_df.columns:
        ref_series = pd.to_numeric(meta_df["signal"], errors="coerce")
    elif "prediction" in meta_df.columns:
        ref_series = pd.to_numeric(meta_df["prediction"], errors="coerce")
    elif len(numeric_candidates) == 1:
        ref_series = pd.to_numeric(meta_df[numeric_candidates[0]], errors="coerce")
    elif len(numeric_candidates) > 1:
        # Multi-column benchmark Parquet (e.g. validation_benchmark_models.parquet): equal-weight mean across benchmarks
        ref_series = meta_df[numeric_candidates].apply(pd.to_numeric, errors="coerce").mean(axis=1)
    else:
        return None

    ref_col_name = "_ref_model_signal_"
    meta_join_cols = [c for c in ("id", "date", "numerai_ticker") if c in meta_df.columns]
    meta_slim = meta_df[meta_join_cols].copy()
    meta_slim[ref_col_name] = ref_series.to_numpy(dtype=np.float64)

    work_cols = [era_col, target_col] + [c for c in ("id", "date", "numerai_ticker") if c in validation_df.columns]
    work_df = validation_df[work_cols].copy()
    work_df["prediction"] = pred_arr

    if "id" in work_df.columns and "id" in meta_slim.columns:
        merged = work_df.merge(meta_slim[["id", ref_col_name]], on="id", how="inner")
    elif "id" in work_df.columns and meta_df.index.name == "id":
        meta_idx_df = pd.DataFrame({ref_col_name: ref_series.to_numpy(dtype=np.float64)}, index=meta_df.index)
        merged = work_df.merge(meta_idx_df, left_on="id", right_index=True, how="inner")
    elif (
        "date" in work_df.columns
        and "numerai_ticker" in work_df.columns
        and "date" in meta_slim.columns
        and "numerai_ticker" in meta_slim.columns
    ):
        work_df["_join_date_"] = pd.to_datetime(work_df["date"], errors="coerce").dt.strftime("%Y-%m-%d")
        work_df["_join_ticker_"] = work_df["numerai_ticker"].astype(str)
        meta_slim["_join_date_"] = pd.to_datetime(meta_slim["date"], errors="coerce").dt.strftime("%Y-%m-%d")
        meta_slim["_join_ticker_"] = meta_slim["numerai_ticker"].astype(str)
        meta_dedup = meta_slim[["_join_date_", "_join_ticker_", ref_col_name]].drop_duplicates(
            subset=["_join_date_", "_join_ticker_"], keep="last"
        )
        merged = work_df.merge(meta_dedup, on=["_join_date_", "_join_ticker_"], how="inner")
    elif ("date" in meta_slim.columns and "numerai_ticker" in meta_slim.columns) or ("id" in meta_slim.columns):
        # Refuse silent RangeIndex alignment across mismatched schemas (e.g. v5.0 validation_df vs v6.0 benchmark Parquet)
        return None
    else:
        meta_aligned = ref_series.reindex(work_df.index)
        merged = work_df.copy()
        merged[ref_col_name] = meta_aligned.to_numpy(dtype=np.float64)

    merged = merged.dropna(subset=[era_col, "prediction", ref_col_name, target_col])
    if merged.empty:
        return None

    era_arr = merged[era_col].to_numpy()
    order = np.argsort(era_arr, kind="mergesort")
    sorted_eras = era_arr[order]
    p_sorted = merged["prediction"].to_numpy(dtype=np.float64, copy=False)[order]
    m_sorted = merged[ref_col_name].to_numpy(dtype=np.float64, copy=False)[order]
    t_sorted = merged[target_col].to_numpy(dtype=np.float64, copy=False)[order]

    n_rows = len(sorted_eras)
    era_change = np.empty(n_rows, dtype=bool)
    era_change[0] = True
    if n_rows > 1:
        era_change[1:] = sorted_eras[1:] != sorted_eras[:-1]
    starts = np.flatnonzero(era_change)
    ends = np.append(starts[1:], n_rows)

    contrib_vals = np.empty(len(starts), dtype=np.float64)
    for era_pos, (start_idx, end_idx) in enumerate(zip(starts, ends)):
        contrib_vals[era_pos] = _compute_era_contribution_from_arrays(
            p_sorted[start_idx:end_idx],
            m_sorted[start_idx:end_idx],
            t_sorted[start_idx:end_idx],
        )

    return pd.Series(
        contrib_vals,
        index=pd.Index(sorted_eras[starts], name=era_col),
        dtype=np.float64,
        name="bmc_proxy" if use_proxy else "mmc",
    )


def _compute_era_contribution_from_arrays(
    p_arr: np.ndarray,
    m_arr: np.ndarray,
    t_arr: np.ndarray,
) -> float:
    """Compute finite Numerai correlation contribution (MMC/BMC proxy) for pre-sliced 1D era arrays."""
    n_obs = len(t_arr)
    if n_obs < 2 or _is_constant_1d(p_arr) or _is_constant_1d(m_arr) or _is_constant_1d(t_arr):
        return 0.0
    p_gauss = norm.ppf((stats.rankdata(p_arr, method="average") - 0.5) / float(n_obs))
    m_gauss = norm.ppf((stats.rankdata(m_arr, method="average") - 0.5) / float(n_obs))
    m_denom = float(m_gauss @ m_gauss)
    if m_denom <= 0.0 or not np.isfinite(m_denom):
        return 0.0
    neutral_p = p_gauss - m_gauss * (float(p_gauss @ m_gauss) / m_denom)
    t_adj = t_arr * 4.0 if (float(np.min(t_arr)) >= 0.0 and float(np.max(t_arr)) <= 1.0) else t_arr
    t_centered = t_adj - float(np.mean(t_adj))
    val = float((t_centered @ neutral_p) / float(n_obs))
    return val if np.isfinite(val) else 0.0


def _compute_single_era_contribution(
    era_frame: pd.DataFrame,
    *,
    ref_col_name: str,
    target_col: str,
) -> float:
    """Compute finite Numerai correlation contribution (MMC/BMC proxy) for a single era group."""
    p = era_frame["prediction"].to_numpy(dtype=np.float64, copy=False)
    m = era_frame[ref_col_name].to_numpy(dtype=np.float64, copy=False)
    t = era_frame[target_col].to_numpy(dtype=np.float64, copy=False)
    return _compute_era_contribution_from_arrays(p, m, t)


def _resolve_era_timestamps(
    idx: pd.Index,
    era_dates: Optional[Union[pd.Series, Mapping[Any, Any]]] = None,
) -> Optional[pd.DatetimeIndex]:
    """Align optional calendar dates (Mapping/Series `era -> date`, or DatetimeIndex) onto `idx`."""
    if era_dates is not None:
        if isinstance(era_dates, Mapping):
            mapped = pd.Index([era_dates.get(k, pd.NaT) for k in idx])
            ts = pd.to_datetime(mapped, errors="coerce")
        else:
            s = pd.Series(era_dates)
            if len(s) == len(idx) and s.index.equals(idx):
                ts = pd.to_datetime(s, errors="coerce")
            else:
                aligned = s.reindex(idx)
                ts = pd.to_datetime(aligned, errors="coerce")
        if bool(pd.notna(ts).any()):
            return pd.DatetimeIndex(ts)
    if isinstance(idx, pd.DatetimeIndex):
        return idx
    # Detect ISO date-string indices (never coerce small integers as epoch nanoseconds!)
    if not pd.api.types.is_numeric_dtype(idx):
        parsed = pd.to_datetime(idx, errors="coerce")
        if bool(pd.notna(parsed).any()) and int(parsed.dropna().year.min()) >= 1990:
            return pd.DatetimeIndex(parsed)
    return None


def _parse_era_numbers(era_index: pd.Index) -> np.ndarray:
    """Parse era labels (integers or `'era1234'` strings) into float64 era numbers (NaN if unparseable)."""
    raw = pd.Index(era_index)
    numeric = pd.to_numeric(raw, errors="coerce")
    if not numeric.isna().any():
        return numeric.to_numpy(dtype=np.float64)
    cleaned = [str(v).strip().lower().removeprefix("era") for v in raw]
    return pd.to_numeric(pd.Index(cleaned), errors="coerce").to_numpy(dtype=np.float64)


def compute_r1399_churn_retention(
    mean_neutral_churn: Union[float, np.ndarray, pd.Series],
) -> Union[float, np.ndarray, pd.Series]:
    """Official Numerai R1399+ neutral-churn retained payout fraction.

    Formula: `min(1.0, 2.0 / (1.0 + exp(10.0 * (mean_neutral_churn - 0.1))))`.
    Applied only to positive payouts after multipliers and clipping, starting at round 1399.
    Missing / no-history entries (`NaN`) receive retention `1.0` (no penalty) without fabricating zero churn.
    Note: Numerai's live daily scoring applies retention to cumulative payouts before daily differencing;
    telescoping daily changes over a resolved round is algebraically equivalent to multiplying the final
    positive round payout by this retention factor once at resolution.
    """
    if isinstance(mean_neutral_churn, pd.Series):
        vals = pd.to_numeric(mean_neutral_churn, errors="coerce").to_numpy(dtype=np.float64)
        clipped_exp = np.exp(np.clip(10.0 * (vals - 0.1), -60.0, 60.0))
        ret = np.minimum(1.0, 2.0 / (1.0 + clipped_exp))
        ret = np.where(np.isfinite(vals), ret, 1.0)
        return pd.Series(ret, index=mean_neutral_churn.index, dtype=np.float64)
    if isinstance(mean_neutral_churn, np.ndarray):
        vals = np.asarray(mean_neutral_churn, dtype=np.float64)
        clipped_exp = np.exp(np.clip(10.0 * (vals - 0.1), -60.0, 60.0))
        ret = np.minimum(1.0, 2.0 / (1.0 + clipped_exp))
        return np.where(np.isfinite(vals), ret, 1.0)
    val = float(mean_neutral_churn)
    if not np.isfinite(val):
        return 1.0
    return float(min(1.0, 2.0 / (1.0 + np.exp(np.clip(10.0 * (val - 0.1), -60.0, 60.0)))))


@dataclass(frozen=True)
class _FrozenRecordMapping(MappingABC):
    """Mixin giving frozen dataclasses read-only Mapping access for backward compatibility."""

    def __getitem__(self, key: str) -> Any:
        if key in self.__dataclass_fields__:
            return getattr(self, key)
        raise KeyError(key)

    def __iter__(self) -> Iterator[str]:
        return (f.name for f in dataclass_fields(self))

    def __len__(self) -> int:
        return len(self.__dataclass_fields__)


@dataclass(frozen=True)
class ClippedEraReturnsMetadata(_FrozenRecordMapping):
    """Immutable metadata contract returned by `_compute_clipped_era_returns`."""

    has_mmc: bool
    mmc_is_proxy: bool
    mmc_status: str
    basis_short: str
    score_basis: str
    payout_rule_summary: str
    churn_status: str
    used_diagnostics_ncorr: bool
    n_pre_1393_eras: int = 0
    n_r1393_eras: int = 0
    n_r1399_eras: int = 0


@dataclass(frozen=True)
class LiveStakingScenarioMeta(_FrozenRecordMapping):
    """Immutable staking scenario parameter summary."""

    payout_factor: float
    conservative_payout_factor: float
    bmc_haircut: float
    concurrent_rounds: float
    settlement_rounds: int
    mmc_is_proxy: bool


@dataclass(frozen=True)
class LiveStakingScenarioBundle(_FrozenRecordMapping):
    """Immutable dual-scenario live staking bundle returned by `simulate_live_staking_scenarios`."""

    title: str
    conservative_floor: Dict[str, Any]
    realistic_live: Dict[str, Any]
    optimistic_raw_proxy: Dict[str, Any]
    meta: LiveStakingScenarioMeta


def _resolve_payout_regime_masks(
    idx: pd.Index,
    *,
    payout_rule: str,
    era_dates: Optional[Union[pd.Series, Mapping[Any, Any]]],
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute boolean masks for R1393+ and R1399+ Numerai payout regimes."""
    n_eras = len(idx)
    era_nums = _parse_era_numbers(idx)
    resolved_ts = _resolve_era_timestamps(idx, era_dates=era_dates)
    clean_rule = str(payout_rule or "auto").strip().lower()
    if clean_rule not in ("auto", "pre_1393", "r1393", "r1399"):
        raise ValueError(f"payout_rule must be 'auto', 'pre_1393', 'r1393', or 'r1399', got {payout_rule!r}")
    date_is_r1393 = np.asarray(pd.notna(resolved_ts) & (resolved_ts >= R1393_START_DATE), dtype=bool) if resolved_ts is not None else np.zeros(n_eras, dtype=bool)
    date_is_r1399 = np.asarray(pd.notna(resolved_ts) & (resolved_ts >= R1399_START_DATE), dtype=bool) if resolved_ts is not None else np.zeros(n_eras, dtype=bool)
    if clean_rule == "pre_1393":
        is_r1393_mask = np.zeros(n_eras, dtype=bool)
        is_r1399_mask = np.zeros(n_eras, dtype=bool)
    elif clean_rule == "r1393":
        is_r1393_mask = np.ones(n_eras, dtype=bool)
        is_r1399_mask = (np.isfinite(era_nums) & (era_nums >= float(R1399_START_ERA))) | date_is_r1399
    elif clean_rule == "r1399":
        is_r1393_mask = np.ones(n_eras, dtype=bool)
        is_r1399_mask = np.ones(n_eras, dtype=bool)
    else:
        is_r1393_mask = (np.isfinite(era_nums) & (era_nums >= float(R1393_START_ERA))) | date_is_r1393
        is_r1399_mask = (np.isfinite(era_nums) & (era_nums >= float(R1399_START_ERA))) | date_is_r1399
    return is_r1393_mask, is_r1399_mask


def _describe_payout_basis(
    *,
    use_diagnostics: bool,
    use_fnc_proxy: bool,
    has_mmc: bool,
    is_proxy: bool,
    n_eras: int,
    is_r1393_mask: np.ndarray,
    corr_w_arr: np.ndarray,
    mmc_w_arr: np.ndarray,
    c_min_arr: np.ndarray,
    c_max_arr: np.ndarray,
) -> Tuple[str, str, str]:
    """Build honest basis_short, score_basis, and payout_rule_summary strings (never conflating proxies with official NCORR/NMMC)."""
    if use_diagnostics:
        if has_mmc and not is_proxy:
            basis_short, score_basis = "True MMC / NMMC", "True MMC / NMMC (Diagnostics NCORR + NMMC)"
        elif has_mmc and is_proxy:
            basis_short, score_basis = "BMC proxy", "BMC proxy (Diagnostics NCORR + benchmark BMC proxy, NOT true NMMC)"
        else:
            basis_short, score_basis = "CORR only", "CORR only (Diagnostics NCORR only — missing True NMMC)"
    else:
        is_any_r1393 = bool(np.any(is_r1393_mask))
        corr_desc = (
            "FNC proxy for NCORR"
            if use_fnc_proxy
            else ("raw CORR proxy, NOT official NCORR" if is_any_r1393 else "CORR")
        )
        if has_mmc and is_proxy:
            basis_short, score_basis = "BMC proxy", f"BMC proxy ({corr_desc}; benchmark BMC proxy, NOT true MMC)"
        elif has_mmc:
            basis_short, score_basis = "True MMC / NMMC", f"True MMC / NMMC ({corr_desc} + MMC)"
        elif use_fnc_proxy:
            basis_short, score_basis = "CORR only", "CORR only (FNC proxy for NCORR; no True MMC / NMMC)"
        elif is_any_r1393:
            basis_short, score_basis = "CORR only", "CORR only (raw CORR proxy, NOT official NCORR; no True MMC / NMMC)"
        else:
            basis_short, score_basis = "CORR only", "CORR only (no True MMC / NMMC)"

    contrib_tag = "BMC_proxy" if is_proxy else ("NMMC" if use_diagnostics else "MMC")
    corr_lbl = "NCORR" if use_diagnostics else ("FNC_proxy" if use_fnc_proxy else "CORR_proxy")
    n_r1393 = int(is_r1393_mask.sum())
    n_pre = n_eras - n_r1393
    if n_r1393 == 0:
        summary = (
            f"Pre-1393: {corr_w_arr[0]:g}x{corr_lbl} + {mmc_w_arr[0]:g}x{contrib_tag}, clip [{c_min_arr[0]*100:.0f}%, +{c_max_arr[0]*100:.0f}%]"
            if has_mmc
            else f"Pre-1393 (CORR only): {corr_w_arr[0]:g}x{corr_lbl}, clip [{c_min_arr[0]*100:.0f}%, +{c_max_arr[0]*100:.0f}%]"
        )
    elif n_pre == 0:
        summary = (
            f"R1393+: {corr_w_arr[0]:g}x{corr_lbl} + {mmc_w_arr[0]:g}x{contrib_tag}, clip [{c_min_arr[0]*100:.0f}%, +{c_max_arr[0]*100:.0f}%]"
            if has_mmc
            else f"R1393+ (CORR only): {corr_w_arr[0]:g}x{corr_lbl}, clip [{c_min_arr[0]*100:.0f}%, +{c_max_arr[0]*100:.0f}%]"
        )
    else:
        summary = f"Era-aware ({n_pre} pre-1393 [3x/15x, -100%..+100%] + {n_r1393} R1393+ [8x/32x, -100%..+200%])"
    return basis_short, score_basis, summary


def _compute_clipped_era_returns(
    per_era_corr: pd.Series,
    *,
    per_era_mmc: Optional[pd.Series] = None,
    per_era_ncorr: Optional[pd.Series] = None,
    per_era_nmmc: Optional[pd.Series] = None,
    per_era_fnc: Optional[pd.Series] = None,
    use_fnc_as_ncorr: bool = False,
    mmc_is_proxy: bool = False,
    corr_weight: Optional[float] = None,
    mmc_weight: Optional[float] = None,
    payout_factor: Union[float, pd.Series] = 1.0,
    clip_min: Optional[float] = None,
    clip_max: Optional[float] = None,
    neutral_churn: Optional[Union[float, pd.Series]] = None,
    churn_penalty: Optional[Union[float, pd.Series]] = None,
    payout_rule: str = "auto",
    stride: int = 1,
    corr_multiplier: Optional[float] = None,
    era_dates: Optional[Union[pd.Series, Mapping[Any, Any]]] = None,
    round_configs: Optional[Mapping[Any, Mapping[str, Any]]] = None,
) -> Tuple[pd.Series, ClippedEraReturnsMetadata]:
    """Compute chronologically sorted per-round Numerai Classic payout returns using era-, date-, and round-config-accurate rules."""
    use_diagnostics = per_era_ncorr is not None and len(pd.Series(per_era_ncorr).dropna()) > 0
    use_fnc_proxy = (
        (not use_diagnostics)
        and bool(use_fnc_as_ncorr)
        and per_era_fnc is not None
        and len(pd.Series(per_era_fnc).dropna()) > 0
    )
    if use_diagnostics:
        primary_corr = per_era_ncorr
    elif use_fnc_proxy:
        primary_corr = per_era_fnc
    else:
        primary_corr = per_era_corr
    primary_mmc = per_era_nmmc if use_diagnostics else per_era_mmc
    is_proxy = bool(mmc_is_proxy) or (isinstance(primary_mmc, pd.Series) and str(primary_mmc.name or "").strip().lower() == "bmc_proxy")

    corr_series = pd.Series(primary_corr, dtype=np.float64).dropna().sort_index()
    step = max(1, int(stride))
    if step > 1 and len(corr_series) > 0:
        corr_series = corr_series.loc[corr_series.index[::step]]
    if len(corr_series) == 0:
        return pd.Series(dtype=np.float64), ClippedEraReturnsMetadata(
            has_mmc=False,
            mmc_is_proxy=False,
            mmc_status="missing",
            basis_short="CORR only",
            score_basis="CORR only (no True MMC / NMMC)",
            payout_rule_summary="none",
            churn_status="missing (not applied)",
            used_diagnostics_ncorr=bool(use_diagnostics),
        )

    idx = corr_series.index
    n_eras = len(idx)
    is_r1393_mask, is_r1399_mask = _resolve_payout_regime_masks(idx, payout_rule=payout_rule, era_dates=era_dates)
    eff_corr_override = float(corr_multiplier) if corr_multiplier is not None else (float(corr_weight) if corr_weight is not None else None)
    eff_mmc_override = float(mmc_weight) if mmc_weight is not None else None

    corr_w_arr = np.full(n_eras, eff_corr_override, dtype=np.float64) if eff_corr_override is not None else np.where(is_r1393_mask, 8.0, 3.0)
    mmc_w_arr = np.full(n_eras, eff_mmc_override, dtype=np.float64) if eff_mmc_override is not None else np.where(is_r1393_mask, 32.0, 15.0)
    c_min_arr = np.full(n_eras, float(clip_min), dtype=np.float64) if clip_min is not None else np.full(n_eras, -1.0, dtype=np.float64)
    c_max_arr = np.full(n_eras, float(clip_max), dtype=np.float64) if clip_max is not None else np.where(is_r1393_mask, 2.0, 1.0)

    if isinstance(payout_factor, pd.Series):
        pf_arr = pd.Series(payout_factor, dtype=np.float64).dropna().sort_index().reindex(idx).ffill().bfill().fillna(1.0).to_numpy(dtype=np.float64)
    else:
        pf_arr = np.full(n_eras, float(payout_factor), dtype=np.float64)

    # Apply per-round official roundScoreConfigs overrides when supplied
    if round_configs:
        for i, era_key in enumerate(idx):
            rc = round_configs.get(era_key)
            if rc is None and str(era_key) in round_configs:
                rc = round_configs.get(str(era_key))
            if isinstance(rc, Mapping):
                if rc.get("corr_weight") is not None:
                    corr_w_arr[i] = float(rc["corr_weight"])
                if rc.get("mmc_weight") is not None:
                    mmc_w_arr[i] = float(rc["mmc_weight"])
                if rc.get("clip_min") is not None:
                    c_min_arr[i] = float(rc["clip_min"])
                if rc.get("clip_max") is not None:
                    c_max_arr[i] = float(rc["clip_max"])
                if rc.get("payout_factor") is not None:
                    pf_arr[i] = float(rc["payout_factor"])

    has_mmc = primary_mmc is not None and len(pd.Series(primary_mmc).dropna()) > 0
    corr_arr = corr_series.to_numpy(dtype=np.float64)
    if has_mmc:
        mmc_aligned = pd.Series(primary_mmc, dtype=np.float64).dropna().sort_index().reindex(idx)
        missing_mmc_eras = int(mmc_aligned.isna().sum())
        raw_score = corr_w_arr * corr_arr + mmc_w_arr * mmc_aligned.fillna(0.0).to_numpy(dtype=np.float64)
        prefix = "bmc_proxy (benchmark, NOT true MMC)" if is_proxy else "present"
        mmc_status = prefix if missing_mmc_eras == 0 else f"{'bmc_proxy ' if is_proxy else ''}partial ({missing_mmc_eras}/{n_eras} missing)"
    else:
        raw_score = corr_w_arr * corr_arr
        mmc_status = "missing"

    clipped_arr = np.clip(raw_score * pf_arr, c_min_arr, c_max_arr)

    churn_input = neutral_churn if neutral_churn is not None else churn_penalty
    if churn_input is not None and np.any(is_r1399_mask):
        if isinstance(churn_input, pd.Series):
            # Preserve NaN for no-history / missing comparisons so retention defaults to 1.0 without fabricating zero churn
            ch_aligned = pd.Series(churn_input, dtype=np.float64).sort_index().reindex(idx)
            ch_vals = ch_aligned.to_numpy(dtype=np.float64)
            n_no_hist = int(np.sum(~np.isfinite(ch_vals) & is_r1399_mask))
            n_valid_ch = int(np.sum(np.isfinite(ch_vals) & is_r1399_mask))
            retention = compute_r1399_churn_retention(ch_vals)
            churn_status = (
                f"applied on {n_valid_ch} R1399+ era(s) ({n_no_hist} no-history/missing at 1.0 retention)"
            )
        else:
            retention = np.full(n_eras, float(compute_r1399_churn_retention(float(churn_input))), dtype=np.float64)
            churn_status = f"applied on {int(is_r1399_mask.sum())} R1399+ era(s) (constant churn={float(churn_input):.3f})"
        clipped_arr = np.where(is_r1399_mask & (clipped_arr > 0.0), clipped_arr * retention, clipped_arr)
    elif churn_input is not None:
        churn_status = "not applicable (all eras < 1399)"
    else:
        churn_status = "missing (not applied)" if np.any(is_r1399_mask) else "not applicable (all eras < 1399)"

    basis_short, score_basis, payout_rule_summary = _describe_payout_basis(
        use_diagnostics=use_diagnostics,
        use_fnc_proxy=use_fnc_proxy,
        has_mmc=has_mmc,
        is_proxy=is_proxy,
        n_eras=n_eras,
        is_r1393_mask=is_r1393_mask,
        corr_w_arr=corr_w_arr,
        mmc_w_arr=mmc_w_arr,
        c_min_arr=c_min_arr,
        c_max_arr=c_max_arr,
    )
    meta = ClippedEraReturnsMetadata(
        has_mmc=bool(has_mmc),
        mmc_is_proxy=bool(has_mmc and is_proxy),
        mmc_status=mmc_status,
        basis_short=basis_short,
        score_basis=score_basis,
        payout_rule_summary=payout_rule_summary,
        churn_status=churn_status,
        used_diagnostics_ncorr=bool(use_diagnostics),
        n_pre_1393_eras=int(n_eras - int(is_r1393_mask.sum())),
        n_r1393_eras=int(is_r1393_mask.sum()),
        n_r1399_eras=int(is_r1399_mask.sum()),
    )
    return pd.Series(clipped_arr, index=idx, dtype=np.float64), meta


def _simulate_single_wallet_path_detailed(
    ret_arr: np.ndarray,
    start_capital: float,
    staking_mode: str = "compound",
    *,
    concurrent_rounds: float = CLASSIC_CONCURRENT_ROUNDS,
    settlement_rounds: int = CLASSIC_SETTLEMENT_ROUNDS,
    stake_fraction: float = 1.0,
) -> Dict[str, Any]:
    """Simulate ONE continuous wallet with overlapping rounds and return full open/settled/unwind accounting.

    Per-round stake = `(TVL / R) * stake_fraction`, where `R = 64` for daily Classic V3 rounds or
    `R_eff = 12.8` (`64 / 5`) for velocity-matched weekly validation eras (`R = 12` for legacy weekly slots).
    Each opened position stays locked for `settlement_rounds` periods (~12 weeks = 60 trading days) until
    settlement; locked capital cannot be reused. Exposes `open_era_equity` (equity at week `t` before opening)
    and `per_era_wallet_return_pct = (round_pnls / open_era_equity) * 100` so per-era returns have zero
    12-era flatline bias and zero terminal 12-round unwind cliff.
    """
    init_cap = max(0.0, float(start_capital))
    n = len(ret_arr)
    settle_lag = max(1, int(settlement_rounds))
    if n == 0 or init_cap <= 0.0:
        empty = np.zeros(n, dtype=np.float64)
        return {
            "equity_path": empty,
            "open_era_equity": empty.copy(),
            "round_pnls": empty.copy(),
            "settled_round_pnls": np.zeros(n + settle_lag, dtype=np.float64),
            "per_era_wallet_return_pct": empty.copy(),
            "terminal_unwind_equities": np.empty(0, dtype=np.float64),
            "money_drawdown_pct": 0.0,
            "max_drawdown_val": 0.0,
            "worst_round": 0.0,
            "wiped_out": bool(init_cap <= 0.0),
        }

    r_div = max(1.0, float(concurrent_rounds))
    eff_frac = float(np.clip(stake_fraction, 0.0, 1.0))
    clean_mode = str(staking_mode or "compound").strip().lower()
    if clean_mode not in ("compound", "constant"):
        raise ValueError(f"staking_mode must be 'compound' or 'constant', got {staking_mode!r}")

    free_cash = init_cap
    # Each entry: (settle_step, open_step, stake_amount, round_return)
    open_positions: List[Tuple[int, int, float, float]] = []
    equity_path = np.zeros(n, dtype=np.float64)
    open_era_equity = np.zeros(n, dtype=np.float64)
    round_pnls = np.zeros(n, dtype=np.float64)
    settled_round_pnls = np.zeros(n + settle_lag, dtype=np.float64)
    wiped_out = False

    for t in range(n):
        # 1. Settle any positions maturing at week t
        if open_positions:
            still_open: List[Tuple[int, int, float, float]] = []
            for s_step, o_step, pos_stake, pos_ret in open_positions:
                if s_step <= t:
                    payout = max(0.0, pos_stake * (1.0 + pos_ret))
                    free_cash += payout
                    pnl_val = payout - pos_stake
                    round_pnls[o_step] = pnl_val
                    settled_round_pnls[min(t, n + settle_lag - 1)] += pnl_val
                else:
                    still_open.append((s_step, o_step, pos_stake, pos_ret))
            open_positions = still_open

        locked_cap = sum(pos[2] for pos in open_positions)
        curr_eq = max(0.0, free_cash + locked_cap)
        if curr_eq <= 1e-12:
            wiped_out = True
            free_cash = 0.0
            open_positions.clear()
            curr_eq = 0.0
        open_era_equity[t] = curr_eq

        # 2. Open new position for week t using only unlocked free_cash
        if not wiped_out:
            base_stake = (init_cap / r_div) if clean_mode == "constant" else (curr_eq / r_div)
            target_stake = base_stake * eff_frac
            actual_stake = min(max(0.0, target_stake), max(0.0, free_cash))
            if actual_stake > 1e-15:
                free_cash -= actual_stake
                open_positions.append((t + settle_lag, t, actual_stake, float(ret_arr[t])))

        locked_after = sum(pos[2] for pos in open_positions)
        equity_path[t] = 0.0 if wiped_out else max(0.0, free_cash + locked_after)

    # 3. Settle remaining open positions step-by-step chronologically so intermediate unwind drawdowns
    #    are faithfully tracked and exposed in `terminal_unwind_equities` & `settled_round_pnls`
    unwind_equities: List[float] = []
    if not wiped_out and open_positions:
        open_positions.sort(key=itemgetter(0))
        remaining_locked = sum(pos[2] for pos in open_positions)
        for s_step, o_step, pos_stake, pos_ret in open_positions:
            payout = max(0.0, pos_stake * (1.0 + pos_ret))
            free_cash += payout
            remaining_locked -= pos_stake
            pnl_val = payout - pos_stake
            round_pnls[o_step] = pnl_val
            settled_round_pnls[min(int(s_step), n + settle_lag - 1)] += pnl_val
            step_eq = max(0.0, free_cash + max(0.0, remaining_locked))
            if step_eq <= 1e-12:
                wiped_out = True
                free_cash = 0.0
                step_eq = 0.0
            unwind_equities.append(step_eq)
        open_positions.clear()
        final_eq = 0.0 if wiped_out else max(0.0, free_cash)
        if final_eq <= 1e-12:
            wiped_out = True
            final_eq = 0.0
        equity_path[-1] = final_eq
    elif wiped_out:
        equity_path[-1] = 0.0

    # Enforce strict non-negativity and permanent zero after ruin
    equity_path = np.maximum(0.0, equity_path)
    ruin_mask = np.maximum.accumulate(equity_path <= 1e-12)
    equity_path = np.where(ruin_mask, 0.0, equity_path)
    wiped_out = bool(wiped_out or bool(ruin_mask[-1]))

    # Track true money drawdown including intermediate terminal unwind steps (always in [-100, 0])
    unwind_arr = np.asarray(unwind_equities, dtype=np.float64)
    full_eval_path = (
        np.concatenate([equity_path[:-1], unwind_arr])
        if len(unwind_arr) > 0 and not bool(ruin_mask[-1])
        else equity_path
    )
    full_eval_path = np.maximum(0.0, full_eval_path)
    full_ruin = np.maximum.accumulate(full_eval_path <= 1e-12)
    full_eval_path = np.where(full_ruin, 0.0, full_eval_path)
    running_peak = np.maximum.accumulate(np.maximum(init_cap, full_eval_path))
    dd_val = full_eval_path - running_peak
    dd_pct = np.where(running_peak > 0.0, (dd_val / running_peak) * 100.0, 0.0)
    dd_pct = np.clip(dd_pct, -100.0, 0.0)

    per_era_wallet_return_pct = np.where(
        open_era_equity > 1e-12,
        (round_pnls / np.maximum(open_era_equity, 1e-12)) * 100.0,
        0.0,
    )
    return {
        "equity_path": equity_path,
        "open_era_equity": open_era_equity,
        "round_pnls": round_pnls,
        "settled_round_pnls": settled_round_pnls,
        "per_era_wallet_return_pct": per_era_wallet_return_pct,
        "terminal_unwind_equities": unwind_arr,
        "money_drawdown_pct": float(dd_pct.min()),
        "max_drawdown_val": float(dd_val.min()),
        "worst_round": float(round_pnls.min()),
        "wiped_out": wiped_out,
    }


def _simulate_single_wallet_path(
    ret_arr: np.ndarray,
    start_capital: float,
    staking_mode: str = "compound",
    *,
    concurrent_rounds: float = CLASSIC_CONCURRENT_ROUNDS,
    settlement_rounds: int = CLASSIC_SETTLEMENT_ROUNDS,
    stake_fraction: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, float, float, float, bool]:
    """Simulate ONE continuous wallet with overlapping rounds (backward-compatible 6-tuple wrapper).

    Per-round stake = `(TVL / R) * stake_fraction` (`R = 64` daily Classic rounds -> `R_eff = 12.8`
    weekly-equivalent, or `R = 12` legacy integer weekly slots). Returns
    `(equity_curve, round_pnls, money_drawdown_pct, max_drawdown_val, worst_round, wiped_out)`.
    """
    det = _simulate_single_wallet_path_detailed(
        ret_arr,
        start_capital,
        staking_mode=staking_mode,
        concurrent_rounds=concurrent_rounds,
        settlement_rounds=settlement_rounds,
        stake_fraction=stake_fraction,
    )
    return (
        det["equity_path"],
        det["round_pnls"],
        float(det["money_drawdown_pct"]),
        float(det["max_drawdown_val"]),
        float(det["worst_round"]),
        bool(det["wiped_out"]),
    )


def _extract_path_drawdown_markers(eq_path: np.ndarray, start_cap: float) -> Dict[str, Any]:
    """Extract peak, worst-trough, drawdown %, and final balance markers for a single simulated wallet path."""
    arr = np.asarray(eq_path, dtype=np.float64).ravel()
    if len(arr) == 0:
        return {
            "equity_path": arr,
            "peak_idx": 0,
            "peak_val": float(start_cap),
            "trough_idx": 0,
            "trough_val": float(start_cap),
            "max_drawdown_pct": 0.0,
            "final_val": float(start_cap),
        }
    running_peak = np.maximum.accumulate(np.maximum(float(start_cap), arr))
    dd_pct = np.where(running_peak > 0.0, ((arr - running_peak) / running_peak) * 100.0, 0.0)
    dd_pct = np.clip(dd_pct, -100.0, 0.0)
    trough_idx = int(np.argmin(dd_pct))
    trough_val = float(arr[trough_idx])
    peak_slice = arr[: trough_idx + 1]
    if len(peak_slice) > 0 and float(np.max(peak_slice)) >= float(start_cap):
        peak_idx = int(np.argmax(peak_slice))
        peak_val = float(arr[peak_idx])
    else:
        peak_idx = 0
        peak_val = float(start_cap)
    return {
        "equity_path": arr,
        "peak_idx": peak_idx,
        "peak_val": peak_val,
        "trough_idx": trough_idx,
        "trough_val": trough_val,
        "max_drawdown_pct": float(dd_pct[trough_idx]),
        "final_val": float(arr[-1]),
    }


def _build_mc_plain_english_report(
    *,
    title: str,
    start_cap: float,
    median_final: float,
    p05_final: float,
    p95_final: float,
    prob_profit_pct: float,
    prob_ruin_pct: float,
    p95_dd_pct: float,
    n_sims: int,
    staking_mode: str,
    score_basis: str,
    prob_profit_se_pct: Optional[float] = None,
    mean_se_gbp: Optional[float] = None,
) -> Dict[str, str]:
    """Build plain-English verdict, drawdown explainer, and verdict-first summary lines for Monte Carlo output."""
    med_ret_pct = ((median_final - start_cap) / start_cap) * 100.0 if start_cap > 1e-12 else 0.0
    prob_loss_pct = max(0.0, 100.0 - prob_profit_pct)
    mode_label = "Compounding" if str(staking_mode).lower() == "compound" else "Constant Stake"
    is_flat = abs(median_final - start_cap) <= 1e-6 and prob_profit_pct <= 1e-6 and abs(p95_final - start_cap) <= 1e-6

    if is_flat:
        verdict_status = "flat"
        verdict_text = (
            f"VERDICT: Flat / NO active signal. Median finish £{median_final:,.2f} from £{start_cap:,.0f} start (+0.0%). "
            f"0.0% of {n_sims:,} simulated paths make money (model outputs a constant prediction)."
        )
    elif median_final < start_cap or prob_profit_pct < 50.0:
        verdict_status = "loss"
        verdict_text = (
            f"VERDICT: Median path LOSES money. Median finish £{median_final:,.2f} from £{start_cap:,.0f} start ({med_ret_pct:+.1f}%). "
            f"Only {prob_profit_pct:.1f}% of {n_sims:,} simulated paths finish above £{start_cap:,.0f} "
            f"({prob_loss_pct:.1f}% lose money). This model is NOT profitable on average in simulation."
        )
    else:
        verdict_status = "profit"
        verdict_text = (
            f"VERDICT: Median path MAKES money. Median finish £{median_final:,.2f} from £{start_cap:,.0f} start ({med_ret_pct:+.1f}%). "
            f"{prob_profit_pct:.1f}% of {n_sims:,} simulated paths finish above £{start_cap:,.0f} "
            f"({prob_loss_pct:.1f}% lose money)."
        )

    abs_dd = abs(p95_dd_pct)
    drawdown_line = (
        f"What drawdown means: 95% Worst Dip {p95_dd_pct:.2f}% means in 95% of paths the worst fall from peak was "
        f"{abs_dd:.2f}% or less — this is NOT the final loss."
    )
    se_tag = ""
    if prob_profit_se_pct is not None and np.isfinite(prob_profit_se_pct):
        se_tag = f" ±{float(prob_profit_se_pct):.1f}%"
    mean_se_tag = ""
    if mean_se_gbp is not None and np.isfinite(mean_se_gbp):
        mean_se_tag = f" | Mean SE: ±£{float(mean_se_gbp):.2f}"
    summary_line = (
        f"{title} [One-Wallet MC | {score_basis} | {mode_label}] | "
        f"P(Profit): {prob_profit_pct:.1f}%{se_tag} ({prob_loss_pct:.1f}% lose) | "
        f"Median (50th): £{median_final:,.2f} ({med_ret_pct:+.1f}%) | "
        f"5th Pct: £{p05_final:,.2f} | 95th Pct: £{p95_final:,.2f} | "
        f"95% Worst Dip: {p95_dd_pct:.2f}% | P(Ruin): {prob_ruin_pct:.1f}%{mean_se_tag}"
    )
    explainer_text = (
        "How to read Drawdown vs Final Balance (Plain English):\n"
        "  • Drawdown is the biggest peak-to-trough dip DURING the journey — NOT your final profit or loss.\n"
        "  • Worked example (Winning path with a drawdown): Start £1,000 -> rises to £1,200 peak -> dips to £1,100 "
        "(-8.3% drawdown from peak) -> recovers to £1,300. You still finish +£300 ABOVE £1,000 despite the dip.\n"
        "  • Worked example (Losing path with a small drawdown): Start £1,000 -> drifts down to £955 (-4.5% dip) "
        "and ends at £984.81. A small drawdown still finishes BELOW £1,000 if it never recovers.\n"
        "  • Median (50th) vs 95th percentile are DIFFERENT paths: Median = typical path; 95th = lucky top 5% of paths.\n"
        "  • One-Wallet MC: Simulates ONE continuous wallet from start to finish over the full validation period with no resets.\n"
        "  • Within-Window MC: Simulates separate, reset windows (e.g. rolling sub-period pots) — a different test that is never mixed with One-Wallet MC.\n"
        f"  • Sizing rule in this One-Wallet run: {mode_label}. "
        + (
            "Compounding resizes each round's stake as your wallet grows, so a path can climb very high, suffer a huge "
            "peak-to-trough drawdown (e.g. -91.8% from a high peak), and STILL finish above £1,000."
            if str(staking_mode).lower() == "compound"
            else "Constant Stake keeps each round's stake fixed at Start / R (no compounding)."
        )
    )
    return {
        "mc_verdict_status": verdict_status,
        "mc_verdict_text": verdict_text,
        "mc_drawdown_explanation_line": drawdown_line,
        "mc_summary_line": summary_line,
        "mc_explainer_text": explainer_text,
    }


def compute_afml_risk_adjusted_return(
    total_return_pct: float,
    *,
    hhi_pos: float = 0.0,
    hhi_neg: float = 0.0,
    strategy_fail_prob: float = 0.0,
    tuw_max_years: float = 0.0,
    lo_adjusted_sharpe: Optional[float] = None,
    numerai_sharpe: Optional[float] = None,
    dsr: Optional[float] = None,
    pbo_cscv: Optional[float] = None,
    corr_gap: Optional[float] = None,
) -> Dict[str, Any]:
    """Penalize raw staking return by AFML risk, autocorrelation, and overfitting diagnostics."""
    ret = float(total_return_pct) if np.isfinite(total_return_pct) else 0.0

    # 1. Lo (2002) autocorrelation inflation factor
    if (
        lo_adjusted_sharpe is not None
        and numerai_sharpe is not None
        and np.isfinite(lo_adjusted_sharpe)
        and np.isfinite(numerai_sharpe)
        and float(numerai_sharpe) > 1e-12
    ):
        lo_factor = float(np.clip(float(lo_adjusted_sharpe) / float(numerai_sharpe), 0.0, 1.0))
    else:
        lo_factor = 1.0

    # 2. Concentration penalty (AFML Ch. 14.5 HHI)
    hhi_sum = max(0.0, float(hhi_pos) if np.isfinite(hhi_pos) else 0.0) + max(
        0.0, float(hhi_neg) if np.isfinite(hhi_neg) else 0.0
    )
    hhi_factor = float(np.exp(-5.0 * hhi_sum))

    # 3. Strategy risk / failure probability penalty (AFML Ch. 15)
    fail_p = float(np.clip(float(strategy_fail_prob), 0.0, 1.0)) if np.isfinite(strategy_fail_prob) else 0.0
    fail_factor = max(0.0, 1.0 - fail_p)

    # 4. Time under water penalty (AFML Ch. 14.6)
    tuw_yrs = max(0.0, float(tuw_max_years)) if np.isfinite(tuw_max_years) else 0.0
    tuw_factor = 1.0 / (1.0 + tuw_yrs)

    # 5. Multiple-testing & train/val overfitting guardrails
    dsr_factor = float(np.clip(float(dsr), 0.0, 1.0)) if (dsr is not None and np.isfinite(dsr)) else 1.0
    pbo_factor = max(0.0, 1.0 - float(np.clip(float(pbo_cscv), 0.0, 1.0))) if (pbo_cscv is not None and np.isfinite(pbo_cscv)) else 1.0
    if corr_gap is not None and np.isfinite(corr_gap):
        gap_excess = max(0.0, float(corr_gap) - 0.05)
        gap_factor = float(np.exp(-5.0 * gap_excess))
    else:
        gap_factor = 1.0

    multiplier = float(np.clip(
        lo_factor * hhi_factor * fail_factor * tuw_factor * dsr_factor * pbo_factor * gap_factor,
        0.0,
        1.0,
    ))
    adj_ret = ret * multiplier if ret >= 0.0 else max(-100.0, ret * (2.0 - multiplier))
    overfit_flag = bool(
        (corr_gap is not None and np.isfinite(corr_gap) and float(corr_gap) > 0.10)
        or (dsr is not None and np.isfinite(dsr) and float(dsr) < 0.50)
        or (pbo_cscv is not None and np.isfinite(pbo_cscv) and float(pbo_cscv) > 0.25)
    )
    return {
        "afml_risk_multiplier": round(multiplier, 4),
        "risk_adjusted_return_pct": round(float(adj_ret), 2),
        "overfit_flag": overfit_flag,
    }


def _compute_wallet_risk_ratios(
    per_era_wallet_return_pct: np.ndarray,
    periods_per_year: float,
    risk_free_rate_annual: float,
) -> Tuple[float, float]:
    """Compute annualized Wallet Sharpe and Sortino ratios over per-era wallet return percentages."""
    returns_decimal = np.asarray(per_era_wallet_return_pct, dtype=np.float64).ravel() / 100.0
    returns_decimal = returns_decimal[np.isfinite(returns_decimal)]
    if len(returns_decimal) < 2:
        return 0.0, 0.0
    risk_free_per_period = (1.0 + risk_free_rate_annual) ** (1.0 / periods_per_year) - 1.0
    excess_returns = returns_decimal - risk_free_per_period
    excess_std = float(np.std(excess_returns, ddof=1))
    wallet_sharpe_ann = float((np.mean(excess_returns) / excess_std) * np.sqrt(periods_per_year)) if excess_std > 1e-12 else 0.0
    downside_deviation = float(np.sqrt(np.mean(np.minimum(0.0, excess_returns) ** 2)))
    if downside_deviation > 1e-12:
        wallet_sortino_ann = float((np.mean(excess_returns) / downside_deviation) * np.sqrt(periods_per_year))
    else:
        mean_excess = float(np.mean(excess_returns))
        wallet_sortino_ann = 0.0 if abs(mean_excess) <= 1e-12 else float(np.sign(mean_excess) * 10.0)
    return wallet_sharpe_ann, wallet_sortino_ann


def _compute_round_payoff_asymmetry(round_pnls_gbp: np.ndarray) -> Dict[str, float]:
    """Compute win rate, average win/loss, profit factor, and £ expectancy per round."""
    clean_pnls = np.asarray(round_pnls_gbp, dtype=np.float64).ravel()
    clean_pnls = clean_pnls[np.isfinite(clean_pnls)]
    if len(clean_pnls) == 0:
        return {"win_rate_pct": 0.0, "avg_win_gbp": 0.0, "avg_loss_gbp": 0.0, "profit_factor": 0.0, "expectancy_gbp_per_round": 0.0}
    winning_pnls = clean_pnls[clean_pnls > 0.0]
    losing_pnls = clean_pnls[clean_pnls < 0.0]
    gross_wins = float(np.sum(winning_pnls)) if len(winning_pnls) else 0.0
    gross_losses = abs(float(np.sum(losing_pnls))) if len(losing_pnls) else 0.0
    profit_factor = float(gross_wins / gross_losses) if gross_losses > 1e-12 else (99.99 if gross_wins > 0.0 else 0.0)
    return {
        "win_rate_pct": round(float(len(winning_pnls) / len(clean_pnls) * 100.0), 2),
        "avg_win_gbp": round(float(np.mean(winning_pnls)) if len(winning_pnls) else 0.0, 2),
        "avg_loss_gbp": round(float(np.mean(losing_pnls)) if len(losing_pnls) else 0.0, 2),
        "profit_factor": round(min(profit_factor, 99.99), 3),
        "expectancy_gbp_per_round": round(float(np.mean(clean_pnls)), 2),
    }


def compute_wallet_performance_metrics(
    *,
    start_capital: float,
    end_capital: float,
    round_pnls_gbp: np.ndarray,
    per_era_wallet_return_pct: np.ndarray,
    money_drawdown_pct: float,
    n_eras: int,
    periods_per_year: float = 52.0,
    risk_free_rate_annual: float = DEFAULT_RISK_FREE_RATE_ANNUAL,
) -> Dict[str, Any]:
    """Controller computing CAGR, 4%/yr cash hurdle comparison, Wallet Sharpe/Sortino, Calmar, payoff stats, and sanity flag."""
    start_capital_clean = max(1e-9, float(start_capital))
    end_capital_clean = max(0.0, float(end_capital))
    era_count = max(0, int(n_eras))
    annual_periods = max(1.0, float(periods_per_year))
    validation_years = float(era_count) / annual_periods if era_count > 0 else 0.0
    annual_risk_free = max(0.0, float(risk_free_rate_annual))
    risk_free_end_capital = start_capital_clean * ((1.0 + annual_risk_free) ** validation_years) if validation_years > 0.0 else start_capital_clean
    cagr_pct = 0.0 if validation_years <= 0.0 else (-100.0 if end_capital_clean <= 0.0 else float(((end_capital_clean / start_capital_clean) ** (1.0 / validation_years) - 1.0) * 100.0))
    wallet_sharpe_ann, wallet_sortino_ann = _compute_wallet_risk_ratios(per_era_wallet_return_pct, annual_periods, annual_risk_free)
    abs_drawdown = abs(float(money_drawdown_pct))
    calmar_ratio = float(cagr_pct / abs_drawdown) if abs_drawdown > 1e-6 else (float(cagr_pct) if abs(cagr_pct) > 1e-6 else 0.0)
    payoff_stats = _compute_round_payoff_asymmetry(round_pnls_gbp)
    cagr_sanity_flag = bool(cagr_pct > float(UNREALISTIC_CAGR_WARNING_PCT))
    cagr_sanity_note = (
        f"[SANITY WARNING] Simulated CAGR ({cagr_pct:+.1f}%/yr) exceeds {UNREALISTIC_CAGR_WARNING_PCT:.0f}%/yr ceiling — "
        "check for un-haircutted 1-model BMC proxy inflation, raw CORR vs NCORR gap, or look-ahead leakage."
        if cagr_sanity_flag
        else "Within realistic live return range."
    )
    return {
        "n_eras": era_count,
        "validation_years": round(validation_years, 2),
        "cagr_pct": round(cagr_pct, 2),
        "risk_free_rate_annual": round(annual_risk_free, 4),
        "risk_free_end_capital_gbp": round(risk_free_end_capital, 2),
        "excess_over_risk_free_gbp": round(end_capital_clean - risk_free_end_capital, 2),
        "excess_cagr_pct": round(cagr_pct - (annual_risk_free * 100.0), 2),
        "wallet_sharpe_ann": round(wallet_sharpe_ann, 3),
        "wallet_sortino_ann": round(wallet_sortino_ann, 3),
        "calmar_ratio": round(calmar_ratio, 3),
        **payoff_stats,
        "cagr_sanity_flag": cagr_sanity_flag,
        "cagr_sanity_note": cagr_sanity_note,
    }


def _simulate_attribution_stage(
    per_era_corr: pd.Series,
    *,
    stage_basis: StakingBasis,
    per_era_mmc: Optional[pd.Series],
    per_era_fnc: Optional[pd.Series],
    mmc_is_proxy: bool,
    neutral_churn: Optional[Union[float, pd.Series]],
    total_capital: float,
    era_dates: Optional[Union[pd.Series, Mapping[Any, Any]]],
    stake_fraction: float,
    friction_pct: float,
) -> float:
    """Run one waterfall attribution stage and return its ending wallet capital in £."""
    result = simulate_variant_pnl(
        per_era_corr,
        basis=stage_basis,
        per_era_mmc=per_era_mmc,
        per_era_fnc=per_era_fnc,
        mmc_is_proxy=mmc_is_proxy,
        total_capital=total_capital,
        era_dates=era_dates,
        neutral_churn=neutral_churn,
        stake_fraction=stake_fraction,
        round_trip_friction_pct=friction_pct,
    )
    return float(result["end_capital"])


def compute_staking_pnl_attribution(
    per_era_corr: pd.Series,
    *,
    basis: StakingBasis = DEFAULT_HEADLINE_STAKING_BASIS,
    per_era_mmc: Optional[pd.Series] = None,
    per_era_fnc: Optional[pd.Series] = None,
    mmc_is_proxy: bool = True,
    neutral_churn: Optional[Union[float, pd.Series]] = None,
    total_capital: float = DEFAULT_START_CAPITAL_GBP,
    era_dates: Optional[Union[pd.Series, Mapping[Any, Any]]] = None,
    round_trip_friction_pct: Optional[float] = None,
    stake_fraction: float = 1.0,
) -> Dict[str, Any]:
    """Controller decomposing total staking £ profit into exact additive waterfall components."""
    effective_friction_pct = float(basis.round_trip_friction_pct if round_trip_friction_pct is None else round_trip_friction_pct)
    constant_corr_basis = dataclass_replace(basis, mmc_haircut=0.0, use_mmc=False, staking_mode="constant", round_trip_friction_pct=0.0, label="const_corr")
    constant_corr_mmc_basis = dataclass_replace(basis, staking_mode="constant", round_trip_friction_pct=0.0, label="const_corr_mmc")
    compounding_clean_basis = dataclass_replace(basis, round_trip_friction_pct=0.0, label="comp_clean")
    shared = dict(per_era_fnc=per_era_fnc, total_capital=total_capital, era_dates=era_dates, stake_fraction=stake_fraction)

    end_corr = _simulate_attribution_stage(per_era_corr, stage_basis=constant_corr_basis, per_era_mmc=None, mmc_is_proxy=False, neutral_churn=None, friction_pct=0.0, **shared)
    end_mmc = _simulate_attribution_stage(per_era_corr, stage_basis=constant_corr_mmc_basis, per_era_mmc=per_era_mmc, mmc_is_proxy=mmc_is_proxy, neutral_churn=None, friction_pct=0.0, **shared)
    end_comp = _simulate_attribution_stage(per_era_corr, stage_basis=compounding_clean_basis, per_era_mmc=per_era_mmc, mmc_is_proxy=mmc_is_proxy, neutral_churn=None, friction_pct=0.0, **shared)
    end_churn = _simulate_attribution_stage(per_era_corr, stage_basis=compounding_clean_basis, per_era_mmc=per_era_mmc, mmc_is_proxy=mmc_is_proxy, neutral_churn=neutral_churn, friction_pct=0.0, **shared)
    end_final = _simulate_attribution_stage(per_era_corr, stage_basis=basis, per_era_mmc=per_era_mmc, mmc_is_proxy=mmc_is_proxy, neutral_churn=neutral_churn, friction_pct=effective_friction_pct, **shared)

    start_cap = float(total_capital)
    components = {
        "corr_linear_gbp": end_corr - start_cap,
        "mmc_linear_gbp": end_mmc - end_corr,
        "compounding_and_clip_gbp": end_comp - end_mmc,
        "churn_impact_gbp": end_churn - end_comp,
        "friction_impact_gbp": end_final - end_churn,
    }
    attribution_table = pd.DataFrame([
        {"component": "1. Starting Capital", "amount_gbp": round(start_cap, 2), "cumulative_gbp": round(start_cap, 2)},
        {"component": "2. CORR / NCORR-Proxy Edge (Linear)", "amount_gbp": round(components["corr_linear_gbp"], 2), "cumulative_gbp": round(end_corr, 2)},
        {"component": "3. MMC / BMC-Proxy Edge (Linear)", "amount_gbp": round(components["mmc_linear_gbp"], 2), "cumulative_gbp": round(end_mmc, 2)},
        {"component": "4. Compounding & Clipping Interaction", "amount_gbp": round(components["compounding_and_clip_gbp"], 2), "cumulative_gbp": round(end_comp, 2)},
        {"component": "5. R1399 Neutral Churn Penalty", "amount_gbp": round(components["churn_impact_gbp"], 2), "cumulative_gbp": round(end_churn, 2)},
        {"component": f"6. Entry/Exit Spread Friction ({effective_friction_pct:g}%)", "amount_gbp": round(components["friction_impact_gbp"], 2), "cumulative_gbp": round(end_final, 2)},
        {"component": "7. Net Ending Wallet", "amount_gbp": round(end_final - start_cap, 2), "cumulative_gbp": round(end_final, 2)},
    ])
    return {"start_capital_gbp": start_cap, **components, "total_profit_gbp": end_final - start_cap, "end_capital_gbp": end_final, "attribution_table": attribution_table, "basis_label": str(basis.label)}


def simulate_stake_pnl(
    per_era_corr: pd.Series,
    per_era_mmc: Optional[pd.Series] = None,
    *,
    per_era_ncorr: Optional[pd.Series] = None,
    per_era_nmmc: Optional[pd.Series] = None,
    per_era_fnc: Optional[pd.Series] = None,
    use_fnc_as_ncorr: bool = False,
    mmc_is_proxy: bool = False,
    total_capital: Optional[float] = None,
    initial_stake: float = 1000.0,
    concurrent_rounds: float = CLASSIC_CONCURRENT_ROUNDS,
    settlement_rounds: int = CLASSIC_SETTLEMENT_ROUNDS,
    corr_weight: Optional[float] = None,
    mmc_weight: Optional[float] = None,
    payout_factor: Union[float, pd.Series] = 1.0,
    clip_min: Optional[float] = None,
    clip_max: Optional[float] = None,
    neutral_churn: Optional[Union[float, pd.Series]] = None,
    churn_penalty: Optional[Union[float, pd.Series]] = None,
    payout_rule: str = "auto",
    staking_mode: str = "compound",
    stride: int = 1,
    nmr_gbp_rate: Optional[float] = None,
    nmr_gbp_prices: Optional[pd.Series] = None,
    corr_multiplier: Optional[float] = None,
    era_dates: Optional[Union[pd.Series, Mapping[Any, Any]]] = None,
    round_configs: Optional[Mapping[Any, Mapping[str, Any]]] = None,
    risk_diagnostics: Optional[Mapping[str, Any]] = None,
    stake_fraction: float = 1.0,
    round_trip_friction_pct: float = 0.0,
    risk_free_rate_annual: float = DEFAULT_RISK_FREE_RATE_ANNUAL,
    periods_per_year: float = 52.0,
    simulation_contract: Optional[str] = None,
) -> Dict[str, Any]:
    """One-wallet Numerai Classic overlapping-rounds staking simulator (no window resets, no margin).

    - Starts with one wallet at `total_capital` (default £1,000, or `initial_stake` alias).
    - Sizes each weekly round at `(TVL / R) * stake_fraction` (`R = 64` daily Classic rounds ->
      `R_eff = 12.8` velocity-matched weekly rounds, or `R = 12` legacy integer weekly slots). Locked
      capital stays locked for `settlement_rounds` (~60 trading days = 12 weekly eras) and cannot be reused.
    - Optional `round_trip_friction_pct` deducts half at entry (GBP->NMR buy spread) and half at exit
      (NMR->GBP sell spread); defaults to `0.0` for frictionless reference comparisons.
    - Supports per-round official NumerAPI `round_configs` overrides (`roundScoreConfigs`), FNC as an explicit
      `NCORR proxy`, and era-/date-accurate Classic rules (`Pre-1393`, `R1393+`, `R1399+` churn).
    - Keeps NMR and GBP separate: simulates staking in NMR, marks equity to market via `nmr_gbp_prices`
      and converts realized round PnL using settlement-week FX (`t + settlement_rounds`).
    - Exposes `open_era_equity`, `per_era_wallet_return_pct` (free of initial flatline & terminal 12x unwind
      cliff), `settled_round_pnls_gbp`, `terminal_unwind_curve`, and risk-free cash hurdle metrics.
    """
    start_cap_gbp = max(0.0, float(total_capital if total_capital is not None else initial_stake))
    eff_stake_frac = float(np.clip(stake_fraction, 0.0, 1.0))
    clean_friction_pct = float(np.clip(round_trip_friction_pct, 0.0, 50.0))
    half_fric = 0.5 * clean_friction_pct / 100.0
    clean_mode = str(staking_mode or "compound").strip().lower()
    if clean_mode not in ("compound", "constant"):
        raise ValueError(f"staking_mode must be 'compound' or 'constant', got {staking_mode!r}")
    r_val = float(concurrent_rounds)
    r_out: Union[int, float] = int(round(r_val)) if abs(r_val - round(r_val)) < 1e-9 else round(r_val, 3)

    era_returns, meta = _compute_clipped_era_returns(
        per_era_corr,
        per_era_mmc=per_era_mmc,
        per_era_ncorr=per_era_ncorr,
        per_era_nmmc=per_era_nmmc,
        per_era_fnc=per_era_fnc,
        use_fnc_as_ncorr=use_fnc_as_ncorr,
        mmc_is_proxy=mmc_is_proxy,
        corr_weight=corr_weight,
        mmc_weight=mmc_weight,
        payout_factor=payout_factor,
        clip_min=clip_min,
        clip_max=clip_max,
        neutral_churn=neutral_churn,
        churn_penalty=churn_penalty,
        payout_rule=payout_rule,
        stride=stride,
        corr_multiplier=corr_multiplier,
        era_dates=era_dates,
        round_configs=round_configs,
    )

    contract_text = simulation_contract or (
        f"Weekly-era single-wallet simulation (R={r_out}, lock={int(settlement_rounds)}e, "
        f"mode={clean_mode}, rule={payout_rule}, GBP constant-FX unless FX supplied)"
    )

    if len(era_returns) == 0:
        empty_series = pd.Series(dtype=np.float64)
        empty_perf = compute_wallet_performance_metrics(
            start_capital=start_cap_gbp,
            end_capital=start_cap_gbp,
            round_pnls_gbp=np.empty(0, dtype=np.float64),
            per_era_wallet_return_pct=np.empty(0, dtype=np.float64),
            money_drawdown_pct=0.0,
            n_eras=0,
            periods_per_year=periods_per_year,
            risk_free_rate_annual=risk_free_rate_annual,
        )
        return {
            "start_capital": start_cap_gbp,
            "end_capital": start_cap_gbp,
            "total_profit": 0.0,
            "total_return_pct": 0.0,
            **empty_perf,
            "worst_round": 0.0,
            "worst_round_gbp": 0.0,
            "money_drawdown_pct": 0.0,
            "max_drawdown_gbp": 0.0,
            "start_nmr": start_cap_gbp,
            "end_nmr": start_cap_gbp,
            "profit_nmr": 0.0,
            "max_drawdown_nmr": 0.0,
            "worst_round_nmr": 0.0,
            "fx_status": "no eras",
            "simulation_contract": contract_text,
            "final_stake": start_cap_gbp,
            "net_profit": 0.0,
            "worst_era_gbp": 0.0,
            "committed_capital": start_cap_gbp,
            "concurrent_rounds": r_out,
            "settlement_rounds": int(settlement_rounds),
            "per_round_stake_initial": start_cap_gbp * eff_stake_frac / max(1.0, r_val),
            "stake_fraction": eff_stake_frac,
            "round_trip_friction_pct": clean_friction_pct,
            "friction_cost_gbp": 0.0,
            "staking_mode": clean_mode,
            "wiped_out": False,
            **meta,
            "round_returns": empty_series,
            "round_pnls_gbp": empty_series,
            "settled_round_pnls_gbp": empty_series,
            "open_era_equity": empty_series,
            "per_era_wallet_return_pct": empty_series,
            "terminal_unwind_curve": empty_series,
            "equity_curve": empty_series,
            "equity_curve_nmr": empty_series,
            "drawdown_pct_series": empty_series,
        }

    ret_arr = era_returns.to_numpy(dtype=np.float64)
    idx = era_returns.index

    # Separate NMR staking from GBP conversion (deduct entry half-spread when acquiring NMR)
    deployable_cap_gbp = start_cap_gbp * (1.0 - half_fric)
    fx_arr: Optional[np.ndarray] = None
    if nmr_gbp_prices is not None and len(nmr_gbp_prices) > 0:
        fx_aligned = (
            pd.Series(nmr_gbp_prices, dtype=np.float64)
            .dropna()
            .sort_index()
            .reindex(idx)
            .ffill()
            .bfill()
        )
        if len(fx_aligned) == len(idx) and not fx_aligned.isna().any() and float(fx_aligned.to_numpy()[0]) > 0.0:
            fx_arr = fx_aligned.to_numpy(dtype=np.float64)

    if fx_arr is not None:
        start_fx = float(fx_arr[0])
        start_nmr = deployable_cap_gbp / start_fx
        fx_status = f"live NMR/GBP series (start £{start_fx:.2f}/NMR, end £{float(fx_arr[-1]):.2f}/NMR)"
    elif nmr_gbp_rate is not None and float(nmr_gbp_rate) > 0.0:
        fixed_fx = float(nmr_gbp_rate)
        start_nmr = deployable_cap_gbp / fixed_fx
        fx_arr = np.full(len(idx), fixed_fx, dtype=np.float64)
        fx_status = f"fixed FX (£{fixed_fx:.2f}/NMR; converted at end)"
    else:
        start_nmr = deployable_cap_gbp
        fx_arr = np.ones(len(idx), dtype=np.float64)
        fx_status = "no NMR/GBP FX series provided (constant-FX GBP-equivalent)"

    det = _simulate_single_wallet_path_detailed(
        ret_arr,
        start_nmr,
        staking_mode=clean_mode,
        concurrent_rounds=r_val,
        settlement_rounds=settlement_rounds,
        stake_fraction=eff_stake_frac,
    )
    eq_nmr = det["equity_path"]
    open_eq_nmr = det["open_era_equity"]
    round_pnls_nmr = det["round_pnls"]
    settled_pnls_nmr = det["settled_round_pnls"]
    unwind_eq_nmr = det["terminal_unwind_equities"]
    nmr_dd_pct = float(det["money_drawdown_pct"])
    max_dd_nmr = float(det["max_drawdown_val"])
    worst_round_nmr = float(det["worst_round"])
    wiped_out = bool(det["wiped_out"])

    eq_gbp = np.maximum(0.0, eq_nmr * fx_arr * (1.0 - half_fric))
    open_eq_gbp = np.maximum(0.0, open_eq_nmr * fx_arr * (1.0 - half_fric))
    friction_cost_gbp = (start_cap_gbp * half_fric) + (float(eq_nmr[-1] * fx_arr[-1]) * half_fric)
    # Convert realized round PnL at settlement-week FX (t + settlement_rounds) rather than open-week FX
    settle_lag = max(1, int(settlement_rounds))
    settle_fx_idx = np.minimum(len(fx_arr) - 1, np.arange(len(fx_arr), dtype=np.int64) + settle_lag)
    round_pnls_gbp = round_pnls_nmr * fx_arr[settle_fx_idx]
    settled_fx_ext = np.concatenate([fx_arr, np.full(settle_lag, float(fx_arr[-1]), dtype=np.float64)])
    settled_pnls_gbp = settled_pnls_nmr * settled_fx_ext[: len(settled_pnls_nmr)]
    unwind_gbp = np.maximum(0.0, unwind_eq_nmr * float(fx_arr[-1]) * (1.0 - half_fric))
    per_era_wallet_ret_pct = np.where(
        open_eq_gbp > 1e-12,
        (round_pnls_gbp / np.maximum(open_eq_gbp, 1e-12)) * 100.0,
        0.0,
    )

    # Wallet drawdown in GBP (always in [-100, 0]; incorporate unwind drawdown when FX is constant)
    running_peak_gbp = np.maximum.accumulate(np.maximum(start_cap_gbp, eq_gbp))
    dd_gbp_arr = eq_gbp - running_peak_gbp
    dd_pct_arr = np.where(running_peak_gbp > 0.0, (dd_gbp_arr / np.maximum(running_peak_gbp, 1e-12)) * 100.0, 0.0)
    dd_pct_arr = np.clip(dd_pct_arr, -100.0, 0.0)

    end_cap_gbp = float(eq_gbp[-1])
    total_profit_gbp = end_cap_gbp - start_cap_gbp
    total_return_pct = (total_profit_gbp / start_cap_gbp) * 100.0 if start_cap_gbp > 1e-12 else 0.0
    const_fx = bool(np.allclose(fx_arr, fx_arr[0]))
    money_dd_pct = float(min(float(dd_pct_arr.min()), float(nmr_dd_pct))) if const_fx else float(dd_pct_arr.min())
    max_dd_gbp = float(min(float(dd_gbp_arr.min()), float(max_dd_nmr * fx_arr[0]))) if const_fx else float(dd_gbp_arr.min())
    worst_round_gbp = float(round_pnls_gbp.min())

    end_nmr = float(eq_nmr[-1])
    profit_nmr = end_nmr - start_nmr

    perf_metrics = compute_wallet_performance_metrics(
        start_capital=start_cap_gbp,
        end_capital=end_cap_gbp,
        round_pnls_gbp=round_pnls_gbp,
        per_era_wallet_return_pct=per_era_wallet_ret_pct,
        money_drawdown_pct=money_dd_pct,
        n_eras=len(idx),
        periods_per_year=periods_per_year,
        risk_free_rate_annual=risk_free_rate_annual,
    )

    risk_adj = (
        compute_afml_risk_adjusted_return(
            total_return_pct,
            hhi_pos=float(risk_diagnostics.get("hhi_pos", 0.0)),
            hhi_neg=float(risk_diagnostics.get("hhi_neg", 0.0)),
            strategy_fail_prob=float(risk_diagnostics.get("strategy_fail_prob", 0.0)),
            tuw_max_years=float(risk_diagnostics.get("tuw_max_years", 0.0)),
            lo_adjusted_sharpe=risk_diagnostics.get("lo_adjusted_sharpe"),
            numerai_sharpe=risk_diagnostics.get("numerai_sharpe"),
            dsr=risk_diagnostics.get("dsr"),
            pbo_cscv=risk_diagnostics.get("pbo_cscv"),
            corr_gap=risk_diagnostics.get("corr_gap"),
        )
        if risk_diagnostics is not None
        else {"afml_risk_multiplier": 1.0, "risk_adjusted_return_pct": round(float(total_return_pct), 2), "overfit_flag": False}
    )

    return {
        "start_capital": start_cap_gbp,
        "end_capital": end_cap_gbp,
        "total_profit": total_profit_gbp,
        "total_return_pct": total_return_pct,
        **perf_metrics,
        **risk_adj,
        "worst_round": worst_round_gbp,
        "worst_round_gbp": worst_round_gbp,
        "money_drawdown_pct": money_dd_pct,
        "max_drawdown_gbp": max_dd_gbp,
        "start_nmr": start_nmr,
        "end_nmr": end_nmr,
        "profit_nmr": profit_nmr,
        "max_drawdown_nmr": float(max_dd_nmr),
        "worst_round_nmr": float(worst_round_nmr),
        "fx_status": fx_status,
        "simulation_contract": contract_text,
        # Backwards-compatible scalar keys (strictly one-wallet values)
        "final_stake": end_cap_gbp,
        "net_profit": total_profit_gbp,
        "worst_era_gbp": worst_round_gbp,
        "committed_capital": start_cap_gbp,
        "concurrent_rounds": r_out,
        "settlement_rounds": int(settlement_rounds),
        "per_round_stake_initial": start_cap_gbp * eff_stake_frac / max(1.0, r_val),
        "stake_fraction": eff_stake_frac,
        "round_trip_friction_pct": clean_friction_pct,
        "friction_cost_gbp": round(float(friction_cost_gbp), 2),
        "staking_mode": clean_mode,
        "wiped_out": bool(wiped_out),
        **meta,
        "round_returns": era_returns,
        "round_pnls_gbp": pd.Series(round_pnls_gbp, index=idx, dtype=np.float64, name="round_pnl_gbp"),
        "settled_round_pnls_gbp": pd.Series(settled_pnls_gbp, dtype=np.float64, name="settled_round_pnl_gbp"),
        "open_era_equity": pd.Series(open_eq_gbp, index=idx, dtype=np.float64, name="open_era_equity_gbp"),
        "per_era_wallet_return_pct": pd.Series(per_era_wallet_ret_pct, index=idx, dtype=np.float64, name="per_era_wallet_return_pct"),
        "terminal_unwind_curve": pd.Series(unwind_gbp, dtype=np.float64, name="terminal_unwind_gbp"),
        "equity_curve": pd.Series(eq_gbp, index=idx, dtype=np.float64, name="wallet_gbp"),
        "equity_curve_nmr": pd.Series(eq_nmr, index=idx, dtype=np.float64, name="wallet_nmr"),
        "drawdown_pct_series": pd.Series(dd_pct_arr, index=idx, dtype=np.float64, name="money_drawdown_pct"),
    }


def _pick_representative_mc_path(
    candidate_indices: np.ndarray,
    final_wallets: np.ndarray,
    sim_paths: np.ndarray,
    sim_rets: np.ndarray,
    start_cap: float,
    *,
    retain_paths: bool,
    staking_mode: str,
    concurrent_rounds: float,
    settlement_rounds: int,
    stake_fraction: float = 1.0,
) -> Optional[Dict[str, Any]]:
    """Select the median-outcome path from `candidate_indices` and extract its drawdown markers."""
    if len(candidate_indices) == 0:
        return None
    med_target = float(np.median(final_wallets[candidate_indices]))
    pick_idx = int(candidate_indices[int(np.argmin(np.abs(final_wallets[candidate_indices] - med_target)))])
    if retain_paths:
        eq_path = sim_paths[pick_idx]
    else:
        eq_path, _, _, _, _, _ = _simulate_single_wallet_path(
            sim_rets[pick_idx],
            start_cap,
            staking_mode=staking_mode,
            concurrent_rounds=concurrent_rounds,
            settlement_rounds=settlement_rounds,
            stake_fraction=stake_fraction,
        )
    return _extract_path_drawdown_markers(eq_path, start_cap)


def simulate_variant_pnl(
    per_era_corr: pd.Series,
    basis: StakingBasis = DEFAULT_HEADLINE_STAKING_BASIS,
    *,
    per_era_mmc: Optional[pd.Series] = None,
    per_era_fnc: Optional[pd.Series] = None,
    mmc_is_proxy: bool = False,
    total_capital: float = DEFAULT_START_CAPITAL_GBP,
    era_dates: Optional[Union[pd.Series, Mapping[Any, Any]]] = None,
    round_configs: Optional[Mapping[Any, Mapping[str, Any]]] = None,
    neutral_churn: Optional[Union[float, pd.Series]] = None,
    nmr_gbp_rate: Optional[float] = None,
    nmr_gbp_prices: Optional[pd.Series] = None,
    stake_fraction: float = 1.0,
    round_trip_friction_pct: Optional[float] = None,
) -> Dict[str, Any]:
    """Single-entry-point staking simulator driven by a `StakingBasis` contract."""
    eff_mmc: Optional[pd.Series] = None
    eff_haircut = float(basis.mmc_haircut)
    if basis.use_mmc and per_era_mmc is not None:
        raw_mmc = pd.Series(per_era_mmc, dtype=np.float64)
        if len(raw_mmc.dropna()) > 0:
            applied_hc = eff_haircut if (mmc_is_proxy or not bool(getattr(basis, "apply_haircut_to_proxy_only", False))) else 1.0
            eff_mmc = raw_mmc * applied_hc
            eff_mmc.name = "bmc_proxy" if mmc_is_proxy else "mmc"
            eff_haircut = applied_hc

    eff_fric = float(
        getattr(basis, "round_trip_friction_pct", 0.0)
        if round_trip_friction_pct is None
        else round_trip_friction_pct
    )
    res = simulate_stake_pnl(
        per_era_corr,
        per_era_mmc=eff_mmc,
        per_era_fnc=per_era_fnc,
        use_fnc_as_ncorr=bool(getattr(basis, "use_fnc_as_ncorr", False)),
        mmc_is_proxy=bool(mmc_is_proxy and eff_mmc is not None),
        total_capital=total_capital,
        concurrent_rounds=float(basis.concurrent_rounds),
        settlement_rounds=int(basis.settlement_rounds),
        payout_factor=float(basis.payout_factor),
        payout_rule=str(basis.payout_rule),
        staking_mode=str(basis.staking_mode),
        era_dates=era_dates,
        round_configs=round_configs,
        neutral_churn=neutral_churn,
        nmr_gbp_rate=nmr_gbp_rate,
        nmr_gbp_prices=nmr_gbp_prices,
        stake_fraction=stake_fraction,
        round_trip_friction_pct=eff_fric,
        risk_free_rate_annual=float(getattr(basis, "risk_free_rate_annual", DEFAULT_RISK_FREE_RATE_ANNUAL)),
        simulation_contract=str(getattr(basis, "simulation_contract", "")),
    )
    res["pnl_basis"] = str(basis.label)
    res["payout_rule"] = str(basis.payout_rule)
    res["payout_factor"] = float(basis.payout_factor)
    res["mmc_haircut"] = float(eff_haircut)
    return res


def _compute_per_era_contrib_arrays(
    y_arr: np.ndarray,
    preds_arr: np.ndarray,
    ref_arr: np.ndarray,
    eras_arr: np.ndarray,
    unique_eras: np.ndarray,
    era_indices: Sequence[np.ndarray],
) -> pd.Series:
    """Compute per-era `correlation_contribution` against a reference benchmark/meta vector for permutation null checks."""
    out_vals: List[float] = []
    out_idx: List[Any] = []
    for era_val, idxs in zip(unique_eras, era_indices):
        if len(idxs) < 5:
            continue
        p_e = preds_arr[idxs]
        r_e = ref_arr[idxs]
        y_e = y_arr[idxs]
        mask = np.isfinite(p_e) & np.isfinite(r_e) & np.isfinite(y_e)
        if int(np.sum(mask)) < 5:
            continue
        try:
            s_val = correlation_contribution(
                pd.DataFrame({"prediction": p_e[mask]}),
                pd.Series(r_e[mask]),
                pd.Series(y_e[mask]),
            )
            c_num = float(s_val["prediction"]) if isinstance(s_val, pd.Series) else float(s_val)
            if np.isfinite(c_num):
                out_vals.append(c_num)
                out_idx.append(era_val)
        except Exception:
            continue
    return pd.Series(out_vals, index=out_idx, dtype=np.float64, name="bmc_proxy")


def _run_single_staking_null_perm(
    seed: int,
    *,
    era_indices: Sequence[np.ndarray],
    unique_eras: np.ndarray,
    preds_arr: np.ndarray,
    y_arr: np.ndarray,
    eras_arr: np.ndarray,
    basis: StakingBasis,
    total_capital: float,
    era_dates: Optional[Union[pd.Series, Mapping[Any, Any]]],
    ref_arr: Optional[np.ndarray] = None,
    mmc_is_proxy: bool = True,
) -> Tuple[float, float]:
    """Run one within-era prediction permutation and return `(end_capital, per_era_mean_return_pct)`."""
    rng = np.random.default_rng(int(seed))
    shuf_all = np.empty_like(preds_arr)
    for idx in era_indices:
        shuf_all[idx] = rng.permutation(preds_arr[idx])
    corr_s = compute_per_era_numerai_corr(y_arr, shuf_all, eras=eras_arr)
    shuf_mmc: Optional[pd.Series] = None
    if basis.use_mmc and ref_arr is not None and len(ref_arr) == len(preds_arr):
        shuf_mmc = _compute_per_era_contrib_arrays(y_arr, shuf_all, ref_arr, eras_arr, unique_eras, era_indices)
    pnl = simulate_variant_pnl(
        corr_s,
        basis=basis,
        per_era_mmc=shuf_mmc,
        mmc_is_proxy=bool(mmc_is_proxy and shuf_mmc is not None),
        total_capital=total_capital,
        era_dates=era_dates,
    )
    end_cap = float(pnl["end_capital"])
    n_e = max(1, len(unique_eras))
    era_ret = -100.0 if end_cap <= 0.0 else ((end_cap / max(total_capital, 1e-9)) ** (1.0 / float(n_e)) - 1.0) * 100.0
    return end_cap, float(era_ret)


def compute_staking_null(
    preds: Union[pd.Series, np.ndarray],
    y: Union[pd.Series, np.ndarray],
    eras: Union[pd.Series, np.ndarray],
    *,
    basis: StakingBasis = DEFAULT_HEADLINE_STAKING_BASIS,
    total_capital: float = DEFAULT_START_CAPITAL_GBP,
    era_dates: Optional[Union[pd.Series, Mapping[Any, Any]]] = None,
    ref_signal: Optional[Union[pd.Series, np.ndarray]] = None,
    mmc_is_proxy: bool = True,
    n_perm: int = 50,
    random_state: int = 42,
    n_jobs: int = 4,
) -> Dict[str, Any]:
    """Compute within-era permutation null distribution of simulated staking £ (including optional shuffled BMC/MMC variance)."""
    preds_arr = np.asarray(preds, dtype=np.float64).ravel()
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    eras_arr = np.asarray(eras).ravel()
    ref_arr: Optional[np.ndarray] = None
    if ref_signal is not None:
        raw_ref = np.asarray(ref_signal, dtype=np.float64).ravel()
        if len(raw_ref) == len(preds_arr):
            ref_arr = raw_ref
    valid = np.isfinite(preds_arr) & np.isfinite(y_arr)
    preds_arr, y_arr, eras_arr = preds_arr[valid], y_arr[valid], eras_arr[valid]
    if ref_arr is not None:
        ref_arr = ref_arr[valid]
    if len(preds_arr) == 0:
        return {
            "null_mean_end_capital": float(total_capital),
            "null_std_end_capital": 0.0,
            "null_p05_end_capital": float(total_capital),
            "null_p95_end_capital": float(total_capital),
            "null_mean_era_return_pct": 0.0,
            "null_p05_era_return_pct": 0.0,
            "null_p95_era_return_pct": 0.0,
            "n_perm": 0,
            "pnl_basis": str(basis.label),
            "includes_mmc_variance": False,
            "end_capitals": np.empty(0, dtype=np.float64),
        }

    unique_eras = np.sort(np.unique(eras_arr))
    era_indices = [np.flatnonzero(eras_arr == e) for e in unique_eras]
    k = max(1, int(n_perm))
    seeds = [int(random_state) + 1009 * i for i in range(k)]
    worker_fn = functools.partial(
        _run_single_staking_null_perm,
        era_indices=era_indices,
        unique_eras=unique_eras,
        preds_arr=preds_arr,
        y_arr=y_arr,
        eras_arr=eras_arr,
        basis=basis,
        total_capital=float(total_capital),
        era_dates=era_dates,
        ref_arr=ref_arr,
        mmc_is_proxy=bool(mmc_is_proxy),
    )
    workers = min(max(1, int(n_jobs)), k, os.cpu_count() or 1)
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(worker_fn, seeds))
    else:
        results = [worker_fn(s) for s in seeds]

    caps = np.asarray([r[0] for r in results], dtype=np.float64)
    era_rets = np.asarray([r[1] for r in results], dtype=np.float64)
    return {
        "null_mean_end_capital": round(float(np.mean(caps)), 2),
        "null_std_end_capital": round(float(np.std(caps, ddof=1)) if len(caps) > 1 else 0.0, 2),
        "null_p05_end_capital": round(float(np.percentile(caps, 5)), 2),
        "null_p95_end_capital": round(float(np.percentile(caps, 95)), 2),
        "null_mean_era_return_pct": round(float(np.mean(era_rets)), 4),
        "null_p05_era_return_pct": round(float(np.percentile(era_rets, 5)), 4),
        "null_p95_era_return_pct": round(float(np.percentile(era_rets, 95)), 4),
        "n_perm": k,
        "pnl_basis": str(basis.label),
        "includes_mmc_variance": bool(basis.use_mmc and ref_arr is not None),
        "end_capitals": caps,
    }


def compute_excess_over_null(
    end_capital: float,
    null_summary: Mapping[str, Any],
) -> Tuple[float, float]:
    """Return `(excess_over_null_gbp, p_null)` for an observed `end_capital` against `compute_staking_null`."""
    null_mean = float(null_summary.get("null_mean_end_capital", DEFAULT_START_CAPITAL_GBP))
    excess = round(float(end_capital) - null_mean, 2)
    caps = np.asarray(null_summary.get("end_capitals", np.empty(0)), dtype=np.float64)
    if len(caps) == 0:
        return excess, float(np.nan)
    p_null = float((np.sum(caps >= float(end_capital)) + 1.0) / float(len(caps) + 1.0))
    return excess, round(p_null, 4)


def detect_cv_holdout_disagreement(
    comparison_df: pd.DataFrame,
    best_variant_name: str,
) -> Dict[str, Any]:
    """Flag when the CV-locked winner differs from the best non-benchmark holdout variant on CORR or £."""
    if comparison_df is None or comparison_df.empty or "variant" not in comparison_df.columns:
        return {
            "holdout_disagrees": False,
            "cv_winner": str(best_variant_name),
            "holdout_best_corr": str(best_variant_name),
            "holdout_best_money": str(best_variant_name),
            "summary": "No variants to compare.",
        }
    v_str = comparison_df["variant"].astype(str)
    is_ref = v_str.str.lower().str.contains(
        r"oracle|benchmark|noise floor|slow-bleed|regime-inverted|randomshuffle|upper bound|lower bound",
        regex=True,
    )
    models_df = comparison_df.loc[~is_ref].copy()
    if models_df.empty:
        return {
            "holdout_disagrees": False,
            "cv_winner": str(best_variant_name),
            "holdout_best_corr": str(best_variant_name),
            "holdout_best_money": str(best_variant_name),
            "summary": "Only reference bounds present.",
        }

    best_corr_name = str(best_variant_name)
    if "validation_corr" in models_df.columns:
        c_num = pd.to_numeric(models_df["validation_corr"], errors="coerce")
        if c_num.notna().any():
            best_corr_name = str(models_df.loc[c_num.idxmax(), "variant"])

    best_money_name = str(best_variant_name)
    if "end_capital" in models_df.columns:
        m_num = pd.to_numeric(models_df["end_capital"], errors="coerce")
        if m_num.notna().any():
            best_money_name = str(models_df.loc[m_num.idxmax(), "variant"])

    disagrees = (best_corr_name != str(best_variant_name)) or (best_money_name != str(best_variant_name))
    summary = (
        f"[CV vs Holdout DISAGREE] CV winner='{best_variant_name}', holdout best CORR='{best_corr_name}', "
        f"holdout best £='{best_money_name}'."
        if disagrees
        else f"[CV vs Holdout AGREE] '{best_variant_name}' leads both CV and holdout."
    )
    return {
        "holdout_disagrees": bool(disagrees),
        "cv_winner": str(best_variant_name),
        "holdout_best_corr": best_corr_name,
        "holdout_best_money": best_money_name,
        "summary": summary,
    }


def _build_empty_mc_result(
    *,
    title: str,
    start_cap: float,
    n_sims: int,
    staking_mode: str,
    meta: Mapping[str, Any],
    sampling_method: str = "standard",
    stake_fraction: float = 1.0,
    risk_free_rate_annual: float = DEFAULT_RISK_FREE_RATE_ANNUAL,
) -> Dict[str, Any]:
    """Return a zeroed Monte Carlo result payload when no valid era returns exist."""
    report = _build_mc_plain_english_report(
        title=title,
        start_cap=start_cap,
        median_final=start_cap,
        p05_final=start_cap,
        p95_final=start_cap,
        prob_profit_pct=0.0,
        prob_ruin_pct=0.0,
        p95_dd_pct=0.0,
        n_sims=int(n_sims),
        staking_mode=staking_mode,
        score_basis=str(meta["score_basis"]),
    )
    return {
        "start_capital": start_cap,
        "actual_end_capital": start_cap,
        "mc_p05_final_stake": start_cap,
        "mc_median_final_stake": start_cap,
        "mc_mean_final_stake": start_cap,
        "mc_p95_final_stake": start_cap,
        "mc_prob_profit_pct": 0.0,
        "mc_prob_beat_risk_free_pct": 0.0,
        "mc_prob_beat_risk_free_se_pct": 0.0,
        "mc_prob_target_before_stop_pct": 0.0,
        "risk_free_end_capital_gbp": start_cap,
        "risk_free_rate_annual": float(risk_free_rate_annual),
        "mc_prob_ruin_pct": 0.0,
        "mc_p95_money_drawdown_pct": 0.0,
        "mc_mean_se_gbp": 0.0,
        "mc_prob_profit_se_pct": 0.0,
        "mc_prob_ruin_se_pct": 0.0,
        "mc_p05_se_gbp": 0.0,
        "sampling_method": str(sampling_method),
        "stake_fraction": float(np.clip(stake_fraction, 0.0, 1.0)),
        "mc_precision_note": "No valid eras available for Monte Carlo simulation.",
        "mc_stationarity_caveat": (
            "Block-bootstrap MC quantifies path/sampling uncertainty conditional on the historical "
            "validation return sample; it does NOT capture future regime breaks or alpha decay."
        ),
        "final_stakes": np.empty(0, dtype=np.float64),
        "money_drawdowns_pct": np.empty(0, dtype=np.float64),
        "sim_equity_paths": np.empty((0, 0), dtype=np.float64),
        "actual_equity_path": np.empty(0, dtype=np.float64),
        "staking_mode": staking_mode,
        "example_losing_path": None,
        "example_winning_path": None,
        **meta,
        **report,
    }


def _draw_block_bootstrap_starts(
    rng: np.random.Generator,
    n_t: int,
    n_s: int,
    n_blocks: int,
    sampling_method: str,
) -> np.ndarray:
    """Draw `(n_s, n_blocks)` circular block starting indices using `'standard'` or `'stratified'` sampling."""
    clean_method = str(sampling_method or "standard").strip().lower()
    if clean_method not in ("standard", "stratified"):
        raise ValueError(f"sampling_method must be 'standard' or 'stratified', got {sampling_method!r}")
    if clean_method == "standard":
        return rng.integers(0, n_t, size=(n_s, n_blocks))
    starts = np.empty((n_s, n_blocks), dtype=np.int64)
    strata_base = np.arange(n_s, dtype=np.float64)
    for col_idx in range(n_blocks):
        u_strat = (strata_base + rng.random(n_s)) / float(n_s)
        idx_col = np.floor(u_strat * float(n_t)).astype(np.int64) % n_t
        starts[:, col_idx] = rng.permutation(idx_col)
    return starts


def _check_first_passage_target_before_stop(
    eq_path: np.ndarray,
    start_cap: float,
    target_mult: float,
    stop_mult: float,
) -> bool:
    """Return True if `eq_path` reaches `start_cap * target_mult` strictly before falling to `start_cap * stop_mult`."""
    up_lvl = float(start_cap) * float(target_mult)
    dn_lvl = float(start_cap) * float(stop_mult)
    up_hits = np.flatnonzero(eq_path >= up_lvl)
    dn_hits = np.flatnonzero(eq_path <= dn_lvl)
    if len(up_hits) == 0:
        return False
    if len(dn_hits) == 0:
        return True
    return bool(int(up_hits[0]) < int(dn_hits[0]))


def simulate_stake_pnl_monte_carlo(
    per_era_corr: pd.Series,
    per_era_mmc: Optional[pd.Series] = None,
    *,
    per_era_ncorr: Optional[pd.Series] = None,
    per_era_nmmc: Optional[pd.Series] = None,
    per_era_fnc: Optional[pd.Series] = None,
    use_fnc_as_ncorr: bool = False,
    mmc_is_proxy: bool = False,
    total_capital: Optional[float] = None,
    initial_stake: float = 1000.0,
    concurrent_rounds: float = CLASSIC_CONCURRENT_ROUNDS,
    settlement_rounds: int = CLASSIC_SETTLEMENT_ROUNDS,
    corr_weight: Optional[float] = None,
    mmc_weight: Optional[float] = None,
    payout_factor: Union[float, pd.Series] = 1.0,
    clip_min: Optional[float] = None,
    clip_max: Optional[float] = None,
    neutral_churn: Optional[Union[float, pd.Series]] = None,
    churn_penalty: Optional[Union[float, pd.Series]] = None,
    payout_rule: str = "auto",
    staking_mode: str = "compound",
    stride: int = 1,
    n_sims: int = 500,
    block_size: int = 12,
    random_state: int = 42,
    title: str = "Model",
    era_dates: Optional[Union[pd.Series, Mapping[Any, Any]]] = None,
    retain_paths: bool = True,
    sampling_method: str = "standard",
    stake_fraction: float = 1.0,
    risk_free_rate_annual: float = DEFAULT_RISK_FREE_RATE_ANNUAL,
    periods_per_year: float = 52.0,
    barrier_target_pct: float = 25.0,
    barrier_stop_pct: float = -10.0,
) -> Dict[str, Any]:
    """One-wallet circular block-bootstrap Monte Carlo simulator with MCSE, Risk-Free hurdle, and first-passage barrier odds."""
    start_cap = max(0.0, float(total_capital if total_capital is not None else initial_stake))
    eff_stake_frac = float(np.clip(stake_fraction, 0.0, 1.0))
    clean_sampling = str(sampling_method or "standard").strip().lower()
    if clean_sampling not in ("standard", "stratified"):
        raise ValueError(f"sampling_method must be 'standard' or 'stratified', got {sampling_method!r}")
    clean_mode = str(staking_mode or "compound").strip().lower()
    if clean_mode not in ("compound", "constant"):
        raise ValueError(f"staking_mode must be 'compound' or 'constant', got {staking_mode!r}")

    era_returns, meta = _compute_clipped_era_returns(
        per_era_corr,
        per_era_mmc=per_era_mmc,
        per_era_ncorr=per_era_ncorr,
        per_era_nmmc=per_era_nmmc,
        per_era_fnc=per_era_fnc,
        use_fnc_as_ncorr=use_fnc_as_ncorr,
        mmc_is_proxy=mmc_is_proxy,
        corr_weight=corr_weight,
        mmc_weight=mmc_weight,
        payout_factor=payout_factor,
        clip_min=clip_min,
        clip_max=clip_max,
        neutral_churn=neutral_churn,
        churn_penalty=churn_penalty,
        payout_rule=payout_rule,
        stride=stride,
        era_dates=era_dates,
    )
    if len(era_returns) == 0:
        return _build_empty_mc_result(
            title=title,
            start_cap=start_cap,
            n_sims=int(n_sims),
            staking_mode=clean_mode,
            meta=meta,
            sampling_method=clean_sampling,
            stake_fraction=eff_stake_frac,
            risk_free_rate_annual=risk_free_rate_annual,
        )

    ret_arr = era_returns.to_numpy(dtype=np.float64)
    n_t = len(ret_arr)
    n_s = max(10, int(n_sims))
    b_size = min(max(1, int(block_size)), n_t)
    n_blocks = int(np.ceil(float(n_t) / float(b_size)))
    rng = np.random.default_rng(int(random_state))
    r_val = float(concurrent_rounds)
    r_out: Union[int, float] = int(round(r_val)) if abs(r_val - round(r_val)) < 1e-9 else round(r_val, 3)

    starts = _draw_block_bootstrap_starts(rng, n_t, n_s, n_blocks, clean_sampling)
    offsets = np.arange(b_size, dtype=np.int64)[None, None, :]
    boot_idx = ((starts[:, :, None] + offsets) % n_t).reshape(n_s, -1)[:, :n_t]
    sim_rets = ret_arr[boot_idx]

    final_wallets = np.zeros(n_s, dtype=np.float64)
    worst_dds_pct = np.zeros(n_s, dtype=np.float64)
    ruin_flags = np.zeros(n_s, dtype=bool)
    barrier_hits = np.zeros(n_s, dtype=bool)
    target_mult = 1.0 + max(0.01, float(barrier_target_pct) / 100.0)
    stop_mult = max(0.0, 1.0 - abs(float(barrier_stop_pct)) / 100.0)
    sim_paths = np.zeros((n_s, n_t), dtype=np.float64) if retain_paths else np.empty((0, 0), dtype=np.float64)

    for s_idx in range(n_s):
        eq_path, _, dd_pct, _, _, wiped = _simulate_single_wallet_path(
            sim_rets[s_idx],
            start_cap,
            staking_mode=clean_mode,
            concurrent_rounds=r_val,
            settlement_rounds=settlement_rounds,
            stake_fraction=eff_stake_frac,
        )
        if retain_paths:
            sim_paths[s_idx] = eq_path
        final_wallets[s_idx] = float(eq_path[-1])
        worst_dds_pct[s_idx] = float(dd_pct)
        ruin_flags[s_idx] = bool(wiped)
        barrier_hits[s_idx] = _check_first_passage_target_before_stop(eq_path, start_cap, target_mult, stop_mult)

    actual_eq, _, actual_dd_pct, _, _, _ = _simulate_single_wallet_path(
        ret_arr,
        start_cap,
        staking_mode=clean_mode,
        concurrent_rounds=r_val,
        settlement_rounds=settlement_rounds,
        stake_fraction=eff_stake_frac,
    )
    example_losing_path = _pick_representative_mc_path(
        np.flatnonzero(final_wallets < start_cap - 1e-9),
        final_wallets, sim_paths, sim_rets, start_cap,
        retain_paths=retain_paths, staking_mode=clean_mode,
        concurrent_rounds=r_val, settlement_rounds=settlement_rounds, stake_fraction=eff_stake_frac,
    )
    example_winning_path = _pick_representative_mc_path(
        np.flatnonzero(final_wallets > start_cap + 1e-9),
        final_wallets, sim_paths, sim_rets, start_cap,
        retain_paths=retain_paths, staking_mode=clean_mode,
        concurrent_rounds=r_val, settlement_rounds=settlement_rounds, stake_fraction=eff_stake_frac,
    )
    del starts, offsets, boot_idx, sim_rets
    gc.collect()

    years = float(n_t) / max(1.0, float(periods_per_year))
    rf_ann = max(0.0, float(risk_free_rate_annual))
    rf_end_cap = start_cap * ((1.0 + rf_ann) ** years)

    p05_val = float(np.percentile(final_wallets, 5.0))
    med_val = float(np.percentile(final_wallets, 50.0))
    mean_val = float(np.mean(final_wallets))
    p95_val = float(np.percentile(final_wallets, 95.0))
    prob_profit = float(np.mean(final_wallets > start_cap + 1e-9) * 100.0)
    prob_beat_rf = float(np.mean(final_wallets > rf_end_cap + 1e-9) * 100.0)
    prob_barrier = float(np.mean(barrier_hits) * 100.0)
    prob_ruin = float(np.mean(ruin_flags) * 100.0)
    p95_dd = float(np.percentile(worst_dds_pct, 5.0))

    # Monte Carlo Standard Errors (MCSE): simulation sampling noise shrinks at 1/sqrt(n_sims)
    mc_mean_se_gbp = float(np.std(final_wallets, ddof=1) / np.sqrt(float(n_s))) if n_s > 1 else 0.0
    p_prof_frac = float(np.clip(prob_profit / 100.0, 0.0, 1.0))
    p_rf_frac = float(np.clip(prob_beat_rf / 100.0, 0.0, 1.0))
    p_ruin_frac = float(np.clip(prob_ruin / 100.0, 0.0, 1.0))
    mc_prob_profit_se_pct = float(np.sqrt(p_prof_frac * (1.0 - p_prof_frac) / float(n_s)) * 100.0)
    mc_prob_beat_rf_se_pct = float(np.sqrt(p_rf_frac * (1.0 - p_rf_frac) / float(n_s)) * 100.0)
    mc_prob_ruin_se_pct = float(np.sqrt(p_ruin_frac * (1.0 - p_ruin_frac) / float(n_s)) * 100.0)
    se_rng = np.random.default_rng(int(random_state) + 104729)
    p05_boot = np.percentile(se_rng.choice(final_wallets, size=(200, n_s), replace=True), 5.0, axis=1)
    mc_p05_se_gbp = float(np.std(p05_boot, ddof=1)) if len(p05_boot) > 1 else 0.0
    mc_precision_note = (
        f"Simulation precision ({n_s:,} paths, {clean_sampling} blocks): "
        f"Mean ±£{mc_mean_se_gbp:.2f} | P(Profit) ±{mc_prob_profit_se_pct:.2f}% | "
        f"P(>Cash {rf_ann*100:.0f}%/yr): {prob_beat_rf:.1f}% ±{mc_prob_beat_rf_se_pct:.1f}% | "
        f"P(+{barrier_target_pct:.0f}% before {barrier_stop_pct:.0f}%): {prob_barrier:.1f}% | "
        f"5th Pct ±£{mc_p05_se_gbp:.2f}"
    )
    mc_stationarity_caveat = (
        "Uncertainty scope: Block-bootstrap MC captures path/ordering uncertainty conditional on the "
        "historical validation sample only; review Edge-Decay Stress MC & Lo-Adjusted PSR/DSR for "
        "score-estimation and non-stationary regime risk."
    )

    report = _build_mc_plain_english_report(
        title=title, start_cap=start_cap, median_final=med_val, p05_final=p05_val, p95_final=p95_val,
        prob_profit_pct=prob_profit, prob_ruin_pct=prob_ruin, p95_dd_pct=p95_dd,
        n_sims=n_s, staking_mode=clean_mode, score_basis=str(meta["score_basis"]),
        prob_profit_se_pct=mc_prob_profit_se_pct, mean_se_gbp=mc_mean_se_gbp,
    )
    return {
        "start_capital": start_cap,
        "actual_end_capital": float(actual_eq[-1]),
        "actual_money_drawdown_pct": float(actual_dd_pct),
        "mc_p05_final_stake": p05_val,
        "mc_median_final_stake": med_val,
        "mc_mean_final_stake": mean_val,
        "mc_p95_final_stake": p95_val,
        "mc_prob_profit_pct": prob_profit,
        "mc_prob_beat_risk_free_pct": round(prob_beat_rf, 2),
        "mc_prob_beat_risk_free_se_pct": round(mc_prob_beat_rf_se_pct, 4),
        "mc_prob_target_before_stop_pct": round(prob_barrier, 2),
        "barrier_target_pct": float(barrier_target_pct),
        "barrier_stop_pct": float(barrier_stop_pct),
        "risk_free_end_capital_gbp": round(rf_end_cap, 2),
        "risk_free_rate_annual": round(rf_ann, 4),
        "mc_prob_ruin_pct": prob_ruin,
        "mc_p95_money_drawdown_pct": p95_dd,
        "mc_mean_se_gbp": round(mc_mean_se_gbp, 4),
        "mc_prob_profit_se_pct": round(mc_prob_profit_se_pct, 4),
        "mc_prob_ruin_se_pct": round(mc_prob_ruin_se_pct, 4),
        "mc_p05_se_gbp": round(mc_p05_se_gbp, 4),
        "sampling_method": clean_sampling,
        "stake_fraction": eff_stake_frac,
        "mc_precision_note": mc_precision_note,
        "mc_stationarity_caveat": mc_stationarity_caveat,
        "final_stakes": final_wallets,
        "money_drawdowns_pct": worst_dds_pct,
        "sim_equity_paths": sim_paths,
        "actual_equity_path": actual_eq,
        "n_sims": n_s,
        "block_size": b_size,
        "concurrent_rounds": r_out,
        "settlement_rounds": int(settlement_rounds),
        "staking_mode": clean_mode,
        "example_losing_path": example_losing_path,
        "example_winning_path": example_winning_path,
        **meta,
        **report,
    }


def compute_edge_decay_stress_mc(
    per_era_corr: pd.Series,
    *,
    basis: StakingBasis = DEFAULT_HEADLINE_STAKING_BASIS,
    per_era_mmc: Optional[pd.Series] = None,
    per_era_fnc: Optional[pd.Series] = None,
    mmc_is_proxy: bool = True,
    neutral_churn: Optional[Union[float, pd.Series]] = None,
    decay_levels: Sequence[float] = (0.0, 0.25, 0.50),
    total_capital: float = DEFAULT_START_CAPITAL_GBP,
    era_dates: Optional[Union[pd.Series, Mapping[Any, Any]]] = None,
    n_sims: int = 300,
    block_size: int = 12,
    random_state: int = 42,
) -> pd.DataFrame:
    """Evaluate non-stationary live alpha-decay stress tests (e.g. 0%, -25%, -50% edge haircut) via block-bootstrap MC."""
    corr_s = pd.Series(per_era_corr, dtype=np.float64).dropna().sort_index()
    if corr_s.empty:
        return pd.DataFrame()
    eff_hc = float(basis.mmc_haircut) if (mmc_is_proxy or not bool(getattr(basis, "apply_haircut_to_proxy_only", False))) else 1.0
    base_mmc = (pd.Series(per_era_mmc, dtype=np.float64) * eff_hc) if (basis.use_mmc and per_era_mmc is not None) else None
    base_fnc = pd.Series(per_era_fnc, dtype=np.float64) if (basis.use_fnc_as_ncorr and per_era_fnc is not None) else None

    rows: List[Dict[str, Any]] = []
    for idx_d, decay in enumerate(decay_levels):
        d_frac = float(np.clip(decay, 0.0, 0.99))
        scale = 1.0 - d_frac
        mc_res = simulate_stake_pnl_monte_carlo(
            corr_s * scale,
            per_era_mmc=(base_mmc * scale) if base_mmc is not None else None,
            per_era_fnc=(base_fnc * scale) if base_fnc is not None else None,
            use_fnc_as_ncorr=bool(basis.use_fnc_as_ncorr and base_fnc is not None),
            mmc_is_proxy=bool(mmc_is_proxy and base_mmc is not None),
            total_capital=total_capital,
            concurrent_rounds=float(basis.concurrent_rounds),
            settlement_rounds=int(basis.settlement_rounds),
            payout_factor=float(basis.payout_factor),
            payout_rule=str(basis.payout_rule),
            neutral_churn=neutral_churn,
            staking_mode=str(basis.staking_mode),
            n_sims=int(n_sims),
            block_size=int(block_size),
            random_state=int(random_state) + 37 * idx_d,
            era_dates=era_dates,
            retain_paths=False,
            sampling_method="stratified",
            risk_free_rate_annual=float(basis.risk_free_rate_annual),
        )
        rows.append(
            {
                "edge_decay_scenario": f"Baseline (0% decay)" if d_frac <= 1e-9 else f"-{d_frac * 100.0:.0f}% Edge Decay",
                "edge_retention_pct": round(scale * 100.0, 1),
                "mc_median_end_gbp": round(float(mc_res["mc_median_final_stake"]), 2),
                "mc_p05_end_gbp": round(float(mc_res["mc_p05_final_stake"]), 2),
                "mc_prob_profit_pct": round(float(mc_res["mc_prob_profit_pct"]), 1),
                "mc_prob_beat_rf_pct": round(float(mc_res["mc_prob_beat_risk_free_pct"]), 1),
                "mc_p95_worst_dip_pct": round(float(mc_res["mc_p95_money_drawdown_pct"]), 2),
                "mc_prob_ruin_pct": round(float(mc_res["mc_prob_ruin_pct"]), 2),
                "risk_free_hurdle_gbp": round(float(mc_res["risk_free_end_capital_gbp"]), 2),
            }
        )
    return pd.DataFrame(rows)


def _compute_wallet_ylim(
    y_series_list: Sequence[np.ndarray],
    start_cap: float,
) -> Optional[Tuple[float, float]]:
    """Compute y-axis bounds starting near 0.7 * start_cap (without clipping lows) and extending above start_cap."""
    chunks = [np.asarray(arr, dtype=np.float64).ravel() for arr in y_series_list if arr is not None]
    if not chunks:
        return None
    combined = np.concatenate(chunks)
    finite_y = combined[np.isfinite(combined)]
    if len(finite_y) == 0:
        return None
    y_min = float(np.min(finite_y))
    y_max = float(np.max(finite_y))
    default_floor = 0.7 * start_cap
    y_span = max(max(y_max, start_cap) - min(y_min, default_floor), max(start_cap * 0.1, 1.0))
    y_lo = min(default_floor, max(0.0, y_min - 0.08 * y_span))
    y_hi = max(y_max, start_cap) + 0.10 * y_span
    return y_lo, y_hi


def _shade_financial_quarters(
    ax: Any,
    x_vals: Sequence[Any],
    *,
    era_dates: Optional[Union[pd.Series, Mapping[Any, Any]]] = None,
    era_ids: Optional[Sequence[Any]] = None,
    shade_color: str = "#e2e8f0",
    shade_alpha: float = 0.30,
) -> None:
    """Add alternating vertical shading for financial quarters when the x-axis spans at least 1 year."""
    if x_vals is None or len(x_vals) < 2:
        return

    x_arr = np.asarray(x_vals)
    is_dt = pd.api.types.is_datetime64_any_dtype(x_arr)
    if not is_dt and len(x_arr) > 0:
        first_val = x_arr[0]
        if isinstance(first_val, (pd.Timestamp, np.datetime64)):
            is_dt = True

    if is_dt:
        dt_idx = pd.DatetimeIndex(pd.to_datetime(x_arr, errors="coerce")).dropna()
        if len(dt_idx) < 2 or (dt_idx.max() - dt_idx.min()).days < 365:
            return
        q_starts = pd.date_range(
            start=dt_idx.min().to_period("Q").start_time,
            end=dt_idx.max() + pd.offsets.QuarterEnd(1),
            freq="QS",
        )
        min_dt, max_dt = dt_idx.min(), dt_idx.max()
        for idx in range(len(q_starts) - 1):
            q_start, q_end = q_starts[idx], q_starts[idx + 1]
            q_num = q_start.year * 4 + (q_start.quarter - 1)
            if q_num % 2 == 1:
                lo, hi = max(q_start, min_dt), min(q_end, max_dt)
                if hi > lo:
                    ax.axvspan(lo, hi, color=shade_color, alpha=shade_alpha, zorder=0, lw=0)
        return

    # Numeric x-axis: map via era_dates if available, otherwise fall back to 13-era (~quarter) blocks.
    x_num = np.asarray(x_arr, dtype=np.float64)
    q_ids: Optional[np.ndarray] = None
    if era_dates is not None:
        date_map = era_dates.to_dict() if isinstance(era_dates, pd.Series) else dict(era_dates)
        lookup_keys = era_ids if era_ids is not None else x_vals
        mapped_dt = pd.DatetimeIndex(
            [pd.to_datetime(date_map.get(k, pd.NaT), errors="coerce") for k in lookup_keys]
        )
        valid_dt = mapped_dt.dropna()
        if len(valid_dt) >= 2 and (valid_dt.max() - valid_dt.min()).days >= 365:
            q_ids = np.array(
                [(ts.year * 4 + (ts.quarter - 1)) if pd.notna(ts) else -1 for ts in mapped_dt],
                dtype=np.int64,
            )

    if q_ids is None:
        if len(x_num) < 52:
            return
        q_ids = np.arange(len(x_num), dtype=np.int64) // 13

    step = float(np.median(np.diff(x_num))) if len(x_num) > 1 else 1.0
    if not np.isfinite(step) or step <= 0:
        step = 1.0
    x_min, x_max = float(x_num[0]), float(x_num[-1])
    run_start = 0
    for i in range(1, len(q_ids) + 1):
        if i == len(q_ids) or q_ids[i] != q_ids[run_start]:
            q_val = int(q_ids[run_start])
            if q_val >= 0 and q_val % 2 == 1:
                lo = max(x_min, float(x_num[run_start]) - 0.5 * step)
                hi = min(x_max, float(x_num[i - 1]) + 0.5 * step)
                if hi > lo:
                    ax.axvspan(lo, hi, color=shade_color, alpha=shade_alpha, zorder=0, lw=0)
            run_start = i


def plot_stake_pnl_dashboard(
    per_era_corr: pd.Series,
    *,
    per_era_mmc: Optional[pd.Series] = None,
    per_era_ncorr: Optional[pd.Series] = None,
    per_era_nmmc: Optional[pd.Series] = None,
    per_era_fnc: Optional[pd.Series] = None,
    use_fnc_as_ncorr: bool = False,
    mmc_is_proxy: bool = False,
    conservative_pnl: Optional[Dict[str, Any]] = None,
    title: str = "Model",
    total_capital: Optional[float] = None,
    initial_stake: float = 1000.0,
    concurrent_rounds: float = CLASSIC_CONCURRENT_ROUNDS,
    settlement_rounds: int = CLASSIC_SETTLEMENT_ROUNDS,
    corr_weight: Optional[float] = None,
    mmc_weight: Optional[float] = None,
    payout_factor: Union[float, pd.Series] = 1.0,
    clip_min: Optional[float] = None,
    clip_max: Optional[float] = None,
    neutral_churn: Optional[Union[float, pd.Series]] = None,
    churn_penalty: Optional[Union[float, pd.Series]] = None,
    payout_rule: str = "auto",
    staking_mode: str = "compound",
    stride: int = 1,
    nmr_gbp_rate: Optional[float] = None,
    nmr_gbp_prices: Optional[pd.Series] = None,
    era_dates: Optional[Union[pd.Series, Mapping[Any, Any]]] = None,
    overlay_curves: Optional[Mapping[str, Any]] = None,
    save_path: Optional[Any] = None,
) -> Dict[str, Any]:
    """Plot a clean ONE-WALLET staking equity curve over the full validation period (optionally overlaying Conservative Floor)."""

    pnl = simulate_stake_pnl(
        per_era_corr,
        per_era_mmc=per_era_mmc,
        per_era_ncorr=per_era_ncorr,
        per_era_nmmc=per_era_nmmc,
        per_era_fnc=per_era_fnc,
        use_fnc_as_ncorr=use_fnc_as_ncorr,
        mmc_is_proxy=mmc_is_proxy,
        total_capital=total_capital,
        initial_stake=initial_stake,
        concurrent_rounds=concurrent_rounds,
        settlement_rounds=settlement_rounds,
        corr_weight=corr_weight,
        mmc_weight=mmc_weight,
        payout_factor=payout_factor,
        clip_min=clip_min,
        clip_max=clip_max,
        neutral_churn=neutral_churn,
        churn_penalty=churn_penalty,
        payout_rule=payout_rule,
        staking_mode=staking_mode,
        stride=stride,
        nmr_gbp_rate=nmr_gbp_rate,
        nmr_gbp_prices=nmr_gbp_prices,
        era_dates=era_dates,
    )
    eq_series = pnl["equity_curve"]
    if not isinstance(eq_series, pd.Series) or len(eq_series) == 0:
        return pnl

    start_cap = float(pnl["start_capital"])
    end_cap = float(pnl["end_capital"])
    dd_pct = float(pnl["money_drawdown_pct"])
    dd_gbp = float(pnl["max_drawdown_gbp"])
    worst_round = float(pnl["worst_round_gbp"])
    mode_label = "Compounding" if str(pnl["staking_mode"]).lower() == "compound" else "Constant Stake"

    fig, ax = plt.subplots(figsize=(14.5, 5.8), facecolor="white")
    ax.set_facecolor("white")

    x_vals = eq_series.index.to_numpy()
    y_vals = eq_series.to_numpy(dtype=np.float64)
    line_color = "#059669" if end_cap >= start_cap else "#dc2626"

    has_cons = (
        isinstance(conservative_pnl, dict)
        and isinstance(conservative_pnl.get("equity_curve"), pd.Series)
        and len(conservative_pnl["equity_curve"]) > 0
    )
    primary_label = f"Realistic Live ({mode_label}, £)" if has_cons else f"One Wallet ({mode_label}, £)"
    ax.plot(x_vals, y_vals, color=line_color, linewidth=2.3, label=primary_label)
    if has_cons and conservative_pnl is not None:
        cons_eq = conservative_pnl["equity_curve"]
        ax.plot(
            cons_eq.index.to_numpy(),
            cons_eq.to_numpy(dtype=np.float64),
            color="#2563eb",
            linestyle="-.",
            linewidth=2.0,
            alpha=0.9,
            label="Conservative Floor (CORR only, £)",
        )
    ax.axhline(start_cap, color="#64748b", linestyle="--", linewidth=1.2, alpha=0.85, label=f"Start (£{start_cap:,.0f})")
    rf_ann = float(pnl.get("risk_free_rate_annual", DEFAULT_RISK_FREE_RATE_ANNUAL))
    rf_curve = start_cap * ((1.0 + rf_ann) ** (np.arange(len(x_vals), dtype=np.float64) / 52.0))
    ax.plot(
        x_vals,
        rf_curve,
        color="#b45309",
        linestyle="--",
        linewidth=1.5,
        alpha=0.85,
        zorder=2,
        label=f"Risk-Free Cash ({rf_ann*100:.0f}%/yr -> £{float(rf_curve[-1]):,.0f})",
    )
    y_series_list = [y_vals, rf_curve]
    if has_cons and conservative_pnl is not None:
        y_series_list.append(conservative_pnl["equity_curve"].to_numpy(dtype=np.float64))

    model_y_max = float(np.nanmax(np.concatenate(y_series_list))) if y_series_list else start_cap
    overlay_y_arrays: List[np.ndarray] = []
    if overlay_curves:
        default_overlay_styles = {
            "v6 Benchmark Ceiling [Empirical]": ("#0d9488", ":"),
            "SOTA Benchmark Ceiling [Upper Bound]": ("#059669", ":"),
            "Oracle Ceiling [Upper Bound]": ("#d97706", ":"),
            "Anti-Oracle [Lower Bound]": ("#991b1b", ":"),
            "RandomShuffle [Noise Floor]": ("#64748b", "--"),
        }
        for ov_name, ov_spec in overlay_curves.items():
            if isinstance(ov_spec, Mapping):
                ov_series = ov_spec.get("equity_curve")
                ov_color = str(ov_spec.get("color", default_overlay_styles.get(ov_name, ("#475569", ":"))[0]))
                ov_ls = str(ov_spec.get("linestyle", default_overlay_styles.get(ov_name, ("#475569", ":"))[1]))
                ov_label = str(ov_spec.get("label", ov_name))
            else:
                ov_series = ov_spec
                ov_color, ov_ls = default_overlay_styles.get(ov_name, ("#475569", ":"))
                ov_label = str(ov_name)
            if isinstance(ov_series, pd.Series) and len(ov_series) > 0:
                ov_y = ov_series.to_numpy(dtype=np.float64)
                ov_end = float(ov_y[-1]) if np.isfinite(ov_y[-1]) else np.nan
                ov_tag = f"{ov_label} (£{ov_end:,.0f})" if np.isfinite(ov_end) else ov_label
                ax.plot(
                    ov_series.index.to_numpy(),
                    ov_y,
                    color=ov_color,
                    linestyle=ov_ls,
                    linewidth=1.65,
                    alpha=0.82,
                    zorder=2,
                    label=ov_tag,
                )
                overlay_y_arrays.append(ov_y)

    all_y_list = y_series_list + overlay_y_arrays
    all_finite = np.concatenate([a[np.isfinite(a)] for a in all_y_list if len(a) > 0]) if all_y_list else np.array([start_cap])
    overall_max = float(np.max(all_finite)) if len(all_finite) > 0 else start_cap
    overall_min = float(np.min(all_finite)) if len(all_finite) > 0 else start_cap
    if overlay_y_arrays and overall_max > max(model_y_max, start_cap) * 2.5 and overall_min > 0.0:

        ax.set_yscale("log")
        ax.set_ylim(max(1.0, overall_min * 0.85), overall_max * 1.25)
        ax.yaxis.set_major_formatter(FuncFormatter(_format_gbp_tick))
        ax.yaxis.set_minor_formatter(NullFormatter())
    else:
        ylim = _compute_wallet_ylim(all_y_list, start_cap)
        if ylim is not None:
            ax.set_ylim(*ylim)
        else:
            ax.set_ylim(bottom=0.7 * start_cap)
    ax.set_xlabel("Time (Validation Era / Week)")
    ax.set_ylabel("Wallet Balance (£)")
    _shade_financial_quarters(ax, x_vals, era_dates=era_dates)
    ax.grid(axis="y", color="#e2e8f0", linewidth=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=9.2)

    if has_cons and conservative_pnl is not None:
        c_end = float(conservative_pnl["end_capital"])
        c_ret = float(conservative_pnl["total_return_pct"])
        c_dd = float(conservative_pnl["money_drawdown_pct"])
        headline_text = (
            f"Realistic Live: £{start_cap:,.0f} -> £{end_cap:,.2f} ({pnl['total_return_pct']:+.2f}%) | Dip: {dd_pct:.2f}% (£{dd_gbp:,.2f})\n"
            f"Conservative Floor (CORR only): £{start_cap:,.0f} -> £{c_end:,.2f} ({c_ret:+.2f}%) | Dip: {c_dd:.2f}%"
        )
        headline_fs = 10.5
        rect_top = 0.835
    else:
        headline_text = (
            f"Start: £{start_cap:,.0f}     |     "
            f"End: £{end_cap:,.2f} ({pnl['total_return_pct']:+.2f}%)     |     "
            f"Worst peak-to-trough dip: {dd_pct:.2f}% (£{dd_gbp:,.2f})"
        )
        headline_fs = 12.0
        rect_top = 0.865

    fig.suptitle(
        f"One-Wallet Staking ({mode_label}) — {title}  [{pnl['score_basis']}]",
        fontsize=13.0,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.93,
        headline_text,
        ha="center",
        va="top",
        fontsize=headline_fs,
        fontweight="bold",
        color="#0f172a",
        bbox={"boxstyle": "round,pad=0.38", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
    )
    pf_label = f"{float(payout_factor):g}" if not isinstance(payout_factor, pd.Series) else "series"
    fig.text(
        0.5,
        0.02,
        f"Basis: {pnl['score_basis']} | PF={pf_label} | Worst single round: £{worst_round:+,.2f} | "
        f"Stake: TVL/{concurrent_rounds} (£{pnl['per_round_stake_initial']:.2f} initial, {settlement_rounds}-era lock, {mode_label}) | "
        f"{pnl['payout_rule_summary']} | FX: {pnl['fx_status']}",
        ha="center",
        va="bottom",
        fontsize=8.4,
        color="#475569",
    )
    plt.tight_layout(rect=(0.0, 0.055, 1.0, rect_top))
    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_path, dpi=140)
    plt.show()
    plt.close(fig)
    del fig
    gc.collect()
    return pnl


def plot_cumulative_profit_gain(
    primary_equity: pd.Series,
    baseline_equity: pd.Series,
    *,
    title: str = "Cumulative profit gain: Realistic Live vs. Conservative Floor",
    ylabel: str = "Cumulative extra profit (£)",
    xlabel: Optional[str] = None,
    era_dates: Optional[Union[pd.Series, Mapping[Any, Any]]] = None,
    save_path: Optional[Any] = None,
) -> pd.Series:
    """Plot cumulative extra £ profit of a primary staking equity curve over a baseline curve with zero-baseline shading."""

    if not isinstance(primary_equity, pd.Series) or not isinstance(baseline_equity, pd.Series):
        return pd.Series(dtype=np.float64)

    s_primary = pd.to_numeric(primary_equity, errors="coerce").dropna()
    s_baseline = pd.to_numeric(baseline_equity, errors="coerce").dropna()
    gain = (s_primary - s_baseline).dropna()
    if len(gain) == 0:
        return pd.Series(dtype=np.float64)

    x_vals = gain.index.to_numpy()
    y_vals = gain.to_numpy(dtype=np.float64)
    is_dt = pd.api.types.is_datetime64_any_dtype(x_vals) or isinstance(x_vals[0], (pd.Timestamp, np.datetime64))

    fig, ax = plt.subplots(figsize=(14.5, 4.8), facecolor="white")
    ax.set_facecolor("white")

    _shade_financial_quarters(ax, x_vals, era_dates=era_dates, era_ids=x_vals if not is_dt else None)
    ax.axhline(0.0, color="#94a3b8", linewidth=0.9, alpha=0.65, zorder=1)
    ax.fill_between(x_vals, y_vals, 0.0, color="#1f77b4", alpha=0.25, zorder=2)
    ax.plot(x_vals, y_vals, color="#1f77b4", linewidth=2.4, zorder=3)

    final_val = float(y_vals[-1])
    val_label = f"£{final_val:,.0f}" if abs(final_val) >= 100.0 else f"£{final_val:,.2f}"
    ax.annotate(
        val_label,
        xy=(x_vals[-1], final_val),
        xytext=(-6, -14 if final_val >= 0.0 else 10),
        textcoords="offset points",
        ha="right",
        va="top" if final_val >= 0.0 else "bottom",
        fontsize=11.0,
        fontweight="bold",
        color="#1e293b",
        zorder=5,
    )

    ax.yaxis.set_major_formatter(FuncFormatter(_format_gbp_tick))
    ax.set_title(title, loc="left", fontsize=13.0, fontweight="bold", pad=10, color="#1e293b")
    ax.set_ylabel(ylabel, fontsize=11.0, color="#334155")
    ax.set_xlabel(
        xlabel or ("Validation Date (Alternating Financial Quarters)" if is_dt else "Validation Era"),
        fontsize=11.0,
        color="#334155",
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#334155")
    ax.spines["bottom"].set_color("#334155")
    ax.tick_params(colors="#334155")

    fig.tight_layout()
    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=140)
    plt.show()
    plt.close(fig)
    del fig
    gc.collect()
    return gain


def _plot_mc_distribution_panel(
    ax_hist: Any,
    finals: np.ndarray,
    mc: Mapping[str, Any],
    *,
    start_cap: float,
    prob_profit: float,
    prob_loss: float,
) -> None:
    """Render final-wallet histogram with loss/profit zones and quantile markers."""
    actual_end = float(mc["actual_end_capital"])
    med_val = float(mc["mc_median_final_stake"])
    p05_val = float(mc["mc_p05_final_stake"])
    p95_val = float(mc["mc_p95_final_stake"])
    f_min, f_max = float(np.min(finals)), float(np.max(finals))
    span = max(f_max - f_min, start_cap * 0.04)
    x_lo = max(0.0, min(f_min, start_cap) - 0.08 * span)
    x_hi = max(f_max, start_cap) + 0.08 * span

    ax_hist.axvspan(x_lo, start_cap, color="#fee2e2", alpha=0.35, zorder=0, label=f"Losing zone (< £{start_cap:,.0f}: {prob_loss:.1f}%)")
    ax_hist.axvspan(start_cap, x_hi, color="#dcfce7", alpha=0.35, zorder=0, label=f"Winning zone (> £{start_cap:,.0f}: {prob_profit:.1f}%)")
    if f_max - f_min <= 1e-6:
        ax_hist.bar([start_cap], [len(finals)], width=max(10.0, start_cap * 0.02), color="#64748b", alpha=0.8, edgecolor="white")
    else:
        counts, bin_edges = np.histogram(finals, bins=32)
        bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
        bar_colors = ["#dc2626" if c < start_cap else "#059669" for c in bin_centers]
        ax_hist.bar(bin_centers, counts, width=np.diff(bin_edges) * 0.92, color=bar_colors, alpha=0.78, edgecolor="white", zorder=2)

    ax_hist.axvline(start_cap, color="#0f172a", linestyle="--", linewidth=1.8, zorder=4, label=f"Start (£{start_cap:,.0f})")
    rf_end = float(mc.get("risk_free_end_capital_gbp", np.nan))
    rf_ann = float(mc.get("risk_free_rate_annual", DEFAULT_RISK_FREE_RATE_ANNUAL))
    if np.isfinite(rf_end) and rf_end > start_cap + 1.0:
        p_rf = float(mc.get("mc_prob_beat_risk_free_pct", 0.0))
        ax_hist.axvline(rf_end, color="#b45309", linestyle="--", linewidth=1.7, zorder=4, label=f"{rf_ann*100:.0f}%/yr Cash (£{rf_end:,.0f} | Beat={p_rf:.1f}%)")
    ax_hist.axvline(med_val, color="#b91c1c" if med_val < start_cap else "#047857", linestyle="-", linewidth=2.3, zorder=5, label=f"Median / 50th (£{med_val:,.2f})")
    ax_hist.axvline(p05_val, color="#991b1b", linestyle=":", linewidth=1.6, zorder=4, label=f"5th Pct (£{p05_val:,.2f})")
    ax_hist.axvline(p95_val, color="#15803d", linestyle=":", linewidth=1.6, zorder=4, label=f"95th Pct (£{p95_val:,.2f})")
    ax_hist.axvline(actual_end, color="#1d4ed8", linestyle="-.", linewidth=1.5, zorder=4, label=f"Actual Path End (£{actual_end:,.2f})")
    ax_hist.set_xlim(x_lo, x_hi)
    ax_hist.set_xlabel("Final One-Wallet Balance (£)")
    ax_hist.set_ylabel(f"Number of Simulated Paths (out of {mc['n_sims']:,})")
    ax_hist.set_title(f"Final Wallet Distribution — {prob_profit:.1f}% Win / {prob_loss:.1f}% Lose", fontsize=11.5, fontweight="bold", pad=8)
    ax_hist.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.3)


def _plot_mc_pnl_fan_panel(
    ax_fan: Any,
    sim_eq_paths: np.ndarray,
    actual_eq_path: np.ndarray,
    *,
    start_cap: float,
    n_sims: int,
) -> None:
    """Render cumulative P&L paths with 25th/50th/75th percentile fan curves."""

    if sim_eq_paths.ndim != 2 or sim_eq_paths.shape[0] == 0 or sim_eq_paths.shape[1] == 0:
        return
    pnl_paths = np.hstack([np.zeros((sim_eq_paths.shape[0], 1), dtype=np.float64), sim_eq_paths - start_cap])
    steps_fan = np.arange(pnl_paths.shape[1], dtype=np.int64)
    ax_fan.plot(steps_fan, pnl_paths.T, color="#94a3b8", alpha=0.14, linewidth=0.75, zorder=1)
    ax_fan.plot([], [], color="#94a3b8", alpha=0.55, linewidth=1.2, label=f"All {n_sims:,} Simulated Paths")

    p25_curve = np.percentile(pnl_paths, 25.0, axis=0)
    p50_curve = np.percentile(pnl_paths, 50.0, axis=0)
    p75_curve = np.percentile(pnl_paths, 75.0, axis=0)
    p25_end, p50_end, p75_end = float(p25_curve[-1]), float(p50_curve[-1]), float(p75_curve[-1])

    ax_fan.axhline(0.0, color="#0f172a", linestyle="--", linewidth=1.3, zorder=3, label="Break-even (£0 P&L)")
    if len(actual_eq_path) == sim_eq_paths.shape[1]:
        actual_pnl_curve = np.concatenate(([0.0], actual_eq_path - start_cap))
        ax_fan.plot(steps_fan, actual_pnl_curve, color="#7c3aed", linestyle="-.", linewidth=1.5, alpha=0.85, zorder=4, label=f"Actual Path (£{float(actual_pnl_curve[-1]):+,.2f})")

    ax_fan.plot(steps_fan, p75_curve, color="#059669", linewidth=2.2, zorder=5, label=f"75th Percentile (£{p75_end:+,.2f})")
    ax_fan.plot(steps_fan, p50_curve, color="#1d4ed8", linewidth=2.6, zorder=6, label=f"Median / 50th Pct (£{p50_end:+,.2f})")
    ax_fan.plot(steps_fan, p25_curve, color="#dc2626", linewidth=2.2, zorder=5, label=f"25th Percentile (£{p25_end:+,.2f})")

    y_min, y_max = float(np.min(pnl_paths)), float(np.max(pnl_paths))
    y_span = max(y_max - y_min, start_cap * 0.05)
    y_lo, y_hi = min(y_min, 0.0) - 0.08 * y_span, max(y_max, 0.0) + 0.08 * y_span
    if y_lo < 0.0:
        ax_fan.axhspan(y_lo, 0.0, color="#fee2e2", alpha=0.22, zorder=0)
    ax_fan.set_ylim(y_lo, y_hi)
    ax_fan.set_xlim(0, max(1, int(steps_fan[-1])) * 1.07)

    for y_end, color, tag in ((p75_end, "#059669", "75th"), (p50_end, "#1d4ed8", "Median"), (p25_end, "#dc2626", "25th")):
        ax_fan.annotate(f"{tag}: £{y_end:+,.0f}", xy=(steps_fan[-1], y_end), xytext=(6, 0), textcoords="offset points", va="center", ha="left", fontsize=8.2, fontweight="bold", color=color)

    ax_fan.yaxis.set_major_formatter(FuncFormatter(_format_signed_gbp_tick))
    ax_fan.set_xlabel("Simulated Week (Era Step)")
    ax_fan.set_ylabel("Cumulative P&L (£)")
    ax_fan.set_title(f"Cleaner Monte Carlo Simulation Paths — Cumulative P&L (£) Across {n_sims:,} Runs (25th / Median / 75th)", fontsize=11.5, fontweight="bold", pad=8)
    ax_fan.legend(loc="upper left", ncol=3, frameon=True, facecolor="white", framealpha=0.92, fontsize=8.3)
    del pnl_paths


def plot_stake_pnl_monte_carlo(
    per_era_corr: pd.Series,
    *,
    per_era_mmc: Optional[pd.Series] = None,
    per_era_ncorr: Optional[pd.Series] = None,
    per_era_nmmc: Optional[pd.Series] = None,
    per_era_fnc: Optional[pd.Series] = None,
    use_fnc_as_ncorr: bool = False,
    mmc_is_proxy: bool = False,
    title: str = "Model",
    total_capital: Optional[float] = None,
    initial_stake: float = 1000.0,
    concurrent_rounds: float = CLASSIC_CONCURRENT_ROUNDS,
    settlement_rounds: int = CLASSIC_SETTLEMENT_ROUNDS,
    corr_weight: Optional[float] = None,
    mmc_weight: Optional[float] = None,
    payout_factor: Union[float, pd.Series] = 1.0,
    clip_min: Optional[float] = None,
    clip_max: Optional[float] = None,
    neutral_churn: Optional[Union[float, pd.Series]] = None,
    churn_penalty: Optional[Union[float, pd.Series]] = None,
    payout_rule: str = "auto",
    staking_mode: str = "compound",
    stride: int = 1,
    n_sims: int = 500,
    block_size: int = 12,
    random_state: int = 42,
    era_dates: Optional[Union[pd.Series, Mapping[Any, Any]]] = None,
    save_path: Optional[Any] = None,
    retain_paths: bool = True,
    sampling_method: str = "standard",
    stake_fraction: float = 1.0,
) -> Dict[str, Any]:
    """Plot a plain-English 2-panel ONE-WALLET Monte Carlo risk chart with a verdict-first banner and example paths."""

    mc = simulate_stake_pnl_monte_carlo(
        per_era_corr, per_era_mmc=per_era_mmc, per_era_ncorr=per_era_ncorr, per_era_nmmc=per_era_nmmc,
        per_era_fnc=per_era_fnc, use_fnc_as_ncorr=use_fnc_as_ncorr,
        mmc_is_proxy=mmc_is_proxy, total_capital=total_capital, initial_stake=initial_stake,
        concurrent_rounds=concurrent_rounds, settlement_rounds=settlement_rounds,
        corr_weight=corr_weight, mmc_weight=mmc_weight, payout_factor=payout_factor,
        clip_min=clip_min, clip_max=clip_max, neutral_churn=neutral_churn, churn_penalty=churn_penalty,
        payout_rule=payout_rule, staking_mode=staking_mode, stride=stride, n_sims=n_sims,
        block_size=block_size, random_state=random_state, title=title, era_dates=era_dates,
        retain_paths=True, sampling_method=sampling_method, stake_fraction=stake_fraction,
    )
    finals = np.asarray(mc["final_stakes"], dtype=np.float64)
    if len(finals) == 0:
        return mc

    start_cap = float(mc["start_capital"])
    prob_profit = float(mc["mc_prob_profit_pct"])
    prob_loss = max(0.0, 100.0 - prob_profit)
    mode_label = "Compounding" if str(mc["staking_mode"]).lower() == "compound" else "Constant Stake"
    banner_styles = {
        "loss": ("#fef2f2", "#dc2626", "#991b1b"),
        "profit": ("#ecfdf5", "#059669", "#065f46"),
    }
    banner_bg, banner_edge, banner_fg = banner_styles.get(str(mc.get("mc_verdict_status", "flat")), ("#f8fafc", "#64748b", "#334155"))

    fig = plt.figure(figsize=(16.5, 11.4), facecolor="white")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1.0], height_ratios=[1.0, 1.08], hspace=0.34, wspace=0.18)
    ax_hist, ax_paths, ax_fan = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])
    for ax in (ax_hist, ax_paths, ax_fan):
        ax.set_facecolor("white")
        ax.grid(axis="y", color="#e2e8f0", linewidth=0.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    _plot_mc_distribution_panel(ax_hist, finals, mc, start_cap=start_cap, prob_profit=prob_profit, prob_loss=prob_loss)

    lose_ex, win_ex = mc.get("example_losing_path"), mc.get("example_winning_path")
    ax_paths.axhline(start_cap, color="#0f172a", linestyle="--", linewidth=1.4, label=f"Start (£{start_cap:,.0f})")
    if lose_ex is not None:
        _plot_monte_carlo_example_path(ax_paths, lose_ex, "#dc2626", "Example Losing Path")
    if win_ex is not None:
        _plot_monte_carlo_example_path(ax_paths, win_ex, "#059669", "Example Winning Path")
    if lose_ex is None and win_ex is None:
        ax_paths.text(0.5, 0.5, f"All {mc['n_sims']:,} simulated paths stayed flat at £{start_cap:,.2f}\n(constant prediction — zero active signal).", transform=ax_paths.transAxes, ha="center", va="center", fontsize=10.0, color="#475569", bbox={"boxstyle": "round,pad=0.5", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"})
    path_arrays = [np.asarray(ex["equity_path"], dtype=np.float64) for ex in (lose_ex, win_ex) if ex is not None and ex.get("equity_path") is not None]
    paths_ylim = _compute_wallet_ylim(path_arrays, start_cap)
    if paths_ylim is not None:
        ax_paths.set_ylim(*paths_ylim)
    ax_paths.set_xlabel("Simulated Week (Era Step)")
    ax_paths.set_ylabel("One-Wallet Balance (£)")
    ax_paths.set_title("Drawdown (Mid-Path Dip) vs Final Balance — Example Paths", fontsize=11.5, fontweight="bold", pad=8)
    ax_paths.legend(loc="best", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.3)

    sim_eq_paths = np.asarray(mc.get("sim_equity_paths", np.empty((0, 0))), dtype=np.float64)
    actual_eq_path = np.asarray(mc.get("actual_equity_path", np.empty(0)), dtype=np.float64)
    _plot_mc_pnl_fan_panel(ax_fan, sim_eq_paths, actual_eq_path, start_cap=start_cap, n_sims=int(mc["n_sims"]))

    fig.suptitle(f"One-Wallet Monte Carlo — {title}  [{mc['score_basis']}]", fontsize=13.0, fontweight="bold", y=0.985)
    fig.text(0.5, 0.935, textwrap.fill(str(mc["mc_verdict_text"]), width=110), ha="center", va="top", fontsize=9.6, fontweight="bold", color=banner_fg, bbox={"boxstyle": "round,pad=0.45", "facecolor": banner_bg, "edgecolor": banner_edge, "linewidth": 1.6})
    prec_str = str(mc.get("mc_precision_note", ""))
    caveat_str = str(mc.get("mc_stationarity_caveat", ""))
    footer_line = (
        f"{mc['mc_drawdown_explanation_line']}  |  One-Wallet MC ({mode_label}, TVL/{concurrent_rounds}, "
        f"{settlement_rounds}-era lock, block_size={mc['block_size']}, {mc.get('sampling_method', 'standard')})"
        + (f"\n{prec_str}" if prec_str else "")
        + (f"\n{caveat_str}" if caveat_str else "")
    )
    fig.text(0.5, 0.012, footer_line, ha="center", va="bottom", fontsize=8.0, color="#334155")
    fig.subplots_adjust(left=0.06, right=0.95, top=0.835, bottom=0.075)
    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_path, dpi=140)
    plt.show()
    plt.close(fig)
    del fig
    gc.collect()
    if not retain_paths:
        mc["sim_equity_paths"] = np.empty((0, 0), dtype=np.float64)
    del sim_eq_paths
    gc.collect()
    return mc


def _save_and_show_mc_overlay_fig(
    fig: Any,
    save_dir: Optional[Any],
    save_stem: Optional[str],
    suffix: str,
) -> None:
    """Save (when requested), show, and close a single Monte Carlo overlay figure."""

    if save_dir is not None and save_stem is not None:
        out_path = Path(save_dir) / f"{save_stem}_{suffix}.png"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=140)
    plt.show()
    plt.close(fig)
    del fig
    gc.collect()


def plot_stake_pnl_monte_carlo_overlay(
    primary_mc: Mapping[str, Any],
    baseline_mc: Mapping[str, Any],
    *,
    primary_label: str = "Best Model [Walk-Forward]",
    baseline_label: str = "RandomShuffle [Noise Floor]",
    sota_mc: Optional[Mapping[str, Any]] = None,
    sota_label: str = "v6 Benchmark Ceiling [Empirical]",
    title_prefix: str = "2B",
    save_dir: Optional[Any] = None,
    save_stem: Optional[str] = None,
) -> None:
    """Plot 3 separate Monte Carlo overlay figures (Distribution, Example Paths, P&L Fan) comparing primary, baseline, and optional SOTA."""

    p_finals = np.asarray(primary_mc.get("final_stakes", np.empty(0)), dtype=np.float64)
    b_finals = np.asarray(baseline_mc.get("final_stakes", np.empty(0)), dtype=np.float64)
    if len(p_finals) == 0 or len(b_finals) == 0:
        return
    s_finals = np.asarray(sota_mc.get("final_stakes", np.empty(0)), dtype=np.float64) if sota_mc is not None else np.empty(0)
    has_sota = len(s_finals) > 0

    start_cap = float(primary_mc.get("start_capital", 1000.0))
    p_dist_fill, p_dist_line = "#10b981", "#047857"
    b_dist_fill, b_dist_line = "#f59e0b", "#b45309"
    s_dist_fill, s_dist_line = "#14b8a6", "#0f766e"
    p_fan_fill, p_fan_line = "#8b5cf6", "#6d28d9"
    b_fan_fill, b_fan_line = "#fb923c", "#ea580c"
    s_fan_fill, s_fan_line = "#14b8a6", "#0f766e"
    title_suffix = f"{primary_label} vs {baseline_label}" + (f" vs {sota_label}" if has_sota else "")

    # 1) Final Wallet Distribution Overlay
    fig1, ax1 = plt.subplots(figsize=(13.5, 5.2), facecolor="white")
    ax1.set_facecolor("white")
    combined_f = np.concatenate([p_finals, b_finals, s_finals] if has_sota else [p_finals, b_finals])
    f_min, f_max = float(np.min(combined_f)), float(np.max(combined_f))
    non_sota_max = max(float(np.max(p_finals)), float(np.max(b_finals)), start_cap)
    use_log_dist = has_sota and float(np.max(s_finals)) > non_sota_max * 2.5 and f_min > 0.0
    if use_log_dist:
        bins = np.geomspace(max(1.0, f_min * 0.9), f_max * 1.1, 40)
    else:
        span = max(f_max - f_min, start_cap * 0.05)
        bins = np.linspace(max(0.0, f_min - 0.04 * span), f_max + 0.04 * span, 36)
    ax1.hist(b_finals, bins=bins, color=b_dist_fill, alpha=0.45, edgecolor="white", label=f"{baseline_label} (P(Profit)={float(baseline_mc.get('mc_prob_profit_pct', 0.0)):.1f}%)")
    ax1.hist(p_finals, bins=bins, color=p_dist_fill, alpha=0.52, edgecolor="white", label=f"{primary_label} (P(Profit)={float(primary_mc.get('mc_prob_profit_pct', 0.0)):.1f}%)")
    if has_sota:
        ax1.hist(s_finals, bins=bins, color=s_dist_fill, alpha=0.38, edgecolor="white", label=f"{sota_label} (P(Profit)={float(sota_mc.get('mc_prob_profit_pct', 0.0)):.1f}%)")
    p_med = float(primary_mc.get("mc_median_final_stake", np.median(p_finals)))
    b_med = float(baseline_mc.get("mc_median_final_stake", np.median(b_finals)))
    ax1.axvline(start_cap, color="#0f172a", linestyle="--", linewidth=1.6, label=f"Start (£{start_cap:,.0f})")
    rf_end_ov = float(primary_mc.get("risk_free_end_capital_gbp", np.nan))
    rf_ann_ov = float(primary_mc.get("risk_free_rate_annual", DEFAULT_RISK_FREE_RATE_ANNUAL))
    if np.isfinite(rf_end_ov) and rf_end_ov > start_cap + 1.0:
        ax1.axvline(rf_end_ov, color="#b45309", linestyle="--", linewidth=1.8, label=f"{rf_ann_ov*100:.0f}%/yr Risk-Free Cash (£{rf_end_ov:,.0f})")
    ax1.axvline(b_med, color=b_dist_line, linestyle="-.", linewidth=2.0, label=f"{baseline_label} Median (£{b_med:,.2f})")
    ax1.axvline(p_med, color=p_dist_line, linestyle="-", linewidth=2.3, label=f"{primary_label} Median (£{p_med:,.2f})")
    if has_sota:
        s_med = float(sota_mc.get("mc_median_final_stake", np.median(s_finals)))
        ax1.axvline(s_med, color=s_dist_line, linestyle=":", linewidth=2.2, label=f"{sota_label} Median (£{s_med:,.2f})")
    if use_log_dist:
        ax1.set_xscale("log")
        ax1.xaxis.set_major_formatter(FuncFormatter(_format_gbp_tick))
        ax1.xaxis.set_minor_formatter(NullFormatter())
    else:
        ax1.xaxis.set_major_formatter(FuncFormatter(_format_gbp_tick))
    ax1.set_xlabel("Final One-Wallet Balance (£)")
    ax1.set_ylabel("Simulated Paths")
    ax1.set_title(f"{title_prefix}-Overlay (1/3). Final Wallet Distribution — {title_suffix}", fontsize=12.0, fontweight="bold", pad=10)
    ax1.grid(axis="y", color="#e2e8f0", linewidth=0.8)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.4)
    fig1.tight_layout()
    _save_and_show_mc_overlay_fig(fig1, save_dir, save_stem, "mc_overlay_1_distribution")

    # 2) Example Paths Overlay (Winning & Losing Example Paths)
    fig2, ax2 = plt.subplots(figsize=(13.5, 5.2), facecolor="white")
    ax2.set_facecolor("white")
    ax2.axhline(start_cap, color="#0f172a", linestyle="--", linewidth=1.4, label=f"Start (£{start_cap:,.0f})")
    path_specs = [
        (primary_mc.get("example_winning_path"), "#059669", "-", f"{primary_label} Winning"),
        (primary_mc.get("example_losing_path"), "#dc2626", "-", f"{primary_label} Losing"),
        (baseline_mc.get("example_winning_path"), "#2563eb", "--", f"{baseline_label} Winning"),
        (baseline_mc.get("example_losing_path"), "#9333ea", ":", f"{baseline_label} Losing"),
    ]
    if sota_mc is not None:
        path_specs.extend([
            (sota_mc.get("example_winning_path"), "#0d9488", "-.", f"{sota_label} Winning"),
            (sota_mc.get("example_losing_path"), "#115e59", ":", f"{sota_label} Losing"),
        ])
    path_arrays: List[np.ndarray] = []
    non_sota_path_arrays: List[np.ndarray] = []
    for ex, col, ls, lbl in path_specs:
        if ex is not None and ex.get("equity_path") is not None:
            arr = np.asarray(ex["equity_path"], dtype=np.float64)
            steps = np.arange(len(arr))
            ax2.plot(
                steps,
                arr,
                color=col,
                linestyle=ls,
                linewidth=2.0 if ls == "-" else 1.6,
                alpha=0.90 if ls == "-" else 0.78,
                label=f"{lbl}: End £{float(ex['final_val']):,.0f} (Dip {float(ex['max_drawdown_pct']):.1f}%)",
            )
            path_arrays.append(arr)
            if sota_label not in lbl:
                non_sota_path_arrays.append(arr)
    all_p_finite = np.concatenate([a[np.isfinite(a)] for a in path_arrays]) if path_arrays else np.array([start_cap])
    non_sota_p_max = float(np.max(np.concatenate([a[np.isfinite(a)] for a in non_sota_path_arrays]))) if non_sota_path_arrays else start_cap
    if sota_mc is not None and float(np.max(all_p_finite)) > max(non_sota_p_max, start_cap) * 2.5 and float(np.min(all_p_finite)) > 0.0:
        ax2.set_yscale("log")
        ax2.set_ylim(max(1.0, float(np.min(all_p_finite)) * 0.85), float(np.max(all_p_finite)) * 1.25)
        ax2.yaxis.set_major_formatter(FuncFormatter(_format_gbp_tick))
        ax2.yaxis.set_minor_formatter(NullFormatter())
    else:
        paths_ylim = _compute_wallet_ylim(path_arrays, start_cap)
        if paths_ylim is not None:
            ax2.set_ylim(*paths_ylim)
        ax2.yaxis.set_major_formatter(FuncFormatter(_format_gbp_tick))
    ax2.set_xlabel("Simulated Week (Era Step)")
    ax2.set_ylabel("One-Wallet Balance (£)")
    ax2.set_title(f"{title_prefix}-Overlay (2/3). Example Paths — {title_suffix}", fontsize=12.0, fontweight="bold", pad=10)
    ax2.grid(axis="y", color="#e2e8f0", linewidth=0.8)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="best", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.2)
    fig2.tight_layout()
    _save_and_show_mc_overlay_fig(fig2, save_dir, save_stem, "mc_overlay_2_example_paths")

    # 3) Simulated P&L Fan Chart Overlay (25th–75th IQR + Median)
    p_sim = np.asarray(primary_mc.get("sim_equity_paths", np.empty((0, 0))), dtype=np.float64)
    b_sim = np.asarray(baseline_mc.get("sim_equity_paths", np.empty((0, 0))), dtype=np.float64)
    s_sim = np.asarray(sota_mc.get("sim_equity_paths", np.empty((0, 0))), dtype=np.float64) if sota_mc is not None else np.empty((0, 0))
    has_sota_sim = s_sim.ndim == 2 and s_sim.shape[0] > 0
    if p_sim.ndim == 2 and p_sim.shape[0] > 0 and b_sim.ndim == 2 and b_sim.shape[0] > 0:
        fig3, ax3 = plt.subplots(figsize=(13.5, 5.4), facecolor="white")
        ax3.set_facecolor("white")
        p_pnl = np.hstack([np.zeros((p_sim.shape[0], 1), dtype=np.float64), p_sim - start_cap])
        b_pnl = np.hstack([np.zeros((b_sim.shape[0], 1), dtype=np.float64), b_sim - start_cap])
        steps_p = np.arange(p_pnl.shape[1], dtype=np.int64)
        steps_b = np.arange(b_pnl.shape[1], dtype=np.int64)

        b_p25, b_p50, b_p75 = np.percentile(b_pnl, [25.0, 50.0, 75.0], axis=0)
        p_p25, p_p50, p_p75 = np.percentile(p_pnl, [25.0, 50.0, 75.0], axis=0)

        ax3.axhline(0.0, color="#0f172a", linestyle="--", linewidth=1.3, zorder=2, label="Break-even (£0 P&L)")
        if has_sota_sim:
            s_pnl = np.hstack([np.zeros((s_sim.shape[0], 1), dtype=np.float64), s_sim - start_cap])
            steps_s = np.arange(s_pnl.shape[1], dtype=np.int64)
            s_p25, s_p50, s_p75 = np.percentile(s_pnl, [25.0, 50.0, 75.0], axis=0)
            ax3.fill_between(steps_s, s_p25, s_p75, color=s_fan_fill, alpha=0.20, zorder=1, label=f"{sota_label} 25th–75th IQR")
            ax3.plot(steps_s, s_p50, color=s_fan_line, linestyle=":", linewidth=2.2, zorder=3, label=f"{sota_label} Median (£{float(s_p50[-1]):+,.2f})")
            if float(np.max(s_p75)) > max(float(np.max(p_p75)), float(np.max(b_p75)), start_cap) * 2.5:
                ax3.set_yscale("symlog", linthresh=max(start_cap * 0.25, 250.0))
        ax3.fill_between(steps_b, b_p25, b_p75, color=b_fan_fill, alpha=0.24, zorder=1, label=f"{baseline_label} 25th–75th IQR")
        ax3.plot(steps_b, b_p50, color=b_fan_line, linestyle="-.", linewidth=2.2, zorder=3, label=f"{baseline_label} Median (£{float(b_p50[-1]):+,.2f})")
        ax3.fill_between(steps_p, p_p25, p_p75, color=p_fan_fill, alpha=0.26, zorder=2, label=f"{primary_label} 25th–75th IQR")
        ax3.plot(steps_p, p_p50, color=p_fan_line, linestyle="-", linewidth=2.5, zorder=4, label=f"{primary_label} Median (£{float(p_p50[-1]):+,.2f})")

        ax3.yaxis.set_major_formatter(FuncFormatter(_format_signed_gbp_tick))
        ax3.set_xlabel("Simulated Week (Era Step)")
        ax3.set_ylabel("Cumulative P&L (£)")
        ax3.set_title(f"{title_prefix}-Overlay (3/3). Simulated P&L Fan Chart (IQR & Median) — {title_suffix}", fontsize=12.0, fontweight="bold", pad=10)
        ax3.grid(axis="y", color="#e2e8f0", linewidth=0.8)
        ax3.spines["top"].set_visible(False)
        ax3.spines["right"].set_visible(False)
        ax3.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.4)
        fig3.tight_layout()
        _save_and_show_mc_overlay_fig(fig3, save_dir, save_stem, "mc_overlay_3_fan_chart")


def _plot_monte_carlo_example_path(
    ax_paths: Any,
    example_path: Dict[str, Any],
    color: str,
    tag: str,
) -> None:
    """Plot an annotated Monte Carlo example equity path showing peak, trough dip, and final balance."""
    arr = np.asarray(example_path["equity_path"], dtype=np.float64)
    steps = np.arange(len(arr))
    pk_i, pk_v = int(example_path["peak_idx"]), float(example_path["peak_val"])
    tr_i, tr_v = int(example_path["trough_idx"]), float(example_path["trough_val"])
    fn_v = float(example_path["final_val"])
    dd_v = float(example_path["max_drawdown_pct"])
    ax_paths.plot(steps, arr, color=color, linewidth=1.9, alpha=0.9, label=f"{tag}: End £{fn_v:,.0f} (Max Dip {dd_v:.1f}%)")
    ax_paths.scatter([pk_i], [pk_v], color=color, marker="^", s=65, zorder=5)
    ax_paths.scatter([tr_i], [tr_v], color=color, marker="v", s=65, zorder=5)
    ax_paths.scatter([len(arr) - 1], [fn_v], color=color, marker="o", s=55, zorder=5)
    if tr_i > pk_i and pk_v > tr_v:
        ax_paths.plot([pk_i, tr_i], [pk_v, tr_v], color=color, linestyle=":", linewidth=1.3, alpha=0.85)
    ax_paths.annotate(
        f"Peak £{pk_v:,.0f}",
        xy=(pk_i, pk_v),
        xytext=(0, 8),
        textcoords="offset points",
        ha="center",
        fontsize=7.8,
        fontweight="bold",
        color=color,
    )
    ax_paths.annotate(
        f"Dip {dd_v:.1f}%\n(£{tr_v:,.0f})",
        xy=(tr_i, tr_v),
        xytext=(0, -20),
        textcoords="offset points",
        ha="center",
        fontsize=7.6,
        color=color,
    )
    ax_paths.annotate(
        f"Final £{fn_v:,.0f}",
        xy=(len(arr) - 1, fn_v),
        xytext=(-6, 6),
        textcoords="offset points",
        ha="right",
        fontsize=7.8,
        fontweight="bold",
        color=color,
    )


def _format_signed_gbp_tick(value: float, _tick_pos: Any) -> str:
    """Format a signed GBP currency axis tick allowing negative cumulative P&L values."""
    if value < -1e-6:
        return f"-£{abs(value):,.0f}"
    if value > 1e-6:
        return f"+£{value:,.0f}"
    return "£0"


def _extract_cv_split_index(col_name: str) -> int:
    """Extract the integer fold index from a scikit-learn `split<N>_test_score` column name."""
    return int(col_name[len("split") : col_name.index("_test_score")])


def _strip_estimator_param_prefix(col_name: Any) -> str:
    """Strip a leading `estimator__` prefix from a CV parameter column name."""
    name_str = str(col_name)
    return name_str[len("estimator__") :] if name_str.startswith("estimator__") else name_str


def build_quick_results_df(
    search_or_results: Any,
    *,
    era_dates: Optional[Union[pd.Series, Mapping[Any, Any]]] = None,
) -> pd.DataFrame:
    """Build a flat candidate results table with score_version, extended CV metrics, one-wallet OOF staking P&L scalars, and hyperparameters."""
    _TIME_GUARD_CONFIG["cv_active"] = False
    set_active_fold_start(None)
    with _ABORTED_CANDIDATE_LOCK:
        _ABORTED_CANDIDATE_KEYS.clear()
    cv_res = getattr(search_or_results, "cv_results_", search_or_results)
    if not cv_res:
        _CV_FOLD_METRIC_LOG.clear()
        return pd.DataFrame()
    df = pd.DataFrame(cv_res)
    if "mean_test_score" in df.columns:
        df["mean_test_score_pct"] = (df["mean_test_score"].astype(float) * 100.0).round(2)

    # Attach per-candidate extended metrics & one-wallet OOF staking P&L scalars logged by `candidate_score`
    split_cols = sorted(
        [col for col in df.columns if col.startswith("split") and col.endswith("_test_score")],
        key=_extract_cv_split_index,
    )
    trials_era_corrs_map: Dict[int, pd.Series] = {}
    if _CV_FOLD_METRIC_LOG and split_cols:
        expected_entries = len(df) * len(split_cols)
        if len(_CV_FOLD_METRIC_LOG) < expected_entries:
            print(
                f"  [CV Metric Log Notice] Captured {len(_CV_FOLD_METRIC_LOG)}/{expected_entries} fold records "
                "(multi-process n_jobs != 1 does not share in-memory _CV_FOLD_METRIC_LOG across workers; "
                "use n_jobs=1 for complete per-trial OOF matrices)."
            )
        metric_specs = (
            ("mean_numerai_corr", "numerai_corr", 4),
            ("mean_era_corr_std", "era_corr_std", 4),
            ("mean_positive_era_pct", "positive_era_pct", 2),
            ("mean_era_consistency_pct", "era_consistency_pct", 2),
            ("mean_directional_accuracy_pct", "directional_accuracy_pct", 2),
            ("mean_accurate_pct", "accurate_pct", 2),
            ("mean_underforecast_pct", "underforecast_pct", 2),
            ("mean_extreme_underforecast_pct", "extreme_underforecast_pct", 2),
            ("mean_overforecast_pct", "overforecast_pct", 2),
            ("mean_extreme_overforecast_pct", "extreme_overforecast_pct", 2),
            ("mean_sharpe", "sharpe", 4),
            ("mean_spearman", "spearman", 4),
            ("mean_mae", "mae", 4),
            ("mean_forecast_bias", "forecast_bias", 4),
            ("mean_corr_drawdown", "corr_drawdown", 4),
        )
        pnl_scalar_keys = (
            "start_capital",
            "end_capital",
            "total_profit",
            "total_return_pct",
            "money_drawdown_pct",
            "max_drawdown_gbp",
            "worst_round_gbp",
        )
        used_mask = [False] * len(_CV_FOLD_METRIC_LOG)
        score_versions_col: List[str] = []
        agg_cols: Dict[str, List[float]] = {out_col: [] for out_col, _, _ in metric_specs}
        pnl_cols: Dict[str, List[float]] = {k: [] for k in pnl_scalar_keys}
        for row_idx in range(len(df)):
            matched_records: List[Dict[str, Any]] = []
            for s_col in split_cols:
                score_val = float(df.loc[row_idx, s_col])
                if not np.isfinite(score_val):
                    continue
                for log_idx, rec in enumerate(_CV_FOLD_METRIC_LOG):
                    logged_score = float(rec.get("score_value", rec["numerai_corr"]))
                    if not used_mask[log_idx] and abs(logged_score - score_val) <= 1e-12:
                        used_mask[log_idx] = True
                        matched_records.append(rec)
                        break
            if matched_records:
                score_versions_col.append(str(matched_records[0].get("score_version", "v0_default")))
            else:
                score_versions_col.append("unknown")
            non_cold_records = [rec for rec in matched_records if not rec.get("is_cold_start_fold", False)]
            effective_records = non_cold_records if non_cold_records else matched_records
            for out_col, src_key, decimals in metric_specs:
                if effective_records:
                    val = float(np.mean([float(rec.get(src_key, np.nan)) for rec in effective_records]))
                    agg_cols[out_col].append(round(val, decimals))
                else:
                    agg_cols[out_col].append(np.nan)
            fold_era_corrs = [
                rec["era_corrs"]
                for rec in effective_records
                if isinstance(rec.get("era_corrs"), pd.Series) and len(rec["era_corrs"]) > 0
            ]
            if fold_era_corrs:
                stitched_oof = pd.concat(fold_era_corrs).sort_index()
                stitched_oof = stitched_oof.loc[~stitched_oof.index.duplicated(keep="last")]
                trials_era_corrs_map[row_idx] = stitched_oof
                oof_pnl = simulate_stake_pnl(stitched_oof, era_dates=era_dates)
                for k in pnl_scalar_keys:
                    pnl_cols[k].append(round(float(oof_pnl[k]), 2))
            else:
                for k in pnl_scalar_keys:
                    pnl_cols[k].append(np.nan)
        df["score_version"] = score_versions_col
        for out_col, vals in agg_cols.items():
            df[out_col] = vals
        for k, vals in pnl_cols.items():
            df[k] = vals
    _CV_FOLD_METRIC_LOG.clear()

    param_prefixed = [col for col in df.columns if col.startswith("param_")]
    if "params" in df.columns:
        params_df = pd.DataFrame(list(df["params"])).rename(columns=_strip_estimator_param_prefix)
        drop_cols = ["params"] + param_prefixed
        df = pd.concat([df.drop(columns=drop_cols, errors="ignore"), params_df], axis=1)
    df = df.loc[:, ~df.columns.duplicated()].copy()
    df.insert(0, "candidate_id", np.arange(len(df), dtype=int))
    if "rank_test_score" in df.columns:
        df = df.sort_values("rank_test_score", kind="stable").reset_index(drop=True)
    # Surface Business (P&L + accuracy) and Science (CORR + risk) columns first for display()
    front_cols = [
        c
        for c in (
            "candidate_id",
            "rank_test_score",
            "mean_test_score",
            "score_version",
            "end_capital",
            "total_profit",
            "total_return_pct",
            "money_drawdown_pct",
            "mean_directional_accuracy_pct",
            "mean_accurate_pct",
            "mean_numerai_corr",
            "mean_sharpe",
            "mean_positive_era_pct",
            "mean_era_consistency_pct",
            "mean_corr_drawdown",
            "mean_mae",
        )
        if c in df.columns
    ]
    remaining_cols = [c for c in df.columns if c not in front_cols]
    df = df[front_cols + remaining_cols]
    if trials_era_corrs_map:
        trials_df = pd.DataFrame({f"trial_{cid}": s for cid, s in sorted(trials_era_corrs_map.items())}).sort_index()
        # Store as plain nested dict so pandas DataFrame.attrs == attrs in to_string()/concat() never raises ValueError
        df.attrs["trials_era_corrs_df"] = trials_df.to_dict(orient="dict")
    return df


def compute_era_error_envelope(
    y_true: Any,
    y_pred: Any,
    eras: Any,
) -> pd.DataFrame:
    """Compute per-era data-point counts and directional forecast error shares (`over_share`, `under_share`) for envelope analysis."""
    targets = np.asarray(y_true, dtype=np.float64).ravel()
    preds = np.asarray(y_pred, dtype=np.float64).ravel()
    era_arr = np.asarray(eras, dtype=np.int32).ravel()
    if not (len(targets) == len(preds) == len(era_arr)):
        raise ValueError(
            f"Length mismatch: y_true={len(targets)}, y_pred={len(preds)}, eras={len(era_arr)}."
        )

    finite_mask = np.isfinite(targets) & np.isfinite(preds)
    n_excluded = int((~finite_mask).sum())
    if n_excluded > 0:
        print(f"Excluded {n_excluded} non-finite predictions from envelope analysis.")
    if not np.any(finite_mask):
        raise ValueError("No finite predictions available for era error envelope analysis.")

    residual = preds[finite_mask] - targets[finite_mask]
    frame = pd.DataFrame({
        "era": era_arr[finite_mask],
        "under": residual < 0.0,
        "over": residual > 0.0,
        "abs_error": np.abs(residual),
        "residual": residual,
    })
    measured = (
        frame.groupby("era", sort=True)
        .agg(
            data_points=("residual", "size"),
            under_share=("under", "mean"),
            over_share=("over", "mean"),
            under_count=("under", "sum"),
            over_count=("over", "sum"),
            mae=("abs_error", "mean"),
            mean_residual=("residual", "mean"),
        )
        .sort_index()
    )

    min_era = int(measured.index.min())
    max_era = int(measured.index.max())
    full_eras = pd.Index(np.arange(min_era, max_era + 1, dtype=np.int32), name="era")
    envelope_df = measured.reindex(full_eras)
    envelope_df["is_interpolated"] = envelope_df["data_points"].isna()
    for col in ("data_points", "under_share", "over_share", "under_count", "over_count", "mae", "mean_residual"):
        envelope_df[col] = envelope_df[col].interpolate(method="index", limit_area="inside")
    return envelope_df


def _find_envelope_peak_era(
    era_index: np.ndarray,
    total_counts: np.ndarray,
    shares: np.ndarray,
    peak_counts: np.ndarray,
    is_measured: np.ndarray,
) -> Optional[Dict[str, Any]]:
    """Find the single measured validation era with the highest forecast error share (tie-broken by count)."""
    measured_pos = np.flatnonzero(is_measured)
    if len(measured_pos) == 0:
        return None
    m_shares = np.nan_to_num(shares[measured_pos], nan=-1.0)
    m_counts = np.nan_to_num(peak_counts[measured_pos], nan=-1.0)
    max_share = float(np.max(m_shares))
    tied_mask = np.abs(m_shares - max_share) <= 1e-12
    tied_local = np.flatnonzero(tied_mask)
    best_local = int(tied_local[int(np.argmax(m_counts[tied_local]))])
    pos = int(measured_pos[best_local])
    return {
        "pos": pos,
        "era": int(era_index[pos]),
        "share_pct": float(shares[pos] * 100.0),
        "count": int(round(float(peak_counts[pos]))),
        "total": int(round(float(total_counts[pos]))),
    }


def _annotate_envelope_peak(
    ax: Any,
    *,
    era_id: int,
    y_val: float,
    label_text: str,
    marker_color: str,
    bg_color: str,
    text_color: str,
    is_upper: bool,
    era_min: int,
    era_max: int,
) -> None:
    """Plot a bold peak marker and non-overlapping callout box on the error-direction envelope."""
    span = max(1, era_max - era_min)
    rel_x = float(era_id - era_min) / float(span)
    if rel_x < 0.28:
        ha_align, x_off = "left", 10
    elif rel_x > 0.72:
        ha_align, x_off = "right", -10
    else:
        ha_align, x_off = "center", 0
    y_off = 24 if is_upper else -28
    va_align = "bottom" if is_upper else "top"
    marker_shape = "^" if is_upper else "v"

    ax.scatter(
        [era_id],
        [y_val],
        color=marker_color,
        edgecolors="white",
        linewidths=1.4,
        marker=marker_shape,
        s=105,
        zorder=7,
    )
    ax.annotate(
        label_text,
        xy=(era_id, y_val),
        xytext=(x_off, y_off),
        textcoords="offset points",
        ha=ha_align,
        va=va_align,
        fontsize=8.6,
        fontweight="bold",
        color=text_color,
        bbox={"boxstyle": "round,pad=0.30", "facecolor": bg_color, "edgecolor": marker_color, "linewidth": 1.2, "alpha": 0.96},
        arrowprops={"arrowstyle": "->", "color": marker_color, "linewidth": 1.3},
        zorder=8,
    )


def _add_era_block_dividers(ax: Any, min_era: int, max_era: int) -> None:
    """Draw annual/quarterly era-block vertical dividers and labels above the axes."""
    era_span = max_era - min_era + 1
    block_step = 52 if era_span >= 104 else max(1, era_span // 4)
    block_starts = list(range(min_era, max_era + 1, block_step))
    if len(block_starts) < 2:
        return
    for block_idx, b_start in enumerate(block_starts, start=1):
        b_end = block_starts[block_idx] if block_idx < len(block_starts) else max_era + 1
        if b_end - b_start < max(2, block_step // 4):
            continue
        midpoint = 0.5 * (b_start + min(b_end - 1, max_era))
        block_label = f"Y{block_idx}" if block_step == 52 else f"B{block_idx}"
        ax.text(midpoint, 1.01, block_label, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#666666", clip_on=False)
        if block_idx > 1:
            ax.axvline(b_start, color="#BBBBBB", linewidth=0.8, linestyle="--", zorder=0)


def _add_era_envelope_legend(ax: Any, *, has_interpolated: bool, purple: str, blue: str, deep_blue: str, orange: str, deep_orange: str) -> None:
    """Attach the right-hand legend for the directional era error envelope chart."""

    legend_handles = [
        Line2D([], [], color=purple, linestyle=":", linewidth=2.3, label="Data points per era"),
        Patch(facecolor=blue, alpha=0.45, label="Overforecast share"),
        Patch(facecolor=orange, alpha=0.45, label="Underforecast share"),
        Line2D([], [], color=deep_blue, marker="^", linestyle="None", markersize=7, label="Max overforecast era"),
        Line2D([], [], color=deep_orange, marker="v", linestyle="None", markersize=7, label="Max underforecast era"),
        Line2D([], [], color="#94a3b8", linestyle=":", linewidth=1.2, label="100% max volume ref"),
        Line2D([], [], color=purple, marker="o", linestyle="None", markersize=5, label="Evaluated era"),
    ]
    if has_interpolated:
        legend_handles.append(Line2D([], [], color=purple, marker="o", markerfacecolor="white", linestyle="None", markersize=6, label="Interpolated era"))
    ax.legend(handles=legend_handles, loc="center left", bbox_to_anchor=(1.015, 0.5), frameon=False, ncol=1, handletextpad=0.6, labelspacing=0.95, fontsize=9.5)


def plot_era_error_envelope(
    y_true: Any,
    y_pred: Any,
    eras: Any,
    *,
    title: str = "Best Model",
    band_size: float = 0.15,
    is_best: bool = False,
    era_dates: Optional[Union[pd.Series, Mapping[Any, Any]]] = None,
    save_path: Optional[Any] = None,
) -> pd.DataFrame:
    """Plot the directional error envelope across Numerai eras with max overforecast/underforecast peak callouts."""

    PURPLE, BLUE, DEEP_BLUE, ORANGE, DEEP_ORANGE = "#7446A5", "#5C9ED6", "#1d4ed8", "#EEA04B", "#c2410c"
    envelope_df = compute_era_error_envelope(y_true, y_pred, eras)
    era_index = envelope_df.index.to_numpy(dtype=np.int32)
    centre = envelope_df["data_points"].to_numpy(dtype=np.float64)
    under_share = envelope_df["under_share"].to_numpy(dtype=np.float64)
    over_share = envelope_df["over_share"].to_numpy(dtype=np.float64)
    under_count = envelope_df["under_count"].to_numpy(dtype=np.float64)
    over_count = envelope_df["over_count"].to_numpy(dtype=np.float64)
    is_interpolated = envelope_df["is_interpolated"].to_numpy(dtype=bool)
    is_measured = ~is_interpolated

    value_span = float(np.nanmax(centre) - np.nanmin(centre))
    scale = float(band_size) * (value_span if value_span > 1e-9 else max(float(np.nanmax(centre)) * 0.25, 1.0))
    lower, upper = centre - scale * under_share, centre + scale * over_share
    theo_lower, theo_upper = centre - scale, centre + scale

    fig, ax = plt.subplots(figsize=(17.5, 6.8), facecolor="white")
    ax.set_facecolor("white")
    ax.plot(era_index, theo_upper, color="#94a3b8", linestyle=":", linewidth=0.9, alpha=0.65, zorder=1)
    ax.plot(era_index, theo_lower, color="#94a3b8", linestyle=":", linewidth=0.9, alpha=0.65, zorder=1)
    ax.fill_between(era_index, centre, upper, color=BLUE, alpha=0.45, linewidth=0, zorder=2)
    ax.fill_between(era_index, lower, centre, color=ORANGE, alpha=0.45, linewidth=0, zorder=2)
    ax.plot(era_index, upper, color=BLUE, linewidth=1.3, zorder=3)
    ax.plot(era_index, lower, color=ORANGE, linewidth=1.3, zorder=3)
    ax.plot(era_index, centre, color=PURPLE, linestyle=":", linewidth=2.3, zorder=4)
    ax.scatter(era_index[is_measured], centre[is_measured], color=PURPLE, s=22, zorder=5)
    if np.any(is_interpolated):
        ax.scatter(era_index[is_interpolated], centre[is_interpolated], facecolors="white", edgecolors=PURPLE, linewidths=1.5, s=45, zorder=6)

    n_measured = int(is_measured.sum())
    min_era, max_era = int(era_index[0]), int(era_index[-1])
    max_over_peak = _find_envelope_peak_era(era_index, centre, over_share, over_count, is_measured)
    max_under_peak = _find_envelope_peak_era(era_index, centre, under_share, under_count, is_measured)
    if max_over_peak is not None:
        _annotate_envelope_peak(
            ax, era_id=max_over_peak["era"], y_val=float(upper[max_over_peak["pos"]]),
            label_text=f"Max Over: {max_over_peak['share_pct']:.1f}% ({max_over_peak['count']:,}/{max_over_peak['total']:,}) @ Era {max_over_peak['era']}",
            marker_color=DEEP_BLUE, bg_color="#eff6ff", text_color="#1e3a8a", is_upper=True, era_min=min_era, era_max=max_era,
        )
    if max_under_peak is not None:
        _annotate_envelope_peak(
            ax, era_id=max_under_peak["era"], y_val=float(lower[max_under_peak["pos"]]),
            label_text=f"Max Under: {max_under_peak['share_pct']:.1f}% ({max_under_peak['count']:,}/{max_under_peak['total']:,}) @ Era {max_under_peak['era']}",
            marker_color=DEEP_ORANGE, bg_color="#fff7ed", text_color="#9a3412", is_upper=False, era_min=min_era, era_max=max_era,
        )

    env_ymin, env_ymax = float(np.nanmin(theo_lower)), float(np.nanmax(theo_upper))
    env_span = max(env_ymax - env_ymin, 1.0)
    ax.set_ylim(env_ymin - 0.24 * env_span, env_ymax + 0.26 * env_span)

    fig.suptitle(f"{'[BEST] ' if is_best else ''}{title}  \u00b7  {n_measured} validation eras  \u00b7  Era {min_era}\u2013{max_era}", x=0.06, y=0.965, ha="left", fontsize=17.5, fontweight="bold", color=PURPLE if is_best else "#111111")
    if max_over_peak is not None and max_under_peak is not None:
        badge_line = (
            f"Theoretical Max Volume: 100% of era rows  |  "
            f"Observed Peak Over: {max_over_peak['share_pct']:.1f}% ({max_over_peak['count']:,}/{max_over_peak['total']:,}) @ Era {max_over_peak['era']}  |  "
            f"Observed Peak Under: {max_under_peak['share_pct']:.1f}% ({max_under_peak['count']:,}/{max_under_peak['total']:,}) @ Era {max_under_peak['era']}"
        )
        fig.text(0.06, 0.895, badge_line, ha="left", va="top", fontsize=8.9, fontweight="bold", color="#334155", bbox={"boxstyle": "round,pad=0.30", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1", "linewidth": 1.0})
    if is_best:
        fig.patch.set_edgecolor(PURPLE)
        fig.patch.set_linewidth(2.5)
    ax.set_xlabel("Validation Era")
    ax.set_ylabel("Data points per era")
    ax.set_xlim(min_era, max_era)
    ax.yaxis.set_major_formatter(FuncFormatter(_format_thousands_count_tick if float(np.nanmax(theo_upper)) >= 1000.0 else _format_integer_count_tick))
    _shade_financial_quarters(ax, era_index, era_dates=era_dates, era_ids=era_index)
    ax.grid(axis="y", color="#DDDDDD", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, labelsize=10)
    for spine in ax.spines.values():
        spine.set_visible(False)

    _add_era_block_dividers(ax, min_era, max_era)
    _add_era_envelope_legend(ax, has_interpolated=bool(np.any(is_interpolated)), purple=PURPLE, blue=BLUE, deep_blue=DEEP_BLUE, orange=ORANGE, deep_orange=DEEP_ORANGE)

    mean_over_pct = float(np.nanmean(over_share[is_measured]) * 100.0)
    mean_under_pct = float(np.nanmean(under_share[is_measured]) * 100.0)
    fig.text(0.06, 0.025, f"Bands show the share of held-out predictions above/below target (mean overforecast {mean_over_pct:.1f}%, underforecast {mean_under_pct:.1f}%), not error magnitude. Dotted bounds mark 100% theoretical era-row volume (ribbon scaled to {int(round(band_size * 100))}% of era data-point range).", fontsize=8.8, color="#555555")
    fig.subplots_adjust(left=0.06, right=0.80, top=0.80, bottom=0.15)
    if save_path is not None:
        target_path = Path(save_path)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target_path, dpi=140)
    plt.show()
    plt.close(fig)
    del fig
    gc.collect()
    return envelope_df


def _format_thousands_count_tick(value: float, _tick_pos: Any) -> str:
    """Format a count axis tick in compact thousands (`k`) notation."""
    return f"{value / 1000.0:g}k"


def _format_integer_count_tick(value: float, _tick_pos: Any) -> str:
    """Format a count axis tick as a comma-separated integer."""
    return f"{int(round(value)):,}"


def _build_error_waterfall_summary_row(
    section: str,
    period: str,
    n_pts: int,
    n_eras_val: int,
    pcts_5: np.ndarray,
    mae_val: float,
) -> Dict[str, Any]:
    """Build one formatted 5-bin error waterfall summary row dictionary."""
    under_tot = float(pcts_5[0] + pcts_5[1])
    over_tot = float(pcts_5[3] + pcts_5[4])
    extreme_tot = float(pcts_5[0] + pcts_5[4])
    return {
        "section": section,
        "period": period,
        "eras": int(n_eras_val),
        "data_points": int(n_pts),
        "extreme_underforecast_pct": round(float(pcts_5[0]), 2),
        "underforecast_pct": round(float(pcts_5[1]), 2),
        "accurate_pct": round(float(pcts_5[2]), 2),
        "overforecast_pct": round(float(pcts_5[3]), 2),
        "extreme_overforecast_pct": round(float(pcts_5[4]), 2),
        "net_bias_pct": round(over_tot - under_tot, 2),
        "extreme_total_pct": round(extreme_tot, 2),
        "mae": round(float(mae_val), 4),
    }


def compute_error_bin_waterfall(
    y_true: Any,
    y_pred: Any,
    eras: Any,
    *,
    dates: Optional[Any] = None,
    mode: Optional[str] = None,
    pct_bins: Optional[Tuple[float, float]] = None,
    zero_tols: Optional[Tuple[float, float]] = None,
    abs_bins: Optional[Tuple[float, float]] = None,
) -> pd.DataFrame:
    """Fully vectorized 5-bin error waterfall summary across Overall, Quarterly Avg, Seasonal Q1-Q4 Avg, and each Financial Quarter."""
    codes, residual, finite_mask = classify_error_bins(
        y_true, y_pred, mode=mode, pct_bins=pct_bins, zero_tols=zero_tols, abs_bins=abs_bins
    )
    era_arr = np.asarray(eras, dtype=np.int32).ravel()
    if len(era_arr) != len(codes):
        raise ValueError(f"Length mismatch: eras={len(era_arr)}, y_true={len(codes)}.")
    if not np.any(finite_mask):
        raise ValueError("No finite predictions available for error-bin waterfall analysis.")

    valid_codes = codes[finite_mask]
    valid_res = residual[finite_mask]
    valid_abs = np.abs(valid_res)
    valid_eras = era_arr[finite_mask]

    # Derive financial quarter keys vectorially (from `date` when available, else 13-era quarters)
    quarter_keys: Optional[np.ndarray] = None
    season_nums: Optional[np.ndarray] = None
    if dates is not None:
        dt_series = pd.to_datetime(pd.Series(np.asarray(dates).ravel()), errors="coerce")
        valid_dt = dt_series.loc[finite_mask]
        if bool(valid_dt.notna().all()):
            years = valid_dt.dt.year.to_numpy(dtype=np.int32)
            q_num = valid_dt.dt.quarter.to_numpy(dtype=np.int32)
            quarter_keys = years * 10 + q_num
            season_nums = q_num
            quarter_is_calendar = True
        else:
            quarter_is_calendar = False
    else:
        quarter_is_calendar = False

    if quarter_keys is None or season_nums is None:
        min_era = int(valid_eras.min())
        rel_era = valid_eras - min_era
        y_idx = (rel_era // 52) + 1
        q_num = ((rel_era % 52) // 13) + 1
        quarter_keys = y_idx * 10 + q_num
        season_nums = q_num

    unique_q_keys, q_inv = np.unique(quarter_keys, return_inverse=True)
    n_quarters = len(unique_q_keys)
    q_counts = np.bincount(q_inv, minlength=n_quarters).astype(np.int64)
    q_bin_counts = np.bincount(q_inv * 5 + valid_codes.astype(np.int64), minlength=n_quarters * 5).reshape(n_quarters, 5)
    q_abs_sums = np.bincount(q_inv, weights=valid_abs.astype(np.float64), minlength=n_quarters)

    # Era count per quarter via vectorized unique pairs
    era_q_pairs = np.unique(np.column_stack((q_inv, valid_eras)), axis=0)
    q_era_counts = np.bincount(era_q_pairs[:, 0], minlength=n_quarters)

    # Overall row (vectorized bincount)
    overall_n = int(len(valid_codes))
    overall_eras = int(len(np.unique(valid_eras)))
    overall_bins = np.bincount(valid_codes, minlength=5).astype(np.float64) * (100.0 / float(overall_n))
    overall_mae = float(np.mean(valid_abs))

    q_pcts = (q_bin_counts.astype(np.float64) / np.maximum(q_counts[:, None], 1)) * 100.0
    q_maes = q_abs_sums / np.maximum(q_counts, 1)

    rows: List[Dict[str, Any]] = [
        _build_error_waterfall_summary_row("Overall", "Overall (All Validation)", overall_n, overall_eras, overall_bins, overall_mae),
        _build_error_waterfall_summary_row(
            "Quarterly Avg",
            f"Quarterly Avg ({n_quarters} Qtrs)",
            int(round(float(np.mean(q_counts)))),
            int(round(float(np.mean(q_era_counts)))),
            np.mean(q_pcts, axis=0),
            float(np.mean(q_maes)),
        ),
    ]

    # Seasonal Q1..Q4 averages across years
    q_season_ids = unique_q_keys % 10
    for q_idx in (1, 2, 3, 4):
        s_mask = q_season_ids == q_idx
        if np.any(s_mask):
            rows.append(
                _build_error_waterfall_summary_row(
                    "Seasonal Avg",
                    f"Q{q_idx} Avg ({int(s_mask.sum())} yrs)",
                    int(round(float(np.mean(q_counts[s_mask])))),
                    int(round(float(np.mean(q_era_counts[s_mask])))),
                    np.mean(q_pcts[s_mask], axis=0),
                    float(np.mean(q_maes[s_mask])),
                )
            )

    # Individual chronological financial quarters
    for idx in range(n_quarters):
        qk = int(unique_q_keys[idx])
        yr, qt = qk // 10, qk % 10
        label = f"{yr}-Q{qt}" if quarter_is_calendar else f"Y{yr}-Q{qt}"
        rows.append(
            _build_error_waterfall_summary_row(
                "Financial Quarter",
                label,
                int(q_counts[idx]),
                int(q_era_counts[idx]),
                q_pcts[idx],
                float(q_maes[idx]),
            )
        )

    return pd.DataFrame(rows)


def compute_model_error_bin_comparison(
    results_dict: Mapping[str, Mapping[str, Any]],
    y_true: Any,
    *,
    best_variant_name: Optional[str] = None,
    mode: Optional[str] = None,
    pct_bins: Optional[Tuple[float, float]] = None,
    zero_tols: Optional[Tuple[float, float]] = None,
    abs_bins: Optional[Tuple[float, float]] = None,
) -> pd.DataFrame:
    """Vectorized side-by-side 5-bin error summary across all evaluated models/variants."""
    rows: List[Dict[str, Any]] = []
    for variant_name, res in results_dict.items():
        preds = res.get("validation_preds")
        if preds is None:
            continue
        codes, residual, finite_mask = classify_error_bins(
            y_true, preds, mode=mode, pct_bins=pct_bins, zero_tols=zero_tols, abs_bins=abs_bins
        )
        valid_codes = codes[finite_mask]
        n_valid = max(1, len(valid_codes))
        pcts = np.bincount(valid_codes, minlength=5).astype(np.float64) * (100.0 / float(n_valid))
        mae_val = float(np.mean(np.abs(residual[finite_mask]))) if np.any(finite_mask) else 0.0
        rows.append({
            "variant": f"[BEST] {variant_name}" if variant_name == best_variant_name else str(variant_name),
            "data_points": int(len(valid_codes)),
            "extreme_underforecast_pct": round(float(pcts[0]), 2),
            "underforecast_pct": round(float(pcts[1]), 2),
            "accurate_pct": round(float(pcts[2]), 2),
            "overforecast_pct": round(float(pcts[3]), 2),
            "extreme_overforecast_pct": round(float(pcts[4]), 2),
            "net_bias_pct": round(float((pcts[3] + pcts[4]) - (pcts[0] + pcts[1])), 2),
            "extreme_total_pct": round(float(pcts[0] + pcts[4]), 2),
            "mae": round(mae_val, 4),
        })
    return pd.DataFrame(rows)


def plot_error_bin_waterfall(
    waterfall_df: pd.DataFrame,
    *,
    title: str = "Best Model",
    save_path: Optional[Any] = None,
) -> None:
    """Plot a 2-panel Error-Bin Waterfall (Overall step-down + Financial Quarter diverging stacked bars)."""

    PURPLE = "#7446A5"
    GREEN = "#10b981"
    BLUE = "#5C9ED6"
    DEEP_BLUE = "#1d4ed8"
    ORANGE = "#EEA04B"
    DEEP_ORANGE = "#c2410c"
    SLATE = "#64748b"

    overall_rows = waterfall_df.loc[waterfall_df["section"] == "Overall"]
    q_avg_rows = waterfall_df.loc[waterfall_df["section"] == "Quarterly Avg"]
    quarter_rows = waterfall_df.loc[waterfall_df["section"] == "Financial Quarter"].reset_index(drop=True)
    if overall_rows.empty:
        raise ValueError("waterfall_df must contain an 'Overall' row.")

    ov = overall_rows.reset_index(drop=True).loc[0]
    total_pts = int(ov["data_points"])

    fig, (ax_wf, ax_q) = plt.subplots(
        1, 2, figsize=(19, 6.2), facecolor="white", gridspec_kw={"width_ratios": [1.0, 1.55]}
    )
    for ax in (ax_wf, ax_q):
        ax.set_facecolor("white")
        ax.grid(axis="y", color="#DDDDDD", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, labelsize=9.5)
        for spine in ax.spines.values():
            spine.set_visible(False)

    # --- Left Panel: Overall Error-Bin Waterfall (100% step-down decomposition) ---
    wf_labels = [
        "Total\n(100%)",
        "Accurate",
        "Under-\nforecast",
        "Extreme\nUnder",
        "Over-\nforecast",
        "Extreme\nOver",
    ]
    wf_vals = [
        100.0,
        float(ov["accurate_pct"]),
        float(ov["underforecast_pct"]),
        float(ov["extreme_underforecast_pct"]),
        float(ov["overforecast_pct"]),
        float(ov["extreme_overforecast_pct"]),
    ]
    wf_colors = [SLATE, GREEN, ORANGE, DEEP_ORANGE, BLUE, DEEP_BLUE]
    x_pos = np.arange(len(wf_labels))

    bottoms = [0.0]
    running = 100.0
    for val in wf_vals[1:]:
        running = max(0.0, running - val)
        bottoms.append(running)

    ax_wf.bar(x_pos, wf_vals, bottom=bottoms, color=wf_colors, width=0.58, alpha=0.88, edgecolor="white", linewidth=1.0)
    for idx in range(len(wf_labels) - 1):
        connector_y = bottoms[idx] if idx > 0 else 100.0
        if idx == 0:
            connector_y = 100.0
        ax_wf.plot(
            [x_pos[idx] + 0.29, x_pos[idx + 1] - 0.29],
            [connector_y, connector_y],
            color="#94a3b8",
            linestyle="--",
            linewidth=0.9,
        )

    for idx, (val, bot) in enumerate(zip(wf_vals, bottoms)):
        cnt = int(round(total_pts * val / 100.0))
        top_y = bot + val
        cnt_str = f"{cnt / 1e6:.2f}M" if cnt >= 1_000_000 else (f"{cnt / 1e3:.1f}k" if cnt >= 1000 else f"{cnt:,}")
        ax_wf.text(
            x_pos[idx],
            top_y + 1.5,
            f"{val:.1f}%\n({cnt_str})",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#222222",
        )

    ax_wf.set_xticks(x_pos)
    ax_wf.set_xticklabels(wf_labels, fontsize=9)
    ax_wf.set_ylabel("Share of Validation Data Points (%)")
    ax_wf.set_ylim(0, 118)
    ax_wf.set_title("Overall Error-Bin Waterfall", fontsize=12.5, fontweight="bold", pad=10)

    # --- Right Panel: Financial Quarter Diverging Stacked Bars + Accurate % Trend ---
    if not quarter_rows.empty:
        q_x = np.arange(len(quarter_rows))
        q_labels = quarter_rows["period"].astype(str).tolist()
        over_v = quarter_rows["overforecast_pct"].to_numpy(dtype=np.float64)
        ext_over_v = quarter_rows["extreme_overforecast_pct"].to_numpy(dtype=np.float64)
        under_v = quarter_rows["underforecast_pct"].to_numpy(dtype=np.float64)
        ext_under_v = quarter_rows["extreme_underforecast_pct"].to_numpy(dtype=np.float64)
        acc_v = quarter_rows["accurate_pct"].to_numpy(dtype=np.float64)

        ax_q.bar(q_x, over_v, color=BLUE, alpha=0.82, width=0.68, label="Overforecast %")
        ax_q.bar(q_x, ext_over_v, bottom=over_v, color=DEEP_BLUE, alpha=0.88, width=0.68, label="Extreme Over %")
        ax_q.bar(q_x, -under_v, color=ORANGE, alpha=0.82, width=0.68, label="Underforecast %")
        ax_q.bar(q_x, -ext_under_v, bottom=-under_v, color=DEEP_ORANGE, alpha=0.88, width=0.68, label="Extreme Under %")
        ax_q.axhline(0.0, color="#475569", linewidth=1.0)

        ax_q.plot(q_x, acc_v, color=PURPLE, linestyle=":", marker="o", markersize=4.5, linewidth=2.2, zorder=5, label="Accurate %")
        if not q_avg_rows.empty:
            avg_acc = float(q_avg_rows.reset_index(drop=True).loc[0, "accurate_pct"])
            ax_q.axhline(avg_acc, color=PURPLE, linestyle="--", linewidth=1.1, alpha=0.65, label=f"Qtr Avg Accurate ({avg_acc:.1f}%)")

        step = max(1, len(q_labels) // 12)
        ax_q.set_xticks(q_x[::step])
        ax_q.set_xticklabels(q_labels[::step], rotation=40, ha="right", fontsize=8.5)
        ax_q.set_ylabel("Error Share by Direction (% Over ↑ / % Under ↓)")
        ax_q.set_title("Financial Quarter Error Breakdown", fontsize=12.5, fontweight="bold", pad=10)
        ax_q.legend(
            handles=[
                Patch(facecolor=DEEP_BLUE, alpha=0.88, label="Extreme Over"),
                Patch(facecolor=BLUE, alpha=0.82, label="Overforecast"),
                Patch(facecolor=ORANGE, alpha=0.82, label="Underforecast"),
                Patch(facecolor=DEEP_ORANGE, alpha=0.88, label="Extreme Under"),
                Line2D([], [], color=PURPLE, linestyle=":", marker="o", markersize=4.5, linewidth=2.2, label="Accurate %"),
            ],
            loc="upper right",
            frameon=False,
            ncol=3,
            fontsize=8.5,
        )

    cfg_mode = _ERROR_BIN_CONFIG["mode"]
    if cfg_mode == "pct":
        p_acc, p_ext = _ERROR_BIN_CONFIG["pct_bins"]
        z_acc, z_ext = _ERROR_BIN_CONFIG["zero_tols"]
        rule_str = f"mode='pct' (±{p_acc:g}% / ±{p_ext:g}%, zero-target ±{z_acc:g} / ±{z_ext:g})"
    else:
        a_acc, a_ext = _ERROR_BIN_CONFIG["abs_bins"]
        rule_str = f"mode='abs' (±{a_acc:g} / ±{a_ext:g})"

    fig.suptitle(
        f"[BEST] {title}  \u00b7  Error-Bin Waterfall & Quarterly Breakdown",
        x=0.04,
        ha="left",
        fontsize=17,
        fontweight="bold",
        color=PURPLE,
    )
    fig.text(
        0.04,
        0.02,
        f"Binning rule: {rule_str} | Total validation points: {total_pts:,} | "
        f"Overall Accurate: {ov['accurate_pct']:.1f}% | Net Bias (Over% - Under%): {ov['net_bias_pct']:+.1f}% | Extreme Total: {ov['extreme_total_pct']:.1f}%",
        fontsize=9,
        color="#555555",
    )
    fig.subplots_adjust(left=0.05, right=0.98, top=0.84, bottom=0.18, wspace=0.20)
    if save_path is not None:
        target_path = Path(save_path)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target_path, dpi=140)
    plt.show()
    plt.close(fig)
    del fig
    gc.collect()


def _format_pct_tick(value: float, _tick_pos: Any) -> str:
    """Format a percentage axis tick as `{value:g}%`."""
    return f"{value:g}%"


def _apply_clean_residual_axes_style(ax: Any) -> None:
    """Apply CAVU flight-deck horizontal grey gridlines and clean top/right spine removal."""
    ax.yaxis.grid(True, color="grey", alpha=0.25)
    ax.set_axisbelow(True)
    if sns is not None:
        sns.despine(ax=ax)
    else:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)


def _order_residual_variants(
    predictions_by_model: Mapping[str, Any],
    *,
    best_variant_name: Optional[str] = None,
    variant_order: Optional[Sequence[str]] = None,
    max_models: int = 4,
) -> List[str]:
    """Order model variants with `best_variant_name` first, then `variant_order`, then insertion order."""
    ordered: List[str] = []
    if best_variant_name is not None and best_variant_name in predictions_by_model:
        ordered.append(str(best_variant_name))
    candidates = list(variant_order) if variant_order is not None else list(predictions_by_model.keys())
    for name in candidates:
        name_str = str(name)
        if name_str in predictions_by_model and name_str not in ordered:
            ordered.append(name_str)
    for name in predictions_by_model:
        name_str = str(name)
        if name_str not in ordered:
            ordered.append(name_str)
    return ordered[: max(1, int(max_models))]


def _subsample_scatter_pair(
    x_vals: np.ndarray,
    y_vals: np.ndarray,
    *,
    max_scatter_points: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministically subsample paired 1D arrays only when row count exceeds `max_scatter_points`."""
    cap = max(1, int(max_scatter_points))
    if len(x_vals) > cap:
        pick = rng.choice(len(x_vals), size=cap, replace=False)
        return x_vals[pick], y_vals[pick]
    return x_vals, y_vals


def _normalize_eras_for_grouping(eras: Any) -> Tuple[np.ndarray, str]:
    """Normalize era labels (int, float, `'era1234'`, ISO date/Timestamp, or string) for safe grouping and plotting."""
    raw_series = pd.Series(np.asarray(eras).ravel())
    if len(raw_series) == 0:
        return np.empty(0, dtype=np.int64), "int"
    if pd.api.types.is_datetime64_any_dtype(raw_series.dtype):
        return pd.to_datetime(raw_series).to_numpy(), "datetime"
    if raw_series.dtype == object and isinstance(raw_series.dropna().head(1).to_numpy().tolist()[0], (pd.Timestamp, datetime)) if raw_series.notna().any() else False:
        return pd.to_datetime(raw_series).to_numpy(), "datetime"

    parsed_nums = _parse_era_numbers(pd.Index(raw_series))
    if np.all(np.isfinite(parsed_nums)):
        if np.all(np.abs(parsed_nums - np.rint(parsed_nums)) <= 1e-9):
            return np.rint(parsed_nums).astype(np.int64), "int"
        return parsed_nums.astype(np.float64, copy=False), "float"

    parsed_dates = pd.to_datetime(raw_series, errors="coerce")
    if not parsed_dates.isna().any():
        return parsed_dates.to_numpy(), "datetime"

    return raw_series.astype(str).to_numpy(), "str"


def _coerce_era_window_bound(bound: Any, *, era_kind: str) -> Any:
    """Coerce one `era_window` boundary value to match `era_kind` (`'int'`, `'float'`, `'datetime'`, `'str'`)."""
    if bound is None:
        return None
    if era_kind in ("int", "float"):
        parsed = _parse_era_numbers(pd.Index([bound]))
        if len(parsed) == 1 and np.isfinite(parsed[0]):
            return int(round(float(parsed[0]))) if era_kind == "int" else float(parsed[0])
        return None
    if era_kind == "datetime":
        ts = pd.to_datetime(bound, errors="coerce")
        return None if pd.isna(ts) else ts
    return str(bound)


def _slice_era_window(
    ts_df: pd.DataFrame,
    era_window: Optional[Tuple[Any, Any]],
    *,
    era_kind: str,
) -> pd.DataFrame:
    """Safely slice a sorted era-indexed DataFrame using boolean bounds across numeric, datetime, or string eras."""
    if ts_df.empty or era_window is None or len(era_window) != 2:
        return ts_df
    lo = _coerce_era_window_bound(era_window[0], era_kind=era_kind)
    hi = _coerce_era_window_bound(era_window[1], era_kind=era_kind)
    if lo is not None and hi is not None and lo > hi:
        lo, hi = hi, lo

    idx = ts_df.index
    mask = np.ones(len(ts_df), dtype=bool)
    if lo is not None:
        mask &= np.asarray(idx >= lo, dtype=bool)
    if hi is not None:
        mask &= np.asarray(idx <= hi, dtype=bool)

    sliced = ts_df.loc[mask]
    if sliced.empty:
        print(
            f"[plot_residual_diagnostics] era_window={era_window!r} matched 0 eras; "
            f"showing all {len(ts_df)} available era(s)."
        )
        return ts_df
    return sliced


def _align_predictions_to_target_scale(
    preds: np.ndarray,
    actuals: np.ndarray,
    eras: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, bool]:
    """Align out-of-range predictions (e.g. `era_zscore` in `[-4, +4]`) onto `[0, 1]` via per-era percentile rank.

    Returns `(aligned_preds, was_rank_aligned)`. Predictions already on the `[0, 1]` target scale are preserved.
    """
    p_arr = np.asarray(preds, dtype=np.float64).ravel()
    a_arr = np.asarray(actuals, dtype=np.float64).ravel()
    finite_p = np.isfinite(p_arr)
    finite_a = np.isfinite(a_arr)
    if not np.any(finite_p) or not np.any(finite_a):
        return p_arr, False

    a_min, a_max = float(np.min(a_arr[finite_a])), float(np.max(a_arr[finite_a]))
    p_min, p_max = float(np.min(p_arr[finite_p])), float(np.max(p_arr[finite_p]))
    target_in_unit = (a_min >= -0.05) and (a_max <= 1.05)
    pred_out_of_unit = (p_min < -0.10) or (p_max > 1.10)
    if not (target_in_unit and pred_out_of_unit):
        return p_arr, False

    p_series = pd.Series(p_arr)
    if eras is not None and len(eras) == len(p_arr):
        aligned = p_series.groupby(eras, sort=False).rank(pct=True).to_numpy(dtype=np.float64)
    else:
        aligned = p_series.rank(pct=True).to_numpy(dtype=np.float64)
    return aligned, True


def _plot_residual_bin_boxplots(
    actual_all: np.ndarray,
    extracted_preds: Mapping[str, np.ndarray],
    valid_masks: Mapping[str, np.ndarray],
    model_colors: Mapping[str, str],
    display_labels: Mapping[str, str],
    rank_aligned_flags: Mapping[str, bool],
    unique_actuals: np.ndarray,
    *,
    prefix_path: Optional[Path],
) -> None:
    """Plot residual boxplots by actual target bin for each model variant."""

    n_models = len(extracted_preds)
    is_discrete_target = 2 <= len(unique_actuals) <= 10
    fig1, axes1 = plt.subplots(1, n_models, figsize=(6.8 * n_models, 4.8), sharey=True, squeeze=False)
    flat_axes1 = axes1.ravel()
    for idx, (name, pred_arr) in enumerate(extracted_preds.items()):
        ax = flat_axes1[idx]
        mask = valid_masks[name]
        a_v, r_v = actual_all[mask], pred_arr[mask] - actual_all[mask]
        color = model_colors[name]

        if is_discrete_target:
            bin_labels = [f"{u:.2f}" for u in unique_actuals]
            grouped_res = [r_v[a_v == u] for u in unique_actuals]
        else:
            q_edges = np.unique(np.quantile(a_v, np.linspace(0.0, 1.0, 6)))
            if len(q_edges) >= 3:
                bin_idx = np.clip(np.searchsorted(q_edges[1:-1], a_v, side="right"), 0, len(q_edges) - 2)
                bin_labels = [f"[{q_edges[i]:.2f}, {q_edges[i + 1]:.2f}]" for i in range(len(q_edges) - 1)]
                grouped_res = [r_v[bin_idx == i] for i in range(len(q_edges) - 1)]
            else:
                bin_labels, grouped_res = ["All"], [r_v]

        non_empty = [(lbl, arr) for lbl, arr in zip(bin_labels, grouped_res) if len(arr) > 0]
        positions = np.arange(1, len(non_empty) + 1)
        bp = ax.boxplot(
            [arr for _, arr in non_empty], positions=positions, widths=0.48, patch_artist=True, showfliers=False,
            medianprops={"color": "#0f172a", "linewidth": 1.6}, whiskerprops={"color": color, "linewidth": 1.2}, capprops={"color": color, "linewidth": 1.2},
        )
        for patch in bp["boxes"]:
            patch.set_facecolor(color)
            patch.set_alpha(0.32)
            patch.set_edgecolor(color)

        ax.plot(positions, [float(np.mean(arr)) for _, arr in non_empty], color=color, marker="D", markersize=5.5, linewidth=1.6, label="Bin mean residual", zorder=4)
        ax.axhline(0.0, color="#0f172a", linestyle="--", linewidth=1.1, zorder=3)
        ax.set_xticks(positions)
        ax.set_xticklabels([lbl for lbl, _ in non_empty], rotation=0 if is_discrete_target else 20)
        align_note = " (era-rank aligned)" if rank_aligned_flags[name] else ""
        ax.set_title(f"{display_labels[name]}{align_note}", fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Actual Target Bin")
        if idx == 0:
            ax.set_ylabel("Residual: Predicted - Actual")
        ax.legend(loc="upper right", frameon=False, fontsize=8.5)
        _apply_clean_residual_axes_style(ax)

    fig1.suptitle("3C-i. Residual Distribution by Target Bin (below 0 = under-predicting)", fontsize=13, fontweight="bold")
    fig1.tight_layout()
    if prefix_path is not None:
        fig1.savefig(f"{prefix_path}_residuals_by_target_bin.png", dpi=140)
    plt.show()
    plt.close(fig1)
    del fig1
    gc.collect()


def _plot_decile_calibration_and_era_mae(
    actual_all: np.ndarray,
    finite_actual: np.ndarray,
    era_all: np.ndarray,
    era_kind: str,
    extracted_preds: Mapping[str, np.ndarray],
    valid_masks: Mapping[str, np.ndarray],
    model_colors: Mapping[str, str],
    display_labels: Mapping[str, str],
    *,
    era_window: Optional[Tuple[Any, Any]],
    prefix_path: Optional[Path],
) -> None:
    """Plot decile calibration curve stacked above per-era MAE trend."""

    fig2, (ax_cal, ax_mae) = plt.subplots(2, 1, figsize=(13.5, 8.2))
    overall_actual_mean = float(np.mean(actual_all[finite_actual])) if np.any(finite_actual) else 0.5
    ax_cal.axhline(overall_actual_mean, color="#64748b", linestyle=":", linewidth=1.2, label=f"Target mean ({overall_actual_mean:.3f})")

    era_mae_cols: Dict[str, Any] = {"era": era_all}
    for name, pred_arr in extracted_preds.items():
        mask = valid_masks[name]
        a_v, p_v = actual_all[mask], pred_arr[mask]
        p_ranks = pd.Series(p_v).rank(method="first", pct=True).to_numpy(dtype=np.float64)
        deciles = np.clip(np.ceil(p_ranks * 10.0).astype(np.int64), 1, 10)
        dec_x, dec_y = [], []
        for d in range(1, 11):
            d_mask = deciles == d
            if np.any(d_mask):
                dec_x.append(d)
                dec_y.append(float(np.mean(a_v[d_mask])))
        ax_cal.plot(dec_x, dec_y, color=model_colors[name], marker="o", linewidth=2.0, markersize=5, label=display_labels[name])
        abs_err = np.full(len(actual_all), np.nan, dtype=np.float64)
        abs_err[mask] = np.abs(p_v - a_v)
        era_mae_cols[name] = abs_err

    ax_cal.set_xticks(range(1, 11))
    ax_cal.set_xlabel("Predicted Decile (1 = Lowest Predicted, 10 = Highest Predicted)")
    ax_cal.set_ylabel("Mean Actual Target")
    ax_cal.set_title("3C-ii. Prediction Decile Calibration (Upward Slope = Positive Cross-Sectional Signal)", fontsize=11, fontweight="bold")
    ax_cal.legend(frameon=False, fontsize=9.0)
    _apply_clean_residual_axes_style(ax_cal)

    mae_df = _slice_era_window(pd.DataFrame(era_mae_cols).groupby("era", sort=True).mean(), era_window, era_kind=era_kind)
    if not mae_df.empty:
        n_eras_plotted = len(mae_df)
        x_era = np.arange(n_eras_plotted, dtype=np.int64) if era_kind == "str" else mae_df.index.to_numpy()
        era_tick_labels = mae_df.index.astype(str).to_numpy() if era_kind == "str" else None
        roll_win = min(12, max(1, n_eras_plotted // 4))
        for name in extracted_preds:
            s_mae = mae_df[name].to_numpy(dtype=np.float64)
            s_roll = pd.Series(s_mae).rolling(window=roll_win, min_periods=1).mean().to_numpy(dtype=np.float64)
            ax_mae.plot(x_era, s_mae, color=model_colors[name], alpha=0.28, linewidth=1.0)
            ax_mae.plot(x_era, s_roll, color=model_colors[name], linewidth=2.1, label=f"{display_labels[name]} ({roll_win}-era MA)")
        if era_tick_labels is not None:
            tick_step = max(1, n_eras_plotted // 12)
            ax_mae.set_xticks(x_era[::tick_step])
            ax_mae.set_xticklabels(era_tick_labels[::tick_step], rotation=35, ha="right")

    ax_mae.set_xlabel("Era")
    ax_mae.set_ylabel("Per-Era Mean Absolute Residual (MAE)")
    ax_mae.set_title("Per-Era Forecast Error (MAE) Across Validation Eras", fontsize=11, fontweight="bold")
    ax_mae.legend(frameon=False, fontsize=9.0)
    _apply_clean_residual_axes_style(ax_mae)

    fig2.tight_layout()
    if prefix_path is not None:
        fig2.savefig(f"{prefix_path}_calibration_and_era_mae.png", dpi=140)
    plt.show()
    plt.close(fig2)
    del fig2, mae_df
    gc.collect()


def plot_residual_diagnostics(
    y_true: Any,
    predictions_by_model: Mapping[str, Any],
    eras: Any,
    *,
    best_variant_name: Optional[str] = None,
    variant_order: Optional[Sequence[str]] = None,
    max_models: int = 4,
    max_scatter_points: int = 5000,
    jitter_discrete: bool = False,
    era_window: Optional[Tuple[Any, Any]] = None,
    random_state: int = 42,
    save_prefix: Optional[Any] = None,
    plot: bool = True,
) -> pd.DataFrame:
    """Plot Numerai-native residual diagnostics (target-bin boxplots, decile calibration, and per-era MAE trend)."""
    del max_scatter_points, jitter_discrete, random_state  # Retained for call-site compatibility

    actual_all = np.asarray(y_true, dtype=np.float64).ravel()
    era_all, era_kind = _normalize_eras_for_grouping(eras)
    if len(actual_all) == 0 or len(actual_all) != len(era_all):
        raise ValueError(f"y_true ({len(actual_all)}) and eras ({len(era_all)}) must be non-empty and equal length.")
    if not predictions_by_model:
        raise ValueError("predictions_by_model must contain at least one model entry.")

    ordered_names = _order_residual_variants(predictions_by_model, best_variant_name=best_variant_name, variant_order=variant_order, max_models=max_models)
    extracted_preds: Dict[str, np.ndarray] = {}
    rank_aligned_flags: Dict[str, bool] = {}
    for name in ordered_names:
        pred_arr = _extract_variant_predictions(predictions_by_model[name])
        if len(pred_arr) != len(actual_all):
            raise ValueError(f"Prediction length mismatch for {name!r}: expected {len(actual_all)}, got {len(pred_arr)}.")
        aligned_arr, was_aligned = _align_predictions_to_target_scale(pred_arr, actual_all, eras=era_all)
        extracted_preds[name] = aligned_arr
        rank_aligned_flags[name] = was_aligned

    model_colors = get_distinct_model_colors(list(extracted_preds.keys()), winner_name=best_variant_name)
    display_labels = {name: (f"[BEST] {name}" if best_variant_name is not None and name == best_variant_name else name) for name in extracted_preds}

    finite_actual = np.isfinite(actual_all)
    valid_masks: Dict[str, np.ndarray] = {}
    summary_rows: List[Dict[str, Any]] = []
    for name, pred_arr in extracted_preds.items():
        mask = finite_actual & np.isfinite(pred_arr)
        if not np.any(mask):
            raise ValueError(f"No finite prediction/target pairs available for {name!r}.")
        valid_masks[name] = mask
        r_v = pred_arr[mask] - actual_all[mask]
        summary_rows.append({
            "variant": display_labels[name],
            "n_valid": int(len(r_v)),
            "mean_residual": round(float(np.mean(r_v)), 6),
            "mae": round(float(np.mean(np.abs(r_v))), 4),
            "rmse": round(float(np.sqrt(np.mean(r_v * r_v))), 4),
            "under_predict_pct": round(float(np.mean(r_v < 0.0) * 100.0), 2),
            "over_predict_pct": round(float(np.mean(r_v > 0.0) * 100.0), 2),
        })

    if plot:
        prefix_path = Path(save_prefix) if save_prefix is not None else None
        if prefix_path is not None:
            prefix_path.parent.mkdir(parents=True, exist_ok=True)
        unique_actuals = np.sort(np.unique(actual_all[finite_actual]))
        _plot_residual_bin_boxplots(
            actual_all, extracted_preds, valid_masks, model_colors, display_labels, rank_aligned_flags, unique_actuals, prefix_path=prefix_path
        )
        _plot_decile_calibration_and_era_mae(
            actual_all, finite_actual, era_all, era_kind, extracted_preds, valid_masks, model_colors, display_labels, era_window=era_window, prefix_path=prefix_path
        )

    del extracted_preds, valid_masks
    return pd.DataFrame(summary_rows)


def plot_residuals_vs_actual(
    y_true: Any,
    predictions_by_model: Mapping[str, Any],
    eras: Any,
    *,
    variant_names: Optional[Sequence[str]] = None,
    max_scatter_points: int = 5000,
    random_state: int = 42,
    save_path: Optional[Any] = None,
) -> None:
    """Plot side-by-side Residuals vs Actual scatter panels (default green left, tuned orange right)."""

    actual_all = np.asarray(y_true, dtype=np.float64).ravel()
    era_all, _ = _normalize_eras_for_grouping(eras)
    if len(actual_all) == 0 or len(actual_all) != len(era_all):
        raise ValueError(
            f"y_true ({len(actual_all)}) and eras ({len(era_all)}) must be non-empty and equal length."
        )
    if not predictions_by_model:
        raise ValueError("predictions_by_model must contain at least one model entry.")

    if variant_names is not None:
        selected = [str(v) for v in variant_names if str(v) in predictions_by_model]
    else:
        keys = [str(k) for k in predictions_by_model.keys()]
        default_k = next((k for k in keys if "[Default]" in k), None)
        tuned_k = next((k for k in keys if "[Tuned]" in k and "Walk-Forward" not in k), None)
        selected = [k for k in (default_k, tuned_k) if k is not None]
        if not selected:
            selected = keys[:2]
    if not selected:
        selected = [str(k) for k in list(predictions_by_model.keys())[:2]]

    finite_actual = np.isfinite(actual_all)
    unique_actuals = np.sort(np.unique(actual_all[finite_actual]))
    is_discrete_target = 2 <= len(unique_actuals) <= 10

    n_models = len(selected)
    model_colors = get_distinct_model_colors(selected)
    fig, axes = plt.subplots(
        1,
        n_models,
        figsize=(6.8 * n_models, 4.6),
        sharey=True,
        sharex=True,
        squeeze=False,
        facecolor="white",
    )
    rng = np.random.default_rng(int(random_state))

    for idx, name in enumerate(selected):
        ax = axes[0, idx]
        pred_arr = _extract_variant_predictions(predictions_by_model[name])
        if len(pred_arr) != len(actual_all):
            raise ValueError(
                f"Prediction length mismatch for {name!r}: expected {len(actual_all)}, got {len(pred_arr)}."
            )
        aligned_arr, _ = _align_predictions_to_target_scale(pred_arr, actual_all, eras=era_all)
        mask = finite_actual & np.isfinite(aligned_arr)
        a_v = actual_all[mask]
        r_v = aligned_arr[mask] - a_v

        x_plot, y_plot = _subsample_scatter_pair(
            a_v,
            r_v,
            max_scatter_points=max_scatter_points,
            rng=rng,
        )
        if is_discrete_target and len(x_plot) > 0:
            x_plot = x_plot + rng.uniform(-0.025, 0.025, size=len(x_plot))

        ax.scatter(
            x_plot,
            y_plot,
            s=22,
            alpha=0.55,
            color=model_colors[name],
            edgecolors="none",
            zorder=2,
        )
        ax.axhline(0.0, color="#0f172a", linestyle="--", linewidth=1.2, zorder=3)
        ax.set_title(f"{name}: Residuals vs Actual", fontsize=10.5, pad=8)
        ax.set_xlabel("Actual Target")
        ax.set_ylabel("Residual: Predicted - Actual")
        if is_discrete_target:
            ax.set_xticks(unique_actuals)
        _apply_clean_residual_axes_style(ax)

    fig.suptitle("Residuals vs Actual Target (below 0 = under-predicting)", fontsize=12.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_path, dpi=140)
    plt.show()
    plt.close(fig)
    del fig
    gc.collect()


def run_numereval_diagnostics(
    y_true: Any,
    y_pred: Any,
    eras: Any,
    *,
    variant_name: str = "Model",
    plot: bool = False,
    verbose: bool = True,
) -> Optional[pd.DataFrame]:
    """Optional side-by-side community `numereval` (Council of Elders) diagnostics companion.

    Note: `numereval` uses classic Spearman rank correlation and is NOT the official v6.0 Unity
    `numerai_corr` / `NMMC` / staking metric. It runs alongside `numerai_tools` when installed
    and returns `None` gracefully when `numereval` is unavailable (e.g. default Kaggle runtime).
    """
    if not NUMEREVAL_AVAILABLE or _numereval_mod is None:
        if verbose:
            print(
                "[numereval companion] Not installed in this environment (optional). "
                "Install with: pip install --no-deps git+https://github.com/councilofelders/numereval.git"
            )
        return None

    eval_df = pd.DataFrame({
        "era": np.asarray(eras).ravel(),
        "target": np.asarray(y_true, dtype=np.float64).ravel(),
        "prediction": np.asarray(y_pred, dtype=np.float64).ravel(),
    }).dropna(subset=["era", "target", "prediction"])
    if eval_df.empty:
        return None

    metrics_df = _numereval_mod.evaluate(eval_df, plot=plot, feature_exposure=False)
    if verbose:
        print(
            f"[numereval companion — {variant_name}] Community Spearman diagnostics "
            "(informational alongside official numerai_tools v6.0 metrics; NOT official v6.0 NCORR/NMMC):"
        )
    return metrics_df


def simulate_live_staking_scenarios(
    per_era_corr: pd.Series,
    *,
    per_era_mmc: Optional[pd.Series] = None,
    per_era_fnc: Optional[pd.Series] = None,
    mmc_is_proxy: bool = True,
    neutral_churn: Optional[Union[float, pd.Series]] = None,
    total_capital: float = DEFAULT_START_CAPITAL_GBP,
    settlement_rounds: int = CLASSIC_SETTLEMENT_ROUNDS,
    weekly_concurrent_rounds: float = CLASSIC_WEEKLY_EFFECTIVE_ROUNDS,
    conservative_payout_factor: float = LIVE_PAYOUT_FACTOR,
    live_payout_factor: float = LIVE_PAYOUT_FACTOR,
    bmc_proxy_haircut: float = REALISTIC_BMC_PROXY_HAIRCUT,
    payout_rule: str = "r1399",
    n_sims: int = 500,
    block_size: int = 12,
    random_state: int = 42,
    title: str = "Model",
    era_dates: Optional[Union[pd.Series, Mapping[Any, Any]]] = None,
    retain_paths: bool = False,
) -> LiveStakingScenarioBundle:
    """Run dual-scenario realistic live staking simulations (Score-Only Floor vs. Realistic Live vs. V3 Contract Reference)."""
    eff_haircut = float(bmc_proxy_haircut) if bool(mmc_is_proxy) else 1.0
    haircutted_mmc: Optional[pd.Series] = None
    if per_era_mmc is not None and len(pd.Series(per_era_mmc).dropna()) > 0:
        haircutted_mmc = pd.Series(per_era_mmc, dtype=np.float64) * eff_haircut
        haircutted_mmc.name = "bmc_proxy" if bool(mmc_is_proxy) else "mmc"

    r_val = float(weekly_concurrent_rounds)
    cons_basis = StakingBasis(
        payout_rule=payout_rule,
        payout_factor=float(conservative_payout_factor),
        mmc_haircut=0.0,
        use_mmc=False,
        concurrent_rounds=r_val,
        settlement_rounds=int(settlement_rounds),
        use_fnc_as_ncorr=True,
        label=f"Score-Only {payout_rule.upper()} (CORR/FNC only, PF={conservative_payout_factor:g}, R={r_val:g})",
    )
    live_basis = StakingBasis(
        payout_rule=payout_rule,
        payout_factor=float(live_payout_factor),
        mmc_haircut=eff_haircut,
        use_mmc=True,
        concurrent_rounds=r_val,
        settlement_rounds=int(settlement_rounds),
        use_fnc_as_ncorr=True,
        apply_haircut_to_proxy_only=True,
        label=f"Realistic Live {payout_rule.upper()} (PF={live_payout_factor:g}, {eff_haircut:g}x {'BMC proxy' if mmc_is_proxy else 'MMC'}, R={r_val:g})",
    )
    textbook_basis = StakingBasis(
        payout_rule=payout_rule,
        payout_factor=DEFAULT_PAYOUT_FACTOR,
        mmc_haircut=1.0,
        use_mmc=True,
        concurrent_rounds=r_val,
        settlement_rounds=int(settlement_rounds),
        use_fnc_as_ncorr=True,
        apply_haircut_to_proxy_only=False,
        label=f"V3 Contract {payout_rule.upper()} (PF=1.0, 1.0x MMC, R={r_val:g})",
    )

    cons_pnl = simulate_variant_pnl(
        per_era_corr,
        basis=cons_basis,
        per_era_mmc=None,
        per_era_fnc=per_era_fnc,
        mmc_is_proxy=False,
        neutral_churn=neutral_churn,
        total_capital=total_capital,
        era_dates=era_dates,
    )
    cons_mc = simulate_stake_pnl_monte_carlo(
        per_era_corr,
        per_era_mmc=None,
        per_era_fnc=per_era_fnc,
        use_fnc_as_ncorr=True,
        mmc_is_proxy=False,
        neutral_churn=neutral_churn,
        total_capital=total_capital,
        concurrent_rounds=r_val,
        settlement_rounds=settlement_rounds,
        payout_factor=conservative_payout_factor,
        payout_rule=payout_rule,
        staking_mode="compound",
        n_sims=n_sims,
        block_size=block_size,
        random_state=random_state,
        title=f"{title} [Score-Only Floor]",
        era_dates=era_dates,
        retain_paths=retain_paths,
    )

    live_pnl = simulate_variant_pnl(
        per_era_corr,
        basis=live_basis,
        per_era_mmc=per_era_mmc,
        per_era_fnc=per_era_fnc,
        mmc_is_proxy=bool(mmc_is_proxy),
        neutral_churn=neutral_churn,
        total_capital=total_capital,
        era_dates=era_dates,
    )
    live_mc = simulate_stake_pnl_monte_carlo(
        per_era_corr,
        per_era_mmc=haircutted_mmc,
        per_era_fnc=per_era_fnc,
        use_fnc_as_ncorr=True,
        mmc_is_proxy=bool(mmc_is_proxy),
        neutral_churn=neutral_churn,
        total_capital=total_capital,
        concurrent_rounds=r_val,
        settlement_rounds=settlement_rounds,
        payout_factor=live_payout_factor,
        payout_rule=payout_rule,
        staking_mode="compound",
        n_sims=n_sims,
        block_size=block_size,
        random_state=random_state,
        title=f"{title} [Realistic Live]",
        era_dates=era_dates,
        retain_paths=retain_paths,
    )

    opt_pnl = simulate_variant_pnl(
        per_era_corr,
        basis=textbook_basis,
        per_era_mmc=per_era_mmc,
        per_era_fnc=per_era_fnc,
        mmc_is_proxy=bool(mmc_is_proxy),
        neutral_churn=neutral_churn,
        total_capital=total_capital,
        era_dates=era_dates,
    )

    return LiveStakingScenarioBundle(
        title=title,
        conservative_floor={"pnl": cons_pnl, "mc": cons_mc},
        realistic_live={"pnl": live_pnl, "mc": live_mc},
        optimistic_raw_proxy={"pnl": opt_pnl},
        meta=LiveStakingScenarioMeta(
            payout_factor=float(live_payout_factor),
            conservative_payout_factor=float(conservative_payout_factor),
            bmc_haircut=float(eff_haircut),
            concurrent_rounds=r_val,
            settlement_rounds=int(settlement_rounds),
            mmc_is_proxy=bool(mmc_is_proxy),
        ),
    )


def build_live_staking_scenarios_df(
    scenarios_by_variant: Mapping[str, Dict[str, Any]],
) -> pd.DataFrame:
    """Build a side-by-side Conservative Floor vs. Realistic Live Estimate staking comparison table."""
    rows: List[Dict[str, Any]] = []
    for variant_name, bundle in scenarios_by_variant.items():
        c_pnl = bundle["conservative_floor"]["pnl"]
        c_mc = bundle["conservative_floor"]["mc"]
        l_pnl = bundle["realistic_live"]["pnl"]
        l_mc = bundle["realistic_live"]["mc"]
        m = bundle["meta"]
        rows.append({
            "variant": str(variant_name),
            "conservative_end_gbp": round(float(c_pnl["end_capital"]), 2),
            "conservative_return_pct": round(float(c_pnl["total_return_pct"]), 2),
            "conservative_worst_dip_pct": round(float(c_pnl["money_drawdown_pct"]), 2),
            "conservative_mc_p_profit_pct": round(float(c_mc["mc_prob_profit_pct"]), 1),
            "realistic_live_end_gbp": round(float(l_pnl["end_capital"]), 2),
            "realistic_live_return_pct": round(float(l_pnl["total_return_pct"]), 2),
            "realistic_live_worst_dip_pct": round(float(l_pnl["money_drawdown_pct"]), 2),
            "realistic_live_mc_p_profit_pct": round(float(l_mc["mc_prob_profit_pct"]), 1),
            "realistic_live_mc_median_gbp": round(float(l_mc["mc_median_final_stake"]), 2),
            "payout_factor": round(float(m["payout_factor"]), 2),
            "bmc_haircut": round(float(m["bmc_haircut"]), 2),
            "concurrent_rounds": round(float(m["concurrent_rounds"]), 2),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 4-Layer Analysis Suite: Executive Scorecards, JSON Export, CORR & Residuals
# ---------------------------------------------------------------------------

def _json_safe_scalar(value: Any) -> Any:
    """Convert NumPy scalars and non-finite floats into strict RFC-8259 JSON-compatible values."""
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        return fval if np.isfinite(fval) else None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return str(value)


def format_tuw_years(
    tuw_eras: Any,
    periods_per_year: float = 52.0,
) -> str:
    """Format Time-under-Water era count cleanly in years (e.g. `1.25 yr (65 eras)`)."""
    if tuw_eras is None:
        return "N/A"
    try:
        val = float(tuw_eras)
    except (TypeError, ValueError):
        return "N/A"
    if not np.isfinite(val):
        return "N/A"
    eras_int = max(0, int(round(val)))
    yrs = float(eras_int) / max(1.0, float(periods_per_year))
    return f"{yrs:.2f} yr ({eras_int}e)"


def _prioritize_and_mark_winner(
    df: pd.DataFrame,
    best_variant_name: Optional[str] = None,
) -> pd.DataFrame:
    """Return a copy of `df` with `best_variant_name` promoted to row 0 and prefixed with `[WINNER]`."""
    out = df.copy().reset_index(drop=True)
    if best_variant_name is None or "variant" not in out.columns or out.empty:
        return out
    is_winner = out["variant"].astype(str) == str(best_variant_name)
    if bool(is_winner.any()):
        out = pd.concat([out.loc[is_winner], out.loc[~is_winner]], axis=0, ignore_index=True)
        out["variant"] = np.where(
            out["variant"].astype(str) == str(best_variant_name),
            "[WINNER] " + out["variant"].astype(str),
            out["variant"].astype(str),
        )
    return out


def compute_science_score_pct(
    validation_corr: Any,
    validation_sharpe: Any,
    *,
    corr_ceiling: float = CORR_SANITY_HIGH_THRESHOLD,
    sharpe_ceiling: float = SHARPE_OFFICIAL_CEILING,
) -> float:
    """Compute a 0–100% Science Score normalizing validation CORR and Sharpe against Numerai's official ceilings.

    Uses `corr_ceiling = 0.040` (4.0% CORR) and `sharpe_ceiling = 2.50` (validation Sharpe), clamping each
    component to `[0%, 100%]` and averaging them equally (50% CORR + 50% Sharpe).
    """
    c_ceil = max(1e-9, float(corr_ceiling))
    s_ceil = max(1e-9, float(sharpe_ceiling))
    c_val = float(pd.to_numeric(validation_corr, errors="coerce"))
    s_val = float(pd.to_numeric(validation_sharpe, errors="coerce"))
    parts: List[float] = []
    if np.isfinite(c_val):
        parts.append(float(np.clip(c_val / c_ceil, 0.0, 1.0)) * 100.0)
    if np.isfinite(s_val):
        parts.append(float(np.clip(s_val / s_ceil, 0.0, 1.0)) * 100.0)
    if not parts:
        return float(np.nan)
    return round(float(np.mean(parts)), 1)


def _compute_live_round_metrics_for_row(
    row: Mapping[str, Any],
    *,
    live_round_eras: int = CLASSIC_SETTLEMENT_ROUNDS,
) -> Dict[str, Any]:
    """Compute per-live-Numerai-round (default 12-era / 60-day) Money (1A) and Science (1B) metrics for one variant row."""
    round_len = max(1, int(live_round_eras))
    raw_corrs = row.get("validation_era_corrs", None)
    era_s = pd.Series(dtype=np.float64)
    if isinstance(raw_corrs, pd.Series):
        era_s = pd.to_numeric(raw_corrs, errors="coerce").dropna().astype(np.float64)
    elif isinstance(raw_corrs, Mapping) and raw_corrs:
        era_s = pd.to_numeric(pd.Series(raw_corrs), errors="coerce").dropna().astype(np.float64)
    elif isinstance(raw_corrs, (list, tuple, np.ndarray)) and len(raw_corrs) > 0:
        era_s = pd.to_numeric(pd.Series(raw_corrs), errors="coerce").dropna().astype(np.float64)

    n_eras = len(era_s)
    if n_eras == 0:
        for count_key in ("n_validation_eras", "n_eras", "validation_eras_count"):
            raw_n = row.get(count_key, None)
            if raw_n is not None:
                n_num = float(pd.to_numeric(raw_n, errors="coerce"))
                if np.isfinite(n_num) and n_num > 0:
                    n_eras = int(round(n_num))
                    break

    n_live_rounds = (float(n_eras) / float(round_len)) if n_eras > 0 else float(np.nan)
    live_rounds_span = f"{n_live_rounds:.1f} rds ({n_eras}e)" if n_eras > 0 else "N/A"

    start_cap = float(pd.to_numeric(row.get("start_capital", 1000.0), errors="coerce"))
    if not np.isfinite(start_cap) or start_cap <= 0.0:
        start_cap = 1000.0
    end_cap = float(pd.to_numeric(row.get("end_capital", np.nan), errors="coerce"))
    tot_profit = float(pd.to_numeric(row.get("total_profit", np.nan), errors="coerce"))
    if not np.isfinite(tot_profit) and np.isfinite(end_cap):
        tot_profit = end_cap - start_cap

    per_era_mean_return_pct = float(np.nan)
    if n_eras > 0 and np.isfinite(end_cap):
        if end_cap <= 0.0:
            per_era_mean_return_pct = -100.0
        else:
            per_era_mean_return_pct = round(
                float(((end_cap / start_cap) ** (1.0 / float(n_eras)) - 1.0) * 100.0), 4
            )

    live_round_return_pct = float(np.nan)
    live_round_profit_gbp = float(np.nan)
    if np.isfinite(n_live_rounds) and n_live_rounds > 0.0:
        if np.isfinite(end_cap):
            if end_cap <= 0.0:
                live_round_return_pct = -100.0
            else:
                live_round_return_pct = round(
                    float(((end_cap / start_cap) ** (1.0 / n_live_rounds) - 1.0) * 100.0), 2
                )
        if np.isfinite(tot_profit):
            live_round_profit_gbp = round(float(tot_profit / n_live_rounds), 2)

    val_corr = float(pd.to_numeric(row.get("validation_corr", np.nan), errors="coerce"))
    live_round_12e_corr = float(np.nan)
    live_round_12e_pos_pct = float(np.nan)
    if len(era_s) >= round_len:
        rolling_round_means = era_s.rolling(window=round_len, min_periods=round_len).mean().dropna()
        if len(rolling_round_means) > 0:
            live_round_12e_corr = round(float(rolling_round_means.mean()), 4)
            live_round_12e_pos_pct = round(float((rolling_round_means > 0.0).mean() * 100.0), 1)
    elif np.isfinite(val_corr):
        live_round_12e_corr = round(float(val_corr), 4)

    return {
        "per_era_mean_return_pct": per_era_mean_return_pct,
        "live_round_return_pct": live_round_return_pct,
        "live_round_profit_gbp": live_round_profit_gbp,
        "live_rounds_span": live_rounds_span,
        "live_round_12e_corr": live_round_12e_corr,
        "rolling_12e_mean_corr": live_round_12e_corr,
        "live_round_12e_pos_pct": live_round_12e_pos_pct,
    }


def _order_scorecard_with_oracles(
    df: pd.DataFrame,
    best_variant_name: Optional[str] = None,
) -> pd.DataFrame:
    """Place Oracle Ceiling at top, Anti-Oracle at bottom, and sort remaining experiments by performance."""
    out = df.copy().reset_index(drop=True)
    if "variant" not in out.columns or out.empty:
        return out
    v_str = out["variant"].astype(str)
    is_upper = v_str.isin(
        {
            "v6 Benchmark Ceiling [Empirical]",
            "SOTA Benchmark Ceiling [Upper Bound]",
            "Oracle Ceiling [Upper Bound]",
        }
    )
    is_lower = v_str == "Anti-Oracle [Lower Bound]"
    is_mid = ~(is_upper | is_lower)
    mid_df = out.loc[is_mid].copy()
    if best_variant_name is not None and not mid_df.empty:
        mid_df["variant"] = np.where(
            mid_df["variant"].astype(str) == str(best_variant_name),
            "[WINNER] " + mid_df["variant"].astype(str),
            mid_df["variant"].astype(str),
        )
    return pd.concat([out.loc[is_upper], mid_df, out.loc[is_lower]], axis=0, ignore_index=True)


def build_executive_scorecard_tables(
    comparison_df: pd.DataFrame,
    *,
    best_variant_name: Optional[str] = None,
    periods_per_year: float = 52.0,
    corr_ceiling: float = CORR_SANITY_HIGH_THRESHOLD,
    sharpe_ceiling: float = SHARPE_OFFICIAL_CEILING,
    live_round_eras: int = CLASSIC_SETTLEMENT_ROUNDS,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split the wide comparison DataFrame into two compact, untruncated Executive Scorecard tables.

    Returns `(money_df, science_df)`:
      - `money_df` (Table 1A, 10 cols): `variant`, `end_capital`, `total_return_pct`,
        `live_round_return_pct`, `live_round_profit_gbp`, `money_drawdown_pct`,
        `max_drawdown_gbp`, `worst_round_gbp`, `tuw_max_eras` (formatted in years), `live_rounds_span`.
      - `science_df` (Table 1B, 11 cols): `variant`, `train_corr`, `validation_corr`, `corr_gap`,
        `validation_sharpe`, `live_round_12e_corr`, `live_round_12e_pos_pct`, `validation_psr`,
        `validation_dsr`, `science_score_pct`, `sanity_status`.
    """
    if comparison_df is None or comparison_df.empty:
        return pd.DataFrame(), pd.DataFrame()

    base = _order_scorecard_with_oracles(comparison_df, best_variant_name=best_variant_name)
    live_round_rows = [
        _compute_live_round_metrics_for_row(base.loc[idx], live_round_eras=live_round_eras)
        for idx in base.index
    ]

    money_cols = [
        "variant",
        "end_capital",
        "per_era_mean_return_pct",
        "total_return_pct",
        "live_round_return_pct",
        "live_round_profit_gbp",
        "money_drawdown_pct",
        "max_drawdown_gbp",
        "worst_round_gbp",
        "tuw_max_eras",
        "live_rounds_span",
    ]
    optional_money_cols = (
        "cagr_pct",
        "excess_over_risk_free_gbp",
        "wallet_sharpe_ann",
        "wallet_sortino_ann",
        "calmar_ratio",
        "win_rate_pct",
        "profit_factor",
        "pnl_basis",
        "v3_contract_end_capital",
        "textbook_end_capital",
        "textbook_per_era_mean_return_pct",
        "pre_1393_end_capital",
        "score_only_gbp",
        "excess_over_null_gbp",
        "p_null",
    )
    for opt_col in optional_money_cols:
        if opt_col in base.columns:
            money_cols.append(opt_col)
    money_data: Dict[str, Any] = {}
    for col in money_cols:
        if col in ("per_era_mean_return_pct", "live_round_return_pct", "live_round_profit_gbp", "live_rounds_span"):
            money_data[col] = [r[col] for r in live_round_rows]
        elif col not in base.columns:
            money_data[col] = [np.nan] * len(base)
        elif col in ("variant", "pnl_basis"):
            money_data[col] = base[col].astype(str).tolist()
        elif col == "p_null":
            money_data[col] = pd.to_numeric(base[col], errors="coerce").round(4).tolist()
        elif col == "textbook_per_era_mean_return_pct":
            money_data[col] = pd.to_numeric(base[col], errors="coerce").round(4).tolist()
        elif col == "tuw_max_eras":
            money_data[col] = [
                format_tuw_years(v, periods_per_year=periods_per_year)
                for v in base[col].tolist()
            ]
        else:
            money_data[col] = pd.to_numeric(base[col], errors="coerce").round(2).tolist()
    money_df = pd.DataFrame(money_data)

    science_cols = [
        "variant",
        "train_corr",
        "validation_corr",
        "corr_gap",
        "validation_sharpe",
        "live_round_12e_corr",
        "live_round_12e_pos_pct",
        "validation_psr",
        "validation_dsr",
        "science_score_pct",
        "sanity_status",
    ]
    val_corr_vals = base["validation_corr"].tolist() if "validation_corr" in base.columns else [np.nan] * len(base)
    val_sharpe_vals = base["validation_sharpe"].tolist() if "validation_sharpe" in base.columns else [np.nan] * len(base)
    science_scores = [
        compute_science_score_pct(
            c_v,
            s_v,
            corr_ceiling=corr_ceiling,
            sharpe_ceiling=sharpe_ceiling,
        )
        for c_v, s_v in zip(val_corr_vals, val_sharpe_vals)
    ]

    science_data: Dict[str, Any] = {}
    for col in science_cols:
        if col == "science_score_pct":
            science_data[col] = science_scores
        elif col in ("live_round_12e_corr", "live_round_12e_pos_pct"):
            science_data[col] = [r[col] for r in live_round_rows]
        elif col not in base.columns:
            science_data[col] = [np.nan] * len(base)
        elif col in ("variant", "sanity_status"):
            science_data[col] = base[col].astype(str).tolist()
        else:
            science_data[col] = pd.to_numeric(base[col], errors="coerce").round(4).tolist()
    science_df = pd.DataFrame(science_data)

    return money_df, science_df


def build_diagnostics_summary_table(
    comparison_df: pd.DataFrame,
    *,
    best_variant_name: Optional[str] = None,
) -> pd.DataFrame:
    """Build the compact 7-column Layer 3 Model Diagnostics table (no horizontal truncation)."""
    if comparison_df is None or comparison_df.empty:
        return pd.DataFrame()

    base = _order_scorecard_with_oracles(comparison_df, best_variant_name=best_variant_name)
    diag_cols = [
        "variant",
        "feature_exposure",
        "validation_fnc",
        "validation_fnc_sharpe",
        "validation_mae",
        "forecast_bias",
        "directional_hit_rate",
    ]
    out_data: Dict[str, Any] = {}
    for col in diag_cols:
        if col not in base.columns:
            out_data[col] = [np.nan] * len(base)
        elif col == "variant":
            out_data[col] = base[col].astype(str).tolist()
        else:
            out_data[col] = pd.to_numeric(base[col], errors="coerce").round(4).tolist()
    return pd.DataFrame(out_data)


def display_compact_dataframe(
    df: pd.DataFrame,
    *,
    title: Optional[str] = None,
) -> None:
    """Display a compact DataFrame without horizontal `...` column truncation."""
    if title:
        print(title)
    with pd.option_context(
        "display.max_columns",
        None,
        "display.width",
        220,
        "display.max_colwidth",
        64,
        "display.expand_frame_repr",
        False,
    ):
        if ipython_display is not None:
            try:
                ipython_display(df)
            except Exception:
                print(df.to_string(index=False))
        else:
            print(df.to_string(index=False))


def export_winner_scorecard_json(
    comparison_df: pd.DataFrame,
    *,
    best_variant_name: str,
    model_tag: str,
    output_dir: Union[str, Path],
    experiment_meta: Optional[Mapping[str, Any]] = None,
    periods_per_year: float = 52.0,
) -> Path:
    """Export the Train-CV-Locked Winner's scorecard row to `summary_<model_tag>.json` for cross-notebook comparison."""
    if comparison_df is None or comparison_df.empty:
        raise ValueError("comparison_df must be non-empty to export winner scorecard JSON.")

    matched = comparison_df.loc[comparison_df["variant"].astype(str) == str(best_variant_name)]
    winner_row = matched.reset_index(drop=True).loc[0] if not matched.empty else comparison_df.reset_index(drop=True).loc[0]

    tuw_eras_raw = winner_row.get("tuw_max_eras", np.nan)
    tuw_eras_num = _json_safe_scalar(tuw_eras_raw)
    tuw_years_val = (
        round(float(tuw_eras_num) / max(1.0, float(periods_per_year)), 3)
        if isinstance(tuw_eras_num, (int, float))
        else None
    )

    money_keys = (
        "end_capital",
        "total_return_pct",
        "cagr_pct",
        "risk_free_end_capital_gbp",
        "excess_over_risk_free_gbp",
        "wallet_sharpe_ann",
        "wallet_sortino_ann",
        "calmar_ratio",
        "win_rate_pct",
        "profit_factor",
        "money_drawdown_pct",
        "max_drawdown_gbp",
        "worst_round_gbp",
        "tuw_max_eras",
        "pnl_basis",
        "v3_contract_end_capital",
        "score_only_gbp",
        "n_validation_eras",
    )
    science_keys = (
        "train_corr",
        "validation_corr",
        "corr_gap",
        "validation_sharpe",
        "validation_lo_sharpe",
        "annualized_lo_sharpe",
        "era_sortino",
        "validation_psr",
        "validation_psr_lo",
        "validation_dsr",
        "validation_dsr_lo",
        "sanity_status",
    )
    diagnostics_keys = (
        "feature_exposure",
        "validation_fnc",
        "validation_fnc_sharpe",
        "validation_mae",
        "forecast_bias",
        "directional_hit_rate",
        "adf_pvalue",
        "ljung_box_pvalue",
        "arch_lm_pvalue",
        "hhi_pos",
        "hhi_neg",
    )

    live_round_info = _compute_live_round_metrics_for_row(winner_row)
    money_metrics = {k: _json_safe_scalar(winner_row.get(k, None)) for k in money_keys}
    money_metrics["tuw_max_years"] = tuw_years_val
    money_metrics["tuw_formatted"] = format_tuw_years(tuw_eras_raw, periods_per_year=periods_per_year)
    money_metrics["live_round_return_pct"] = _json_safe_scalar(live_round_info["live_round_return_pct"])
    money_metrics["live_round_profit_gbp"] = _json_safe_scalar(live_round_info["live_round_profit_gbp"])
    money_metrics["live_rounds_span"] = live_round_info["live_rounds_span"]
    science_metrics = {k: _json_safe_scalar(winner_row.get(k, None)) for k in science_keys}
    science_metrics["live_round_12e_corr"] = _json_safe_scalar(live_round_info["live_round_12e_corr"])
    science_metrics["live_round_12e_pos_pct"] = _json_safe_scalar(live_round_info["live_round_12e_pos_pct"])
    science_metrics["science_score_pct"] = _json_safe_scalar(
        compute_science_score_pct(
            winner_row.get("validation_corr", np.nan),
            winner_row.get("validation_sharpe", np.nan),
        )
    )
    diagnostics_metrics = {k: _json_safe_scalar(winner_row.get(k, None)) for k in diagnostics_keys}

    safe_tag = (
        str(model_tag or "model")
        .strip()
        .lower()
        .replace(" ", "_")
        .replace("/", "_")
        .replace("\\", "_")
    )
    payload: Dict[str, Any] = {
        "model_tag": safe_tag,
        "variant": str(winner_row.get("variant", best_variant_name)),
        "exported_at": datetime.now().isoformat(timespec="seconds"),
        "experiment_meta": {
            str(k): _json_safe_scalar(v) for k, v in (experiment_meta or {}).items()
        },
        **money_metrics,
        **science_metrics,
        **diagnostics_metrics,
        "money_table": money_metrics,
        "science_table": science_metrics,
        "diagnostics_table": diagnostics_metrics,
    }

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"summary_{safe_tag}.json"
    out_path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    return out_path


def _extract_variant_era_corrs(entry: Any) -> pd.Series:
    """Extract a clean, chronologically sorted per-era validation CORR Series from a variant entry."""
    raw = entry["validation_era_corrs"] if isinstance(entry, Mapping) and "validation_era_corrs" in entry else entry
    return pd.Series(raw, dtype=np.float64).dropna().sort_index()


def plot_residuals_vs_actual_scatter(
    y_true: Any,
    predictions_by_model: Mapping[str, Any],
    *,
    max_points: int = 6000,
    random_state: int = 42,
    save_path: Optional[Any] = None,
) -> None:
    """Plot side-by-side Residuals vs Actual scatter charts with a dashed y=0 reference line."""

    if not predictions_by_model:
        return

    actual = np.asarray(y_true, dtype=np.float64).ravel()
    finite_actual = np.isfinite(actual)
    items = list(predictions_by_model.items())
    n_models = len(items)
    if n_models == 0:
        return

    model_colors = get_distinct_model_colors([name for name, _ in items])
    rng = np.random.default_rng(int(random_state))

    fig, axes = plt.subplots(
        1,
        n_models,
        figsize=(min(7.0 * n_models, 21.0), 5.0),
        sharex=True,
        sharey=True,
        squeeze=False,
        facecolor="white",
    )
    for idx, (ax, (name, entry)) in enumerate(zip(axes.flatten(), items)):
        ax.set_facecolor("white")
        pred = _extract_variant_predictions(entry)
        valid = finite_actual & np.isfinite(pred)
        a_v = actual[valid]
        r_v = pred[valid] - a_v
        if len(a_v) > max_points:
            sample_idx = rng.choice(len(a_v), size=int(max_points), replace=False)
            a_v = a_v[sample_idx]
            r_v = r_v[sample_idx]

        ax.scatter(a_v, r_v, alpha=0.55, s=24, color=model_colors[name], edgecolors="none")
        ax.axhline(0.0, color="black", linestyle="--", linewidth=1.3, zorder=3)
        ax.set_title(f"{name}: Residuals vs Actual", fontsize=11.0, fontweight="bold")
        ax.set_xlabel("Actual Target")
        ax.set_ylabel("Residual: Predicted - Actual")
        ax.yaxis.grid(True, color="grey", alpha=0.25)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle(
        "Residuals vs Actual Target (below 0 = under-predicting)",
        fontsize=13.0,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=140)
    plt.show()
    plt.close(fig)
    del fig
    gc.collect()


def plot_model_diagnostics_summary(
    diagnostics_df: pd.DataFrame,
    *,
    title: str = "3A. Model Diagnostics Visual Summary (NaN-Safe)",
    exclude_variants: Sequence[str] = ("Oracle Ceiling [Upper Bound]", "Anti-Oracle [Lower Bound]"),
    save_path: Optional[Any] = None,
) -> None:
    """Plot a NaN-safe 2x2 horizontal diagnostic dashboard from the Layer 3 diagnostics table."""

    if diagnostics_df is None or diagnostics_df.empty:
        return

    df = diagnostics_df.copy()
    if exclude_variants:
        excl = set(exclude_variants)
        mask = pd.Series([not any(ex in str(s) for ex in excl) for s in df["variant"]], index=df.index)
        if mask.any():
            df = df.loc[mask].copy()
    df = df.reset_index(drop=True)
    if df.empty:
        return

    variants = df["variant"].astype(str).tolist()
    y_pos = np.arange(len(variants))
    colors = ["#059669" if "[BEST]" in v else "#3b82f6" for v in variants]

    panels = [
        ("validation_fnc", "Feature-Neutralized CORR (FNC)", 0.0, "Higher is better"),
        ("feature_exposure", "Max Feature Exposure", None, "Lower = less factor risk"),
        ("directional_hit_rate", "Directional Hit Rate (%)", 50.0, "Above 50% = directional edge"),
        ("validation_mae", "Validation MAE", None, "Lower = tighter calibration"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(15.5, max(5.8, 0.75 * len(variants) + 3.0)), facecolor="white", sharey=True)
    for ax, (col, col_title, ref_val, subtitle) in zip(axes.flatten(), panels):
        ax.set_facecolor("white")
        vals = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64) if col in df.columns else np.full(len(df), np.nan)
        finite_mask = np.isfinite(vals)

        if finite_mask.any():
            plot_vals = np.where(finite_mask, vals, 0.0)
            bars = ax.barh(y_pos, plot_vals, color=colors, alpha=0.85, edgecolor="white", height=0.62)
            for idx, (bar, v, is_ok) in enumerate(zip(bars, vals, finite_mask)):
                if not is_ok:
                    bar.set_alpha(0.0)
                    ax.text(0.02, idx, "N/A (missing)", va="center", ha="left", fontsize=8.5, color="#94a3b8", style="italic", transform=ax.get_yaxis_transform())
                else:
                    fmt = f"{v:.4f}" if abs(v) < 10.0 else f"{v:.2f}%"
                    x_anchor = v
                    ha_align = "left" if v >= 0 else "right"
                    x_off = 4 if v >= 0 else -4
                    ax.annotate(fmt, xy=(x_anchor, idx), xytext=(x_off, 0), textcoords="offset points", va="center", ha=ha_align, fontsize=8.4, fontweight="bold", color="#1e293b")
            f_min, f_max = float(np.min(vals[finite_mask])), float(np.max(vals[finite_mask]))
            span = max(f_max - f_min, abs(f_max) * 0.15, 0.01)
            lo = min(0.0, f_min - 0.18 * span) if f_min < 0 else (min(ref_val * 0.9, f_min * 0.9) if ref_val is not None and ref_val > 0 else 0.0)
            hi = f_max + 0.24 * span
            ax.set_xlim(lo, hi)
        else:
            ax.text(0.5, 0.5, f"All values NaN for {col}", transform=ax.transAxes, ha="center", va="center", fontsize=10, color="#94a3b8", style="italic")

        if ref_val is not None:
            ax.axvline(ref_val, color="#0f172a", linestyle="--", linewidth=1.1, alpha=0.7)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(variants, fontsize=9.0)
        ax.invert_yaxis()
        ax.set_title(f"{col_title}\n({subtitle})", fontsize=10.5, fontweight="bold", pad=6)
        ax.grid(axis="x", color="#e2e8f0", linewidth=0.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle(title, fontsize=13.0, fontweight="bold", y=0.98)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=140)
    plt.show()
    plt.close(fig)
    del fig
    gc.collect()


def plot_numerai_residual_diagnostics(
    y_true: Any,
    predictions_by_model: Mapping[str, Any],
    eras: Any,
    *,
    max_models: int = 2,
    exclude_variants: Sequence[str] = ("Oracle Ceiling [Upper Bound]", "Anti-Oracle [Lower Bound]"),
    title: str = "3C. Numerai Residual & Tail-Conviction Diagnostics (Per-Era)",
    era_dates: Optional[Union[pd.Series, Mapping[Any, Any]]] = None,
    save_path: Optional[Any] = None,
) -> pd.DataFrame:
    """Numerai-adapted residual & tail diagnostics computed strictly per-era (Decile Calibration, Era CORR Timeline, Tail Conviction Buckets)."""

    if not predictions_by_model:
        return pd.DataFrame()

    excl = set(exclude_variants)
    candidates = [
        (name, entry)
        for name, entry in predictions_by_model.items()
        if name not in excl and "oracle" not in str(name).lower()
    ]
    if not candidates:
        return pd.DataFrame()

    # Prioritize non-shuffle models first, up to max_models (or include RandomShuffle as 2nd if only 1 model)
    non_shuffle = [(n, e) for n, e in candidates if "randomshuffle" not in str(n).lower()]
    shuffle_items = [(n, e) for n, e in candidates if "randomshuffle" in str(n).lower()]
    selected = non_shuffle[:max_models]
    if len(selected) < max_models and shuffle_items:
        selected.extend(shuffle_items[: max_models - len(selected)])
    if not selected:
        selected = candidates[:max_models]

    actual_s = pd.Series(np.asarray(y_true, dtype=np.float64).ravel())
    era_s = pd.Series(np.asarray(eras).ravel())
    model_names = [n for n, _ in selected]
    model_colors = get_distinct_model_colors(model_names, winner_name=model_names[0] if model_names else None)

    decile_stats: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    era_corrs_map: Dict[str, pd.Series] = {}
    tail_buckets_rows: List[Dict[str, Any]] = []

    for name, entry in selected:
        pred_arr = _extract_variant_predictions(entry)
        df_m = pd.DataFrame({"era": era_s, "actual": actual_s, "pred": pred_arr}).dropna()
        if df_m.empty:
            continue

        # 1) Per-era predicted decile calibration (mean actual - 0.50 per decile per era)
        df_m["pct_rank"] = df_m.groupby("era", sort=False)["pred"].rank(pct=True, method="first")
        df_m["decile"] = np.clip(np.ceil(df_m["pct_rank"] * 10.0).astype(int), 1, 10)
        df_m["actual_centered"] = df_m["actual"] - 0.50
        era_dec = df_m.groupby(["era", "decile"], sort=False)["actual_centered"].mean().unstack("decile")
        dec_mean = era_dec.mean(axis=0).reindex(range(1, 11)).to_numpy(dtype=np.float64)
        dec_se = (era_dec.std(axis=0, ddof=1) / np.sqrt(np.maximum(era_dec.count(axis=0), 1))).reindex(range(1, 11)).to_numpy(dtype=np.float64)
        decile_stats[name] = (dec_mean, dec_se)

        # 2) Era-level CORR
        if isinstance(entry, Mapping) and "validation_era_corrs" in entry:
            era_corrs_map[name] = _extract_variant_era_corrs(entry)
        else:
            era_corrs_map[name] = pd.Series(
                {
                    era_key: float(np.corrcoef(grp["pred"], grp["actual"])[0, 1])
                    for era_key, grp in df_m.groupby("era", sort=True)
                    if len(grp) > 2
                },
                dtype=np.float64,
            ).dropna()

        # 3) Per-era High-Conviction Tail Buckets (Top 10% & Bottom 10% ranked predictions)
        top_mask = df_m["pct_rank"] >= 0.90
        bot_mask = df_m["pct_rank"] <= 0.10
        hc_df = df_m.loc[top_mask | bot_mask].copy()
        n_hc = len(hc_df)
        if n_hc > 0:
            is_top = hc_df["pct_rank"] >= 0.90
            tail_hit = ((is_top & (hc_df["actual"] >= 0.75)) | (~is_top & (hc_df["actual"] <= 0.25))).mean() * 100.0
            false_conv = ((is_top & (hc_df["actual"] <= 0.25)) | (~is_top & (hc_df["actual"] >= 0.75))).mean() * 100.0
            neutral_mid = max(0.0, 100.0 - tail_hit - false_conv)
        else:
            tail_hit, neutral_mid, false_conv = 0.0, 100.0, 0.0

        d_spread = float(dec_mean[-1] - dec_mean[0]) if np.isfinite(dec_mean[-1]) and np.isfinite(dec_mean[0]) else np.nan
        tail_buckets_rows.append({
            "variant": name,
            "tail_hit_pct": round(float(tail_hit), 2),
            "neutral_mid_pct": round(float(neutral_mid), 2),
            "false_conviction_pct": round(float(false_conv), 2),
            "decile_10_minus_1_spread": round(d_spread, 5) if np.isfinite(d_spread) else np.nan,
        })

    if not decile_stats:
        return pd.DataFrame()

    fig, (ax_dec, ax_era, ax_tail) = plt.subplots(1, 3, figsize=(18.5, 5.4), facecolor="white")
    for ax in (ax_dec, ax_era, ax_tail):
        ax.set_facecolor("white")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Panel 1: Predicted Decile Calibration
    deciles = np.arange(1, 11)
    ax_dec.axhline(0.0, color="#0f172a", linestyle="--", linewidth=1.1, alpha=0.75)
    for name, (d_mean, d_se) in decile_stats.items():
        col = model_colors[name]
        ax_dec.plot(deciles, d_mean, marker="o", linewidth=2.2, color=col, label=f"{name} (D10-D1: {d_mean[-1]-d_mean[0]:+.4f})")
        ax_dec.fill_between(deciles, d_mean - d_se, d_mean + d_se, color=col, alpha=0.16)
    ax_dec.set_xticks(deciles)
    ax_dec.set_xlabel("Within-Era Predicted Decile (1 = Lowest, 10 = Highest)")
    ax_dec.set_ylabel("Mean (Actual Target − 0.50) ± 1 SE")
    ax_dec.set_title("Per-Era Predicted Decile Calibration\n(Steeper Tail Slope = Stronger 1.5-Power CORR)", fontsize=10.8, fontweight="bold")
    ax_dec.grid(axis="y", color="#e2e8f0", linewidth=0.8)
    ax_dec.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.9, fontsize=8.3)

    # Panel 2: Era-Level CORR Rolling Timeline
    ax_era.axhline(0.0, color="#0f172a", linestyle="--", linewidth=1.1, alpha=0.75)
    for name, e_corr in era_corrs_map.items():
        if len(e_corr) == 0:
            continue
        roll_w = min(20, max(2, len(e_corr) // 3))
        roll_s = e_corr.rolling(window=roll_w, min_periods=1).mean()
        x_idx = np.arange(len(roll_s))
        ax_era.plot(x_idx, roll_s.to_numpy(dtype=np.float64), linewidth=2.1, color=model_colors[name], label=f"{name} ({roll_w}-era roll, mean {e_corr.mean():+.4f})")
    ax_era.set_xlabel("Validation Era Step")
    ax_era.set_ylabel("Rolling Era CORR")
    ax_era.set_title("Era-Level CORR Spread & Regime Stability\n(Exposes Regime Drawdowns Hidden by Pooling)", fontsize=10.8, fontweight="bold")
    ax_era.grid(axis="y", color="#e2e8f0", linewidth=0.8)
    ax_era.legend(loc="best", frameon=True, facecolor="white", framealpha=0.9, fontsize=8.3)

    # Panel 3: High-Conviction Tail Buckets
    summary_df = pd.DataFrame(tail_buckets_rows)
    x_bar = np.arange(len(summary_df))
    hits = summary_df["tail_hit_pct"].to_numpy()
    mids = summary_df["neutral_mid_pct"].to_numpy()
    blowups = summary_df["false_conviction_pct"].to_numpy()
    ax_tail.bar(x_bar, hits, width=0.52, color="#10b981", label="Tail Hit (Extreme Right)")
    ax_tail.bar(x_bar, mids, width=0.52, bottom=hits, color="#cbd5e1", label="Neutral (Actual = 0.50)")
    ax_tail.bar(x_bar, blowups, width=0.52, bottom=hits + mids, color="#ef4444", label="False Conviction (Blowup)")
    for i, (h, m, b) in enumerate(zip(hits, mids, blowups)):
        ax_tail.text(i, h / 2.0, f"{h:.1f}%", ha="center", va="center", fontsize=8.8, fontweight="bold", color="white")
        ax_tail.text(i, h + m + b / 2.0, f"{b:.1f}%", ha="center", va="center", fontsize=8.8, fontweight="bold", color="white")
    ax_tail.set_xticks(x_bar)
    ax_tail.set_xticklabels([v.replace(" [", "\n[") for v in summary_df["variant"]], fontsize=8.8)
    ax_tail.set_ylim(0, 105)
    ax_tail.set_ylabel("Share of High-Conviction Rows (%)")
    ax_tail.set_title("High-Conviction Tail Buckets (Top & Bottom 10%)\n(Tail Hits vs False Conviction Blowups)", fontsize=10.8, fontweight="bold")
    ax_tail.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.9, fontsize=8.0)

    fig.suptitle(title, fontsize=13.0, fontweight="bold", y=0.98)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=140)
    plt.show()
    plt.close(fig)
    del fig
    gc.collect()
    return summary_df


def _extract_variant_predictions(entry: Any) -> np.ndarray:
    """Extract a 1D float64 prediction array from either a result dict or raw array-like."""
    raw = entry["validation_preds"] if isinstance(entry, Mapping) and "validation_preds" in entry else entry
    return np.asarray(raw, dtype=np.float64).ravel()


def _select_top2_variants(
    predictions_by_model: Mapping[str, Any],
    *,
    best_variant_name: Optional[str] = None,
    variant_order: Optional[Sequence[str]] = None,
) -> List[str]:
    """Select the top 2 variants for side-by-side residual comparison (locked winner first, then top runner-up)."""
    selected: List[str] = []
    if best_variant_name is not None and best_variant_name in predictions_by_model:
        selected.append(str(best_variant_name))
    candidates = list(variant_order) if variant_order is not None else list(predictions_by_model.keys())
    for name in candidates:
        name_str = str(name)
        if name_str in predictions_by_model and name_str not in selected:
            selected.append(name_str)
        if len(selected) >= 2:
            break
    if len(selected) < 2:
        for name in predictions_by_model:
            name_str = str(name)
            if name_str not in selected:
                selected.append(name_str)
            if len(selected) >= 2:
                break
    return selected[:2]


def plot_top2_residuals_vs_actual(
    y_true: Any,
    predictions_by_model: Mapping[str, Any],
    eras: Optional[Any] = None,
    *,
    best_variant_name: Optional[str] = None,
    variant_order: Optional[Sequence[str]] = None,
    max_scatter_points: int = 5000,
    jitter_strength: float = 0.0,
    random_state: int = 42,
    save_path: Optional[Any] = None,
) -> pd.DataFrame:
    """Plot a clean CAVU flight-deck style side-by-side Residuals vs. Actual Target comparison for the top 2 variants."""

    del eras  # Accepted for signature parity with plot_residual_diagnostics
    actual_all = np.asarray(y_true, dtype=np.float64).ravel()
    if len(actual_all) == 0:
        raise ValueError("y_true must be non-empty.")
    if not predictions_by_model:
        raise ValueError("predictions_by_model must contain at least one variant.")

    top_names = _select_top2_variants(
        predictions_by_model,
        best_variant_name=best_variant_name,
        variant_order=variant_order,
    )
    extracted: Dict[str, np.ndarray] = {}
    for name in top_names:
        pred_arr = _extract_variant_predictions(predictions_by_model[name])
        if len(pred_arr) != len(actual_all):
            raise ValueError(
                f"Prediction length mismatch for {name!r}: expected {len(actual_all)}, got {len(pred_arr)}."
            )
        extracted[name] = pred_arr

    finite_actual = np.isfinite(actual_all)
    unique_actuals = np.sort(np.unique(actual_all[finite_actual]))
    is_discrete = 2 <= len(unique_actuals) <= 10
    min_step = float(np.min(np.diff(unique_actuals))) if len(unique_actuals) >= 2 else 0.25
    jitter_half = min(abs(float(jitter_strength)), 0.16 * min_step) if (is_discrete and jitter_strength) else 0.0

    n_panels = len(top_names)
    fig, axes = plt.subplots(
        1,
        n_panels,
        figsize=(7 * n_panels, 5),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    flat_axes = axes.ravel()
    panel_colors = ("#2e8b57", "#e07b00")
    rng = np.random.default_rng(int(random_state))
    cap_pts = max(1, int(max_scatter_points))
    summary_rows: List[Dict[str, Any]] = []

    for idx, name in enumerate(top_names):
        ax = flat_axes[idx]
        pred_arr = extracted[name]
        mask = finite_actual & np.isfinite(pred_arr)
        if not np.any(mask):
            raise ValueError(f"No finite prediction/target pairs available for {name!r}.")

        a_v = actual_all[mask]
        p_v = pred_arr[mask]
        r_v = p_v - a_v
        mae_v = float(np.mean(np.abs(r_v)))
        rmse_v = float(np.sqrt(np.mean(r_v * r_v)))
        mean_r = float(np.mean(r_v))
        under_pct = float(np.mean(r_v < 0.0) * 100.0)
        over_pct = float(np.mean(r_v > 0.0) * 100.0)
        is_winner = best_variant_name is not None and name == best_variant_name
        display_name = f"[WINNER] {name}" if is_winner else name

        summary_rows.append({
            "variant": display_name,
            "n_valid": int(len(r_v)),
            "mean_residual": round(mean_r, 6),
            "mae": round(mae_v, 4),
            "rmse": round(rmse_v, 4),
            "under_predict_pct": round(under_pct, 2),
            "over_predict_pct": round(over_pct, 2),
        })

        a_s, p_s = _subsample_scatter_pair(a_v, p_v, max_scatter_points=cap_pts, rng=rng)
        x_plot = a_s + rng.uniform(-jitter_half, jitter_half, size=len(a_s)) if jitter_half > 0.0 else a_s
        base_color = panel_colors[idx % len(panel_colors)]

        ax.scatter(x_plot, p_s - a_s, alpha=0.55, s=24, color=base_color)
        ax.axhline(0.0, color="black", linestyle="--")
        ax.set_title(f"{display_name}: Residuals vs Actual")
        ax.set_xlabel("Actual Target")
        ax.set_ylabel("Residual: Predicted - Actual")
        _apply_clean_residual_axes_style(ax)

    fig.suptitle("Residuals vs Actual Target (below 0 = under-predicting)", fontsize=13)
    fig.tight_layout()
    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=140)
    plt.show()
    plt.close(fig)
    del fig
    gc.collect()
    return pd.DataFrame(summary_rows)


def infer_feature_group_name(
    feature_name: Any,
    feature_groups: Optional[Mapping[str, Sequence[str]]] = None,
) -> str:
    """Map a feature column name to its Numerai / engineered feature group."""
    col = str(feature_name).strip()
    if feature_groups:
        for grp_name, cols in feature_groups.items():
            if col in cols:
                return str(grp_name)
    low = col.lower()
    if low.startswith("pca_comp_"):
        return "pca"
    if low.startswith("fourier_"):
        return "fourier"
    if "_ticker_" in low:
        return "ticker_ts"
    if "_era_roll" in low or "_era_diff" in low:
        return "era_ts"
    if low.startswith("row_"):
        return "era_dispersion"
    if low.endswith("_country_ranknorm"):
        return "signals_ranknorm"
    if low.endswith("_factor"):
        return "signals_factor"
    parts = [p for p in low.split("_") if p]
    if len(parts) >= 2 and parts[0] == "feature":
        token = "".join(ch for ch in parts[1] if not ch.isdigit())
        return token or parts[1]
    return parts[0] if parts else "other"


def build_feature_importance_share_and_group_summary(
    importance_df: pd.DataFrame,
    *,
    feature_col: str = "feature",
    importance_col: str = "gain_importance",
    split_col: Optional[str] = None,
    feature_groups: Optional[Mapping[str, Sequence[str]]] = None,
    top_n: int = 20,
) -> Dict[str, Any]:
    """Compute % share of total importance per feature, Pareto concentration curve, and group distribution table."""
    if importance_df is None or importance_df.empty or feature_col not in importance_df.columns or importance_col not in importance_df.columns:
        return {
            "n_total_features": 0,
            "n_nonzero_features": 0,
            "total_importance": 0.0,
            "pct_features_for_50pct": float(np.nan),
            "pct_features_for_80pct": float(np.nan),
            "lorenz_pct_features": np.empty(0, dtype=np.float64),
            "lorenz_cum_importance_pct": np.empty(0, dtype=np.float64),
            "top_share_df": pd.DataFrame(),
            "group_summary_df": pd.DataFrame(),
        }

    work = pd.DataFrame({
        "feature": importance_df[feature_col].astype(str).tolist(),
        "abs_importance": np.abs(pd.to_numeric(importance_df[importance_col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)),
    })
    has_split = bool(split_col and split_col in importance_df.columns)
    if has_split and split_col is not None:
        work["split_importance"] = np.abs(
            pd.to_numeric(importance_df[split_col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        )

    work = work.sort_values("abs_importance", ascending=False, kind="stable").reset_index(drop=True)
    n_total = int(len(work))
    imp_arr = work["abs_importance"].to_numpy(dtype=np.float64)
    total_imp = float(imp_arr.sum())
    n_nonzero = int(np.sum(imp_arr > 1e-15))

    if total_imp > 1e-15:
        share_pct = (imp_arr / total_imp) * 100.0
    else:
        share_pct = np.zeros(n_total, dtype=np.float64)
    cum_pct = np.cumsum(share_pct)
    feat_pct = (np.arange(1, n_total + 1, dtype=np.float64) / float(max(1, n_total))) * 100.0

    work["importance_share_pct"] = np.round(share_pct, 3)
    work["cum_importance_pct"] = np.round(cum_pct, 2)
    work["feature_group"] = [infer_feature_group_name(f, feature_groups=feature_groups) for f in work["feature"]]

    pct_for_50 = float(feat_pct[int(np.searchsorted(cum_pct, 50.0))]) if total_imp > 1e-15 else float(np.nan)
    pct_for_80 = float(feat_pct[int(np.searchsorted(cum_pct, 80.0))]) if total_imp > 1e-15 else float(np.nan)

    # Downsample concentration curve to at most 101 points (0%..100%) for compact storage
    curve_x = np.concatenate(([0.0], feat_pct))
    curve_y = np.concatenate(([0.0], cum_pct))
    if len(curve_x) > 101:
        pick_idx = np.unique(np.linspace(0, len(curve_x) - 1, num=101, dtype=np.int64))
        curve_x = curve_x[pick_idx]
        curve_y = curve_y[pick_idx]

    total_split = float(work["split_importance"].sum()) if has_split else 0.0
    grp_rows: List[Dict[str, Any]] = []
    for grp_name, gdf in work.groupby("feature_group", sort=True):
        g_cnt = int(len(gdf))
        g_feat_pct = (float(g_cnt) / float(max(1, n_total))) * 100.0
        g_imp_sum = float(gdf["abs_importance"].sum())
        g_imp_pct = (g_imp_sum / total_imp) * 100.0 if total_imp > 1e-15 else 0.0
        g_lift = (g_imp_pct / g_feat_pct) if g_feat_pct > 1e-12 else 0.0
        row_entry: Dict[str, Any] = {
            "feature_group": str(grp_name),
            "n_features": g_cnt,
            "feature_share_pct": round(g_feat_pct, 2),
            "importance_share_pct": round(g_imp_pct, 2),
            "importance_lift": round(g_lift, 2),
        }
        if has_split:
            g_split_sum = float(gdf["split_importance"].sum())
            g_split_pct = (g_split_sum / total_split) * 100.0 if total_split > 1e-15 else 0.0
            row_entry["split_share_pct"] = round(g_split_pct, 2)
        grp_rows.append(row_entry)

    group_summary_df = (
        pd.DataFrame(grp_rows)
        .sort_values(["importance_share_pct", "n_features"], ascending=[False, False], kind="stable")
        .reset_index(drop=True)
    )
    cap = max(1, int(top_n))
    return {
        "n_total_features": n_total,
        "n_nonzero_features": n_nonzero,
        "total_importance": total_imp,
        "pct_features_for_50pct": round(pct_for_50, 1) if np.isfinite(pct_for_50) else float(np.nan),
        "pct_features_for_80pct": round(pct_for_80, 1) if np.isfinite(pct_for_80) else float(np.nan),
        "lorenz_pct_features": curve_x,
        "lorenz_cum_importance_pct": curve_y,
        "top_share_df": work.head(cap).copy(),
        "group_summary_df": group_summary_df,
    }


def plot_interpretability_share_and_groups(
    share_summary: Mapping[str, Any],
    *,
    model_label: str = "Model",
    metric_label: str = "Importance",
    results_dir: Optional[Any] = None,
    timestamp: str = "",
    experiment_name: str = "",
    save_results: bool = False,
) -> None:
    """Plot 3D-ii (% of Features Cumulative Importance) and 3D-iii (Feature Group Distribution by Gain/Importance)."""
    if not share_summary or int(share_summary.get("n_total_features", 0)) == 0:
        return

    group_df = share_summary.get("group_summary_df")
    if isinstance(group_df, pd.DataFrame) and not group_df.empty:
        display_compact_dataframe(
            group_df.head(15),
            title=f"3D-iii. {model_label} Feature Group Distribution by {metric_label} (Lift = Importance % / Feature %):",
        )

    if plt is None:
        return

    curve_x = np.asarray(share_summary.get("lorenz_pct_features", np.empty(0)), dtype=np.float64)
    curve_y = np.asarray(share_summary.get("lorenz_cum_importance_pct", np.empty(0)), dtype=np.float64)
    pct_50 = float(share_summary.get("pct_features_for_50pct", np.nan))
    pct_80 = float(share_summary.get("pct_features_for_80pct", np.nan))
    n_tot = int(share_summary.get("n_total_features", 0))
    n_nz = int(share_summary.get("n_nonzero_features", 0))

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(16, 5.8))

    # Left: 3D-ii Cumulative % Importance vs % of Features
    if len(curve_x) >= 2:
        ax_l.plot(curve_x, curve_y, color="#2563eb", linewidth=2.4, label=f"Cumulative {metric_label} %")
        ax_l.fill_between(curve_x, 0.0, curve_y, color="#2563eb", alpha=0.12)
        ax_l.plot([0.0, 100.0], [0.0, 100.0], color="#94a3b8", linestyle="--", linewidth=1.2, label="Uniform (equal share)")
        if np.isfinite(pct_50):
            ax_l.axhline(50.0, color="#059669", linestyle=":", linewidth=1.1)
            ax_l.axvline(pct_50, color="#059669", linestyle=":", linewidth=1.1)
            ax_l.scatter([pct_50], [50.0], color="#059669", s=45, zorder=5, label=f"50% {metric_label} in top {pct_50:.1f}% features")
        if np.isfinite(pct_80):
            ax_l.axhline(80.0, color="#d97706", linestyle=":", linewidth=1.1)
            ax_l.axvline(pct_80, color="#d97706", linestyle=":", linewidth=1.1)
            ax_l.scatter([pct_80], [80.0], color="#d97706", s=45, zorder=5, label=f"80% {metric_label} in top {pct_80:.1f}% features")
    ax_l.set_xlim(0.0, 100.0)
    ax_l.set_ylim(0.0, 103.0)
    ax_l.set_xlabel("% of Features (Ranked by Importance)")
    ax_l.set_ylabel(f"Cumulative % of Total {metric_label}")
    ax_l.set_title(f"3D-ii. {model_label} Concentration ({n_nz}/{n_tot} Active Features)", fontsize=11, fontweight="bold")
    ax_l.legend(loc="lower right", frameon=False, fontsize=8.5)
    _apply_clean_residual_axes_style(ax_l)

    # Right: 3D-iii Feature Group Distribution (% Importance vs % Feature Count)
    if isinstance(group_df, pd.DataFrame) and not group_df.empty:
        top_g = group_df.head(12).sort_values("importance_share_pct", ascending=True, kind="stable")
        y_pos = np.arange(len(top_g), dtype=np.float64)
        bar_h = 0.36
        imp_vals = top_g["importance_share_pct"].to_numpy(dtype=np.float64)
        cnt_vals = top_g["feature_share_pct"].to_numpy(dtype=np.float64)
        lifts = top_g["importance_lift"].to_numpy(dtype=np.float64)
        labels = top_g["feature_group"].astype(str).tolist()

        ax_r.barh(y_pos + bar_h / 2.0, imp_vals, height=bar_h, color="#10b981", alpha=0.88, label=f"% of Total {metric_label}")
        ax_r.barh(y_pos - bar_h / 2.0, cnt_vals, height=bar_h, color="#94a3b8", alpha=0.65, label="% of Features")
        max_x = max(float(np.max(imp_vals)) if len(imp_vals) else 10.0, float(np.max(cnt_vals)) if len(cnt_vals) else 10.0, 10.0)
        for yi, iv, lf in zip(y_pos, imp_vals, lifts):
            ax_r.text(iv + max_x * 0.015, yi + bar_h / 2.0, f"{iv:.1f}% ({lf:.2f}x)", va="center", fontsize=8.2, color="#0f172a")
        ax_r.set_xlim(0.0, max_x * 1.24)
        ax_r.set_yticks(y_pos)
        ax_r.set_yticklabels(labels)
    ax_r.set_xlabel("Share (%)")
    ax_r.set_title(f"3D-iii. {model_label} Feature Group Share vs. Feature Count", fontsize=11, fontweight="bold")
    ax_r.legend(loc="lower right", frameon=False, fontsize=8.5)
    _apply_clean_residual_axes_style(ax_r)

    fig.tight_layout()
    if save_results and results_dir is not None:
        out_dir = Path(results_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        slug = model_label.lower().replace(" ", "_").replace("-", "_")
        fig.savefig(out_dir / f"{timestamp}_{experiment_name}_{slug}_importance_share_and_groups.png", dpi=140)
    plt.show()
    plt.close(fig)
    del curve_x, curve_y, fig
    gc.collect()


def strip_validation_predictions(results_by_variant: Mapping[str, Dict[str, Any]]) -> int:
    """Remove large `validation_preds` arrays from variant result dicts and reclaim memory."""
    removed = 0
    for entry in results_by_variant.values():
        if isinstance(entry, dict) and entry.pop("validation_preds", None) is not None:
            removed += 1
    gc.collect()
    return removed


def build_afml_diagnostics_df(
    results_by_variant: Mapping[str, Mapping[str, Any]],
    *,
    cv_trial_stats_by_baseline: Optional[Mapping[str, Mapping[str, Any]]] = None,
    random_state: int = 42,
) -> pd.DataFrame:
    """Build AFML backtest diagnostics strictly from per-era CORRs, precomputed FNC scalars, and lightweight CV trial stats.

    Avoids requiring `X_validation`, `y_validation`, `validation_eras`, raw `validation_preds`, or full CV DataFrames.
    """
    trial_stats_map = cv_trial_stats_by_baseline or {}
    rows: List[Dict[str, Any]] = []
    for variant_name, res_entry in results_by_variant.items():
        base_key = str(variant_name).split(" [")[0]
        stats_ref = trial_stats_map.get(base_key, {})
        raw_trial_srs = stats_ref.get("trial_srs")
        v_trial_srs = (
            raw_trial_srs
            if (raw_trial_srs is not None and len(raw_trial_srs) > 0)
            else [res_entry["validation_sharpe"]]
        )
        v_trials_mat = stats_ref.get("trials_era_corrs_df")
        row = summarize_afml_backtest_diagnostics(
            res_entry["validation_era_corrs"],
            trial_srs=v_trial_srs,
            trials_matrix=v_trials_mat,
            label=str(variant_name),
            random_state=random_state,
        )
        row_dict = dict(row)
        if "corr_gap" in res_entry:
            gap_val = float(res_entry["corr_gap"])
            row_dict["corr_gap"] = round(gap_val, 4) if np.isfinite(gap_val) else float(np.nan)
        if "total_return_pct" in res_entry:
            risk_adj = compute_afml_risk_adjusted_return(
                float(res_entry["total_return_pct"]),
                hhi_pos=float(row_dict.get("hhi_pos", 0.0)),
                hhi_neg=float(row_dict.get("hhi_neg", 0.0)),
                strategy_fail_prob=float(row_dict.get("strategy_fail_prob", 0.0)),
                tuw_max_years=float(row_dict.get("tuw_max_years", 0.0)),
                lo_adjusted_sharpe=row_dict.get("lo_adjusted_sharpe"),
                numerai_sharpe=row_dict.get("numerai_sharpe"),
                dsr=row_dict.get("dsr"),
                pbo_cscv=row_dict.get("pbo_cscv"),
                corr_gap=row_dict.get("corr_gap"),
            )
            row_dict["total_return_pct"] = round(float(res_entry["total_return_pct"]), 2)
            row_dict.update(risk_adj)
        if "validation_fnc" in res_entry:
            fnc_val = float(res_entry["validation_fnc"])
            row_dict["fnc_mean"] = round(fnc_val, 4) if np.isfinite(fnc_val) else float(np.nan)
        if "validation_fnc_sharpe" in res_entry:
            fnc_sr = float(res_entry["validation_fnc_sharpe"])
            row_dict["fnc_sharpe"] = round(fnc_sr, 4) if np.isfinite(fnc_sr) else float(np.nan)
        rows.append(row_dict)
    return pd.DataFrame(rows)


def _estimate_continuous_mode(values: np.ndarray) -> float:
    """Estimate the modal value of a 1D continuous sample via histogram peak bin center."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return float(np.nan)
    if len(arr) <= 2 or float(np.max(arr) - np.min(arr)) <= 1e-12:
        return float(np.median(arr))
    n_bins = min(20, max(4, int(np.ceil(np.sqrt(len(arr))))))
    counts, edges = np.histogram(arr, bins=n_bins)
    peak_idx = int(np.argmax(counts))
    return float(0.5 * (edges[peak_idx] + edges[peak_idx + 1]))


def build_candidate_timing_summary(
    timing_records_by_model: Mapping[str, pd.DataFrame],
    *,
    max_candidate_seconds: Optional[float] = None,
) -> pd.DataFrame:
    """Summarize per-candidate CV fit & score timings (mean, median, mode, quartiles, P90/P95, failures, suggested cap)."""
    rows: List[Dict[str, Any]] = []
    for model_name, t_df in timing_records_by_model.items():
        if not isinstance(t_df, pd.DataFrame) or t_df.empty:
            continue
        fit_s = (
            pd.to_numeric(t_df["mean_fit_time"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
            if "mean_fit_time" in t_df.columns
            else np.zeros(len(t_df), dtype=np.float64)
        )
        score_s = (
            pd.to_numeric(t_df["mean_score_time"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
            if "mean_score_time" in t_df.columns
            else np.zeros(len(t_df), dtype=np.float64)
        )
        if "total_time_s" in t_df.columns:
            raw_tot = pd.to_numeric(t_df["total_time_s"], errors="coerce").to_numpy(dtype=np.float64)
            total_s = np.where(np.isfinite(raw_tot), raw_tot, fit_s + score_s)
        else:
            total_s = fit_s + score_s
        valid_tot = total_s[np.isfinite(total_s) & (total_s >= 0.0)]
        n_cand = int(len(t_df))
        if "mean_test_score" in t_df.columns:
            scores = pd.to_numeric(t_df["mean_test_score"], errors="coerce").to_numpy(dtype=np.float64)
            n_failed = int(np.sum((~np.isfinite(scores)) | (scores <= -0.9999)))
        else:
            n_failed = 0
        fail_pct = (100.0 * float(n_failed) / float(max(1, n_cand)))

        if len(valid_tot) == 0:
            continue
        q25 = float(np.percentile(valid_tot, 25))
        med = float(np.median(valid_tot))
        q75 = float(np.percentile(valid_tot, 75))
        p90 = float(np.percentile(valid_tot, 90))
        p95 = float(np.percentile(valid_tot, 95))
        iqr = float(q75 - q25)
        mean_v = float(np.mean(valid_tot))
        std_v = float(np.std(valid_tot, ddof=1)) if len(valid_tot) >= 2 else 0.0
        mode_v = _estimate_continuous_mode(valid_tot)
        suggested_cap = float(max(60.0, np.ceil(max(q75 + 3.0 * iqr, 2.0 * p95))))

        row_dict: Dict[str, Any] = {
            "model": str(model_name),
            "n_candidates": n_cand,
            "n_failed": n_failed,
            "fail_rate_pct": round(fail_pct, 1),
            "min_s": round(float(np.min(valid_tot)), 2),
            "q25_s": round(q25, 2),
            "median_s": round(med, 2),
            "mean_s": round(mean_v, 2),
            "mode_s": round(mode_v, 2),
            "q75_s": round(q75, 2),
            "iqr_s": round(iqr, 2),
            "p90_s": round(p90, 2),
            "p95_s": round(p95, 2),
            "max_s": round(float(np.max(valid_tot)), 2),
            "std_s": round(std_v, 2),
            "median_fit_s": round(float(np.median(fit_s)), 2),
            "median_score_s": round(float(np.median(score_s)), 2),
            "total_search_min": round(float(np.sum(valid_tot)) / 60.0, 2),
            "suggested_timeout_s": int(suggested_cap),
        }
        if max_candidate_seconds is not None and float(max_candidate_seconds) > 0.0:
            row_dict["configured_timeout_s"] = int(round(float(max_candidate_seconds)))
        rows.append(row_dict)
    return pd.DataFrame(rows)


def plot_candidate_timing_analysis(
    cv_analysis_artifacts: Mapping[str, Any],
    *,
    max_candidate_seconds: Optional[float] = None,
    results_dir: Optional[Any] = None,
    timestamp: str = "",
    experiment_name: str = "",
    save_results: bool = False,
) -> pd.DataFrame:
    """Display 5B Candidate Scoring & Fit Timing summary table (mean/median/mode/quartiles/P95) and 3-panel compute chart."""
    timing_records = cv_analysis_artifacts.get("timing_records", {}) if isinstance(cv_analysis_artifacts, Mapping) else {}
    if not timing_records:
        # Graceful fallback: build timing records from `top_candidates` if `timing_records` was not populated
        top_cands = cv_analysis_artifacts.get("top_candidates", {}) if isinstance(cv_analysis_artifacts, Mapping) else {}
        timing_records = {
            k: v
            for k, v in top_cands.items()
            if isinstance(v, pd.DataFrame) and ("mean_fit_time" in v.columns or "mean_score_time" in v.columns)
        }
    summary_df = build_candidate_timing_summary(
        timing_records,
        max_candidate_seconds=max_candidate_seconds,
    )
    if summary_df.empty:
        print("5B. Candidate Scoring Timing Analysis: no CV timing columns available.")
        return summary_df

    display_compact_dataframe(
        summary_df,
        title="5B. Candidate Scoring & Fit Timing Summary (seconds; Suggested Timeout = max(60s, Q3 + 3*IQR, 2*P95)):",
    )

    for model_name, t_df in timing_records.items():
        if not isinstance(t_df, pd.DataFrame) or t_df.empty:
            continue
        fit_s = (
            pd.to_numeric(t_df["mean_fit_time"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
            if "mean_fit_time" in t_df.columns
            else np.zeros(len(t_df), dtype=np.float64)
        )
        score_s = (
            pd.to_numeric(t_df["mean_score_time"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
            if "mean_score_time" in t_df.columns
            else np.zeros(len(t_df), dtype=np.float64)
        )
        if "total_time_s" in t_df.columns:
            raw_tot = pd.to_numeric(t_df["total_time_s"], errors="coerce").to_numpy(dtype=np.float64)
            total_s = np.where(np.isfinite(raw_tot), raw_tot, fit_s + score_s)
        else:
            total_s = fit_s + score_s
        if "candidate_id" in t_df.columns:
            raw_cids = pd.to_numeric(t_df["candidate_id"], errors="coerce").to_numpy(dtype=np.float64)
            cand_ids = np.where(np.isfinite(raw_cids), raw_cids, np.arange(len(t_df), dtype=np.float64)).astype(np.int64)
        else:
            cand_ids = np.arange(len(t_df), dtype=np.int64)
        order = np.argsort(cand_ids, kind="stable")
        cand_ids = cand_ids[order]
        fit_s = fit_s[order]
        score_s = score_s[order]
        total_s = total_s[order]
        scores = (
            pd.to_numeric(t_df["mean_test_score"], errors="coerce").to_numpy(dtype=np.float64)[order]
            if "mean_test_score" in t_df.columns
            else np.full(len(t_df), np.nan, dtype=np.float64)
        )
        failed_mask = (~np.isfinite(scores)) | (scores <= -0.9999)

        med_v = float(np.median(total_s))
        mean_v = float(np.mean(total_s))
        mode_v = _estimate_continuous_mode(total_s)
        q75_v = float(np.percentile(total_s, 75))
        p95_v = float(np.percentile(total_s, 95))

        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 4.8))

        # 5B-i: Distribution Histogram with Mean, Median, Mode, Q3, P95
        n_bins = min(20, max(4, int(np.ceil(np.sqrt(len(total_s))))))
        ax1.hist(total_s, bins=n_bins, color="#3b82f6", alpha=0.68, edgecolor="#ffffff")
        ax1.axvline(med_v, color="#059669", linestyle="-", linewidth=2.0, label=f"Median: {med_v:.1f}s")
        ax1.axvline(mean_v, color="#1d4ed8", linestyle="--", linewidth=1.8, label=f"Mean: {mean_v:.1f}s")
        if np.isfinite(mode_v):
            ax1.axvline(mode_v, color="#7c3aed", linestyle=":", linewidth=1.8, label=f"Mode: {mode_v:.1f}s")
        ax1.axvline(q75_v, color="#d97706", linestyle="-.", linewidth=1.8, label=f"Q3 (75%): {q75_v:.1f}s")
        ax1.axvline(p95_v, color="#dc2626", linestyle="--", linewidth=1.5, label=f"P95: {p95_v:.1f}s")
        if (
            max_candidate_seconds is not None
            and float(max_candidate_seconds) > 0.0
            and float(max_candidate_seconds) <= max(float(np.max(total_s)) * 1.5, 1.0)
        ):
            ax1.axvline(float(max_candidate_seconds), color="#991b1b", linestyle="-", linewidth=2.0, label=f"Cap: {float(max_candidate_seconds):.0f}s")
        ax1.set_xlabel("Candidate Total Time (Fit + Score, s)")
        ax1.set_ylabel("Candidates")
        ax1.set_title(f"5B-i. {model_name} Time Distribution", fontsize=10.5, fontweight="bold")
        ax1.legend(loc="upper right", frameon=False, fontsize=8.0)
        _apply_clean_residual_axes_style(ax1)

        # 5B-ii: Per-Candidate Fit vs Score Timeline
        x_pos = np.arange(len(cand_ids), dtype=np.float64)
        ax2.bar(x_pos, fit_s, color="#2563eb", alpha=0.82, label="Fit Time (s)")
        ax2.bar(x_pos, score_s, bottom=fit_s, color="#10b981", alpha=0.82, label="Score Time (s)")
        if np.any(failed_mask):
            ax2.scatter(
                x_pos[failed_mask],
                total_s[failed_mask],
                color="#dc2626",
                marker="x",
                s=55,
                zorder=5,
                label="Failed / Timed-out",
            )
        ax2.axhline(q75_v, color="#d97706", linestyle="-.", linewidth=1.3, label=f"Q3 ({q75_v:.1f}s)")
        ax2.set_xlabel("Candidate Trial Order")
        ax2.set_ylabel("Elapsed Seconds (s)")
        ax2.set_title(f"5B-ii. {model_name} Fit vs. Score Timeline", fontsize=10.5, fontweight="bold")
        ax2.legend(loc="upper right", frameon=False, fontsize=8.0)
        _apply_clean_residual_axes_style(ax2)

        # 5B-iii: Compute Time vs CV Score
        ok_mask = (~failed_mask) & np.isfinite(scores)
        if np.any(ok_mask):
            ax3.scatter(total_s[ok_mask], scores[ok_mask], color="#059669", alpha=0.8, s=42, label="Valid Candidates")
        if np.any(failed_mask):
            fail_y = np.where(np.isfinite(scores[failed_mask]), scores[failed_mask], -1.0)
            ax3.scatter(total_s[failed_mask], fail_y, color="#dc2626", marker="x", s=55, label="Failed / Penalized")
        ax3.axvline(q75_v, color="#d97706", linestyle="-.", linewidth=1.3, label=f"Q3 ({q75_v:.1f}s)")
        ax3.set_xlabel("Candidate Total Time (s)")
        ax3.set_ylabel("CV Mean Test Score")
        ax3.set_title(f"5B-iii. {model_name} Compute vs. CV Score", fontsize=10.5, fontweight="bold")
        ax3.legend(loc="best", frameon=False, fontsize=8.0)
        _apply_clean_residual_axes_style(ax3)

        fig.tight_layout()
        if save_results and results_dir is not None:
            out_dir = Path(results_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            slug = str(model_name).lower().replace(" ", "_").replace("-", "_").replace("(", "").replace(")", "")
            fig.savefig(out_dir / f"{timestamp}_{experiment_name}_{slug}_candidate_timing_analysis.png", dpi=140)
        plt.show()
        plt.close(fig)
        del fit_s, score_s, total_s, cand_ids, scores, failed_mask, fig
        gc.collect()

    return summary_df


def compute_variant_mmc_and_scenarios(
    variant_name: str,
    *,
    results_by_variant: Mapping[str, Mapping[str, Any]],
    val_mmc_df: pd.DataFrame,
    contrib_info: Mapping[str, Any],
    era_col: str,
    target_col: str,
    val_era_dates: Optional[pd.Series],
    random_state: int,
    neutral_churn: Optional[Union[float, pd.Series]] = None,
    headline_basis: StakingBasis = DEFAULT_HEADLINE_STAKING_BASIS,
) -> Tuple[str, Optional[pd.Series], LiveStakingScenarioBundle]:
    """Compute per-era MMC/BMC contribution and dual-scenario live staking results for one variant on `headline_basis`."""
    staking_is_proxy = bool(contrib_info["mmc_is_proxy"])
    v_entry = results_by_variant[variant_name]
    v_era_corrs = v_entry["validation_era_corrs"]
    v_era_fnc = v_entry.get("fnc_era_corrs")
    v_preds = v_entry.get("validation_preds")
    if v_preds is not None:
        v_era_contrib = compute_per_era_mmc(
            val_mmc_df,
            v_preds,
            meta_model_path=contrib_info["meta_model_path"],
            benchmark_path=contrib_info["benchmark_path"],
            is_benchmark_proxy=staking_is_proxy,
            era_col=era_col,
            target_col=target_col,
        )
    else:
        v_era_contrib = None
    v_scenarios = simulate_live_staking_scenarios(
        v_era_corrs,
        per_era_mmc=v_era_contrib,
        per_era_fnc=v_era_fnc if bool(getattr(headline_basis, "use_fnc_as_ncorr", False)) else None,
        mmc_is_proxy=staking_is_proxy,
        neutral_churn=neutral_churn,
        total_capital=DEFAULT_START_CAPITAL_GBP,
        settlement_rounds=int(headline_basis.settlement_rounds),
        weekly_concurrent_rounds=float(headline_basis.concurrent_rounds),
        conservative_payout_factor=float(headline_basis.payout_factor),
        live_payout_factor=float(headline_basis.payout_factor),
        bmc_proxy_haircut=float(headline_basis.mmc_haircut),
        payout_rule=str(headline_basis.payout_rule),
        n_sims=500,
        block_size=12,
        random_state=random_state,
        title=variant_name,
        era_dates=val_era_dates,
    )
    return variant_name, v_era_contrib, v_scenarios


# ---------------------------------------------------------------------------
# Distinct Overlay Palette & v2 Analysis Diagnostic Helpers
# ---------------------------------------------------------------------------

DISTINCT_MODEL_PALETTE: Tuple[str, ...] = (
    "#059669",  # emerald
    "#d97706",  # amber
    "#7c3aed",  # violet
    "#dc2626",  # crimson
    "#0891b2",  # cyan
    "#db2777",  # magenta
    "#65a30d",  # lime
    "#ea580c",  # orange
    "#4f46e5",  # indigo
    "#0d9488",  # teal
    "#b45309",  # ochre
    "#334155",  # slate
)


def get_distinct_model_colors(
    model_names: Sequence[Any],
    *,
    winner_name: Optional[Any] = None,
) -> Dict[Any, str]:
    """Assign a high-contrast, colorblind-safe color to each model/variant (reserving `#1d4ed8` for winner)."""
    colors: Dict[Any, str] = {}
    idx = 0
    for name in model_names:
        if winner_name is not None and str(name) == str(winner_name):
            colors[name] = "#1d4ed8"
        else:
            colors[name] = DISTINCT_MODEL_PALETTE[idx % len(DISTINCT_MODEL_PALETTE)]
            idx += 1
    return colors


def get_distinct_model_styles(
    model_names: Sequence[Any],
    *,
    winner_name: Optional[Any] = None,
) -> Dict[Any, str]:
    """Assign distinct line styles when >6 models are overlaid so curves remain separable in print/grayscale."""
    cycle = ("-", "--", "-.", ":")
    styles: Dict[Any, str] = {}
    idx = 0
    for name in model_names:
        if winner_name is not None and str(name) == str(winner_name):
            styles[name] = "-"
        else:
            styles[name] = cycle[(idx // len(DISTINCT_MODEL_PALETTE)) % len(cycle)] if len(model_names) <= 6 else cycle[idx % len(cycle)]
            idx += 1
    return styles


def compute_pinball_loss(
    y_true: Any,
    y_pred: Any,
    quantiles: Tuple[float, ...] = (0.1, 0.5, 0.9),
) -> Dict[str, float]:
    """Compute asymmetric pinball (quantile) loss across `quantiles` on finite aligned pairs."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    mask = np.isfinite(yt) & np.isfinite(yp)
    if not np.any(mask):
        return {f"pinball_q{int(round(q * 100)):02d}": float("nan") for q in quantiles}
    err = yt[mask] - yp[mask]
    out: Dict[str, float] = {}
    for q in quantiles:
        qf = float(q)
        loss = np.maximum(qf * err, (qf - 1.0) * err)
        out[f"pinball_q{int(round(qf * 100)):02d}"] = float(np.mean(loss))
    return out


def compute_diebold_mariano_against_baseline(
    era_corrs_by_variant: Mapping[str, pd.Series],
    baseline_name: str,
) -> pd.DataFrame:
    """Compute paired era-level Diebold-Mariano z-stat and two-sided p-value of each model vs. `baseline_name`."""

    if baseline_name not in era_corrs_by_variant:
        return pd.DataFrame(columns=["variant", "baseline", "n_eras", "mean_diff", "dm_stat", "p_value"])
    base_s = pd.Series(era_corrs_by_variant[baseline_name], dtype=np.float64).dropna()
    rows: List[Dict[str, Any]] = []
    for name, s in era_corrs_by_variant.items():
        if name == baseline_name:
            continue
        cand_s = pd.Series(s, dtype=np.float64).dropna()
        joined = pd.concat([cand_s.rename("cand"), base_s.rename("base")], axis=1).dropna()
        n = int(len(joined))
        if n < 3:
            rows.append({"variant": name, "baseline": baseline_name, "n_eras": n, "mean_diff": float("nan"), "dm_stat": float("nan"), "p_value": float("nan")})
            continue
        diff = (joined["cand"] - joined["base"]).to_numpy(dtype=np.float64)
        mean_d = float(np.mean(diff))
        std_d = float(np.std(diff, ddof=1))
        se = std_d / np.sqrt(float(n))
        dm_stat = mean_d / se if se > 1e-12 else 0.0
        p_val = float(2.0 * norm.sf(abs(dm_stat)))
        rows.append({
            "variant": name,
            "baseline": baseline_name,
            "n_eras": n,
            "mean_diff": mean_d,
            "dm_stat": dm_stat,
            "p_value": p_val,
        })
    return pd.DataFrame(rows)


def compute_residual_acf_ljungbox(
    era_residuals: pd.Series,
    max_lag: int = 6,
) -> Dict[str, Any]:
    """Compute lag-1..max_lag residual autocorrelation and Ljung-Box p-value on era-mean residuals."""

    s = pd.Series(era_residuals, dtype=np.float64).dropna()
    eff_lag = min(max(1, int(max_lag)), max(1, len(s) // 3))
    if len(s) < 6:
        return {"n_eras": int(len(s)), "lag1_acf": float("nan"), "ljungbox_pvalue": float("nan")}
    lag1 = float(s.autocorr(lag=1)) if len(s) > 2 else float("nan")
    lb_df = acorr_ljungbox(s.to_numpy(dtype=np.float64), lags=[eff_lag], return_df=True)
    pval = float(lb_df["lb_pvalue"].to_numpy()[0])
    return {"n_eras": int(len(s)), "lag1_acf": lag1, "ljungbox_pvalue": pval}


def estimate_chunk_memory_floor_gb(
    n_rows: int,
    n_features: int,
    input_dtype_bytes: int = 1,
    work_dtype_bytes: int = 4,
    copy_multiplier: float = 2.0,
    overhead_gb: float = 1.5,
) -> Dict[str, float]:
    """Estimate resident and transient peak RAM (GB) for a chunked tabular predict step."""
    bytes_per_gib = float(1024 ** 3)
    resident_gb = (float(n_rows) * float(n_features) * float(input_dtype_bytes)) / bytes_per_gib
    upcast_gb = (float(n_rows) * float(n_features) * float(work_dtype_bytes)) / bytes_per_gib
    projected_peak_gb = resident_gb + (upcast_gb * float(copy_multiplier)) + float(overhead_gb)
    return {
        "resident_gb": round(resident_gb, 3),
        "upcast_gb": round(upcast_gb, 3),
        "projected_peak_gb": round(projected_peak_gb, 3),
    }


EXTREME_UNIT_TEST_BOUND_NAMES = frozenset(
    {
        "Oracle Ceiling [Upper Bound]",
        "Anti-Oracle [Lower Bound]",
    }
)


def is_extreme_unit_test_bound(variant_name: Any, entry: Optional[Mapping[str, Any]] = None) -> bool:
    """Return True if a variant is a +/-0.9992 unit-test bound that should be excluded from P&L/CORR plots."""
    if str(variant_name) in EXTREME_UNIT_TEST_BOUND_NAMES:
        return True
    if isinstance(entry, Mapping):
        params = entry.get("estimator_params")
        if isinstance(params, Mapping) and bool(params.get("extreme_unit_test", False)):
            return True
    return False


def enrich_comparison_with_staking_basis(
    comparison_df: pd.DataFrame,
    model_results: Mapping[str, Mapping[str, Any]],
    *,
    best_variant_name: str,
    mmc_by_variant: Optional[Mapping[str, Optional[pd.Series]]] = None,
    neutral_churn_by_variant: Optional[Mapping[str, Optional[pd.Series]]] = None,
    fnc_by_variant: Optional[Mapping[str, Optional[pd.Series]]] = None,
    staking_is_proxy: bool = True,
    val_era_dates: Optional[Union[pd.Series, Mapping[Any, Any]]] = None,
    y_validation: Optional[Union[pd.Series, np.ndarray]] = None,
    validation_eras: Optional[Union[pd.Series, np.ndarray]] = None,
    ref_signal: Optional[Union[pd.Series, np.ndarray]] = None,
    headline_basis: StakingBasis = DEFAULT_HEADLINE_STAKING_BASIS,
    v3_contract_basis: StakingBasis = STAKING_BASIS_V3_CONTRACT,
    total_capital: float = DEFAULT_START_CAPITAL_GBP,
    n_perm: int = 50,
    random_state: int = 42,
    verbose: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, Any]], Optional[Dict[str, Any]], Dict[str, Any]]:
    """Recompute every variant's £ metrics on one `StakingBasis`, add V3 Contract/Score-Only/Cash metrics, null, and CV-vs-holdout check."""
    out = comparison_df.copy()
    stake_pnl_by_variant: Dict[str, Dict[str, Any]] = {}
    mmc_map = mmc_by_variant or {}
    churn_map = neutral_churn_by_variant or {}
    fnc_map = fnc_by_variant or {}

    null_summary: Optional[Dict[str, Any]] = None
    if (
        y_validation is not None
        and validation_eras is not None
        and best_variant_name in model_results
        and "validation_preds" in model_results[best_variant_name]
        and model_results[best_variant_name]["validation_preds"] is not None
        and int(n_perm) > 0
    ):
        null_summary = compute_staking_null(
            model_results[best_variant_name]["validation_preds"],
            y_validation,
            validation_eras,
            basis=headline_basis,
            total_capital=total_capital,
            era_dates=val_era_dates,
            ref_signal=ref_signal,
            mmc_is_proxy=staking_is_proxy,
            n_perm=int(n_perm),
            random_state=int(random_state),
        )

    for idx in out.index:
        v_name = str(out.loc[idx, "variant"])
        if v_name not in model_results or "validation_era_corrs" not in model_results[v_name]:
            continue
        v_entry = model_results[v_name]
        era_corrs = v_entry["validation_era_corrs"]
        v_mmc = mmc_map.get(v_name)
        v_churn = churn_map.get(v_name)
        v_fnc = fnc_map.get(v_name)
        if v_fnc is None and isinstance(v_entry.get("fnc_era_corrs"), pd.Series) and len(v_entry["fnc_era_corrs"]) > 0:
            v_fnc = v_entry["fnc_era_corrs"]
        n_e = max(1, len(pd.Series(era_corrs).dropna()))

        head_pnl = simulate_variant_pnl(
            era_corrs,
            basis=headline_basis,
            per_era_mmc=v_mmc,
            per_era_fnc=v_fnc,
            mmc_is_proxy=staking_is_proxy,
            total_capital=total_capital,
            era_dates=val_era_dates,
            neutral_churn=v_churn,
        )
        v3_pnl = simulate_variant_pnl(
            era_corrs,
            basis=v3_contract_basis,
            per_era_mmc=v_mmc,
            per_era_fnc=v_fnc,
            mmc_is_proxy=staking_is_proxy,
            total_capital=total_capital,
            era_dates=val_era_dates,
            neutral_churn=v_churn,
        )
        tb_pnl = simulate_variant_pnl(
            era_corrs,
            basis=STAKING_BASIS_TEXTBOOK,
            per_era_mmc=v_mmc,
            mmc_is_proxy=staking_is_proxy,
            total_capital=total_capital,
            era_dates=val_era_dates,
        )
        pre_pnl = simulate_variant_pnl(
            era_corrs,
            basis=STAKING_BASIS_PRE_1393,
            per_era_mmc=v_mmc,
            mmc_is_proxy=staking_is_proxy,
            total_capital=total_capital,
            era_dates=val_era_dates,
        )
        score_pnl = simulate_variant_pnl(
            era_corrs,
            basis=STAKING_BASIS_SCORE_ONLY,
            per_era_mmc=None,
            per_era_fnc=v_fnc,
            mmc_is_proxy=False,
            total_capital=total_capital,
            era_dates=val_era_dates,
            neutral_churn=v_churn,
        )
        stake_pnl_by_variant[v_name] = head_pnl

        out.loc[idx, "n_validation_eras"] = int(n_e)
        out.loc[idx, "validation_years"] = round(float(head_pnl.get("validation_years", n_e / 52.0)), 2)
        out.loc[idx, "start_capital"] = round(float(head_pnl["start_capital"]), 2)
        out.loc[idx, "end_capital"] = round(float(head_pnl["end_capital"]), 2)
        out.loc[idx, "total_profit"] = round(float(head_pnl["total_profit"]), 2)
        out.loc[idx, "total_return_pct"] = round(float(head_pnl["total_return_pct"]), 2)
        out.loc[idx, "cagr_pct"] = round(float(head_pnl["cagr_pct"]), 2)
        out.loc[idx, "risk_free_end_capital_gbp"] = round(float(head_pnl["risk_free_end_capital_gbp"]), 2)
        out.loc[idx, "excess_over_risk_free_gbp"] = round(float(head_pnl["excess_over_risk_free_gbp"]), 2)
        out.loc[idx, "wallet_sharpe_ann"] = round(float(head_pnl["wallet_sharpe_ann"]), 3)
        out.loc[idx, "wallet_sortino_ann"] = round(float(head_pnl["wallet_sortino_ann"]), 3)
        out.loc[idx, "calmar_ratio"] = round(float(head_pnl["calmar_ratio"]), 3)
        out.loc[idx, "win_rate_pct"] = round(float(head_pnl["win_rate_pct"]), 2)
        out.loc[idx, "profit_factor"] = round(float(head_pnl["profit_factor"]), 3)
        out.loc[idx, "cagr_sanity_flag"] = bool(head_pnl["cagr_sanity_flag"])
        out.loc[idx, "money_drawdown_pct"] = round(float(head_pnl["money_drawdown_pct"]), 2)
        out.loc[idx, "max_drawdown_gbp"] = round(float(head_pnl["max_drawdown_gbp"]), 2)
        out.loc[idx, "worst_round_gbp"] = round(float(head_pnl["worst_round_gbp"]), 2)
        out.loc[idx, "pnl_basis"] = str(head_pnl["pnl_basis"])
        out.loc[idx, "v3_contract_end_capital"] = round(float(v3_pnl["end_capital"]), 2)
        tb_end = float(tb_pnl["end_capital"])
        out.loc[idx, "textbook_end_capital"] = round(tb_end, 2)
        out.loc[idx, "textbook_per_era_mean_return_pct"] = round(
            -100.0 if tb_end <= 0.0 else ((tb_end / max(total_capital, 1e-9)) ** (1.0 / float(n_e)) - 1.0) * 100.0,
            4,
        )
        out.loc[idx, "pre_1393_end_capital"] = round(float(pre_pnl["end_capital"]), 2)
        out.loc[idx, "score_only_gbp"] = round(float(score_pnl["end_capital"]), 2)
        if null_summary is not None:
            exc_gbp, p_val = compute_excess_over_null(float(head_pnl["end_capital"]), null_summary)
            out.loc[idx, "excess_over_null_gbp"] = exc_gbp
            out.loc[idx, "p_null"] = p_val

    disagreement = detect_cv_holdout_disagreement(out, best_variant_name)
    if verbose:
        print(f"  [Staking Basis] Headline = {headline_basis.label}")
        print(f"  [Contract] {headline_basis.simulation_contract}")
        if null_summary is not None:
            mmc_tag = "incl. shuffled BMC/MMC" if null_summary.get("includes_mmc_variance") else "CORR-only null"
            print(
                f"  [Permutation Null | K={null_summary['n_perm']} | {mmc_tag}] "
                f"mean=£{null_summary['null_mean_end_capital']:,.2f} "
                f"(5–95%: £{null_summary['null_p05_end_capital']:,.2f}..£{null_summary['null_p95_end_capital']:,.2f})"
            )
        print(f"  {disagreement['summary']}")
    return out, stake_pnl_by_variant, null_summary, disagreement


def compute_walk_forward_yearly_performance(
    era_corrs: pd.Series,
    *,
    era_dates: Optional[Union[pd.Series, Mapping[Any, Any]]] = None,
    pnl_result: Optional[Mapping[str, Any]] = None,
    basis: StakingBasis = DEFAULT_HEADLINE_STAKING_BASIS,
    per_era_mmc: Optional[pd.Series] = None,
    mmc_is_proxy: bool = True,
    neutral_churn: Optional[Union[float, pd.Series]] = None,
    total_capital: float = 1000.0,
) -> pd.DataFrame:
    """Aggregate walk-forward per-era CORR and staking equity into calendar-year performance metrics."""
    clean_corrs = pd.Series(era_corrs, dtype=np.float64).dropna()
    if clean_corrs.empty:
        return pd.DataFrame()

    if pnl_result is None or pnl_result.get("equity_curve") is None:
        pnl_result = simulate_variant_pnl(
            clean_corrs,
            basis=basis,
            per_era_mmc=per_era_mmc,
            mmc_is_proxy=mmc_is_proxy,
            neutral_churn=neutral_churn,
            total_capital=total_capital,
            era_dates=era_dates,
        )

    eq_series = pd.Series(pnl_result["equity_curve"], dtype=np.float64).reindex(clean_corrs.index).ffill()
    if eq_series.isna().all():
        eq_series = pd.Series(float(total_capital), index=clean_corrs.index, dtype=np.float64)

    year_labels: List[Any] = []
    if era_dates is not None:
        date_map = era_dates.to_dict() if isinstance(era_dates, pd.Series) else dict(era_dates)
        parsed = pd.to_datetime([date_map.get(idx, pd.NaT) for idx in clean_corrs.index], errors="coerce")
        if not parsed.isna().all():
            year_labels = [int(dt.year) if pd.notna(dt) else "Unknown" for dt in parsed]

    if not year_labels:
        year_labels = [f"Yr {(i // 52) + 1}" for i in range(len(clean_corrs))]

    work_df = pd.DataFrame(
        {
            "year": year_labels,
            "corr": clean_corrs.to_numpy(dtype=np.float64),
            "equity": eq_series.to_numpy(dtype=np.float64),
        },
        index=clean_corrs.index,
    )

    rows: List[Dict[str, Any]] = []
    prev_end_eq = float(pnl_result.get("start_capital", total_capital))
    for yr, grp in work_df.groupby("year", sort=False):
        c_vals = grp["corr"].to_numpy(dtype=np.float64)
        e_vals = grp["equity"].to_numpy(dtype=np.float64)
        n_eras = int(len(c_vals))
        mean_c = float(np.mean(c_vals))
        std_c = float(np.std(c_vals, ddof=1)) if n_eras > 1 else 0.0
        sr = float(mean_c / std_c) if std_c > 1e-12 else 0.0
        pos_pct = float(np.mean(c_vals > 0.0) * 100.0)
        cum_c = float(np.sum(c_vals))

        end_eq = float(e_vals[-1])
        yr_ret_pct = ((end_eq / max(prev_end_eq, 1e-9)) - 1.0) * 100.0
        running_peak = np.maximum.accumulate(np.concatenate([[prev_end_eq], e_vals]))
        dd_arr = (np.concatenate([[prev_end_eq], e_vals]) / np.maximum(running_peak, 1e-9) - 1.0) * 100.0
        yr_max_dd_pct = float(np.min(dd_arr)) if len(dd_arr) else 0.0
        prev_end_eq = end_eq

        rows.append(
            {
                "year": yr,
                "n_eras": n_eras,
                "mean_corr": round(mean_c, 4),
                "corr_std": round(std_c, 4),
                "sharpe": round(sr, 3),
                "positive_era_pct": round(pos_pct, 1),
                "cum_corr": round(cum_c, 3),
                "year_return_pct": round(yr_ret_pct, 2),
                "year_max_drawdown_pct": round(yr_max_dd_pct, 2),
                "year_end_capital_gbp": round(end_eq, 2),
            }
        )
    return pd.DataFrame(rows)


def plot_walk_forward_yearly_performance(
    era_corrs: pd.Series,
    *,
    era_dates: Optional[Union[pd.Series, Mapping[Any, Any]]] = None,
    pnl_result: Optional[Mapping[str, Any]] = None,
    basis: StakingBasis = DEFAULT_HEADLINE_STAKING_BASIS,
    per_era_mmc: Optional[pd.Series] = None,
    mmc_is_proxy: bool = True,
    neutral_churn: Optional[Union[float, pd.Series]] = None,
    variant_name: str = "Walk-Forward Model",
    title: Optional[str] = None,
    total_capital: float = 1000.0,
    save_path: Optional[Any] = None,
) -> pd.DataFrame:
    """Plot a 4-panel walk-forward performance breakdown by year (Mean CORR, Sharpe, Annual Return vs DD, Positive Era %)."""

    yearly_df = compute_walk_forward_yearly_performance(
        era_corrs,
        era_dates=era_dates,
        pnl_result=pnl_result,
        basis=basis,
        per_era_mmc=per_era_mmc,
        mmc_is_proxy=mmc_is_proxy,
        neutral_churn=neutral_churn,
        total_capital=total_capital,
    )
    if yearly_df.empty:
        return yearly_df

    years_str = [str(y) for y in yearly_df["year"].tolist()]
    x_pos = np.arange(len(years_str), dtype=np.float64)

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 8.5), facecolor="white")
    fig.suptitle(
        title or f"Walk-Forward Performance by Year — {variant_name}",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: Mean CORR by Year
    ax = axes[0, 0]
    ax.set_facecolor("white")
    corr_vals = yearly_df["mean_corr"].to_numpy(dtype=np.float64)
    corr_colors = ["#059669" if v >= 0 else "#dc2626" for v in corr_vals]
    bars = ax.bar(x_pos, corr_vals, color=corr_colors, alpha=0.88, width=0.62, zorder=3)
    ax.axhline(0.0, color="#0f172a", linewidth=1.0, zorder=2)
    ax.axhline(float(np.mean(corr_vals)), color="#2563eb", linestyle="--", linewidth=1.2, label=f"Avg ({np.mean(corr_vals):+.4f})")
    for bar, val in zip(bars, corr_vals):
        va = "bottom" if val >= 0 else "top"
        offset = 0.0005 if val >= 0 else -0.0005
        ax.text(bar.get_x() + bar.get_width() / 2.0, val + offset, f"{val:+.4f}", ha="center", va=va, fontsize=8.0)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(years_str, fontsize=9.0)
    ax.set_ylabel("Mean Numerai CORR")
    ax.set_title("A. Mean Validation CORR by Year", fontsize=11.0, fontweight="bold")
    ax.grid(axis="y", color="#e2e8f0", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", fontsize=8.5, frameon=True, facecolor="white")

    # Panel B: Sharpe Ratio by Year
    ax = axes[0, 1]
    ax.set_facecolor("white")
    sr_vals = yearly_df["sharpe"].to_numpy(dtype=np.float64)
    sr_colors = ["#2563eb" if v >= 0 else "#e11d48" for v in sr_vals]
    bars = ax.bar(x_pos, sr_vals, color=sr_colors, alpha=0.88, width=0.62, zorder=3)
    ax.axhline(0.0, color="#0f172a", linewidth=1.0, zorder=2)
    for bar, val in zip(bars, sr_vals):
        va = "bottom" if val >= 0 else "top"
        offset = 0.04 if val >= 0 else -0.04
        ax.text(bar.get_x() + bar.get_width() / 2.0, val + offset, f"{val:+.2f}", ha="center", va=va, fontsize=8.0)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(years_str, fontsize=9.0)
    ax.set_ylabel("Numerai Sharpe Ratio")
    ax.set_title("B. Era Sharpe Ratio by Year", fontsize=11.0, fontweight="bold")
    ax.grid(axis="y", color="#e2e8f0", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel C: Annual Staking Return % vs Max Drawdown %
    ax = axes[1, 0]
    ax.set_facecolor("white")
    ret_vals = yearly_df["year_return_pct"].to_numpy(dtype=np.float64)
    dd_vals = yearly_df["year_max_drawdown_pct"].to_numpy(dtype=np.float64)
    w = 0.36
    ret_colors = ["#0d9488" if v >= 0 else "#dc2626" for v in ret_vals]
    b1 = ax.bar(x_pos - w / 2.0, ret_vals, width=w, color=ret_colors, alpha=0.90, label="Annual Return (%)", zorder=3)
    b2 = ax.bar(x_pos + w / 2.0, dd_vals, width=w, color="#f59e0b", alpha=0.85, label="Intra-Year Max DD (%)", zorder=3)
    ax.axhline(0.0, color="#0f172a", linewidth=1.0, zorder=2)
    for bar, val in zip(b1, ret_vals):
        va = "bottom" if val >= 0 else "top"
        ax.text(bar.get_x() + bar.get_width() / 2.0, val, f"{val:+.1f}%", ha="center", va=va, fontsize=7.5)
    for bar, val in zip(b2, dd_vals):
        ax.text(bar.get_x() + bar.get_width() / 2.0, val, f"{val:.1f}%", ha="center", va="top", fontsize=7.5)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(years_str, fontsize=9.0)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("C. Annual Staking Return vs. Max Drawdown (%)", fontsize=11.0, fontweight="bold")
    ax.grid(axis="y", color="#e2e8f0", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", fontsize=8.5, frameon=True, facecolor="white")

    # Panel D: Positive Era Win Rate (%) by Year
    ax = axes[1, 1]
    ax.set_facecolor("white")
    pos_vals = yearly_df["positive_era_pct"].to_numpy(dtype=np.float64)
    n_eras_vals = yearly_df["n_eras"].to_numpy(dtype=np.int64)
    pos_colors = ["#4f46e5" if v >= 50.0 else "#94a3b8" for v in pos_vals]
    bars = ax.bar(x_pos, pos_vals, color=pos_colors, alpha=0.88, width=0.62, zorder=3)
    ax.axhline(50.0, color="#0f172a", linestyle="--", linewidth=1.1, label="50% Breakeven", zorder=2)
    for bar, val, n_e in zip(bars, pos_vals, n_eras_vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 1.0,
            f"{val:.1f}%\n(n={n_e})",
            ha="center",
            va="bottom",
            fontsize=7.6,
        )
    ax.set_ylim(0.0, 108.0)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(years_str, fontsize=9.0)
    ax.set_ylabel("Positive Eras (%)")
    ax.set_title("D. Positive Era Win Rate by Year", fontsize=11.0, fontweight="bold")
    ax.grid(axis="y", color="#e2e8f0", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", fontsize=8.5, frameon=True, facecolor="white")

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    if save_path is not None:
        fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.show()
    plt.close(fig)
    return yearly_df


def build_wallet_segment_table(
    stake_pnl_by_variant: Mapping[str, Mapping[str, Any]],
    model_results: Mapping[str, Mapping[str, Any]],
    *,
    variants: Optional[Sequence[str]] = None,
    segment_eras: int = 52,
) -> pd.DataFrame:
    """Slice each continuous £ equity curve into fixed era segments without resetting capital."""
    if not stake_pnl_by_variant or segment_eras <= 0:
        return pd.DataFrame()

    pool = list(variants) if variants is not None else list(stake_pnl_by_variant.keys())
    selected = [v for v in pool if v in stake_pnl_by_variant and not is_extreme_unit_test_bound(v)]
    if not selected:
        return pd.DataFrame()

    rows: List[Dict[str, Any]] = []
    for v_name in selected:
        pnl = stake_pnl_by_variant[v_name]
        eq = pnl.get("equity_curve")
        if eq is None or len(eq) == 0:
            continue
        eq_s = pd.Series(eq, dtype=np.float64)
        start_cap = float(pnl.get("start_capital", 1000.0))
        corr_s = None
        if v_name in model_results and "validation_era_corrs" in model_results[v_name]:
            corr_s = pd.Series(model_results[v_name]["validation_era_corrs"], dtype=np.float64)

        n_tot = len(eq_s)
        prev_end = start_cap
        for s_idx in range(0, n_tot, int(segment_eras)):
            e_idx = min(n_tot, s_idx + int(segment_eras))
            eq_slice = eq_s.loc[eq_s.index[s_idx:e_idx]]
            end_val = float(eq_slice.to_numpy()[-1])
            seg_ret_pct = ((end_val / prev_end) - 1.0) * 100.0 if prev_end > 1e-9 else 0.0
            prev_end = end_val

            seg_label = f"Eras {eq_slice.index[0]}–{eq_slice.index[-1]}"
            mean_c = np.nan
            sr = np.nan
            if corr_s is not None and len(corr_s) >= e_idx:
                c_vals = corr_s.loc[corr_s.index[s_idx:e_idx]].dropna().to_numpy(dtype=np.float64)
                if len(c_vals) > 0:
                    mean_c = float(np.mean(c_vals))
                    std_c = float(np.std(c_vals, ddof=1)) if len(c_vals) > 1 else 0.0
                    sr = float(mean_c / std_c) if std_c > 1e-12 else 0.0

            rows.append(
                {
                    "segment": seg_label,
                    "n_eras": int(len(eq_slice)),
                    "variant": v_name,
                    "mean_corr": round(mean_c, 4) if np.isfinite(mean_c) else np.nan,
                    "sharpe": round(sr, 3) if np.isfinite(sr) else np.nan,
                    "segment_return_pct": round(seg_ret_pct, 2),
                    "segment_end_gbp": round(end_val, 2),
                }
            )
    return pd.DataFrame(rows)


def compute_rolling_window_staking_summary(
    model_results: Mapping[str, Mapping[str, Any]],
    *,
    variants: Optional[Sequence[str]] = None,
    mmc_by_variant: Optional[Mapping[str, Optional[pd.Series]]] = None,
    staking_is_proxy: bool = True,
    basis: StakingBasis = DEFAULT_HEADLINE_STAKING_BASIS,
    val_era_dates: Optional[Union[pd.Series, Mapping[Any, Any]]] = None,
    window_eras: int = 104,
    step_eras: int = 26,
    total_capital: float = 1000.0,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate 104-era (2-year) rolling staking blocks starting at £1,000 identically across variants."""
    if not model_results or window_eras <= 0 or step_eras <= 0:
        return pd.DataFrame(), pd.DataFrame()

    pool = list(variants) if variants is not None else list(model_results.keys())
    selected = [
        v for v in pool
        if v in model_results and "validation_era_corrs" in model_results[v] and not is_extreme_unit_test_bound(v)
    ]
    if not selected:
        return pd.DataFrame(), pd.DataFrame()

    mmc_map = mmc_by_variant or {}
    hc = float(basis.mmc_haircut) if staking_is_proxy else 1.0
    date_s = pd.Series(val_era_dates) if isinstance(val_era_dates, (pd.Series, Mapping)) else None

    window_cols: Dict[str, pd.Series] = {}
    summary_rows: List[Dict[str, Any]] = []
    for v_name in selected:
        r_s = pd.Series(model_results[v_name]["validation_era_corrs"], dtype=np.float64).dropna()
        if len(r_s) < int(window_eras):
            continue
        m_raw = mmc_map.get(v_name)
        m_s = pd.Series(m_raw, dtype=np.float64).reindex(r_s.index) * hc if m_raw is not None else None
        if m_s is not None:
            m_s.name = "bmc_proxy" if staking_is_proxy else "mmc"

        w_vals: Dict[str, float] = {}
        for s_idx in range(0, len(r_s) - int(window_eras) + 1, int(step_eras)):
            win_idx = r_s.index[s_idx : s_idx + int(window_eras)]
            r_win = r_s.loc[win_idx]
            m_win = m_s.loc[win_idx] if m_s is not None else None
            d_win = date_s.reindex(r_win.index) if date_s is not None else None
            pnl_w = simulate_stake_pnl(
                r_win,
                per_era_mmc=m_win,
                mmc_is_proxy=staking_is_proxy,
                total_capital=total_capital,
                concurrent_rounds=basis.concurrent_rounds,
                settlement_rounds=basis.settlement_rounds,
                payout_factor=basis.payout_factor,
                payout_rule=basis.payout_rule,
                staking_mode="compound",
                era_dates=d_win,
            )
            w_label = f"{r_win.index[0]}–{r_win.index[-1]}"
            w_vals[w_label] = float(pnl_w["total_return_pct"])

        if not w_vals:
            continue
        s_win = pd.Series(w_vals, name=v_name, dtype=np.float64)
        window_cols[v_name] = s_win
        arr = s_win.to_numpy(dtype=np.float64)
        summary_rows.append(
            {
                "variant": v_name,
                "n_windows": int(len(arr)),
                "min_return_pct": round(float(np.min(arr)), 2),
                "p25_return_pct": round(float(np.percentile(arr, 25)), 2),
                "median_return_pct": round(float(np.median(arr)), 2),
                "p75_return_pct": round(float(np.percentile(arr, 75)), 2),
                "max_return_pct": round(float(np.max(arr)), 2),
                "pct_profitable_windows": round(float(np.mean(arr > 0.0) * 100.0), 1),
            }
        )

    if not window_cols:
        return pd.DataFrame(), pd.DataFrame()
    return pd.DataFrame(summary_rows), pd.DataFrame(window_cols)


def plot_rolling_window_staking_comparison(
    window_returns_df: pd.DataFrame,
    *,
    best_variant_name: str,
    title: str = "2-Year Block Skill (Fresh £1,000 per 104-Era Window — Start-Date Sensitivity)",
    save_path: Optional[Any] = None,
) -> pd.DataFrame:
    """Plot rolling 104-era window return paths and distribution boxplots across variants."""

    if window_returns_df is None or window_returns_df.empty:
        return pd.DataFrame()

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(15.0, 5.2), gridspec_kw={"width_ratios": [1.5, 1.0]}, facecolor="white")
    x_pos = np.arange(len(window_returns_df), dtype=np.int64)
    w_labels = window_returns_df.index.astype(str).to_numpy()
    tick_step = max(1, len(x_pos) // 8)

    ax_l.set_facecolor("white")
    ax_l.axhline(0.0, color="#0f172a", linestyle="--", linewidth=1.1, zorder=2, label="Breakeven (0%)")
    box_data: List[np.ndarray] = []
    box_labels: List[str] = []
    box_colors: List[str] = []

    for col in window_returns_df.columns:
        color, ls, lw, zord = resolve_reference_ladder_style(col, best_variant_name=best_variant_name)
        vals = window_returns_df[col].to_numpy(dtype=np.float64)
        med = float(np.nanmedian(vals)) if len(vals) else 0.0
        prefix = "[MODEL] " if col == best_variant_name else ""
        ax_l.plot(
            x_pos,
            vals,
            color=color,
            linestyle=ls,
            linewidth=lw,
            marker="o",
            markersize=3.5,
            alpha=0.92 if col == best_variant_name else 0.82,
            zorder=zord,
            label=f"{prefix}{col} (Med {med:+.1f}%)",
        )
        clean_v = vals[np.isfinite(vals)]
        if len(clean_v) > 0:
            box_data.append(clean_v)
            box_labels.append(col if len(col) <= 24 else col[:21] + "...")
            box_colors.append(color)

    ax_l.set_xticks(x_pos[::tick_step])
    ax_l.set_xticklabels(w_labels[::tick_step], rotation=30, ha="right", fontsize=8.0)
    ax_l.set_ylabel("104-Era Window Return (%)")
    ax_l.set_xlabel("Rolling 2-Year Window (Eras)")
    ax_l.set_title("A. Return by Entry Window", fontsize=11.0, fontweight="bold")
    ax_l.grid(axis="y", color="#e2e8f0", linewidth=0.8)
    ax_l.spines["top"].set_visible(False)
    ax_l.spines["right"].set_visible(False)
    ax_l.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.92)

    ax_r.set_facecolor("white")
    ax_r.axhline(0.0, color="#0f172a", linestyle="--", linewidth=1.1, zorder=2)
    if box_data:
        bp = ax_r.boxplot(box_data, patch_artist=True, widths=0.55, medianprops={"color": "#0f172a", "linewidth": 1.6})
        for patch, c in zip(bp["boxes"], box_colors):
            patch.set_facecolor(c)
            patch.set_alpha(0.55)
        ax_r.set_xticks(np.arange(1, len(box_labels) + 1))
        ax_r.set_xticklabels(box_labels, rotation=22, ha="right", fontsize=8.0)
    ax_r.set_ylabel("104-Era Window Return (%)")
    ax_r.set_title("B. Window Return Distribution", fontsize=11.0, fontweight="bold")
    ax_r.grid(axis="y", color="#e2e8f0", linewidth=0.8)
    ax_r.spines["top"].set_visible(False)
    ax_r.spines["right"].set_visible(False)

    fig.suptitle(title, fontsize=12.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    if save_path is not None:
        fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.show()
    plt.close(fig)
    return window_returns_df


def plot_paired_alpha_decay_vs_benchmark(
    model_corrs_by_variant: Mapping[str, pd.Series],
    benchmark_corrs: pd.Series,
    *,
    best_variant_name: str,
    era_dates: Optional[Union[pd.Series, Mapping[Any, Any]]] = None,
    rolling_window: int = 104,
    block_len: int = 12,
    n_boot: int = 500,
    random_state: int = 42,
    title: Optional[str] = None,
    save_path: Optional[Any] = None,
) -> Dict[str, Any]:
    """Plot paired era CORR difference (model - v6 benchmark) with block-bootstrap CI, CUSUM, and gap TuW."""

    bench_s = pd.Series(benchmark_corrs, dtype=np.float64).dropna()
    if best_variant_name not in model_corrs_by_variant or len(bench_s) == 0:
        return {}

    primary_s = pd.Series(model_corrs_by_variant[best_variant_name], dtype=np.float64).reindex(bench_s.index).dropna()
    common_idx = primary_s.index.intersection(bench_s.index)
    if len(common_idx) < 12:
        return {}

    d_primary = (primary_s.loc[common_idx] - bench_s.loc[common_idx]).to_numpy(dtype=np.float64)
    n_tot = len(d_primary)
    win = max(12, min(int(rolling_window), n_tot))
    d_ser = pd.Series(d_primary, index=common_idx, dtype=np.float64)
    roll_mean = d_ser.rolling(win, min_periods=max(12, win // 2)).mean()
    exp_mean = d_ser.expanding(min_periods=12).mean()

    # Moving-block bootstrap 95% CI on rolling mean (respects 12-era target overlap)
    rng = np.random.default_rng(int(random_state))
    b_len = max(1, min(int(block_len), win))
    n_blocks = int(np.ceil(win / b_len))
    lo_ci = np.full(n_tot, np.nan, dtype=np.float64)
    hi_ci = np.full(n_tot, np.nan, dtype=np.float64)
    for idx_pos in range(win - 1, n_tot):
        seg = d_primary[idx_pos - win + 1 : idx_pos + 1]
        max_start = len(seg) - b_len
        if max_start <= 0:
            continue
        starts = rng.integers(0, max_start + 1, size=(int(n_boot), n_blocks))
        offsets = np.arange(b_len)[None, None, :]
        sampled = seg[starts[:, :, None] + offsets].reshape(int(n_boot), -1)[:, :win]
        boot_means = sampled.mean(axis=1)
        lo_ci[idx_pos] = float(np.percentile(boot_means, 2.5))
        hi_ci[idx_pos] = float(np.percentile(boot_means, 97.5))

    centered_cusum = np.cumsum(d_primary - float(np.mean(d_primary)))
    break_pos = int(np.argmax(np.abs(centered_cusum)))
    break_era = common_idx[break_pos]
    cum_gap = np.cumsum(d_primary)
    dd_info = compute_drawdown_and_tuw(pd.Series(cum_gap, index=common_idx))
    gap_tuw = int(dd_info.get("tuw_max_eras", 0))

    fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(14.5, 7.2), sharex=True, facecolor="white")
    x_pos = np.arange(n_tot, dtype=np.int64)
    era_labels = common_idx.astype(str).to_numpy()
    tick_step = max(1, n_tot // 10)

    ax_top.set_facecolor("white")
    ax_top.axhline(0.0, color="#0f172a", linestyle="--", linewidth=1.2, zorder=2, label="Parity vs. v6 Benchmark (0.0)")
    valid_ci = np.isfinite(lo_ci) & np.isfinite(hi_ci)
    if np.any(valid_ci):
        ax_top.fill_between(x_pos[valid_ci], lo_ci[valid_ci], hi_ci[valid_ci], color="#93c5fd", alpha=0.35, label=f"95% Block-Boot CI (b={b_len})")
    ax_top.plot(x_pos, roll_mean.to_numpy(dtype=np.float64), color="#1d4ed8", linewidth=2.3, label=f"{best_variant_name} Rolling {win}e Gap")
    ax_top.plot(x_pos, exp_mean.to_numpy(dtype=np.float64), color="#0d9488", linestyle="-.", linewidth=1.7, label="Expanding Mean Gap")

    for peer_name, peer_s in model_corrs_by_variant.items():
        if peer_name == best_variant_name:
            continue
        if any(tok in peer_name.lower() for tok in ("tuned", "walk-forward")) and not is_extreme_unit_test_bound(peer_name):
            p_aligned = pd.Series(peer_s, dtype=np.float64).reindex(common_idx)
            if p_aligned.notna().sum() >= 12:
                p_gap_roll = (p_aligned - bench_s.loc[common_idx]).rolling(win, min_periods=max(12, win // 2)).mean()
                ax_top.plot(x_pos, p_gap_roll.to_numpy(dtype=np.float64), linestyle=":", linewidth=1.6, alpha=0.85, label=f"{peer_name} Rolling {win}e Gap")

    _shade_financial_quarters(ax_top, x_pos, era_dates=era_dates, era_ids=common_idx.to_numpy())
    ax_top.set_ylabel("CORR Gap (Model − v6)")
    ax_top.set_title("A. Rolling & Expanding Paired CORR Gap vs. v6 Benchmark", fontsize=11.0, fontweight="bold")
    ax_top.grid(axis="y", color="#e2e8f0", linewidth=0.8)
    ax_top.spines["top"].set_visible(False)
    ax_top.spines["right"].set_visible(False)
    ax_top.legend(loc="lower left", fontsize=8.2, frameon=True, facecolor="white", framealpha=0.92)

    ax_bot.set_facecolor("white")
    ax_bot.axhline(0.0, color="#0f172a", linestyle="--", linewidth=1.1, zorder=2)
    ax_bot.plot(x_pos, cum_gap, color="#1d4ed8", linewidth=2.0, label=f"Cumulative Gap (Max Gap TuW: {gap_tuw} eras)")
    ax_bot.axvline(break_pos, color="#dc2626", linestyle="--", linewidth=1.3, label=f"CUSUM Peak Break: Era {break_era}")
    _shade_financial_quarters(ax_bot, x_pos, era_dates=era_dates, era_ids=common_idx.to_numpy())
    ax_bot.set_xticks(x_pos[::tick_step])
    ax_bot.set_xticklabels(era_labels[::tick_step], rotation=35, ha="right", fontsize=8.5)
    ax_bot.set_xlabel("Validation Era")
    ax_bot.set_ylabel("Cumulative CORR Gap")
    ax_bot.set_title("B. Cumulative Paired CORR Gap & CUSUM Break Point", fontsize=11.0, fontweight="bold")
    ax_bot.grid(axis="y", color="#e2e8f0", linewidth=0.8)
    ax_bot.spines["top"].set_visible(False)
    ax_bot.spines["right"].set_visible(False)
    ax_bot.legend(loc="lower left", fontsize=8.5, frameon=True, facecolor="white", framealpha=0.92)

    fig.suptitle(title or f"Paired Alpha-Decay Diagnostic — {best_variant_name} vs. v6 Benchmark", fontsize=12.5, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.955])
    if save_path is not None:
        fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.show()
    plt.close(fig)
    return {
        "mean_gap": float(np.mean(d_primary)),
        "cusum_break_era": break_era,
        "gap_tuw_max_eras": gap_tuw,
        "rolling_gap": roll_mean,
        "expanding_gap": exp_mean,
    }


# ---------------------------------------------------------------------------
# Live NumerAPI Round Config, Prior Benchmark Loader & Executive Decision Card
# ---------------------------------------------------------------------------



SCORE_CONFIG_COLUMNS: Tuple[str, ...] = (
    "isPayout",
    "name",
    "displayName",
    "defaultMultiplier",
    "clipThreshold",
    "burnClipThreshold",
    "totalScoreDays",
)
LEADERBOARD_METRIC_COLUMNS: Tuple[str, ...] = (
    "corr60Rep",
    "mmc60Rep",
    "return52Weeks",
    "theoreticalReturn52Weeks",
)
PRIOR_SUMMARY_RAW_COLUMNS: Tuple[str, ...] = (
    "model_tag",
    "variant",
    "validation_corr",
    "validation_sharpe",
    "end_capital",
    "cagr_pct",
    "n_validation_eras",
    "pnl_basis",
    "exported_at",
    "source_path",
    "modified_time",
)


def build_offline_round_config(tournament: int) -> Dict[str, Any]:
    """Return offline fallback Numerai Classic V3 round configuration."""
    return {
        "source": "offline_fallback",
        "tournament": int(tournament),
        "latest_round_number": None,
        "is_daily": True,
        "v3_staking": True,
        "payout_factor": float(OFFICIAL_V3_CONTRACT_PAYOUT_FACTOR),
        "stake_threshold_nmr": 72000.0,
        "total_at_risk_nmr": float(np.nan),
        "total_value_locked_nmr": float(np.nan),
        "target": "target_jupiter_60",
        "corr_weight": float(R1393_CORR_WEIGHT),
        "mmc_weight": float(R1393_MMC_WEIGHT),
        "clip_min": float(R1393_CLIP_MIN),
        "clip_max": float(R1393_CLIP_MAX),
        "total_score_days": 60,
        "payout_score_names": ["neutral_corr", "neutral_mmc"],
        "rounds": [],
        "live_v3_basis": STAKING_BASIS_V3_CONTRACT,
        "summary_banner": (
            "Numerai Classic V3 Reference (offline): R1399, 8x NCORR + 32x NMMC, "
            "clip [-100%, +200%], V3 Contract PF=1.0, 64 daily rounds (R_eff=12.8)"
        ),
    }


def normalize_score_configs_df(score_configs: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """Normalize raw GraphQL `roundScoreConfigs` records into a typed active-payout DataFrame."""
    if not score_configs:
        return pd.DataFrame(columns=SCORE_CONFIG_COLUMNS)
    normalized = pd.json_normalize(list(score_configs)).reindex(columns=SCORE_CONFIG_COLUMNS)
    is_payout = normalized["isPayout"].fillna(False).astype(bool)
    active = normalized.loc[is_payout].copy()
    raw_name = active["name"].fillna("").astype(str)
    display_name = active["displayName"].fillna("").astype(str)
    resolved_display = display_name.where(display_name.str.len() > 0, raw_name)
    return active.assign(
        display_name=resolved_display,
        score_key=(raw_name + " " + resolved_display).str.lower(),
        multiplier=pd.to_numeric(active["defaultMultiplier"], errors="coerce").fillna(0.0),
        clip_threshold=pd.to_numeric(active["clipThreshold"], errors="coerce"),
        burn_clip_threshold=pd.to_numeric(active["burnClipThreshold"], errors="coerce"),
        total_score_days=pd.to_numeric(active["totalScoreDays"], errors="coerce"),
    )


def parse_payout_score_configs(score_configs: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Extract active payout multipliers, caps, and score window from GraphQL `roundScoreConfigs`."""
    active_df = normalize_score_configs_df(score_configs)
    if active_df.empty:
        return {
            "corr_weight": float(R1393_CORR_WEIGHT),
            "mmc_weight": float(R1393_MMC_WEIGHT),
            "clip_min": float(R1393_CLIP_MIN),
            "clip_max": float(R1393_CLIP_MAX),
            "total_score_days": 60,
            "payout_score_names": [],
        }
    corr_mults = active_df.loc[active_df["score_key"].str.contains("corr") & (active_df["multiplier"] > 0.0), "multiplier"]
    mmc_mults = active_df.loc[active_df["score_key"].str.contains("contribution|mmc") & (active_df["multiplier"] > 0.0), "multiplier"]
    clip_max_series = active_df["clip_threshold"].dropna()
    clip_min_series = active_df["burn_clip_threshold"].dropna()
    score_days_series = active_df["total_score_days"].dropna()
    return {
        "corr_weight": float(corr_mults.to_numpy()[-1]) if len(corr_mults) else float(R1393_CORR_WEIGHT),
        "mmc_weight": float(mmc_mults.to_numpy()[-1]) if len(mmc_mults) else float(R1393_MMC_WEIGHT),
        "clip_min": -abs(float(clip_min_series.to_numpy()[-1])) if len(clip_min_series) else float(R1393_CLIP_MIN),
        "clip_max": float(clip_max_series.to_numpy()[-1]) if len(clip_max_series) else float(R1393_CLIP_MAX),
        "total_score_days": int(score_days_series.to_numpy()[-1]) if len(score_days_series) else 60,
        "payout_score_names": active_df["display_name"].tolist(),
    }


def build_live_v3_basis(
    latest_round_number: Optional[int],
    is_daily: bool,
    live_payout_factor: float,
    parsed_scores: Mapping[str, Any],
) -> StakingBasis:
    """Build a `StakingBasis` matching the live NumerAPI round contract."""
    corr_weight = float(parsed_scores["corr_weight"])
    mmc_weight = float(parsed_scores["mmc_weight"])
    clip_min = float(parsed_scores["clip_min"])
    clip_max = float(parsed_scores["clip_max"])
    cadence_label = "64 daily rounds (R_eff=12.8 weekly)" if is_daily else "weekly rounds"
    return StakingBasis(
        payout_rule="r1399",
        payout_factor=live_payout_factor,
        mmc_haircut=1.0,
        use_mmc=True,
        concurrent_rounds=CLASSIC_WEEKLY_EFFECTIVE_ROUNDS if is_daily else float(CLASSIC_CONCURRENT_ROUNDS),
        settlement_rounds=CLASSIC_SETTLEMENT_ROUNDS,
        round_trip_friction_pct=0.0,
        use_fnc_as_ncorr=True,
        apply_haircut_to_proxy_only=False,
        risk_free_rate_annual=DEFAULT_RISK_FREE_RATE_ANNUAL,
        simulation_contract=(
            f"Live NumerAPI R{latest_round_number} V3 contract: {corr_weight:g}x NCORR + {mmc_weight:g}x NMMC, "
            f"PF={live_payout_factor:g}, clip [{clip_min * 100:.0f}%, +{clip_max * 100:.0f}%], {cadence_label}"
        ),
        label=f"Live API R{latest_round_number} V3 Contract (PF={live_payout_factor:g}, {corr_weight:g}x/{mmc_weight:g}x)",
    )


def query_numerapi_rounds_payload(tournament: int, limit: int) -> Dict[str, Any]:
    """Query NumerAPI GraphQL for live Classic rounds and V2 tournament overview."""
    api_client = numerapi.NumerAPI(verbosity="error")
    graphql_query = (
        f"{{ rounds(tournament: {int(tournament)}, limit: {max(1, int(limit))}) "
        "{ number isDaily v3Staking openTime closeTime resolveTime resolvedStaking payoutFactor stakeThreshold target "
        "roundScoreConfigs { name displayName isPayout defaultMultiplier clipThreshold burnClipThreshold totalScoreDays } } "
        f"v2TournamentOverview(tournament: {int(tournament)}) {{ totalAtRisk totalAtStake totalValueLocked }} }}"
    )
    response = api_client.raw_query(graphql_query)
    if isinstance(response, Mapping) and isinstance(response.get("data"), Mapping):
        return dict(response["data"])
    return {}


def parse_live_round_overview(
    latest_round: Mapping[str, Any],
    overview: Mapping[str, Any],
    fallback: Mapping[str, Any],
    rounds: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Assemble structured live NumerAPI round configuration from GraphQL round & overview dicts."""
    round_series = pd.Series(dict(latest_round)).reindex(["number", "isDaily", "v3Staking", "payoutFactor", "stakeThreshold", "target"])
    overview_series = pd.Series(dict(overview)).reindex(["totalAtRisk", "totalValueLocked"]).apply(pd.to_numeric, errors="coerce")
    parsed_scores = parse_payout_score_configs(latest_round["roundScoreConfigs"] if "roundScoreConfigs" in latest_round and latest_round["roundScoreConfigs"] else [])
    live_payout_factor = float(pd.to_numeric(round_series.loc["payoutFactor"], errors="coerce"))
    live_payout_factor = live_payout_factor if np.isfinite(live_payout_factor) else float(OFFICIAL_V3_CONTRACT_PAYOUT_FACTOR)
    raw_number = pd.to_numeric(round_series.loc["number"], errors="coerce")
    latest_round_number = int(raw_number) if np.isfinite(raw_number) else None
    is_daily = True if pd.isna(round_series.loc["isDaily"]) else bool(round_series.loc["isDaily"])
    v3_staking = True if pd.isna(round_series.loc["v3Staking"]) else bool(round_series.loc["v3Staking"])
    total_at_risk_nmr = float(overview_series.loc["totalAtRisk"])
    total_value_locked_nmr = float(overview_series.loc["totalValueLocked"])
    raw_threshold = pd.to_numeric(round_series.loc["stakeThreshold"], errors="coerce")
    stake_threshold_nmr = float(raw_threshold) if np.isfinite(raw_threshold) else 72000.0
    target_name = "target_jupiter_60" if pd.isna(round_series.loc["target"]) else str(round_series.loc["target"])
    tvl_summary = (
        f" | TVL={total_value_locked_nmr:,.0f} NMR (at risk={total_at_risk_nmr:,.0f} NMR)"
        if np.isfinite(total_value_locked_nmr) and np.isfinite(total_at_risk_nmr)
        else ""
    )
    return {
        **fallback,
        **parsed_scores,
        "source": "numerapi_live",
        "latest_round_number": latest_round_number,
        "is_daily": is_daily,
        "v3_staking": v3_staking,
        "payout_factor": live_payout_factor,
        "stake_threshold_nmr": stake_threshold_nmr,
        "total_at_risk_nmr": total_at_risk_nmr,
        "total_value_locked_nmr": total_value_locked_nmr,
        "target": target_name,
        "rounds": rounds,
        "live_v3_basis": build_live_v3_basis(latest_round_number, is_daily, live_payout_factor, parsed_scores),
        "summary_banner": (
            f"Live NumerAPI Classic R{latest_round_number} ({target_name}, v3={v3_staking}): "
            f"{parsed_scores['corr_weight']:g}x NCORR + {parsed_scores['mmc_weight']:g}x NMMC, "
            f"PF={live_payout_factor:g}{tvl_summary}"
        ),
    }


def fetch_live_numerai_round_config(
    *,
    tournament: int = 8,
    limit: int = 5,
    allow_network: bool = True,
) -> Dict[str, Any]:
    """Controller fetching live Numerai Classic `roundScoreConfigs` & V3 overview with offline fallback."""
    fallback = build_offline_round_config(tournament)
    if not allow_network or numerapi is None:
        return fallback
    try:
        payload = query_numerapi_rounds_payload(tournament, limit)
        rounds = payload["rounds"] if "rounds" in payload and payload["rounds"] else []
        latest_round = next(iter(rounds), None)
        if latest_round is None:
            return fallback
        overview = payload["v2TournamentOverview"] if "v2TournamentOverview" in payload and payload["v2TournamentOverview"] else {}
        return parse_live_round_overview(latest_round, overview, fallback, list(rounds))
    except Exception:
        return fallback


def build_offline_leaderboard_snapshot() -> Dict[str, Any]:
    """Return offline fallback dictionary for live leaderboard stats."""
    return {
        "source": "offline_fallback",
        "n_models": 0,
        "median_corr60": float(np.nan),
        "p75_corr60": float(np.nan),
        "p90_corr60": float(np.nan),
        "median_mmc60": float(np.nan),
        "median_theo_return_52w_pct": float(np.nan),
        "p75_theo_return_52w_pct": float(np.nan),
        "median_return_52w_pct": float(np.nan),
        "summary_line": "Numerai Live Leaderboard unavailable (offline); using local v6 Benchmark Ceiling.",
    }


def summarize_leaderboard_df(leaderboard_df: pd.DataFrame) -> pd.DataFrame:
    """Compute 50th, 75th, and 90th percentiles across Numerai leaderboard metric columns."""
    numeric_df = leaderboard_df.reindex(columns=LEADERBOARD_METRIC_COLUMNS).apply(pd.to_numeric, errors="coerce")
    return numeric_df.quantile([0.50, 0.75, 0.90])


def fetch_live_numerai_leaderboard_snapshot(*, limit: int = 500, allow_network: bool = True) -> Dict[str, Any]:
    """Fetch public live Numerai Classic leaderboard CORR60, MMC60, and 1Y theoretical return percentiles."""
    fallback = build_offline_leaderboard_snapshot()
    if not allow_network or numerapi is None:
        return fallback
    try:
        api_client = numerapi.NumerAPI(verbosity="error")
        graphql_query = (
            f"{{ v2Leaderboard(limit: {max(10, int(limit))}) "
            "{ username corr60Rep mmc60Rep return52Weeks theoreticalReturn52Weeks } }"
        )
        response = api_client.raw_query(graphql_query)
        data = response["data"] if isinstance(response, Mapping) and isinstance(response.get("data"), Mapping) else {}
        leaderboard_rows = data["v2Leaderboard"] if "v2Leaderboard" in data and data["v2Leaderboard"] else []
        if not leaderboard_rows:
            return fallback
        quantiles_df = summarize_leaderboard_df(pd.DataFrame.from_records(leaderboard_rows))
        median_corr60 = round(float(quantiles_df.loc[0.50, "corr60Rep"]), 5)
        p75_corr60 = round(float(quantiles_df.loc[0.75, "corr60Rep"]), 5)
        median_mmc60 = round(float(quantiles_df.loc[0.50, "mmc60Rep"]), 5)
        median_theo_return = round(float(quantiles_df.loc[0.50, "theoreticalReturn52Weeks"]), 2)
        return {
            "source": "numerapi_live",
            "n_models": int(len(leaderboard_rows)),
            "median_corr60": median_corr60,
            "p75_corr60": p75_corr60,
            "p90_corr60": round(float(quantiles_df.loc[0.90, "corr60Rep"]), 5),
            "median_mmc60": median_mmc60,
            "median_theo_return_52w_pct": median_theo_return,
            "p75_theo_return_52w_pct": round(float(quantiles_df.loc[0.75, "theoreticalReturn52Weeks"]), 2),
            "median_return_52w_pct": round(float(quantiles_df.loc[0.50, "return52Weeks"]), 2),
            "summary_line": (
                f"Numerai Live Top-{len(leaderboard_rows)}: Median CORR60={median_corr60:+.4f} "
                f"(P75={p75_corr60:+.4f}), MMC60={median_mmc60:+.4f}, 1Y Theo={median_theo_return:+.1f}%/yr"
            ),
        }
    except Exception:
        return fallback


def read_prior_summary_records(
    results_root: Union[str, Path],
    exclude_dir: Optional[Union[str, Path]] = None,
) -> pd.DataFrame:
    """Read archived `summary_*.json` files under `results_root` into one preliminary master DataFrame."""
    root_path = Path(results_root)
    if not root_path.exists():
        return pd.DataFrame(columns=PRIOR_SUMMARY_RAW_COLUMNS)
    excluded_directory = Path(exclude_dir).resolve() if exclude_dir is not None else None
    raw_records: List[Dict[str, Any]] = []
    for json_path in root_path.rglob("summary_*.json"):
        if excluded_directory is not None and json_path.parent.resolve() == excluded_directory:
            continue
        try:
            payload = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(payload, Mapping):
            record = dict(payload)
            if not record.get("model_tag"):
                record["model_tag"] = json_path.stem.removeprefix("summary_")
            record["source_path"] = str(json_path)
            record["modified_time"] = float(json_path.stat().st_mtime)
            raw_records.append(record)
    if not raw_records:
        return pd.DataFrame(columns=PRIOR_SUMMARY_RAW_COLUMNS)
    return pd.DataFrame.from_records(raw_records).reindex(columns=PRIOR_SUMMARY_RAW_COLUMNS)


def add_prior_summary_metrics(
    raw_summaries_df: pd.DataFrame,
    *,
    current_model_tag: str = "",
    default_validation_years: float = 399.0 / 52.0,
) -> pd.DataFrame:
    """Pure DataFrame transform deriving typed metrics, fallback CAGR, and legacy-basis flags."""
    if raw_summaries_df.empty:
        return pd.DataFrame(columns=["model_tag", "is_same_family", "variant", "validation_corr", "validation_sharpe", "end_capital", "cagr_pct", "pnl_basis", "is_legacy_basis", "exported_at", "source_path", "modified_time"])
    aligned = raw_summaries_df.reindex(columns=PRIOR_SUMMARY_RAW_COLUMNS).copy()
    model_tag = aligned["model_tag"].fillna("").astype(str).str.strip().str.lower()
    variant = aligned["variant"].fillna("").astype(str)
    variant = variant.where(variant.str.len() > 0, model_tag)
    end_capital = pd.to_numeric(aligned["end_capital"], errors="coerce")
    n_eras = pd.to_numeric(aligned["n_validation_eras"], errors="coerce")
    years = pd.Series(np.where(n_eras > 0.0, n_eras / 52.0, float(default_validation_years)), index=aligned.index)
    computed_cagr = np.where(end_capital > 0.0, ((end_capital / 1000.0) ** (1.0 / np.maximum(years, 1.0 / 52.0)) - 1.0) * 100.0, np.nan)
    cagr_pct = pd.to_numeric(aligned["cagr_pct"], errors="coerce").combine_first(pd.Series(computed_cagr, index=aligned.index))
    basis_label = aligned["pnl_basis"].fillna("").astype(str)
    basis_label = basis_label.where(basis_label.str.len() > 0, "Archived legacy basis (pre-R1399/R=64)")
    basis_lower = basis_label.str.lower()
    current_tag_clean = str(current_model_tag or "").strip().lower()
    return aligned.assign(
        model_tag=model_tag,
        is_same_family=(model_tag == current_tag_clean) if current_tag_clean else False,
        variant=variant,
        validation_corr=pd.to_numeric(aligned["validation_corr"], errors="coerce").round(4),
        validation_sharpe=pd.to_numeric(aligned["validation_sharpe"], errors="coerce").round(4),
        end_capital=end_capital.round(2),
        cagr_pct=cagr_pct.round(2),
        pnl_basis=basis_label,
        is_legacy_basis=basis_lower.str.contains("legacy") | (~basis_lower.str.contains("r1399")),
        exported_at=aligned["exported_at"].fillna("").astype(str),
        modified_time=pd.to_numeric(aligned["modified_time"], errors="coerce").fillna(0.0),
    )


def select_latest_prior_summaries(enriched_df: pd.DataFrame) -> pd.DataFrame:
    """Pure DataFrame transform retaining the newest archived summary per `model_tag`, ranked by CORR."""
    if enriched_df.empty:
        return pd.DataFrame()
    return (
        enriched_df.sort_values(by=["exported_at", "modified_time"], ascending=[True, True])
        .drop_duplicates(subset=["model_tag"], keep="last")
        .drop(columns=["modified_time", "n_validation_eras"], errors="ignore")
        .sort_values(by="validation_corr", ascending=False, na_position="last")
        .reset_index(drop=True)
    )


def load_prior_benchmark_summaries(
    results_root: Union[str, Path],
    *,
    exclude_dir: Optional[Union[str, Path]] = None,
    current_model_tag: Optional[str] = None,
    default_validation_years: float = 399.0 / 52.0,
) -> pd.DataFrame:
    """Controller loading and deduplicating archived `summary_*.json` files via pure DataFrame pipes."""
    resolved_root = Path(results_root)
    resolved_exclude = Path(exclude_dir) if exclude_dir is not None else None
    raw_df = read_prior_summary_records(resolved_root, exclude_dir=resolved_exclude)
    if raw_df.empty:
        return pd.DataFrame()
    return raw_df.pipe(
        add_prior_summary_metrics,
        current_model_tag=str(current_model_tag or ""),
        default_validation_years=default_validation_years,
    ).pipe(select_latest_prior_summaries)


DECISION_NUMERIC_DEFAULTS: pd.Series = pd.Series(
    {
        "end_capital": 1000.0,
        "risk_free_end_capital_gbp": 1000.0,
        "cagr_pct": 0.0,
        "money_drawdown_pct": 0.0,
        "wallet_sharpe_ann": 0.0,
        "wallet_sortino_ann": 0.0,
        "calmar_ratio": 0.0,
        "win_rate_pct": 0.0,
        "v3_contract_end_capital": np.nan,
        "score_only_gbp": np.nan,
        "validation_corr": np.nan,
        "validation_lo_sharpe": np.nan,
        "validation_psr_lo": np.nan,
        "validation_dsr_lo": np.nan,
    },
    dtype=np.float64,
)


def build_decision_metrics_series(
    comparison_df: pd.DataFrame,
    best_variant_name: str,
    *,
    winner_pnl: Optional[Mapping[str, Any]] = None,
    alpha_beta: Optional[Mapping[str, Any]] = None,
    stability: Optional[Mapping[str, Any]] = None,
) -> pd.Series:
    """Pure alignment combining the winner's `comparison_df` row and `winner_pnl` into one Series."""
    winner_row = pd.Series(dtype=object)
    if comparison_df is not None and not comparison_df.empty and "variant" in comparison_df.columns:
        indexed_df = comparison_df.assign(variant=comparison_df["variant"].astype(str)).drop_duplicates(subset=["variant"], keep="first").set_index("variant")
        target_label = str(best_variant_name) if str(best_variant_name) in indexed_df.index else str(indexed_df.index[0])
        winner_row = indexed_df.loc[target_label]
    combined = pd.Series(dict(winner_pnl or {}), dtype=object).combine_first(winner_row)
    numeric = pd.to_numeric(combined.reindex(DECISION_NUMERIC_DEFAULTS.index), errors="coerce")
    if pd.isna(numeric.loc["validation_psr_lo"]) and "validation_psr" in combined.index:
        numeric.loc["validation_psr_lo"] = pd.to_numeric(combined.loc["validation_psr"], errors="coerce")
    if pd.isna(numeric.loc["validation_dsr_lo"]) and "validation_dsr" in combined.index:
        numeric.loc["validation_dsr_lo"] = pd.to_numeric(combined.loc["validation_dsr"], errors="coerce")
    numeric = numeric.combine_first(DECISION_NUMERIC_DEFAULTS)
    metrics = numeric.astype(object)
    metrics.loc["excess_over_risk_free_gbp"] = float(numeric.loc["end_capital"] - numeric.loc["risk_free_end_capital_gbp"])
    metrics.loc["cagr_sanity_flag"] = bool(combined.loc["cagr_sanity_flag"]) if "cagr_sanity_flag" in combined.index and pd.notna(combined.loc["cagr_sanity_flag"]) else False
    metrics.loc["cagr_sanity_note"] = (
        str(combined.loc["cagr_sanity_note"])
        if "cagr_sanity_note" in combined.index and pd.notna(combined.loc["cagr_sanity_note"])
        else "Unusually high CAGR (>40%/yr) — inspect proxy/leakage."
    )
    metrics.loc["stability_verdict"] = str(stability["verdict"]) if stability and "verdict" in stability else "N/A"
    metrics.loc["alpha_beta_verdict"] = str(alpha_beta["verdict"]) if alpha_beta and "verdict" in alpha_beta else "N/A"
    return metrics


def classify_decision_verdict(metrics: pd.Series) -> Tuple[str, str]:
    """Return `(verdict, reason)` from an aligned decision metrics Series."""
    excess_cash = float(metrics.loc["excess_over_risk_free_gbp"])
    validation_corr = float(metrics.loc["validation_corr"])
    validation_psr_lo = float(metrics.loc["validation_psr_lo"])
    cagr_sanity_flag = bool(metrics.loc["cagr_sanity_flag"])
    stability_verdict = str(metrics.loc["stability_verdict"])
    beats_cash = bool(np.isfinite(excess_cash) and excess_cash > 0.0)
    statistically_strong = bool(np.isfinite(validation_psr_lo) and validation_psr_lo >= 0.90)
    if (not beats_cash) or (np.isfinite(validation_corr) and validation_corr <= 0.002) or stability_verdict == "OVERFIT_OR_DECAYED":
        return "NO-GO", "Fails 4%/yr cash hurdle, negligible CORR edge, or decayed severely out-of-sample."
    if beats_cash and statistically_strong and (not cagr_sanity_flag) and stability_verdict in ("STABLE", "N/A"):
        return "GO (STAKABLE CANDIDATE)", "Beats 4%/yr risk-free cash with Lo-adjusted significance and stable validation."
    return "CAUTION (REVIEW BEFORE STAKING)", "Beats cash hurdle, but check CAGR sanity flag, Lo-adjusted significance, or stability decay."


def format_decision_card_lines(
    *,
    best_variant_name: str,
    verdict: str,
    verdict_reason: str,
    headline_basis: StakingBasis,
    metrics: pd.Series,
    attribution: Optional[Mapping[str, Any]],
    live_round_config: Optional[Mapping[str, Any]],
) -> List[str]:
    """Format the plain-English text lines of the Executive Decision Card from `metrics`."""
    v3_capital = float(metrics.loc["v3_contract_end_capital"])
    score_only_capital = float(metrics.loc["score_only_gbp"])
    v3_text = f"£{v3_capital:,.2f}" if np.isfinite(v3_capital) else "N/A"
    score_only_text = f"£{score_only_capital:,.2f}" if np.isfinite(score_only_capital) else "N/A"
    lines = [
        "=" * 94,
        f"EXECUTIVE DECISION CARD — {best_variant_name}   |   VERDICT: {verdict}",
        f"Reason  : {verdict_reason}",
        f"Basis   : {headline_basis.label}",
        f"Contract: {headline_basis.simulation_contract}",
    ]
    if live_round_config is not None and "summary_banner" in live_round_config:
        lines.append(f"Live API: {live_round_config['summary_banner']}")
    lines.extend([
        "-" * 94,
        f"MONEY   : End £{metrics.loc['end_capital']:,.2f} (CAGR {metrics.loc['cagr_pct']:+.2f}%/yr) vs 4% Cash £{metrics.loc['risk_free_end_capital_gbp']:,.2f} (Excess £{metrics.loc['excess_over_risk_free_gbp']:+,.2f})",
        f"          V3 PF=1.0: {v3_text} | Score-Only: {score_only_text} | Dip: {metrics.loc['money_drawdown_pct']:.2f}%",
        f"          Ann Wallet SR: {metrics.loc['wallet_sharpe_ann']:+.2f} | Sortino: {metrics.loc['wallet_sortino_ann']:+.2f} | Calmar: {metrics.loc['calmar_ratio']:.2f} | WinRate: {metrics.loc['win_rate_pct']:.1f}%",
        f"SCIENCE : Val CORR={metrics.loc['validation_corr']:+.4f} | Lo-SR={metrics.loc['validation_lo_sharpe']:+.3f} (Ann {float(metrics.loc['validation_lo_sharpe']) * np.sqrt(52.0):+.2f}) | Lo-PSR={metrics.loc['validation_psr_lo']:.4f} | Lo-DSR={metrics.loc['validation_dsr_lo']:.4f}",
        f"          Stability={metrics.loc['stability_verdict']} | Benchmark Alpha-Beta={metrics.loc['alpha_beta_verdict']}",
    ])
    if attribution is not None:
        lines.append(
            f"WATERFALL: £{attribution['start_capital_gbp']:,.0f} + CORR £{attribution['corr_linear_gbp']:+,.2f} "
            f"+ MMC/BMC £{attribution['mmc_linear_gbp']:+,.2f} + Comp/Clip £{attribution['compounding_and_clip_gbp']:+,.2f} "
            f"+ Churn £{attribution['churn_impact_gbp']:+,.2f} + Fric £{attribution['friction_impact_gbp']:+,.2f} = £{attribution['end_capital_gbp']:,.2f}"
        )
    if bool(metrics.loc["cagr_sanity_flag"]):
        lines.append(f"WARNING : {metrics.loc['cagr_sanity_note']}")
    lines.append("=" * 94)
    return lines


def build_executive_decision_card(
    comparison_df: pd.DataFrame,
    *,
    best_variant_name: str,
    winner_pnl: Optional[Mapping[str, Any]] = None,
    headline_basis: StakingBasis = DEFAULT_HEADLINE_STAKING_BASIS,
    attribution: Optional[Mapping[str, Any]] = None,
    alpha_beta: Optional[Mapping[str, Any]] = None,
    stability: Optional[Mapping[str, Any]] = None,
    live_round_config: Optional[Mapping[str, Any]] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Controller building and printing the plain-English GO / CAUTION / NO-GO Executive Decision Card."""
    metrics = build_decision_metrics_series(
        comparison_df,
        best_variant_name,
        winner_pnl=winner_pnl,
        alpha_beta=alpha_beta,
        stability=stability,
    )
    verdict, verdict_reason = classify_decision_verdict(metrics)
    card_text = "\n".join(
        format_decision_card_lines(
            best_variant_name=best_variant_name,
            verdict=verdict,
            verdict_reason=verdict_reason,
            headline_basis=headline_basis,
            metrics=metrics,
            attribution=attribution,
            live_round_config=live_round_config,
        )
    )
    if verbose:
        print(card_text)
    return {
        "verdict": verdict,
        "verdict_reason": verdict_reason,
        "card_text": card_text,
        "end_capital": round(float(metrics.loc["end_capital"]), 2),
        "cagr_pct": round(float(metrics.loc["cagr_pct"]), 2),
        "risk_free_end_capital_gbp": round(float(metrics.loc["risk_free_end_capital_gbp"]), 2),
        "excess_over_risk_free_gbp": round(float(metrics.loc["excess_over_risk_free_gbp"]), 2),
        "cagr_sanity_flag": bool(metrics.loc["cagr_sanity_flag"]),
    }


def _clean_param_display_name(raw_name: str) -> str:
    """Format a GridSearchCV/BayesSearchCV param key (`param_estimator__...`) into a compact label."""
    name = str(raw_name)
    if name.startswith("param_"):
        name = name[len("param_"):]
    if name.startswith("estimator__"):
        name = name[len("estimator__"):]
    if name.startswith("extractor__"):
        return "ext: " + name[len("extractor__"):]
    return name


def _format_param_category_value(val: Any) -> str:
    """Convert any categorical hyperparameter value (including None, bool, list, tuple) to a stable label."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "None"
    if isinstance(val, (list, tuple)):
        return "[" + ", ".join(str(x) for x in val) + "]"
    return str(val)


def _is_numeric_param_series(values: Sequence[Any]) -> bool:
    """Return True if all non-null values in a parameter column are numeric scalars (excluding bool)."""
    non_null = [v for v in values if v is not None and not (isinstance(v, float) and np.isnan(v))]
    if len(non_null) < 3:
        return False
    for v in non_null:
        if isinstance(v, (bool, np.bool_)):
            return False
        if not isinstance(v, (int, float, np.integer, np.floating)):
            return False
    return True


def _extract_cv_results_dataframe(raw_obj: Any) -> Optional[pd.DataFrame]:
    """Normalize a CV results object (DataFrame, dict, or search estimator with `cv_results_`) into a DataFrame."""
    if raw_obj is None:
        return None
    if isinstance(raw_obj, pd.DataFrame):
        return raw_obj.copy()
    if isinstance(raw_obj, Mapping):
        if "cv_results_" in raw_obj and raw_obj["cv_results_"] is not None:
            return pd.DataFrame(raw_obj["cv_results_"])
        if "mean_test_score" in raw_obj:
            return pd.DataFrame(raw_obj)
        return None
    cv_attr = getattr(raw_obj, "cv_results_", None)
    if cv_attr is not None:
        return pd.DataFrame(cv_attr)
    return None


def _build_candidate_score_rows(
    model_name: str,
    valid_scores: np.ndarray,
    valid_times: np.ndarray,
    ranks: np.ndarray,
) -> List[Dict[str, Any]]:
    """Convert aligned candidate score/time/percentile arrays into flat per-candidate dicts."""
    rows: List[Dict[str, Any]] = []
    for i in range(len(valid_scores)):
        rows.append({
            "model": str(model_name),
            "score": float(valid_scores[i]),
            "fit_time_s": float(valid_times[i]) if np.isfinite(valid_times[i]) else float(np.nan),
            "score_percentile": float(ranks[i]),
        })
    return rows


def _summarize_numeric_param_effect(
    model_name: str,
    param_col: str,
    raw_vals: Sequence[Any],
    valid_scores: np.ndarray,
    valid_times: np.ndarray,
) -> Optional[Dict[str, Any]]:
    """Compute Spearman rank correlation of one numeric searched parameter with CV score and fit time."""
    num_vals = np.asarray([float(v) if v is not None else np.nan for v in raw_vals], dtype=np.float64)
    fin = np.isfinite(num_vals)
    if int(np.sum(fin)) < 3 or len(np.unique(num_vals[fin])) < 2:
        return None
    rho_s = float(pd.Series(num_vals[fin]).corr(pd.Series(valid_scores[fin]), method="spearman"))
    fin_t = fin & np.isfinite(valid_times)
    rho_t = (
        float(pd.Series(num_vals[fin_t]).corr(pd.Series(valid_times[fin_t]), method="spearman"))
        if int(np.sum(fin_t)) >= 3 and len(np.unique(num_vals[fin_t])) >= 2
        else float(np.nan)
    )
    if np.isfinite(rho_s) and rho_s >= 0.35:
        reading = "helped as it rose"
    elif np.isfinite(rho_s) and rho_s <= -0.35:
        reading = "hurt as it rose"
    else:
        reading = "no clear effect"
    return {
        "model": str(model_name),
        "parameter": str(param_col).replace("param_", "", 1),
        "display_name": _clean_param_display_name(str(param_col)),
        "param_type": "numeric",
        "n_candidates": int(np.sum(fin)),
        "score_spearman_rho": round(rho_s, 4) if np.isfinite(rho_s) else float(np.nan),
        "time_spearman_rho": round(rho_t, 4) if np.isfinite(rho_t) else float(np.nan),
        "best_value": "", "best_mean_score": float(np.nan), "best_count": 0, "best_mean_time_s": float(np.nan),
        "worst_value": "", "worst_mean_score": float(np.nan), "worst_count": 0, "worst_mean_time_s": float(np.nan),
        "score_spread": float(np.nan), "best_pct": float(np.nan), "worst_pct": float(np.nan),
        "value_range": f"{float(np.min(num_vals[fin])):.4g} to {float(np.max(num_vals[fin])):.4g}",
        "reading": reading,
    }


def _summarize_categorical_param_effect(
    model_name: str,
    param_col: str,
    raw_vals: Sequence[Any],
    valid_scores: np.ndarray,
    valid_times: np.ndarray,
    ranks: np.ndarray,
) -> Optional[Dict[str, Any]]:
    """Compare best vs worst levels of one categorical/extractor searched parameter."""
    cat_labels = [_format_param_category_value(v) for v in raw_vals]
    unique_cats = sorted(set(cat_labels))
    if len(unique_cats) < 2:
        return None
    cat_stats: List[Tuple[str, float, float, float, int]] = []
    for cat in unique_cats:
        idx_list = [idx for idx, lbl in enumerate(cat_labels) if lbl == cat]
        cat_times = valid_times[idx_list]
        fin_ct = cat_times[np.isfinite(cat_times)]
        mean_t = float(np.mean(fin_ct)) if len(fin_ct) > 0 else float(np.nan)
        cat_stats.append((cat, float(np.mean(valid_scores[idx_list])), float(np.mean(ranks[idx_list])), mean_t, len(idx_list)))
    cat_stats.sort(key=itemgetter(1))
    worst_cat, worst_sc, worst_pct, worst_t, worst_n = cat_stats[0]
    best_cat, best_sc, best_pct, best_t, best_n = cat_stats[-1]
    spread = best_sc - worst_sc
    score_std = max(float(np.std(valid_scores)), 1e-12)
    reading = "choice mattered" if (spread >= 0.5 * score_std or spread >= 0.002) else "little difference"
    return {
        "model": str(model_name),
        "parameter": str(param_col).replace("param_", "", 1),
        "display_name": _clean_param_display_name(str(param_col)),
        "param_type": "categorical",
        "n_candidates": len(valid_scores),
        "score_spearman_rho": float(np.nan), "time_spearman_rho": float(np.nan),
        "best_value": best_cat, "best_mean_score": round(best_sc, 5), "best_count": int(best_n),
        "best_mean_time_s": round(best_t, 1) if np.isfinite(best_t) else float(np.nan),
        "worst_value": worst_cat, "worst_mean_score": round(worst_sc, 5), "worst_count": int(worst_n),
        "worst_mean_time_s": round(worst_t, 1) if np.isfinite(worst_t) else float(np.nan),
        "score_spread": round(spread, 5), "best_pct": round(best_pct, 4), "worst_pct": round(worst_pct, 4),
        "value_range": f"{len(unique_cats)} levels",
        "reading": reading,
    }


def _summarize_single_model_hyperparams(
    model_name: str,
    cv_df: pd.DataFrame,
    score_col: str,
    time_col: str,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Analyze every searched hyperparameter in one model's CV results DataFrame."""
    if score_col not in cv_df.columns or len(cv_df) == 0:
        return [], []
    scores = pd.to_numeric(cv_df[score_col], errors="coerce").to_numpy(dtype=np.float64)
    times = (
        pd.to_numeric(cv_df[time_col], errors="coerce").to_numpy(dtype=np.float64)
        if time_col in cv_df.columns
        else np.full(len(cv_df), np.nan, dtype=np.float64)
    )
    valid_mask = np.isfinite(scores)
    if int(np.sum(valid_mask)) == 0:
        return [], []

    valid_scores = scores[valid_mask]
    valid_times = times[valid_mask]
    ranks = pd.Series(valid_scores).rank(pct=True).to_numpy(dtype=np.float64)
    cand_rows = _build_candidate_score_rows(model_name, valid_scores, valid_times, ranks)

    effect_rows: List[Dict[str, Any]] = []
    for p_col in [c for c in cv_df.columns if str(c).startswith("param_")]:
        raw_vals = cv_df.loc[valid_mask, p_col].tolist()
        if _is_numeric_param_series(raw_vals):
            row = _summarize_numeric_param_effect(model_name, str(p_col), raw_vals, valid_scores, valid_times)
        else:
            row = _summarize_categorical_param_effect(model_name, str(p_col), raw_vals, valid_scores, valid_times, ranks)
        if row is not None:
            effect_rows.append(row)
    return effect_rows, cand_rows


def _resolve_cv_tables_from_input(cv_results_by_model: Mapping[str, Any]) -> Tuple[Dict[str, pd.DataFrame], Dict[str, pd.DataFrame]]:
    """Unwrap either a `{model: cv_df}` dict or a `cv_analysis_artifacts` bundle into `(param_tables, timing_tables)`."""
    if not isinstance(cv_results_by_model, Mapping):
        return {}, {}
    artifact_keys = {"top_candidates", "timing_records", "saved_csv_paths", "trial_stats"}
    if artifact_keys.intersection(cv_results_by_model.keys()):
        param_tables: Dict[str, pd.DataFrame] = {}
        saved_paths = cv_results_by_model.get("saved_csv_paths", {})
        if isinstance(saved_paths, Mapping):
            for m_name, p_val in saved_paths.items():
                p_obj = Path(p_val)
                if p_obj.is_file():
                    try:
                        loaded = pd.read_csv(p_obj)
                        if not loaded.empty:
                            param_tables[str(m_name)] = loaded
                    except (OSError, pd.errors.EmptyDataError):
                        pass
        top_cands = cv_results_by_model.get("top_candidates", {})
        if isinstance(top_cands, Mapping):
            for m_name, raw_obj in top_cands.items():
                if str(m_name) not in param_tables:
                    df = _extract_cv_results_dataframe(raw_obj)
                    if df is not None and not df.empty:
                        param_tables[str(m_name)] = df
        timing_tables: Dict[str, pd.DataFrame] = {}
        t_recs = cv_results_by_model.get("timing_records", {})
        if isinstance(t_recs, Mapping):
            for m_name, raw_obj in t_recs.items():
                df = _extract_cv_results_dataframe(raw_obj)
                if df is not None and not df.empty:
                    timing_tables[str(m_name)] = df
        for m_name, df in param_tables.items():
            if m_name not in timing_tables or len(df) > len(timing_tables[m_name]):
                timing_tables[m_name] = df
        return param_tables, timing_tables

    direct_tables: Dict[str, pd.DataFrame] = {}
    for m_name, raw_obj in cv_results_by_model.items():
        df = _extract_cv_results_dataframe(raw_obj)
        if df is not None and not df.empty:
            direct_tables[str(m_name)] = df
    return direct_tables, direct_tables


def build_hyperparam_effect_summary(
    cv_results_by_model: Mapping[str, Any],
    *,
    score_col: str = "mean_test_score",
    time_col: str = "mean_fit_time",
) -> Dict[str, pd.DataFrame]:
    """Build parameter sensitivity (Spearman rho & categorical best/worst) and candidate timing tables."""
    param_tables, timing_tables = _resolve_cv_tables_from_input(cv_results_by_model)
    all_effects: List[Dict[str, Any]] = []
    all_cands: List[Dict[str, Any]] = []
    for model_name, cv_df in param_tables.items():
        eff_rows, _ = _summarize_single_model_hyperparams(
            str(model_name), cv_df, score_col=score_col, time_col=time_col
        )
        all_effects.extend(eff_rows)
    for model_name, t_df in timing_tables.items():
        _, cand_rows = _summarize_single_model_hyperparams(
            str(model_name), t_df, score_col=score_col, time_col=time_col
        )
        all_cands.extend(cand_rows)

    summary_df = pd.DataFrame(all_effects)
    candidates_df = pd.DataFrame(all_cands)
    if summary_df.empty:
        return {
            "summary_df": summary_df,
            "numeric_df": pd.DataFrame(),
            "categorical_df": pd.DataFrame(),
            "candidates_df": candidates_df,
        }
    numeric_df = summary_df.loc[summary_df["param_type"] == "numeric"].copy()
    if not numeric_df.empty:
        numeric_df["abs_rho"] = numeric_df["score_spearman_rho"].abs()
        numeric_df = numeric_df.sort_values("abs_rho", ascending=False).drop(columns=["abs_rho"]).reset_index(drop=True)
    categorical_df = summary_df.loc[summary_df["param_type"] == "categorical"].copy()
    if not categorical_df.empty:
        categorical_df = categorical_df.sort_values("score_spread", ascending=False).reset_index(drop=True)
    return {
        "summary_df": summary_df.reset_index(drop=True),
        "numeric_df": numeric_df,
        "categorical_df": categorical_df,
        "candidates_df": candidates_df.reset_index(drop=True),
    }


def build_per_round_live_economics_table(
    headline_corr: float,
    *,
    total_capital: float = DEFAULT_START_CAPITAL_GBP,
    daily_concurrent_rounds: float = CLASSIC_DAILY_CONCURRENT_ROUNDS,
    corr_multiplier: float = 8.0,
    payout_factor: float = 1.0,
    rounds_per_year: int = 52,
    retention_scenarios: Sequence[Tuple[str, float]] = (
        ("NCORR holds at 100% of validation, NMMC zero", 1.0),
        ("NCORR halves live (50% retention)", 0.5),
        ("NCORR at 33% live retention", 1.0 / 3.0),
    ),
) -> pd.DataFrame:
    """Build a plain-English per-live-round (£/round & 52-round gross) scenario table at R=64 daily deployment."""
    cap = max(0.0, float(total_capital))
    r_daily = max(1.0, float(daily_concurrent_rounds))
    stake_per_round = cap / r_daily
    corr_val = float(headline_corr) if np.isfinite(headline_corr) else 0.0
    mult = float(corr_multiplier) * float(payout_factor)
    rows: List[Dict[str, Any]] = []
    for label, frac in retention_scenarios:
        eff_corr = corr_val * float(frac)
        round_ret = float(np.clip(mult * eff_corr, -1.0, 2.0))
        per_round_gbp = stake_per_round * round_ret
        annual_gbp = per_round_gbp * float(rounds_per_year)
        rows.append({
            "live_scenario": f"{label} ({eff_corr:+.4f})",
            "stake_per_round_gbp": round(stake_per_round, 2),
            "per_round_gbp": round(per_round_gbp, 2),
            "annual_52_rounds_gross_gbp": round(annual_gbp, 2),
        })
    rows.append({
        "live_scenario": "Worst-case bad round (-100% round burn cap)",
        "stake_per_round_gbp": round(stake_per_round, 2),
        "per_round_gbp": round(-stake_per_round, 2),
        "annual_52_rounds_gross_gbp": float(np.nan),
    })
    return pd.DataFrame(rows)

