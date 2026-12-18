"""quant_utils.py — Unified AFML statistical validation & Numerai staking risk diagnostics.

Combines:
  - López de Prado AFML validation (Purged/CPCV splits, Lo-adjusted Sharpe, PSR/DSR, MinTRL,
    ONC clustering, PBO/CSCV, Drawdown/TuW, HHI, Strategy Risk, Neutralization, Clustered MDA).
  - Staking risk & quantitative signal diagnostics (R1399 5-submission neutralized churn, Kadane
    burn streaks, Markov & causal market regimes, fat-tail VaR/CVaR stress suite, cash-buffer
    stake sizing, importance-sampled rare drawdowns, finite-difference sensitivities,
    statsmodels OLS benchmark Alpha-Beta, cross-model stress diversification, and
    pandas EWM steady-state causal Kalman edge stability).
"""

from __future__ import annotations

import gc
import importlib
import warnings
from collections.abc import Mapping as MappingABC
from dataclasses import dataclass, fields as dataclass_fields, replace as dataclass_replace
from itertools import combinations
from math import comb
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import statsmodels.api as sm
from numerai_tools.scoring import numerai_corr, sharpe_ratio as numerai_sharpe_ratio
from scipy import optimize, stats
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.covariance import LedoitWolf
from sklearn.metrics import silhouette_samples

try:
    from config import (
        CLASSIC_CONCURRENT_ROUNDS,
        CLASSIC_SETTLEMENT_ROUNDS,
        DEFAULT_HEADLINE_STAKING_BASIS,
        DEFAULT_START_CAPITAL_GBP,
        StakingBasis,
    )
except ImportError:
    from .config import (
        CLASSIC_CONCURRENT_ROUNDS,
        CLASSIC_SETTLEMENT_ROUNDS,
        DEFAULT_HEADLINE_STAKING_BASIS,
        DEFAULT_START_CAPITAL_GBP,
        StakingBasis,
    )


def get_staking_utils_module() -> Any:
    """Resolve `utils` lazily via `importlib` so `utils` can import `quant_utils` cleanly at module load."""
    try:
        return importlib.import_module("utils")
    except ImportError:
        return importlib.import_module(".utils", package=__package__)


# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------

def _clean_1d_finite(values: Any) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64).ravel()
    return arr[np.isfinite(arr)]


def _safe_sharpe(arr: np.ndarray) -> float:
    if len(arr) < 2 or float(np.std(arr)) <= 1e-12:
        return 0.0
    val = float(numerai_sharpe_ratio(pd.Series(arr, dtype=np.float64)))
    return val if np.isfinite(val) else 0.0


def _is_const_1d(arr: np.ndarray) -> bool:
    if len(arr) < 2:
        return True
    if bool(np.all(arr == arr[0])):
        return True
    return float(np.std(arr)) <= 1e-12


def _gauss_rank_1d(arr: np.ndarray) -> np.ndarray:
    """Rank-normalize a 1D array to standard normal scores using mid-ranks."""
    n = len(arr)
    if n < 2:
        return np.zeros(n, dtype=np.float64)
    ranks = stats.rankdata(arr, method="average")
    u = np.clip((ranks - 0.5) / float(n), 1e-6, 1.0 - 1e-6)
    return stats.norm.ppf(u).astype(np.float64, copy=False)


# ---------------------------------------------------------------------------
# 1. Train/Validation Purging & AFML Cross-Validation Splitters
# ---------------------------------------------------------------------------

def purge_train_before_validation(
    X_train: pd.DataFrame,
    y_train: Any,
    train_eras: Any,
    validation_eras: Any,
    *,
    target_horizon_eras: int = 12,
    buffer_eras: int = 0,
    min_keep_eras: int = 1,
) -> Tuple[pd.DataFrame, Any, pd.Series, Dict[str, Any]]:
    """Purge trailing training eras whose target settlement overlaps the start of validation (AFML Ch. 7.4.1).

    An observation in era `e` with label horizon `H = target_horizon_eras` resolves at `e + H`.
    To prevent label overlap with `min_val_era = min(validation_eras)`, retains only training eras
    satisfying `e <= min_val_era - H - buffer_eras`.

    Returns `(X_purged, y_purged, eras_purged, purge_info)`.
    """
    train_era_arr = np.asarray(train_eras, dtype=np.int64).ravel()
    val_era_arr = np.asarray(validation_eras, dtype=np.int64).ravel()
    horizon = max(0, int(target_horizon_eras))
    buf = max(0, int(buffer_eras))

    if len(train_era_arr) == 0 or len(val_era_arr) == 0 or (horizon + buf) <= 0:
        era_s = pd.Series(train_era_arr, index=X_train.index) if isinstance(X_train, pd.DataFrame) else pd.Series(train_era_arr)
        return X_train, y_train, era_s, {
            "n_eras_before": int(len(np.unique(train_era_arr))),
            "n_eras_after": int(len(np.unique(train_era_arr))),
            "n_eras_purged": 0,
            "cutoff_era": None,
            "min_val_era": int(np.min(val_era_arr)) if len(val_era_arr) else None,
        }

    unique_train_eras = np.sort(np.unique(train_era_arr))
    min_val_era = int(np.min(val_era_arr))
    cutoff_era = min_val_era - horizon - buf
    keep_mask = train_era_arr <= cutoff_era
    kept_eras = unique_train_eras[unique_train_eras <= cutoff_era]

    if len(kept_eras) < max(1, int(min_keep_eras)):
        # Safety fallback on tiny synthetic unit-test panels where horizon exceeds training span
        fallback_eras = unique_train_eras[: max(1, min(len(unique_train_eras), int(min_keep_eras)))]
        keep_mask = np.isin(train_era_arr, fallback_eras)
        kept_eras = fallback_eras

    n_purged = int(len(unique_train_eras) - len(kept_eras))
    if isinstance(X_train, pd.DataFrame):
        X_out = X_train.loc[keep_mask]
    else:
        X_out = np.asarray(X_train)[keep_mask]

    if isinstance(y_train, pd.Series):
        y_out: Any = y_train.loc[keep_mask]
    elif isinstance(y_train, pd.DataFrame):
        y_out = y_train.loc[keep_mask]
    else:
        y_out = np.asarray(y_train)[keep_mask]

    if isinstance(train_eras, pd.Series):
        eras_out = train_eras.loc[keep_mask]
    else:
        eras_out = pd.Series(train_era_arr[keep_mask], index=X_out.index if isinstance(X_out, pd.DataFrame) else None)

    info = {
        "n_eras_before": int(len(unique_train_eras)),
        "n_eras_after": int(len(kept_eras)),
        "n_eras_purged": n_purged,
        "cutoff_era": int(cutoff_era),
        "min_val_era": int(min_val_era),
        "max_kept_train_era": int(kept_eras[-1]) if len(kept_eras) else None,
    }
    return X_out, y_out, eras_out, info


class PurgedEraKFold:
    """Purged & Embargoed K-Fold CV grouped strictly by era value (AFML Ch. 7.4).

    Splits unique sorted eras into `n_splits` contiguous folds. For each test fold `[t_min, t_max]`:
      - Purges training eras in `(t_min - purge_eras, t_min)` whose target horizon overlaps the test fold.
      - Embargoes training eras in `(t_max, t_max + eff_embargo]` immediately following the test fold,
        where `eff_embargo = max(embargo_eras, ceil(embargo_pct * n_unique_eras))`.
    """

    def __init__(
        self,
        n_splits: int = 5,
        purge_eras: int = 12,
        embargo_eras: int = 0,
        embargo_pct: float = 0.01,
        allow_unpurged_fallback: bool = True,
    ):
        if int(n_splits) < 2:
            raise ValueError(f"n_splits must be >= 2, got {n_splits!r}.")
        self.n_splits = int(n_splits)
        self.purge_eras = max(0, int(purge_eras))
        self.embargo_eras = max(0, int(embargo_eras))
        self.embargo_pct = max(0.0, float(embargo_pct))
        self.allow_unpurged_fallback = bool(allow_unpurged_fallback)

    def get_n_splits(self, X: Any = None, y: Any = None, groups: Any = None) -> int:
        return self.n_splits

    def split(
        self,
        X: Any,
        y: Any = None,
        groups: Optional[Any] = None,
    ) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        if groups is None:
            if isinstance(X, pd.DataFrame) and "era" in X.columns:
                era_arr = pd.to_numeric(X["era"], errors="coerce").fillna(1).to_numpy(dtype=np.int64)
            else:
                raise ValueError("PurgedEraKFold.split requires `groups` (eras) or an 'era' column in X.")
        else:
            era_arr = np.asarray(groups, dtype=np.int64).ravel()

        unique_eras = np.sort(np.unique(era_arr))
        n_eras = len(unique_eras)
        if n_eras < self.n_splits:
            raise ValueError(f"Cannot split {n_eras} unique eras into {self.n_splits} folds.")

        eff_embargo = max(self.embargo_eras, int(np.ceil(self.embargo_pct * float(n_eras))))
        era_span_step = int(np.median(np.diff(unique_eras))) if n_eras >= 2 else 1
        eff_embargo_span = eff_embargo * max(1, era_span_step) if (self.embargo_eras == 0 and self.embargo_pct > 0.0) else eff_embargo

        fold_era_blocks = np.array_split(unique_eras, self.n_splits)
        row_indices = np.arange(len(era_arr), dtype=np.int64)

        for test_eras in fold_era_blocks:
            if len(test_eras) == 0:
                continue
            t_min = int(test_eras[0])
            t_max = int(test_eras[-1])
            test_mask = (era_arr >= t_min) & (era_arr <= t_max)

            # Purge training eras strictly before test_eras whose [e, e + purge_eras] overlaps t_min
            # Strictly settled iff e + purge_eras <= t_min  <=>  e <= t_min - purge_eras
            before_ok = era_arr <= (t_min - self.purge_eras)
            # Embargo training eras immediately after t_max (and also require non-overlap after t_max)
            after_gap = max(self.purge_eras, eff_embargo_span)
            after_ok = era_arr > (t_max + after_gap)
            train_mask = (~test_mask) & (before_ok | after_ok)

            if not np.any(train_mask):
                if not self.allow_unpurged_fallback:
                    raise ValueError(
                        f"PurgedEraKFold [{t_min}..{t_max}]: purge/embargo ({self.purge_eras}/{eff_embargo_span}) "
                        "left no training eras and allow_unpurged_fallback=False."
                    )
                # Fallback if purge/embargo exceeds tiny synthetic panel: relax embargo first
                warnings.warn(
                    f"PurgedEraKFold [{t_min}..{t_max}]: purge/embargo ({self.purge_eras}/{eff_embargo_span}) "
                    "left no training eras; relaxing embargo.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                train_mask = (~test_mask) & ((era_arr <= (t_min - self.purge_eras)) | (era_arr > t_max))
            if not np.any(train_mask):
                if not self.allow_unpurged_fallback:
                    raise ValueError(
                        f"PurgedEraKFold [{t_min}..{t_max}]: purge ({self.purge_eras}) consumed all training eras "
                        "and allow_unpurged_fallback=False."
                    )
                warnings.warn(
                    f"PurgedEraKFold [{t_min}..{t_max}]: purge ({self.purge_eras}) consumed all training eras; "
                    "falling back to unpurged ~test_mask.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                train_mask = ~test_mask

            yield row_indices[train_mask], row_indices[test_mask]


class CombinatorialPurgedEraCV:
    """Combinatorial Purged Cross-Validation (CPCV; AFML Ch. 12.4) grouped strictly by era.

    Divides unique eras into `n_groups` contiguous blocks and generates all `C(n_groups, n_test_groups)`
    train/test splits with purging before every test block and embargoing after every test block.
    Supports exact reconstruction of all `phi(N, k) = (k / N) * C(N, k)` complete chronological backtest paths.
    """

    def __init__(
        self,
        n_groups: int = 6,
        n_test_groups: int = 2,
        purge_eras: int = 12,
        embargo_eras: int = 0,
        embargo_pct: float = 0.01,
        allow_unpurged_fallback: bool = True,
    ):
        n_g = int(n_groups)
        n_t = int(n_test_groups)
        if n_g < 3:
            raise ValueError(f"n_groups must be >= 3, got {n_groups!r}.")
        if not (1 <= n_t < n_g):
            raise ValueError(f"n_test_groups must satisfy 1 <= n_test_groups < n_groups, got {n_t} / {n_g}.")
        self.n_groups = n_g
        self.n_test_groups = n_t
        self.purge_eras = max(0, int(purge_eras))
        self.embargo_eras = max(0, int(embargo_eras))
        self.embargo_pct = max(0.0, float(embargo_pct))
        self.allow_unpurged_fallback = bool(allow_unpurged_fallback)

    @property
    def n_splits(self) -> int:
        return int(comb(self.n_groups, self.n_test_groups))

    @property
    def n_paths(self) -> int:
        """Number of complete backtest paths phi[N, k] = (k / N) * C(N, k) (AFML Eq. 12.1)."""
        return int((self.n_test_groups * comb(self.n_groups, self.n_test_groups)) // self.n_groups)

    def get_n_splits(self, X: Any = None, y: Any = None, groups: Any = None) -> int:
        return self.n_splits

    def get_test_group_combinations(self) -> List[Tuple[int, ...]]:
        return list(combinations(range(self.n_groups), self.n_test_groups))

    def split(
        self,
        X: Any,
        y: Any = None,
        groups: Optional[Any] = None,
    ) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        if groups is None:
            if isinstance(X, pd.DataFrame) and "era" in X.columns:
                era_arr = pd.to_numeric(X["era"], errors="coerce").fillna(1).to_numpy(dtype=np.int64)
            else:
                raise ValueError("CombinatorialPurgedEraCV.split requires `groups` (eras) or an 'era' column in X.")
        else:
            era_arr = np.asarray(groups, dtype=np.int64).ravel()

        unique_eras = np.sort(np.unique(era_arr))
        n_eras = len(unique_eras)
        if n_eras < self.n_groups:
            raise ValueError(f"Cannot partition {n_eras} unique eras into {self.n_groups} CPCV groups.")

        eff_embargo = max(self.embargo_eras, int(np.ceil(self.embargo_pct * float(n_eras))))
        era_span_step = int(np.median(np.diff(unique_eras))) if n_eras >= 2 else 1
        eff_embargo_span = eff_embargo * max(1, era_span_step) if (self.embargo_eras == 0 and self.embargo_pct > 0.0) else eff_embargo
        after_gap = max(self.purge_eras, eff_embargo_span)

        group_blocks = np.array_split(unique_eras, self.n_groups)
        self.group_blocks_ = [np.asarray(b, dtype=np.int64) for b in group_blocks]
        row_indices = np.arange(len(era_arr), dtype=np.int64)

        for test_combo in self.get_test_group_combinations():
            test_mask = np.zeros(len(era_arr), dtype=bool)
            excluded_train = np.zeros(len(era_arr), dtype=bool)

            for g_idx in test_combo:
                g_eras = self.group_blocks_[g_idx]
                if len(g_eras) == 0:
                    continue
                t_min = int(g_eras[0])
                t_max = int(g_eras[-1])
                in_test = (era_arr >= t_min) & (era_arr <= t_max)
                test_mask |= in_test
                excluded_train |= in_test
                # Purge immediately preceding eras whose target settles inside test block
                excluded_train |= (era_arr > (t_min - self.purge_eras)) & (era_arr < t_min)
                # Embargo immediately following eras
                excluded_train |= (era_arr > t_max) & (era_arr <= (t_max + after_gap))

            train_mask = ~excluded_train
            if not np.any(train_mask):
                if not self.allow_unpurged_fallback:
                    raise ValueError(
                        f"CombinatorialPurgedEraCV: purge/embargo ({self.purge_eras}/{after_gap}) "
                        "consumed all training eras and allow_unpurged_fallback=False."
                    )
                warnings.warn(
                    f"CombinatorialPurgedEraCV: purge/embargo ({self.purge_eras}/{after_gap}) "
                    "consumed all training eras; falling back to unpurged ~test_mask.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                train_mask = ~test_mask
            yield row_indices[train_mask], row_indices[test_mask]

    def reconstruct_backtest_paths(
        self,
        split_era_corrs: Sequence[pd.Series],
        eras: Any,
    ) -> Dict[str, Any]:
        """Reconstruct all `phi(N, k)` complete chronological backtest paths from per-split test era CORRs."""
        combos = self.get_test_group_combinations()
        if len(split_era_corrs) != len(combos):
            raise ValueError(
                f"Expected {len(combos)} split era_corr Series for CPCV({self.n_groups}, {self.n_test_groups}), "
                f"got {len(split_era_corrs)}."
            )
        unique_eras = np.sort(np.unique(np.asarray(eras, dtype=np.int64).ravel()))
        group_blocks = [np.asarray(b, dtype=np.int64) for b in np.array_split(unique_eras, self.n_groups)]
        n_paths = self.n_paths

        # For each group g, track which path index receives the next split containing group g
        group_next_path = [0] * self.n_groups
        path_pieces: List[List[pd.Series]] = [[] for _ in range(n_paths)]

        for combo, era_s in zip(combos, split_era_corrs):
            s = pd.Series(era_s, dtype=np.float64)
            s_idx_int = pd.to_numeric(s.index, errors="coerce")
            for g_idx in combo:
                p_idx = group_next_path[g_idx]
                group_next_path[g_idx] += 1
                g_set = set(group_blocks[g_idx].tolist())
                mask = s_idx_int.isin(g_set)
                if bool(np.any(mask)):
                    path_pieces[p_idx].append(s.loc[mask])

        path_cols: Dict[str, pd.Series] = {}
        path_sharpes: List[float] = []
        path_means: List[float] = []
        for p_idx in range(n_paths):
            if path_pieces[p_idx]:
                combined = pd.concat(path_pieces[p_idx]).sort_index()
                combined = combined.loc[~combined.index.duplicated(keep="last")]
            else:
                combined = pd.Series(dtype=np.float64)
            path_cols[f"path_{p_idx}"] = combined
            arr = _clean_1d_finite(combined.to_numpy(dtype=np.float64))
            path_sharpes.append(_safe_sharpe(arr))
            path_means.append(float(np.mean(arr)) if len(arr) else 0.0)

        paths_df = pd.DataFrame(path_cols).sort_index()
        sr_arr = np.asarray(path_sharpes, dtype=np.float64)
        return {
            "paths_df": paths_df,
            "n_paths": n_paths,
            "path_sharpes": sr_arr,
            "path_means": np.asarray(path_means, dtype=np.float64),
            "mean_path_sharpe": float(np.mean(sr_arr)) if len(sr_arr) else 0.0,
            "median_path_sharpe": float(np.median(sr_arr)) if len(sr_arr) else 0.0,
            "std_path_sharpe": float(np.std(sr_arr, ddof=1)) if len(sr_arr) >= 2 else 0.0,
            "p05_path_sharpe": float(np.percentile(sr_arr, 5.0)) if len(sr_arr) else 0.0,
            "prob_positive_sharpe": float(np.mean(sr_arr > 0.0)) if len(sr_arr) else 0.0,
        }


def build_era_cv_splits(
    train_eras: Any,
    *,
    cv_strategy: str = "purged_kfold",
    n_splits: int = 5,
    cv_split: float = 0.8,
    target_horizon_eras: int = 12,
    embargo_eras: Optional[int] = None,
    embargo_pct: float = 0.01,
    cpcv_n_groups: int = 6,
    cpcv_n_test_groups: int = 2,
    window_mode: str = "expanding",
    sliding_eras: Optional[int] = None,
    allow_unpurged_fallback: bool = True,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Build strictly era-purged CV splits `(train_idx, test_idx)` for GridSearchCV / BayesSearchCV.

    Supports:
      - `'timeseries'`: Expanding or sliding chronological era splits with strict era-number horizon purging
        (`train_era <= test_start_era - target_horizon_eras`, immune to irregular downsampling).
        When `n_splits == 1`, creates one chronological holdout split at `cv_split`.
      - `'purged_kfold'`: AFML Ch. 7 Purged & Embargoed K-Fold across contiguous era blocks.
      - `'cpcv'`: AFML Ch. 12 Combinatorial Purged CV (`C(cpcv_n_groups, cpcv_n_test_groups)` splits).
    """
    era_arr = np.asarray(train_eras, dtype=np.int64).ravel()
    unique_eras = np.sort(np.unique(era_arr))
    n_unique = len(unique_eras)
    clean_strat = str(cv_strategy or "purged_kfold").strip().lower()
    horizon = max(0, int(target_horizon_eras))
    eff_embargo = max(0, int(embargo_eras)) if embargo_eras is not None else 0
    clean_window = str(window_mode or "expanding").strip().lower()
    if clean_window not in ("expanding", "sliding"):
        raise ValueError(f"Unsupported window_mode {window_mode!r}; expected 'expanding' or 'sliding'.")
    total_era_span = max(1, int(unique_eras[-1] - unique_eras[0])) if n_unique >= 2 else 1
    eff_sliding_span = max(1, int(sliding_eras)) if sliding_eras is not None else max(1, total_era_span // 2)

    if n_unique < 2:
        raise ValueError(f"Need at least 2 unique eras for CV splitting, got {n_unique}.")

    row_indices = np.arange(len(era_arr), dtype=np.int64)

    if clean_strat == "timeseries":
        k = max(1, int(n_splits))
        if k == 1:
            cutoff_pos = max(1, min(n_unique - 1, int(round(n_unique * float(cv_split)))))
            test_eras = unique_eras[cutoff_pos:]
            t_min = int(test_eras[0])
            train_mask = era_arr <= (t_min - horizon)
            if clean_window == "sliding":
                train_mask = train_mask & (era_arr >= (t_min - horizon - eff_sliding_span))
            if not np.any(train_mask):
                if not allow_unpurged_fallback:
                    raise ValueError(
                        f"build_era_cv_splits(timeseries, k=1): horizon ({horizon}) consumed all training eras "
                        "and allow_unpurged_fallback=False."
                    )
                warnings.warn(
                    f"build_era_cv_splits(timeseries, k=1): horizon ({horizon}) consumed all training eras; "
                    "falling back to era_arr < t_min.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                train_mask = era_arr < t_min
            test_mask = era_arr >= t_min
            return [(row_indices[train_mask], row_indices[test_mask])]

        eff_k = min(k, max(1, n_unique - 1))
        # Partition eras into (eff_k + 1) blocks; fold i trains on blocks 0..i (purged) and tests on block i+1
        blocks = np.array_split(unique_eras, eff_k + 1)
        splits: List[Tuple[np.ndarray, np.ndarray]] = []
        for i in range(eff_k):
            test_eras = blocks[i + 1]
            if len(test_eras) == 0:
                continue
            t_min = int(test_eras[0])
            t_max = int(test_eras[-1])
            test_mask = (era_arr >= t_min) & (era_arr <= t_max)
            train_mask = era_arr <= (t_min - horizon)
            if clean_window == "sliding":
                train_mask = train_mask & (era_arr >= (t_min - horizon - eff_sliding_span))
            if not np.any(train_mask):
                if not allow_unpurged_fallback:
                    raise ValueError(
                        f"build_era_cv_splits(timeseries): horizon ({horizon}) consumed all training eras "
                        "and allow_unpurged_fallback=False."
                    )
                warnings.warn(
                    f"build_era_cv_splits(timeseries, k=1): horizon ({horizon}) consumed all training eras; "
                    "falling back to era_arr < t_min.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                train_mask = era_arr < t_min
            if np.any(train_mask) and np.any(test_mask):
                splits.append((row_indices[train_mask], row_indices[test_mask]))
        if not splits:
            raise ValueError("Unable to construct non-empty timeseries CV splits.")
        return splits

    if clean_strat == "purged_kfold":
        eff_k = min(max(2, int(n_splits)), n_unique)
        splitter = PurgedEraKFold(
            n_splits=eff_k,
            purge_eras=horizon,
            embargo_eras=eff_embargo,
            embargo_pct=float(embargo_pct),
            allow_unpurged_fallback=bool(allow_unpurged_fallback),
        )
        return list(splitter.split(row_indices, groups=era_arr))

    if clean_strat == "cpcv":
        eff_g = min(max(3, int(cpcv_n_groups)), n_unique)
        eff_t = min(max(1, int(cpcv_n_test_groups)), eff_g - 1)
        splitter = CombinatorialPurgedEraCV(
            n_groups=eff_g,
            n_test_groups=eff_t,
            purge_eras=horizon,
            embargo_eras=eff_embargo,
            embargo_pct=float(embargo_pct),
            allow_unpurged_fallback=bool(allow_unpurged_fallback),
        )
        return list(splitter.split(row_indices, groups=era_arr))

    raise ValueError(
        f"Unsupported cv_strategy {cv_strategy!r}; expected 'timeseries', 'purged_kfold', or 'cpcv'."
    )


# ---------------------------------------------------------------------------
# 2. Per-Era Feature Neutralization & Feature Neutral Correlation (FNC)
# ---------------------------------------------------------------------------

def neutralize_predictions(
    predictions: Any,
    features_df: pd.DataFrame,
    *,
    eras: Optional[Any] = None,
    feature_columns: Optional[Sequence[str]] = None,
    proportion: float = 1.0,
    normalize: bool = True,
    max_neutralize_features: Optional[int] = None,
) -> np.ndarray:
    """Per-era OLS feature neutralization matching Numerai's canonical neutralization recipe.

    Within each era:
      1. Optionally Gaussian rank-normalizes `predictions` (`normalize=True`).
      2. Projects predictions onto `[features, 1]` via least-squares and subtracts
         `proportion * linear_exposure`.
      3. Rescales neutralized predictions to unit standard deviation.
    """
    preds = np.asarray(predictions, dtype=np.float64).ravel()
    n_rows = len(preds)
    if n_rows == 0:
        return np.empty(0, dtype=np.float64)
    prop = float(np.clip(float(proportion), 0.0, 1.0))

    forbidden = {"era", "date", "data_type", "id", "numerai_ticker", "week_no", "year_horizon", "target"}
    if feature_columns is not None:
        cols = [str(c) for c in feature_columns if str(c) in features_df.columns]
    else:
        cols = [
            str(c)
            for c in features_df.columns
            if str(c) not in forbidden and not str(c).startswith("target")
        ]

    if not cols or prop <= 1e-12:
        return preds.copy()

    if max_neutralize_features is not None and len(cols) > int(max_neutralize_features):
        # Select top-variance / top-correlated features with predictions to keep neutralization fast on 2,000+ features
        k_keep = max(1, int(max_neutralize_features))
        x_all = features_df[cols].to_numpy(dtype=np.float64, copy=False)
        x_all = np.nan_to_num(x_all, nan=2.0)
        p_c = preds - float(np.mean(preds))
        p_norm = float(np.linalg.norm(p_c))
        if p_norm > 1e-12:
            x_c = x_all - np.mean(x_all, axis=0)
            x_norm = np.linalg.norm(x_c, axis=0)
            abs_r = np.divide(np.abs(x_c.T @ p_c), np.maximum(x_norm * p_norm, 1e-12))
            top_idx = np.argsort(-abs_r, kind="stable")[:k_keep]
            cols = [cols[int(i)] for i in top_idx]
        else:
            cols = cols[:k_keep]

    X_mat = np.nan_to_num(features_df[cols].to_numpy(dtype=np.float64, copy=False), nan=2.0)
    era_arr = np.ones(n_rows, dtype=np.int64) if eras is None else np.asarray(eras).ravel()
    out = preds.copy()

    # Optional TensorFlow hardware-accelerated OLS solver (graceful fallback to NumPy)
    tf_mod = None
    if n_rows * len(cols) >= 25_000:
        try:
            tf_mod = get_staking_utils_module().get_tf_backend()
        except Exception:
            tf_mod = None

    # Group row indices by era using stable argsort
    order = np.argsort(era_arr, kind="stable")
    sorted_eras = era_arr[order]
    change = np.empty(n_rows, dtype=bool)
    change[0] = True
    if n_rows > 1:
        change[1:] = sorted_eras[1:] != sorted_eras[:-1]
    starts = np.flatnonzero(change)
    ends = np.append(starts[1:], n_rows)

    for s, e in zip(starts, ends):
        idx = order[s:e]
        y_e = preds[idx]
        if len(idx) < 3 or _is_const_1d(y_e):
            out[idx] = y_e
            continue
        scores = _gauss_rank_1d(y_e) if normalize else (y_e - float(np.mean(y_e)))
        X_e = X_mat[idx]
        # Center features and append intercept column for numerical stability
        X_e = X_e - np.mean(X_e, axis=0, keepdims=True)
        ones = np.ones((len(idx), 1), dtype=np.float64)
        design = np.hstack([X_e, ones])
        if tf_mod is not None and len(idx) * design.shape[1] >= 10_000:
            try:
                design_t = tf_mod.constant(design, dtype=tf_mod.float64)
                scores_t = tf_mod.constant(scores[:, None], dtype=tf_mod.float64)
                beta_t = tf_mod.linalg.lstsq(design_t, scores_t, fast=False)
                exposure = tf_mod.reshape(tf_mod.linalg.matmul(design_t, beta_t), [-1]).numpy()
                neutral = scores - prop * exposure
                del design_t, scores_t, beta_t
            except Exception:
                try:
                    beta, _, _, _ = np.linalg.lstsq(design, scores, rcond=None)
                    exposure = design @ beta
                    neutral = scores - prop * exposure
                except np.linalg.LinAlgError:
                    neutral = scores
        else:
            try:
                beta, _, _, _ = np.linalg.lstsq(design, scores, rcond=None)
                exposure = design @ beta
                neutral = scores - prop * exposure
            except np.linalg.LinAlgError:
                neutral = scores
        std_n = float(np.std(neutral))
        if std_n > 1e-12:
            neutral = (neutral - float(np.mean(neutral))) / std_n
        out[idx] = neutral

    return out


def compute_per_era_fnc(
    y_true: Any,
    y_pred: Any,
    features_df: pd.DataFrame,
    *,
    eras: Optional[Any] = None,
    feature_columns: Optional[Sequence[str]] = None,
    proportion: float = 1.0,
    max_neutralize_features: Optional[int] = 100,
) -> Dict[str, Any]:
    """Compute Feature Neutral Correlation (FNC): per-era `numerai_corr` after per-era OLS neutralization."""
    targets = np.asarray(y_true, dtype=np.float64).ravel()
    preds = np.asarray(y_pred, dtype=np.float64).ravel()
    if len(targets) != len(preds) or len(targets) != len(features_df):
        raise ValueError("y_true, y_pred, and features_df must have equal length.")

    neutral_preds = neutralize_predictions(
        preds,
        features_df,
        eras=eras,
        feature_columns=feature_columns,
        proportion=proportion,
        normalize=True,
        max_neutralize_features=max_neutralize_features,
    )
    era_arr = np.ones(len(targets), dtype=np.int64) if eras is None else np.asarray(eras).ravel()
    frame = pd.DataFrame({"era": era_arr, "target": targets, "prediction": neutral_preds})
    era_scores: Dict[Any, float] = {}
    for era_key, era_df in frame.groupby("era", sort=True):
        valid_df = era_df.dropna(subset=["target", "prediction"])
        if len(valid_df) < 3:
            era_scores[era_key] = 0.0
            continue
        t_a = valid_df["target"].to_numpy(dtype=np.float64, copy=False)
        p_a = valid_df["prediction"].to_numpy(dtype=np.float64, copy=False)
        if _is_const_1d(p_a) or _is_const_1d(t_a):
            era_scores[era_key] = 0.0
        else:
            val = float(numerai_corr(valid_df[["prediction"]], valid_df["target"])["prediction"])
            era_scores[era_key] = val if np.isfinite(val) else 0.0

    fnc_series = pd.Series(era_scores, dtype=np.float64, name="fnc")
    fnc_arr = _clean_1d_finite(fnc_series.to_numpy(dtype=np.float64))
    return {
        "fnc_mean": float(np.round(np.mean(fnc_arr), 4)) if len(fnc_arr) else 0.0,
        "fnc_sharpe": float(np.round(_safe_sharpe(fnc_arr), 4)),
        "fnc_era_corrs": fnc_series,
        "proportion": float(proportion),
    }


# ---------------------------------------------------------------------------
# 3. Sharpe Statistics: Lo (2002), PSR, MinTRL, ONC, Clustered DSR, PBO
# ---------------------------------------------------------------------------

def compute_lo_adjusted_sharpe(
    era_corrs: Any,
    max_lag: Optional[int] = None,
) -> Dict[str, float]:
    """Compute Lo (2002) autocorrelation-adjusted Sharpe ratio & effective sample size via Newey-West/Bartlett weights.

    Critical for Numerai's overlapping 60-day (`target`, 12-week overlap) eras where naive IID Sharpe
    overstates true statistical significance when per-era correlations exhibit positive serial autocorrelation.
    """
    arr = _clean_1d_finite(era_corrs)
    n_obs = len(arr)
    sr_raw = _safe_sharpe(arr)
    if n_obs < 4 or abs(sr_raw) <= 1e-12:
        return {
            "sr_raw": float(sr_raw),
            "sr_lo": float(sr_raw),
            "variance_inflation": 1.0,
            "n_eff": float(n_obs),
            "max_lag": 0.0,
        }

    q = int(max_lag) if max_lag is not None else min(12, max(1, int(np.floor(n_obs ** (1.0 / 3.0)))))
    q = min(max(1, q), n_obs - 2)
    centered = arr - float(np.mean(arr))
    denom = float(np.dot(centered, centered))
    if denom <= 1e-24:
        return {
            "sr_raw": float(sr_raw),
            "sr_lo": float(sr_raw),
            "variance_inflation": 1.0,
            "n_eff": float(n_obs),
            "max_lag": float(q),
        }

    eta = 1.0
    for lag in range(1, q + 1):
        rho_k = float(np.dot(centered[lag:], centered[:-lag]) / denom)
        bartlett_w = 1.0 - float(lag) / float(q + 1)
        eta += 2.0 * bartlett_w * rho_k

    # Clamp variance inflation strictly positive (and avoid spurious inflation below 0.25)
    eta = max(0.25, float(eta))
    sr_lo = float(sr_raw / np.sqrt(eta))
    n_eff = float(min(float(n_obs), float(n_obs) / max(eta, 1.0)))
    return {
        "sr_raw": float(sr_raw),
        "sr_lo": float(sr_lo),
        "variance_inflation": float(eta),
        "n_eff": float(n_eff),
        "max_lag": float(q),
    }


def _psr_moments(arr: np.ndarray) -> Tuple[float, float, float, float]:
    """Return `(sr_hat, skew_hat, kurt_pearson_hat, variance_factor)` using MLE sample moments.

    MLE moments (`bias=True`) guarantee Pearson's Cauchy-Schwarz inequality `kurt >= skew^2 + 1`,
    so `variance_factor = 1 - skew * sr + ((kurt - 1) / 4) * sr^2 >= (1 - skew*sr/2)^2 >= 0` ALWAYS.
    """
    sr_hat = _safe_sharpe(arr)
    skew_hat = float(stats.skew(arr, bias=True))
    if not np.isfinite(skew_hat):
        skew_hat = 0.0
    kurt_hat = float(stats.kurtosis(arr, fisher=False, bias=True))
    if not np.isfinite(kurt_hat):
        kurt_hat = 3.0
    # Enforce Cauchy-Schwarz bound numerically against floating-point drift
    kurt_hat = max(kurt_hat, (skew_hat ** 2) + 1.0)
    var_factor = 1.0 - skew_hat * sr_hat + ((kurt_hat - 1.0) / 4.0) * (sr_hat ** 2)
    var_factor = max(0.0, float(var_factor))
    return sr_hat, skew_hat, kurt_hat, var_factor


def compute_probabilistic_sharpe_ratio(
    era_corrs: Any,
    benchmark_sr: float = 0.0,
    *,
    adjust_autocorr: bool = False,
    max_lag: Optional[int] = None,
) -> float:
    """Compute the Probabilistic Sharpe Ratio (PSR; Bailey & López de Prado 2012; AFML Ch. 14.7.2).

    Uses MLE skewness and Pearson kurtosis (`bias=True`) per Bailey & López de Prado (2012) and Mertens (2002)
    so the asymptotic Sharpe variance factor `1 - skew*SR + ((kurt - 1)/4)*SR^2` is guaranteed non-negative.
    Optionally adjusts effective sample size for serial autocorrelation via Lo (2002) (`adjust_autocorr=True`).
    """
    arr = _clean_1d_finite(era_corrs)
    n_obs = len(arr)
    if n_obs < 3 or _is_const_1d(arr):
        return 0.0

    sr_hat, _, _, var_factor = _psr_moments(arr)
    bench = float(benchmark_sr)
    if adjust_autocorr:
        lo_info = compute_lo_adjusted_sharpe(arr, max_lag=max_lag)
        eff_t = max(2.0, float(lo_info["n_eff"]))
    else:
        eff_t = float(n_obs)

    if var_factor <= 1e-18:
        if sr_hat > bench + 1e-12:
            return 1.0
        if sr_hat < bench - 1e-12:
            return 0.0
        return 0.5

    z_val = (sr_hat - bench) * float(np.sqrt(max(eff_t - 1.0, 1.0))) / float(np.sqrt(var_factor))
    if not np.isfinite(z_val):
        return 1.0 if sr_hat > bench else 0.0
    return float(np.clip(stats.norm.cdf(z_val), 0.0, 1.0))


def compute_min_track_record_length(
    era_corrs: Any,
    benchmark_sr: float = 0.0,
    confidence: float = 0.95,
) -> float:
    """Compute Minimum Track Record Length in eras (MinTRL; Bailey & López de Prado 2012; AFML Ch. 14.7.2)."""
    arr = _clean_1d_finite(era_corrs)
    if len(arr) < 3 or _is_const_1d(arr):
        return float(np.inf)
    sr_hat, _, _, var_factor = _psr_moments(arr)
    bench = float(benchmark_sr)
    if sr_hat <= bench + 1e-12:
        return float(np.inf)
    conf = float(np.clip(float(confidence), 0.5 + 1e-6, 1.0 - 1e-6))
    z_alpha = float(stats.norm.ppf(conf))
    min_trl = 1.0 + var_factor * ((z_alpha / (sr_hat - bench)) ** 2)
    return float(min_trl) if np.isfinite(min_trl) else float(np.inf)


def _cluster_kmeans_base(
    corr_df: pd.DataFrame,
    max_num_clusters: int,
    n_init: int,
    random_state: int,
) -> Tuple[pd.DataFrame, Dict[int, List[Any]], pd.Series, float]:
    """Base ONC K-Means loop selecting optimal cluster count via Silhouette t-statistic `q = E[S]/std(S)`."""
    cols = list(corr_df.columns)
    n_items = len(cols)
    if n_items <= 2:
        clusters = {0: cols}
        sil = pd.Series(np.ones(n_items, dtype=np.float64), index=cols)
        return corr_df.copy(), clusters, sil, 1.0

    corr_vals = np.clip(corr_df.to_numpy(dtype=np.float64), -1.0, 1.0)
    corr_vals = 0.5 * (corr_vals + corr_vals.T)
    np.fill_diagonal(corr_vals, 1.0)
    dist = np.sqrt(np.maximum(0.0, 0.5 * (1.0 - corr_vals)))
    np.fill_diagonal(dist, 0.0)

    k_cap = min(max(2, int(max_num_clusters)), n_items - 1)
    best_q = -np.inf
    best_labels = np.zeros(n_items, dtype=np.int64)
    best_sil = np.zeros(n_items, dtype=np.float64)

    for k in range(2, k_cap + 1):
        for init_i in range(max(1, int(n_init))):
            km = KMeans(
                n_clusters=k,
                n_init=1,
                random_state=int(random_state) + 1009 * k + init_i,
            )
            labels = km.fit_predict(dist)
            n_unique_lbl = len(np.unique(labels))
            if n_unique_lbl < 2 or n_unique_lbl >= n_items:
                continue
            sil_vals = silhouette_samples(dist, labels, metric="precomputed")
            sil_mean = float(np.mean(sil_vals))
            sil_std = float(np.std(sil_vals))
            q_stat = (sil_mean / sil_std) if sil_std > 1e-12 else (sil_mean * 1e6 if sil_mean > 0 else -np.inf)
            if np.isfinite(q_stat) and q_stat > best_q:
                best_q = q_stat
                best_labels = labels.astype(np.int64, copy=True)
                best_sil = sil_vals.astype(np.float64, copy=True)

    # Fallback if all KMeans attempts collapsed (e.g., identical columns)
    if not np.isfinite(best_q):
        best_labels = np.zeros(n_items, dtype=np.int64)
        best_sil = np.ones(n_items, dtype=np.float64)
        best_q = 0.0

    # Order columns by cluster id
    order_idx = np.argsort(best_labels, kind="stable")
    ordered_cols = [cols[int(i)] for i in order_idx]
    reordered_corr = corr_df.loc[ordered_cols, ordered_cols]
    clusters_dict: Dict[int, List[Any]] = {}
    for c_new, c_old in enumerate(sorted(np.unique(best_labels).tolist())):
        clusters_dict[c_new] = [cols[int(i)] for i in np.flatnonzero(best_labels == c_old)]
    sil_series = pd.Series(best_sil, index=cols, dtype=np.float64)
    return reordered_corr, clusters_dict, sil_series, float(best_q)


def ensure_psd_correlation_matrix(
    corr_matrix: Union[pd.DataFrame, np.ndarray],
    *,
    min_eigenvalue: float = 1e-8,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Verify and project a correlation matrix onto the nearest Positive Semi-Definite (PSD) correlation matrix.

    Pairwise correlations computed over partially overlapping eras with `.fillna(0.0)` can violate positive
    semi-definiteness (Joshi Q3.26, Q3.35, Q6.9), distorting angular distances and clustering. This helper
    symmetrizes the matrix, clips negative eigenvalues to `min_eigenvalue`, and rescales the diagonal to 1.0.
    """
    if isinstance(corr_matrix, pd.DataFrame):
        index_lbls = list(corr_matrix.index)
        col_lbls = list(corr_matrix.columns)
        raw = corr_matrix.to_numpy(dtype=np.float64, copy=True)
    else:
        raw = np.asarray(corr_matrix, dtype=np.float64).copy()
        n_dim = raw.shape[0] if raw.ndim == 2 else 0
        index_lbls = list(range(n_dim))
        col_lbls = list(range(n_dim))

    if raw.ndim != 2 or raw.shape[0] == 0 or raw.shape[0] != raw.shape[1]:
        return pd.DataFrame(raw), {
            "was_psd": True,
            "min_eigenvalue_before": 0.0,
            "min_eigenvalue_after": 0.0,
            "frobenius_shift": 0.0,
        }

    sym = np.nan_to_num(raw, nan=0.0, posinf=1.0, neginf=-1.0)
    sym = 0.5 * (sym + sym.T)
    sym = np.clip(sym, -1.0, 1.0)
    np.fill_diagonal(sym, 1.0)

    eigvals, eigvecs = np.linalg.eigh(sym)
    min_before = float(np.min(eigvals))
    was_psd = bool(min_before >= -1e-10)

    if was_psd:
        clean_df = pd.DataFrame(sym, index=index_lbls, columns=col_lbls, dtype=np.float64)
        return clean_df, {
            "was_psd": True,
            "min_eigenvalue_before": round(min_before, 8),
            "min_eigenvalue_after": round(min_before, 8),
            "frobenius_shift": 0.0,
        }

    floor_val = max(0.0, float(min_eigenvalue))
    clipped_vals = np.maximum(eigvals, floor_val)
    reconstructed = (eigvecs * clipped_vals[None, :]) @ eigvecs.T
    reconstructed = 0.5 * (reconstructed + reconstructed.T)
    diag = np.sqrt(np.maximum(np.diag(reconstructed), 1e-12))
    psd_corr = reconstructed / np.outer(diag, diag)
    psd_corr = np.clip(0.5 * (psd_corr + psd_corr.T), -1.0, 1.0)
    np.fill_diagonal(psd_corr, 1.0)

    min_after = float(np.min(np.linalg.eigvalsh(psd_corr)))
    frob_shift = float(np.linalg.norm(psd_corr - sym, ord="fro"))
    clean_df = pd.DataFrame(psd_corr, index=index_lbls, columns=col_lbls, dtype=np.float64)
    return clean_df, {
        "was_psd": False,
        "min_eigenvalue_before": round(min_before, 8),
        "min_eigenvalue_after": round(min_after, 8),
        "frobenius_shift": round(frob_shift, 6),
    }


def estimate_shrunk_psd_covariance(
    returns_df: Union[pd.DataFrame, np.ndarray],
    *,
    min_eigenvalue: float = 1e-8,
) -> Dict[str, Any]:
    """Estimate a Ledoit–Wolf shrunk, guaranteed-PSD covariance and correlation matrix (Joshi Q3.35, Q6.9).

    Uses `sklearn.covariance.LedoitWolf` to shrink noisy sample covariances toward a scaled identity target,
    preventing ill-conditioned matrices when the number of eras is modest relative to the number of models/features.
    """
    if isinstance(returns_df, pd.DataFrame):
        cols = [str(c) for c in returns_df.columns]
        clean_df = returns_df.apply(pd.to_numeric, errors="coerce").dropna(how="any")
        mat = clean_df.to_numpy(dtype=np.float64, copy=False)
    else:
        arr = np.asarray(returns_df, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D array for returns_df, got shape {arr.shape}.")
        valid_rows = np.all(np.isfinite(arr), axis=1)
        mat = arr[valid_rows]
        cols = [f"series_{i}" for i in range(mat.shape[1])]

    n_obs, n_dim = mat.shape
    if n_obs < 3 or n_dim == 0:
        empty_df = pd.DataFrame(index=cols, columns=cols, dtype=np.float64)
        return {
            "cov_df": empty_df,
            "corr_df": empty_df,
            "shrinkage": 0.0,
            "was_psd": True,
            "min_eigenvalue": 0.0,
            "n_observations": int(n_obs),
        }

    lw = LedoitWolf(assume_centered=False)
    lw.fit(mat)
    cov_arr = 0.5 * (lw.covariance_ + lw.covariance_.T)
    eigvals, eigvecs = np.linalg.eigh(cov_arr)
    min_eig = float(np.min(eigvals))
    was_psd = bool(min_eig >= -1e-10)
    if not was_psd:
        cov_arr = (eigvecs * np.maximum(eigvals, max(0.0, float(min_eigenvalue)))[None, :]) @ eigvecs.T
        cov_arr = 0.5 * (cov_arr + cov_arr.T)
        min_eig = float(np.min(np.linalg.eigvalsh(cov_arr)))

    std_vec = np.sqrt(np.maximum(np.diag(cov_arr), 1e-12))
    corr_arr = np.clip(cov_arr / np.outer(std_vec, std_vec), -1.0, 1.0)
    np.fill_diagonal(corr_arr, 1.0)
    corr_df, psd_info = ensure_psd_correlation_matrix(
        pd.DataFrame(corr_arr, index=cols, columns=cols, dtype=np.float64),
        min_eigenvalue=min_eigenvalue,
    )
    return {
        "cov_df": pd.DataFrame(cov_arr, index=cols, columns=cols, dtype=np.float64),
        "corr_df": corr_df,
        "shrinkage": round(float(lw.shrinkage_), 6),
        "was_psd": bool(was_psd and psd_info["was_psd"]),
        "min_eigenvalue": round(min_eig, 10),
        "n_observations": int(n_obs),
    }


def compute_onc_clusters(
    corr_matrix: Union[pd.DataFrame, np.ndarray],
    *,
    max_clusters: Optional[int] = None,
    n_init: int = 5,
    random_state: int = 42,
    _depth: int = 0,
) -> Dict[str, Any]:
    """Optimal Number of Clusters (ONC; López de Prado 2020, Lectures 3 & 6) with recursive refinement.

    Accepts a correlation matrix (DataFrame or 2D array), enforces Positive Semi-Definiteness (PSD) via
    `ensure_psd_correlation_matrix`, and returns optimal cluster assignments, cluster count `n_clusters`,
    silhouette quality score, PSD diagnostics, and block-reordered correlation matrix.
    """
    if isinstance(corr_matrix, pd.DataFrame):
        corr_df = corr_matrix.copy().astype(np.float64)
    else:
        arr = np.asarray(corr_matrix, dtype=np.float64)
        corr_df = pd.DataFrame(arr, index=list(range(arr.shape[0])), columns=list(range(arr.shape[1])))

    cols = list(corr_df.columns)
    n_items = len(cols)
    if n_items <= 2:
        labels = np.zeros(n_items, dtype=np.int64)
        return {
            "clusters": {0: cols} if n_items > 0 else {},
            "n_clusters": 1 if n_items > 0 else 0,
            "labels": labels,
            "silhouette_scores": pd.Series(np.ones(n_items, dtype=np.float64), index=cols),
            "quality_score": 1.0 if n_items > 0 else 0.0,
            "reordered_corr": corr_df,
            "corr_was_psd": True,
            "corr_min_eigenvalue_before": 0.0 if n_items == 0 else 1.0,
        }

    psd_info: Dict[str, Any] = {"was_psd": True, "min_eigenvalue_before": 0.0}
    if _depth == 0:
        corr_df, psd_info = ensure_psd_correlation_matrix(corr_df)

    k_max = int(max_clusters) if max_clusters is not None else min(10, n_items - 1)
    k_max = max(2, min(k_max, n_items - 1))

    reordered_corr, clusters, sil_series, q_base = _cluster_kmeans_base(
        corr_df, max_num_clusters=k_max, n_init=n_init, random_state=random_state
    )

    # Top-level recursive re-clustering of below-average silhouette clusters (López de Prado ONC)
    if _depth < 2 and len(clusters) >= 2:
        cluster_tstats: Dict[int, float] = {}
        for c_id, members in clusters.items():
            c_sil = sil_series.loc[members].to_numpy(dtype=np.float64)
            c_mean = float(np.mean(c_sil))
            c_std = float(np.std(c_sil))
            cluster_tstats[c_id] = (c_mean / c_std) if c_std > 1e-12 else c_mean

        t_vals = np.asarray(list(cluster_tstats.values()), dtype=np.float64)
        mean_t = float(np.mean(t_vals))
        redo_ids = [c_id for c_id, t_v in cluster_tstats.items() if t_v < mean_t]

        if len(redo_ids) >= 2 and len(redo_ids) < len(clusters):
            keep_ids = [c_id for c_id in clusters if c_id not in redo_ids]
            redo_members: List[Any] = []
            for c_id in redo_ids:
                redo_members.extend(clusters[c_id])

            if len(redo_members) >= 3:
                sub_corr = corr_df.loc[redo_members, redo_members]
                sub_res = compute_onc_clusters(
                    sub_corr,
                    max_clusters=min(k_max, len(redo_members) - 1),
                    n_init=n_init,
                    random_state=int(random_state) + 17,
                    _depth=_depth + 1,
                )
                merged_clusters: Dict[int, List[Any]] = {}
                next_id = 0
                for c_id in keep_ids:
                    merged_clusters[next_id] = list(clusters[c_id])
                    next_id += 1
                for _, sub_members in sub_res["clusters"].items():
                    merged_clusters[next_id] = list(sub_members)
                    next_id += 1

                # Re-evaluate overall cluster-mean silhouette t-stat
                col_to_lbl = {m: cid for cid, ms in merged_clusters.items() for m in ms}
                new_labels = np.array([col_to_lbl[c] for c in cols], dtype=np.int64)
                corr_vals = np.clip(corr_df.to_numpy(dtype=np.float64), -1.0, 1.0)
                corr_vals = 0.5 * (corr_vals + corr_vals.T)
                np.fill_diagonal(corr_vals, 1.0)
                dist = np.sqrt(np.maximum(0.0, 0.5 * (1.0 - corr_vals)))
                np.fill_diagonal(dist, 0.0)
                if 2 <= len(merged_clusters) < n_items:
                    new_sil_arr = silhouette_samples(dist, new_labels, metric="precomputed")
                    new_sil = pd.Series(new_sil_arr, index=cols, dtype=np.float64)
                    new_cluster_means = [float(new_sil.loc[ms].mean()) for ms in merged_clusters.values()]
                    old_cluster_means = [float(sil_series.loc[ms].mean()) for ms in clusters.values()]
                    if float(np.mean(new_cluster_means)) > float(np.mean(old_cluster_means)) + 1e-6:
                        clusters = merged_clusters
                        sil_series = new_sil
                        s_std = float(np.std(new_sil_arr))
                        q_base = (float(np.mean(new_sil_arr)) / s_std) if s_std > 1e-12 else float(np.mean(new_sil_arr))
                        ordered_cols = [m for _, ms in sorted(clusters.items()) for m in ms]
                        reordered_corr = corr_df.loc[ordered_cols, ordered_cols]

    col_to_final = {m: cid for cid, ms in clusters.items() for m in ms}
    final_labels = np.array([col_to_final[c] for c in cols], dtype=np.int64)
    return {
        "clusters": clusters,
        "n_clusters": int(len(clusters)),
        "labels": final_labels,
        "silhouette_scores": sil_series,
        "quality_score": float(q_base),
        "reordered_corr": reordered_corr,
        "corr_was_psd": bool(psd_info.get("was_psd", True)),
        "corr_min_eigenvalue_before": float(psd_info.get("min_eigenvalue_before", 0.0)),
    }


def _coerce_trials_matrix_df(
    trials_matrix: Union[pd.DataFrame, Dict[str, Any], np.ndarray],
) -> pd.DataFrame:
    """Normalize a trials era-CORR matrix from DataFrame, nested dict, or ndarray to a DataFrame."""
    if isinstance(trials_matrix, pd.DataFrame):
        return trials_matrix.copy()
    if isinstance(trials_matrix, dict):
        return pd.DataFrame.from_dict(trials_matrix).sort_index()
    return pd.DataFrame(np.asarray(trials_matrix, dtype=np.float64))


def compute_deflated_sharpe_ratio(
    era_corrs: Any,
    trial_srs: Optional[Sequence[float]] = None,
    *,
    trials_matrix: Optional[Union[pd.DataFrame, Dict[str, Any], np.ndarray]] = None,
    alpha: float = 0.05,
    adjust_autocorr: bool = False,
    random_state: int = 42,
) -> Dict[str, float]:
    """Compute Deflated Sharpe Ratio (DSR) with optional ONC-Clustered effective E[K] & Šidák FWER.

    - Backwards-compatible when called as `compute_deflated_sharpe_ratio(era_corrs, trial_srs)`.
    - When `trials_matrix` (shape `(n_eras, n_trials)` of per-era CORRs across CV candidates) is passed,
      implements López de Prado's *"How the Sharpe Ratio Died"* (Lecture 6) protocol:
        1. Clusters correlated trials using ONC to determine effective independent trial count `E[K]`.
        2. Aggregates each cluster's era returns to estimate the inter-cluster Sharpe variance `V[SR_k]`.
        3. Evaluates False Strategy Theorem benchmark `SR_0 = sqrt(V) * ((1 - gamma)*Z(1 - 1/K) + gamma*Z(1 - 1/(K*e)))`.
        4. Computes Šidák FWER-adjusted threshold `alpha_K = 1 - (1 - alpha)^(1 / E[K])`.
    """
    euler_gamma = 0.5772156649015329
    raw_srs = (
        np.asarray(list(trial_srs), dtype=np.float64).ravel()
        if trial_srs is not None
        else np.empty(0, dtype=np.float64)
    )
    valid_srs = raw_srs[np.isfinite(raw_srs)]
    n_raw_trials = max(1, int(len(valid_srs)))
    effective_k = float(n_raw_trials)
    var_sr = float(np.var(valid_srs, ddof=1)) if n_raw_trials >= 2 else 0.0
    used_onc = False

    if trials_matrix is not None:
        mat_df = _coerce_trials_matrix_df(trials_matrix)
        # Drop constant or nearly empty columns before ONC clustering
        nonconst_cols = [
            c for c in mat_df.columns
            if len(_clean_1d_finite(mat_df[c].to_numpy(dtype=np.float64))) >= 3
            and not _is_const_1d(_clean_1d_finite(mat_df[c].to_numpy(dtype=np.float64)))
        ]
        n_raw_trials = max(n_raw_trials, len(mat_df.columns))
        if len(nonconst_cols) >= 3:
            sub_df = mat_df[nonconst_cols].fillna(0.0)
            corr_df = sub_df.corr().fillna(0.0)
            np.fill_diagonal(corr_df.to_numpy(copy=False), 1.0)
            onc_res = compute_onc_clusters(
                corr_df,
                max_clusters=min(15, len(nonconst_cols) - 1),
                n_init=4,
                random_state=random_state,
            )
            effective_k = float(max(1, onc_res["n_clusters"]))
            cluster_srs: List[float] = []
            for members in onc_res["clusters"].values():
                # Inverse-variance weighted cluster aggregate (Lecture 6 slide 20)
                c_mat = sub_df[members].to_numpy(dtype=np.float64)
                stds = np.std(c_mat, axis=0)
                inv_v = np.where(stds > 1e-12, 1.0 / (stds ** 2), 1.0)
                w = inv_v / float(np.sum(inv_v))
                agg_ret = c_mat @ w
                cluster_srs.append(_safe_sharpe(agg_ret))
            if len(cluster_srs) >= 2:
                var_sr = float(np.var(cluster_srs, ddof=1))
            elif len(valid_srs) >= 2:
                var_sr = float(np.var(valid_srs, ddof=1))
            else:
                var_sr = 0.0
            used_onc = True
        elif len(nonconst_cols) >= 2 and len(valid_srs) < 2:
            col_srs = [_safe_sharpe(_clean_1d_finite(mat_df[c].to_numpy(dtype=np.float64))) for c in nonconst_cols]
            effective_k = float(len(nonconst_cols))
            var_sr = float(np.var(col_srs, ddof=1))

    if effective_k <= 1.0 or not np.isfinite(var_sr) or var_sr <= 1e-12:
        sr0 = 0.0
    else:
        p1 = float(np.clip(1.0 - 1.0 / effective_k, 1e-12, 1.0 - 1e-12))
        p2 = float(np.clip(1.0 - 1.0 / (effective_k * float(np.e)), 1e-12, 1.0 - 1e-12))
        term1 = (1.0 - euler_gamma) * float(stats.norm.ppf(p1))
        term2 = euler_gamma * float(stats.norm.ppf(p2))
        sr0 = float(np.sqrt(var_sr) * (term1 + term2))
        if not np.isfinite(sr0):
            sr0 = 0.0

    psr_zero = compute_probabilistic_sharpe_ratio(era_corrs, benchmark_sr=0.0, adjust_autocorr=adjust_autocorr)
    dsr = compute_probabilistic_sharpe_ratio(era_corrs, benchmark_sr=sr0, adjust_autocorr=adjust_autocorr)
    psr_lo = compute_probabilistic_sharpe_ratio(era_corrs, benchmark_sr=0.0, adjust_autocorr=True)
    dsr_lo = compute_probabilistic_sharpe_ratio(era_corrs, benchmark_sr=sr0, adjust_autocorr=True)
    min_trl = compute_min_track_record_length(era_corrs, benchmark_sr=0.0, confidence=1.0 - float(alpha))
    sidak_alpha = float(1.0 - (1.0 - float(np.clip(alpha, 1e-6, 0.5))) ** (1.0 / max(1.0, effective_k)))
    lo_info = compute_lo_adjusted_sharpe(era_corrs)

    return {
        "psr": float(psr_zero),
        "dsr": float(dsr),
        "psr_lo": float(psr_lo),
        "dsr_lo": float(dsr_lo),
        "expected_max_sr": float(sr0),
        "n_trials": float(n_raw_trials),
        "effective_n_trials": float(effective_k),
        "used_onc_clustering": float(1.0 if used_onc else 0.0),
        "trial_sr_variance": float(var_sr),
        "sidak_alpha": float(sidak_alpha),
        "min_trl": float(min_trl),
        "lo_sharpe": float(lo_info["sr_lo"]),
    }


def compute_pbo_cscv(
    trials_matrix: Union[pd.DataFrame, Dict[str, Any], np.ndarray],
    *,
    n_submatrices: int = 12,
    max_combinations: int = 2000,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Compute Probability of Backtest Overfitting (PBO) via CSCV (Bailey et al. 2017; AFML Ch. 11.6).

    `trials_matrix` has shape `(T_eras, N_trials)` containing per-era CORR series across all evaluated trials.
    """
    mat = _coerce_trials_matrix_df(trials_matrix).to_numpy(dtype=np.float64, copy=False)
    if mat.ndim != 2 or mat.shape[0] < 4 or mat.shape[1] < 2:
        return {
            "pbo": float(np.nan),
            "median_logit": float(np.nan),
            "prob_oos_loss": float(np.nan),
            "n_combinations": 0,
            "n_submatrices": 0,
            "logits": np.empty(0, dtype=np.float64),
        }

    mat = np.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0)
    t_rows, n_trials = mat.shape
    s_blocks = min(int(n_submatrices), t_rows)
    if s_blocks % 2 != 0:
        s_blocks -= 1
    s_blocks = max(4, s_blocks) if t_rows >= 4 else 2

    # Trim oldest remainder rows so all S submatrices have identical length
    usable_t = (t_rows // s_blocks) * s_blocks
    block_len = usable_t // s_blocks
    blocks = mat[t_rows - usable_t :].reshape(s_blocks, block_len, n_trials)

    # Precompute block sufficient statistics (sum and sum of squares) so each split Sharpe is O(N_trials)!
    block_sum = blocks.sum(axis=1)  # (S, N)
    block_sum2 = (blocks * blocks).sum(axis=1)  # (S, N)
    total_sum = block_sum.sum(axis=0)
    total_sum2 = block_sum2.sum(axis=0)
    half_s = s_blocks // 2
    half_len = float(half_s * block_len)

    all_combos = list(combinations(range(s_blocks), half_s))
    if len(all_combos) > int(max_combinations):
        rng = np.random.default_rng(int(random_state))
        pick = rng.choice(len(all_combos), size=int(max_combinations), replace=False)
        all_combos = [all_combos[int(i)] for i in np.sort(pick)]

    logits = np.empty(len(all_combos), dtype=np.float64)
    oos_winner_srs = np.empty(len(all_combos), dtype=np.float64)

    for c_idx, is_idx in enumerate(all_combos):
        is_s = block_sum[list(is_idx)].sum(axis=0)
        is_s2 = block_sum2[list(is_idx)].sum(axis=0)
        oos_s = total_sum - is_s
        oos_s2 = total_sum2 - is_s2

        is_mean = is_s / half_len
        is_var = np.maximum(0.0, (is_s2 / half_len) - is_mean * is_mean)
        is_sr = np.where(is_var > 1e-24, is_mean / np.sqrt(is_var), 0.0)

        oos_mean = oos_s / half_len
        oos_var = np.maximum(0.0, (oos_s2 / half_len) - oos_mean * oos_mean)
        oos_sr = np.where(oos_var > 1e-24, oos_mean / np.sqrt(oos_var), 0.0)

        winner = int(np.argmax(is_sr))
        oos_winner_srs[c_idx] = float(oos_sr[winner])
        ranks = stats.rankdata(oos_sr, method="average")
        omega = float(np.clip(ranks[winner] / float(n_trials + 1), 1e-6, 1.0 - 1e-6))
        logits[c_idx] = float(np.log(omega / (1.0 - omega)))

    return {
        "pbo": float(np.mean(logits < 0.0)),
        "median_logit": float(np.median(logits)),
        "prob_oos_loss": float(np.mean(oos_winner_srs < 0.0)),
        "n_combinations": int(len(all_combos)),
        "n_submatrices": int(s_blocks),
        "logits": logits,
    }


# ---------------------------------------------------------------------------
# 4. Drawdown / Time Under Water (TuW), HHI Concentration, Strategy Risk
# ---------------------------------------------------------------------------

def compute_drawdown_and_tuw(
    series: Any,
    *,
    is_returns: bool = False,
    periods_per_year: float = 52.0,
) -> Dict[str, Any]:
    """Compute High-Water Mark (HWM) drawdown and Time under Water (TuW; AFML Ch. 14.6, Lecture 6).

    If `is_returns=True`, treats `series` as additive era scores/returns and builds `cumulative = cumsum`.
    If `is_returns=False`, treats `series` as a wealth/equity level curve (e.g., wallet GBP/NMR).
    """
    s = pd.Series(series, dtype=np.float64).dropna()
    if len(s) == 0:
        return {
            "max_drawdown": 0.0,
            "tuw_max_eras": 0,
            "tuw_max_years": 0.0,
            "tuw_mean_eras": 0.0,
            "tuw_current_eras": 0,
            "n_episodes": 0,
            "drawdown_series": pd.Series(dtype=np.float64),
        }

    vals = s.to_numpy(dtype=np.float64)
    level = np.cumsum(vals) if is_returns else vals
    init_hwm = 0.0 if is_returns else float(level[0])
    hwm = np.maximum.accumulate(np.insert(level, 0, init_hwm))[1:]

    if is_returns:
        dd = hwm - level  # positive drawdown depth in cumulative CORR points
    else:
        dd = np.where(hwm > 1e-12, (hwm - level) / hwm, 0.0)

    # Identify Time under Water episodes (consecutive periods where level < HWM)
    underwater = (hwm - level) > 1e-12
    durations: List[int] = []
    cur_dur = 0
    for is_uw in underwater:
        if is_uw:
            cur_dur += 1
        elif cur_dur > 0:
            durations.append(cur_dur)
            cur_dur = 0
    if cur_dur > 0:
        durations.append(cur_dur)

    max_tuw = int(max(durations)) if durations else 0
    mean_tuw = float(np.mean(durations)) if durations else 0.0
    ppy = max(1.0, float(periods_per_year))

    return {
        "max_drawdown": float(np.max(dd)) if len(dd) else 0.0,
        "tuw_max_eras": max_tuw,
        "tuw_max_years": float(np.round(max_tuw / ppy, 3)),
        "tuw_mean_eras": float(np.round(mean_tuw, 2)),
        "tuw_current_eras": int(cur_dur),
        "n_episodes": int(len(durations)),
        "drawdown_series": pd.Series(dd, index=s.index, dtype=np.float64),
    }


def _normalized_hhi(weights_raw: np.ndarray) -> float:
    arr = np.abs(np.asarray(weights_raw, dtype=np.float64).ravel())
    arr = arr[np.isfinite(arr) & (arr > 0.0)]
    n = len(arr)
    if n <= 1:
        return 1.0 if n == 1 else 0.0
    w = arr / float(np.sum(arr))
    hhi = (float(np.sum(w * w)) - 1.0 / float(n)) / (1.0 - 1.0 / float(n))
    return float(np.clip(hhi, 0.0, 1.0))


def compute_hhi_concentration(
    era_corrs: Any,
    *,
    time_block_size: int = 13,
) -> Dict[str, float]:
    """Compute HHI concentration of positive returns (`hhi_pos`), negative returns (`hhi_neg`),
    and time-block concentration (`hhi_time`; AFML Ch. 14.5).

    Values near `0.0` indicate evenly distributed edge across eras; values near `1.0` warn that
    total performance or drawdowns come from only a handful of extreme eras.
    """
    arr = _clean_1d_finite(era_corrs)
    pos = arr[arr > 0.0]
    neg = -arr[arr < 0.0]
    h_pos = _normalized_hhi(pos) if len(pos) > 0 else 0.0
    h_neg = _normalized_hhi(neg) if len(neg) > 0 else 0.0

    b_size = max(1, int(time_block_size))
    if len(arr) >= 2 * b_size:
        n_blocks = int(np.ceil(float(len(arr)) / float(b_size)))
        block_totals = np.array(
            [float(np.sum(np.abs(arr[i * b_size : (i + 1) * b_size]))) for i in range(n_blocks)],
            dtype=np.float64,
        )
        h_time = _normalized_hhi(block_totals)
    else:
        h_time = 0.0

    return {
        "hhi_pos": float(np.round(h_pos, 4)),
        "hhi_neg": float(np.round(h_neg, 4)),
        "hhi_time": float(np.round(h_time, 4)),
    }


def compute_strategy_risk(
    era_corrs: Any,
    *,
    target_sr: float = 1.0,
    periods_per_year: float = 52.0,
) -> Dict[str, float]:
    """Compute AFML Ch. 15 Strategy Risk: implied required precision `p*` and failure probability `P[p < p*]`.

    Given empirical winning-era payoff `pi+ = mean(r | r > 0)`, losing-era payoff `pi- = mean(r | r < 0)`,
    and annual frequency `n = periods_per_year`, solves the quadratic equation (AFML Eq. 15.1) for the
    minimum hit-rate `p*` needed to achieve annualized `target_sr`, then evaluates `P[p_true < p*]` under
    the Beta(`k+1`, `T-k+1`) posterior of the empirical hit rate.
    """
    arr = _clean_1d_finite(era_corrs)
    n_obs = len(arr)
    if n_obs < 4:
        return {
            "empirical_precision": 0.0,
            "implied_precision": 1.0,
            "prob_strategy_failure": 1.0,
            "avg_win": 0.0,
            "avg_loss": 0.0,
        }

    wins = arr[arr > 0.0]
    losses = arr[arr < 0.0]
    n_win = len(wins)
    p_hat = float(n_win) / float(n_obs)
    pi_plus = float(np.mean(wins)) if n_win > 0 else 0.0
    pi_minus = float(np.mean(losses)) if len(losses) > 0 else 0.0

    if pi_plus <= 1e-12 or abs(pi_minus) <= 1e-12:
        p_star = 0.0 if pi_plus > 0.0 else 1.0
        prob_fail = float(stats.beta.cdf(p_star, n_win + 1, n_obs - n_win + 1))
        return {
            "empirical_precision": float(np.round(p_hat, 4)),
            "implied_precision": float(np.round(p_star, 4)),
            "prob_strategy_failure": float(np.round(prob_fail, 4)),
            "avg_win": float(np.round(pi_plus, 6)),
            "avg_loss": float(np.round(pi_minus, 6)),
        }

    # AFML Ch. 15.3: Solve a*p^2 + b*p + c = 0 for required precision p* to hit target_sr
    n_freq = max(1.0, float(periods_per_year))
    sr_sq = float(target_sr) ** 2
    diff = pi_plus - pi_minus  # > 0
    a = (n_freq + sr_sq) * (diff ** 2)
    b = (2.0 * n_freq * pi_minus - sr_sq * diff) * diff
    c = n_freq * (pi_minus ** 2)
    disc = b * b - 4.0 * a * c

    if disc < 0.0 or a <= 1e-24:
        p_star = 1.0
    else:
        p_star = float((-b + np.sqrt(disc)) / (2.0 * a))
        p_star = float(np.clip(p_star, 0.0, 1.0))

    prob_fail = float(stats.beta.cdf(p_star, n_win + 1, n_obs - n_win + 1))
    return {
        "empirical_precision": float(np.round(p_hat, 4)),
        "implied_precision": float(np.round(p_star, 4)),
        "prob_strategy_failure": float(np.round(prob_fail, 4)),
        "avg_win": float(np.round(pi_plus, 6)),
        "avg_loss": float(np.round(pi_minus, 6)),
    }


# ---------------------------------------------------------------------------
# 5. Information-Theoretic Codependence & Clustered MDA Feature Importance
# ---------------------------------------------------------------------------

def compute_variation_of_information_matrix(
    features_df: pd.DataFrame,
    feature_columns: Optional[Sequence[str]] = None,
    *,
    normalized: bool = True,
    max_samples: int = 50000,
    random_state: int = 42,
) -> pd.DataFrame:
    """Compute pairwise Variation of Information (VI) matrix across features (López de Prado Codependence).

    For Numerai int8 `0..4` features, uses exact 5-state discrete joint histograms; for continuous
    features, discretizes via Hacine-Gharbi optimal bin count.
    """
    cols = list(feature_columns) if feature_columns is not None else list(features_df.columns)
    cols = [str(c) for c in cols if str(c) in features_df.columns]
    n_feat = len(cols)
    if n_feat == 0:
        return pd.DataFrame()

    mat = features_df[cols].to_numpy(dtype=np.float64, copy=False)
    if mat.shape[0] > int(max_samples):
        rng = np.random.default_rng(int(random_state))
        pick = rng.choice(mat.shape[0], size=int(max_samples), replace=False)
        mat = mat[pick]
    mat = np.nan_to_num(mat, nan=2.0)

    # Discretize each column cleanly into integer state codes 0..(B-1)
    n_obs = mat.shape[0]
    default_bins = max(2, int(round((8.0 + 324.0 * n_obs + 12.0 * np.sqrt(36.0 * n_obs + 729.0 * n_obs * n_obs)) ** (1.0 / 3.0) / 6.0 + 1.0 / 3.0)))
    default_bins = min(default_bins, 16)

    codes_list: List[np.ndarray] = []
    n_states_list: List[int] = []
    entropies = np.zeros(n_feat, dtype=np.float64)

    for j in range(n_feat):
        col_v = mat[:, j]
        uniq = np.unique(col_v)
        if len(uniq) <= 10:
            _, inv = np.unique(col_v, return_inverse=True)
            codes = inv.astype(np.int64)
            k_s = len(uniq)
        else:
            edges = np.quantile(col_v, np.linspace(0.0, 1.0, default_bins + 1))
            edges = np.unique(edges)
            if len(edges) <= 2:
                codes = np.zeros(n_obs, dtype=np.int64)
                k_s = 1
            else:
                codes = np.clip(np.digitize(col_v, edges[1:-1], right=False), 0, len(edges) - 2).astype(np.int64)
                k_s = len(edges) - 1
        counts = np.bincount(codes, minlength=k_s).astype(np.float64)
        probs = counts[counts > 0.0] / float(n_obs)
        entropies[j] = float(-np.sum(probs * np.log(probs)))
        codes_list.append(codes)
        n_states_list.append(k_s)

    vi_mat = np.zeros((n_feat, n_feat), dtype=np.float64)
    for i in range(n_feat):
        ci = codes_list[i]
        ki = n_states_list[i]
        for j in range(i + 1, n_feat):
            cj = codes_list[j]
            kj = n_states_list[j]
            joint_idx = ci * kj + cj
            j_counts = np.bincount(joint_idx, minlength=ki * kj).astype(np.float64)
            j_probs = j_counts[j_counts > 0.0] / float(n_obs)
            h_xy = float(-np.sum(j_probs * np.log(j_probs)))
            mi = max(0.0, entropies[i] + entropies[j] - h_xy)
            if normalized:
                vi = (1.0 - mi / h_xy) if h_xy > 1e-12 else 0.0
                vi = float(np.clip(vi, 0.0, 1.0))
            else:
                vi = max(0.0, h_xy - mi)
            vi_mat[i, j] = vi
            vi_mat[j, i] = vi

    return pd.DataFrame(vi_mat, index=cols, columns=cols, dtype=np.float64)


def cluster_features_onc(
    features_df: pd.DataFrame,
    feature_columns: Optional[Sequence[str]] = None,
    *,
    metric: str = "correlation",
    max_clusters: Optional[int] = 15,
    max_samples: int = 50000,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Cluster correlated/codependent features via ONC (López de Prado CFI Lecture)."""
    cols = list(feature_columns) if feature_columns is not None else list(features_df.columns)
    cols = [str(c) for c in cols if str(c) in features_df.columns]
    if len(cols) <= 2:
        return {
            "clusters": {0: cols} if cols else {},
            "n_clusters": 1 if cols else 0,
            "quality_score": 1.0 if cols else 0.0,
        }

    sub = features_df[cols]
    if len(sub) > int(max_samples):
        rng = np.random.default_rng(int(random_state))
        pick = np.sort(rng.choice(len(sub), size=int(max_samples), replace=False))
        sub = pd.DataFrame(sub.to_numpy(copy=False)[pick], columns=cols)

    clean_metric = str(metric or "correlation").strip().lower()
    if clean_metric == "vi":
        vi_df = compute_variation_of_information_matrix(sub, cols, normalized=True, max_samples=max_samples, random_state=random_state)
        # Convert normalized VI in [0, 1] into similarity-like matrix in [-1, 1] for ONC angular distance
        sim_df = 1.0 - 2.0 * (vi_df ** 2)
        np.fill_diagonal(sim_df.to_numpy(copy=False), 1.0)
        base_mat = sim_df
    else:
        base_mat = sub.astype(np.float64).corr().fillna(0.0)
        np.fill_diagonal(base_mat.to_numpy(copy=False), 1.0)

    return compute_onc_clusters(
        base_mat,
        max_clusters=min(int(max_clusters or 15), len(cols) - 1),
        n_init=4,
        random_state=random_state,
    )


def _resolve_mda_feature_columns(
    X: pd.DataFrame,
    feature_columns: Optional[Sequence[str]],
) -> List[str]:
    """Select validated non-metadata feature column names present in `X` for Clustered MDA."""
    forbidden = {"era", "date", "data_type", "id", "numerai_ticker", "week_no", "year_horizon", "target"}
    if feature_columns is not None:
        return [str(c) for c in feature_columns if str(c) in X.columns]
    return [str(c) for c in X.columns if str(c) not in forbidden and not str(c).startswith("target")]


def _resolve_mda_feature_clusters(
    X: pd.DataFrame,
    feat_cols: Sequence[str],
    clusters: Optional[Mapping[int, Sequence[str]]],
    *,
    max_clusters: int,
    random_state: int,
) -> Dict[int, List[str]]:
    """Build or sanitize the `cluster_id -> feature_names` mapping used by Clustered MDA."""
    if clusters is None:
        onc_res = cluster_features_onc(
            X,
            feat_cols,
            metric="correlation",
            max_clusters=min(int(max_clusters), max(2, len(feat_cols) - 1)),
            random_state=random_state,
        )
        return {int(k): list(v) for k, v in onc_res["clusters"].items()}
    sanitized = {int(k): [str(c) for c in v if str(c) in X.columns] for k, v in clusters.items()}
    return {k: v for k, v in sanitized.items() if len(v) > 0}


def _compute_mean_era_numerai_corr(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    eras: np.ndarray,
) -> float:
    """Compute mean per-era official `numerai_corr`, returning `0.0` for degenerate eras."""
    frame = pd.DataFrame({"era": eras, "target": y_true, "prediction": y_pred})
    scores: List[float] = []
    for _, grp in frame.groupby("era", sort=True):
        if len(grp) < 3 or _is_const_1d(grp["prediction"].to_numpy()) or _is_const_1d(grp["target"].to_numpy()):
            scores.append(0.0)
        else:
            v = float(numerai_corr(grp[["prediction"]], grp["target"])["prediction"])
            scores.append(v if np.isfinite(v) else 0.0)
    return float(np.mean(scores)) if scores else 0.0


def _summarize_clustered_mda_deltas(
    deltas_by_cluster: Mapping[int, Sequence[float]],
    cluster_map: Mapping[int, Sequence[str]],
) -> pd.DataFrame:
    """Aggregate per-fold Clustered MDA score drops into mean, std, t-stat, and top-feature summary rows."""
    rows: List[Dict[str, Any]] = []
    for cid, d_list in deltas_by_cluster.items():
        d_arr = np.asarray(d_list, dtype=np.float64)
        mean_d = float(np.mean(d_arr)) if len(d_arr) else 0.0
        std_d = float(np.std(d_arr, ddof=1)) if len(d_arr) >= 2 else 0.0
        se_d = std_d / float(np.sqrt(len(d_arr))) if len(d_arr) >= 2 else 0.0
        t_stat = (mean_d / se_d) if se_d > 1e-12 else 0.0
        members = cluster_map[cid]
        rows.append({
            "cluster_id": int(cid),
            "n_features": int(len(members)),
            "mda_mean": round(mean_d, 6),
            "mda_std": round(std_d, 6),
            "mda_tstat": round(t_stat, 3),
            "top_features": ", ".join(members[:5]) + (" ..." if len(members) > 5 else ""),
        })
    return (
        pd.DataFrame(rows)
        .sort_values("mda_mean", ascending=False, kind="stable")
        .reset_index(drop=True)
    )


def compute_clustered_mda(
    estimator: Any,
    X: pd.DataFrame,
    y: Any,
    eras: Any,
    *,
    feature_columns: Optional[Sequence[str]] = None,
    clusters: Optional[Mapping[int, Sequence[str]]] = None,
    cv_splits: Optional[Sequence[Tuple[np.ndarray, np.ndarray]]] = None,
    target_horizon_eras: int = 12,
    n_splits: int = 5,
    max_clusters: int = 12,
    n_repeats: int = 1,
    random_state: int = 42,
) -> pd.DataFrame:
    """Out-of-sample Clustered Mean Decrease Accuracy (Clustered MDA; López de Prado CFI Lecture).

    Shuffles ALL features inside each ONC cluster simultaneously on Purged K-Fold OOS test folds,
    eliminating the substitution effect that breaks single-feature MDI/MDA under multicollinearity.
    Scores impact using official per-era `numerai_corr`.
    """
    feat_cols = _resolve_mda_feature_columns(X, feature_columns)
    if not feat_cols:
        return pd.DataFrame(columns=["cluster_id", "n_features", "mda_mean", "mda_std", "mda_tstat", "top_features"])

    era_arr = np.asarray(eras, dtype=np.int64).ravel()
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    cluster_map = _resolve_mda_feature_clusters(
        X,
        feat_cols,
        clusters,
        max_clusters=max_clusters,
        random_state=random_state,
    )
    splits = (
        list(cv_splits)
        if cv_splits is not None
        else build_era_cv_splits(
            era_arr,
            cv_strategy="purged_kfold",
            n_splits=n_splits,
            target_horizon_eras=target_horizon_eras,
        )
    )

    rng = np.random.default_rng(int(random_state))
    deltas_by_cluster: Dict[int, List[float]] = {cid: [] for cid in cluster_map}
    reps = max(1, int(n_repeats))
    row_index_vals = X.index.to_numpy()

    for tr_idx, te_idx in splits:
        X_tr = X.loc[row_index_vals[tr_idx]]
        y_tr = y_arr[tr_idx]
        X_te = X.loc[row_index_vals[te_idx]]
        y_te = y_arr[te_idx]
        e_te = era_arr[te_idx]

        model = clone(estimator)
        model.fit(X_tr, y_tr)
        base_preds = np.asarray(model.predict(X_te), dtype=np.float64).ravel()
        base_score = _compute_mean_era_numerai_corr(y_te, base_preds, e_te)

        n_te = len(X_te)
        for cid, c_cols in cluster_map.items():
            rep_deltas: List[float] = []
            for _ in range(reps):
                X_perm = X_te.copy()
                perm_idx = rng.permutation(n_te)
                orig_block = X_te[c_cols].to_numpy(copy=True)
                X_perm[c_cols] = orig_block[perm_idx]
                perm_preds = np.asarray(model.predict(X_perm), dtype=np.float64).ravel()
                perm_score = _compute_mean_era_numerai_corr(y_te, perm_preds, e_te)
                rep_deltas.append(base_score - perm_score)
            deltas_by_cluster[cid].append(float(np.mean(rep_deltas)))

    return _summarize_clustered_mda_deltas(deltas_by_cluster, cluster_map)


# ---------------------------------------------------------------------------
# 6. Unified AFML + Numerai Diagnostic Report Builder
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AFMLBacktestSummary(MappingABC):
    """Immutable, Mapping-compatible AFML backtest summary returned by `summarize_afml_backtest_diagnostics`."""

    variant: str
    n_eras: int
    mean_corr: float
    positive_era_pct: float
    era_consistency_pct: float
    numerai_sharpe: float
    lo_adjusted_sharpe: float
    psr: float
    dsr: float
    effective_n_trials_onc: float
    sidak_alpha: float
    min_trl_eras: float
    min_trl_years: float
    pbo_cscv: float
    fnc_mean: float
    fnc_sharpe: float
    corr_drawdown: float
    tuw_max_eras: int
    tuw_max_years: float
    hhi_pos: float
    hhi_neg: float
    hhi_time: float
    strategy_fail_prob: float

    def __getitem__(self, key: str) -> Any:
        if key in self.__dataclass_fields__:
            return getattr(self, key)
        raise KeyError(key)

    def __iter__(self) -> Iterator[str]:
        return (f.name for f in dataclass_fields(self))

    def __len__(self) -> int:
        return len(self.__dataclass_fields__)


def summarize_afml_backtest_diagnostics(
    era_corrs: Any,
    *,
    trial_srs: Optional[Sequence[float]] = None,
    trials_matrix: Optional[Union[pd.DataFrame, np.ndarray]] = None,
    y_true: Optional[Any] = None,
    y_pred: Optional[Any] = None,
    features_df: Optional[pd.DataFrame] = None,
    feature_columns: Optional[Sequence[str]] = None,
    eras: Optional[Any] = None,
    label: str = "Model",
    target_annual_sr: float = 1.0,
    periods_per_year: float = 52.0,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Build a comprehensive AFML + Numerai validation diagnostic summary dictionary."""
    corr_s = pd.Series(era_corrs, dtype=np.float64).dropna()
    arr = _clean_1d_finite(corr_s.to_numpy(dtype=np.float64))

    mean_corr = float(np.mean(arr)) if len(arr) else 0.0
    pos_era_pct = float(np.mean(arr > 0.0) * 100.0) if len(arr) else 0.0
    era_consistency_pct = float(np.mean(arr > 0.002) * 100.0) if len(arr) else 0.0

    lo_info = compute_lo_adjusted_sharpe(arr)
    dsr_info = compute_deflated_sharpe_ratio(
        arr,
        trial_srs=trial_srs,
        trials_matrix=trials_matrix,
        random_state=random_state,
    )
    dd_info = compute_drawdown_and_tuw(corr_s, is_returns=True, periods_per_year=periods_per_year)
    hhi_info = compute_hhi_concentration(arr)
    risk_info = compute_strategy_risk(arr, target_sr=target_annual_sr, periods_per_year=periods_per_year)

    pbo_val = float(np.nan)
    if trials_matrix is not None:
        pbo_res = compute_pbo_cscv(trials_matrix, random_state=random_state)
        pbo_val = float(pbo_res["pbo"])

    fnc_mean = float(np.nan)
    fnc_sharpe = float(np.nan)
    if y_true is not None and y_pred is not None and features_df is not None:
        fnc_res = compute_per_era_fnc(
            y_true,
            y_pred,
            features_df,
            eras=eras,
            feature_columns=feature_columns,
        )
        fnc_mean = float(fnc_res["fnc_mean"])
        fnc_sharpe = float(fnc_res["fnc_sharpe"])

    min_trl_eras = float(dsr_info["min_trl"])
    min_trl_years = (
        round(min_trl_eras / max(1.0, float(periods_per_year)), 2)
        if np.isfinite(min_trl_eras)
        else float(np.inf)
    )

    return AFMLBacktestSummary(
        variant=str(label),
        n_eras=int(len(arr)),
        mean_corr=round(mean_corr, 4),
        positive_era_pct=round(pos_era_pct, 2),
        era_consistency_pct=round(era_consistency_pct, 2),
        numerai_sharpe=round(float(lo_info["sr_raw"]), 4),
        lo_adjusted_sharpe=round(float(lo_info["sr_lo"]), 4),
        psr=round(float(dsr_info["psr"]), 4),
        dsr=round(float(dsr_info["dsr"]), 4),
        effective_n_trials_onc=round(float(dsr_info["effective_n_trials"]), 2),
        sidak_alpha=round(float(dsr_info["sidak_alpha"]), 4),
        min_trl_eras=round(min_trl_eras, 1) if np.isfinite(min_trl_eras) else float(np.inf),
        min_trl_years=min_trl_years,
        pbo_cscv=round(pbo_val, 4) if np.isfinite(pbo_val) else float(np.nan),
        fnc_mean=round(fnc_mean, 4) if np.isfinite(fnc_mean) else float(np.nan),
        fnc_sharpe=round(fnc_sharpe, 4) if np.isfinite(fnc_sharpe) else float(np.nan),
        corr_drawdown=round(float(dd_info["max_drawdown"]), 4),
        tuw_max_eras=int(dd_info["tuw_max_eras"]),
        tuw_max_years=round(float(dd_info["tuw_max_years"]), 2),
        hhi_pos=float(hhi_info["hhi_pos"]),
        hhi_neg=float(hhi_info["hhi_neg"]),
        hhi_time=float(hhi_info["hhi_time"]),
        strategy_fail_prob=float(risk_info["prob_strategy_failure"]),
    )


def build_compact_afml_reference_table(
    afml_diagnostics_df: pd.DataFrame,
    *,
    best_variant_name: Optional[str] = None,
) -> pd.DataFrame:
    """Select and round the key AFML backtest credibility columns for a compact, untruncated reference table."""
    if afml_diagnostics_df is None or afml_diagnostics_df.empty:
        return pd.DataFrame()
    cols = [
        c
        for c in (
            "variant",
            "n_eras",
            "numerai_sharpe",
            "lo_adjusted_sharpe",
            "psr",
            "dsr",
            "min_trl_years",
            "pbo_cscv",
            "tuw_max_years",
            "hhi_pos",
            "hhi_neg",
            "strategy_fail_prob",
        )
        if c in afml_diagnostics_df.columns
    ]
    out = afml_diagnostics_df[cols].copy().reset_index(drop=True)
    if best_variant_name is not None and "variant" in out.columns:
        is_winner = out["variant"].astype(str) == str(best_variant_name)
        if bool(is_winner.any()):
            out = pd.concat([out.loc[is_winner], out.loc[~is_winner]], axis=0, ignore_index=True)
            out["variant"] = np.where(
                out["variant"].astype(str) == str(best_variant_name),
                "[WINNER] " + out["variant"].astype(str),
                out["variant"].astype(str),
            )
    round_map = {
        "numerai_sharpe": 3,
        "lo_adjusted_sharpe": 3,
        "psr": 4,
        "dsr": 4,
        "min_trl_years": 2,
        "pbo_cscv": 4,
        "tuw_max_years": 2,
        "hhi_pos": 4,
        "hhi_neg": 4,
        "strategy_fail_prob": 4,
    }
    for col, decimals in round_map.items():
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").round(decimals)
    return out

# ===========================================================================
# PART 2 — Staking Risk, Stress Testing, Sizing & Quantitative Diagnostics
# ===========================================================================

def _clean_era_series(values: Any) -> pd.Series:
    """Coerce an era-indexed score or return input into a sorted, finite float64 Series."""
    if values is None:
        return pd.Series(dtype=np.float64)
    series = pd.Series(values, dtype=np.float64)
    series = series.replace([np.inf, -np.inf], np.nan).dropna()
    return series.sort_index()


def _annualized_cagr_pct(start_cap: float, end_cap: float, n_eras: int, periods_per_year: float = 52.0) -> float:
    """Compute annualized geometric growth rate (CAGR %) over `n_eras` weekly eras."""
    if start_cap <= 1e-12 or n_eras <= 0:
        return 0.0
    if end_cap <= 1e-12:
        return -100.0
    years = max(float(n_eras) / max(1.0, float(periods_per_year)), 1.0 / max(1.0, float(periods_per_year)))
    ratio = float(end_cap) / float(start_cap)
    return float(((ratio ** (1.0 / years)) - 1.0) * 100.0)


def _compute_parametric_var_cvar(
    returns_pct: np.ndarray,
    *,
    confidence: float = 0.98,
    total_capital: float = DEFAULT_START_CAPITAL_GBP,
) -> Dict[str, float]:
    """Compare Gaussian (bell-curve), Student-t (fat-tail), and empirical VaR / Expected Shortfall (CVaR)."""
    arr = np.asarray(returns_pct, dtype=np.float64).ravel()
    arr = arr[np.isfinite(arr)]
    alpha = float(np.clip(1.0 - float(confidence), 1e-4, 0.25))
    if len(arr) < 5 or float(np.std(arr)) <= 1e-12:
        return {
            "confidence_pct": round(float(confidence) * 100.0, 1),
            "normal_var_pct": 0.0,
            "normal_var_gbp": 0.0,
            "normal_cvar_pct": 0.0,
            "normal_cvar_gbp": 0.0,
            "student_t_df": float(np.inf),
            "student_t_var_pct": 0.0,
            "student_t_var_gbp": 0.0,
            "student_t_cvar_pct": 0.0,
            "student_t_cvar_gbp": 0.0,
            "empirical_var_pct": 0.0,
            "empirical_var_gbp": 0.0,
            "empirical_cvar_pct": 0.0,
            "empirical_cvar_gbp": 0.0,
            "fat_tail_ratio": 1.0,
            "excess_kurtosis": 0.0,
            "worst_observed_pct": 0.0,
            "worst_observed_z": 0.0,
            "gaussian_implied_recurrence_years": 0.0,
            "observed_years": round(float(len(arr)) / 52.0, 2),
        }

    mu = float(np.mean(arr))
    sigma = float(np.std(arr, ddof=1))
    z_a = float(stats.norm.ppf(alpha))
    phi_z = float(stats.norm.pdf(z_a))
    norm_var_pct = float(mu + sigma * z_a)
    norm_cvar_pct = float(mu - sigma * (phi_z / alpha))

    # Empirical historical left tail
    emp_var_pct = float(np.quantile(arr, alpha))
    tail_slice = arr[arr <= emp_var_pct]
    emp_cvar_pct = float(np.mean(tail_slice)) if len(tail_slice) > 0 else emp_var_pct

    # Gaussian implied recurrence time of the worst observed weekly shock
    worst_obs = float(np.min(arr))
    worst_z = float((worst_obs - mu) / sigma) if sigma > 1e-12 else 0.0
    p_gauss_worst = float(stats.norm.cdf(worst_z))
    gauss_rec_yrs = (1.0 / (max(p_gauss_worst, 1e-15) * 52.0)) if worst_z < -1.0 else (1.0 / 52.0)
    exc_kurt = float(stats.kurtosis(arr, fisher=True, bias=False)) if len(arr) >= 4 else 0.0
    obs_yrs = float(len(arr)) / 52.0

    # Fat-tail Student-t fit (clamped df >= 2.05 so variance & CVaR remain finite and well-behaved)
    try:
        df_fit, loc_fit, scale_fit = stats.t.fit(arr)
        df_val = float(np.clip(df_fit, 2.05, 100.0))
        scale_val = max(float(scale_fit), 1e-9)
        loc_val = float(loc_fit)
        t_q = float(stats.t.ppf(alpha, df_val))
        t_pdf = float(stats.t.pdf(t_q, df_val))
        t_var_pct = float(loc_val + scale_val * t_q)
        # Closed-form Expected Shortfall for Student-t (df > 1)
        t_cvar_pct = float(loc_val - scale_val * ((df_val + t_q * t_q) / (df_val - 1.0)) * (t_pdf / alpha))
    except Exception:
        df_val = 30.0
        t_var_pct = norm_var_pct
        t_cvar_pct = norm_cvar_pct

    # Guard against numerical inversions where Student-t reports milder tail than Gaussian
    cap_scale = float(total_capital) / 100.0
    norm_loss = max(0.0, -norm_var_pct)
    t_loss = max(0.0, -t_var_pct)
    fat_ratio = (t_loss / norm_loss) if norm_loss > 1e-6 else 1.0

    return {
        "confidence_pct": round(float(confidence) * 100.0, 1),
        "normal_var_pct": round(norm_var_pct, 3),
        "normal_var_gbp": round(norm_var_pct * cap_scale, 2),
        "normal_cvar_pct": round(norm_cvar_pct, 3),
        "normal_cvar_gbp": round(norm_cvar_pct * cap_scale, 2),
        "student_t_df": round(df_val, 2),
        "student_t_var_pct": round(t_var_pct, 3),
        "student_t_var_gbp": round(t_var_pct * cap_scale, 2),
        "student_t_cvar_pct": round(t_cvar_pct, 3),
        "student_t_cvar_gbp": round(t_cvar_pct * cap_scale, 2),
        "empirical_var_pct": round(emp_var_pct, 3),
        "empirical_var_gbp": round(emp_var_pct * cap_scale, 2),
        "empirical_cvar_pct": round(emp_cvar_pct, 3),
        "empirical_cvar_gbp": round(emp_cvar_pct * cap_scale, 2),
        "fat_tail_ratio": round(float(fat_ratio), 2),
        "excess_kurtosis": round(float(exc_kurt), 2),
        "worst_observed_pct": round(float(worst_obs), 3),
        "worst_observed_z": round(float(worst_z), 2),
        "gaussian_implied_recurrence_years": round(float(min(gauss_rec_yrs, 1e9)), 1),
        "observed_years": round(obs_yrs, 2),
    }


def _evaluate_stake_fraction_negative_cagr(
    fraction: float,
    *,
    per_era_corr: pd.Series,
    per_era_mmc: Optional[pd.Series],
    mmc_is_proxy: bool,
    basis: StakingBasis,
    total_capital: float,
    era_dates: Optional[Union[pd.Series, Mapping[Any, Any]]],
    neutral_churn: Optional[Union[float, pd.Series]],
) -> float:
    """Objective helper for `scipy.optimize.minimize_scalar`: returns negative CAGR (%) at `fraction`."""
    su = get_staking_utils_module()
    f_val = float(np.clip(fraction, 0.05, 1.0))
    pnl = su.simulate_variant_pnl(
        per_era_corr,
        basis=basis,
        per_era_mmc=per_era_mmc,
        mmc_is_proxy=mmc_is_proxy,
        total_capital=total_capital,
        era_dates=era_dates,
        neutral_churn=neutral_churn,
        stake_fraction=f_val,
    )
    n_eras = max(1, len(pnl["round_returns"]))
    return -_annualized_cagr_pct(total_capital, float(pnl["end_capital"]), n_eras)


def _format_era_label(era_val: Any, era_dates: Optional[Union[pd.Series, Mapping[Any, Any]]]) -> str:
    """Format an era index with its calendar date when available."""
    if era_val is None:
        return "N/A"
    if era_dates is not None:
        date_map = era_dates.to_dict() if isinstance(era_dates, pd.Series) else dict(era_dates)
        raw_dt = date_map.get(era_val)
        if raw_dt is not None and pd.notna(raw_dt):
            ts = pd.to_datetime(raw_dt, errors="coerce")
            if pd.notna(ts):
                return f"Era {era_val} ({ts.strftime('%Y-%m')})"
    return f"Era {era_val}"


def _build_stress_verdict(
    *,
    combined_end_gbp: float,
    total_capital: float,
    fat_tail_ratio: float,
    worst_streak_gbp: float,
) -> Tuple[str, str]:
    """Classify overall stress resilience into a simple traffic-light status + plain-English note."""
    surv_pct = (combined_end_gbp / max(total_capital, 1e-9)) * 100.0
    if surv_pct >= 55.0 and abs(worst_streak_gbp) < 0.15 * total_capital and fat_tail_ratio <= 1.6:
        status = "RESILIENT"
    elif surv_pct >= 40.0 and abs(worst_streak_gbp) < 0.30 * total_capital:
        status = "CAUTION"
    else:
        status = "FRAGILE"
    note = (
        f"Combined liquidity drought leaves £{combined_end_gbp:,.2f} ({surv_pct:.1f}% of £{total_capital:,.0f}), "
        f"worst losing streak burned £{worst_streak_gbp:,.2f}, and fat-tail 98% loss is {fat_tail_ratio:.2f}x "
        f"the normal bell-curve estimate."
    )
    return status, note



# ---------------------------------------------------------------------------
# Prediction Turnover (R1399 Neutral Churn) — Public Single-Purpose Helpers
# ---------------------------------------------------------------------------

def pairwise_rank_churn(current_ranks: pd.Series, previous_ranks: pd.Series) -> float:
    """Compute pairwise rank churn `1 - corr(current_ranks, previous_ranks)` in `[0, 1]` on shared tickers."""
    shared_tickers = current_ranks.index.intersection(previous_ranks.index)
    if len(shared_tickers) < 3:
        return float(np.nan)
    current_values = current_ranks.loc[shared_tickers].to_numpy(dtype=np.float64)
    previous_values = previous_ranks.loc[shared_tickers].to_numpy(dtype=np.float64)
    if float(np.std(current_values)) <= 1e-12 or float(np.std(previous_values)) <= 1e-12:
        return 0.0
    correlation = float(np.corrcoef(current_values, previous_values)[0, 1])
    return float(np.clip(1.0 - correlation, 0.0, 1.0)) if np.isfinite(correlation) else float(np.nan)


def neutralize_predictions_for_churn(
    predictions_array: np.ndarray,
    eras_array: np.ndarray,
    features_df: Optional[pd.DataFrame],
    feature_columns: Optional[Sequence[str]],
    neutralize_proportion: float,
    max_neutralize_features: int,
) -> Tuple[np.ndarray, bool, str]:
    """Return `(working_predictions, is_neutralized, series_name)` using AFML neutralization if features exist."""
    if features_df is None or len(features_df) != len(predictions_array):
        return predictions_array.copy(), False, "raw_prediction_churn_proxy"
    available_columns = (
        [str(col) for col in feature_columns if col in features_df.columns]
        if feature_columns is not None
        else [str(col) for col in features_df.columns if pd.api.types.is_numeric_dtype(features_df[col])]
    )
    if not available_columns:
        return predictions_array.copy(), False, "raw_prediction_churn_proxy"
    try:
        selected_columns = available_columns[: max(1, int(max_neutralize_features))]
        neutralized = neutralize_predictions(
            predictions_array,
            features_df[selected_columns],
            eras=eras_array,
            proportion=float(np.clip(neutralize_proportion, 0.0, 1.0)),
        )
        if len(neutralized) == len(predictions_array) and np.any(np.isfinite(neutralized)):
            return np.asarray(neutralized, dtype=np.float64).ravel(), True, "neutral_churn"
    except Exception:
        pass
    return predictions_array.copy(), False, "raw_prediction_churn_proxy"


def build_era_churn_sequence(
    prediction_frame: pd.DataFrame,
    lookback_submissions: int,
) -> Tuple[Dict[Any, float], Dict[Any, str]]:
    """Compute per-era mean rank churn and status (`no_history`, `missing`, `valid`) over trailing submissions."""
    window_size = max(1, int(lookback_submissions))
    churn_by_era: Dict[Any, float] = {}
    status_by_era: Dict[Any, str] = {}
    historical_ranks: List[pd.Series] = []
    for era_key, era_group in prediction_frame.groupby("era", sort=True):
        ticker_predictions = era_group.groupby("ticker", sort=False)["prediction"].mean()
        if len(ticker_predictions) < 3:
            churn_by_era[era_key], status_by_era[era_key] = float(np.nan), "missing"
            continue
        current_ranks = ticker_predictions.rank(pct=True)
        if not historical_ranks:
            churn_by_era[era_key], status_by_era[era_key] = float(np.nan), "no_history"
        else:
            pair_scores = [pairwise_rank_churn(current_ranks, prev) for prev in historical_ranks[-window_size:]]
            valid_scores = [score for score in pair_scores if np.isfinite(score)]
            churn_by_era[era_key] = float(np.mean(valid_scores)) if valid_scores else float(np.nan)
            status_by_era[era_key] = "valid" if valid_scores else "missing"
        historical_ranks.append(current_ranks)
    return churn_by_era, status_by_era


def compute_per_era_prediction_churn(
    predictions: Any,
    eras: Any,
    tickers: Optional[Any] = None,
    *,
    lookback_submissions: int = 5,
    features_df: Optional[pd.DataFrame] = None,
    feature_columns: Optional[Sequence[str]] = None,
    neutralize_proportion: float = 1.0,
    max_neutralize_features: int = 50,
    return_details: bool = False,
) -> Union[pd.Series, Dict[str, Any]]:
    """Controller computing R1399-style mean prediction churn over up to `lookback_submissions` preceding eras."""
    predictions_array = np.asarray(predictions, dtype=np.float64).ravel()
    eras_array = np.asarray(eras).ravel()
    tickers_array = np.asarray(tickers).ravel() if tickers is not None else np.empty(0)
    if len(predictions_array) == 0 or len(predictions_array) != len(eras_array) or len(tickers_array) != len(predictions_array):
        empty_series = pd.Series(dtype=np.float64, name="raw_prediction_churn_proxy")
        if return_details:
            return {"churn_series": empty_series, "status_series": pd.Series(dtype=object), "is_neutralized": False, "lookback_submissions": int(lookback_submissions)}
        return empty_series

    working_predictions, is_neutralized, series_name = neutralize_predictions_for_churn(
        predictions_array, eras_array, features_df, feature_columns, neutralize_proportion, max_neutralize_features
    )
    frame = pd.DataFrame({"era": eras_array, "ticker": tickers_array, "prediction": working_predictions}).dropna()
    if frame.empty:
        empty_series = pd.Series(dtype=np.float64, name=series_name)
        if return_details:
            return {"churn_series": empty_series, "status_series": pd.Series(dtype=object), "is_neutralized": is_neutralized, "lookback_submissions": int(lookback_submissions)}
        return empty_series

    churn_by_era, status_by_era = build_era_churn_sequence(frame, lookback_submissions)
    churn_series = pd.Series(churn_by_era, dtype=np.float64, name=series_name).sort_index()
    if not return_details:
        return churn_series
    status_series = pd.Series(status_by_era, dtype=object, name="churn_status").sort_index()
    valid_churn = churn_series.dropna()
    return {
        "churn_series": churn_series,
        "status_series": status_series,
        "is_neutralized": is_neutralized,
        "lookback_submissions": max(1, int(lookback_submissions)),
        "n_valid": int((status_series == "valid").sum()),
        "n_no_history": int((status_series == "no_history").sum()),
        "n_missing": int((status_series == "missing").sum()),
        "mean_valid_churn": round(float(valid_churn.mean()), 4) if len(valid_churn) > 0 else float(np.nan),
    }


def compute_worst_burn_streak_kadane(
    era_values: Any,
    *,
    is_currency: bool = False,
) -> Dict[str, Any]:
    """Find the worst contiguous losing streak in O(T) time via Kadane's algorithm (Joshi Q5.10).

    Works on either per-era CORR (`is_currency=False`) or per-era wallet P&L in £ (`is_currency=True`).
    Returns exact start/end eras, duration, cumulative loss (negative number), and a plain-English summary.
    """
    series = _clean_era_series(era_values)
    if series.empty:
        return {
            "has_losing_streak": False,
            "streak_len_eras": 0,
            "start_era": None,
            "end_era": None,
            "cumulative_loss": 0.0,
            "avg_loss_per_era": 0.0,
            "plain_english_summary": "No losing streak observed (empty series).",
        }

    vals = series.to_numpy(dtype=np.float64)
    idx_list = series.index.tolist()
    # Maximize negated values -> finds contiguous subarray with largest total burn
    neg_vals = -vals

    best_burn = 0.0
    best_start = -1
    best_end = -1
    cur_burn = 0.0
    cur_start = 0

    for pos, burn_val in enumerate(neg_vals):
        if cur_burn + burn_val > burn_val:
            cur_burn = cur_burn + burn_val
        else:
            cur_burn = float(burn_val)
            cur_start = pos
        if cur_burn > best_burn:
            best_burn = cur_burn
            best_start = cur_start
            best_end = pos

    if best_start < 0 or best_burn <= 1e-12:
        return {
            "has_losing_streak": False,
            "streak_len_eras": 0,
            "start_era": None,
            "end_era": None,
            "cumulative_loss": 0.0,
            "avg_loss_per_era": 0.0,
            "plain_english_summary": "Zero losing streaks — every era was flat or profitable.",
        }

    streak_len = int(best_end - best_start + 1)
    cum_loss = -float(best_burn)
    avg_loss = cum_loss / float(streak_len)
    start_era = idx_list[best_start]
    end_era = idx_list[best_end]

    if is_currency:
        summary = (
            f"Worst losing streak: {streak_len} consecutive era(s) (Eras {start_era}–{end_era}), "
            f"burning £{abs(cum_loss):,.2f} (avg £{avg_loss:,.2f}/era)."
        )
    else:
        summary = (
            f"Worst CORR losing streak: {streak_len} consecutive era(s) (Eras {start_era}–{end_era}), "
            f"cumulative CORR {cum_loss:+.4f} (avg {avg_loss:+.4f}/era)."
        )

    return {
        "has_losing_streak": True,
        "streak_len_eras": streak_len,
        "start_era": start_era,
        "end_era": end_era,
        "cumulative_loss": round(cum_loss, 2 if is_currency else 5),
        "avg_loss_per_era": round(avg_loss, 2 if is_currency else 5),
        "plain_english_summary": summary,
    }



# ---------------------------------------------------------------------------
# Markov Regime Transitions & Causal Expanding Market Thermometer
# ---------------------------------------------------------------------------

def estimate_markov_transition_matrix(
    state_sequence: Sequence[int],
    num_states: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Estimate 1-step P, 4-step P^4, 12-step P^12 transition matrices and stationary vector via NumPy."""
    transition_counts = np.zeros((num_states, num_states), dtype=np.float64)
    for current_state, next_state in zip(state_sequence[:-1], state_sequence[1:]):
        transition_counts[current_state, next_state] += 1.0
    row_totals = transition_counts.sum(axis=1, keepdims=True)
    transition_matrix = np.where(row_totals > 0.0, transition_counts / np.maximum(row_totals, 1.0), 1.0 / float(num_states))
    four_step_matrix = np.linalg.matrix_power(transition_matrix, 4)
    twelve_step_matrix = np.linalg.matrix_power(transition_matrix, 12)
    stationary_matrix = np.linalg.matrix_power(transition_matrix, 128)
    stationary_vector = np.mean(stationary_matrix, axis=0)
    stationary_sum = float(np.sum(stationary_vector))
    stationary_vector = stationary_vector / stationary_sum if stationary_sum > 1e-12 else np.full(num_states, 1.0 / float(num_states))
    return transition_matrix, four_step_matrix, twelve_step_matrix, stationary_vector


def compute_markov_regime_transitions(
    regime_labels: pd.Series,
    ordered_regimes: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Controller estimating 3x3 Markov transition matrix P, P^4/P^12, expected Stress run, and occupancy."""
    clean_labels = pd.Series(regime_labels).dropna()
    states = list(ordered_regimes) if ordered_regimes else sorted(clean_labels.astype(str).unique().tolist())
    state_index_map = {str(state): idx for idx, state in enumerate(states)}
    state_sequence = [state_index_map[str(label)] for label in clean_labels.tolist() if str(label) in state_index_map]
    if len(state_sequence) < 2 or not states:
        empty_df = pd.DataFrame()
        return {"transition_matrix_df": empty_df, "transition_p4_df": empty_df, "transition_p12_df": empty_df, "stationary_distribution": {}, "expected_stress_duration_eras": float(np.nan), "stress_persistence_prob": float(np.nan), "plain_english_summary": "Insufficient eras to estimate Markov regime transitions."}

    transition_matrix, four_step_matrix, twelve_step_matrix, stationary_vector = estimate_markov_transition_matrix(state_sequence, len(states))
    short_labels = [state.split("(")[0].strip() for state in states]
    stress_persistence = float(transition_matrix[0, 0])
    expected_stress_duration = (1.0 / max(1.0 - stress_persistence, 1e-6)) if stress_persistence < 0.9999 else float(len(state_sequence))
    stationary_map = {label: round(float(prob), 3) for label, prob in zip(short_labels, stationary_vector)}
    summary = (
        f"Markov Regime Persistence: P({short_labels[0]}->{short_labels[0]})={stress_persistence * 100:.1f}% "
        f"(expected {short_labels[0]} run = {expected_stress_duration:.1f} eras; "
        f"4-wk P4={float(four_step_matrix[0, 0]) * 100:.1f}%, 12-wk P12={float(twelve_step_matrix[0, 0]) * 100:.1f}%)."
    )
    return {
        "transition_matrix_df": pd.DataFrame(np.round(transition_matrix, 3), index=short_labels, columns=short_labels),
        "transition_p4_df": pd.DataFrame(np.round(four_step_matrix, 3), index=short_labels, columns=short_labels),
        "transition_p12_df": pd.DataFrame(np.round(twelve_step_matrix, 3), index=short_labels, columns=short_labels),
        "stationary_distribution": stationary_map,
        "expected_stress_duration_eras": round(float(expected_stress_duration), 2),
        "stress_persistence_prob": round(stress_persistence, 3),
        "plain_english_summary": summary,
    }


def classify_thermometer_regimes(
    thermometer: pd.Series,
    *,
    q_lo: float,
    q_hi: float,
    stress_label: str,
    normal_label: str,
    calm_label: str,
    regime_mode: str = "ex_post",
    causal_min_history: int = 20,
    causal_embargo_eras: int = 0,
) -> Tuple[pd.Series, float, float, str]:
    """Label eras into Stress/Normal/Calm via retrospective quantiles or vectorized pandas causal expanding quantiles."""
    mode_clean = str(regime_mode or "ex_post").strip().lower()
    if mode_clean not in ("ex_post", "causal_expanding"):
        raise ValueError(f"regime_mode must be 'ex_post' or 'causal_expanding', got {regime_mode!r}")
    low_global = float(thermometer.quantile(q_lo))
    high_global = float(thermometer.quantile(q_hi))
    min_history = max(5, int(causal_min_history))
    embargo_eras = max(0, int(causal_embargo_eras))
    if mode_clean == "ex_post" or len(thermometer) <= min_history + embargo_eras:
        labels = np.where(thermometer <= low_global, stress_label, np.where(thermometer >= high_global, calm_label, normal_label))
        return pd.Series(labels, index=thermometer.index, name="market_regime"), low_global, high_global, "ex_post (retrospective global quantiles — non-causal attribution)"

    past_series = thermometer.shift(1 + embargo_eras)
    low_expanding = past_series.expanding(min_periods=min_history).quantile(q_lo)
    high_expanding = past_series.expanding(min_periods=min_history).quantile(q_hi)
    valid_mask = low_expanding.notna() & high_expanding.notna()
    raw_labels = np.select(
        [thermometer <= low_expanding, thermometer >= high_expanding],
        [stress_label, calm_label],
        default=normal_label,
    )
    regime_series = pd.Series(raw_labels, index=thermometer.index, dtype=object, name="market_regime").where(valid_mask)
    mode_description = f"causal_expanding (expanding past quantiles, min_history={min_history}e, embargo={embargo_eras}e — zero future lookahead)"
    return regime_series, low_global, high_global, mode_description


def compute_turbulence_regime_analysis(
    era_corrs_by_variant: Mapping[str, Any],
    *,
    primary_variant: Optional[str] = None,
    benchmark_era_corrs: Optional[Any] = None,
    mmc_by_variant: Optional[Mapping[str, Any]] = None,
    basis: StakingBasis = DEFAULT_HEADLINE_STAKING_BASIS,
    total_capital: float = DEFAULT_START_CAPITAL_GBP,
    era_dates: Optional[Union[pd.Series, Mapping[Any, Any]]] = None,
    neutral_churn_by_variant: Optional[Mapping[str, Any]] = None,
    stress_quantile: float = 0.20,
    calm_quantile: float = 0.80,
    regime_mode: str = "ex_post",
    causal_min_history: int = 20,
    causal_embargo_eras: int = 0,
) -> Dict[str, Any]:
    """Slice validation performance & £1,000 wallet impact into Stress, Normal, and Calm regimes plus Markov transitions.

    Uses `benchmark_era_corrs` (e.g. Numerai v6 Benchmark Ceiling) as an external market-health indicator
    when provided; otherwise uses the primary variant's own era distribution as a self-stress fallback.
    Supports `regime_mode='ex_post'` (retrospective attribution) or `'causal_expanding'` (no look-ahead).
    """
    su = get_staking_utils_module()
    clean_map: Dict[str, pd.Series] = {}
    for v_name, raw_s in era_corrs_by_variant.items():
        cs = _clean_era_series(raw_s)
        if len(cs) >= 5:
            clean_map[str(v_name)] = cs

    if not clean_map:
        return {
            "regime_df": pd.DataFrame(),
            "regime_source": "none",
            "regime_mode": str(regime_mode),
            "regime_labels": pd.Series(dtype=object),
            "markov_transitions": compute_markov_regime_transitions(pd.Series(dtype=object)),
            "primary_variant": primary_variant,
            "verdict_status": "CAUTION",
            "plain_english_summary": "Insufficient eras to evaluate market turbulence regimes.",
        }

    target_primary = str(primary_variant) if (primary_variant and str(primary_variant) in clean_map) else next(iter(clean_map))

    bench_s = _clean_era_series(benchmark_era_corrs)
    if len(bench_s) >= 5:
        thermometer = bench_s
        regime_source = "Numerai v6 Benchmark Era CORR (external market health)"
    else:
        thermometer = clean_map[target_primary]
        regime_source = f"{target_primary} Era CORR (internal self-stress fallback)"

    q_lo = float(np.clip(stress_quantile, 0.05, 0.40))
    q_hi = float(np.clip(calm_quantile, 0.60, 0.95))
    stress_label = f"Market Stress (Worst {int(round(q_lo * 100))}%)"
    normal_label = f"Normal Market (Mid {int(round((q_hi - q_lo) * 100))}%)"
    calm_label = f"Calm / Tailwind (Top {int(round((1.0 - q_hi) * 100))}%)"
    ordered_regimes = (stress_label, normal_label, calm_label)

    regime_labels, lo_cut, hi_cut, mode_desc = classify_thermometer_regimes(
        thermometer,
        q_lo=q_lo,
        q_hi=q_hi,
        stress_label=stress_label,
        normal_label=normal_label,
        calm_label=calm_label,
        regime_mode=regime_mode,
        causal_min_history=causal_min_history,
        causal_embargo_eras=causal_embargo_eras,
    )
    markov_info = compute_markov_regime_transitions(regime_labels, ordered_regimes=ordered_regimes)

    mmc_map = mmc_by_variant or {}
    churn_map = neutral_churn_by_variant or {}
    rows: List[Dict[str, Any]] = []

    for v_name, corr_s in clean_map.items():
        v_mmc = mmc_map.get(v_name)
        v_churn = churn_map.get(v_name)
        pnl_res = su.simulate_variant_pnl(
            corr_s,
            basis=basis,
            per_era_mmc=v_mmc,
            mmc_is_proxy=True,
            total_capital=total_capital,
            era_dates=era_dates,
            neutral_churn=v_churn,
        )
        round_pnls = pd.Series(pnl_res["round_pnls_gbp"], dtype=np.float64)
        round_rets = pd.Series(pnl_res["round_returns"], dtype=np.float64)
        common_idx = corr_s.index.intersection(regime_labels.index)
        if len(common_idx) == 0:
            continue
        aligned_reg = regime_labels.loc[common_idx]
        aligned_corr = corr_s.loc[common_idx]
        aligned_gbp = round_pnls.reindex(common_idx).fillna(0.0)
        aligned_ret = round_rets.reindex(common_idx).fillna(0.0)
        aligned_mmc = (
            _clean_era_series(v_mmc).reindex(common_idx)
            if v_mmc is not None and len(_clean_era_series(v_mmc)) > 0
            else pd.Series(np.nan, index=common_idx, dtype=np.float64)
        )

        for reg_name in ordered_regimes:
            mask = (aligned_reg == reg_name).to_numpy()
            n_e = int(np.sum(mask))
            if n_e == 0:
                continue
            c_sub = aligned_corr.to_numpy(dtype=np.float64)[mask]
            g_sub = aligned_gbp.to_numpy(dtype=np.float64)[mask]
            r_sub = aligned_ret.to_numpy(dtype=np.float64)[mask]
            m_sub = aligned_mmc.to_numpy(dtype=np.float64)[mask]
            m_fin = m_sub[np.isfinite(m_sub)]
            std_c = float(np.std(c_sub, ddof=1)) if n_e >= 2 else 0.0
            sr_c = float(np.mean(c_sub) / std_c) if std_c > 1e-12 else 0.0
            rows.append({
                "variant": v_name,
                "regime": reg_name,
                "n_eras": n_e,
                "mean_corr": round(float(np.mean(c_sub)), 4),
                "positive_era_pct": round(float(np.mean(c_sub > 0.0) * 100.0), 1),
                "sharpe": round(sr_c, 3),
                "mean_mmc": round(float(np.mean(m_fin)), 4) if len(m_fin) > 0 else float(np.nan),
                "avg_round_return_pct": round(float(np.mean(r_sub) * 100.0), 2),
                "avg_gbp_per_era": round(float(np.mean(g_sub)), 2),
                "cumulative_gbp_impact": round(float(np.sum(g_sub)), 2),
                "worst_era_gbp": round(float(np.min(g_sub)), 2),
            })

    regime_df = pd.DataFrame(rows)
    verdict_status = "CAUTION"
    summary = "Insufficient stress-regime observations for verdict."
    if not regime_df.empty:
        p_stress = regime_df.loc[
            (regime_df["variant"] == target_primary) & (regime_df["regime"] == stress_label)
        ]
        p_normal = regime_df.loc[
            (regime_df["variant"] == target_primary) & (regime_df["regime"] == normal_label)
        ]
        if not p_stress.empty:
            s_corr = float(p_stress["mean_corr"].to_numpy()[0])
            s_gbp = float(p_stress["cumulative_gbp_impact"].to_numpy()[0])
            s_hit = float(p_stress["positive_era_pct"].to_numpy()[0])
            n_gbp = float(p_normal["cumulative_gbp_impact"].to_numpy()[0]) if not p_normal.empty else 0.0
            if s_corr > 0.002 and s_gbp >= 0.0:
                verdict_status = "RESILIENT"
                summary = (
                    f"{target_primary} holds up during Market Stress: mean CORR {s_corr:+.4f} "
                    f"({s_hit:.0f}% winning eras), earning £{s_gbp:+,.2f} during the worst 20% market eras "
                    f"(vs. £{n_gbp:+,.2f} in normal eras)."
                )
            elif s_corr >= -0.002 and s_gbp > -0.05 * total_capital:
                verdict_status = "CAUTION"
                summary = (
                    f"{target_primary} softens during Market Stress: mean CORR {s_corr:+.4f} "
                    f"({s_hit:.0f}% winning eras), P&L impact £{s_gbp:+,.2f} across the worst 20% market eras "
                    f"(most profits come from normal/calm periods: £{n_gbp:+,.2f} in normal eras)."
                )
            else:
                verdict_status = "FRAGILE"
                summary = (
                    f"{target_primary} struggles in Market Stress: mean CORR {s_corr:+.4f} "
                    f"({s_hit:.0f}% winning eras), burning £{s_gbp:+,.2f} during the worst 20% market eras."
                )

    return {
        "regime_df": regime_df,
        "regime_source": regime_source,
        "regime_mode": mode_desc,
        "regime_labels": regime_labels,
        "ordered_regimes": ordered_regimes,
        "markov_transitions": markov_info,
        "stress_cutoff": round(lo_cut, 5),
        "calm_cutoff": round(hi_cut, 5),
        "primary_variant": target_primary,
        "verdict_status": verdict_status,
        "plain_english_summary": summary,
    }

# ---------------------------------------------------------------------------
# 3. Fat-Tail VaR / CVaR, Kadane Burn Streak & Liquidity-Drought Stress Suite
# ---------------------------------------------------------------------------

def compute_tail_risk_and_stress_suite(
    per_era_corr: pd.Series,
    *,
    per_era_mmc: Optional[pd.Series] = None,
    mmc_is_proxy: bool = False,
    basis: StakingBasis = DEFAULT_HEADLINE_STAKING_BASIS,
    total_capital: float = DEFAULT_START_CAPITAL_GBP,
    era_dates: Optional[Union[pd.Series, Mapping[Any, Any]]] = None,
    neutral_churn: Optional[Union[float, pd.Series]] = None,
    nmr_crash_pct: float = -50.0,
    pf_collapse_factor: float = 0.25,
    friction_pct: float = 2.0,
) -> Dict[str, Any]:
    """Compute Gaussian vs. Student-t fat-tail VaR/CVaR, Kadane burn streak, and liquidity-drought shocks.

    Translates Joshi Q2.29 (VaR & fat tails), Q2.49 (transaction friction & LTCM liquidity drought), and
    Q5.10 (Kadane worst contiguous losing streak) into plain-English £1,000 Numerai staking metrics.
    """
    su = get_staking_utils_module()
    corr_s = _clean_era_series(per_era_corr)
    cap = max(1.0, float(total_capital))
    if corr_s.empty:
        return {
            "tail_risk_df": pd.DataFrame(),
            "stress_scenarios_df": pd.DataFrame(),
            "kadane_corr": compute_worst_burn_streak_kadane(corr_s, is_currency=False),
            "kadane_gbp": compute_worst_burn_streak_kadane(corr_s, is_currency=True),
            "baseline_pnl": {},
            "weekly_pnl_gbp": pd.Series(dtype=np.float64),
            "student_t_df": float(np.inf),
            "fat_tail_ratio_98": 1.0,
            "verdict_status": "CAUTION",
            "plain_english_summary": "No validation eras available for tail-risk stress testing.",
        }

    # 1. Baseline Realistic Live simulation (matching headline StakingBasis)
    base_pnl = su.simulate_variant_pnl(
        corr_s,
        basis=basis,
        per_era_mmc=per_era_mmc,
        mmc_is_proxy=mmc_is_proxy,
        total_capital=cap,
        era_dates=era_dates,
        neutral_churn=None,
    )
    weekly_gbp = pd.Series(base_pnl["round_pnls_gbp"], dtype=np.float64)
    # Compounding-invariant weekly wallet return % = round_pnl / open_era_equity * 100 (NOT round_pnl / initial_cap!)
    if "per_era_wallet_return_pct" in base_pnl and len(base_pnl["per_era_wallet_return_pct"]) == len(weekly_gbp):
        weekly_ret_pct = pd.Series(base_pnl["per_era_wallet_return_pct"], dtype=np.float64)
    else:
        weekly_ret_pct = (weekly_gbp / cap) * 100.0
    weekly_gbp_normalized = (weekly_ret_pct / 100.0) * cap

    # 2. Fat-tail VaR & Expected Shortfall (CVaR) at 98% (1-in-50 weeks) and 99% (1-in-100 weeks)
    tail_98 = _compute_parametric_var_cvar(weekly_ret_pct.to_numpy(dtype=np.float64), confidence=0.98, total_capital=cap)
    tail_99 = _compute_parametric_var_cvar(weekly_ret_pct.to_numpy(dtype=np.float64), confidence=0.99, total_capital=cap)
    tail_risk_df = pd.DataFrame([tail_98, tail_99])

    # 3. Kadane worst contiguous burn streak (in both CORR and £; annotate settlement lag for equity alignment)
    kadane_corr = compute_worst_burn_streak_kadane(corr_s, is_currency=False)
    kadane_gbp = compute_worst_burn_streak_kadane(weekly_gbp, is_currency=True)
    kadane_gbp["settlement_rounds"] = int(basis.settlement_rounds)

    # 4. Liquidity-Drought & Real-World Friction Stress Scenarios (12-week lockup reality check)
    eff_churn_input = neutral_churn
    if eff_churn_input is None:
        eff_churn_label = "No measured churn (assumed 0.15 stress turnover)"
        stress_churn_val: Union[float, pd.Series] = 0.15
    else:
        if isinstance(eff_churn_input, pd.Series) and len(eff_churn_input.dropna()) > 0:
            mean_ch = float(eff_churn_input.dropna().mean())
            eff_churn_label = f"Measured prediction churn (avg {mean_ch:.3f})"
            stress_churn_val = eff_churn_input
        else:
            stress_churn_val = float(eff_churn_input)
            eff_churn_label = f"Provided churn ({stress_churn_val:.3f})"

    # Apply R1399 churn rule counterfactually across all eras in the friction scenario so its cost is visible
    churn_basis = dataclass_replace(basis, payout_rule="r1399", label=f"Churn + {friction_pct:g}% FX Spread")
    pnl_churn = su.simulate_variant_pnl(
        corr_s,
        basis=churn_basis,
        per_era_mmc=per_era_mmc,
        mmc_is_proxy=mmc_is_proxy,
        total_capital=cap,
        era_dates=era_dates,
        neutral_churn=stress_churn_val,
        round_trip_friction_pct=float(friction_pct),
    )

    pf_low = min(float(pf_collapse_factor), float(basis.payout_factor))
    pf_basis = dataclass_replace(basis, payout_factor=pf_low, label=f"Pool Crowding (PF={pf_low:g})")
    pnl_pf = su.simulate_variant_pnl(
        corr_s,
        basis=pf_basis,
        per_era_mmc=per_era_mmc,
        mmc_is_proxy=mmc_is_proxy,
        total_capital=cap,
        era_dates=era_dates,
        neutral_churn=None,
    )

    # Synthetic NMR/GBP crash curve: starts at £10/NMR and crashes smoothly into the worst burn window
    n_e = len(corr_s)
    crash_mult = max(0.10, 1.0 + float(nmr_crash_pct) / 100.0)
    fx_path = np.full(n_e, 10.0, dtype=np.float64)
    crash_start = max(0, n_e // 2)
    crash_span = max(1, min(12, n_e - crash_start))
    fx_path[crash_start : crash_start + crash_span] = np.linspace(10.0, 10.0 * crash_mult, crash_span)
    if crash_start + crash_span < n_e:
        fx_path[crash_start + crash_span :] = 10.0 * crash_mult
    fx_series = pd.Series(fx_path, index=corr_s.index, dtype=np.float64)

    pnl_fx = su.simulate_variant_pnl(
        corr_s,
        basis=basis,
        per_era_mmc=per_era_mmc,
        mmc_is_proxy=mmc_is_proxy,
        total_capital=cap,
        era_dates=era_dates,
        nmr_gbp_prices=fx_series,
    )

    combined_basis = dataclass_replace(basis, payout_rule="r1399", payout_factor=pf_low, label="Combined Liquidity Drought")
    pnl_combined = su.simulate_variant_pnl(
        corr_s,
        basis=combined_basis,
        per_era_mmc=per_era_mmc,
        mmc_is_proxy=mmc_is_proxy,
        total_capital=cap,
        era_dates=era_dates,
        neutral_churn=stress_churn_val,
        nmr_gbp_prices=fx_series,
        round_trip_friction_pct=float(friction_pct),
    )

    scenario_specs = [
        ("1. Baseline Realistic Live", "Headline PF & MMC rules (no extra FX/spread shock)", base_pnl),
        (f"2. Churn + {friction_pct:g}% Spread Friction", f"{eff_churn_label} + {friction_pct:g}% NMR buy/sell spread", pnl_churn),
        (f"3. Pool Crowding (PF={pf_low:g})", "Numerai stake pool doubles -> payout factor cut", pnl_pf),
        (f"4. NMR Crash ({nmr_crash_pct:+.0f}% GBP)", "NMR token halves in GBP while capital is locked 12w", pnl_fx),
        ("5. Combined Liquidity Drought", f"Churn + {friction_pct:g}% spread + PF={pf_low:g} + NMR {nmr_crash_pct:+.0f}%", pnl_combined),
    ]
    scenario_rows: List[Dict[str, Any]] = []
    for s_name, s_desc, s_pnl in scenario_specs:
        end_gbp = float(s_pnl["end_capital"])
        ret_pct = ((end_gbp - cap) / cap) * 100.0
        scenario_rows.append({
            "scenario": s_name,
            "what_happens": s_desc,
            "end_capital_gbp": round(end_gbp, 2),
            "net_profit_gbp": round(end_gbp - cap, 2),
            "total_return_pct": round(ret_pct, 2),
            "worst_dip_pct": round(float(s_pnl["money_drawdown_pct"]), 2),
        })
    stress_df = pd.DataFrame(scenario_rows)

    verdict_status, verdict_note = _build_stress_verdict(
        combined_end_gbp=float(pnl_combined["end_capital"]),
        total_capital=cap,
        fat_tail_ratio=float(tail_98["fat_tail_ratio"]),
        worst_streak_gbp=float(kadane_gbp["cumulative_loss"]),
    )

    return {
        "tail_risk_df": tail_risk_df,
        "stress_scenarios_df": stress_df,
        "kadane_corr": kadane_corr,
        "kadane_gbp": kadane_gbp,
        "baseline_pnl": base_pnl,
        "weekly_pnl_gbp": weekly_gbp,
        "weekly_pnl_normalized_gbp": weekly_gbp_normalized,
        "weekly_return_pct": weekly_ret_pct,
        "student_t_df": float(tail_98["student_t_df"]),
        "fat_tail_ratio_98": float(tail_98["fat_tail_ratio"]),
        "excess_kurtosis": float(tail_98["excess_kurtosis"]),
        "gaussian_implied_recurrence_years": float(tail_98["gaussian_implied_recurrence_years"]),
        "verdict_status": verdict_status,
        "plain_english_summary": verdict_note,
    }


# ---------------------------------------------------------------------------
# 4. Stake Sizing (Kelly Buffer), Importance-Sampled Rare Crashes & P&L Levers
#    (Written explicitly in clear Data Science & business language)
# ---------------------------------------------------------------------------

def optimize_stake_fraction(
    per_era_corr: pd.Series,
    *,
    per_era_mmc: Optional[pd.Series] = None,
    mmc_is_proxy: bool = False,
    basis: StakingBasis = DEFAULT_HEADLINE_STAKING_BASIS,
    total_capital: float = DEFAULT_START_CAPITAL_GBP,
    era_dates: Optional[Union[pd.Series, Mapping[Any, Any]]] = None,
    neutral_churn: Optional[Union[float, pd.Series]] = None,
    max_drawdown_cap_pct: float = -10.0,
    fractions: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Find how much of your £1,000 wallet to deploy vs. keep as a cash safety buffer (Fractional Kelly).

    Plain-English concept: when returns fluctuate, a big loss hurts more than an equal percentage gain helps
    (a -50% drop needs +100% just to break even). This helper sweeps wallet deployment from 10% to 100% to
    compare annualized compounded growth (CAGR) against worst peak-to-trough dips.
    """
    su = get_staking_utils_module()
    corr_s = _clean_era_series(per_era_corr)
    cap = max(1.0, float(total_capital))
    grid = list(fractions) if fractions is not None else [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00]
    if corr_s.empty:
        return {
            "sizing_grid_df": pd.DataFrame(),
            "in_sample_cagr_max_fraction": 0.0,
            "half_cagr_max_fraction": 0.0,
            "recommended_fraction": 0.0,
            "recommended_row": {},
            "full_deployment_row": {},
            "plain_english_summary": "No validation eras available to optimize stake deployment.",
        }

    rows: List[Dict[str, Any]] = []
    for f_raw in grid:
        f_val = float(np.clip(f_raw, 0.05, 1.0))
        pnl = su.simulate_variant_pnl(
            corr_s,
            basis=basis,
            per_era_mmc=per_era_mmc,
            mmc_is_proxy=mmc_is_proxy,
            total_capital=cap,
            era_dates=era_dates,
            neutral_churn=neutral_churn,
            stake_fraction=f_val,
        )
        n_e = max(1, len(pnl["round_returns"]))
        end_gbp = float(pnl["end_capital"])
        cagr_pct = _annualized_cagr_pct(cap, end_gbp, n_e)
        # Arithmetic annualized rate using compounding-invariant per-era wallet return % (NOT / initial_cap!)
        if "per_era_wallet_return_pct" in pnl and len(pnl["per_era_wallet_return_pct"]) > 0:
            weekly_simple = pd.Series(pnl["per_era_wallet_return_pct"], dtype=np.float64).to_numpy(dtype=np.float64) / 100.0
        else:
            weekly_simple = pd.Series(pnl["round_pnls_gbp"], dtype=np.float64).to_numpy(dtype=np.float64) / cap
        arith_ann_pct = float(np.mean(weekly_simple) * 52.0 * 100.0) if len(weekly_simple) > 0 else 0.0
        dd_pct = float(pnl["money_drawdown_pct"])
        rows.append({
            "wallet_deployed_pct": round(f_val * 100.0, 1),
            "cash_buffer_pct": round((1.0 - f_val) * 100.0, 1),
            "stake_fraction": round(f_val, 3),
            "end_capital_gbp": round(end_gbp, 2),
            "total_return_pct": round(float(pnl["total_return_pct"]), 2),
            "compounded_cagr_pct": round(cagr_pct, 2),
            "arithmetic_annual_pct": round(arith_ann_pct, 2),
            "volatility_drag_pct": round(max(0.0, arith_ann_pct - cagr_pct), 2),
            "worst_dip_pct": round(dd_pct, 2),
        })

    sizing_df = pd.DataFrame(rows)

    # Continuous optimization via SciPy for exact Full-Kelly fraction in [0.05, 1.0]
    opt = optimize.minimize_scalar(
        _evaluate_stake_fraction_negative_cagr_bound,
        bounds=(0.05, 1.0),
        method="bounded",
        args=(corr_s, per_era_mmc, mmc_is_proxy, basis, cap, era_dates, neutral_churn),
        options={"xatol": 1e-3},
    )
    opt_x = float(np.clip(opt.x, 0.05, 1.0)) if getattr(opt, "success", False) else 1.0
    opt_cagr = -float(opt.fun) if getattr(opt, "success", False) else float(sizing_df["compounded_cagr_pct"].max())
    # Compare bounded optimum against discrete grid max (handles boundary solutions like f=1.0 cleanly)
    grid_best_idx = sizing_df["compounded_cagr_pct"].idxmax()
    grid_best_cagr = float(sizing_df.loc[grid_best_idx, "compounded_cagr_pct"])
    grid_best_f = float(sizing_df.loc[grid_best_idx, "stake_fraction"])
    if grid_best_cagr >= opt_cagr - 1e-6:
        full_kelly = grid_best_f
        max_cagr = grid_best_cagr
    else:
        full_kelly = opt_x
        max_cagr = opt_cagr
    if max_cagr <= 0.0:
        full_kelly = 0.0
        half_kelly = 0.0
    else:
        half_kelly = round(0.5 * full_kelly, 3)

    # Drawdown-capped recommendation: highest CAGR among fractions <= full_kelly respecting `max_drawdown_cap_pct`
    dd_cap = -abs(float(max_drawdown_cap_pct))
    safe_rows = sizing_df.loc[
        (sizing_df["worst_dip_pct"] >= dd_cap) & (sizing_df["stake_fraction"] <= full_kelly + 1e-9)
    ]
    if not safe_rows.empty and float(safe_rows["compounded_cagr_pct"].max()) > 0.0:
        best_idx = safe_rows["compounded_cagr_pct"].idxmax()
        rec_row = safe_rows.loc[best_idx].to_dict()
        rec_frac = float(rec_row["stake_fraction"])
    elif full_kelly <= 0.0:
        rec_frac = 0.0
        rec_row = next(iter(sizing_df.to_dict(orient="records")), {})
    else:
        # Closest grid row to Half-Kelly
        diffs = np.abs(sizing_df["stake_fraction"].to_numpy(dtype=np.float64) - half_kelly)
        rec_row = sizing_df.to_dict(orient="records")[int(np.argmin(diffs))]
        rec_frac = float(rec_row["stake_fraction"])

    full_row = sizing_df.to_dict(orient="records")[-1]
    if full_kelly <= 0.0:
        summary = (
            "Negative expected compounding growth across all deployment levels — keep 100% in cash "
            "(0% deployed) until validation edge improves."
        )
    else:
        summary = (
            f"Recommended deployment: {rec_frac * 100.0:.0f}% of wallet ({(1.0 - rec_frac) * 100.0:.0f}% cash buffer) "
            f"gives {rec_row['compounded_cagr_pct']:+.2f}%/yr compounded growth (£{rec_row['end_capital_gbp']:,.2f} end) "
            f"with a {rec_row['worst_dip_pct']:.2f}% worst dip "
            f"(In-Sample Historical CAGR-Max: {full_kelly * 100.0:.0f}% — NOT a robust forward Kelly estimate; "
            f"Half-Historical-CAGR safety rule: {half_kelly * 100.0:.0f}%)."
        )

    return {
        "sizing_grid_df": sizing_df,
        "in_sample_cagr_max_fraction": round(full_kelly, 3),
        "half_cagr_max_fraction": round(half_kelly, 3),
        "recommended_fraction": round(rec_frac, 3),
        "recommended_row": rec_row,
        "full_deployment_row": full_row,
        "max_drawdown_cap_pct": dd_cap,
        "plain_english_summary": summary,
    }


def _evaluate_stake_fraction_negative_cagr_bound(
    fraction: float,
    per_era_corr: pd.Series,
    per_era_mmc: Optional[pd.Series],
    mmc_is_proxy: bool,
    basis: StakingBasis,
    total_capital: float,
    era_dates: Optional[Union[pd.Series, Mapping[Any, Any]]],
    neutral_churn: Optional[Union[float, pd.Series]],
) -> float:
    """Positional-argument adapter for `scipy.optimize.minimize_scalar` (no lambdas)."""
    return _evaluate_stake_fraction_negative_cagr(
        fraction,
        per_era_corr=per_era_corr,
        per_era_mmc=per_era_mmc,
        mmc_is_proxy=mmc_is_proxy,
        basis=basis,
        total_capital=total_capital,
        era_dates=era_dates,
        neutral_churn=neutral_churn,
    )


def estimate_rare_drawdown_importance_sampling(
    per_era_corr: pd.Series,
    *,
    per_era_mmc: Optional[pd.Series] = None,
    mmc_is_proxy: bool = False,
    basis: StakingBasis = DEFAULT_HEADLINE_STAKING_BASIS,
    total_capital: float = DEFAULT_START_CAPITAL_GBP,
    era_dates: Optional[Union[pd.Series, Mapping[Any, Any]]] = None,
    neutral_churn: Optional[Union[float, pd.Series]] = None,
    drawdown_thresholds_pct: Sequence[float] = (-5.0, -10.0, -20.0),
    n_sims: int = 1000,
    block_size: int = 12,
    tilt_strength: Optional[float] = None,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Estimate rare drawdown odds via exponential-tilting importance sampling vs. standard Monte Carlo.

    Data-science intuition: just like oversampling a rare class in classification and reweighting by
    inverse class frequency so predictions stay unbiased, this deliberately samples more losing 12-week
    blocks so rare crashes actually happen, then multiplies each path by its exact probability ratio.
    """
    su = get_staking_utils_module()
    corr_s = _clean_era_series(per_era_corr)
    cap = max(1.0, float(total_capital))
    thresholds = [-abs(float(t)) for t in drawdown_thresholds_pct]

    if corr_s.empty or len(corr_s) < 6:
        return {
            "tail_comparison_df": pd.DataFrame(),
            "tilt_lambda": 0.0,
            "effective_sample_size": 0.0,
            "ess_ratio_pct": 0.0,
            "n_sims": 0,
            "plain_english_summary": "Insufficient eras for rare-event importance sampling.",
        }

    eff_mmc: Optional[pd.Series] = None
    if basis.use_mmc and per_era_mmc is not None:
        raw_m = _clean_era_series(per_era_mmc)
        if len(raw_m) > 0:
            eff_mmc = raw_m * float(basis.mmc_haircut)

    era_returns, _ = su._compute_clipped_era_returns(
        corr_s,
        per_era_mmc=eff_mmc,
        mmc_is_proxy=mmc_is_proxy,
        payout_factor=float(basis.payout_factor),
        payout_rule=str(basis.payout_rule),
        neutral_churn=neutral_churn,
        era_dates=era_dates,
    )
    ret_arr = era_returns.to_numpy(dtype=np.float64)
    n_t = len(ret_arr)
    n_s = max(50, int(n_sims))
    b_size = min(max(1, int(block_size)), n_t)
    n_blocks = int(np.ceil(float(n_t) / float(b_size)))

    # Precompute circular block-return sums S_b for all n_t possible block starts
    offsets = np.arange(b_size, dtype=np.int64)
    block_matrix = ret_arr[(np.arange(n_t, dtype=np.int64)[:, None] + offsets[None, :]) % n_t]
    block_sums = block_matrix.sum(axis=1)
    block_std = float(np.std(block_sums))

    # Choose a moderate exponential tilt so losing blocks are oversampled without collapsing ESS
    if tilt_strength is not None:
        lam = max(0.0, float(tilt_strength))
    elif block_std > 1e-9:
        lam = float(np.clip(0.55 / (block_std * np.sqrt(float(max(1, n_blocks)))), 0.05, 8.0))
    else:
        lam = 0.0

    # Uniform base block probabilities p_b = 1/n_t vs tilted probabilities q_b proportional to exp(-lam * S_b)
    log_q_unnorm = -lam * block_sums
    log_q_unnorm -= float(np.max(log_q_unnorm))
    q_weights = np.exp(log_q_unnorm)
    q_probs = q_weights / float(np.sum(q_weights))
    log_p = -np.log(float(n_t))
    log_q = np.log(np.maximum(q_probs, 1e-300))

    rng_std = np.random.default_rng(int(random_state))
    rng_is = np.random.default_rng(int(random_state) + 7919)

    # 1. Standard (unweighted) circular block bootstrap
    std_starts = rng_std.integers(0, n_t, size=(n_s, n_blocks))
    std_dds = np.empty(n_s, dtype=np.float64)
    for s_idx in range(n_s):
        path_rets = block_matrix[std_starts[s_idx]].ravel()[:n_t]
        _, _, dd_pct, _, _, _ = su._simulate_single_wallet_path(
            path_rets,
            cap,
            staking_mode=str(basis.staking_mode),
            concurrent_rounds=int(basis.concurrent_rounds),
            settlement_rounds=int(basis.settlement_rounds),
        )
        std_dds[s_idx] = float(dd_pct)

    # 2. Importance-sampled (tilted) block bootstrap with exact likelihood-ratio weights w = prod(p/q)
    is_starts = rng_is.choice(n_t, size=(n_s, n_blocks), replace=True, p=q_probs)
    log_lr = np.sum(log_p - log_q[is_starts], axis=1)
    lr_weights = np.exp(np.clip(log_lr, -500.0, 50.0))
    is_dds = np.empty(n_s, dtype=np.float64)
    for s_idx in range(n_s):
        path_rets = block_matrix[is_starts[s_idx]].ravel()[:n_t]
        _, _, dd_pct, _, _, _ = su._simulate_single_wallet_path(
            path_rets,
            cap,
            staking_mode=str(basis.staking_mode),
            concurrent_rounds=int(basis.concurrent_rounds),
            settlement_rounds=int(basis.settlement_rounds),
        )
        is_dds[s_idx] = float(dd_pct)

    w_sum = float(np.sum(lr_weights))
    w_sq_sum = float(np.sum(lr_weights * lr_weights))
    ess = (w_sum * w_sum / w_sq_sum) if w_sq_sum > 1e-24 else 0.0
    ess_ratio_pct = (ess / float(n_s)) * 100.0

    rows: List[Dict[str, Any]] = []
    for thr in thresholds:
        hit_std = (std_dds <= thr).astype(np.float64)
        p_std = float(np.mean(hit_std))
        se_std = float(np.sqrt(p_std * (1.0 - p_std) / float(n_s)))

        hit_is = (is_dds <= thr).astype(np.float64)
        z_is = hit_is * lr_weights
        p_is = float(np.clip(np.mean(z_is), 0.0, 1.0))
        se_is = float(np.std(z_is, ddof=1) / np.sqrt(float(n_s))) if n_s > 1 else 0.0
        raw_hits_is = int(np.sum(hit_is > 0.5))
        raw_hits_std = int(np.sum(hit_std > 0.5))

        rows.append({
            "crash_threshold": f"Dip >= {abs(thr):.0f}% (<= £{cap * (1.0 + thr / 100.0):,.0f})",
            "threshold_pct": round(thr, 1),
            "standard_mc_prob_pct": round(p_std * 100.0, 3),
            "standard_mc_se_pct": round(se_std * 100.0, 3),
            "standard_mc_hits": raw_hits_std,
            "reweighted_is_prob_pct": round(p_is * 100.0, 3),
            "reweighted_is_se_pct": round(se_is * 100.0, 3),
            "reweighted_is_hits": raw_hits_is,
        })

    tail_df = pd.DataFrame(rows)
    mid_row = rows[1] if len(rows) > 1 else rows[0]
    summary = (
        f"For a {mid_row['crash_threshold']}: standard {n_s:,}-run MC observed {mid_row['standard_mc_hits']} hit(s) "
        f"({mid_row['standard_mc_prob_pct']:.2f}% ± {mid_row['standard_mc_se_pct']:.2f}%), while rare-event "
        f"reweighted simulation observed {mid_row['reweighted_is_hits']} hit(s) "
        f"({mid_row['reweighted_is_prob_pct']:.2f}% ± {mid_row['reweighted_is_se_pct']:.2f}%, ESS={ess:.0f}/{n_s})."
    )
    return {
        "tail_comparison_df": tail_df,
        "tilt_lambda": round(lam, 4),
        "effective_sample_size": round(ess, 1),
        "ess_ratio_pct": round(ess_ratio_pct, 1),
        "n_sims": n_s,
        "plain_english_summary": summary,
    }


def compute_staking_sensitivities(
    per_era_corr: pd.Series,
    *,
    per_era_mmc: Optional[pd.Series] = None,
    mmc_is_proxy: bool = False,
    basis: StakingBasis = DEFAULT_HEADLINE_STAKING_BASIS,
    total_capital: float = DEFAULT_START_CAPITAL_GBP,
    era_dates: Optional[Union[pd.Series, Mapping[Any, Any]]] = None,
    neutral_churn: Optional[Union[float, pd.Series]] = None,
) -> Dict[str, Any]:
    """Measure how much each modeling & business lever moves your £1,000 wallet (central finite differences).

    Jargon-free version of Joshi Q2.43 (finite-difference sensitivities) & Q2.48 (comparing model impact
    against estimation uncertainty so you know which improvements are real vs. sampling noise).
    """
    su = get_staking_utils_module()
    corr_s = _clean_era_series(per_era_corr)
    cap = max(1.0, float(total_capital))
    if corr_s.empty or len(corr_s) < 3:
        return {
            "sensitivities_df": pd.DataFrame(),
            "top_lever_name": "N/A",
            "signal_vs_noise_note": "Insufficient eras for sensitivity analysis.",
            "plain_english_summary": "Insufficient eras to measure P&L levers.",
        }

    n_eras = len(corr_s)
    base_pnl = su.simulate_variant_pnl(
        corr_s,
        basis=basis,
        per_era_mmc=per_era_mmc,
        mmc_is_proxy=mmc_is_proxy,
        total_capital=cap,
        era_dates=era_dates,
        neutral_churn=neutral_churn,
    )
    base_end = float(base_pnl["end_capital"])
    base_cagr = _annualized_cagr_pct(cap, base_end, n_eras)
    base_dd = float(base_pnl["money_drawdown_pct"])

    corr_arr = corr_s.to_numpy(dtype=np.float64)
    corr_mu = float(np.mean(corr_arr))
    corr_std = float(np.std(corr_arr, ddof=1)) if n_eras >= 2 else 0.0
    corr_se = corr_std / float(np.sqrt(float(n_eras))) if n_eras >= 2 else 0.0

    # Helper results list: each row perturbs one lever by ±h via central difference
    rows: List[Dict[str, Any]] = []

    # 1. Prediction Skill: +0.001 Mean CORR
    h_corr = 0.001
    p_up = su.simulate_variant_pnl(corr_s + h_corr, basis=basis, per_era_mmc=per_era_mmc, mmc_is_proxy=mmc_is_proxy, total_capital=cap, era_dates=era_dates, neutral_churn=neutral_churn)
    p_dn = su.simulate_variant_pnl(corr_s - h_corr, basis=basis, per_era_mmc=per_era_mmc, mmc_is_proxy=mmc_is_proxy, total_capital=cap, era_dates=era_dates, neutral_churn=neutral_churn)
    d_gbp_corr = 0.5 * (float(p_up["end_capital"]) - float(p_dn["end_capital"]))
    d_cagr_corr = 0.5 * (_annualized_cagr_pct(cap, float(p_up["end_capital"]), n_eras) - _annualized_cagr_pct(cap, float(p_dn["end_capital"]), n_eras))
    d_dd_corr = 0.5 * (float(p_up["money_drawdown_pct"]) - float(p_dn["money_drawdown_pct"]))
    noise_band_gbp_corr = abs(d_gbp_corr) * (corr_se / h_corr)
    rows.append({
        "lever": "Prediction Skill (+0.001 CORR)",
        "quant_alias": "CORR Drift Sensitivity",
        "step_tested": "+0.0010 CORR",
        "end_wallet_impact_gbp": round(d_gbp_corr, 2),
        "cagr_impact_pct": round(d_cagr_corr, 2),
        "drawdown_impact_pct": round(d_dd_corr, 2),
        "estimation_noise_gbp": round(noise_band_gbp_corr, 2),
        "plain_english_meaning": f"+0.001 better CORR adds ~£{d_gbp_corr:+,.2f} (1-SE sampling noise ≈ ±£{noise_band_gbp_corr:,.1f})",
    })

    # 2. Model Uniqueness: +0.001 Mean MMC (active when basis uses MMC; still measured cleanly if proxy exists)
    h_mmc = 0.001
    mmc_base = _clean_era_series(per_era_mmc).reindex(corr_s.index).fillna(0.0) if per_era_mmc is not None else pd.Series(0.0, index=corr_s.index, dtype=np.float64)
    mmc_std = float(np.std(mmc_base.to_numpy(dtype=np.float64), ddof=1)) if n_eras >= 2 else 0.0
    mmc_se = mmc_std / float(np.sqrt(float(n_eras))) if n_eras >= 2 else 0.0
    p_up = su.simulate_variant_pnl(corr_s, basis=basis, per_era_mmc=mmc_base + h_mmc, mmc_is_proxy=mmc_is_proxy, total_capital=cap, era_dates=era_dates, neutral_churn=neutral_churn)
    p_dn = su.simulate_variant_pnl(corr_s, basis=basis, per_era_mmc=mmc_base - h_mmc, mmc_is_proxy=mmc_is_proxy, total_capital=cap, era_dates=era_dates, neutral_churn=neutral_churn)
    d_gbp_mmc = 0.5 * (float(p_up["end_capital"]) - float(p_dn["end_capital"]))
    d_cagr_mmc = 0.5 * (_annualized_cagr_pct(cap, float(p_up["end_capital"]), n_eras) - _annualized_cagr_pct(cap, float(p_dn["end_capital"]), n_eras))
    d_dd_mmc = 0.5 * (float(p_up["money_drawdown_pct"]) - float(p_dn["money_drawdown_pct"]))
    noise_band_gbp_mmc = abs(d_gbp_mmc) * (mmc_se / h_mmc) if mmc_se > 0.0 else 0.0
    rows.append({
        "lever": "Model Uniqueness (+0.001 MMC)",
        "quant_alias": "MMC Drift Sensitivity",
        "step_tested": "+0.0010 MMC",
        "end_wallet_impact_gbp": round(d_gbp_mmc, 2),
        "cagr_impact_pct": round(d_cagr_mmc, 2),
        "drawdown_impact_pct": round(d_dd_mmc, 2),
        "estimation_noise_gbp": round(noise_band_gbp_mmc, 2),
        "plain_english_meaning": f"+0.001 better unique signal (MMC) adds ~£{d_gbp_mmc:+,.2f} (4x CORR weight under R1393)",
    })

    # 3. Score Consistency / Volatility Drag: +0.005 wider era-CORR standard deviation (preserving mean!)
    h_vol = 0.005
    if corr_std > 1e-9:
        scale_up = (corr_std + h_vol) / corr_std
        scale_dn = max(0.1, (corr_std - h_vol) / corr_std)
        corr_vol_up = pd.Series(corr_mu + (corr_arr - corr_mu) * scale_up, index=corr_s.index, dtype=np.float64)
        corr_vol_dn = pd.Series(corr_mu + (corr_arr - corr_mu) * scale_dn, index=corr_s.index, dtype=np.float64)
        p_up = su.simulate_variant_pnl(corr_vol_up, basis=basis, per_era_mmc=per_era_mmc, mmc_is_proxy=mmc_is_proxy, total_capital=cap, era_dates=era_dates, neutral_churn=neutral_churn)
        p_dn = su.simulate_variant_pnl(corr_vol_dn, basis=basis, per_era_mmc=per_era_mmc, mmc_is_proxy=mmc_is_proxy, total_capital=cap, era_dates=era_dates, neutral_churn=neutral_churn)
        denom_scale = (scale_up - scale_dn) * corr_std
        step_factor = h_vol / max(denom_scale, 1e-9)
        d_gbp_vol = (float(p_up["end_capital"]) - float(p_dn["end_capital"])) * step_factor
        d_cagr_vol = (_annualized_cagr_pct(cap, float(p_up["end_capital"]), n_eras) - _annualized_cagr_pct(cap, float(p_dn["end_capital"]), n_eras)) * step_factor
        d_dd_vol = (float(p_up["money_drawdown_pct"]) - float(p_dn["money_drawdown_pct"])) * step_factor
    else:
        d_gbp_vol, d_cagr_vol, d_dd_vol = 0.0, 0.0, 0.0
    vol_se = corr_std / float(np.sqrt(2.0 * max(1, n_eras - 1)))
    noise_band_gbp_vol = abs(d_gbp_vol) * (vol_se / h_vol)
    rows.append({
        "lever": "Choppier Scoring (+0.005 CORR Std)",
        "quant_alias": "Volatility Drag (Staking Vega)",
        "step_tested": "+0.0050 Era Std",
        "end_wallet_impact_gbp": round(d_gbp_vol, 2),
        "cagr_impact_pct": round(d_cagr_vol, 2),
        "drawdown_impact_pct": round(d_dd_vol, 2),
        "estimation_noise_gbp": round(noise_band_gbp_vol, 2),
        "plain_english_meaning": f"Higher week-to-week score swings shift ending wallet by £{d_gbp_vol:+,.2f} & dip by {d_dd_vol:+.2f}%",
    })

    # 4. Numerai Pool Crowding: +0.10 Payout Factor
    h_pf = 0.10
    pf_up = min(1.0, float(basis.payout_factor) + h_pf)
    pf_dn = max(0.05, float(basis.payout_factor) - h_pf)
    b_up = dataclass_replace(basis, payout_factor=pf_up, label="pf_up")
    b_dn = dataclass_replace(basis, payout_factor=pf_dn, label="pf_dn")
    p_up = su.simulate_variant_pnl(corr_s, basis=b_up, per_era_mmc=per_era_mmc, mmc_is_proxy=mmc_is_proxy, total_capital=cap, era_dates=era_dates, neutral_churn=neutral_churn)
    p_dn = su.simulate_variant_pnl(corr_s, basis=b_dn, per_era_mmc=per_era_mmc, mmc_is_proxy=mmc_is_proxy, total_capital=cap, era_dates=era_dates, neutral_churn=neutral_churn)
    pf_scale = h_pf / max(pf_up - pf_dn, 1e-9)
    d_gbp_pf = (float(p_up["end_capital"]) - float(p_dn["end_capital"])) * pf_scale
    d_cagr_pf = (_annualized_cagr_pct(cap, float(p_up["end_capital"]), n_eras) - _annualized_cagr_pct(cap, float(p_dn["end_capital"]), n_eras)) * pf_scale
    d_dd_pf = (float(p_up["money_drawdown_pct"]) - float(p_dn["money_drawdown_pct"])) * pf_scale
    rows.append({
        "lever": "Pool Multiplier (+0.10 Payout Factor)",
        "quant_alias": "Payout Factor Sensitivity",
        "step_tested": "+0.10 PF",
        "end_wallet_impact_gbp": round(d_gbp_pf, 2),
        "cagr_impact_pct": round(d_cagr_pf, 2),
        "drawdown_impact_pct": round(d_dd_pf, 2),
        "estimation_noise_gbp": 0.0,
        "plain_english_meaning": f"Each +0.10 shift in Numerai's global payout factor moves wallet by £{d_gbp_pf:+,.2f}",
    })

    # 5. Weekly Prediction Turnover (+0.05 churn above the R1399 0.10 penalty cliff)
    r1399_basis = dataclass_replace(basis, payout_rule="r1399", label="r1399_churn_probe")
    p_ch_lo = su.simulate_variant_pnl(corr_s, basis=r1399_basis, per_era_mmc=per_era_mmc, mmc_is_proxy=mmc_is_proxy, total_capital=cap, era_dates=era_dates, neutral_churn=0.10)
    p_ch_hi = su.simulate_variant_pnl(corr_s, basis=r1399_basis, per_era_mmc=per_era_mmc, mmc_is_proxy=mmc_is_proxy, total_capital=cap, era_dates=era_dates, neutral_churn=0.15)
    d_gbp_ch = float(p_ch_hi["end_capital"]) - float(p_ch_lo["end_capital"])
    d_cagr_ch = _annualized_cagr_pct(cap, float(p_ch_hi["end_capital"]), n_eras) - _annualized_cagr_pct(cap, float(p_ch_lo["end_capital"]), n_eras)
    d_dd_ch = float(p_ch_hi["money_drawdown_pct"]) - float(p_ch_lo["money_drawdown_pct"])
    rows.append({
        "lever": "Prediction Turnover (+0.05 Churn > 0.10)",
        "quant_alias": "R1399 Churn Cliff Sensitivity",
        "step_tested": "0.10 -> 0.15 churn",
        "end_wallet_impact_gbp": round(d_gbp_ch, 2),
        "cagr_impact_pct": round(d_cagr_ch, 2),
        "drawdown_impact_pct": round(d_dd_ch, 2),
        "estimation_noise_gbp": 0.0,
        "plain_english_meaning": f"Letting weekly turnover climb from 0.10 to 0.15 costs £{abs(d_gbp_ch):,.2f} in R1399 retention penalties",
    })

    sens_df = pd.DataFrame(rows)
    abs_impacts = np.abs(sens_df["end_wallet_impact_gbp"].to_numpy(dtype=np.float64))
    top_idx = int(np.argmax(abs_impacts)) if len(abs_impacts) > 0 else 0
    top_lever = str(sens_df["lever"].to_numpy()[top_idx]) if len(sens_df) > 0 else "N/A"
    top_gbp = float(sens_df["end_wallet_impact_gbp"].to_numpy()[top_idx]) if len(sens_df) > 0 else 0.0

    signal_note = (
        f"Validation CORR sampling error is ±{corr_se:.4f} (~±£{noise_band_gbp_corr:,.1f} wallet uncertainty): "
        f"ignore hyperparameter tweaks smaller than ~{corr_se:.4f} CORR unless they also improve consistency or MMC."
    )
    summary = (
        f"Biggest £1,000 wallet lever: {top_lever} (£{top_gbp:+,.2f} per step; baseline end=£{base_end:,.2f}, "
        f"CAGR={base_cagr:+.2f}%, worst dip={base_dd:.2f}%). {signal_note}"
    )

    return {
        "sensitivities_df": sens_df,
        "baseline_end_gbp": round(base_end, 2),
        "baseline_cagr_pct": round(base_cagr, 2),
        "baseline_drawdown_pct": round(base_dd, 2),
        "corr_standard_error": round(corr_se, 5),
        "top_lever_name": top_lever,
        "signal_vs_noise_note": signal_note,
        "plain_english_summary": summary,
    }



# ---------------------------------------------------------------------------
# 5. Benchmark Alpha-Beta (statsmodels OLS), Cross-Model Diversification & EWM Kalman Stability
# ---------------------------------------------------------------------------

def run_causal_kalman_edge_filter(
    era_series: pd.Series,
    *,
    process_variance_ratio: float = 0.08,
) -> pd.Series:
    """Steady-state 1D causal Kalman filter via analytical Riccati gain and vectorized `pandas.Series.ewm`."""
    if era_series.empty:
        return pd.Series(dtype=np.float64)
    ratio = max(1e-9, float(process_variance_ratio))
    # Exact discrete algebraic Riccati steady-state Kalman gain K for scalar random-walk + noise model
    kalman_gain = float((-ratio + np.sqrt(ratio * ratio + 4.0 * ratio)) / 2.0)
    kalman_gain = float(np.clip(kalman_gain, 1e-4, 0.99))
    return era_series.ewm(alpha=kalman_gain, adjust=False).mean()


def fit_benchmark_ols_regression(
    aligned_df: pd.DataFrame,
    rolling_window: int,
) -> Dict[str, Any]:
    """Fit `statsmodels.api.OLS` for `model ~ 1 + benchmark` and vectorized rolling beta."""
    benchmark_values = aligned_df["bench"].to_numpy(dtype=np.float64)
    model_values = aligned_df["model"].to_numpy(dtype=np.float64)
    if float(np.var(benchmark_values, ddof=1)) <= 1e-14:
        alpha_value = float(np.mean(model_values))
        residuals = model_values - alpha_value
        alpha_se = float(np.std(residuals, ddof=1) / np.sqrt(float(len(model_values))))
        alpha_t_stat = float(alpha_value / alpha_se) if alpha_se > 1e-12 else 0.0
        alpha_p_value = float(2.0 * stats.t.sf(abs(alpha_t_stat), df=max(1, len(model_values) - 1)))
        beta_value, r_squared = 0.0, 0.0
    else:
        design_matrix = sm.add_constant(benchmark_values, has_constant="add")
        ols_fit = sm.OLS(model_values, design_matrix).fit()
        alpha_value = float(ols_fit.params[0])
        beta_value = float(ols_fit.params[1])
        alpha_se = float(ols_fit.bse[0])
        alpha_t_stat = float(ols_fit.tvalues[0])
        alpha_p_value = float(ols_fit.pvalues[0])
        r_squared = float(np.clip(ols_fit.rsquared, 0.0, 1.0))
        residuals = np.asarray(ols_fit.resid, dtype=np.float64)
    effective_window = max(6, min(int(rolling_window), len(aligned_df)))
    rolling_var = aligned_df["bench"].rolling(effective_window).var().replace(0.0, np.nan)
    rolling_beta = (aligned_df["model"].rolling(effective_window).cov(aligned_df["bench"]) / rolling_var).dropna().rename("rolling_beta")
    return {
        "alpha": alpha_value, "beta": beta_value, "alpha_se": alpha_se,
        "alpha_t_stat": alpha_t_stat, "alpha_p_value": alpha_p_value,
        "r_squared": r_squared, "residuals": residuals, "rolling_beta_series": rolling_beta,
    }


def classify_alpha_beta_verdict(
    alpha_value: float,
    alpha_t_stat: float,
    alpha_p_value: float,
    beta_value: float,
    r_squared: float,
    residual_ir_ann: float,
) -> Tuple[str, str]:
    """Return `(verdict, plain_english_summary)` for Benchmark Alpha-Beta decomposition."""
    if alpha_value > 0.0 and alpha_p_value < 0.05:
        return "TRUE_ALPHA", f"Statistically significant orthogonal alpha: alpha={alpha_value:+.4f}/era (t={alpha_t_stat:+.2f}, p={alpha_p_value:.4f}), beta={beta_value:.2f} (R²={r_squared:.2f}), Ann. Residual IR={residual_ir_ann:+.2f}."
    if beta_value > 0.45 and r_squared > 0.25:
        return "BENCHMARK_BETA", f"Primarily benchmark exposure (beta={beta_value:.2f}, R²={r_squared:.2f}): orthogonal alpha={alpha_value:+.4f}/era is not significant (t={alpha_t_stat:+.2f}, p={alpha_p_value:.4f})."
    return "UNPROVEN_ALPHA", f"Weak/unproven alpha: alpha={alpha_value:+.4f}/era (t={alpha_t_stat:+.2f}, p={alpha_p_value:.4f}), beta={beta_value:.2f} (R²={r_squared:.2f})."


def compute_benchmark_alpha_beta(
    model_era_corrs: Any,
    benchmark_era_corrs: Any,
    *,
    rolling_window: int = 52,
    periods_per_year: float = 52.0,
) -> Dict[str, Any]:
    """Controller decomposing model era CORR into orthogonal alpha and benchmark beta via `statsmodels.api.OLS`."""
    aligned_df = pd.concat([_clean_era_series(model_era_corrs).rename("model"), _clean_era_series(benchmark_era_corrs).rename("bench")], axis=1).dropna()
    era_count = int(len(aligned_df))
    if era_count < 5:
        return {"n_eras": era_count, "alpha": float(np.nan), "annualized_alpha": float(np.nan), "alpha_se": float(np.nan), "alpha_t_stat": float(np.nan), "alpha_p_value": float(np.nan), "beta": float(np.nan), "r_squared": float(np.nan), "residual_ir_ann": float(np.nan), "rolling_beta_series": pd.Series(dtype=np.float64, name="rolling_beta"), "aligned_df": aligned_df, "verdict": "INSUFFICIENT_DATA", "plain_english_summary": "Insufficient overlapping eras to run benchmark Alpha–Beta regression."}

    regression = fit_benchmark_ols_regression(aligned_df, rolling_window)
    residual_std = float(np.std(regression["residuals"], ddof=1)) if era_count > 1 else 0.0
    residual_ir_ann = float((regression["alpha"] / residual_std) * np.sqrt(float(periods_per_year))) if residual_std > 1e-12 else 0.0
    verdict, summary = classify_alpha_beta_verdict(
        regression["alpha"], regression["alpha_t_stat"], regression["alpha_p_value"],
        regression["beta"], regression["r_squared"], residual_ir_ann,
    )
    return {
        "n_eras": era_count,
        "alpha": round(regression["alpha"], 5),
        "annualized_alpha": round(regression["alpha"] * float(periods_per_year), 4),
        "alpha_se": round(regression["alpha_se"], 5),
        "alpha_t_stat": round(regression["alpha_t_stat"], 3),
        "alpha_p_value": round(regression["alpha_p_value"], 4),
        "beta": round(regression["beta"], 3),
        "r_squared": round(regression["r_squared"], 3),
        "residual_ir_ann": round(residual_ir_ann, 3),
        "rolling_beta_series": regression["rolling_beta_series"],
        "aligned_df": aligned_df,
        "verdict": verdict,
        "plain_english_summary": summary,
    }




def compute_stress_correlation_matrix(
    panel_df: pd.DataFrame,
    regime_labels: Optional[pd.Series],
    stress_label: Optional[str],
) -> Tuple[pd.DataFrame, float]:
    """Compute cross-variant correlation matrix and mean off-diagonal correlation inside Market Stress eras."""
    if regime_labels is None or len(regime_labels) == 0:
        return pd.DataFrame(), float(np.nan)
    aligned_regimes = pd.Series(regime_labels).reindex(panel_df.index)
    target_stress = stress_label or next((label for label in aligned_regimes.dropna().astype(str).unique().tolist() if "stress" in label.lower()), None)
    if target_stress is None:
        return pd.DataFrame(), float(np.nan)
    stress_panel = panel_df.loc[aligned_regimes.astype(str) == str(target_stress)]
    if len(stress_panel) < 5:
        return pd.DataFrame(), float(np.nan)
    stress_corr = stress_panel.corr().round(3)
    upper_mask = np.triu(np.ones(stress_corr.shape, dtype=bool), k=1)
    off_diagonal = stress_corr.to_numpy(dtype=np.float64)[upper_mask]
    return stress_corr, (float(np.nanmean(off_diagonal)) if len(off_diagonal) else float(np.nan))


def find_lowest_correlation_pair(corr_matrix: pd.DataFrame) -> Tuple[Tuple[str, str], float]:
    """Return `((variant_a, variant_b), correlation)` for the lowest off-diagonal pair via `.stack().idxmin()`."""
    upper_mask = np.triu(np.ones(corr_matrix.shape, dtype=bool), k=1)
    pair_series = corr_matrix.where(upper_mask).stack().dropna()
    best_pair = tuple(str(name) for name in pair_series.idxmin())
    return (best_pair[0], best_pair[1]), float(pair_series.min())


def evaluate_lowest_correlation_pair_blend(
    panel_df: pd.DataFrame,
    corr_matrix: pd.DataFrame,
) -> Tuple[Tuple[str, str], float, Dict[str, Any]]:
    """Evaluate equal-weight and inverse-volatility blend Sharpe lift for the lowest-correlation variant pair."""
    best_pair, lowest_corr = find_lowest_correlation_pair(corr_matrix)
    series_a = panel_df[best_pair[0]].to_numpy(dtype=np.float64)
    series_b = panel_df[best_pair[1]].to_numpy(dtype=np.float64)
    std_a = max(float(np.std(series_a, ddof=1)), 1e-12)
    std_b = max(float(np.std(series_b, ddof=1)), 1e-12)
    sharpe_a = float(np.mean(series_a) / std_a)
    sharpe_b = float(np.mean(series_b) / std_b)
    equal_blend = 0.5 * series_a + 0.5 * series_b
    equal_sharpe = float(np.mean(equal_blend) / max(float(np.std(equal_blend, ddof=1)), 1e-12))
    weight_a = (1.0 / std_a) / ((1.0 / std_a) + (1.0 / std_b))
    inv_vol_blend = weight_a * series_a + (1.0 - weight_a) * series_b
    inv_vol_sharpe = float(np.mean(inv_vol_blend) / max(float(np.std(inv_vol_blend, ddof=1)), 1e-12))
    best_single_sharpe = max(sharpe_a, sharpe_b)
    blend_summary = {
        "pair": best_pair,
        "pair_corr": round(lowest_corr, 3),
        "model_a_sharpe": round(sharpe_a, 3),
        "model_b_sharpe": round(sharpe_b, 3),
        "equal_weight_sharpe": round(equal_sharpe, 3),
        "inv_vol_sharpe": round(inv_vol_sharpe, 3),
        "sharpe_uplift_vs_best_single": round(max(equal_sharpe, inv_vol_sharpe) - best_single_sharpe, 3),
    }
    return best_pair, lowest_corr, blend_summary


def compute_cross_model_diversification(
    era_corrs_by_variant: Mapping[str, Any],
    *,
    regime_labels: Optional[pd.Series] = None,
    stress_label: Optional[str] = None,
    exclude_bounds: bool = True,
) -> Dict[str, Any]:
    """Controller comparing cross-model CORR correlations across All vs. Stress eras and Top-2 blend lift."""
    excluded_tokens = ("oracle", "calibrated", "randomshuffle", "regime-inverted", "benchmark ceiling")
    clean_columns: Dict[str, pd.Series] = {}
    for variant_name, raw_series in era_corrs_by_variant.items():
        if exclude_bounds and any(token in str(variant_name).lower() for token in excluded_tokens):
            continue
        cleaned = _clean_era_series(raw_series)
        if len(cleaned) >= 5 and float(np.std(cleaned.to_numpy(dtype=np.float64))) > 1e-12:
            clean_columns[str(variant_name)] = cleaned

    panel_df = pd.DataFrame(clean_columns).dropna(how="any") if len(clean_columns) >= 2 else pd.DataFrame()
    if len(panel_df) < 5 or len(panel_df.columns) < 2:
        return {"all_era_corr_matrix": pd.DataFrame(), "stress_era_corr_matrix": pd.DataFrame(), "mean_offdiag_corr_all": float(np.nan), "mean_offdiag_corr_stress": float(np.nan), "stress_corr_spike": float(np.nan), "best_pair": None, "best_pair_corr": float(np.nan), "blend_summary": {}, "plain_english_summary": "Need >=2 non-constant variants with >=5 shared eras for diversification."}

    all_corr_matrix = panel_df.corr().round(3)
    upper_mask = np.triu(np.ones(all_corr_matrix.shape, dtype=bool), k=1)
    off_diagonal_all = all_corr_matrix.to_numpy(dtype=np.float64)[upper_mask]
    mean_corr_all = float(np.nanmean(off_diagonal_all)) if len(off_diagonal_all) else float(np.nan)
    stress_corr_matrix, mean_corr_stress = compute_stress_correlation_matrix(panel_df, regime_labels, stress_label)
    stress_spike = (mean_corr_stress - mean_corr_all) if (np.isfinite(mean_corr_stress) and np.isfinite(mean_corr_all)) else float(np.nan)
    best_pair, best_pair_corr, blend_summary = evaluate_lowest_correlation_pair_blend(panel_df, all_corr_matrix)
    best_single = max(blend_summary["model_a_sharpe"], blend_summary["model_b_sharpe"])
    best_blend = max(blend_summary["equal_weight_sharpe"], blend_summary["inv_vol_sharpe"])
    spike_note = f" | Stress-regime avg corr={mean_corr_stress:.2f} (shift {stress_spike:+.2f})" if np.isfinite(stress_spike) else ""
    summary = f"Cross-Model Diversification: avg off-diag corr={mean_corr_all:.2f}{spike_note}. Lowest-corr pair ({best_pair[0]} + {best_pair[1]}, rho={best_pair_corr:.2f}) lifts per-era Sharpe from {best_single:.3f} -> {best_blend:.3f} ({best_blend - best_single:+.3f})."
    return {
        "all_era_corr_matrix": all_corr_matrix,
        "stress_era_corr_matrix": stress_corr_matrix,
        "mean_offdiag_corr_all": round(mean_corr_all, 3) if np.isfinite(mean_corr_all) else float(np.nan),
        "mean_offdiag_corr_stress": round(mean_corr_stress, 3) if np.isfinite(mean_corr_stress) else float(np.nan),
        "stress_corr_spike": round(stress_spike, 3) if np.isfinite(stress_spike) else float(np.nan),
        "best_pair": best_pair,
        "best_pair_corr": round(best_pair_corr, 3),
        "blend_summary": blend_summary,
        "plain_english_summary": summary,
    }


def classify_stability_verdict(
    early_sharpe: float,
    late_sharpe: float,
    early_to_late_retention: float,
    cv_to_val_retention: float,
    latest_slow_edge: float,
) -> str:
    """Classify forward edge stability as `STABLE`, `DECAYING`, or `OVERFIT_OR_DECAYED`."""
    if early_sharpe > 0.0 and late_sharpe > 0.0 and (not np.isfinite(early_to_late_retention) or early_to_late_retention >= 0.55) and latest_slow_edge > 0.002:
        return "STABLE"
    if late_sharpe <= 0.0 or (np.isfinite(cv_to_val_retention) and cv_to_val_retention < 0.35):
        return "OVERFIT_OR_DECAYED"
    return "DECAYING"


def compute_forward_stability_report(
    era_corrs: Any,
    *,
    train_cv_sharpe: Optional[float] = None,
    rolling_window: int = 52,
    periods_per_year: float = 52.0,
) -> Dict[str, Any]:
    """Controller auditing Early vs. Late validation halves plus steady-state EWM causal Kalman edge monitor."""
    clean_series = _clean_era_series(era_corrs)
    era_count = len(clean_series)
    if era_count < 8:
        return {"n_eras": era_count, "train_cv_sharpe": train_cv_sharpe, "early_val_corr": float(np.nan), "late_val_corr": float(np.nan), "early_val_sharpe": float(np.nan), "late_val_sharpe": float(np.nan), "early_to_late_sharpe_retention": float(np.nan), "cv_to_val_sharpe_retention": float(np.nan), "kalman_fast_series": pd.Series(dtype=np.float64), "kalman_slow_series": pd.Series(dtype=np.float64), "latest_kalman_fast_edge": float(np.nan), "latest_kalman_slow_edge": float(np.nan), "verdict": "INSUFFICIENT_DATA", "plain_english_summary": "Insufficient eras to evaluate forward stability."}

    values = clean_series.to_numpy(dtype=np.float64)
    midpoint = era_count // 2
    early_values, late_values = values[:midpoint], values[midpoint:]
    early_corr, late_corr = float(np.mean(early_values)), float(np.mean(late_values))
    early_sharpe = float(early_corr / max(float(np.std(early_values, ddof=1)), 1e-12))
    late_sharpe = float(late_corr / max(float(np.std(late_values, ddof=1)), 1e-12))
    full_sharpe = float(np.mean(values) / max(float(np.std(values, ddof=1)), 1e-12))

    kalman_fast = run_causal_kalman_edge_filter(clean_series, process_variance_ratio=0.08).rename("kalman_fast_edge")
    kalman_slow = run_causal_kalman_edge_filter(clean_series, process_variance_ratio=0.005).rename("kalman_slow_edge")
    latest_fast_edge = float(kalman_fast.to_numpy(dtype=np.float64)[-1])
    latest_slow_edge = float(kalman_slow.to_numpy(dtype=np.float64)[-1])

    early_to_late_retention = (late_sharpe / early_sharpe) if abs(early_sharpe) > 1e-6 else float(np.nan)
    cv_to_val_retention = (
        (full_sharpe / float(train_cv_sharpe))
        if (train_cv_sharpe is not None and np.isfinite(train_cv_sharpe) and abs(float(train_cv_sharpe)) > 1e-6)
        else float(np.nan)
    )
    verdict = classify_stability_verdict(early_sharpe, late_sharpe, early_to_late_retention, cv_to_val_retention, latest_slow_edge)
    annual_scale = float(np.sqrt(float(periods_per_year)))
    cv_note = f"CV->Val Sharpe retention={cv_to_val_retention * 100:.0f}% | " if np.isfinite(cv_to_val_retention) else ""
    retention_note = f"{early_to_late_retention * 100:.0f}%" if np.isfinite(early_to_late_retention) else "N/A"
    summary = (
        f"Forward Stability [{verdict}]: {cv_note}"
        f"Early Val CORR={early_corr:+.4f} (Ann SR={early_sharpe * annual_scale:+.2f}) -> "
        f"Late Val CORR={late_corr:+.4f} (Ann SR={late_sharpe * annual_scale:+.2f}, retention={retention_note}) | "
        f"Causal Kalman Edge (Slow/Fast)={latest_slow_edge:+.4f} / {latest_fast_edge:+.4f}."
    )
    return {
        "n_eras": era_count,
        "train_cv_sharpe": round(float(train_cv_sharpe), 4) if (train_cv_sharpe is not None and np.isfinite(train_cv_sharpe)) else None,
        "early_val_corr": round(early_corr, 4),
        "late_val_corr": round(late_corr, 4),
        "early_val_sharpe": round(early_sharpe, 4),
        "late_val_sharpe": round(late_sharpe, 4),
        "early_to_late_sharpe_retention": round(early_to_late_retention, 3) if np.isfinite(early_to_late_retention) else float(np.nan),
        "cv_to_val_sharpe_retention": round(cv_to_val_retention, 3) if np.isfinite(cv_to_val_retention) else float(np.nan),
        "kalman_fast_series": kalman_fast,
        "kalman_slow_series": kalman_slow,
        "latest_kalman_fast_edge": round(latest_fast_edge, 4),
        "latest_kalman_slow_edge": round(latest_slow_edge, 4),
        "verdict": verdict,
        "plain_english_summary": summary,
    }


def _fit_hac_regime_shift(values: np.ndarray, split_pos: int, max_lag: int = 12) -> Tuple[float, float, float, float, float]:
    """Fit a two-regime mean-shift regression `y ~ 1 + I(t >= split_pos)` using statsmodels Newey-West HAC SEs."""
    n = len(values)
    indicator = np.zeros(n, dtype=np.float64)
    indicator[split_pos:] = 1.0
    exog = np.column_stack([np.ones(n, dtype=np.float64), indicator])
    lag_cap = min(max(0, int(max_lag)), max(0, n - 2))
    fit = sm.OLS(values, exog).fit(cov_type="HAC", cov_kwds={"maxlags": lag_cap})
    delta = float(fit.params[1])
    hac_se = max(float(fit.bse[1]), 1e-12)
    p_val = float(fit.pvalues[1])
    ci_bounds = fit.conf_int(alpha=0.05)
    ci_low = float(ci_bounds[1, 0])
    ci_high = float(ci_bounds[1, 1])
    return delta, hac_se, ci_low, ci_high, p_val


def _detect_structural_break_index(values: np.ndarray, max_lag: int = 12, trim_frac: float = 0.20) -> int:
    """Detect the strongest mean-shift index via trimmed Supremum Wald scan with statsmodels HAC SEs."""
    n = len(values)
    lo = max(4, int(np.floor(n * trim_frac)))
    hi = min(n - 4, int(np.ceil(n * (1.0 - trim_frac))))
    if hi <= lo:
        return max(1, n // 2)
    best_idx = n // 2
    best_stat = -1.0
    for idx in range(lo, hi + 1):
        delta, hac_se, _, _, _ = _fit_hac_regime_shift(values, idx, max_lag=max_lag)
        stat = abs(delta) / hac_se
        if np.isfinite(stat) and stat > best_stat:
            best_stat = stat
            best_idx = idx
    return int(best_idx)


def _resolve_checkpoint_period_labels(
    era_index: np.ndarray,
    era_dates: Optional[Union[pd.Series, Mapping[Any, Any]]] = None,
    n_buckets: int = 8,
) -> np.ndarray:
    """Resolve calendar-year labels from `era_dates` when available, otherwise balanced era-bucket labels."""
    n = len(era_index)
    if era_dates is not None:
        dt_map = era_dates.to_dict() if isinstance(era_dates, pd.Series) else dict(era_dates)
        parsed_years: List[str] = []
        valid_years = 0
        for era_val in era_index:
            raw_dt = dt_map.get(era_val)
            ts = pd.to_datetime(raw_dt, errors="coerce") if raw_dt is not None else pd.NaT
            if pd.notna(ts):
                parsed_years.append(str(int(ts.year)))
                valid_years += 1
            else:
                parsed_years.append("")
        if valid_years >= max(4, int(0.8 * n)):
            return np.asarray(parsed_years, dtype=object)

    bucket_count = min(max(3, int(n_buckets)), max(1, n // 4))
    edges = np.linspace(0, n, bucket_count + 1, dtype=int)
    bucket_labels = np.empty(n, dtype=object)
    for b_i in range(bucket_count):
        start_i, end_i = int(edges[b_i]), int(edges[b_i + 1])
        if end_i > start_i:
            bucket_labels[start_i:end_i] = f"E{int(era_index[start_i])}"
    return bucket_labels


def _build_structural_break_checkpoints(
    era_index: np.ndarray,
    model_vals: np.ndarray,
    bench_vals: Optional[np.ndarray],
    era_dates: Optional[Union[pd.Series, Mapping[Any, Any]]] = None,
    n_buckets: int = 8,
) -> pd.DataFrame:
    """Aggregate period checkpoints (relative % of benchmark and cumulative gap) for the lower panel."""
    if len(era_index) == 0:
        return pd.DataFrame(columns=["checkpoint_era", "label", "model_mean", "benchmark_mean", "relative_pct", "cumulative_gap"])
    labels = _resolve_checkpoint_period_labels(era_index, era_dates=era_dates, n_buckets=n_buckets)
    cum_gap = np.cumsum((model_vals - bench_vals) if bench_vals is not None else model_vals)
    seen_order = list(dict.fromkeys(str(lbl) for lbl in labels if str(lbl)))
    rows: List[Dict[str, Any]] = []
    for lbl in seen_order:
        mask = labels == lbl
        if not np.any(mask):
            continue
        m_mean = float(np.mean(model_vals[mask]))
        b_mean = float(np.mean(bench_vals[mask])) if bench_vals is not None else float(np.nan)
        rel_pct = float(100.0 * m_mean / b_mean) if (bench_vals is not None and abs(b_mean) > 1e-6) else float(np.nan)
        rows.append({
            "checkpoint_era": float(np.median(era_index[mask])),
            "label": lbl,
            "model_mean": m_mean,
            "benchmark_mean": b_mean,
            "relative_pct": rel_pct,
            "cumulative_gap": float(cum_gap[mask][-1]),
        })
    return pd.DataFrame(rows)


def compute_regime_structural_break(
    per_era_corr: pd.Series,
    benchmark_corr: Optional[pd.Series] = None,
    *,
    break_era: Optional[Any] = None,
    era_dates: Optional[Union[pd.Series, Mapping[Any, Any]]] = None,
    rolling_window: int = 20,
    max_lag: int = 12,
) -> Dict[str, Any]:
    """Compute a dual-regime structural break analysis with statsmodels Newey-West HAC 95% CI and p-value."""
    model_s = _clean_era_series(per_era_corr)
    if benchmark_corr is not None:
        bench_clean = _clean_era_series(benchmark_corr)
        common_idx = model_s.index.intersection(bench_clean.index)
        model_s = model_s.loc[common_idx]
        bench_s: Optional[pd.Series] = bench_clean.loc[common_idx]
        gap_s = (model_s - bench_s).rename("gap")
        has_benchmark = True
    else:
        bench_s = None
        gap_s = model_s.rename("gap")
        has_benchmark = False

    n_eras = len(gap_s)
    if n_eras < 8:
        return {
            "n_eras": n_eras, "has_benchmark": has_benchmark, "gap_series": gap_s,
            "rolling_gap_series": pd.Series(dtype=np.float64), "break_era": None, "break_index": 0,
            "break_mode": "insufficient_data", "regime1_mean": float(np.nan), "regime2_mean": float(np.nan),
            "delta_mean": float(np.nan), "hac_se": float(np.nan), "ci_low": float(np.nan),
            "ci_high": float(np.nan), "p_value": float(np.nan), "checkpoints_df": pd.DataFrame(),
            "plain_english_summary": "Insufficient eras (< 8) for structural break test.",
        }

    era_arr = gap_s.index.to_numpy()
    gap_vals = gap_s.to_numpy(dtype=np.float64)
    if break_era is not None:
        split_pos = int(np.clip(np.searchsorted(era_arr, break_era, side="left"), 3, n_eras - 3))
        break_mode = "explicit"
    else:
        split_pos = _detect_structural_break_index(gap_vals, max_lag=max_lag)
        break_mode = "auto_sup_wald"

    resolved_break_era = era_arr[split_pos]
    r1_mean = float(np.mean(gap_vals[:split_pos]))
    r2_mean = float(np.mean(gap_vals[split_pos:]))
    delta, hac_se, ci_low, ci_high, p_val = _fit_hac_regime_shift(gap_vals, split_pos, max_lag=max_lag)
    win = max(2, min(int(rolling_window), n_eras))
    rolling_gap = gap_s.rolling(window=win, min_periods=max(2, win // 2)).mean().rename("rolling_gap")
    checkpoints_df = _build_structural_break_checkpoints(
        era_arr,
        model_s.to_numpy(dtype=np.float64),
        bench_s.to_numpy(dtype=np.float64) if bench_s is not None else None,
        era_dates=era_dates,
    )
    sig_word = "statistically significant" if p_val < 0.05 else "not statistically significant"
    metric_word = "alpha gap vs benchmark" if has_benchmark else "per-era CORR"
    summary = (
        f"Structural Break Test at Era {resolved_break_era} ({break_mode}): "
        f"Regime 1 mean {metric_word}={r1_mean:+.4f} -> Regime 2={r2_mean:+.4f} "
        f"(Δ={delta:+.4f}, HAC 95% CI [{ci_low:+.4f}, {ci_high:+.4f}], p={p_val:.3f}; {sig_word})."
    )
    return {
        "n_eras": n_eras, "has_benchmark": has_benchmark, "gap_series": gap_s,
        "rolling_gap_series": rolling_gap, "rolling_window": win, "break_era": resolved_break_era,
        "break_index": split_pos, "break_mode": break_mode,
        "regime1_start_era": era_arr[0], "regime1_end_era": era_arr[split_pos - 1],
        "regime2_start_era": era_arr[split_pos], "regime2_end_era": era_arr[-1],
        "regime1_mean": r1_mean, "regime2_mean": r2_mean, "delta_mean": delta,
        "hac_se": hac_se, "ci_low": ci_low, "ci_high": ci_high, "p_value": p_val,
        "checkpoints_df": checkpoints_df, "plain_english_summary": summary,
    }


# ---------------------------------------------------------------------------
# Prediction Calibration (Reliability / ECE) & Split Conformal Uncertainty
# ---------------------------------------------------------------------------
def compute_prediction_calibration_summary(
    preds: Any,
    y_true: Any,
    eras: Any,
    *,
    n_bins: int = 10,
) -> Dict[str, Any]:
    """Compute within-era quantile reliability curve, scalar ECE, decile monotonicity, and 5% tail spread.

    Maps each era's predictions onto uniform percentile ranks in `[0, 1]`, aggregates realized target
    means and directional hit rates (`y > 0.5`) per quantile bin, and evaluates whether extreme top
    and bottom predictions deliver proportional realized target lift.
    """
    p_arr = np.asarray(preds, dtype=np.float64).ravel()
    y_arr = np.asarray(y_true, dtype=np.float64).ravel()
    e_arr = np.asarray(eras).ravel()
    n_total = min(len(p_arr), len(y_arr), len(e_arr))
    if n_total < 20:
        return {
            "bins_df": pd.DataFrame(),
            "ece": float("nan"),
            "rank_monotonicity_spearman": float("nan"),
            "top5_minus_bottom5_spread": float("nan"),
            "plain_english_summary": "Insufficient samples for calibration analysis.",
        }
    p_arr = p_arr[:n_total]
    y_arr = y_arr[:n_total]
    e_arr = e_arr[:n_total]
    valid = np.isfinite(p_arr) & np.isfinite(y_arr)
    p_arr, y_arr, e_arr = p_arr[valid], y_arr[valid], e_arr[valid]
    if len(p_arr) < 20:
        return {
            "bins_df": pd.DataFrame(),
            "ece": float("nan"),
            "rank_monotonicity_spearman": float("nan"),
            "top5_minus_bottom5_spread": float("nan"),
            "plain_english_summary": "Insufficient finite samples for calibration analysis.",
        }

    # Within-era percentile ranks in (0, 1)
    rank_pct = np.empty(len(p_arr), dtype=np.float64)
    for era_val in pd.unique(e_arr):
        m = e_arr == era_val
        r = stats.rankdata(p_arr[m], method="average")
        rank_pct[m] = (r - 0.5) / float(len(r))

    # Linear reference target mapping matching empirical mean/std of y
    y_mean = float(np.mean(y_arr))
    y_std = float(np.std(y_arr))
    k_bins = max(3, int(n_bins))
    edges = np.linspace(0.0, 1.0, k_bins + 1)
    bin_ids = np.clip(np.digitize(rank_pct, edges[1:-1], right=False), 0, k_bins - 1)

    rows: List[Dict[str, Any]] = []
    ece_acc = 0.0
    for b_idx in range(k_bins):
        m = bin_ids == b_idx
        cnt = int(np.sum(m))
        if cnt == 0:
            continue
        mean_rank = float(np.mean(rank_pct[m]))
        realized_target = float(np.mean(y_arr[m]))
        hit_rate = float(np.mean(y_arr[m] > 0.5))
        raw_pred_mean = float(np.mean(p_arr[m]))
        # Expected calibrated value under uniform [0,1] target scaling around y_mean
        expected_target = float(np.clip(y_mean + (mean_rank - 0.5) * (y_std * np.sqrt(12.0)) * 0.1, 0.0, 1.0))
        # Direct calibration error between raw prediction (if in [0,1]) and realized target
        pred_in_unit = float(np.clip(raw_pred_mean, 0.0, 1.0))
        bin_gap = abs(pred_in_unit - realized_target)
        ece_acc += (cnt / float(len(p_arr))) * bin_gap
        rows.append({
            "bin": b_idx + 1,
            "mean_pred_rank": round(mean_rank, 4),
            "mean_raw_pred": round(raw_pred_mean, 5),
            "realized_target_mean": round(realized_target, 5),
            "expected_lift_ref": round(expected_target, 5),
            "hit_rate_gt_05": round(hit_rate, 4),
            "abs_cal_gap": round(bin_gap, 5),
            "n_samples": cnt,
        })

    bins_df = pd.DataFrame(rows)
    if len(bins_df) >= 3:
        mono_corr = float(stats.spearmanr(bins_df["bin"], bins_df["realized_target_mean"]).statistic)
        if not np.isfinite(mono_corr):
            mono_corr = 0.0
    else:
        mono_corr = float("nan")

    top5_mask = rank_pct >= 0.95
    bot5_mask = rank_pct <= 0.05
    tail_spread = (
        float(np.mean(y_arr[top5_mask]) - np.mean(y_arr[bot5_mask]))
        if (np.any(top5_mask) and np.any(bot5_mask))
        else float("nan")
    )
    summary = (
        f"Calibration Diagnostics ({k_bins} quantile bins): ECE={ece_acc:.4f}, "
        f"Decile Monotonicity (Spearman)={mono_corr:+.3f}, Top-5% minus Bottom-5% Target Spread={tail_spread:+.5f}."
    )
    return {
        "bins_df": bins_df,
        "ece": round(float(ece_acc), 5),
        "rank_monotonicity_spearman": round(float(mono_corr), 4) if np.isfinite(mono_corr) else float("nan"),
        "top5_minus_bottom5_spread": round(float(tail_spread), 5) if np.isfinite(tail_spread) else float("nan"),
        "plain_english_summary": summary,
    }


def compute_split_conformal_era_uncertainty(
    preds: Any,
    y_true: Any,
    eras: Any,
    *,
    alpha: float = 0.10,
    cal_fraction: float = 0.25,
    rolling_window: int = 12,
) -> Dict[str, Any]:
    """Chronological Split Conformal Prediction uncertainty diagnostic across validation eras.

    Calibrates a distribution-free absolute-residual threshold `q_hat` on the earliest `cal_fraction`
    of eras (guaranteeing `1 - alpha` coverage under exchangeability), then evaluates empirical
    coverage and residual uncertainty drift across all subsequent eras.
    """
    p_arr = np.asarray(preds, dtype=np.float64).ravel()
    y_arr = np.asarray(y_true, dtype=np.float64).ravel()
    e_arr = np.asarray(eras).ravel()
    n_total = min(len(p_arr), len(y_arr), len(e_arr))
    if n_total < 20:
        return {
            "nominal_coverage": 1.0 - float(alpha),
            "q_hat": float("nan"),
            "interval_width": float("nan"),
            "empirical_coverage": float("nan"),
            "coverage_gap": float("nan"),
            "era_uncertainty_df": pd.DataFrame(),
            "plain_english_summary": "Insufficient samples for split conformal uncertainty analysis.",
        }

    p_arr, y_arr, e_arr = p_arr[:n_total], y_arr[:n_total], e_arr[:n_total]
    valid = np.isfinite(p_arr) & np.isfinite(y_arr)
    p_arr, y_arr, e_arr = p_arr[valid], y_arr[valid], e_arr[valid]
    unique_eras = np.sort(pd.unique(e_arr))
    if len(unique_eras) < 4:
        return {
            "nominal_coverage": 1.0 - float(alpha),
            "q_hat": float("nan"),
            "interval_width": float("nan"),
            "empirical_coverage": float("nan"),
            "coverage_gap": float("nan"),
            "era_uncertainty_df": pd.DataFrame(),
            "plain_english_summary": "Need at least 4 distinct eras for chronological split conformal analysis.",
        }

    eff_alpha = float(np.clip(alpha, 0.01, 0.50))
    n_cal_eras = max(1, min(len(unique_eras) - 1, int(round(len(unique_eras) * float(np.clip(cal_fraction, 0.1, 0.5))))))
    cal_eras = unique_eras[:n_cal_eras]
    test_eras = unique_eras[n_cal_eras:]

    cal_mask = np.isin(e_arr, cal_eras)
    cal_residuals = np.abs(y_arr[cal_mask] - p_arr[cal_mask])
    n_cal = len(cal_residuals)
    q_level = min(1.0, float(np.ceil((n_cal + 1) * (1.0 - eff_alpha))) / float(max(1, n_cal)))
    q_hat = float(np.quantile(cal_residuals, q_level))
    cal_mae = float(np.mean(cal_residuals)) if n_cal > 0 else 1.0

    era_rows: List[Dict[str, Any]] = []
    for era_val in test_eras:
        m = e_arr == era_val
        res_e = np.abs(y_arr[m] - p_arr[m])
        cov_e = float(np.mean(res_e <= q_hat))
        mae_e = float(np.mean(res_e))
        q90_e = float(np.quantile(res_e, 1.0 - eff_alpha))
        era_rows.append({
            "era": int(era_val) if np.issubdtype(type(era_val), np.integer) else era_val,
            "empirical_coverage": round(cov_e, 4),
            "era_mae": round(mae_e, 5),
            "era_q_residual": round(q90_e, 5),
            "uncertainty_ratio": round(mae_e / max(cal_mae, 1e-6), 4),
            "n_samples": int(np.sum(m)),
        })

    era_df = pd.DataFrame(era_rows)
    win = max(2, min(int(rolling_window), len(era_df)))
    era_df["rolling_coverage"] = era_df["empirical_coverage"].rolling(window=win, min_periods=1).mean().round(4)

    test_mask = np.isin(e_arr, test_eras)
    emp_cov = float(np.mean(np.abs(y_arr[test_mask] - p_arr[test_mask]) <= q_hat))
    nom_cov = 1.0 - eff_alpha
    cov_gap = emp_cov - nom_cov
    summary = (
        f"Split Conformal ({nom_cov * 100:.0f}% target, {n_cal_eras} cal eras -> {len(test_eras)} test eras): "
        f"q_hat={q_hat:.4f} (width={2.0 * q_hat:.4f}), empirical coverage={emp_cov * 100:.1f}% "
        f"(gap={cov_gap * 100:+.1f} pp)."
    )
    return {
        "nominal_coverage": round(nom_cov, 4),
        "alpha": round(eff_alpha, 4),
        "n_cal_eras": int(n_cal_eras),
        "n_test_eras": int(len(test_eras)),
        "q_hat": round(q_hat, 5),
        "interval_width": round(2.0 * q_hat, 5),
        "empirical_coverage": round(emp_cov, 4),
        "coverage_gap": round(cov_gap, 4),
        "era_uncertainty_df": era_df,
        "plain_english_summary": summary,
    }
