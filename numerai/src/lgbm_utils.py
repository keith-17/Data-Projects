"""lgbm_utils.py — LightGBMNumeraiEstimator child class of BaseNumeraiEstimator with all LightGBM parameters exposed.

Shared feature extraction (`NumeraiExtractions`), correlation calculation (`compute_feature_target_correlations`),
search space helpers, and Numerai evaluation functions live in `utils.py`, and shared parent estimator logic
lives in `baseline_utils.py`.
"""

from __future__ import annotations

import gc
import hashlib
import json
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRanker, LGBMRegressor

try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None  # type: ignore[assignment]

from baseline_utils import BaseNumeraiEstimator
from utils import (
    NumeraiExtractions,
    _decode_structured,
    build_feature_importance_share_and_group_summary,
    check_memory_budget,
    check_time_budget,
    display_compact_dataframe,
    get_active_fold_start,
    is_cv_time_guard_active,
    log_memory_snapshot,
    plot_interpretability_share_and_groups,
)
from xgb_utils import build_era_ranking_groups, encode_classification_targets

_LGBM_CLASSIFICATION_OBJECTIVES = frozenset(
    {"classification", "binary", "multiclass", "multiclassova", "softmax", "ova", "ovr"}
)
_LGBM_RANKING_OBJECTIVES = frozenset(
    {"ranking", "ranker", "lambdarank", "rank_xendcg", "xendcg", "xe_ndcg", "xe_ndcg_mart"}
)


def is_lgbm_classification_objective(objective: str) -> bool:
    """Return True when the requested objective selects LightGBM classification mode."""
    norm = str(objective or "regression").strip().lower()
    return norm in _LGBM_CLASSIFICATION_OBJECTIVES


def is_lgbm_ranking_objective(objective: str) -> bool:
    """Return True when the requested objective selects LightGBM Learning-to-Rank mode."""
    norm = str(objective or "regression").strip().lower()
    return norm in _LGBM_RANKING_OBJECTIVES


def resolve_lgbm_objective(objective: str, n_classes: int) -> str:
    """Map high-level 'regression'/'classification'/'ranking' or explicit LightGBM objective."""
    norm = str(objective or "regression").strip()
    lower = norm.lower()
    if lower == "classification":
        return "binary" if n_classes <= 2 else "multiclass"
    if lower in ("ranking", "ranker"):
        return "lambdarank"
    return norm


def estimate_lgbm_fit_bytes(
    n_rows: int,
    n_cols: int,
    *,
    linear_tree: bool = False,
    reuse_binned_dataset: bool = False,
    is_classification: bool = False,
    n_classes: int = 1,
    is_ranking: bool = False,
    concurrent_folds: int = 1,
) -> int:
    """Estimate peak RAM bytes required for one LightGBM fit (accounting for linear_tree float64 and cached datasets)."""
    rows = max(0, int(n_rows))
    cols = max(0, int(n_cols))
    bytes_per_cell = 12 if bool(linear_tree) else 4
    if bool(reuse_binned_dataset):
        bytes_per_cell += 4
    if bool(is_ranking):
        bytes_per_cell += 4
    base_bytes = rows * cols * bytes_per_cell
    if bool(is_classification) and int(n_classes) > 2:
        base_bytes += rows * int(n_classes) * 16
    return int(base_bytes * max(1, int(concurrent_folds)))

_LGB_DATASET_CACHE: "OrderedDict[str, lgb.Dataset]" = OrderedDict()
_LGBM_GPU_DEVICE_CACHE: Optional[str] = None


def _detect_lgbm_gpu_device() -> str:
    """Probe LightGBM GPU/OpenCL support once and cache `'gpu'` or `'cpu'`."""
    global _LGBM_GPU_DEVICE_CACHE
    if _LGBM_GPU_DEVICE_CACHE is not None:
        return _LGBM_GPU_DEVICE_CACHE
    try:
        x_probe = np.array([[0.0, 1.0], [1.0, 0.0], [0.5, 0.5], [0.2, 0.8]], dtype=np.float32)
        y_probe = np.array([0.0, 1.0, 0.5, 0.25], dtype=np.float32)
        ds_probe = lgb.Dataset(x_probe, label=y_probe, params={"verbosity": -1})
        lgb.train(
            params={"objective": "regression", "device": "gpu", "verbosity": -1, "min_data_in_leaf": 1},
            train_set=ds_probe,
            num_boost_round=1,
        )
        _LGBM_GPU_DEVICE_CACHE = "gpu"
    except Exception:
        _LGBM_GPU_DEVICE_CACHE = "cpu"
    return _LGBM_GPU_DEVICE_CACHE
_LGB_DATASET_CACHE_LOCK = threading.Lock()
_LGB_DATASET_CACHE_MAX = 2
_LGB_DATASET_CACHE_SUSPENDED: bool = False


def configure_lgb_dataset_cache(max_entries: int = 2) -> int:
    """Configure the thread-safe LRU capacity of `_LGB_DATASET_CACHE`."""
    global _LGB_DATASET_CACHE_MAX
    new_max = max(0, int(max_entries))
    with _LGB_DATASET_CACHE_LOCK:
        _LGB_DATASET_CACHE_MAX = new_max
        while len(_LGB_DATASET_CACHE) > _LGB_DATASET_CACHE_MAX:
            _LGB_DATASET_CACHE.popitem(last=False)
    return new_max


def set_lgb_dataset_cache_suspended(suspended: bool) -> bool:
    """Temporarily suspend reading/writing `_LGB_DATASET_CACHE` (e.g. inside `walk_forward_predict`)."""
    global _LGB_DATASET_CACHE_SUSPENDED
    _LGB_DATASET_CACHE_SUSPENDED = bool(suspended)
    return _LGB_DATASET_CACHE_SUSPENDED


def clear_lgb_dataset_cache() -> int:
    """Clear the cached binned LightGBM training datasets, run GC, and return cleared count."""
    with _LGB_DATASET_CACHE_LOCK:
        cleared = len(_LGB_DATASET_CACHE)
        _LGB_DATASET_CACHE.clear()
    gc.collect()
    return cleared


def make_shared_lgb_datasets(
    X_train: Any,
    y_train: Any,
    X_valid: Optional[Any] = None,
    y_valid: Optional[Any] = None,
    *,
    sample_weight: Optional[Any] = None,
    valid_sample_weight: Optional[Any] = None,
    num_threads: Optional[int] = None,
    **bin_params: Any,
) -> Tuple[lgb.Dataset, Optional[lgb.Dataset]]:
    """Construct pre-binned `lgb.Dataset` objects with `free_raw_data=False` and `reference=train_ds` for validation."""
    params_dict: Dict[str, Any] = dict(bin_params) if bin_params else {}
    if num_threads is not None and int(num_threads) > 0:
        params_dict["num_threads"] = int(num_threads)
    effective_params = params_dict if params_dict else None
    train_ds = lgb.Dataset(
        X_train,
        label=y_train,
        weight=sample_weight,
        params=effective_params,
        free_raw_data=False,
    )
    train_ds.construct()
    valid_ds: Optional[lgb.Dataset] = None
    if X_valid is not None:
        valid_ds = lgb.Dataset(
            X_valid,
            label=y_valid,
            weight=valid_sample_weight,
            reference=train_ds,
            params=effective_params,
            free_raw_data=False,
        )
        valid_ds.construct()
    return train_ds, valid_ds


class _BoosterModelAdapter:
    """Lightweight adapter exposing `LGBMRegressor`-compatible `.booster_`, `.predict()`, and `.feature_importances_`."""

    def __init__(self, booster: lgb.Booster, importance_type: str = "gain"):
        self.booster_ = booster
        self.importance_type = str(importance_type or "gain").strip().lower()

    @property
    def feature_importances_(self) -> np.ndarray:
        return np.asarray(self.booster_.feature_importance(importance_type=self.importance_type), dtype=np.float64)

    def predict(self, X: Any) -> np.ndarray:
        return np.asarray(self.booster_.predict(X), dtype=np.float64)


class _LightGBMTimeGuardCallback:
    """Top-level LightGBM per-iteration callback that enforces `check_time_budget` mid-boosting."""

    order = 99
    before_iteration = False

    def __init__(self, start_time: Optional[float], context: str = "LightGBMNumeraiEstimator.fit", check_every: int = 10):
        self.start_time = None if start_time is None else float(start_time)
        self.context = str(context)
        self.check_every = max(1, int(check_every))

    def __call__(self, env: Any) -> None:
        if self.start_time is None:
            return
        iteration = int(getattr(env, "iteration", 0))
        if (iteration + 1) % self.check_every == 0:
            check_time_budget(self.start_time, context=self.context)


def _lgb_dataset_fingerprint(
    X_df: pd.DataFrame,
    y_arr: np.ndarray,
    sample_weights: Optional[np.ndarray],
    bin_params: Dict[str, Any],
) -> str:
    n_rows, n_cols = X_df.shape
    y_bytes = np.ascontiguousarray(y_arr, dtype=np.float32).tobytes()
    y_hash = hashlib.blake2b(y_bytes, digest_size=16).hexdigest()
    w_hash = (
        hashlib.blake2b(np.ascontiguousarray(sample_weights, dtype=np.float64).tobytes(), digest_size=16).hexdigest()
        if sample_weights is not None
        else "none"
    )
    # Sample first, middle, and last rows + column names/dtypes for fast collision-resistant fingerprinting
    sample_idx = np.unique(np.linspace(0, max(0, n_rows - 1), num=min(n_rows, 32), dtype=np.int64))
    sample_bytes = np.ascontiguousarray(X_df.to_numpy(copy=False)[sample_idx]).tobytes()
    x_hash = hashlib.blake2b(sample_bytes, digest_size=16).hexdigest()
    payload = json.dumps(
        {
            "shape": [int(n_rows), int(n_cols)],
            "cols": [str(c) for c in X_df.columns],
            "dtypes": [str(dt) for dt in X_df.dtypes],
            "bin_params": {k: repr(v) for k, v in sorted(bin_params.items())},
            "x_hash": x_hash,
            "y_hash": y_hash,
            "w_hash": w_hash,
        },
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.blake2b(payload, digest_size=24).hexdigest()


class LightGBMNumeraiEstimator(BaseNumeraiEstimator):
    """Child Class — LightGBM Regressor inheriting `BaseNumeraiEstimator` with full parameter exposure."""

    def __init__(
        self,
        extractor: Optional[NumeraiExtractions] = None,
        # BaseNumeraiEstimator shared parameters
        top_k: Optional[int] = None,
        correlation_method: Optional[str] = None,
        abs_corr: bool = True,
        era_weighting: Optional[str] = None,
        recency_decay: Optional[float] = 0.005,
        prediction_transform: Optional[str] = None,
        bias_correction: Optional[str] = None,
        walk_forward_step_eras: Optional[int] = None,
        walk_forward_window: str = "expanding",
        target_horizon_eras: int = 4,
        era_stride: int = 1,
        era_col: str = "era",
        target_col: str = "target",
        verbose: int = 0,
        random_state: int = 42,
        # LightGBM sklearn API parameters
        boosting_type: str = "gbdt",
        num_leaves: int = 31,
        max_depth: int = 5,
        learning_rate: float = 0.05,
        n_estimators: int = 200,
        subsample_for_bin: int = 200000,
        objective: str = "regression",
        min_split_gain: float = 0.0,
        min_child_weight: float = 1e-3,
        min_child_samples: int = 20,
        subsample: float = 1.0,
        subsample_freq: int = 0,
        colsample_bytree: float = 0.1,
        reg_alpha: float = 0.0,
        reg_lambda: float = 0.0,
        n_jobs: int = -1,
        importance_type: str = "gain",
        # LightGBM core tree / histogram / regularization / loss / DART parameters
        max_bin: int = 255,
        min_data_in_bin: int = 3,
        colsample_bynode: float = 1.0,
        extra_trees: bool = False,
        path_smooth: float = 0.0,
        max_delta_step: float = 0.0,
        linear_tree: bool = False,
        linear_lambda: float = 0.0,
        drop_rate: float = 0.1,
        max_drop: int = 50,
        skip_drop: float = 0.5,
        xgboost_dart_mode: bool = False,
        uniform_drop: bool = False,
        alpha: float = 0.9,
        fair_c: float = 1.0,
        feature_pre_filter: bool = True,
        force_col_wise: bool = False,
        force_row_wise: bool = False,
        lgbm_verbosity: int = -1,
        reuse_binned_dataset: bool = False,
    ):
        super().__init__(
            extractor=extractor,
            top_k=top_k,
            correlation_method=correlation_method,
            abs_corr=abs_corr,
            era_weighting=era_weighting,
            recency_decay=recency_decay,
            prediction_transform=prediction_transform,
            bias_correction=bias_correction,
            walk_forward_step_eras=walk_forward_step_eras,
            walk_forward_window=walk_forward_window,
            target_horizon_eras=target_horizon_eras,
            era_stride=era_stride,
            era_col=era_col,
            target_col=target_col,
            verbose=verbose,
            random_state=random_state,
        )
        self.boosting_type = boosting_type
        self.num_leaves = num_leaves
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.n_estimators = n_estimators
        self.subsample_for_bin = subsample_for_bin
        self.objective = objective
        self.min_split_gain = min_split_gain
        self.min_child_weight = min_child_weight
        self.min_child_samples = min_child_samples
        self.subsample = subsample
        self.subsample_freq = subsample_freq
        self.colsample_bytree = colsample_bytree
        self.reg_alpha = reg_alpha
        self.reg_lambda = reg_lambda
        self.n_jobs = n_jobs
        self.importance_type = importance_type

        self.max_bin = max_bin
        self.min_data_in_bin = min_data_in_bin
        self.colsample_bynode = colsample_bynode
        self.extra_trees = extra_trees
        self.path_smooth = path_smooth
        self.max_delta_step = max_delta_step
        self.linear_tree = linear_tree
        self.linear_lambda = linear_lambda
        self.drop_rate = drop_rate
        self.max_drop = max_drop
        self.skip_drop = skip_drop
        self.xgboost_dart_mode = xgboost_dart_mode
        self.uniform_drop = uniform_drop
        self.alpha = alpha
        self.fair_c = fair_c
        self.feature_pre_filter = feature_pre_filter
        self.force_col_wise = force_col_wise
        self.force_row_wise = force_row_wise
        self.lgbm_verbosity = lgbm_verbosity
        self.reuse_binned_dataset = reuse_binned_dataset

    def _build_lgbm_model(self) -> LGBMRegressor:
        boosting = str(_decode_structured(self.boosting_type) or "gbdt").strip().lower()
        objective = str(_decode_structured(self.objective) or "regression").strip().lower()
        importance_type = str(_decode_structured(self.importance_type) or "gain").strip().lower()

        subsample = float(np.clip(float(self.subsample), 1e-4, 1.0))
        subsample_freq = max(0, int(self.subsample_freq))
        colsample_bytree = float(np.clip(float(self.colsample_bytree), 1e-4, 1.0))
        colsample_bynode = float(np.clip(float(self.colsample_bynode), 1e-4, 1.0))

        # LightGBM 'rf' boosting requires bagging (subsample < 1.0 and subsample_freq >= 1)
        if boosting == "rf":
            if subsample >= 1.0:
                subsample = 0.8
            if subsample_freq < 1:
                subsample_freq = 1

        max_depth = int(self.max_depth)
        num_leaves = max(2, int(self.num_leaves))
        if max_depth > 0:
            max_possible_leaves = int(2 ** min(max_depth, 20))
            num_leaves = min(num_leaves, max(2, max_possible_leaves))

        force_col_wise = bool(self.force_col_wise)
        force_row_wise = bool(self.force_row_wise)
        if force_col_wise and force_row_wise:
            force_row_wise = False

        is_ranking = is_lgbm_ranking_objective(objective)
        is_classification = (not is_ranking) and is_lgbm_classification_objective(objective)
        n_cls = int(getattr(self, "_n_classes_", 0))
        effective_linear_tree = bool(self.linear_tree)
        if effective_linear_tree and (is_ranking or (is_classification and n_cls > 2)):
            print(
                f"[LightGBM] Disabling linear_tree=True for objective={objective!r} "
                f"(n_classes={n_cls}): unsupported/unstable in LightGBM; using standard leaves."
            )
            effective_linear_tree = False

        extra_kwargs: Dict[str, Any] = {
            "max_bin": max(2, int(self.max_bin)),
            "min_data_in_bin": max(1, int(self.min_data_in_bin)),
            "feature_fraction_bynode": colsample_bynode,
            "extra_trees": bool(self.extra_trees),
            "path_smooth": max(0.0, float(self.path_smooth)),
            "max_delta_step": float(self.max_delta_step),
            "linear_tree": effective_linear_tree,
            "linear_lambda": max(0.0, float(self.linear_lambda)),
            "feature_pre_filter": bool(self.feature_pre_filter),
            "force_col_wise": force_col_wise,
            "force_row_wise": force_row_wise,
            "verbosity": int(self.lgbm_verbosity),
        }

        if boosting == "dart":
            extra_kwargs.update({
                "drop_rate": float(np.clip(float(self.drop_rate), 0.0, 1.0)),
                "max_drop": int(self.max_drop),
                "skip_drop": float(np.clip(float(self.skip_drop), 0.0, 1.0)),
                "xgboost_dart_mode": bool(self.xgboost_dart_mode),
                "uniform_drop": bool(self.uniform_drop),
            })

        if objective == "quantile":
            extra_kwargs["alpha"] = float(np.clip(float(self.alpha), 1e-4, 1.0 - 1e-4))
        elif objective == "huber":
            extra_kwargs["alpha"] = max(1e-6, float(self.alpha))
        elif objective == "fair":
            extra_kwargs["fair_c"] = max(1e-6, float(self.fair_c))

        detected_device = _detect_lgbm_gpu_device()
        use_gpu = (
            detected_device == "gpu"
            and int(extra_kwargs.get("max_bin", 255)) <= 255
            and not bool(extra_kwargs.get("linear_tree", False))
        )
        if use_gpu:
            extra_kwargs["device"] = "gpu"
            extra_kwargs["gpu_use_dp"] = False
        else:
            extra_kwargs["device"] = "cpu"

        common_kwargs: Dict[str, Any] = {
            "boosting_type": boosting,
            "num_leaves": num_leaves,
            "max_depth": max_depth,
            "learning_rate": max(1e-5, float(self.learning_rate)),
            "n_estimators": max(1, int(self.n_estimators)),
            "subsample_for_bin": max(100, int(self.subsample_for_bin)),
            "objective": objective,
            "min_split_gain": max(0.0, float(self.min_split_gain)),
            "min_child_weight": max(0.0, float(self.min_child_weight)),
            "min_child_samples": max(1, int(self.min_child_samples)),
            "subsample": subsample,
            "subsample_freq": subsample_freq,
            "colsample_bytree": colsample_bytree,
            "reg_alpha": max(0.0, float(self.reg_alpha)),
            "reg_lambda": max(0.0, float(self.reg_lambda)),
            "random_state": int(self.random_state),
            "n_jobs": int(self.n_jobs),
            "importance_type": importance_type,
            **extra_kwargs,
        }
        if is_lgbm_ranking_objective(objective):
            common_kwargs["objective"] = resolve_lgbm_objective(objective, 0)
            return LGBMRanker(**common_kwargs)
        if is_lgbm_classification_objective(objective):
            n_cls = int(getattr(self, "_n_classes_", 0))
            common_kwargs["objective"] = resolve_lgbm_objective(objective, n_cls)
            return LGBMClassifier(**common_kwargs)
        return LGBMRegressor(**common_kwargs)

    def fit(
        self,
        X: Any,
        y: Any,
        sample_weight: Optional[Any] = None,
        eras: Optional[Any] = None,
    ) -> "LightGBMNumeraiEstimator":
        return self._fit_with_fail_safe(
            self._fit_impl,
            X,
            y,
            sample_weight=sample_weight,
            eras=eras,
            context="LightGBMNumeraiEstimator.fit",
        )

    def _fit_impl(
        self,
        X: Any,
        y: Any,
        sample_weight: Optional[Any] = None,
        eras: Optional[Any] = None,
    ) -> "LightGBMNumeraiEstimator":
        fit_start_t = (get_active_fold_start() or time.perf_counter()) if is_cv_time_guard_active() else None
        features_df, _, target_values, _, sample_weights, era_values = self._prepare_fit_inputs(
            X, y, sample_weight=sample_weight, eras=eras, return_matrix=False
        )
        check_time_budget(fit_start_t, context="LightGBMNumeraiEstimator.fit")
        selected_cols = list(self.selected_feature_names_)
        selected_df = features_df if len(selected_cols) == len(features_df.columns) and list(features_df.columns) == selected_cols else features_df[selected_cols]
        self._is_ranking_ = is_lgbm_ranking_objective(self.objective)
        self._is_classification_ = (not self._is_ranking_) and is_lgbm_classification_objective(self.objective)
        self._class_values_ = None
        self._n_classes_ = 0

        if self._is_classification_:
            y_cls, class_values = encode_classification_targets(target_values)
            self._class_values_ = class_values
            self._n_classes_ = len(class_values)

        effective_linear_tree = bool(self.linear_tree) and not (
            self._is_ranking_ or (self._is_classification_ and self._n_classes_ > 2)
        )
        can_reuse_binned = (
            bool(self.reuse_binned_dataset)
            and (not _LGB_DATASET_CACHE_SUSPENDED)
            and (not effective_linear_tree)
        )
        check_memory_budget(
            estimate_lgbm_fit_bytes(
                len(selected_df),
                len(selected_cols),
                linear_tree=effective_linear_tree,
                reuse_binned_dataset=can_reuse_binned,
                is_classification=self._is_classification_,
                n_classes=max(1, self._n_classes_),
                is_ranking=self._is_ranking_,
            ),
            context="LightGBMNumeraiEstimator.fit",
        )
        if int(self.verbose) >= 2:
            log_memory_snapshot(
                f"LGBM.fit rows={len(selected_df)} cols={len(selected_cols)} "
                f"obj={self.objective} linear_tree={effective_linear_tree} cache={can_reuse_binned}"
            )

        model = self._build_lgbm_model()
        time_cb = _LightGBMTimeGuardCallback(fit_start_t, context="LightGBMNumeraiEstimator.fit", check_every=10)
        if self._is_ranking_:
            order, group_sizes, _ = build_era_ranking_groups(era_values, len(target_values))
            y_rank, _ = encode_classification_targets(target_values[order])
            X_rank = selected_df.to_numpy(dtype=np.float32, copy=False)[order]
            fit_kwargs: Dict[str, Any] = {"group": group_sizes, "callbacks": [time_cb]}
            if sample_weights is not None:
                fit_kwargs["sample_weight"] = np.asarray(sample_weights, dtype=np.float64)[order]
            model.fit(X_rank, y_rank, **fit_kwargs)
            self.model_ = model
        elif self._is_classification_:
            fit_kwargs = {"callbacks": [time_cb]}
            if sample_weights is not None:
                fit_kwargs["sample_weight"] = sample_weights
            model.fit(selected_df, y_cls, **fit_kwargs)
            self.model_ = model
        elif can_reuse_binned:
            raw_params = model.get_params()
            num_boost_round = int(raw_params.pop("n_estimators", 200))
            importance_type = str(raw_params.pop("importance_type", "gain") or "gain").strip().lower()
            raw_params.pop("class_weight", None)
            seed_val = raw_params.pop("random_state", None)
            if seed_val is not None:
                raw_params["seed"] = int(seed_val)
            n_jobs_val = raw_params.pop("n_jobs", -1)
            if n_jobs_val is not None:
                raw_params["n_jobs"] = int(n_jobs_val)
            bin_params = {
                "max_bin": int(raw_params.get("max_bin", 255)),
                "min_data_in_bin": int(raw_params.get("min_data_in_bin", 3)),
                "subsample_for_bin": int(raw_params.get("subsample_for_bin", 200000)),
                "feature_pre_filter": bool(raw_params.get("feature_pre_filter", True)),
                "linear_tree": bool(raw_params.get("linear_tree", False)),
            }
            ds_key = _lgb_dataset_fingerprint(selected_df, target_values, sample_weights, bin_params)
            with _LGB_DATASET_CACHE_LOCK:
                train_ds = _LGB_DATASET_CACHE.get(ds_key)
                if train_ds is not None:
                    _LGB_DATASET_CACHE.move_to_end(ds_key)
            if train_ds is None:
                ds_threads = int(n_jobs_val) if (n_jobs_val is not None and int(n_jobs_val) > 0) else None
                built_ds, _ = make_shared_lgb_datasets(
                    selected_df,
                    target_values,
                    sample_weight=sample_weights,
                    num_threads=ds_threads,
                    **bin_params,
                )
                with _LGB_DATASET_CACHE_LOCK:
                    existing_ds = _LGB_DATASET_CACHE.get(ds_key)
                    if existing_ds is not None:
                        _LGB_DATASET_CACHE.move_to_end(ds_key)
                        train_ds = existing_ds
                    else:
                        train_ds = built_ds
                        if _LGB_DATASET_CACHE_MAX > 0:
                            _LGB_DATASET_CACHE[ds_key] = train_ds
                            _LGB_DATASET_CACHE.move_to_end(ds_key)
                            while len(_LGB_DATASET_CACHE) > _LGB_DATASET_CACHE_MAX:
                                _LGB_DATASET_CACHE.popitem(last=False)
            try:
                booster = lgb.train(
                    params=raw_params,
                    train_set=train_ds,
                    num_boost_round=num_boost_round,
                    callbacks=[time_cb],
                )
            except lgb.basic.LightGBMError:
                if raw_params.get("device") == "gpu":
                    raw_params["device"] = "cpu"
                    raw_params.pop("gpu_use_dp", None)
                    booster = lgb.train(
                        params=raw_params,
                        train_set=train_ds,
                        num_boost_round=num_boost_round,
                        callbacks=[time_cb],
                    )
                else:
                    raise
            self.model_ = _BoosterModelAdapter(booster, importance_type=importance_type)
        else:
            fit_kwargs: Dict[str, Any] = {"callbacks": [time_cb]}
            if sample_weights is not None:
                fit_kwargs["sample_weight"] = sample_weights

            try:
                model.fit(selected_df, target_values, **fit_kwargs)
            except lgb.basic.LightGBMError:
                if model.get_params().get("device") == "gpu":
                    model.set_params(device="cpu")
                    model.fit(selected_df, target_values, **fit_kwargs)
                else:
                    raise
            self.model_ = model

        booster = self.model_.booster_
        gain_imp = np.asarray(booster.feature_importance(importance_type="gain"), dtype=np.float64)
        split_imp = np.asarray(booster.feature_importance(importance_type="split"), dtype=np.float64)
        self.feature_importances_ = np.asarray(self.model_.feature_importances_, dtype=np.float64)
        self.feature_importance_df_ = (
            pd.DataFrame({
                "feature": selected_cols,
                "gain_importance": gain_imp,
                "split_importance": split_imp,
                "train_corr": np.asarray(self.selected_corrs_, dtype=np.float64),
            })
            .sort_values(["gain_importance", "split_importance"], ascending=False, kind="stable")
            .reset_index(drop=True)
        )

        if self.bias_correction not in (None, False, "None", "none", ""):
            raw_train_pred = np.asarray(self.model_.predict(selected_df), dtype=np.float64).ravel()
            self._fit_bias_correction(target_values, raw_train_pred, era_values)
            del raw_train_pred
        else:
            self.learned_bias_offset_ = 0.0

        del selected_df, features_df
        return self

    def predict(self, X: Any) -> np.ndarray:
        aborted = self._aborted_predict(X)
        if aborted is not None:
            return aborted
        if not hasattr(self, "model_"):
            raise ValueError("LightGBMNumeraiEstimator must be fitted before calling predict.")
        features_df, era_values = self._prepare_predict_df(X)
        selected_cols = list(self.selected_feature_names_)
        selected_df = features_df if len(selected_cols) == len(features_df.columns) and list(features_df.columns) == selected_cols else features_df[selected_cols]
        if getattr(self, "_is_classification_", False) and getattr(self, "_class_values_", None) is not None:
            probs = np.asarray(self.model_.predict_proba(selected_df), dtype=np.float64)
            class_vals = np.asarray(self._class_values_, dtype=np.float64)
            if probs.ndim == 2 and probs.shape[1] == len(class_vals):
                raw_pred = probs @ class_vals
            elif probs.ndim == 2 and probs.shape[1] == 2 and len(class_vals) == 2:
                raw_pred = probs[:, 1] * class_vals[1] + probs[:, 0] * class_vals[0]
            else:
                raw_pred = np.asarray(self.model_.predict(selected_df), dtype=np.float64).ravel()
        else:
            raw_pred = np.asarray(self.model_.predict(selected_df), dtype=np.float64).ravel()
        del selected_df, features_df
        return self._apply_prediction_transform(raw_pred, era_values)


LightGBMEstimator = LightGBMNumeraiEstimator


def extract_lgbm_interpretability(
    fitted_models: Mapping[str, Any],
    *,
    model_name: str = "LightGBM Regressor",
    top_n: int = 20,
    feature_groups: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Extract compact LightGBM importance, feature-percentage share, and group distribution summaries."""
    if model_name not in fitted_models:
        return {}
    fitted_lgbm = fitted_models[model_name].named_steps["estimator"]
    cap = max(1, int(top_n))
    full_imp_df = fitted_lgbm.feature_importance_df_
    share_summary = build_feature_importance_share_and_group_summary(
        full_imp_df,
        feature_col="feature",
        importance_col="gain_importance",
        split_col="split_importance",
        feature_groups=feature_groups,
        top_n=cap,
    )
    return {
        "model_name": str(model_name),
        "num_trees": int(fitted_lgbm.model_.booster_.num_trees()),
        "selected_features": int(len(fitted_lgbm.selected_feature_names_)),
        "boosting_type": fitted_lgbm.boosting_type,
        "objective": fitted_lgbm.objective,
        "top_importance_df": full_imp_df.head(cap).copy(),
        "share_summary": share_summary,
    }


def display_lgbm_interpretability(
    interpretability: Mapping[str, Any],
    *,
    results_dir: Optional[Any] = None,
    timestamp: str = "",
    experiment_name: str = "",
    save_results: bool = False,
) -> None:
    """Display and plot compact LightGBM feature-importance, % share, and group distribution artifacts."""
    if not interpretability:
        return

    top_imp_df = interpretability["top_importance_df"]
    print(
        f"3D. LightGBM Fitted Summary | trees={interpretability['num_trees']} | "
        f"selected_features={interpretability['selected_features']} | "
        f"boosting_type={interpretability['boosting_type']} | objective={interpretability['objective']}"
    )
    display_compact_dataframe(top_imp_df, title="3D-i. Top 20 LightGBM Features by Gain Importance:")

    if plt is not None and len(top_imp_df):
        plot_imp_df = top_imp_df.sort_values("gain_importance", ascending=True)
        fig_imp, ax_imp = plt.subplots(figsize=(10, 6))
        ax_imp.barh(plot_imp_df["feature"], plot_imp_df["gain_importance"], color="#2563eb", alpha=0.85)
        ax_imp.set_xlabel("Gain Importance")
        ax_imp.set_title("3D-i. Top 20 LightGBM Features by Gain Importance")
        fig_imp.tight_layout()
        if save_results and results_dir is not None:
            out_dir = Path(results_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            fig_imp.savefig(out_dir / f"{timestamp}_{experiment_name}_feature_importance.png", dpi=140)
        plt.show()
        plt.close(fig_imp)
        del fig_imp
        gc.collect()

    share_summary = interpretability.get("share_summary")
    if share_summary:
        plot_interpretability_share_and_groups(
            share_summary,
            model_label="LightGBM",
            metric_label="Gain Importance",
            results_dir=results_dir,
            timestamp=timestamp,
            experiment_name=experiment_name,
            save_results=save_results,
        )
