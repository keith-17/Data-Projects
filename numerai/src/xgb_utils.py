"""xgb_utils.py — XGBoostNumeraiEstimator child class of BaseNumeraiEstimator with all XGBoost parameters exposed.

Supports seamless switching between regression, classification, and per-era ranking objectives:
- regression: XGBRegressor (e.g. 'regression' -> 'reg:squarederror')
- classification: XGBClassifier with expected-value probability decoding
- ranking: XGBRanker (e.g. 'ranking' -> 'rank:ndcg') grouped by era (`qid`)
"""

from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

try:
    import xgboost as xgb
    from xgboost import XGBClassifier, XGBRanker, XGBRegressor
except ImportError:  # pragma: no cover
    xgb = None  # type: ignore[assignment]
    XGBClassifier = None  # type: ignore[assignment,misc]
    XGBRanker = None  # type: ignore[assignment,misc]
    XGBRegressor = None  # type: ignore[assignment,misc]

try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None  # type: ignore[assignment]

from baseline_utils import BaseNumeraiEstimator
from utils import (
    NumeraiExtractions,
    build_feature_importance_share_and_group_summary,
    check_memory_budget,
    check_time_budget,
    display_compact_dataframe,
    get_active_fold_start,
    is_cv_time_guard_active,
    plot_interpretability_share_and_groups,
    release_process_memory,
)

_CLASSIFICATION_OBJECTIVES = frozenset(
    {
        "classification",
        "binary:logistic",
        "binary:logitraw",
        "binary:hinge",
        "multi:softprob",
        "multi:softmax",
    }
)

_RANKING_OBJECTIVES = frozenset(
    {
        "ranking",
        "ranker",
        "lambdarank",
        "rank:ndcg",
        "rank:pairwise",
        "rank:map",
    }
)


def is_classification_objective(objective: str) -> bool:
    """Return True when the requested objective string selects classification mode."""
    norm = str(objective or "regression").strip().lower()
    return norm in _CLASSIFICATION_OBJECTIVES or norm.startswith("binary:") or norm.startswith("multi:")


def is_ranking_objective(objective: str) -> bool:
    """Return True when the requested objective string selects Learning-to-Rank mode."""
    norm = str(objective or "regression").strip().lower()
    return norm in _RANKING_OBJECTIVES or norm.startswith("rank:")


def encode_classification_targets(y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Encode continuous or discrete targets into 0..K-1 integer labels and sorted class values."""
    arr = np.asarray(y, dtype=np.float64).ravel()
    unique_vals = np.unique(arr[~np.isnan(arr)])
    if len(unique_vals) <= 10:
        class_values = np.sort(unique_vals)
        y_int = np.searchsorted(class_values, arr).astype(np.int64)
        return y_int, class_values
    quantiles = np.linspace(0.0, 1.0, 6)
    edges = np.unique(np.quantile(arr, quantiles))
    if len(edges) < 3:
        class_values = np.sort(unique_vals)
        y_int = np.searchsorted(class_values, arr).astype(np.int64)
        return y_int, class_values
    y_int = np.clip(np.digitize(arr, edges[1:-1], right=False), 0, len(edges) - 2).astype(np.int64)
    class_values = np.array(
        [
            float(np.mean(arr[y_int == idx])) if np.any(y_int == idx) else float(edges[idx])
            for idx in range(len(edges) - 1)
        ],
        dtype=np.float64,
    )
    return y_int, class_values


def build_era_ranking_groups(
    era_values: Optional[np.ndarray],
    n_rows: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (sort_order, group_sizes, sorted_qid) grouping rows by era for Learning-to-Rank."""
    if era_values is None or len(era_values) != n_rows:
        order = np.arange(n_rows, dtype=np.int64)
        group_sizes = np.array([n_rows], dtype=np.int64)
        qid = np.zeros(n_rows, dtype=np.int64)
        return order, group_sizes, qid
    codes, _ = pd.factorize(pd.Series(era_values), sort=True)
    order = np.argsort(codes, kind="mergesort").astype(np.int64)
    sorted_qid = codes[order].astype(np.int64)
    _, group_sizes = np.unique(sorted_qid, return_counts=True)
    return order, group_sizes.astype(np.int64), sorted_qid


def resolve_xgb_objective(objective: str, n_classes: int) -> str:
    """Map high-level 'regression'/'classification'/'ranking' or explicit XGBoost objective to a valid XGBoost objective."""
    norm = str(objective or "regression").strip()
    lower = norm.lower()
    if lower == "regression":
        return "reg:squarederror"
    if lower == "classification":
        return "binary:logistic" if n_classes <= 2 else "multi:softprob"
    if lower in ("ranking", "ranker", "lambdarank"):
        return "rank:ndcg"
    return norm


class XGBoostNumeraiEstimator(BaseNumeraiEstimator):
    """Child Class — XGBoost Regressor/Classifier/Ranker inheriting `BaseNumeraiEstimator` with full parameter exposure."""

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
        # XGBoost core & sklearn API parameters
        objective: str = "regression",
        booster: str = "gbtree",
        tree_method: str = "hist",
        n_estimators: int = 200,
        learning_rate: float = 0.05,
        max_depth: int = 5,
        max_leaves: int = 0,
        max_bin: int = 256,
        grow_policy: str = "depthwise",
        min_child_weight: float = 1.0,
        gamma: float = 0.0,
        subsample: float = 0.8,
        colsample_bytree: float = 0.1,
        colsample_bylevel: float = 1.0,
        colsample_bynode: float = 1.0,
        reg_alpha: float = 0.0,
        reg_lambda: float = 1.0,
        max_delta_step: float = 0.0,
        scale_pos_weight: float = 1.0,
        # DART booster parameters
        sample_type: str = "uniform",
        normalize_type: str = "tree",
        rate_drop: float = 0.0,
        one_drop: bool = False,
        skip_drop: float = 0.0,
        # Execution & diagnostics
        eval_metric: Optional[str] = None,
        importance_type: str = "gain",
        n_jobs: int = -1,
        device: str = "cpu",
        xgb_verbosity: int = 0,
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
        self.objective = objective
        self.booster = booster
        self.tree_method = tree_method
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.max_leaves = max_leaves
        self.max_bin = max_bin
        self.grow_policy = grow_policy
        self.min_child_weight = min_child_weight
        self.gamma = gamma
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.colsample_bylevel = colsample_bylevel
        self.colsample_bynode = colsample_bynode
        self.reg_alpha = reg_alpha
        self.reg_lambda = reg_lambda
        self.max_delta_step = max_delta_step
        self.scale_pos_weight = scale_pos_weight
        self.sample_type = sample_type
        self.normalize_type = normalize_type
        self.rate_drop = rate_drop
        self.one_drop = one_drop
        self.skip_drop = skip_drop
        self.eval_metric = eval_metric
        self.importance_type = importance_type
        self.n_jobs = n_jobs
        self.device = device
        self.xgb_verbosity = xgb_verbosity

    def _build_xgb_kwargs(self, resolved_objective: str) -> Dict[str, Any]:
        """Assemble keyword arguments for XGBRegressor, XGBClassifier, or XGBRanker."""
        kwargs: Dict[str, Any] = {
            "objective": resolved_objective,
            "booster": self.booster,
            "tree_method": self.tree_method,
            "n_estimators": max(1, int(self.n_estimators)),
            "learning_rate": max(1e-5, float(self.learning_rate)),
            "max_depth": int(self.max_depth),
            "max_leaves": int(self.max_leaves),
            "max_bin": int(self.max_bin),
            "grow_policy": self.grow_policy,
            "min_child_weight": max(0.0, float(self.min_child_weight)),
            "gamma": max(0.0, float(self.gamma)),
            "subsample": float(np.clip(float(self.subsample), 0.05, 1.0)),
            "colsample_bytree": float(np.clip(float(self.colsample_bytree), 0.01, 1.0)),
            "colsample_bylevel": float(np.clip(float(self.colsample_bylevel), 0.01, 1.0)),
            "colsample_bynode": float(np.clip(float(self.colsample_bynode), 0.01, 1.0)),
            "reg_alpha": max(0.0, float(self.reg_alpha)),
            "reg_lambda": max(0.0, float(self.reg_lambda)),
            "max_delta_step": float(self.max_delta_step),
            "importance_type": self.importance_type,
            "n_jobs": int(self.n_jobs),
            "device": self.device,
            "random_state": int(self.random_state),
            "verbosity": int(self.xgb_verbosity),
        }
        if self.eval_metric is not None:
            kwargs["eval_metric"] = self.eval_metric
        if self.booster == "dart":
            kwargs["sample_type"] = self.sample_type
            kwargs["normalize_type"] = self.normalize_type
            kwargs["rate_drop"] = float(self.rate_drop)
            kwargs["one_drop"] = bool(self.one_drop)
            kwargs["skip_drop"] = float(self.skip_drop)
        if resolved_objective.startswith("binary:"):
            kwargs["scale_pos_weight"] = float(self.scale_pos_weight)
        return kwargs

    def fit(
        self,
        X: Any,
        y: Any,
        sample_weight: Optional[Any] = None,
        eras: Optional[Any] = None,
    ) -> "XGBoostNumeraiEstimator":
        """Fit XGBoost model with memory/time fail-safe guards."""
        return self._fit_with_fail_safe(
            self._fit_impl,
            X,
            y,
            sample_weight=sample_weight,
            eras=eras,
            context="XGBoostNumeraiEstimator.fit",
        )

    def _fit_impl(
        self,
        X: Any,
        y: Any,
        sample_weight: Optional[Any] = None,
        eras: Optional[Any] = None,
    ) -> "XGBoostNumeraiEstimator":
        """Internal fit implementation supporting regression, classification, and per-era ranking."""
        if xgb is None:
            raise ImportError("xgboost is required for XGBoostNumeraiEstimator. Install with `pip install xgboost`.")

        fit_start_t = (get_active_fold_start() or time.perf_counter()) if is_cv_time_guard_active() else None
        features_df, X_mat, target_values, _, sample_weights, era_values = self._prepare_fit_inputs(
            X, y, sample_weight=sample_weight, eras=eras, return_matrix=True
        )
        del features_df
        check_time_budget(fit_start_t, context="XGBoostNumeraiEstimator.fit")
        selected_cols = list(self.selected_feature_names_)

        self._is_ranking_ = is_ranking_objective(self.objective)
        self._is_classification_ = (not self._is_ranking_) and is_classification_objective(self.objective)
        rank_order: Optional[np.ndarray] = None

        if self._is_ranking_:
            self._class_values_ = None
            rank_order, _, sorted_qid = build_era_ranking_groups(era_values, len(target_values))
            # Reorder compact int8 matrix BEFORE upcasting to float32 to avoid a second full float32 copy
            X_arr = np.asarray(X_mat[rank_order], dtype=np.float32)
            del X_mat
            check_memory_budget(int(X_arr.nbytes), context="XGBoostNumeraiEstimator.fit")
            y_rank, _ = encode_classification_targets(target_values[rank_order])
            resolved_obj = resolve_xgb_objective(self.objective, 0)
            xgb_kwargs = self._build_xgb_kwargs(resolved_obj)
            self.model_ = XGBRanker(**xgb_kwargs)
            fit_kwargs: Dict[str, Any] = {"qid": sorted_qid}
            if sample_weights is not None:
                # Per-group weights for XGBRanker: mean weight per era group
                w_sorted = np.asarray(sample_weights, dtype=np.float64)[rank_order]
                _, first_idx, counts = np.unique(sorted_qid, return_index=True, return_counts=True)
                group_weights = np.array(
                    [float(np.mean(w_sorted[idx : idx + cnt])) for idx, cnt in zip(first_idx, counts)],
                    dtype=np.float64,
                )
                fit_kwargs["sample_weight"] = group_weights
            self.model_.fit(X_arr, y_rank, **fit_kwargs)
        elif self._is_classification_:
            X_arr = np.asarray(X_mat, dtype=np.float32)
            del X_mat
            check_memory_budget(int(X_arr.nbytes), context="XGBoostNumeraiEstimator.fit")
            y_fit, class_values = encode_classification_targets(target_values)
            self._class_values_ = class_values
            resolved_obj = resolve_xgb_objective(self.objective, len(class_values))
            xgb_kwargs = self._build_xgb_kwargs(resolved_obj)
            self.model_ = XGBClassifier(**xgb_kwargs)
            fit_kwargs = {}
            if sample_weights is not None:
                fit_kwargs["sample_weight"] = sample_weights
            self.model_.fit(X_arr, y_fit, **fit_kwargs)
        else:
            X_arr = np.asarray(X_mat, dtype=np.float32)
            del X_mat
            check_memory_budget(int(X_arr.nbytes), context="XGBoostNumeraiEstimator.fit")
            self._class_values_ = None
            resolved_obj = resolve_xgb_objective(self.objective, 0)
            xgb_kwargs = self._build_xgb_kwargs(resolved_obj)
            self.model_ = XGBRegressor(**xgb_kwargs)
            fit_kwargs = {}
            if sample_weights is not None:
                fit_kwargs["sample_weight"] = sample_weights
            self.model_.fit(X_arr, target_values, **fit_kwargs)

        imp = np.asarray(self.model_.feature_importances_, dtype=np.float64)
        self.feature_importances_ = imp
        self.feature_importance_df_ = (
            pd.DataFrame(
                {
                    "feature": selected_cols,
                    "gain_importance": imp,
                    "split_importance": imp,
                    "train_corr": np.asarray(self.selected_corrs_, dtype=np.float64),
                }
            )
            .sort_values(["gain_importance"], ascending=False, kind="stable")
            .reset_index(drop=True)
        )

        if self.bias_correction not in (None, False, "None", "none", ""):
            raw_train_pred = self._predict_raw_matrix(X_arr)
            if rank_order is not None:
                self._fit_bias_correction(target_values[rank_order], raw_train_pred, era_values[rank_order])
            else:
                self._fit_bias_correction(target_values, raw_train_pred, era_values)
            del raw_train_pred
        else:
            self.learned_bias_offset_ = 0.0

        del X_arr
        release_process_memory()
        return self

    def _predict_chunk_raw(self, X_chunk: np.ndarray) -> np.ndarray:
        """Predict a single contiguous row chunk, returning continuous float64 predictions."""
        if getattr(self, "_is_classification_", False) and getattr(self, "_class_values_", None) is not None:
            probs = np.asarray(self.model_.predict_proba(X_chunk), dtype=np.float64)
            class_vals = np.asarray(self._class_values_, dtype=np.float64)
            if probs.ndim == 2 and probs.shape[1] == len(class_vals):
                return probs @ class_vals
            if probs.ndim == 2 and probs.shape[1] == 2 and len(class_vals) == 2:
                return probs[:, 1] * class_vals[1] + probs[:, 0] * class_vals[0]
            return np.asarray(self.model_.predict(X_chunk), dtype=np.float64).ravel()
        return np.asarray(self.model_.predict(X_chunk), dtype=np.float64).ravel()

    def _predict_raw_matrix(self, X_mat: np.ndarray, chunk_size: int = 131_072) -> np.ndarray:
        """Return continuous raw predictions in bounded row chunks with CPU fallback on CUDA OOM."""
        n_rows = int(X_mat.shape[0])
        if n_rows == 0:
            return np.empty(0, dtype=np.float64)

        step = max(1, int(chunk_size))
        out = np.empty(n_rows, dtype=np.float64)
        original_device = str(getattr(self.model_, "device", self.device) or self.device)
        switched_to_cpu = False

        try:
            for start in range(0, n_rows, step):
                end = min(n_rows, start + step)
                X_chunk = X_mat[start:end]
                try:
                    out[start:end] = self._predict_chunk_raw(X_chunk)
                except Exception as exc:
                    err_msg = str(exc).lower()
                    is_cuda_oom = (
                        not switched_to_cpu
                        and original_device.lower() != "cpu"
                        and ("out of memory" in err_msg or "cudaerrormemoryallocation" in err_msg)
                    )
                    if not is_cuda_oom:
                        raise
                    self.model_.set_params(device="cpu")
                    switched_to_cpu = True
                    out[start:end] = self._predict_chunk_raw(X_chunk)
        finally:
            if switched_to_cpu:
                self.model_.set_params(device=original_device)
        return out

    def predict(self, X: Any) -> np.ndarray:
        """Predict Numerai target values with optional era-wise transforms and bias correction."""
        aborted = self._aborted_predict(X)
        if aborted is not None:
            return aborted
        if not hasattr(self, "model_"):
            raise ValueError("XGBoostNumeraiEstimator must be fitted before calling predict.")
        X_mat, era_values = self._prepare_predict_matrix(X, matrix_dtype=np.float32)
        raw_pred = self._predict_raw_matrix(X_mat)
        return self._apply_prediction_transform(raw_pred, era_values)


def extract_xgb_interpretability(
    fitted_models: Mapping[str, Any],
    *,
    model_name: str = "XGBoost Regressor",
    top_n: int = 20,
    feature_groups: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Extract compact XGBoost importance, feature-percentage share, and group distribution summaries."""
    if model_name not in fitted_models:
        return {}
    fitted_xgb = fitted_models[model_name].named_steps["estimator"]
    cap = max(1, int(top_n))
    full_imp_df = fitted_xgb.feature_importance_df_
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
        "num_trees": int(getattr(fitted_xgb, "n_estimators", 0)),
        "selected_features": int(len(fitted_xgb.selected_feature_names_)),
        "booster": fitted_xgb.booster,
        "objective": fitted_xgb.objective,
        "top_importance_df": full_imp_df.head(cap).copy(),
        "share_summary": share_summary,
    }


def display_xgb_interpretability(
    interpretability: Mapping[str, Any],
    *,
    results_dir: Optional[Any] = None,
    timestamp: str = "",
    experiment_name: str = "",
    save_results: bool = False,
) -> None:
    """Display and plot compact XGBoost feature-importance, % share, and group distribution artifacts."""
    if not interpretability:
        return

    top_imp_df = interpretability["top_importance_df"]
    print(
        f"3D. XGBoost Fitted Summary | trees={interpretability['num_trees']} | "
        f"selected_features={interpretability['selected_features']} | "
        f"booster={interpretability['booster']} | objective={interpretability['objective']}"
    )
    display_compact_dataframe(top_imp_df, title="3D-i. Top 20 XGBoost Features by Gain Importance:")

    if plt is not None and len(top_imp_df):
        plot_imp_df = top_imp_df.sort_values("gain_importance", ascending=True)
        fig_imp, ax_imp = plt.subplots(figsize=(10, 6))
        ax_imp.barh(plot_imp_df["feature"], plot_imp_df["gain_importance"], color="#16a34a", alpha=0.85)
        ax_imp.set_xlabel("Gain Importance")
        ax_imp.set_title("3D-i. Top 20 XGBoost Features by Gain Importance")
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
            model_label="XGBoost",
            metric_label="Gain Importance",
            results_dir=results_dir,
            timestamp=timestamp,
            experiment_name=experiment_name,
            save_results=save_results,
        )
