"""catboost_utils.py — CatBoostNumeraiEstimator child class of BaseNumeraiEstimator with all CatBoost parameters exposed.

Supports seamless switching between regression, classification, and per-era ranking objectives:
- regression: CatBoostRegressor (e.g. 'regression' -> 'RMSE')
- classification: CatBoostClassifier with expected-value probability decoding
- ranking: CatBoostRanker (e.g. 'ranking' -> 'YetiRank') grouped by era (`group_id`)
"""

from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import numpy as np
import pandas as pd

try:
    import catboost as cb
    from catboost import CatBoostClassifier, CatBoostRanker, CatBoostRegressor, Pool
except ImportError:  # pragma: no cover
    cb = None  # type: ignore[assignment]
    CatBoostClassifier = None  # type: ignore[assignment,misc]
    CatBoostRanker = None  # type: ignore[assignment,misc]
    CatBoostRegressor = None  # type: ignore[assignment,misc]
    Pool = None  # type: ignore[assignment,misc]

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
from xgb_utils import build_era_ranking_groups, encode_classification_targets

_CATBOOST_CLASSIFICATION_OBJECTIVES = frozenset(
    {
        "classification",
        "logloss",
        "crossentropy",
        "multiclass",
        "multiclassova",
    }
)

_CATBOOST_RANKING_OBJECTIVES = frozenset(
    {
        "ranking",
        "ranker",
        "yetirank",
        "yetirankpairwise",
        "pairlogit",
        "pairlogitpairwise",
        "queryrmse",
        "querysoftMax".lower(),
        "lambdamart",
    }
)


def is_catboost_classification_objective(objective: str) -> bool:
    """Return True when the requested objective string selects CatBoost classification mode."""
    norm = str(objective or "regression").strip().lower()
    return norm in _CATBOOST_CLASSIFICATION_OBJECTIVES


def is_catboost_ranking_objective(objective: str) -> bool:
    """Return True when the requested objective string selects CatBoost Learning-to-Rank mode."""
    norm = str(objective or "regression").strip().lower()
    return norm in _CATBOOST_RANKING_OBJECTIVES


def resolve_catboost_loss_function(objective: str, n_classes: int) -> str:
    """Map high-level 'regression'/'classification'/'ranking' or explicit CatBoost loss to a valid loss_function."""
    norm = str(objective or "regression").strip()
    lower = norm.lower()
    if lower == "regression":
        return "RMSE"
    if lower == "classification":
        return "Logloss" if n_classes <= 2 else "MultiClass"
    if lower in ("ranking", "ranker"):
        return "YetiRank"
    return norm


class CatBoostNumeraiEstimator(BaseNumeraiEstimator):
    """Child Class — CatBoost Regressor/Classifier/Ranker inheriting `BaseNumeraiEstimator` with full parameter exposure."""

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
        # CatBoost core & sklearn API parameters
        objective: str = "regression",
        iterations: int = 300,
        learning_rate: float = 0.05,
        depth: int = 6,
        l2_leaf_reg: float = 3.0,
        random_strength: float = 1.0,
        bagging_temperature: float = 1.0,
        border_count: int = 128,
        feature_border_type: str = "GreedyLogSum",
        rsm: float = 0.25,
        subsample: float = 0.8,
        bootstrap_type: str = "Bernoulli",
        grow_policy: str = "SymmetricTree",
        min_data_in_leaf: int = 1,
        max_leaves: int = 31,
        leaf_estimation_iterations: Optional[int] = None,
        leaf_estimation_method: Optional[str] = None,
        model_shrink_rate: float = 0.0,
        thread_count: int = -1,
        task_type: str = "CPU",
        allow_writing_files: bool = False,
        catboost_verbose: int = 0,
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
        self.iterations = iterations
        self.learning_rate = learning_rate
        self.depth = depth
        self.l2_leaf_reg = l2_leaf_reg
        self.random_strength = random_strength
        self.bagging_temperature = bagging_temperature
        self.border_count = border_count
        self.feature_border_type = feature_border_type
        self.rsm = rsm
        self.subsample = subsample
        self.bootstrap_type = bootstrap_type
        self.grow_policy = grow_policy
        self.min_data_in_leaf = min_data_in_leaf
        self.max_leaves = max_leaves
        self.leaf_estimation_iterations = leaf_estimation_iterations
        self.leaf_estimation_method = leaf_estimation_method
        self.model_shrink_rate = model_shrink_rate
        self.thread_count = thread_count
        self.task_type = task_type
        self.allow_writing_files = allow_writing_files
        self.catboost_verbose = catboost_verbose

    def _build_catboost_kwargs(self, loss_function: str) -> Dict[str, Any]:
        """Assemble keyword arguments for CatBoostRegressor, CatBoostClassifier, or CatBoostRanker."""
        is_gpu = str(self.task_type).strip().upper() == "GPU"
        is_pairwise = any(tok in str(loss_function).lower() for tok in ("pair", "yeti"))
        kwargs: Dict[str, Any] = {
            "loss_function": loss_function,
            "iterations": max(1, int(self.iterations)),
            "learning_rate": max(1e-5, float(self.learning_rate)),
            "depth": int(self.depth),
            "l2_leaf_reg": max(0.0, float(self.l2_leaf_reg)),
            "random_strength": max(0.0, float(self.random_strength)),
            "border_count": int(self.border_count),
            "feature_border_type": self.feature_border_type,
            "bootstrap_type": self.bootstrap_type,
            "grow_policy": self.grow_policy,
            "min_data_in_leaf": max(1, int(self.min_data_in_leaf)),
            "thread_count": int(self.thread_count),
            "task_type": self.task_type,
            "random_seed": int(self.random_state),
            "allow_writing_files": bool(self.allow_writing_files),
            "verbose": int(self.catboost_verbose),
        }
        if (not is_gpu) or is_pairwise:
            kwargs["rsm"] = float(np.clip(float(self.rsm), 0.01, 1.0))
        if self.bootstrap_type == "Bayesian":
            kwargs["bagging_temperature"] = float(self.bagging_temperature)
        elif self.bootstrap_type in ("Bernoulli", "MVS"):
            kwargs["subsample"] = float(np.clip(float(self.subsample), 0.05, 1.0))
        if self.grow_policy == "Lossguide":
            kwargs["max_leaves"] = int(self.max_leaves)
        if self.leaf_estimation_iterations is not None:
            kwargs["leaf_estimation_iterations"] = int(self.leaf_estimation_iterations)
        if self.leaf_estimation_method is not None:
            kwargs["leaf_estimation_method"] = self.leaf_estimation_method
        if float(self.model_shrink_rate) > 0.0:
            kwargs["model_shrink_rate"] = float(self.model_shrink_rate)
        return kwargs

    def fit(
        self,
        X: Any,
        y: Any,
        sample_weight: Optional[Any] = None,
        eras: Optional[Any] = None,
    ) -> "CatBoostNumeraiEstimator":
        """Fit CatBoost model with memory/time fail-safe guards."""
        return self._fit_with_fail_safe(
            self._fit_impl,
            X,
            y,
            sample_weight=sample_weight,
            eras=eras,
            context="CatBoostNumeraiEstimator.fit",
        )

    def _fit_impl(
        self,
        X: Any,
        y: Any,
        sample_weight: Optional[Any] = None,
        eras: Optional[Any] = None,
    ) -> "CatBoostNumeraiEstimator":
        """Internal fit implementation supporting regression, classification, and per-era ranking."""
        if cb is None:
            raise ImportError("catboost is required for CatBoostNumeraiEstimator. Install with `pip install catboost`.")

        fit_start_t = (get_active_fold_start() or time.perf_counter()) if is_cv_time_guard_active() else None
        features_df, X_mat, target_values, _, sample_weights, era_values = self._prepare_fit_inputs(
            X, y, sample_weight=sample_weight, eras=eras, return_matrix=True
        )
        del features_df
        check_time_budget(fit_start_t, context="CatBoostNumeraiEstimator.fit")
        selected_cols = list(self.selected_feature_names_)

        self._is_ranking_ = is_catboost_ranking_objective(self.objective)
        self._is_classification_ = (not self._is_ranking_) and is_catboost_classification_objective(self.objective)
        needs_bias = self.bias_correction not in (None, False, "None", "none", "")
        rank_order: Optional[np.ndarray] = None

        if self._is_ranking_:
            self._class_values_ = None
            rank_order, _, sorted_qid = build_era_ranking_groups(era_values, len(target_values))
            # Reorder compact int8 matrix BEFORE upcasting to float32 to avoid a second full float32 copy
            X_arr = np.asarray(X_mat[rank_order], dtype=np.float32)
            del X_mat
            check_memory_budget(int(X_arr.nbytes), context="CatBoostNumeraiEstimator.fit")
            loss_fn = resolve_catboost_loss_function(self.objective, 0)
            cb_kwargs = self._build_catboost_kwargs(loss_fn)
            self.model_ = CatBoostRanker(**cb_kwargs)
            w_sorted = np.asarray(sample_weights, dtype=np.float64)[rank_order] if sample_weights is not None else None
            train_pool = Pool(
                data=X_arr,
                label=target_values[rank_order],
                group_id=sorted_qid,
                weight=w_sorted,
            )
            if not needs_bias:
                del X_arr
                X_arr = None
            self.model_.fit(train_pool)
            imp = np.asarray(self.model_.get_feature_importance(data=train_pool), dtype=np.float64)
            del train_pool
        elif self._is_classification_:
            X_arr = np.asarray(X_mat, dtype=np.float32)
            del X_mat
            check_memory_budget(int(X_arr.nbytes), context="CatBoostNumeraiEstimator.fit")
            y_fit, class_values = encode_classification_targets(target_values)
            self._class_values_ = class_values
            loss_fn = resolve_catboost_loss_function(self.objective, len(class_values))
            cb_kwargs = self._build_catboost_kwargs(loss_fn)
            self.model_ = CatBoostClassifier(**cb_kwargs)
            fit_kwargs: Dict[str, Any] = {}
            if sample_weights is not None:
                fit_kwargs["sample_weight"] = sample_weights
            self.model_.fit(X_arr, y_fit, **fit_kwargs)
            imp = np.asarray(self.model_.get_feature_importance(), dtype=np.float64)
        else:
            X_arr = np.asarray(X_mat, dtype=np.float32)
            del X_mat
            check_memory_budget(int(X_arr.nbytes), context="CatBoostNumeraiEstimator.fit")
            self._class_values_ = None
            loss_fn = resolve_catboost_loss_function(self.objective, 0)
            cb_kwargs = self._build_catboost_kwargs(loss_fn)
            self.model_ = CatBoostRegressor(**cb_kwargs)
            fit_kwargs = {}
            if sample_weights is not None:
                fit_kwargs["sample_weight"] = sample_weights
            self.model_.fit(X_arr, target_values, **fit_kwargs)
            imp = np.asarray(self.model_.get_feature_importance(), dtype=np.float64)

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

        if needs_bias and X_arr is not None:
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

    def _predict_raw_matrix(self, X_mat: np.ndarray) -> np.ndarray:
        """Return continuous raw predictions from CatBoostRegressor, CatBoostClassifier, or CatBoostRanker."""
        if getattr(self, "_is_classification_", False) and getattr(self, "_class_values_", None) is not None:
            probs = np.asarray(self.model_.predict_proba(X_mat), dtype=np.float64)
            class_vals = np.asarray(self._class_values_, dtype=np.float64)
            if probs.ndim == 2 and probs.shape[1] == len(class_vals):
                return probs @ class_vals
            if probs.ndim == 2 and probs.shape[1] == 2 and len(class_vals) == 2:
                return probs[:, 1] * class_vals[1] + probs[:, 0] * class_vals[0]
            return np.asarray(self.model_.predict(X_mat), dtype=np.float64).ravel()
        return np.asarray(self.model_.predict(X_mat), dtype=np.float64).ravel()

    def predict(self, X: Any) -> np.ndarray:
        """Predict Numerai target values with optional era-wise transforms and bias correction."""
        aborted = self._aborted_predict(X)
        if aborted is not None:
            return aborted
        if not hasattr(self, "model_"):
            raise ValueError("CatBoostNumeraiEstimator must be fitted before calling predict.")
        X_mat, era_values = self._prepare_predict_matrix(X, matrix_dtype=np.float32)
        raw_pred = self._predict_raw_matrix(X_mat)
        return self._apply_prediction_transform(raw_pred, era_values)


def extract_catboost_interpretability(
    fitted_models: Mapping[str, Any],
    *,
    model_name: str = "CatBoost Regressor",
    top_n: int = 20,
    feature_groups: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Extract compact CatBoost importance, feature-percentage share, and group distribution summaries."""
    if model_name not in fitted_models:
        return {}
    fitted_cb = fitted_models[model_name].named_steps["estimator"]
    cap = max(1, int(top_n))
    full_imp_df = fitted_cb.feature_importance_df_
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
        "num_trees": int(getattr(fitted_cb.model_, "tree_count_", getattr(fitted_cb, "iterations", 0))),
        "selected_features": int(len(fitted_cb.selected_feature_names_)),
        "grow_policy": fitted_cb.grow_policy,
        "objective": fitted_cb.objective,
        "top_importance_df": full_imp_df.head(cap).copy(),
        "share_summary": share_summary,
    }


def display_catboost_interpretability(
    interpretability: Mapping[str, Any],
    *,
    results_dir: Optional[Any] = None,
    timestamp: str = "",
    experiment_name: str = "",
    save_results: bool = False,
) -> None:
    """Display and plot compact CatBoost feature-importance, % share, and group distribution artifacts."""
    if not interpretability:
        return

    top_imp_df = interpretability["top_importance_df"]
    print(
        f"3D. CatBoost Fitted Summary | trees={interpretability['num_trees']} | "
        f"selected_features={interpretability['selected_features']} | "
        f"grow_policy={interpretability['grow_policy']} | objective={interpretability['objective']}"
    )
    display_compact_dataframe(top_imp_df, title="3D-i. Top 20 CatBoost Features by Feature Importance:")

    if plt is not None and len(top_imp_df):
        plot_imp_df = top_imp_df.sort_values("gain_importance", ascending=True)
        fig_imp, ax_imp = plt.subplots(figsize=(10, 6))
        ax_imp.barh(plot_imp_df["feature"], plot_imp_df["gain_importance"], color="#9333ea", alpha=0.85)
        ax_imp.set_xlabel("Feature Importance")
        ax_imp.set_title("3D-i. Top 20 CatBoost Features by Feature Importance")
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
            model_label="CatBoost",
            metric_label="Feature Importance",
            results_dir=results_dir,
            timestamp=timestamp,
            experiment_name=experiment_name,
            save_results=save_results,
        )
