"""Random Forest, Random Survival Forest, and Extra Survival Trees estimators & diagnostics."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import BaseEstimator
from sklearn.ensemble import ExtraTreesRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline

try:
    from sksurv.ensemble import ExtraSurvivalTrees, RandomSurvivalForest
    SKSURV_AVAILABLE = True
except ImportError:
    ExtraSurvivalTrees = None
    RandomSurvivalForest = None
    SKSURV_AVAILABLE = False

try:
    from src.baseline_utils import RandomShuffleBaseline
    from src.config import (
        COMPETITION_BENCHMARKS,
        DEFAULT_RANDOM_STATE,
        DEFAULT_RF_CENSOR_BONUS_DAYS,
        DEFAULT_RF_EARLY_HORIZON_DAYS,
        DEFAULT_RF_N_ESTIMATORS,
        EVENT_COL,
        TIME_COL,
        extra_survival_trees_name,
        martingale_et_name,
        random_forest_name,
        random_shuffle_name,
        random_survival_forest_name,
        scaled_feature_prefix,
    )
    from src.utils import SurvivalPreprocessor, augment_survival_training_data, compute_lifelines_c_index
except ModuleNotFoundError:
    from baseline_utils import RandomShuffleBaseline
    from config import (
        COMPETITION_BENCHMARKS,
        DEFAULT_RANDOM_STATE,
        DEFAULT_RF_CENSOR_BONUS_DAYS,
        DEFAULT_RF_EARLY_HORIZON_DAYS,
        DEFAULT_RF_N_ESTIMATORS,
        EVENT_COL,
        TIME_COL,
        extra_survival_trees_name,
        martingale_et_name,
        random_forest_name,
        random_shuffle_name,
        random_survival_forest_name,
        scaled_feature_prefix,
    )
    from utils import SurvivalPreprocessor, augment_survival_training_data, compute_lifelines_c_index


def resolve_scaled_feature_columns(
    feature_frame: pd.DataFrame,
    feature_prefix: str = scaled_feature_prefix,
) -> List[str]:
    """Select preprocessed feature columns produced by SurvivalPreprocessor."""
    selected = [col for col in feature_frame.columns if col.startswith(feature_prefix)]
    if not selected:
        raise ValueError(f"No feature columns found with prefix '{feature_prefix}'.")
    return selected


def normalize_survival_target_frame(
    features: pd.DataFrame,
    target: pd.DataFrame | np.ndarray,
    duration_col: str = TIME_COL,
    event_col: str = EVENT_COL,
) -> pd.DataFrame:
    """Ensure survival target is a numeric 2-column DataFrame aligned to features.index."""
    target_frame = (
        target.loc[:, [duration_col, event_col]].copy()
        if isinstance(target, pd.DataFrame)
        else pd.DataFrame(target, index=features.index, columns=[duration_col, event_col])
    )
    target_frame[duration_col] = pd.to_numeric(target_frame[duration_col], errors="coerce").clip(lower=1e-3)
    target_frame[event_col] = pd.to_numeric(target_frame[event_col], errors="coerce").fillna(0).astype(int)
    return target_frame


def pack_structured_survival_target(
    target_frame: pd.DataFrame,
    duration_col: str = TIME_COL,
    event_col: str = EVENT_COL,
) -> np.ndarray:
    """Convert [duration_col, event_col] DataFrame to scikit-survival structured array."""
    event_flags = target_frame[event_col].to_numpy(dtype=bool)
    event_times = target_frame[duration_col].to_numpy(dtype=float)
    structured = np.empty(len(target_frame), dtype=[("event", bool), ("time", float)])
    structured["event"] = event_flags
    structured["time"] = event_times
    return structured


def build_rf_survival_target(
    target_frame: pd.DataFrame,
    target_mode: str,
    early_horizon_days: float,
    censor_bonus_days: float,
    duration_col: str = TIME_COL,
    event_col: str = EVENT_COL,
) -> Tuple[np.ndarray, np.ndarray]:
    """Construct training mask and target vector for standard RandomForest survival adaptation."""
    times = target_frame[duration_col].to_numpy(dtype=float)
    events = target_frame[event_col].to_numpy(dtype=int)
    if target_mode == "event_only_log_time":
        mask = events == 1
        return mask, -np.log1p(times[mask])
    if target_mode == "censor_adjusted_log_time":
        adjusted_times = np.where(events == 1, times, times + censor_bonus_days)
        return np.ones(len(times), dtype=bool), -np.log1p(adjusted_times)
    if target_mode == "early_event_prob":
        mask = (events == 1) | (times >= early_horizon_days)
        labels = ((events == 1) & (times < early_horizon_days)).astype(int)
        return mask, labels[mask]
    raise ValueError(f"Unsupported target_mode='{target_mode}'.")


def resolve_forest_n_jobs(requested_jobs: int = -1) -> int:
    """Return safe worker count for forest fitting across Windows and Linux/Kaggle."""
    if os.name == "nt":
        return 1
    return requested_jobs


class BaseForestSurvivalEstimator(BaseEstimator):
    """Parent adapter for tree-ensemble survival models (RF, RSF, ExtraSurvivalTrees)."""

    model_display_name: str = "ForestSurvival"

    def common_forest_kwargs(self) -> Dict[str, Any]:
        return {
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "min_samples_split": self.min_samples_split,
            "min_samples_leaf": self.min_samples_leaf,
            "max_features": self.max_features,
            "bootstrap": self.bootstrap,
            "random_state": self.random_state,
            "n_jobs": resolve_forest_n_jobs(),
        }

    def prepare_feature_matrix(self, frame: pd.DataFrame, fit_columns: bool = False) -> np.ndarray:
        if fit_columns:
            self.feature_cols_ = resolve_scaled_feature_columns(frame, self.feature_prefix)
        return frame.loc[:, self.feature_cols_].to_numpy(dtype=float)


class RandomForestSurvivalEstimator(BaseForestSurvivalEstimator):
    """Sklearn RandomForest adapter for censored survival risk ranking."""

    model_display_name = random_forest_name

    def __init__(
        self,
        target_mode: str = "censor_adjusted_log_time",
        early_horizon_days: float = DEFAULT_RF_EARLY_HORIZON_DAYS,
        censor_bonus_days: float = DEFAULT_RF_CENSOR_BONUS_DAYS,
        n_estimators: int = DEFAULT_RF_N_ESTIMATORS,
        max_depth: Optional[int] = 8,
        min_samples_split: int = 10,
        min_samples_leaf: int = 5,
        max_features: str | float = "sqrt",
        bootstrap: bool = True,
        augment_copies: int = 0,
        augment_noise_std: float = 0.05,
        random_state: int = DEFAULT_RANDOM_STATE,
        feature_prefix: str = scaled_feature_prefix,
        duration_col: str = TIME_COL,
        event_col: str = EVENT_COL,
    ) -> None:
        self.target_mode = target_mode
        self.early_horizon_days = early_horizon_days
        self.censor_bonus_days = censor_bonus_days
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.augment_copies = augment_copies
        self.augment_noise_std = augment_noise_std
        self.random_state = random_state
        self.feature_prefix = feature_prefix
        self.duration_col = duration_col
        self.event_col = event_col

    def fit(self, X: pd.DataFrame, y: pd.DataFrame) -> "RandomForestSurvivalEstimator":
        self.feature_cols_ = resolve_scaled_feature_columns(X, self.feature_prefix)
        target_frame = normalize_survival_target_frame(X, y, self.duration_col, self.event_col)
        train_mask, target_values = build_rf_survival_target(
            target_frame,
            target_mode=self.target_mode,
            early_horizon_days=self.early_horizon_days,
            censor_bonus_days=self.censor_bonus_days,
            duration_col=self.duration_col,
            event_col=self.event_col,
        )
        design_matrix = X.loc[train_mask, self.feature_cols_].to_numpy(dtype=float)
        design_matrix, target_values = augment_survival_training_data(
            design_matrix, target_values, n_copies=self.augment_copies, noise_std=self.augment_noise_std, random_state=self.random_state
        )
        forest_cls = RandomForestClassifier if self.target_mode == "early_event_prob" else RandomForestRegressor
        self.model_ = forest_cls(**self.common_forest_kwargs()).fit(design_matrix, target_values)
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        design_matrix = self.prepare_feature_matrix(X, fit_columns=False)
        if self.target_mode == "early_event_prob":
            probs = self.model_.predict_proba(design_matrix)
            risk_values = probs[:, 1] if probs.shape[1] > 1 else probs[:, 0]
        else:
            risk_values = self.model_.predict(design_matrix)
        return pd.Series(risk_values, index=X.index, name=self.model_display_name)


class BaseSksurvForestEstimator(BaseForestSurvivalEstimator):
    """Parent adapter for scikit-survival forest ensembles (RSF and ExtraSurvivalTrees)."""

    sksurv_forest_cls: Any = None

    def __init__(
        self,
        n_estimators: int = DEFAULT_RF_N_ESTIMATORS,
        max_depth: Optional[int] = 8,
        min_samples_split: int = 12,
        min_samples_leaf: int = 6,
        max_features: str | float = "sqrt",
        bootstrap: bool = True,
        random_state: int = DEFAULT_RANDOM_STATE,
        feature_prefix: str = scaled_feature_prefix,
        duration_col: str = TIME_COL,
        event_col: str = EVENT_COL,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.random_state = random_state
        self.feature_prefix = feature_prefix
        self.duration_col = duration_col
        self.event_col = event_col

    def fit(self, X: pd.DataFrame, y: pd.DataFrame) -> "BaseSksurvForestEstimator":
        if not SKSURV_AVAILABLE:
            raise ImportError(f"scikit-survival (sksurv) is required for {type(self).__name__}.")
        design_matrix = self.prepare_feature_matrix(X, fit_columns=True)
        target_frame = normalize_survival_target_frame(X, y, self.duration_col, self.event_col)
        structured_target = pack_structured_survival_target(target_frame, self.duration_col, self.event_col)
        self.model_ = self.sksurv_forest_cls(**self.common_forest_kwargs()).fit(design_matrix, structured_target)
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        risk_values = self.model_.predict(self.prepare_feature_matrix(X, fit_columns=False))
        return pd.Series(risk_values, index=X.index, name=self.model_display_name)


class RandomSurvivalForestEstimator(BaseSksurvForestEstimator):
    """Adapter for sksurv.ensemble.RandomSurvivalForest."""

    model_display_name = random_survival_forest_name
    sksurv_forest_cls = RandomSurvivalForest


class ExtraSurvivalTreesEstimator(BaseSksurvForestEstimator):
    """Adapter for sksurv.ensemble.ExtraSurvivalTrees (bootstrap=False by default)."""

    model_display_name = extra_survival_trees_name
    sksurv_forest_cls = ExtraSurvivalTrees

    def __init__(
        self,
        n_estimators: int = DEFAULT_RF_N_ESTIMATORS,
        max_depth: Optional[int] = 8,
        min_samples_split: int = 12,
        min_samples_leaf: int = 6,
        max_features: str | float = "sqrt",
        bootstrap: bool = False,
        random_state: int = DEFAULT_RANDOM_STATE,
        feature_prefix: str = scaled_feature_prefix,
        duration_col: str = TIME_COL,
        event_col: str = EVENT_COL,
    ) -> None:
        super().__init__(
            n_estimators, max_depth, min_samples_split, min_samples_leaf, max_features,
            bootstrap, random_state, feature_prefix, duration_col, event_col,
        )


def compute_martingale_residuals(times: np.ndarray, events: np.ndarray) -> np.ndarray:
    """Compute Nelson-Aalen null martingale residuals E - H0(T) (higher = earlier progression)."""
    time_arr = np.asarray(times, dtype=float)
    event_arr = np.asarray(events, dtype=float)
    _, inverse, counts = np.unique(time_arr, return_inverse=True, return_counts=True)
    deaths = np.bincount(inverse, weights=event_arr)
    at_risk = np.cumsum(counts[::-1])[::-1]
    cum_hazard = np.cumsum(deaths / np.maximum(at_risk, 1.0))
    return event_arr - cum_hazard[inverse]


class MartingaleForestEstimator(BaseForestSurvivalEstimator):
    """ExtraTrees or RandomForest regressor trained on Nelson-Aalen martingale residuals."""

    model_display_name = martingale_et_name

    def __init__(
        self,
        forest_kind: str = "extra_trees",
        n_estimators: int = DEFAULT_RF_N_ESTIMATORS,
        max_depth: Optional[int] = 8,
        min_samples_split: int = 10,
        min_samples_leaf: int = 15,
        max_features: str | float = 0.3,
        bootstrap: bool = False,
        augment_copies: int = 0,
        augment_noise_std: float = 0.05,
        random_state: int = DEFAULT_RANDOM_STATE,
        feature_prefix: str = scaled_feature_prefix,
        duration_col: str = TIME_COL,
        event_col: str = EVENT_COL,
    ) -> None:
        self.forest_kind = forest_kind
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.augment_copies = augment_copies
        self.augment_noise_std = augment_noise_std
        self.random_state = random_state
        self.feature_prefix = feature_prefix
        self.duration_col = duration_col
        self.event_col = event_col

    def fit(self, X: pd.DataFrame, y: pd.DataFrame) -> "MartingaleForestEstimator":
        design_matrix = self.prepare_feature_matrix(X, fit_columns=True)
        target_frame = normalize_survival_target_frame(X, y, self.duration_col, self.event_col)
        residuals = compute_martingale_residuals(
            target_frame[self.duration_col].to_numpy(dtype=float),
            target_frame[self.event_col].to_numpy(dtype=float),
        )
        design_matrix, residuals = augment_survival_training_data(
            design_matrix, residuals, n_copies=self.augment_copies, noise_std=self.augment_noise_std, random_state=self.random_state
        )
        forest_cls = ExtraTreesRegressor if self.forest_kind == "extra_trees" else RandomForestRegressor
        self.model_ = forest_cls(**self.common_forest_kwargs()).fit(design_matrix, residuals)
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        risk_values = self.model_.predict(self.prepare_feature_matrix(X, fit_columns=False))
        return pd.Series(risk_values, index=X.index, name=self.model_display_name)


def build_rf_pipelines(
    random_state: int = DEFAULT_RANDOM_STATE,
    include_sksurv_models: bool = True,
) -> Dict[str, Pipeline]:
    """Build ordered pipelines for RandomShuffle, RandomForest, Martingale ExtraTrees, RSF, and EST."""
    pipelines: Dict[str, Pipeline] = {
        random_shuffle_name: Pipeline(
            [("preprocessor", SurvivalPreprocessor()), ("model", RandomShuffleBaseline(random_state=random_state))]
        ),
        random_forest_name: Pipeline(
            [("preprocessor", SurvivalPreprocessor()), ("model", RandomForestSurvivalEstimator(random_state=random_state))]
        ),
        martingale_et_name: Pipeline(
            [("preprocessor", SurvivalPreprocessor()), ("model", MartingaleForestEstimator(random_state=random_state))]
        ),
    }
    if include_sksurv_models and SKSURV_AVAILABLE:
        pipelines[random_survival_forest_name] = Pipeline(
            [("preprocessor", SurvivalPreprocessor()), ("model", RandomSurvivalForestEstimator(random_state=random_state))]
        )
        pipelines[extra_survival_trees_name] = Pipeline(
            [("preprocessor", SurvivalPreprocessor()), ("model", ExtraSurvivalTreesEstimator(random_state=random_state))]
        )
    return pipelines


def build_competition_benchmarks_frame(
    benchmarks_map: Mapping[str, Tuple[float, str]] = COMPETITION_BENCHMARKS,
) -> pd.DataFrame:
    """Return a tidy DataFrame of external competition leaderboard benchmark scores."""
    rows = [
        {"Benchmark": name, "Val_C": float(score), "Source": source}
        for name, (score, source) in benchmarks_map.items()
    ]
    return pd.DataFrame(rows).sort_values("Val_C", ascending=False).reset_index(drop=True)


def build_comparison_scorecard(
    scorecard_frame: pd.DataFrame,
    competition_frame: pd.DataFrame,
) -> pd.DataFrame:
    """Combine trained model scorecard rows with external competition benchmarks for unified comparison."""
    bench_rows = pd.DataFrame(
        {
            "Model": competition_frame["Benchmark"],
            "Search_Mode": "competition_ref",
            "Train_C": np.nan,
            "Val_C": competition_frame["Val_C"],
            "Val_Std": np.nan,
            "Overfit_Gap": np.nan,
            "High_Comp_C": np.nan,
            "Low_Comp_C": np.nan,
            "Fit_Sec": 0.0,
        }
    )
    combined = pd.concat([scorecard_frame, bench_rows], ignore_index=True)
    return combined.sort_values("Val_C", ascending=False).reset_index(drop=True)


def plot_rf_progression_with_benchmarks(
    scorecard_frame: pd.DataFrame,
    competition_frame: pd.DataFrame,
    reference_frame: Optional[pd.DataFrame] = None,
    shuffle_model_name: str = random_shuffle_name,
    show: bool = True,
) -> plt.Figure:
    """SWD horizontal progression ladder comparing models, RandomShuffle, and competition benchmarks."""
    combined = build_comparison_scorecard(scorecard_frame, competition_frame)
    bar_colors: List[str] = []
    for _, row in combined.iterrows():
        if row["Search_Mode"] == "competition_ref":
            bar_colors.append("#E76F51")
        elif row["Model"] == shuffle_model_name:
            bar_colors.append("#D9DEE3")
        else:
            bar_colors.append("#1F5A96")

    shuffle_rows = combined.loc[combined["Model"] == shuffle_model_name, "Val_C"]
    shuffle_val = float(shuffle_rows.to_numpy()[0]) if not shuffle_rows.empty else 0.50

    figure, axis = plt.subplots(figsize=(11.8, 5.8))
    y_positions = np.arange(len(combined))
    axis.barh(y_positions, combined["Val_C"], color=bar_colors, height=0.60)
    axis.axvline(0.50, color="#666666", linestyle="--", linewidth=1.0, label="Random Chance (0.50)")

    max_x = float(combined["Val_C"].max())
    if reference_frame is not None and not reference_frame.empty:
        noisy_rows = reference_frame.loc[reference_frame["Benchmark"] == "Ref_Noisy_Oracle", "Overall_C"]
        if not noisy_rows.empty:
            noisy_val = float(noisy_rows.to_numpy()[0])
            axis.axvline(noisy_val, color="#2A9D8F", linestyle="-.", linewidth=1.3, label=f"Noisy Oracle ({noisy_val:.4f})")
            max_x = max(max_x, noisy_val)

    for idx, row in combined.iterrows():
        lift = row["Val_C"] - shuffle_val
        tag = " (comp ref)" if row["Search_Mode"] == "competition_ref" else (" (zero-skill)" if row["Model"] == shuffle_model_name else f" ({lift:+.4f} vs shuffle)")
        axis.text(row["Val_C"] + 0.003, idx, f"{row['Val_C']:.4f}{tag}", va="center", fontsize=8.8)

    axis.set_yticks(y_positions)
    axis.set_yticklabels(combined["Model"])
    axis.invert_yaxis()
    axis.set_xlim(0.45, min(1.02, max(0.76, max_x + 0.08)))
    axis.set_xlabel("Harrell's C-Index (OOF CV for local models; Public LB for competition refs)")
    axis.set_title("Random Forest & Survival Forests vs. RandomShuffle & Competition Benchmarks")
    sns.despine(ax=axis, top=True, right=True)
    axis.legend(loc="lower right", frameon=False)
    plt.tight_layout()
    if show:
        plt.show()
    return figure


def compute_survival_permutation_importance(
    pipeline: Pipeline,
    master_frame: pd.DataFrame,
    y_survival: pd.DataFrame,
    n_repeats: int = 5,
    random_state: int = DEFAULT_RANDOM_STATE,
    feature_prefix: str = scaled_feature_prefix,
) -> pd.Series:
    """Compute C-index permutation importance for a fitted survival forest pipeline."""
    preprocessor = pipeline.named_steps["preprocessor"]
    estimator = pipeline.named_steps["model"]
    transformed = preprocessor.transform(master_frame)
    feature_cols = list(estimator.feature_cols_)
    result = permutation_importance(
        estimator,
        transformed.loc[:, feature_cols],
        y_survival,
        scoring=compute_lifelines_c_index_scorer,
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=1,
    )
    clean_names = [col.replace(feature_prefix, "") for col in feature_cols]
    return pd.Series(result.importances_mean, index=clean_names).sort_values(ascending=False)


def compute_lifelines_c_index_scorer(
    estimator: BaseEstimator,
    features: pd.DataFrame,
    y_survival: pd.DataFrame,
) -> float:
    """Top-level sklearn scorer wrapper for permutation importance."""
    return compute_lifelines_c_index(y_survival, estimator.predict(features))


def plot_tree_importance_and_diversity(
    best_pipeline: Pipeline,
    master_frame: pd.DataFrame,
    y_survival: pd.DataFrame,
    model_oof_map: Mapping[str, np.ndarray],
    best_model_name: str,
    top_n_features: int = 15,
    n_repeats: int = 5,
    random_state: int = DEFAULT_RANDOM_STATE,
    show: bool = True,
) -> plt.Figure:
    """Plot top permutation feature importances and OOF Spearman rank correlation across models."""
    importances = compute_survival_permutation_importance(
        best_pipeline, master_frame, y_survival, n_repeats=n_repeats, random_state=random_state
    ).head(top_n_features).sort_values(ascending=True)

    figure, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))
    y_pos = np.arange(len(importances))
    bar_colors = ["#1F5A96" if val >= 0 else "#C44E52" for val in importances.to_numpy()]
    axes[0].barh(y_pos, importances.to_numpy(), color=bar_colors, alpha=0.90)
    axes[0].axvline(0.0, color="black", linestyle="--", linewidth=1.0)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(list(importances.index), fontsize=8.5)
    axes[0].set_xlabel("Mean C-Index Drop on Permutation")
    axes[0].set_title(f"{best_model_name}: Top {len(importances)} Features (Permutation)")
    sns.despine(ax=axes[0], top=True, right=True)

    corr_frame = pd.DataFrame(model_oof_map).corr(method="spearman")
    sns.heatmap(corr_frame, annot=True, fmt=".2f", cmap="Blues", vmin=-0.2, vmax=1.0, square=True, ax=axes[1])
    axes[1].set_title("OOF Risk Rank Correlation (Model Diversity Check)")
    plt.tight_layout()
    if show:
        plt.show()
    return figure


def plot_cv_search_timing_diagnostics(
    experiment_results: Mapping[str, Dict[str, Any]],
    model_names: Sequence[str],
    show: bool = True,
) -> plt.Figure:
    """Numerai 5B-style plot: CV candidate C-index vs. fit time across Bayes iterations."""
    figure, axes = plt.subplots(1, 2, figsize=(14.0, 4.6))
    palette = ["#1F5A96", "#2A9D8F", "#E76F51", "#8E44AD"]
    for idx, model_name in enumerate(model_names):
        if model_name not in experiment_results or "cv_results_full" not in experiment_results[model_name]:
            continue
        cv_df = experiment_results[model_name]["cv_results_full"]
        color = palette[idx % len(palette)]
        iterations = np.arange(1, len(cv_df) + 1)
        scores = pd.to_numeric(cv_df["mean_test_score"], errors="coerce")
        fit_times = pd.to_numeric(cv_df["mean_fit_time"], errors="coerce")
        axes[0].plot(iterations, scores.cummax(), marker="o", markersize=3, linewidth=1.8, color=color, label=model_name)
        axes[1].scatter(fit_times, scores, s=36, alpha=0.75, color=color, label=model_name)

    axes[0].set_xlabel("Bayesian Optimization Iteration")
    axes[0].set_ylabel("Best Cumulative CV Harrell's C-Index")
    axes[0].set_title("BayesSearchCV Convergence Curve")
    axes[0].legend(loc="lower right", frameon=False, fontsize=8.5)
    sns.despine(ax=axes[0], top=True, right=True)

    axes[1].set_xlabel("Mean Fold Fit Time (seconds)")
    axes[1].set_ylabel("Candidate CV Harrell's C-Index")
    axes[1].set_title("Candidate Quality vs. Fit Time")
    axes[1].legend(loc="lower right", frameon=False, fontsize=8.5)
    sns.despine(ax=axes[1], top=True, right=True)
    plt.tight_layout()
    if show:
        plt.show()
    return figure
