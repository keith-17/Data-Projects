"""family_runner.py — Shared extractor spaces & clean family runner wrapping `baseline_utils.run_baseline`."""

from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from baseline_utils import clear_extraction_cache, run_baseline
from config import STAKING_BASIS_REALISTIC_LIVE
from quant_utils import build_compact_afml_reference_table, compute_clustered_mda
from utils import (
    build_afml_diagnostics_df,
    build_feature_importance_share_and_group_summary,
    display_compact_dataframe,
    export_winner_scorecard_json,
    plot_interpretability_share_and_groups,
    simulate_variant_pnl,
)

try:
    from skopt.space import Categorical, Integer
    SKOPT_AVAILABLE = True
except ImportError:
    Categorical = Integer = None  # type: ignore[assignment]
    SKOPT_AVAILABLE = False


SHARED_GRID_EXTRACTOR_SPACE: Dict[str, List[Any]] = {
    "estimator__extractor__correlation_method": ["spearman"],
    "estimator__extractor__abs_corr": [True],
    "estimator__extractor__top_k": [None, 80],
    "estimator__extractor__pca_n_components": [None, 16],
    "estimator__extractor__factor_n_components": [None, 8],
    "estimator__extractor__include_garch_features": [False, True],
    "estimator__extractor__include_markov_features": [False, True],
    "estimator__extractor__include_hmm_regime": [False, True],
    "estimator__extractor__include_kalman_state": [False, True],
    "estimator__extractor__sequence_top_n": [4],
    "estimator__extractor__missing_fill_value": ["era_median"],
}


def build_shared_bayesian_extractor_space() -> Dict[str, Any]:
    """Return the shared `NumeraiExtractions` Bayesian search space with Feature-Wise options."""
    if not SKOPT_AVAILABLE:
        return {}
    return {
        "estimator__extractor__correlation_method": Categorical(["pandas_mean", "spearman"]),
        "estimator__extractor__abs_corr": Categorical([True]),
        "estimator__extractor__top_k": Categorical([None, 50, 100]),
        "estimator__extractor__pca_n_components": Categorical([None, 8, 16, 32]),
        "estimator__extractor__factor_n_components": Categorical([None, 4, 8, 16]),
        "estimator__extractor__include_garch_features": Categorical([False, True]),
        "estimator__extractor__include_markov_features": Categorical([False, True]),
        "estimator__extractor__include_hmm_regime": Categorical([False, True]),
        "estimator__extractor__include_kalman_state": Categorical([False, True]),
        "estimator__extractor__sequence_top_n": Integer(2, 6),
        "estimator__extractor__missing_fill_value": Categorical(["era_median", 2.0]),
    }


def run_model_family_suite(
    active_models: Sequence[str],
    pipelines: Mapping[str, Any],
    param_spaces: Mapping[str, Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    train_eras: pd.Series,
    X_validation: pd.DataFrame,
    y_validation: pd.Series,
    validation_eras: pd.Series,
    feature_columns: List[str],
    *,
    search_mode: str = "bayes",
    score_version: str = "v1_skepta",
    eval_mode: str = "both",
    cv_object: Any = None,
    n_iter: int = 12,
    n_iter_by_model: Optional[Mapping[str, int]] = None,
    random_state: int = 42,
    verbose: int = 1,
    error_score: Any = 0.0,
    n_jobs: int = 1,
    walk_forward_step_eras: int = 52,
    walk_forward_window: str = "expanding",
    target_horizon_eras: int = 12,
    era_stride: int = 12,
) -> Tuple[Dict[str, Dict[str, Any]], pd.DataFrame, Dict[str, Any], Dict[str, Any]]:
    """Run CV, static holdout, and walk-forward evaluation for every model in `active_models`."""
    t0 = time.perf_counter()
    model_results: Dict[str, Dict[str, Any]] = {}
    cv_trial_stats: Dict[str, Any] = {}
    best_pipelines: Dict[str, Any] = {}

    for model_name in active_models:
        if model_name not in pipelines:
            raise KeyError(f"Model {model_name!r} missing from pipelines.")
        space = param_spaces.get(model_name, {})
        eff_iter = int(n_iter_by_model.get(model_name, n_iter)) if n_iter_by_model is not None else int(n_iter)
        print(f"\n=== Running {model_name} (search_mode={search_mode}, n_iter={eff_iter}) ===")
        _, entries, _, trial_stats, best_pipe = run_baseline(
            model_name,
            pipelines[model_name],
            space,
            X_train,
            y_train,
            train_eras,
            X_validation,
            y_validation,
            validation_eras,
            feature_columns,
            search_mode=search_mode,
            score_version=score_version,
            eval_mode=eval_mode,
            cv_object=cv_object,
            n_iter=eff_iter,
            random_state=random_state,
            verbose=verbose,
            error_score=error_score,
            n_jobs=n_jobs,
            walk_forward_step_eras=walk_forward_step_eras,
            walk_forward_window=walk_forward_window,
            target_horizon_eras=target_horizon_eras,
            era_stride=era_stride,
        )
        model_results.update(entries)
        cv_trial_stats[model_name] = trial_stats
        best_pipelines[model_name] = best_pipe
        clear_extraction_cache()
        gc.collect()

    summary_rows: List[Dict[str, Any]] = []
    for variant_key, entry in model_results.items():
        row = {
            k: v
            for k, v in entry.items()
            if k not in ("validation_preds", "validation_era_corrs", "fnc_era_corrs", "params")
        }
        row.setdefault("variant", str(variant_key))
        summary_rows.append(row)
    comparison_df = pd.DataFrame(summary_rows)
    sort_cols = [c for c in ("validation_dsr", "validation_lo_sharpe", "validation_sharpe", "validation_corr") if c in comparison_df.columns]
    if sort_cols:
        comparison_df = comparison_df.sort_values(sort_cols, ascending=False, kind="stable").reset_index(drop=True)
    elapsed_s = time.perf_counter() - t0
    print(f"\nCompleted {len(active_models)} model(s) in {elapsed_s:.1f}s.")
    return model_results, comparison_df, cv_trial_stats, best_pipelines


def run_family_analysis_summary(
    model_results: Mapping[str, Dict[str, Any]],
    comparison_df: pd.DataFrame,
    cv_trial_stats: Mapping[str, Any],
    *,
    results_dir: Optional[Path] = None,
    experiment_name: str = "numerai_family",
    model_tag: str = "family",
    timestamp: str = "",
    save_results: bool = False,
    best_pipelines: Optional[Mapping[str, Any]] = None,
    X_mda: Optional[pd.DataFrame] = None,
    y_mda: Optional[Any] = None,
    eras_mda: Optional[Any] = None,
    feature_columns: Optional[Sequence[str]] = None,
    compute_mda: bool = False,
    mda_target_horizon_eras: int = 12,
    mda_n_splits: int = 3,
    mda_max_clusters: int = 12,
    mda_n_repeats: int = 1,
    mda_random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, str]:
    """Build AFML diagnostics, compact scorecard, optional Clustered MDA, and optionally export winner JSON."""
    if comparison_df is None or len(comparison_df) == 0:
        return pd.DataFrame(), pd.DataFrame(), ""
    best_variant = str(comparison_df["variant"].tolist()[0])
    display_compact_dataframe(comparison_df, title="Executive Model Comparison")

    afml_df = build_afml_diagnostics_df(
        dict(model_results),
        cv_trial_stats_by_baseline=dict(cv_trial_stats),
    )
    compact_afml_df = build_compact_afml_reference_table(
        afml_df,
        best_variant_name=best_variant,
    )
    display_compact_dataframe(compact_afml_df, title="AFML Backtest Credibility Reference")

    winner_corrs = model_results[best_variant].get("validation_era_corrs")
    if winner_corrs is not None and len(winner_corrs) > 0:
        pnl_info = simulate_variant_pnl(winner_corrs, basis=STAKING_BASIS_REALISTIC_LIVE)
        print(
            f"Winner [{best_variant}] Realistic Live P&L: "
            f"£{pnl_info['end_capital']:.2f} ({pnl_info['total_return_pct']:+.2f}%), "
            f"Max DD {pnl_info['money_drawdown_pct']:.2f}%"
        )

    if save_results and results_dir is not None:
        results_dir.mkdir(parents=True, exist_ok=True)
        export_winner_scorecard_json(
            comparison_df,
            best_variant_name=best_variant,
            model_tag=str(model_tag),
            output_dir=results_dir,
            experiment_meta={
                "experiment_name": str(experiment_name),
                "timestamp": str(timestamp),
            },
        )
    if (
        compute_mda
        and best_pipelines is not None
        and X_mda is not None
        and y_mda is not None
        and eras_mda is not None
    ):
        compute_and_display_family_clustered_mda(
            best_pipelines,
            best_variant_name=best_variant,
            X=X_mda,
            y=y_mda,
            eras=eras_mda,
            feature_columns=feature_columns,
            target_horizon_eras=mda_target_horizon_eras,
            n_splits=mda_n_splits,
            max_clusters=mda_max_clusters,
            n_repeats=mda_n_repeats,
            random_state=mda_random_state,
            results_dir=results_dir,
            timestamp=timestamp,
            experiment_name=experiment_name,
            save_results=save_results,
        )
    return afml_df, compact_afml_df, best_variant


def _resolve_pipeline_for_variant(
    fitted_models: Mapping[str, Any],
    variant_name: str,
) -> Tuple[Optional[str], Optional[Any]]:
    """Resolve the matching fitted pipeline key for a comparison variant label."""
    if not fitted_models:
        return None, None
    if variant_name in fitted_models:
        return variant_name, fitted_models[variant_name]
    base_label = variant_name.split(" [", 1)[0].strip()
    if base_label in fitted_models:
        return base_label, fitted_models[base_label]
    for key, pipe in fitted_models.items():
        if str(key).lower() in variant_name.lower() or base_label.lower() in str(key).lower():
            return str(key), pipe
    first_key = next(iter(fitted_models))
    return str(first_key), fitted_models[first_key]


def compute_and_display_family_clustered_mda(
    fitted_models: Mapping[str, Any],
    *,
    best_variant_name: str,
    X: pd.DataFrame,
    y: Any,
    eras: Any,
    feature_columns: Optional[Sequence[str]] = None,
    target_horizon_eras: int = 12,
    n_splits: int = 3,
    max_clusters: int = 12,
    n_repeats: int = 1,
    random_state: int = 42,
    results_dir: Optional[Path] = None,
    timestamp: str = "",
    experiment_name: str = "",
    save_results: bool = False,
) -> pd.DataFrame:
    """Compute, display, and optionally save out-of-sample Clustered MDA for a model family winner."""
    resolved_name, pipe = _resolve_pipeline_for_variant(fitted_models, best_variant_name)
    if pipe is None:
        print(f"[Clustered MDA] No fitted pipeline found for {best_variant_name!r}.")
        return pd.DataFrame()
    mda_df = compute_clustered_mda(
        pipe,
        X,
        y,
        eras,
        feature_columns=feature_columns,
        target_horizon_eras=target_horizon_eras,
        n_splits=n_splits,
        max_clusters=max_clusters,
        n_repeats=n_repeats,
        random_state=random_state,
    )
    if not mda_df.empty:
        display_compact_dataframe(
            mda_df.head(15),
            title=f"3D-ii. Out-of-Sample Clustered MDA — {resolved_name}",
        )
        if save_results and results_dir is not None:
            out_dir = Path(results_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            mda_df.to_csv(
                out_dir / f"{timestamp}_{experiment_name}_clustered_mda.csv",
                index=False,
            )
    return mda_df


def _extract_estimator_importance_vector(est: Any, n_features: int) -> Optional[np.ndarray]:
    """Extract a 1D non-negative feature-weight vector aligned with `n_features` from any family estimator."""
    if n_features <= 0:
        return None
    raw_imp = getattr(est, "coef_", None)
    if raw_imp is None:
        raw_imp = getattr(est, "fm_coef_", None)
    linear_model = getattr(est, "linear_model_", None)
    if raw_imp is None and linear_model is not None:
        raw_imp = getattr(linear_model, "coef_", None)
        if raw_imp is None and hasattr(linear_model, "named_steps"):
            ridge_step = linear_model.named_steps.get("ridge")
            if ridge_step is not None:
                raw_imp = getattr(ridge_step, "coef_", None)
        if raw_imp is None and hasattr(linear_model, "estimator_"):
            raw_imp = getattr(linear_model.estimator_, "coef_", None)
        if raw_imp is None and hasattr(linear_model, "x_weights_"):
            raw_imp = np.linalg.norm(np.asarray(linear_model.x_weights_, dtype=np.float64), axis=1)
        if raw_imp is None and hasattr(linear_model, "theta_") and hasattr(linear_model, "var_"):
            theta = np.asarray(linear_model.theta_, dtype=np.float64)
            var_ = np.asarray(linear_model.var_, dtype=np.float64)
            if theta.ndim == 2 and theta.shape[0] >= 2 and theta.shape[1] == n_features:
                raw_imp = np.abs(theta[1] - theta[0]) / np.sqrt(np.maximum(var_[0] + var_[1], 1e-8))
    if raw_imp is None:
        return None

    arr = np.abs(np.asarray(raw_imp, dtype=np.float64))
    if arr.ndim == 2:
        if arr.shape[1] == n_features:
            arr = np.mean(arr, axis=0)
        elif arr.shape[0] == n_features:
            arr = np.mean(arr, axis=1)
        else:
            arr = arr.ravel()
    else:
        arr = arr.ravel()

    if arr.size == n_features:
        return arr
    if arr.size > n_features and (arr.size % n_features) == 0:
        return np.mean(arr.reshape(n_features, -1), axis=1)
    if arr.size == 0:
        return None
    return arr[: min(n_features, arr.size)]


def extract_family_interpretability(
    fitted_models: Mapping[str, Any],
    *,
    model_name: str,
    top_n: int = 20,
    feature_groups: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Extract feature-importance share & group distribution tables for any family estimator."""
    empty_payload: Dict[str, Any] = {
        "model_name": model_name,
        "importance_df": pd.DataFrame(),
        "share_summary": {},
        "feature_share_df": pd.DataFrame(),
        "group_share_df": pd.DataFrame(),
    }
    pipe = fitted_models.get(model_name)
    if pipe is None:
        return empty_payload
    est = pipe.named_steps.get("estimator", pipe) if hasattr(pipe, "named_steps") else pipe
    feat_names = [str(c) for c in (getattr(est, "selected_features_", []) or [])]
    imp_arr = _extract_estimator_importance_vector(est, len(feat_names))
    if imp_arr is None or len(feat_names) == 0:
        return empty_payload
    eff_len = min(len(feat_names), len(imp_arr))
    if eff_len == 0:
        return empty_payload

    importance_df = (
        pd.DataFrame({"feature": feat_names[:eff_len], "abs_weight": imp_arr[:eff_len]})
        .sort_values("abs_weight", ascending=False, kind="stable")
        .reset_index(drop=True)
    )
    share_summary = build_feature_importance_share_and_group_summary(
        importance_df,
        feature_col="feature",
        importance_col="abs_weight",
        feature_groups=feature_groups,
        top_n=max(1, int(top_n)),
    )
    return {
        "model_name": model_name,
        "importance_df": importance_df,
        "share_summary": share_summary,
        "feature_share_df": share_summary.get("top_share_df", pd.DataFrame()),
        "group_share_df": share_summary.get("group_summary_df", pd.DataFrame()),
    }


def display_family_interpretability(
    interp: Mapping[str, Any],
    *,
    results_dir: Optional[Path] = None,
    timestamp: str = "",
    experiment_name: str = "",
    save_results: bool = False,
) -> None:
    """Display compact feature-share & group-distribution tables/plots for a family model."""
    m_name = str(interp.get("model_name", "Model"))
    feat_df = interp.get("feature_share_df")
    share_summary = interp.get("share_summary")
    if feat_df is None or len(feat_df) == 0:
        print(f"[3D | {m_name}] No linear/factor importance weights available.")
        return
    display_compact_dataframe(feat_df.head(15), title=f"3D-i. Top Feature Share — {m_name}")
    if isinstance(share_summary, Mapping) and int(share_summary.get("n_total_features", 0)) > 0:
        plot_interpretability_share_and_groups(
            share_summary,
            model_label=m_name,
            metric_label="Abs Weight",
            results_dir=results_dir,
            timestamp=timestamp,
            experiment_name=experiment_name,
            save_results=save_results,
        )
