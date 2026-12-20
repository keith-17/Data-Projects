"""family_runner.py — Shared extractor spaces & clean family runner wrapping `baseline_utils.run_baseline`."""

from __future__ import annotations

import gc
import os
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from functools import partial
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.base import clone

from baseline_utils import clear_extraction_cache, run_baseline
from config import STAKING_BASIS_REALISTIC_LIVE
from quant_utils import build_compact_afml_reference_table, compute_clustered_mda
from utils import (
    _get_available_ram_gb,
    aggregate_chunked_fnc_series,
    build_afml_diagnostics_df,
    build_feature_importance_share_and_group_summary,
    display_compact_dataframe,
    estimate_chunk_memory_floor_gb,
    evaluate_numerai_predictions,
    export_winner_scorecard_json,
    iter_prefetched_chunks,
    limit_inner_parallelism,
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


def _compute_max_lookback_across_models(
    params_dicts: Sequence[Mapping[str, Any]],
    *,
    min_lookback: int = 16,
) -> int:
    """Return the largest rolling/lag lookback window across all provided parameter dicts."""
    lookback = int(min_lookback)
    for p_dict in params_dicts:
        if not isinstance(p_dict, Mapping):
            continue
        for key in (
            "extractor__rolling_era_windows",
            "extractor__ticker_windows",
            "extractor__era_lag_scales",
            "extractor__ticker_lag_steps",
        ):
            val = p_dict.get(key)
            if isinstance(val, (list, tuple)) and val:
                lookback = max(lookback, max(int(x) for x in val))
    return lookback


def _score_single_model_on_val_chunk(
    model_name: str,
    *,
    default_models: Mapping[str, Any],
    tuned_models: Mapping[str, Any],
    X_all: pd.DataFrame,
    X_keep: pd.DataFrame,
    y_keep: pd.Series,
    e_keep: pd.Series,
    keep_mask: np.ndarray,
    feature_columns: List[str],
) -> Tuple[str, np.ndarray, np.ndarray, float, float, Any, Any]:
    """Predict and compute chunk feature-exposure/FNC for one model's default and tuned pipelines."""
    def_p = np.asarray(default_models[model_name].predict(X_all), dtype=np.float64)[keep_mask]
    tun_p = np.asarray(tuned_models[model_name].predict(X_all), dtype=np.float64)[keep_mask]
    def_eval = evaluate_numerai_predictions(
        y_keep,
        def_p,
        eras=e_keep,
        features_df=X_keep,
        feature_columns=feature_columns,
        compute_fnc=True,
        verbose=False,
    )
    tun_eval = evaluate_numerai_predictions(
        y_keep,
        tun_p,
        eras=e_keep,
        features_df=X_keep,
        feature_columns=feature_columns,
        compute_fnc=True,
        verbose=False,
    )
    return (
        model_name,
        def_p,
        tun_p,
        float(def_eval["feature_exposure"]),
        float(tun_eval["feature_exposure"]),
        def_eval["fnc_era_corrs"],
        tun_eval["fnc_era_corrs"],
    )


def run_shared_chunked_static_validation(
    active_models: Sequence[str],
    default_models: Mapping[str, Any],
    tuned_models: Mapping[str, Any],
    default_params_by_model: Mapping[str, Mapping[str, Any]],
    tuned_params_by_model: Mapping[str, Mapping[str, Any]],
    *,
    all_val_eras: Sequence[int],
    val_era_chunks: Sequence[Sequence[int]],
    val_loader_fn: Callable[[Sequence[int]], pd.DataFrame],
    val_input_columns: Sequence[str],
    feature_columns: List[str],
    era_col: str = "era",
    target_col: str = "target",
    n_jobs: int = -1,
) -> Dict[str, Any]:
    """Read each validation chunk once and score all active models in parallel across chunks."""
    all_param_dicts: List[Mapping[str, Any]] = []
    for name in active_models:
        all_param_dicts.append(default_params_by_model.get(name, {}))
        all_param_dicts.append(tuned_params_by_model.get(name, {}))
    lookback_eras = _compute_max_lookback_across_models(all_param_dicts, min_lookback=16)

    chunk_specs = [
        ([e for e in all_val_eras if (chunk[0] - lookback_eras) <= e < chunk[0]] + list(chunk))
        for chunk in val_era_chunks
    ]

    avail_cpus = os.cpu_count() or 1
    req_workers = avail_cpus if int(n_jobs) < 0 else max(1, int(n_jobs))
    chunk_workers = min(4, req_workers, max(1, len(active_models)))
    inner_threads = max(1, avail_cpus // chunk_workers) if chunk_workers > 1 else avail_cpus

    y_val_parts: List[pd.Series] = []
    era_val_parts: List[pd.Series] = []
    meta_val_parts: List[pd.DataFrame] = []
    chunk_weights: List[int] = []

    def_pred_parts: Dict[str, List[np.ndarray]] = {m: [] for m in active_models}
    tun_pred_parts: Dict[str, List[np.ndarray]] = {m: [] for m in active_models}
    def_fexp_vals: Dict[str, List[float]] = {m: [] for m in active_models}
    tun_fexp_vals: Dict[str, List[float]] = {m: [] for m in active_models}
    def_fnc_parts: Dict[str, List[Any]] = {m: [] for m in active_models}
    tun_fnc_parts: Dict[str, List[Any]] = {m: [] for m in active_models}

    t0 = time.perf_counter()
    print(
        f"\n=== Shared chunked static validation for {len(active_models)} models "
        f"({len(val_era_chunks)} chunks, lookback={lookback_eras} eras, workers={chunk_workers}) ==="
    )
    for c_idx, (c_eras, chunk_df) in enumerate(
        zip(val_era_chunks, iter_prefetched_chunks(val_loader_fn, chunk_specs, maxsize=1), strict=True),
        1,
    ):
        c_t0 = time.perf_counter()
        use_cols = [c for c in val_input_columns if c in chunk_df.columns]
        X_all = chunk_df[use_cols].reset_index(drop=True)
        e_all = chunk_df[era_col].astype(np.int32).reset_index(drop=True)
        keep_mask = e_all.isin(c_eras).to_numpy()
        X_keep = X_all.loc[keep_mask].reset_index(drop=True)
        y_keep = chunk_df.loc[keep_mask, target_col].astype(np.float32).reset_index(drop=True)
        e_keep = e_all.loc[keep_mask].reset_index(drop=True)
        meta_cols = [c for c in ("id", "numerai_ticker", "date", era_col) if c in chunk_df.columns]
        meta_keep = chunk_df.loc[keep_mask, meta_cols].reset_index(drop=True).copy()

        score_fn = partial(
            _score_single_model_on_val_chunk,
            default_models=default_models,
            tuned_models=tuned_models,
            X_all=X_all,
            X_keep=X_keep,
            y_keep=y_keep,
            e_keep=e_keep,
            keep_mask=keep_mask,
            feature_columns=feature_columns,
        )
        with limit_inner_parallelism(inner_threads):
            if chunk_workers > 1:
                with ThreadPoolExecutor(max_workers=chunk_workers) as pool:
                    chunk_results = list(pool.map(score_fn, active_models))
            else:
                chunk_results = [score_fn(m) for m in active_models]

        for m_name, def_p, tun_p, def_fexp, tun_fexp, def_fnc, tun_fnc in chunk_results:
            def_pred_parts[m_name].append(def_p)
            tun_pred_parts[m_name].append(tun_p)
            def_fexp_vals[m_name].append(def_fexp)
            tun_fexp_vals[m_name].append(tun_fexp)
            def_fnc_parts[m_name].append(def_fnc)
            tun_fnc_parts[m_name].append(tun_fnc)

        y_val_parts.append(y_keep)
        era_val_parts.append(e_keep)
        meta_val_parts.append(meta_keep)
        chunk_weights.append(len(c_eras))
        del chunk_df, X_all, X_keep, e_all, chunk_results
        gc.collect()

        ram_now = _get_available_ram_gb()
        ram_tag = f" | avail_ram={ram_now:.1f}GB" if ram_now is not None else ""
        print(
            f"  [StaticChunk {c_idx}/{len(val_era_chunks)} | eras={c_eras[0]}..{c_eras[-1]} | "
            f"chunk={time.perf_counter() - c_t0:.1f}s | total={time.perf_counter() - t0:.1f}s{ram_tag}]"
        )

    y_validation = pd.concat(y_val_parts, axis=0, ignore_index=True)
    validation_eras = pd.concat(era_val_parts, axis=0, ignore_index=True)
    val_diag_meta = pd.concat(meta_val_parts, axis=0, ignore_index=True)

    per_model: Dict[str, Dict[str, Any]] = {}
    for m_name in active_models:
        def_fnc_mean, def_fnc_sharpe, def_fnc_series = aggregate_chunked_fnc_series(def_fnc_parts[m_name])
        tun_fnc_mean, tun_fnc_sharpe, tun_fnc_series = aggregate_chunked_fnc_series(tun_fnc_parts[m_name])
        per_model[m_name] = {
            "val_preds": np.concatenate(def_pred_parts[m_name]),
            "tuned_val_preds": np.concatenate(tun_pred_parts[m_name]),
            "def_feature_exposure": round(float(np.average(def_fexp_vals[m_name], weights=chunk_weights)), 4),
            "tun_feature_exposure": round(float(np.average(tun_fexp_vals[m_name], weights=chunk_weights)), 4),
            "def_fnc_mean": def_fnc_mean,
            "def_fnc_sharpe": def_fnc_sharpe,
            "def_fnc_series": def_fnc_series,
            "tun_fnc_mean": tun_fnc_mean,
            "tun_fnc_sharpe": tun_fnc_sharpe,
            "tun_fnc_series": tun_fnc_series,
        }

    return {
        "y_validation": y_validation,
        "validation_eras": validation_eras,
        "val_diag_meta": val_diag_meta,
        "per_model": per_model,
    }


def _fit_and_predict_single_model_wf_step(
    model_name: str,
    *,
    tuned_pipelines: Mapping[str, Any],
    X_fit: pd.DataFrame,
    y_fit: pd.Series,
    X_pred_in: pd.DataFrame,
    gap_len: int,
    stride: int,
    inner_threads: Optional[int],
) -> Tuple[str, np.ndarray]:
    """Fit one cloned pipeline on a shared walk-forward step and predict its target chunk."""
    step_model = clone(tuned_pipelines[model_name])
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
    preds_full = np.asarray(step_model.predict(X_pred_in), dtype=np.float64).ravel()
    out_preds = preds_full[gap_len:] if gap_len > 0 else preds_full
    del step_model, preds_full
    return model_name, out_preds


def run_shared_step_walk_forward(
    active_models: Sequence[str],
    tuned_pipelines: Mapping[str, Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    train_eras: pd.Series,
    validation_eras: pd.Series,
    *,
    val_loader_fn: Callable[[Sequence[int]], pd.DataFrame],
    step_eras: int = 52,
    window_mode: str = "expanding",
    target_horizon_eras: int = 12,
    era_stride: int = 12,
    settlement_buffer_eras: int = 0,
    balance_era_density: bool = True,
    random_state: int = 42,
    n_jobs: int = -1,
    era_col: str = "era",
) -> Dict[str, np.ndarray]:
    """Run chronological walk-forward across all active models by loading each step's validation eras once."""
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
    median_train_era_rows = (
        int(np.median(np.unique(train_era_arr, return_counts=True)[1])) if len(train_era_arr) > 0 else 0
    )

    y_train_s = pd.Series(np.asarray(y_train, dtype=np.float32).ravel(), index=X_train.index)
    target_name = getattr(y_train, "name", None) or "target"
    default_fill = float(np.mean(y_train_s)) if len(y_train_s) else 0.5
    n_val_total = len(val_era_arr)

    wf_preds_by_model: Dict[str, np.ndarray] = {
        m: np.full(n_val_total, default_fill, dtype=np.float64) for m in active_models
    }

    _bu_mod = sys.modules.get("baseline_utils")
    _lgb_mod = sys.modules.get("lgbm_utils")
    _prev_ext_suspended = bool(getattr(_bu_mod, "_EXTRACTION_CACHE_SUSPENDED", False)) if _bu_mod is not None else False
    _prev_lgb_suspended = bool(getattr(_lgb_mod, "_LGB_DATASET_CACHE_SUSPENDED", False)) if _lgb_mod is not None else False
    if _bu_mod is not None and hasattr(_bu_mod, "set_extraction_cache_suspended"):
        _bu_mod.set_extraction_cache_suspended(True)
    if _lgb_mod is not None and hasattr(_lgb_mod, "set_lgb_dataset_cache_suspended"):
        _lgb_mod.set_lgb_dataset_cache_suspended(True)

    avail_cpus = os.cpu_count() or 1
    req_workers = avail_cpus if int(n_jobs) < 0 else max(1, int(n_jobs))
    max_model_workers = min(4, req_workers, max(1, len(active_models)))
    start_indices = list(range(0, len(unique_val_eras), step))
    wf_t0 = time.perf_counter()

    print(
        f"\n=== Shared step-outer walk-forward for {len(active_models)} models "
        f"({len(start_indices)} steps, step_eras={step}, stride={stride}, max_workers={max_model_workers}) ==="
    )
    try:
        for s_idx, start_idx in enumerate(start_indices, 1):
            step_t0 = time.perf_counter()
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
                continue

            gap_eras = unique_val_eras[(unique_val_eras > settled_cutoff_era) & (unique_val_eras < forecast_origin_era)]
            needed_eras = sorted({int(e) for e in np.concatenate([settled_val_eras, gap_eras, chunk_eras])})
            sub_val_df = val_loader_fn(needed_eras)
            sub_eras = pd.to_numeric(sub_val_df[era_col], errors="coerce").to_numpy(dtype=np.int32)
            sub_y = pd.Series(
                pd.to_numeric(sub_val_df[target_name], errors="coerce").to_numpy(dtype=np.float32),
                index=sub_val_df.index,
            )
            X_val_src = sub_val_df[[c for c in X_train.columns if c in sub_val_df.columns]]

            val_fit_mask = np.isin(sub_eras, settled_val_eras) if has_val_settled else np.zeros(len(sub_eras), dtype=bool)
            if balance_era_density and has_train and has_val_settled and median_train_era_rows > 0:
                val_fit_indices = np.flatnonzero(val_fit_mask)
                _, vf_counts = np.unique(sub_eras[val_fit_indices], return_counts=True)
                if len(vf_counts) > 0 and float(np.median(vf_counts)) > 1.5 * float(median_train_era_rows):
                    balanced_mask = np.zeros(len(sub_eras), dtype=bool)
                    for e_id in settled_val_eras:
                        e_pos = np.flatnonzero(sub_eras == e_id)
                        if len(e_pos) > median_train_era_rows:
                            pick = rng.choice(e_pos, size=median_train_era_rows, replace=False)
                            balanced_mask[pick] = True
                        else:
                            balanced_mask[e_pos] = True
                    val_fit_mask = balanced_mask

            if has_train and not has_val_settled:
                X_fit = X_train if bool(np.all(train_mask)) else X_train.loc[train_mask]
                y_fit = y_train_s if bool(np.all(train_mask)) else y_train_s.loc[train_mask]
            elif not has_train and has_val_settled:
                X_fit, y_fit = X_val_src.loc[val_fit_mask], sub_y.loc[val_fit_mask]
            else:
                X_tr_part = X_train if bool(np.all(train_mask)) else X_train.loc[train_mask]
                y_tr_part = y_train_s if bool(np.all(train_mask)) else y_train_s.loc[train_mask]
                X_fit = pd.concat([X_tr_part, X_val_src.loc[val_fit_mask]], axis=0, ignore_index=True)
                y_fit = pd.concat(
                    [y_tr_part.reset_index(drop=True), sub_y.loc[val_fit_mask].reset_index(drop=True)],
                    axis=0,
                    ignore_index=True,
                )
                del X_tr_part, y_tr_part

            if isinstance(X_fit, pd.DataFrame) and era_col in X_fit.columns and len(X_fit) > 0:
                max_fit_era = int(pd.to_numeric(X_fit[era_col], errors="coerce").max())
                if max_fit_era > settled_cutoff_era:
                    raise ValueError(
                        f"Walk-forward leakage detected: max fit era ({max_fit_era}) > settled_cutoff_era ({settled_cutoff_era})."
                    )

            src_chunk_mask = np.isin(sub_eras, chunk_eras)
            gap_mask = (sub_eras > settled_cutoff_era) & (sub_eras < forecast_origin_era)
            if bool(np.any(gap_mask)):
                non_target_cols = [c for c in X_val_src.columns if not str(c).startswith("target")]
                X_gap = X_val_src.loc[gap_mask, non_target_cols]
                X_chunk = X_val_src.loc[src_chunk_mask, non_target_cols]
                X_pred_in = pd.concat([X_gap, X_chunk], axis=0, ignore_index=True)
                gap_len = len(X_gap)
                del X_gap, X_chunk
            else:
                X_pred_in = X_val_src.loc[src_chunk_mask]
                gap_len = 0

            n_feat_step = max(1, X_fit.shape[1] if hasattr(X_fit, "shape") and len(X_fit.shape) > 1 else 1)
            per_worker_gb = max(
                1.0,
                float(
                    estimate_chunk_memory_floor_gb(
                        n_rows=max(1, len(X_fit)),
                        n_features=n_feat_step,
                        input_dtype_bytes=1,
                        work_dtype_bytes=4,
                        copy_multiplier=2.0,
                        overhead_gb=1.5,
                    )["projected_peak_gb"]
                ),
            )
            avail_gb = _get_available_ram_gb()
            if avail_gb is not None and avail_gb > 0.0:
                step_workers = min(max_model_workers, max(1, int((avail_gb * 0.65) // per_worker_gb)))
            else:
                step_workers = max_model_workers
            inner_threads = max(1, avail_cpus // step_workers) if step_workers > 1 else avail_cpus

            step_fit_fn = partial(
                _fit_and_predict_single_model_wf_step,
                tuned_pipelines=tuned_pipelines,
                X_fit=X_fit,
                y_fit=y_fit,
                X_pred_in=X_pred_in,
                gap_len=gap_len,
                stride=stride,
                inner_threads=inner_threads,
            )

            with limit_inner_parallelism(inner_threads):
                if step_workers > 1:
                    pending = list(active_models)
                    in_flight: set = set()
                    with ThreadPoolExecutor(max_workers=step_workers) as pool:
                        while pending or in_flight:
                            ram_check = _get_available_ram_gb()
                            if ram_check is not None:
                                allowed = (
                                    1
                                    if ram_check < max(3.5, per_worker_gb * 1.10)
                                    else min(step_workers, max(1, int((ram_check * 0.65) // per_worker_gb) + len(in_flight)))
                                )
                            else:
                                allowed = step_workers
                            while pending and len(in_flight) < allowed:
                                in_flight.add(pool.submit(step_fit_fn, pending.pop(0)))
                            if in_flight:
                                done, in_flight = wait(in_flight, return_when=FIRST_COMPLETED)
                                for fut in done:
                                    m_name, out_preds = fut.result()
                                    wf_preds_by_model[m_name][val_chunk_mask] = out_preds
                else:
                    for m_name in active_models:
                        _, out_preds = step_fit_fn(m_name)
                        wf_preds_by_model[m_name][val_chunk_mask] = out_preds
                        gc.collect()

            del X_fit, y_fit, X_pred_in, sub_val_df, sub_y, X_val_src
            gc.collect()
            ram_now = _get_available_ram_gb()
            ram_tag = f" | avail_ram={ram_now:.1f}GB" if ram_now is not None else ""
            print(
                f"  [SharedWF Step {s_idx}/{len(start_indices)} | eras={chunk_eras[0]}..{chunk_eras[-1]} | "
                f"step={time.perf_counter() - step_t0:.1f}s | total={time.perf_counter() - wf_t0:.1f}s | "
                f"workers={step_workers}{ram_tag}]"
            )
    finally:
        if _bu_mod is not None and hasattr(_bu_mod, "set_extraction_cache_suspended"):
            _bu_mod.set_extraction_cache_suspended(_prev_ext_suspended)
        if _lgb_mod is not None and hasattr(_lgb_mod, "set_lgb_dataset_cache_suspended"):
            _lgb_mod.set_lgb_dataset_cache_suspended(_prev_lgb_suspended)
        gc.collect()

    return wf_preds_by_model
