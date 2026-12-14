"""family_runner.py — Shared extractor spaces & clean family runner wrapping `baseline_utils.run_baseline`."""

from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import pandas as pd

from baseline_utils import clear_extraction_cache, run_baseline
from config import STAKING_BASIS_REALISTIC_LIVE
from quant_utils import (
    build_compact_afml_reference_table,
    compute_deflated_sharpe_ratio,
    compute_pbo_cscv,
)
from utils import (
    build_afml_diagnostics_df,
    build_quick_results_df,
    display_compact_dataframe,
    export_winner_scorecard_json,
    simulate_variant_pnl,
)

try:
    from skopt.space import Categorical, Integer
    SKOPT_AVAILABLE = True
except ImportError:
    Categorical = Integer = None  # type: ignore[assignment]
    SKOPT_AVAILABLE = False


SHARED_GRID_EXTRACTOR_SPACE: Dict[str, List[Any]] = {
    "estimator__extractor__correlation_method": ["pandas_mean"],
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

    comparison_df = build_quick_results_df(model_results)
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
    timestamp: str = "",
    save_results: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame, str]:
    """Build AFML diagnostics, compact scorecard, and optionally export winner JSON."""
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
            results_dir / f"{timestamp}_{experiment_name}_winner_scorecard.json",
            best_variant_name=best_variant,
            comparison_df=comparison_df,
            model_results=dict(model_results),
        )
    return afml_df, compact_afml_df, best_variant
