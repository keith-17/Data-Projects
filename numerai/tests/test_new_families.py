"""Unit & end-to-end integration tests for Feature-Wise regime extractors, Family 1 / 4A / 4B estimators, family_runner, and the 3 family notebooks."""

from __future__ import annotations

import functools
import gc
import json
import os
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from skopt.space import Categorical, Integer, Real

from _fixtures import NOTEBOOKS_DIR, make_synthetic_numerai_panel
import baseline_utils
import data_utils
import econometric_ts_utils
import family_runner
import linear_models_utils
import quant_utils
import state_sequencing_utils
import utils
import visual_utils

ERA_COL = "era"
TARGET_COL = "target"
TICKER_COL = "numerai_ticker"


def _noop_show(*args: Any, **kwargs: Any) -> None:
    """Suppress interactive figure display during headless notebook smoke tests."""
    return None


def _noop_display(*args: Any, **kwargs: Any) -> None:
    """Suppress rich IPython display output during headless notebook smoke tests."""
    return None


def _offline_live_round_config(*, allow_network: bool = True) -> dict[str, Any]:
    """Deterministic offline stub for `fetch_live_numerai_round_config`."""
    return utils.fetch_live_numerai_round_config(allow_network=False)


def _offline_live_leaderboard_snapshot(*, allow_network: bool = True) -> dict[str, Any]:
    """Deterministic offline stub for `fetch_live_numerai_leaderboard_snapshot`."""
    return utils.fetch_live_numerai_leaderboard_snapshot(allow_network=False)


def _offline_discover_v6_contrib(**kwargs: Any) -> dict[str, Any]:
    """Deterministic offline wrapper calling real `discover_and_fetch_v6_meta_or_benchmark` with `auto_download=False`."""
    safe_kwargs = dict(kwargs)
    safe_kwargs["auto_download"] = False
    safe_kwargs["verbose"] = False
    return data_utils.discover_and_fetch_v6_meta_or_benchmark(**safe_kwargs)


def _offline_cached_data_loader(
    *,
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame,
    feat_cols: list[str],
    split: str = "both",
    **kwargs: Any,
) -> tuple[Any, Any, list[str], dict[str, Any]]:
    """Deterministic offline replacement for `load_unity_numerai_data_cached`."""
    half = max(2, len(feat_cols) // 2)
    meta = {
        "val_min_era": int(va_df[ERA_COL].min()),
        "val_eras": sorted(va_df[ERA_COL].astype(int).unique().tolist()),
        "targets": [TARGET_COL],
        "feature_sets": {
            "small": feat_cols[:half],
            "all": list(feat_cols),
            "intelligence": feat_cols[:half],
            "dexterity": feat_cols[half:],
        },
    }
    if split == "train":
        return tr_df.copy(), None, list(feat_cols), meta
    if split == "validation":
        return None, va_df.copy(), list(feat_cols), meta
    return tr_df.copy(), va_df.copy(), list(feat_cols), meta


def _offline_val_subset_loader(
    eras_subset: list[int],
    *,
    va_df: pd.DataFrame,
    **kwargs: Any,
) -> pd.DataFrame:
    """Deterministic offline replacement for `load_unity_validation_subset`."""
    return va_df.loc[va_df[ERA_COL].isin(eras_subset)].reset_index(drop=True)


def _build_family_notebook_smoke_namespace(
    *,
    tmp_dir: Path,
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame,
    feat_cols: list[str],
    model_tag: str,
    active_models: list[str],
) -> dict[str, Any]:
    """Assemble an offline execution namespace matching Cell 1 + Cell 4 of the 3 family notebooks."""
    setup_cfg = utils.build_experiment_setup(
        target_col=TARGET_COL,
        feature_set="all",
        era_stride=1,
        model_tag=model_tag,
        search_mode="grid",
        score_version="v1_skepta",
        eval_mode="both",
        walk_forward_step_eras=2,
        cv_strategy="timeseries",
        n_splits=1,
        cv_split=0.75,
        downsample_mode="uniform",
        downsample_frac=1.0,
        val_downsample_mode="uniform",
        val_downsample_frac=1.0,
        n_jobs=1,
        lgbm_n_jobs=1,
        save_results=True,
        save_plots=False,
        memory_guard_enabled=False,
        time_guard_enabled=False,
        error_score=0.0,
        error_bin_mode="pct",
        workspace_root=tmp_dir,
        use_wandb=False,
    )
    ns: dict[str, Any] = {
        "gc": gc,
        "os": os,
        "json": json,
        "time": time,
        "functools": functools,
        "Path": Path,
        "ThreadPoolExecutor": ThreadPoolExecutor,
        "np": np,
        "pd": pd,
        "plt": plt,
        "sns": None,
        "display": _noop_display,
        "clone": clone,
        "GridSearchCV": GridSearchCV,
        "BayesSearchCV": None,
        "Categorical": Categorical,
        "Integer": Integer,
        "Real": Real,
        "SKOPT_AVAILABLE": True,
        "wandb": None,
        "workspace_root": tmp_dir,
        "experiment_type": "hyperparam_search",
        "ACTIVE_MODELS": list(active_models),
        "MODEL_N_ITER_BY_MODEL": {m: 2 for m in active_models},
        "load_unity_numerai_data_cached": functools.partial(
            _offline_cached_data_loader,
            tr_df=tr_df,
            va_df=va_df,
            feat_cols=feat_cols,
        ),
        "load_unity_validation_subset": functools.partial(
            _offline_val_subset_loader,
            va_df=va_df,
        ),
        "discover_and_fetch_v6_meta_or_benchmark": _offline_discover_v6_contrib,
        "fetch_live_numerai_round_config": _offline_live_round_config,
        "fetch_live_numerai_leaderboard_snapshot": _offline_live_leaderboard_snapshot,
        "build_linear_pipelines": linear_models_utils.build_linear_pipelines,
        "build_econometric_pipelines": econometric_ts_utils.build_econometric_pipelines,
        "build_state_sequencing_pipelines": state_sequencing_utils.build_state_sequencing_pipelines,
        "extract_family_interpretability": family_runner.extract_family_interpretability,
        "display_family_interpretability": family_runner.display_family_interpretability,
    }
    for mod in (quant_utils, visual_utils, utils, baseline_utils):
        for attr in dir(mod):
            if not attr.startswith("_") and attr not in ns:
                ns[attr] = getattr(mod, attr)
    ns.update(setup_cfg)
    # Keep target_horizon_eras small for synthetic 10-era smoke data
    ns["target_horizon_eras"] = 1
    ns["embargo_eras"] = 1
    ns["era_stride"] = 1
    ns["walk_forward_step_eras"] = 2
    ns["auto_download"] = False
    return ns


def _should_skip_smoke_cell(src: str) -> bool:
    """Return True only for cells that run external pip/download/W&B or synthetic Setup override."""
    if "build_experiment_setup(" in src:
        return True
    if "importlib.reload(" in src:
        return True
    return False


class TestRegimeExtractorFeatures(unittest.TestCase):
    """Verify all Feature-Wise additions (42–47) in NumeraiExtractions."""

    def test_all_feature_wise_options_fit_and_transform(self) -> None:
        df, _ = make_synthetic_numerai_panel(n_eras=10, n_tickers=30, n_features=12)
        train_df = df.loc[df[ERA_COL] <= 7].copy()
        val_df = df.loc[df[ERA_COL] > 7].copy()

        ext = utils.NumeraiExtractions(
            top_k=8,
            sequence_top_n=2,
            include_garch_features=True,
            include_markov_features=True,
            include_hmm_regime=True,
            include_kalman_state=True,
            factor_n_components=3,
            quantize_scope="train_fit",
        )
        ext.fit(train_df, train_df[TARGET_COL])
        out_val = ext.transform(val_df)

        expected_prefixes = (
            "_garch_vol",
            "markov_regime_state",
            "markov_stay_prob",
            "markov_high_prob",
            "hmm_regime_label",
            "hmm_high_regime_prob",
            "_kalman_state",
            "_kalman_innov",
            "factor_loading_",
        )
        for prefix in expected_prefixes:
            matching = [c for c in out_val.columns if prefix in str(c)]
            self.assertTrue(len(matching) >= 1, f"Missing feature-wise columns for {prefix}")
        self.assertFalse(out_val.isna().any().any(), "Unexpected NaNs in transformed output")


class TestModelFamiliesAndInterpretability(unittest.TestCase):
    """Verify clone, fit, finite predictions, and interpretability extraction/display for all 28 Family 1, 4A, and 4B models."""

    def setUp(self) -> None:
        df, feature_cols = make_synthetic_numerai_panel(n_eras=10, n_tickers=24, n_features=10, seed=42)
        self.train_df = df.loc[df[ERA_COL] <= 7].copy()
        self.val_df = df.loc[df[ERA_COL] > 7].copy()
        self.y_train = self.train_df[TARGET_COL]
        self.feature_groups = {
            "group_a": tuple(feature_cols[:5]),
            "group_b": tuple(feature_cols[5:]),
        }

    def _assert_pipeline_and_interpretability_suite(self, pipelines: dict[str, Any]) -> None:
        orig_show = plt.show
        plt.show = _noop_show
        try:
            with tempfile.TemporaryDirectory() as tmp_dir:
                out_dir = Path(tmp_dir)
                for name, pipe in pipelines.items():
                    with self.subTest(model=name):
                        cloned = clone(pipe)
                        cloned.fit(self.train_df, self.y_train)
                        preds = cloned.predict(self.val_df)
                        self.assertEqual(len(preds), len(self.val_df), f"{name} prediction length mismatch")
                        self.assertTrue(np.all(np.isfinite(preds)), f"{name} produced non-finite predictions")

                        interp = family_runner.extract_family_interpretability(
                            {name: cloned},
                            model_name=name,
                            top_n=10,
                            feature_groups=self.feature_groups,
                        )
                        self.assertEqual(interp["model_name"], name)
                        self.assertGreater(len(interp["feature_share_df"]), 0, f"{name} returned empty interpretability")
                        self.assertIn("share_summary", interp)
                        self.assertGreater(int(interp["share_summary"].get("n_total_features", 0)), 0)

                        family_runner.display_family_interpretability(
                            interp,
                            results_dir=out_dir,
                            timestamp="20261214_000000",
                            experiment_name="test_family",
                            save_results=True,
                        )
        finally:
            plt.show = orig_show

    def test_linear_family_pipelines_and_interpretability(self) -> None:
        pipes = linear_models_utils.build_linear_pipelines()
        self.assertEqual(len(pipes), 16)
        self._assert_pipeline_and_interpretability_suite(pipes)

    def test_econometric_ts_pipelines_and_interpretability(self) -> None:
        pipes = econometric_ts_utils.build_econometric_pipelines()
        self.assertEqual(len(pipes), 7)
        self._assert_pipeline_and_interpretability_suite(pipes)

    def test_state_sequencing_pipelines_and_interpretability(self) -> None:
        pipes = state_sequencing_utils.build_state_sequencing_pipelines()
        self.assertEqual(len(pipes), 5)
        self._assert_pipeline_and_interpretability_suite(pipes)

    def test_gaussian_nb_and_theil_sen_sub_variants_fit_and_interpret(self) -> None:
        for mtype in ("gaussian_nb", "theil_sen", "ard", "lars", "omp", "ols", "wls", "passive_aggressive"):
            with self.subTest(model_type=mtype):
                est = linear_models_utils.LinearFamilyNumeraiEstimator(model_type=mtype, max_fit_rows=200)
                est.fit(self.train_df, self.y_train)
                preds = est.predict(self.val_df)
                self.assertEqual(len(preds), len(self.val_df))
                self.assertTrue(np.all(np.isfinite(preds)))
                interp = family_runner.extract_family_interpretability(
                    {mtype: est},
                    model_name=mtype,
                    feature_groups=self.feature_groups,
                )
                self.assertGreater(len(interp["feature_share_df"]), 0)


class TestFamilyRunnerEndToEnd(unittest.TestCase):
    """Verify `run_model_family_suite` and `run_family_analysis_summary` work end-to-end including JSON export."""

    def test_suite_and_summary_export_winner_json(self) -> None:
        df, feature_cols = make_synthetic_numerai_panel(n_eras=12, n_tickers=20, n_features=8, seed=77)
        train_df = df.loc[df[ERA_COL] <= 8].copy()
        val_df = df.loc[df[ERA_COL] > 8].copy()
        input_cols = [ERA_COL, TICKER_COL] + feature_cols

        pipes = state_sequencing_utils.build_state_sequencing_pipelines(
            model_names=["HMM", "MarkovChain"],
            target_horizon_eras=1,
            era_stride=1,
        )
        spaces = {
            "HMM": {"estimator__n_states": [2, 3], "estimator__ridge_alpha": [10.0]},
            "MarkovChain": {"estimator__n_states": [2, 3], "estimator__horizon_steps": [1]},
        }
        model_results, comparison_df, cv_trial_stats, best_pipes = family_runner.run_model_family_suite(
            ["HMM", "MarkovChain"],
            pipes,
            spaces,
            train_df[input_cols],
            train_df[TARGET_COL],
            train_df[ERA_COL],
            val_df[input_cols],
            val_df[TARGET_COL],
            val_df[ERA_COL],
            feature_cols,
            search_mode="grid",
            score_version="v1_skepta",
            eval_mode="static",
            cv_object=TimeSeriesSplit(n_splits=2),
            target_horizon_eras=1,
            era_stride=1,
            verbose=0,
            n_jobs=1,
        )
        self.assertGreaterEqual(len(model_results), 4)
        self.assertGreaterEqual(len(comparison_df), 4)
        self.assertEqual(set(best_pipes.keys()), {"HMM", "MarkovChain"})

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir)
            afml_df, compact_afml_df, best_variant = family_runner.run_family_analysis_summary(
                model_results,
                comparison_df,
                cv_trial_stats,
                results_dir=out_dir,
                experiment_name="test_state_seq",
                model_tag="state_sequencing",
                timestamp="20261214_000000",
                save_results=True,
            )
            self.assertFalse(afml_df.empty)
            self.assertFalse(compact_afml_df.empty)
            self.assertIn(best_variant, model_results)
            summary_json = out_dir / "summary_state_sequencing.json"
            self.assertTrue(summary_json.is_file())
            payload = json.loads(summary_json.read_text(encoding="utf-8"))
            self.assertEqual(payload["model_tag"], "state_sequencing")
            self.assertEqual(payload["variant"], best_variant)


class TestFamilyNotebookParamSpacesAndExecution(unittest.TestCase):
    """Validate every param space and execute the actual code cells of all 3 family notebooks end-to-end on synthetic data."""

    def test_all_three_family_notebooks_have_valid_grid_and_bayesian_spaces(self) -> None:
        specs = (
            ("linear_models.ipynb", linear_models_utils.build_linear_pipelines),
            ("econometric_time_series.ipynb", econometric_ts_utils.build_econometric_pipelines),
            ("state_sequencing.ipynb", state_sequencing_utils.build_state_sequencing_pipelines),
        )
        base_setup = utils.build_experiment_setup(
            model_tag="param_audit",
            search_mode="bayes",
            score_version="v1_skepta",
            data_version="v6.0",
            era_stride=12,
            save_results=False,
        )
        for nb_name, builder in specs:
            with self.subTest(notebook=nb_name):
                nb = json.loads((NOTEBOOKS_DIR / nb_name).read_text(encoding="utf-8"))
                pipes = builder()
                ns = dict(base_setup)
                ns.update(
                    {
                        "Categorical": Categorical,
                        "Integer": Integer,
                        "Real": Real,
                        "SKOPT_AVAILABLE": True,
                        "search_mode": "bayes",
                        "experiment_type": "hyperparam_search",
                        "TARGET_COL": TARGET_COL,
                        "ACTIVE_MODELS": list(pipes.keys()),
                        "prepare_bayesian_space": utils.prepare_bayesian_space,
                        "drop_constant_dims": utils.drop_constant_dims,
                        "deduplicate_param_grid": utils.deduplicate_param_grid,
                        "build_conditional_bayesian_spaces": utils.build_conditional_bayesian_spaces,
                        "family_pipelines": pipes,
                    }
                )
                in_params = False
                for idx, cell in enumerate(nb["cells"]):
                    src = "".join(cell.get("source", []))
                    if cell["cell_type"] == "markdown":
                        heading = src.strip().splitlines()[0] if src.strip() else ""
                        if heading == "# Params":
                            in_params = True
                        elif heading == "# Train":
                            in_params = False
                        continue
                    if in_params and src.strip():
                        exec(compile(src, f"{nb_name}:cell_{idx}", "exec"), ns)

                grid_spaces = ns["GRID_PARAM_SPACES"]
                bayes_spaces = ns["BAYESIAN_PARAM_SPACES"]
                self.assertEqual(set(grid_spaces.keys()), set(pipes.keys()))
                self.assertEqual(set(bayes_spaces.keys()), set(pipes.keys()))
                for m_name, pipe in pipes.items():
                    valid_keys = set(pipe.get_params(deep=True).keys())
                    self.assertEqual([k for k in grid_spaces[m_name] if k not in valid_keys], [])
                    self.assertEqual([k for k in bayes_spaces[m_name] if k not in valid_keys], [])
                    deduped = utils.deduplicate_param_grid(grid_spaces[m_name], base_params=pipe.get_params(deep=True))
                    self.assertGreater(len(deduped), 0)
                    dropped = utils.drop_constant_dims(bayes_spaces[m_name], pipe)
                    cond_spaces = utils.build_conditional_bayesian_spaces(dropped, total_n_iter=8)
                    self.assertGreater(len(cond_spaces), 0)

    def test_execute_all_three_family_notebooks_end_to_end_on_synthetic_slice(self) -> None:
        df, feat_cols = make_synthetic_numerai_panel(n_eras=12, n_tickers=20, n_features=8, seed=123)
        df["id"] = [f"id_{i}" for i in range(len(df))]
        df["date"] = pd.Timestamp("2022-01-01") + pd.to_timedelta(df[ERA_COL].astype(int) * 7, unit="D")
        tr_df = df.loc[df[ERA_COL] <= 8].reset_index(drop=True)
        va_df = df.loc[df[ERA_COL] > 8].reset_index(drop=True)

        notebook_cases = (
            ("linear_models.ipynb", "linear_models", ["Ridge", "ElasticNet"]),
            ("econometric_time_series.ipynb", "econometric_ts", ["ARIMA", "KalmanFilter"]),
            ("state_sequencing.ipynb", "state_sequencing", ["HMM", "ParticleFilter"]),
        )
        orig_show = plt.show
        plt.show = _noop_show
        try:
            for nb_name, model_tag, sample_models in notebook_cases:
                with self.subTest(notebook=nb_name):
                    nb = json.loads((NOTEBOOKS_DIR / nb_name).read_text(encoding="utf-8"))
                    with tempfile.TemporaryDirectory() as tmp_dir_str:
                        tmp_dir = Path(tmp_dir_str)
                        ns = _build_family_notebook_smoke_namespace(
                            tmp_dir=tmp_dir,
                            tr_df=tr_df,
                            va_df=va_df,
                            feat_cols=feat_cols,
                            model_tag=model_tag,
                            active_models=sample_models,
                        )
                        for idx, cell in enumerate(nb["cells"]):
                            if cell.get("cell_type") != "code":
                                continue
                            src = "".join(cell.get("source", []))
                            if not src.strip() or _should_skip_smoke_cell(src):
                                continue
                            # Trim grid spaces to fast 1-candidate smoke grids right before # Train
                            if "Active search_mode=" in src:
                                exec(compile(src, f"{nb_name}:cell_{idx}", "exec"), ns)
                                for m_key in list(ns["GRID_PARAM_SPACES"].keys()):
                                    g_map = ns["GRID_PARAM_SPACES"][m_key]
                                    ns["GRID_PARAM_SPACES"][m_key] = {
                                        k: (v[:1] if isinstance(v, list) and len(v) > 0 else v)
                                        for k, v in g_map.items()
                                    }
                                continue
                            exec(compile(src, f"{nb_name}:cell_{idx}", "exec"), ns)

                        # Verify key outputs & artifacts were produced cleanly
                        self.assertIn("comparison_df", ns)
                        self.assertGreater(len(ns["comparison_df"]), 0)
                        summary_path = Path(ns["results_dir"]) / f"summary_{model_tag}.json"
                        self.assertTrue(summary_path.is_file(), f"{nb_name} did not export {summary_path.name}")
                        summary_payload = json.loads(summary_path.read_text(encoding="utf-8"))
                        self.assertEqual(summary_payload["model_tag"], model_tag)
                        self.assertTrue(np.isfinite(float(summary_payload["validation_corr"])))
        finally:
            plt.show = orig_show

    def test_xgb_and_catboost_objective_switching(self) -> None:
        from catboost_utils import (
            CatBoostNumeraiEstimator,
            is_catboost_classification_objective,
            is_catboost_ranking_objective,
            resolve_catboost_loss_function,
        )
        from lgbm_utils import (
            LightGBMNumeraiEstimator,
            is_lgbm_classification_objective,
            is_lgbm_ranking_objective,
            resolve_lgbm_objective,
        )
        from xgb_utils import (
            XGBoostNumeraiEstimator,
            build_era_ranking_groups,
            encode_classification_targets,
            is_classification_objective,
            is_ranking_objective,
            resolve_xgb_objective,
        )

        # Helper resolution checks across regression / classification / ranking
        self.assertFalse(is_classification_objective("regression"))
        self.assertTrue(is_classification_objective("classification"))
        self.assertTrue(is_ranking_objective("ranking"))
        self.assertEqual(resolve_xgb_objective("regression", 0), "reg:squarederror")
        self.assertEqual(resolve_xgb_objective("classification", 2), "binary:logistic")
        self.assertEqual(resolve_xgb_objective("classification", 5), "multi:softprob")
        self.assertEqual(resolve_xgb_objective("ranking", 0), "rank:ndcg")

        self.assertFalse(is_catboost_classification_objective("regression"))
        self.assertTrue(is_catboost_classification_objective("classification"))
        self.assertTrue(is_catboost_ranking_objective("ranking"))
        self.assertEqual(resolve_catboost_loss_function("regression", 0), "RMSE")
        self.assertEqual(resolve_catboost_loss_function("classification", 2), "Logloss")
        self.assertEqual(resolve_catboost_loss_function("classification", 5), "MultiClass")
        self.assertEqual(resolve_catboost_loss_function("ranking", 0), "YetiRank")

        self.assertFalse(is_lgbm_classification_objective("regression"))
        self.assertTrue(is_lgbm_classification_objective("classification"))
        self.assertTrue(is_lgbm_ranking_objective("ranking"))
        self.assertEqual(resolve_lgbm_objective("classification", 2), "binary")
        self.assertEqual(resolve_lgbm_objective("classification", 5), "multiclass")
        self.assertEqual(resolve_lgbm_objective("ranking", 0), "lambdarank")

        y = np.array([0.0, 0.25, 0.5, 0.75, 1.0, 0.5])
        y_int, class_vals = encode_classification_targets(y)
        self.assertEqual(y_int.tolist(), [0, 1, 2, 3, 4, 2])
        self.assertTrue(np.allclose(class_vals, [0.0, 0.25, 0.5, 0.75, 1.0]))

        order, groups, qid = build_era_ranking_groups(np.array(["0002", "0001", "0002", "0001", "0001"]), 5)
        self.assertEqual(groups.tolist(), [3, 2])
        self.assertEqual(len(order), 5)
        self.assertEqual(qid.tolist(), [0, 0, 0, 1, 1])

        # Synthetic 100-row / 5-era smoke test across all 3 estimators x all 3 objectives
        rng = np.random.default_rng(42)
        n_rows = 100
        eras = np.repeat(["0001", "0002", "0003", "0004", "0005"], 20)
        X_df = pd.DataFrame(
            {
                "era": eras,
                "f0": rng.normal(size=n_rows).astype(np.float32),
                "f1": rng.normal(size=n_rows).astype(np.float32),
                "f2": rng.normal(size=n_rows).astype(np.float32),
                "f3": rng.normal(size=n_rows).astype(np.float32),
            }
        )
        y_series = pd.Series(rng.choice([0.0, 0.25, 0.5, 0.75, 1.0], size=n_rows), name="target")

        for obj in ("regression", "classification", "ranking"):
            lgbm_est = LightGBMNumeraiEstimator(
                objective=obj,
                n_estimators=10,
                num_leaves=7,
                max_depth=3,
                min_child_samples=5,
                colsample_bytree=1.0,
                n_jobs=1,
                random_state=42,
            )
            lgbm_est.fit(X_df, y_series)
            preds = lgbm_est.predict(X_df)
            self.assertEqual(preds.shape, (n_rows,))
            self.assertTrue(np.all(np.isfinite(preds)))
            self.assertEqual(len(lgbm_est.feature_importances_), 4)

            try:
                import xgboost  # noqa: F401
                has_xgb = True
            except ImportError:
                has_xgb = False
            if has_xgb:
                xgb_est = XGBoostNumeraiEstimator(
                    objective=obj,
                    n_estimators=10,
                    max_depth=3,
                    colsample_bytree=1.0,
                    n_jobs=1,
                    random_state=42,
                )
                xgb_est.fit(X_df, y_series)
                x_preds = xgb_est.predict(X_df)
                self.assertEqual(x_preds.shape, (n_rows,))
                self.assertTrue(np.all(np.isfinite(x_preds)))
                self.assertEqual(len(xgb_est.feature_importances_), 4)

            try:
                import catboost  # noqa: F401
                has_cb = True
            except ImportError:
                has_cb = False
            if has_cb:
                cb_est = CatBoostNumeraiEstimator(
                    objective=obj,
                    iterations=10,
                    depth=3,
                    rsm=1.0,
                    thread_count=1,
                    random_state=42,
                )
                cb_est.fit(X_df, y_series)
                c_preds = cb_est.predict(X_df)
                self.assertEqual(c_preds.shape, (n_rows,))
                self.assertTrue(np.all(np.isfinite(c_preds)))
                self.assertEqual(len(cb_est.feature_importances_), 4)


if __name__ == "__main__":
    unittest.main()
