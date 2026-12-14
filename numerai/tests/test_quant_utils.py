"""Unit tests for src/quant_utils.py & src/visual_utils.py (AFML, PSD, risk, regimes, alpha-beta, diversification, stability, sizing)."""

from __future__ import annotations

import gc
import json
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from _fixtures import NOTEBOOKS_DIR, make_synthetic_numerai_panel
import baseline_utils
from baseline_utils import BestBinLookup
from config import DEFAULT_HEADLINE_STAKING_BASIS, STAKING_BASIS_SCORE_ONLY
import quant_utils
from quant_utils import (
    CombinatorialPurgedEraCV,
    PurgedEraKFold,
    build_compact_afml_reference_table,
    build_era_cv_splits,
    cluster_features_onc,
    compute_clustered_mda,
    compute_deflated_sharpe_ratio,
    compute_drawdown_and_tuw,
    compute_hhi_concentration,
    compute_lo_adjusted_sharpe,
    compute_min_track_record_length,
    compute_onc_clusters,
    compute_pbo_cscv,
    compute_per_era_fnc,
    compute_probabilistic_sharpe_ratio,
    compute_strategy_risk,
    compute_variation_of_information_matrix,
    neutralize_predictions,
    purge_train_before_validation,
    summarize_afml_backtest_diagnostics,
)
import utils
import visual_utils
from visual_utils import _find_longest_underwater_span, plot_afml_backtest_story


def make_synthetic_era_corrs(n_eras: int = 80, seed: int = 17) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """Generate synthetic weekly validation CORR, BMC proxy, benchmark CORR, and dates with a stressed streak."""
    rng = np.random.default_rng(seed)
    eras = pd.Index(np.arange(601, 601 + n_eras, dtype=np.int32), name="era")
    dates = pd.Series(pd.date_range("2022-01-07", periods=n_eras, freq="7D"), index=eras)

    raw_noise = rng.standard_t(df=4.0, size=n_eras) * 0.014
    winner = 0.011 + raw_noise
    winner[28:35] = np.array([-0.032, -0.028, -0.041, -0.025, -0.019, -0.022, -0.015], dtype=np.float64)
    winner_s = pd.Series(winner, index=eras, name="winner_corr")

    bmc = 0.004 + rng.normal(0.0, 0.008, size=n_eras)
    bmc[28:35] -= 0.012
    bmc_s = pd.Series(bmc, index=eras, name="bmc_proxy")

    bench = 0.014 + rng.normal(0.0, 0.015, size=n_eras)
    bench[25:38] -= 0.028
    bench_s = pd.Series(bench, index=eras, name="benchmark_corr")
    return winner_s, bmc_s, bench_s, dates


class TestPurgedCVAndPurging(unittest.TestCase):
    """Tests for PurgedEraKFold, CombinatorialPurgedEraCV, build_era_cv_splits, and train/val purging."""

    def test_purge_train_before_validation_enforces_horizon_gap(self) -> None:
        train_df, _ = make_synthetic_numerai_panel(n_eras=30, n_tickers=6, n_features=4, start_era=1, seed=1)
        val_df, _ = make_synthetic_numerai_panel(n_eras=10, n_tickers=6, n_features=4, start_era=31, seed=2)

        X_p, y_p, eras_p, info = purge_train_before_validation(
            train_df,
            train_df["target"],
            train_df["era"],
            val_df["era"],
            target_horizon_eras=12,
        )
        self.assertEqual(info["cutoff_era"], 19)
        self.assertEqual(info["n_eras_purged"], 11)
        self.assertLessEqual(int(eras_p.max()), 19)
        self.assertEqual(len(X_p), len(y_p))

    def test_purged_era_kfold_purges_and_embargoes_by_era_value(self) -> None:
        era_ids = np.array([1, 2, 5, 9, 10, 14, 20, 25, 30, 35, 42, 50, 55, 62, 70, 75, 82, 90, 95, 100])
        eras = np.repeat(era_ids, 4)
        X_dummy = np.zeros((len(eras), 2), dtype=np.float32)

        splitter = PurgedEraKFold(n_splits=4, purge_eras=12, embargo_eras=6, embargo_pct=0.0)
        splits = list(splitter.split(X_dummy, groups=eras))
        self.assertEqual(len(splits), 4)

        for tr_idx, te_idx in splits:
            tr_eras = eras[tr_idx]
            te_eras = eras[te_idx]
            t_min, t_max = int(te_eras.min()), int(te_eras.max())
            self.assertEqual(len(set(tr_eras.tolist()) & set(te_eras.tolist())), 0)
            before = tr_eras[tr_eras < t_min]
            if len(before) > 0:
                self.assertLessEqual(int(before.max()), t_min - 12)
            after = tr_eras[tr_eras > t_max]
            if len(after) > 0:
                self.assertGreater(int(after.min()), t_max + 12)

    def test_combinatorial_purged_cv_splits_and_path_reconstruction(self) -> None:
        eras = np.repeat(np.arange(1, 61, dtype=np.int64), 4)
        X_dummy = np.zeros((len(eras), 2), dtype=np.float32)

        cpcv = CombinatorialPurgedEraCV(n_groups=6, n_test_groups=2, purge_eras=4, embargo_eras=2, embargo_pct=0.0)
        self.assertEqual(cpcv.n_splits, 15)
        self.assertEqual(cpcv.n_paths, 5)
        splits = list(cpcv.split(X_dummy, groups=eras))
        self.assertEqual(len(splits), 15)

        rng = np.random.default_rng(17)
        split_corrs = []
        for tr_idx, te_idx in splits:
            tr_e = set(eras[tr_idx].tolist())
            te_e = sorted(set(eras[te_idx].tolist()))
            self.assertEqual(len(tr_e & set(te_e)), 0)
            split_corrs.append(pd.Series(rng.normal(0.02, 0.01, size=len(te_e)), index=te_e))

        reconstructed = cpcv.reconstruct_backtest_paths(split_corrs, eras)
        self.assertEqual(reconstructed["n_paths"], 5)
        self.assertEqual(reconstructed["paths_df"].shape, (60, 5))
        self.assertFalse(reconstructed["paths_df"].isna().any().any())
        self.assertGreater(reconstructed["mean_path_sharpe"], 0.0)

    def test_build_era_cv_splits_all_strategies(self) -> None:
        eras = np.repeat(np.arange(1, 51, dtype=np.int64), 3)
        for strat, expected_min in (("timeseries", 3), ("purged_kfold", 4), ("cpcv", 10)):
            splits = build_era_cv_splits(
                eras,
                cv_strategy=strat,
                n_splits=4,
                target_horizon_eras=4,
                cpcv_n_groups=5,
                cpcv_n_test_groups=2,
            )
            self.assertGreaterEqual(len(splits), expected_min)
        with self.assertRaises(ValueError):
            build_era_cv_splits(eras, cv_strategy="random_kfold")


class TestNeutralizationAndSharpeDiagnostics(unittest.TestCase):
    """Tests for Feature Neutralization, FNC, Lo-Sharpe, PSR, MinTRL, ONC, Clustered DSR, PBO, TuW, HHI, Risk."""

    def test_neutralize_predictions_removes_linear_feature_exposure_per_era(self) -> None:
        df, feat_cols = make_synthetic_numerai_panel(n_eras=6, n_tickers=40, n_features=5, seed=9)
        raw_pred = 0.5 + 0.2 * (df[feat_cols[0]].to_numpy(dtype=np.float64) - 2.0) + np.random.default_rng(3).normal(0, 0.05, size=len(df))
        neutral = neutralize_predictions(
            raw_pred,
            df,
            eras=df["era"],
            feature_columns=feat_cols,
            proportion=1.0,
            normalize=False,
        )
        for _, grp_idx in df.groupby("era").groups.items():
            pos = df.index.get_indexer(grp_idx)
            n_e = neutral[pos]
            f0_e = df.loc[grp_idx, feat_cols[0]].to_numpy(dtype=np.float64)
            corr = float(np.corrcoef(n_e, f0_e)[0, 1])
            self.assertLess(abs(corr), 1e-8)

        fnc = compute_per_era_fnc(df["target"], raw_pred, df, eras=df["era"], feature_columns=feat_cols)
        self.assertEqual(len(fnc["fnc_era_corrs"]), 6)
        self.assertTrue(np.isfinite(fnc["fnc_mean"]))
        self.assertTrue(np.isfinite(fnc["fnc_sharpe"]))

    def test_psr_small_sample_cauchy_schwarz_regression_and_mintrl(self) -> None:
        small_high_sr = np.array([0.75, 0.90, 0.76, 0.89], dtype=np.float64)
        psr_val = compute_probabilistic_sharpe_ratio(small_high_sr, benchmark_sr=0.0)
        self.assertGreater(psr_val, 0.99)

        rng = np.random.default_rng(42)
        good_corrs = rng.normal(0.03, 0.02, size=100)
        self.assertGreater(compute_probabilistic_sharpe_ratio(good_corrs, 0.0), 0.95)
        self.assertTrue(np.isfinite(compute_min_track_record_length(good_corrs, 0.0, confidence=0.95)))

        bad_corrs = rng.normal(-0.02, 0.02, size=100)
        self.assertLess(compute_probabilistic_sharpe_ratio(bad_corrs, 0.0), 0.1)
        self.assertTrue(np.isinf(compute_min_track_record_length(bad_corrs, 0.0, confidence=0.95)))

    def test_lo_adjusted_sharpe_penalizes_positive_autocorrelation(self) -> None:
        rng = np.random.default_rng(12)
        eps = rng.normal(0.0, 0.01, size=200)
        ar1 = np.zeros(200, dtype=np.float64)
        for t in range(1, 200):
            ar1[t] = 0.75 * ar1[t - 1] + eps[t]
        ar1 = ar1 + 0.02
        lo_res = compute_lo_adjusted_sharpe(ar1, max_lag=6)
        self.assertGreater(lo_res["variance_inflation"], 1.5)
        self.assertLess(lo_res["sr_lo"], lo_res["sr_raw"])
        self.assertLess(lo_res["n_eff"], 200.0)

    def test_onc_clusters_recovers_block_correlation_structure(self) -> None:
        rng = np.random.default_rng(7)
        factors = rng.normal(0.0, 1.0, size=(300, 3))
        cols = {}
        for blk in range(3):
            for j in range(4):
                cols[f"s_{blk}_{j}"] = factors[:, blk] + rng.normal(0.0, 0.25, size=300)
        corr_df = pd.DataFrame(cols).corr()
        onc = compute_onc_clusters(corr_df, max_clusters=6, n_init=5, random_state=42)
        self.assertEqual(onc["n_clusters"], 3)

    def test_onc_clustered_dsr_and_pbo_cscv(self) -> None:
        rng = np.random.default_rng(21)
        t_eras = 80
        f = rng.normal(0.0, 0.02, size=(t_eras, 3))
        trials = {}
        for k in range(3):
            for rep in range(3):
                drift = 0.035 if k == 0 else 0.0
                trials[f"t_{k}_{rep}"] = drift + f[:, k] + rng.normal(0.0, 0.005, size=t_eras)
        trials_df = pd.DataFrame(trials)
        winner_corrs = trials_df["t_0_0"]
        trial_srs = [float(trials_df[c].mean() / trials_df[c].std()) for c in trials_df.columns]

        dsr_onc = compute_deflated_sharpe_ratio(winner_corrs, trial_srs, trials_matrix=trials_df, random_state=42)
        self.assertEqual(dsr_onc["used_onc_clustering"], 1.0)
        self.assertLess(dsr_onc["effective_n_trials"], float(len(trials_df.columns)))
        self.assertLessEqual(dsr_onc["dsr"], dsr_onc["psr"] + 1e-12)
        self.assertLess(dsr_onc["sidak_alpha"], 0.05)

        pbo_signal = compute_pbo_cscv(trials_df, n_submatrices=8, random_state=42)
        self.assertLess(pbo_signal["pbo"], 0.20)

        noise_df = pd.DataFrame(rng.normal(0.0, 0.02, size=(t_eras, 10)))
        pbo_noise = compute_pbo_cscv(noise_df, n_submatrices=8, random_state=42)
        self.assertGreater(pbo_noise["pbo"], 0.25)

    def test_drawdown_tuw_hhi_and_strategy_risk(self) -> None:
        eq = pd.Series([100.0, 120.0, 100.0, 105.0, 110.0, 125.0])
        dd = compute_drawdown_and_tuw(eq, is_returns=False, periods_per_year=52.0)
        self.assertAlmostEqual(dd["max_drawdown"], 20.0 / 120.0, places=6)
        self.assertEqual(dd["tuw_max_eras"], 3)
        self.assertEqual(dd["n_episodes"], 1)

        even_corrs = np.full(20, 0.02)
        self.assertAlmostEqual(compute_hhi_concentration(even_corrs)["hhi_pos"], 0.0, places=4)
        spike_corrs = np.concatenate([[1.0], np.full(19, 1e-4)])
        self.assertGreater(compute_hhi_concentration(spike_corrs)["hhi_pos"], 0.9)

        strong = np.concatenate([np.full(80, 0.03), np.full(20, -0.01)])
        risk = compute_strategy_risk(strong, target_sr=1.0, periods_per_year=52.0)
        self.assertLess(risk["prob_strategy_failure"], 0.05)

    def test_vi_matrix_clustered_mda_and_summary_report(self) -> None:
        df, feat_cols = make_synthetic_numerai_panel(n_eras=16, n_tickers=20, n_features=6, seed=55, signal_strength=0.8)
        vi = compute_variation_of_information_matrix(df, feat_cols, normalized=True)
        self.assertEqual(vi.shape, (6, 6))
        np.testing.assert_allclose(np.diag(vi.to_numpy()), 0.0, atol=1e-12)
        np.testing.assert_allclose(vi.to_numpy(), vi.to_numpy().T, atol=1e-12)
        self.assertTrue(((vi.to_numpy() >= 0.0) & (vi.to_numpy() <= 1.0)).all())

        onc_vi = cluster_features_onc(df, feat_cols, metric="vi", max_clusters=3, random_state=42)
        self.assertGreaterEqual(onc_vi["n_clusters"], 1)

        clusters = {0: [feat_cols[0]], 1: feat_cols[1:]}
        est = BestBinLookup(top_k=6, correlation_method="pandas_mean")
        mda_df = compute_clustered_mda(
            est,
            df[["era"] + feat_cols],
            df["target"],
            df["era"],
            feature_columns=feat_cols,
            clusters=clusters,
            target_horizon_eras=1,
            n_splits=3,
            random_state=42,
        )
        self.assertEqual(len(mda_df), 2)
        self.assertEqual(int(mda_df.loc[0, "cluster_id"]), 0)
        self.assertGreater(float(mda_df.loc[0, "mda_mean"]), float(mda_df.loc[1, "mda_mean"]))

        rng = np.random.default_rng(1)
        era_corrs = pd.Series(rng.normal(0.02, 0.015, size=30), index=np.arange(1, 31))
        summary = summarize_afml_backtest_diagnostics(
            era_corrs,
            trial_srs=[0.5, 0.8, 1.1],
            y_true=df["target"],
            y_pred=df[feat_cols[0]].to_numpy(dtype=np.float64) / 4.0,
            features_df=df,
            feature_columns=feat_cols,
            eras=df["era"],
            label="Test Model",
        )
        for key in (
            "era_consistency_pct",
            "lo_adjusted_sharpe",
            "psr",
            "dsr",
            "effective_n_trials_onc",
            "sidak_alpha",
            "min_trl_eras",
            "fnc_mean",
            "tuw_max_eras",
            "hhi_pos",
            "strategy_fail_prob",
        ):
            self.assertIn(key, summary)

    def test_plot_afml_backtest_story_and_compact_reference_table(self) -> None:
        dd_series = pd.Series([0.0, 0.02, 0.05, 0.01, 0.0, 0.03, 0.0], index=np.arange(1, 8))
        span_start, span_end, span_len = _find_longest_underwater_span(dd_series)
        self.assertEqual((span_start, span_end, span_len), (1, 3, 3))

        rng = np.random.default_rng(77)
        era_corrs = pd.Series(rng.normal(0.025, 0.018, size=60), index=np.arange(901, 961))
        summary = summarize_afml_backtest_diagnostics(
            era_corrs,
            trial_srs=[0.6, 0.9, 1.3],
            label="Model [Tuned]",
            random_state=42,
        )
        afml_df = pd.DataFrame([
            {**summary, "variant": "Model [Default]"},
            summary,
        ])
        compact_df = build_compact_afml_reference_table(afml_df, best_variant_name="Model [Tuned]")
        self.assertEqual(compact_df.loc[0, "variant"], "[WINNER] Model [Tuned]")
        self.assertLessEqual(len(compact_df.columns), 12)

        with tempfile.TemporaryDirectory() as tmp:
            story_png = Path(tmp) / "afml_story.png"
            story_meta = plot_afml_backtest_story(
                era_corrs,
                summary,
                regime_stats={
                    "adf_pvalue": 0.008,
                    "ljung_box_pvalue": 0.24,
                    "arch_lm_pvalue": 0.61,
                },
                title="Model [Tuned]",
                save_path=story_png,
            )
            self.assertTrue(story_png.is_file())
            self.assertEqual(len(story_meta["regime_badges"]), 4)
            self.assertIn(story_meta["psr_status"], ("PASS", "BORDERLINE", "FAIL"))

            neg_corrs = pd.Series(np.full(12, -0.01), index=np.arange(1, 13))
            neg_summary = summarize_afml_backtest_diagnostics(neg_corrs, label="Weak")
            neg_meta = plot_afml_backtest_story(neg_corrs, neg_summary, title="Weak")
            self.assertFalse(neg_meta["track_record_sufficient"])
        plt.close("all")

    def test_purge_fallback_emits_warning_on_tiny_panel(self) -> None:
        df = pd.DataFrame({"era": np.repeat(np.arange(1, 7), 4), "x": np.arange(24, dtype=float)})
        cv = PurgedEraKFold(n_splits=3, purge_eras=10, embargo_eras=2)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            splits = list(cv.split(df, groups=df["era"]))
        self.assertGreater(len(splits), 0)
        self.assertTrue(any(issubclass(w.category, RuntimeWarning) for w in caught))


class TestEraGaussAndPSDHelpers(unittest.TestCase):
    """Test Gaussian rank transform and PSD correlation / Ledoit-Wolf covariance projection."""

    def test_era_gauss_transform_monotone_and_standardized_per_era(self) -> None:
        df, feat_cols = make_synthetic_numerai_panel(n_eras=8, n_tickers=25, n_features=6, seed=11)
        X = df[["era", "numerai_ticker"] + feat_cols].copy()
        y = df["target"].copy()

        est_raw = baseline_utils.BestBinLookup(top_k=4, prediction_transform=None).fit(X, y)
        est_gauss = baseline_utils.BestBinLookup(top_k=4, prediction_transform="era_gauss").fit(X, y)
        preds_raw = est_raw.predict(X)
        preds_gauss = est_gauss.predict(X)

        self.assertEqual(len(preds_gauss), len(X))
        self.assertTrue(np.all(np.isfinite(preds_gauss)))
        for era_val in X["era"].unique():
            mask = (X["era"] == era_val).to_numpy()
            g_era = preds_gauss[mask]
            r_era = preds_raw[mask]
            self.assertLess(abs(float(np.mean(g_era))), 0.05)
            self.assertGreater(float(np.std(g_era)), 0.7)
            if float(np.std(r_era)) > 1e-12:
                corr_ranks = np.corrcoef(pd.Series(r_era).rank(), pd.Series(g_era).rank())[0, 1]
                self.assertGreater(float(corr_ranks), 0.99)

    def test_ensure_psd_correlation_matrix_projects_non_psd_matrix(self) -> None:
        bad_corr = np.array(
            [
                [1.0, 0.9, 0.1],
                [0.9, 1.0, 0.8],
                [0.1, 0.8, 1.0],
            ],
            dtype=np.float64,
        )
        fixed_df, info = quant_utils.ensure_psd_correlation_matrix(bad_corr)
        self.assertFalse(info["was_psd"])
        self.assertLess(info["min_eigenvalue_before"], 0.0)
        self.assertGreaterEqual(info["min_eigenvalue_after"], -1e-12)
        self.assertGreater(info["frobenius_shift"], 0.0)

        fixed = fixed_df.to_numpy(dtype=np.float64)
        np.testing.assert_allclose(np.diag(fixed), np.ones(3), atol=1e-10)
        np.testing.assert_allclose(fixed, fixed.T, atol=1e-10)
        self.assertLessEqual(float(np.max(fixed)), 1.0 + 1e-10)
        self.assertGreaterEqual(float(np.min(fixed)), -1.0 - 1e-10)

        good_corr = np.array([[1.0, 0.4, 0.2], [0.4, 1.0, 0.5], [0.2, 0.5, 1.0]], dtype=np.float64)
        fixed_good, info_good = quant_utils.ensure_psd_correlation_matrix(good_corr)
        self.assertTrue(info_good["was_psd"])
        np.testing.assert_allclose(fixed_good.to_numpy(dtype=np.float64), good_corr, atol=1e-10)

    def test_estimate_shrunk_psd_covariance_and_onc_psd_guard(self) -> None:
        rng = np.random.default_rng(19)
        returns_df = pd.DataFrame(
            rng.normal(0.0, 0.02, size=(12, 18)),
            columns=[f"m_{i}" for i in range(18)],
        )
        lw_res = quant_utils.estimate_shrunk_psd_covariance(returns_df)
        self.assertTrue(0.0 <= lw_res["shrinkage"] <= 1.0)
        self.assertGreaterEqual(lw_res["min_eigenvalue"], 0.0)
        self.assertEqual(lw_res["cov_df"].shape, (18, 18))
        self.assertEqual(lw_res["corr_df"].shape, (18, 18))
        np.testing.assert_allclose(np.diag(lw_res["corr_df"].to_numpy()), np.ones(18), atol=1e-9)

        non_psd = pd.DataFrame(
            [
                [1.0, 0.9, 0.1, 0.1],
                [0.9, 1.0, 0.8, 0.1],
                [0.1, 0.8, 1.0, 0.85],
                [0.1, 0.1, 0.85, 1.0],
            ],
            index=["a", "b", "c", "d"],
            columns=["a", "b", "c", "d"],
        )
        onc_res = quant_utils.compute_onc_clusters(non_psd, random_state=42)
        self.assertIn("corr_was_psd", onc_res)
        self.assertFalse(onc_res["corr_was_psd"])
        self.assertGreaterEqual(onc_res["n_clusters"], 1)


class TestFNCUnblockingAndStakingUpgrades(unittest.TestCase):
    """Test FNC unblocking, chunked FNC aggregator, friction/cash-buffer, and stratified MC precision."""

    def test_fnc_unblocked_over_100_features_and_chunked_aggregator(self) -> None:
        rng = np.random.default_rng(23)
        n_eras, n_tickers, n_feats = 6, 30, 120
        n_rows = n_eras * n_tickers
        eras = np.repeat(np.arange(1, n_eras + 1, dtype=np.int32), n_tickers)
        feat_cols = [f"f_{i}" for i in range(n_feats)]
        X_feats = pd.DataFrame(rng.integers(0, 5, size=(n_rows, n_feats), dtype=np.int8), columns=feat_cols)
        y = pd.Series(rng.uniform(0.0, 1.0, size=n_rows), dtype=np.float64)
        preds = 0.5 * y.to_numpy() + rng.normal(0.0, 0.25, size=n_rows)

        eval_res = utils.evaluate_numerai_predictions(
            y, preds, eras=eras, features_df=X_feats, feature_columns=feat_cols, verbose=False
        )
        self.assertTrue(np.isfinite(eval_res["feature_neutral_corr"]))
        self.assertTrue(np.isfinite(eval_res["fnc_sharpe"]))
        self.assertEqual(len(eval_res["fnc_era_corrs"]), n_eras)

        c1 = eval_res["fnc_era_corrs"].loc[eval_res["fnc_era_corrs"].index <= 3]
        c2 = eval_res["fnc_era_corrs"].loc[eval_res["fnc_era_corrs"].index > 3]
        agg_mean, agg_sharpe, combined = utils.aggregate_chunked_fnc_series([c1, c2])
        self.assertAlmostEqual(agg_mean, eval_res["feature_neutral_corr"], places=4)
        self.assertAlmostEqual(agg_sharpe, eval_res["fnc_sharpe"], places=4)
        self.assertEqual(len(combined), n_eras)

        empty_mean, empty_sharpe, empty_s = utils.aggregate_chunked_fnc_series([])
        self.assertTrue(np.isnan(empty_mean))
        self.assertTrue(np.isnan(empty_sharpe))
        self.assertEqual(len(empty_s), 0)

    def test_stake_fraction_friction_and_stratified_mc_precision(self) -> None:
        winner_s, bmc_s, _, dates = make_synthetic_era_corrs(n_eras=60, seed=31)

        pnl_full = utils.simulate_variant_pnl(
            winner_s, basis=DEFAULT_HEADLINE_STAKING_BASIS, per_era_mmc=bmc_s, mmc_is_proxy=True, era_dates=dates
        )
        pnl_half = utils.simulate_variant_pnl(
            winner_s,
            basis=DEFAULT_HEADLINE_STAKING_BASIS,
            per_era_mmc=bmc_s,
            mmc_is_proxy=True,
            era_dates=dates,
            stake_fraction=0.5,
        )
        pnl_fric = utils.simulate_variant_pnl(
            winner_s,
            basis=DEFAULT_HEADLINE_STAKING_BASIS,
            per_era_mmc=bmc_s,
            mmc_is_proxy=True,
            era_dates=dates,
            round_trip_friction_pct=2.0,
        )
        self.assertAlmostEqual(pnl_full["stake_fraction"], 1.0, places=6)
        self.assertAlmostEqual(pnl_half["stake_fraction"], 0.5, places=6)
        self.assertGreaterEqual(pnl_half["money_drawdown_pct"], pnl_full["money_drawdown_pct"] - 1e-6)
        self.assertLess(pnl_fric["end_capital"], pnl_full["end_capital"])
        self.assertGreater(pnl_fric["friction_cost_gbp"], 15.0)

        mc_std = utils.simulate_stake_pnl_monte_carlo(
            winner_s,
            per_era_mmc=bmc_s,
            mmc_is_proxy=True,
            n_sims=120,
            block_size=8,
            random_state=42,
            era_dates=dates,
            sampling_method="standard",
        )
        mc_strat = utils.simulate_stake_pnl_monte_carlo(
            winner_s,
            per_era_mmc=bmc_s,
            mmc_is_proxy=True,
            n_sims=120,
            block_size=8,
            random_state=42,
            era_dates=dates,
            sampling_method="stratified",
        )
        for mc_res, expected_mode in ((mc_std, "standard"), (mc_strat, "stratified")):
            self.assertEqual(mc_res["sampling_method"], expected_mode)
            self.assertGreaterEqual(mc_res["mc_mean_se_gbp"], 0.0)
            self.assertGreaterEqual(mc_res["mc_prob_profit_se_pct"], 0.0)
            self.assertGreaterEqual(mc_res["mc_p05_se_gbp"], 0.0)
            self.assertIn("Simulation precision", mc_res["mc_precision_note"])
            self.assertIn("±", mc_res["mc_summary_line"])

        with self.assertRaises(ValueError):
            utils.simulate_stake_pnl_monte_carlo(winner_s, n_sims=20, sampling_method="invalid_mode")


class TestRiskAndSizingSuite(unittest.TestCase):
    """Test churn, Kadane, turbulence, tail/stress, sizing, IS, sensitivities, Markov, Alpha-Beta, Diversification & Stability."""

    def test_prediction_churn_zero_vs_flipped(self) -> None:
        tickers = np.tile(np.array([f"T{i:02d}" for i in range(40)]), 4)
        eras = np.repeat(np.arange(101, 105, dtype=np.int32), 40)
        base_signal = np.linspace(0.0, 1.0, 40)

        preds_const = np.tile(base_signal, 4)
        ch_zero = quant_utils.compute_per_era_prediction_churn(preds_const, eras, tickers, lookback_submissions=5)
        self.assertIsInstance(ch_zero, pd.Series)
        self.assertTrue(np.isnan(float(ch_zero.loc[101])))
        self.assertEqual(len(ch_zero.dropna()), 3)
        self.assertAlmostEqual(float(ch_zero.dropna().mean()), 0.0, places=4)
        self.assertAlmostEqual(float(utils.compute_r1399_churn_retention(ch_zero).mean()), 1.0, places=4)

        det = quant_utils.compute_per_era_prediction_churn(preds_const, eras, tickers, lookback_submissions=5, return_details=True)
        self.assertEqual(det["n_no_history"], 1)
        self.assertEqual(det["n_valid"], 3)
        self.assertEqual(det["lookback_submissions"], 5)

        preds_flip = np.concatenate([base_signal, 1.0 - base_signal, base_signal, 1.0 - base_signal])
        ch_flip = quant_utils.compute_per_era_prediction_churn(preds_flip, eras, tickers, lookback_submissions=1)
        self.assertTrue(np.isnan(float(ch_flip.loc[101])))
        self.assertAlmostEqual(float(ch_flip.loc[ch_flip.index > 101].mean()), 1.0, places=4)
        self.assertLess(float(utils.compute_r1399_churn_retention(ch_flip.loc[ch_flip.index > 101]).mean()), 0.1)

        feat_df = pd.DataFrame({"f1": np.tile(np.linspace(-1.0, 1.0, 40), 4), "f2": np.sin(np.arange(160, dtype=np.float64))})
        det_neut = quant_utils.compute_per_era_prediction_churn(
            preds_const + 0.05 * feat_df["f2"].to_numpy(), eras, tickers, features_df=feat_df, return_details=True
        )
        self.assertTrue(det_neut["is_neutralized"])
        self.assertEqual(det_neut["churn_series"].name, "neutral_churn")

    def test_kadane_worst_burn_streak_exact_match(self) -> None:
        rets = pd.Series([0.02, 0.01, -0.04, -0.05, -0.02, 0.03, -0.01], index=[10, 11, 12, 13, 14, 15, 16])
        res = quant_utils.compute_worst_burn_streak_kadane(rets)
        self.assertTrue(res["has_losing_streak"])
        self.assertEqual(res["start_era"], 12)
        self.assertEqual(res["end_era"], 14)
        self.assertEqual(res["streak_len_eras"], 3)
        self.assertAlmostEqual(res["cumulative_loss"], -0.11, places=5)

    @patch("matplotlib.pyplot.show")
    def test_turbulence_tail_stress_and_sizing_dashboards(self, mock_show: object) -> None:
        winner_s, bmc_s, bench_s, dates = make_synthetic_era_corrs(n_eras=72, seed=41)
        rng = np.random.default_rng(42)
        noise_s = pd.Series(rng.normal(0.0, 0.012, size=len(winner_s)), index=winner_s.index, name="noise")

        turb = quant_utils.compute_turbulence_regime_analysis(
            {
                "Winner [Tuned]": winner_s,
                "v6 Benchmark Ceiling [Empirical]": bench_s,
                "RandomShuffle [Noise Floor]": noise_s,
            },
            primary_variant="Winner [Tuned]",
            benchmark_era_corrs=bench_s,
            era_dates=dates,
            basis=STAKING_BASIS_SCORE_ONLY,
        )
        self.assertFalse(turb["regime_df"].empty)
        self.assertEqual(
            set(turb["regime_df"]["regime"].unique()),
            {"Market Stress (Worst 20%)", "Normal Market (Mid 60%)", "Calm / Tailwind (Top 20%)"},
        )
        self.assertIn("cumulative_gbp_impact", turb["regime_df"].columns)
        self.assertTrue(len(turb["plain_english_summary"]) > 20)
        visual_utils.plot_turbulence_regime_dashboard(turb, primary_variant="Winner [Tuned]")

        tail_res = quant_utils.compute_tail_risk_and_stress_suite(
            winner_s,
            per_era_mmc=bmc_s,
            mmc_is_proxy=True,
            basis=DEFAULT_HEADLINE_STAKING_BASIS,
            total_capital=1000.0,
            era_dates=dates,
            neutral_churn=0.14,
            friction_pct=2.0,
            pf_collapse_factor=0.25,
            nmr_crash_pct=-50.0,
        )
        self.assertEqual(len(tail_res["tail_risk_df"]), 2)
        self.assertEqual(len(tail_res["stress_scenarios_df"]), 5)
        self.assertGreater(tail_res["student_t_df"], 2.0)
        self.assertGreater(tail_res["kadane_gbp"]["streak_len_eras"], 0)
        scen_df = tail_res["stress_scenarios_df"]
        base_end = float(scen_df.loc[scen_df["scenario"].str.contains("Baseline"), "end_capital_gbp"].to_numpy()[0])
        comb_end = float(scen_df.loc[scen_df["scenario"].str.contains("Combined"), "end_capital_gbp"].to_numpy()[0])
        self.assertLess(comb_end, base_end)
        visual_utils.plot_tail_risk_and_stress_dashboard(tail_res, variant_name="Winner [Tuned]", era_dates=dates)

        sizing_res = quant_utils.optimize_stake_fraction(
            winner_s,
            per_era_mmc=bmc_s,
            mmc_is_proxy=True,
            basis=DEFAULT_HEADLINE_STAKING_BASIS,
            total_capital=1000.0,
            era_dates=dates,
        )
        self.assertFalse(sizing_res["sizing_grid_df"].empty)
        self.assertGreaterEqual(sizing_res["recommended_fraction"], 0.05)
        self.assertLessEqual(sizing_res["recommended_fraction"], sizing_res["in_sample_cagr_max_fraction"] + 1e-9)

        rare_res = quant_utils.estimate_rare_drawdown_importance_sampling(
            winner_s,
            per_era_mmc=bmc_s,
            mmc_is_proxy=True,
            basis=DEFAULT_HEADLINE_STAKING_BASIS,
            total_capital=1000.0,
            era_dates=dates,
            n_sims=120,
            block_size=8,
            random_state=42,
        )
        self.assertEqual(len(rare_res["tail_comparison_df"]), 3)
        self.assertGreater(rare_res["effective_sample_size"], 0.0)
        self.assertTrue(np.all(rare_res["tail_comparison_df"]["reweighted_is_prob_pct"].to_numpy() >= 0.0))

        sens_res = quant_utils.compute_staking_sensitivities(
            winner_s,
            per_era_mmc=bmc_s,
            mmc_is_proxy=True,
            basis=DEFAULT_HEADLINE_STAKING_BASIS,
            total_capital=1000.0,
            era_dates=dates,
        )
        sens_df = sens_res["sensitivities_df"]
        self.assertEqual(len(sens_df), 5)
        corr_impact = float(sens_df.loc[sens_df["lever"].str.contains("CORR"), "end_wallet_impact_gbp"].to_numpy()[0])
        self.assertGreater(corr_impact, 0.0)

        visual_utils.plot_staking_sizing_and_sensitivity_dashboard(
            sizing_res, rare_res, sens_res, variant_name="Winner [Tuned]"
        )
        self.assertEqual(mock_show.call_count, 3)

    @patch("matplotlib.pyplot.show")
    def test_notebook_additional_cells_execute_cleanly_end_to_end(self, mock_show: object) -> None:
        """Execute the exact Additional A, B, and C cells from all four Unity notebooks on a synthetic namespace."""
        winner_s, bmc_s, bench_s, dates = make_synthetic_era_corrs(n_eras=48, seed=53)
        churn_s = pd.Series(np.full(len(winner_s), 0.11, dtype=np.float64), index=winner_s.index)
        mc_win = utils.simulate_stake_pnl_monte_carlo(
            winner_s, per_era_mmc=bmc_s, mmc_is_proxy=True, n_sims=40, block_size=6, random_state=42, sampling_method="stratified"
        )

        for nb_name, results_var in (
            ("baseline_unity.ipynb", "baseline_results"),
            ("lightgbm_unity.ipynb", "model_results"),
            ("minirocket_unity.ipynb", "model_results"),
            ("dl_unity.ipynb", "model_results"),
        ):
            nb = json.loads((NOTEBOOKS_DIR / nb_name).read_text(encoding="utf-8"))
            target_sources = []
            for marker in (
                "compute_turbulence_regime_analysis(",
                "compute_tail_risk_and_stress_suite(",
                "optimize_stake_fraction(",
            ):
                matches = [
                    "".join(c["source"])
                    for c in nb["cells"]
                    if c["cell_type"] == "code" and marker in "".join(c["source"])
                ]
                self.assertEqual(len(matches), 1, f"{nb_name} missing unique cell for {marker}")
                target_sources.append(matches[0])

            ns = {
                "gc": gc,
                "pd": pd,
                "np": np,
                "best_variant_name": "Winner [Tuned]",
                "comparison_df": pd.DataFrame(
                    {"variant": ["Winner [Tuned]", "v6 Benchmark Ceiling [Empirical]"]}
                ),
                results_var: {
                    "Winner [Tuned]": {"validation_era_corrs": winner_s},
                    "v6 Benchmark Ceiling [Empirical]": {"validation_era_corrs": bench_s},
                },
                "variant_era_mmc_by_variant": {"Winner [Tuned]": bmc_s},
                "mc_risk_by_variant": {"Winner [Tuned]": mc_win},
                "v6_contrib_info": {"mmc_is_proxy": True},
                "live_scenarios_by_variant": {},
                "staking_is_proxy": True,
                "winner_churn_series": churn_s,
                "val_era_dates": dates,
                "random_state": 42,
                "results_dir": Path("."),
                "timestamp": "20261202",
                "experiment_name": "smoke",
                "save_plots": False,
                "DEFAULT_HEADLINE_STAKING_BASIS": DEFAULT_HEADLINE_STAKING_BASIS,
                "STAKING_BASIS_SCORE_ONLY": STAKING_BASIS_SCORE_ONLY,
                "is_extreme_unit_test_bound": utils.is_extreme_unit_test_bound,
                "display_compact_dataframe": utils.display_compact_dataframe,
                "compute_r1399_churn_retention": utils.compute_r1399_churn_retention,
                "compute_turbulence_regime_analysis": quant_utils.compute_turbulence_regime_analysis,
                "plot_turbulence_regime_dashboard": visual_utils.plot_turbulence_regime_dashboard,
                "compute_tail_risk_and_stress_suite": quant_utils.compute_tail_risk_and_stress_suite,
                "plot_tail_risk_and_stress_dashboard": visual_utils.plot_tail_risk_and_stress_dashboard,
                "optimize_stake_fraction": quant_utils.optimize_stake_fraction,
                "estimate_rare_drawdown_importance_sampling": quant_utils.estimate_rare_drawdown_importance_sampling,
                "compute_staking_sensitivities": quant_utils.compute_staking_sensitivities,
                "plot_staking_sizing_and_sensitivity_dashboard": visual_utils.plot_staking_sizing_and_sensitivity_dashboard,
            }
            for cell_src in target_sources:
                exec(compile(cell_src, f"{nb_name}:additional", "exec"), ns)

        self.assertEqual(mock_show.call_count, 12)

    @patch("matplotlib.pyplot.show")
    def test_markov_causal_regimes_alpha_beta_diversification_and_stability(self, mock_show: object) -> None:
        """Verify Markov transition row-sums, causal vs ex-post regimes, OLS alpha/beta recovery, diversification, and stability."""
        rng = np.random.default_rng(123)
        n = 120
        idx = np.arange(1000, 1000 + n)
        dates = pd.Series(pd.date_range("2021-01-01", periods=n, freq="W-FRI"), index=idx)
        bench = pd.Series(0.015 + rng.normal(0.0, 0.015, size=n), index=idx, dtype=np.float64)
        model_a = pd.Series(0.008 + 0.60 * bench.to_numpy() + rng.normal(0.0, 0.005, size=n), index=idx, dtype=np.float64)
        model_b = pd.Series(0.010 + rng.normal(0.0, 0.012, size=n), index=idx, dtype=np.float64)

        turb_causal = quant_utils.compute_turbulence_regime_analysis(
            {"ModelA": model_a, "ModelB": model_b},
            primary_variant="ModelA",
            benchmark_era_corrs=bench,
            era_dates=dates,
            basis=STAKING_BASIS_SCORE_ONLY,
            regime_mode="causal_expanding",
            causal_min_history=20,
        )
        self.assertIn("causal_expanding", turb_causal["regime_mode"])
        mk = turb_causal["markov_transitions"]
        p_mat = mk["transition_matrix_df"].to_numpy(dtype=np.float64)
        p12_mat = mk["transition_p12_df"].to_numpy(dtype=np.float64)
        self.assertTrue(np.allclose(p_mat.sum(axis=1), 1.0, atol=0.01))
        self.assertTrue(np.allclose(p12_mat.sum(axis=1), 1.0, atol=0.01))
        self.assertGreaterEqual(float(mk["expected_stress_duration_eras"]), 1.0)

        ab = quant_utils.compute_benchmark_alpha_beta(model_a, bench, rolling_window=26)
        self.assertAlmostEqual(float(ab["alpha"]), 0.008, delta=0.003)
        self.assertAlmostEqual(float(ab["beta"]), 0.60, delta=0.12)
        self.assertEqual(ab["verdict"], "TRUE_ALPHA")

        div = quant_utils.compute_cross_model_diversification(
            {"ModelA": model_a, "ModelB": model_b}, regime_labels=turb_causal["regime_labels"]
        )
        self.assertEqual(div["all_era_corr_matrix"].shape, (2, 2))
        self.assertGreater(float(div["blend_summary"]["equal_weight_sharpe"]), 0.0)

        stab_good = quant_utils.compute_forward_stability_report(model_a, train_cv_sharpe=1.5)
        self.assertEqual(stab_good["verdict"], "STABLE")
        decayed = pd.Series(np.concatenate([np.full(60, 0.02), np.full(60, -0.01)]), index=idx)
        stab_bad = quant_utils.compute_forward_stability_report(decayed, train_cv_sharpe=2.0)
        self.assertEqual(stab_bad["verdict"], "OVERFIT_OR_DECAYED")

        visual_utils.plot_quant_alpha_regime_stability_dashboard(
            markov_result=mk, alpha_beta_result=ab, diversification_result=div, stability_result=stab_good, variant_name="ModelA"
        )
        self.assertEqual(mock_show.call_count, 1)

    def test_find_lowest_correlation_pair_on_3x3_matrix(self) -> None:
        corr_matrix = pd.DataFrame(
            [[1.0, 0.85, 0.20], [0.85, 1.0, 0.55], [0.20, 0.55, 1.0]],
            index=["ModelA", "ModelB", "ModelC"],
            columns=["ModelA", "ModelB", "ModelC"],
        )
        pair, lowest_corr = quant_utils.find_lowest_correlation_pair(corr_matrix)
        self.assertEqual(pair, ("ModelA", "ModelC"))
        self.assertAlmostEqual(lowest_corr, 0.20, places=6)

    def test_compute_regime_structural_break_detects_step_and_respects_explicit_break(self) -> None:
        rng = np.random.default_rng(17)
        eras = np.arange(900, 980)
        bench = pd.Series(np.full(len(eras), 0.025) + rng.normal(0.0, 0.004, size=len(eras)), index=eras)
        gap_step = np.concatenate([
            np.full(40, -0.015) + rng.normal(0.0, 0.004, size=40),
            np.full(40, +0.015) + rng.normal(0.0, 0.004, size=40),
        ])
        model = pd.Series(bench.to_numpy(dtype=np.float64) + gap_step, index=eras)
        dates = pd.Series(pd.date_range("2022-01-01", periods=len(eras), freq="7D").strftime("%Y-%m-%d"), index=eras)

        res_auto = quant_utils.compute_regime_structural_break(model, bench, era_dates=dates, rolling_window=10)
        self.assertEqual(res_auto["break_mode"], "auto_sup_wald")
        self.assertTrue(935 <= int(res_auto["break_era"]) <= 945)
        self.assertGreater(float(res_auto["delta_mean"]), 0.020)
        self.assertLess(float(res_auto["p_value"]), 0.01)
        self.assertLess(float(res_auto["ci_low"]), float(res_auto["delta_mean"]))
        self.assertGreater(float(res_auto["ci_high"]), float(res_auto["delta_mean"]))
        self.assertFalse(res_auto["checkpoints_df"].empty)

        res_explicit = quant_utils.compute_regime_structural_break(model, break_era=940, rolling_window=10)
        self.assertEqual(res_explicit["break_mode"], "explicit")
        self.assertEqual(int(res_explicit["break_era"]), 940)
        self.assertFalse(res_explicit["has_benchmark"])

        short_res = quant_utils.compute_regime_structural_break(pd.Series([0.01, 0.02, 0.03], index=[1, 2, 3]))
        self.assertEqual(short_res["break_mode"], "insufficient_data")


if __name__ == "__main__":
    unittest.main()
