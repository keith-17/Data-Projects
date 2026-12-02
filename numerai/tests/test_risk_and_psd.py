"""Unit tests for risk_utils, PSD covariance/correlation helpers, era_gauss, FNC unblocking, and MC precision."""

from __future__ import annotations

import gc
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")

from _fixtures import NOTEBOOKS_DIR, make_synthetic_numerai_panel
import afml_utils
import baseline_utils
import risk_utils
import utils
from config import DEFAULT_HEADLINE_STAKING_BASIS, STAKING_BASIS_SCORE_ONLY


def _make_synthetic_era_corrs(n_eras: int = 80, seed: int = 17) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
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


class TestEraGaussAndPSDHelpers(unittest.TestCase):
    """Test Item 2 (Bullets 1 & 2): Gaussian rank transform and PSD correlation / Ledoit-Wolf covariance."""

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
        # Classic non-PSD 3x3 correlation matrix (high (0,1) & (1,2) with low (0,2))
        bad_corr = np.array(
            [
                [1.0, 0.9, 0.1],
                [0.9, 1.0, 0.8],
                [0.1, 0.8, 1.0],
            ],
            dtype=np.float64,
        )
        fixed_df, info = afml_utils.ensure_psd_correlation_matrix(bad_corr)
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
        fixed_good, info_good = afml_utils.ensure_psd_correlation_matrix(good_corr)
        self.assertTrue(info_good["was_psd"])
        np.testing.assert_allclose(fixed_good.to_numpy(dtype=np.float64), good_corr, atol=1e-10)

    def test_estimate_shrunk_psd_covariance_and_onc_psd_guard(self) -> None:
        rng = np.random.default_rng(19)
        returns_df = pd.DataFrame(
            rng.normal(0.0, 0.02, size=(12, 18)),
            columns=[f"m_{i}" for i in range(18)],
        )
        lw_res = afml_utils.estimate_shrunk_psd_covariance(returns_df)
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
        onc_res = afml_utils.compute_onc_clusters(non_psd, random_state=42)
        self.assertIn("corr_was_psd", onc_res)
        self.assertFalse(onc_res["corr_was_psd"])
        self.assertGreaterEqual(onc_res["n_clusters"], 1)


class TestFNCUnblockingAndStakingUpgrades(unittest.TestCase):
    """Test Bonus 1 (FNC unblocking + chunked aggregator) and staking friction/cash-buffer/MCSE upgrades."""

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
        winner_s, bmc_s, _, dates = _make_synthetic_era_corrs(n_eras=60, seed=31)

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
    """Test Items 1 & 3 in src/risk_utils.py: churn, Kadane, turbulence, tail/stress, sizing, IS, sensitivities."""

    def test_prediction_churn_zero_vs_flipped(self) -> None:
        tickers = np.tile(np.array([f"T{i:02d}" for i in range(40)]), 4)
        eras = np.repeat(np.arange(101, 105, dtype=np.int32), 40)
        base_signal = np.linspace(0.0, 1.0, 40)

        preds_const = np.tile(base_signal, 4)
        ch_zero = risk_utils.compute_per_era_prediction_churn(preds_const, eras, tickers)
        self.assertIsInstance(ch_zero, pd.Series)
        self.assertEqual(len(ch_zero.dropna()), 4)
        self.assertAlmostEqual(float(ch_zero.dropna().mean()), 0.0, places=4)
        self.assertAlmostEqual(float(utils.compute_r1399_churn_retention(ch_zero.dropna()).mean()), 1.0, places=4)

        preds_flip = np.concatenate([base_signal, 1.0 - base_signal, base_signal, 1.0 - base_signal])
        ch_flip = risk_utils.compute_per_era_prediction_churn(preds_flip, eras, tickers)
        self.assertAlmostEqual(float(ch_flip.loc[ch_flip.index > 101].mean()), 1.0, places=4)
        self.assertLess(float(utils.compute_r1399_churn_retention(ch_flip.loc[ch_flip.index > 101]).mean()), 0.1)

    def test_kadane_worst_burn_streak_exact_match(self) -> None:
        rets = pd.Series([0.02, 0.01, -0.04, -0.05, -0.02, 0.03, -0.01], index=[10, 11, 12, 13, 14, 15, 16])
        res = risk_utils.compute_worst_burn_streak_kadane(rets)
        self.assertTrue(res["has_losing_streak"])
        self.assertEqual(res["start_era"], 12)
        self.assertEqual(res["end_era"], 14)
        self.assertEqual(res["streak_len_eras"], 3)
        self.assertAlmostEqual(res["cumulative_loss"], -0.11, places=5)

    @patch("matplotlib.pyplot.show")
    def test_turbulence_tail_stress_and_sizing_dashboards(self, mock_show: object) -> None:
        winner_s, bmc_s, bench_s, dates = _make_synthetic_era_corrs(n_eras=72, seed=41)
        rng = np.random.default_rng(42)
        noise_s = pd.Series(rng.normal(0.0, 0.012, size=len(winner_s)), index=winner_s.index, name="noise")

        # 1. Turbulence Regime Analysis + Dashboard
        turb = risk_utils.compute_turbulence_regime_analysis(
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
        risk_utils.plot_turbulence_regime_dashboard(turb, primary_variant="Winner [Tuned]")

        # 2. Fat-Tail Risk (VaR/CVaR) + Kadane + Liquidity-Drought Stress Suite + Dashboard
        tail_res = risk_utils.compute_tail_risk_and_stress_suite(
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
        risk_utils.plot_tail_risk_and_stress_dashboard(tail_res, variant_name="Winner [Tuned]", era_dates=dates)

        # 3. Cash-Buffer Stake Sizing + Rare-Crash Importance Sampling + P&L Sensitivities + Dashboard
        sizing_res = risk_utils.optimize_stake_fraction(
            winner_s,
            per_era_mmc=bmc_s,
            mmc_is_proxy=True,
            basis=DEFAULT_HEADLINE_STAKING_BASIS,
            total_capital=1000.0,
            era_dates=dates,
        )
        self.assertFalse(sizing_res["sizing_grid_df"].empty)
        self.assertGreaterEqual(sizing_res["recommended_fraction"], 0.05)
        self.assertLessEqual(sizing_res["recommended_fraction"], sizing_res["full_kelly_fraction"] + 1e-9)

        rare_res = risk_utils.estimate_rare_drawdown_importance_sampling(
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

        sens_res = risk_utils.compute_staking_sensitivities(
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

        risk_utils.plot_staking_sizing_and_sensitivity_dashboard(
            sizing_res, rare_res, sens_res, variant_name="Winner [Tuned]"
        )
        self.assertEqual(mock_show.call_count, 3)

    @patch("matplotlib.pyplot.show")
    def test_notebook_additional_cells_execute_cleanly_end_to_end(self, mock_show: object) -> None:
        """Execute the exact Additional A, B, and C cells from all three Unity notebooks on a synthetic namespace."""
        winner_s, bmc_s, bench_s, dates = _make_synthetic_era_corrs(n_eras=48, seed=53)
        churn_s = pd.Series(np.full(len(winner_s), 0.11, dtype=np.float64), index=winner_s.index)
        mc_win = utils.simulate_stake_pnl_monte_carlo(
            winner_s, per_era_mmc=bmc_s, mmc_is_proxy=True, n_sims=40, block_size=6, random_state=42, sampling_method="stratified"
        )

        for nb_name, results_var in (
            ("baseline_unity.ipynb", "baseline_results"),
            ("lightgbm_unity.ipynb", "model_results"),
            ("minirocket_unity.ipynb", "model_results"),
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
                "compute_turbulence_regime_analysis": risk_utils.compute_turbulence_regime_analysis,
                "plot_turbulence_regime_dashboard": risk_utils.plot_turbulence_regime_dashboard,
                "compute_tail_risk_and_stress_suite": risk_utils.compute_tail_risk_and_stress_suite,
                "plot_tail_risk_and_stress_dashboard": risk_utils.plot_tail_risk_and_stress_dashboard,
                "optimize_stake_fraction": risk_utils.optimize_stake_fraction,
                "estimate_rare_drawdown_importance_sampling": risk_utils.estimate_rare_drawdown_importance_sampling,
                "compute_staking_sensitivities": risk_utils.compute_staking_sensitivities,
                "plot_staking_sizing_and_sensitivity_dashboard": risk_utils.plot_staking_sizing_and_sensitivity_dashboard,
            }
            for cell_src in target_sources:
                exec(compile(cell_src, f"{nb_name}:additional", "exec"), ns)

        self.assertEqual(mock_show.call_count, 9)


if __name__ == "__main__":
    unittest.main()
