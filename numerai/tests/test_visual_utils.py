"""Unit tests for src/visual_utils.py (pure 3-row DataFrame overview/style helpers, paired With/Without Oracle plots, Executive Overview)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import _fixtures  # noqa: F401  (ensures src/ is on sys.path)
import utils
import visual_utils
from visual_utils import (
    add_overview_plot_styles,
    add_stress_scenario_colors,
    build_executive_overview_df,
    extract_baseline_overview_df,
    extract_prior_overview_df,
    prepare_comparison_master_df,
    select_tail_risk_series,
)


class TestVisualMasterDataFrameHelpers(unittest.TestCase):
    """Verify pure DataFrame-in -> DataFrame-out helpers in src/visual_utils.py on tiny 3-row dummy DataFrames."""

    def tearDown(self) -> None:
        plt.close("all")

    def test_prepare_comparison_master_and_overview_pipeline_on_3_rows(self) -> None:
        comparison_df = pd.DataFrame({
            "variant": ["RandomShuffle [Noise Floor]", "LightGBM [Default]", "LightGBM [Tuned]"],
            "validation_corr": [0.0002, 0.0233, 0.0250],
            "end_capital": [990.0, 1210.0, 1464.1],
            "n_validation_eras": [104.0, 104.0, 208.0],
        })
        original_snapshot = comparison_df.copy()

        master_df = prepare_comparison_master_df(comparison_df)
        pd.testing.assert_frame_equal(comparison_df, original_snapshot)
        self.assertAlmostEqual(float(master_df.loc[1, "cagr_pct"]), 10.0, places=1)
        self.assertAlmostEqual(float(master_df.loc[2, "cagr_pct"]), 10.0, places=1)

        baseline_df = extract_baseline_overview_df(master_df, best_variant_name="LightGBM [Tuned]")
        self.assertEqual(len(baseline_df), 2)
        self.assertEqual(baseline_df["tier"].tolist(), ["Baseline", "Baseline"])

        prior_df = pd.DataFrame({
            "model_tag": ["baselines", "dl"],
            "variant": ["Ridge [WF]", "ResNet [Default]"],
            "validation_corr": [0.0164, 0.0242],
            "cagr_pct": [6.5, 11.2],
            "end_capital": [1600.0, 2250.0],
            "is_legacy_basis": [False, True],
        })
        prior_overview_df = extract_prior_overview_df(prior_df, model_tag="lightgbm")
        self.assertEqual(prior_overview_df["tier"].tolist(), ["Baseline", "Best Before"])
        self.assertTrue(prior_overview_df["label"].str.endswith(" *").to_numpy()[1])

        styled_df = build_executive_overview_df(
            comparison_df,
            best_variant_name="LightGBM [Tuned]",
            model_tag="lightgbm",
            prior_df=prior_df,
        )
        self.assertIn("Current Winner", styled_df["tier"].tolist())
        self.assertIn("Risk-Free Cash", styled_df["tier"].tolist())
        winner_styles = styled_df.loc[styled_df["tier"] == "Current Winner"]
        self.assertEqual(winner_styles["edge_color"].tolist(), ["#0f172a"])
        self.assertEqual(winner_styles["linewidth"].tolist(), [2.0])

    def test_add_overview_plot_styles_is_pure_on_3_rows(self) -> None:
        overview_df = pd.DataFrame({
            "tier": ["Baseline", "Current Winner", "Risk-Free Cash"],
            "label": ["Base", "Winner", "Cash"],
            "validation_corr": [0.01, 0.02, np.nan],
            "cagr_pct": [2.0, 12.0, 4.0],
            "end_capital": [1100.0, 2100.0, 1300.0],
        })
        original_snapshot = overview_df.copy()
        styled = add_overview_plot_styles(overview_df)
        pd.testing.assert_frame_equal(overview_df, original_snapshot)
        self.assertAlmostEqual(float(styled.loc[2, "corr_bar_value"]), 0.0)
        self.assertEqual(styled["linewidth"].tolist(), [0.0, 2.0, 0.0])

    def test_tail_risk_selection_and_stress_colors_on_3_rows(self) -> None:
        tail_df = pd.DataFrame({
            "confidence_pct": [95.0, 98.0, 99.0],
            "student_t_var_gbp": [-20.0, -35.0, -50.0],
        })
        row_98 = select_tail_risk_series(tail_df, 98.0)
        self.assertAlmostEqual(float(row_98.loc["student_t_var_gbp"]), -35.0)

        stress_df = pd.DataFrame({
            "scenario": ["Base", "Drought", "Crash"],
            "end_capital_gbp": [1200.0, 800.0, 500.0],
            "total_return_pct": [20.0, -20.0, -50.0],
        })
        original_snapshot = stress_df.copy()
        colored = add_stress_scenario_colors(stress_df, start_capital=1000.0)
        pd.testing.assert_frame_equal(stress_df, original_snapshot)
        self.assertEqual(colored["bar_color"].tolist(), ["#15803d", "#d97706", "#dc2626"])

    def test_paired_with_without_oracle_plots_and_executive_overview_offline(self) -> None:
        """Exercise paired With/Without Oracle plots, offline NumerAPI fallback, Executive Overview, Decision Card, and JSON export."""
        rng = np.random.default_rng(88)
        idx = np.arange(1000, 1036)
        dates = pd.Series(pd.date_range("2022-01-07", periods=len(idx), freq="W-FRI"), index=idx)
        m_corrs = pd.Series(0.014 + rng.normal(0.0, 0.010, size=len(idx)), index=idx, dtype=np.float64)
        b_corrs = pd.Series(0.022 + rng.normal(0.0, 0.012, size=len(idx)), index=idx, dtype=np.float64)
        n_corrs = pd.Series(rng.normal(0.0, 0.010, size=len(idx)), index=idx, dtype=np.float64)
        o_corrs = pd.Series(np.full(len(idx), 0.99, dtype=np.float64), index=idx, dtype=np.float64)
        ao_corrs = pd.Series(np.full(len(idx), -0.99, dtype=np.float64), index=idx, dtype=np.float64)

        results_map = {
            "Winner [Tuned]": {"validation_era_corrs": m_corrs, "validation_sharpe": 1.2},
            "v6 Benchmark Ceiling [Empirical]": {"validation_era_corrs": b_corrs, "validation_sharpe": 1.7},
            "RandomShuffle [Noise Floor]": {"validation_era_corrs": n_corrs, "validation_sharpe": 0.0},
            "Oracle Ceiling [Upper Bound]": {"validation_era_corrs": o_corrs, "validation_sharpe": 99.0},
            "Anti-Oracle [Lower Bound]": {"validation_era_corrs": ao_corrs, "validation_sharpe": -99.0},
        }
        comp_df = pd.DataFrame([
            {
                "variant": k,
                "validation_corr": round(float(v["validation_era_corrs"].mean()), 4),
                "validation_sharpe": v["validation_sharpe"],
                "validation_lo_sharpe": v["validation_sharpe"] * 0.8,
                "validation_psr": 0.95,
                "validation_psr_lo": 0.92,
                "validation_dsr": 0.90,
                "validation_dsr_lo": 0.88,
                "train_corr": 0.02,
                "corr_gap": 0.005,
                "tuw_max_eras": 6,
                "sanity_status": "OK",
            }
            for k, v in results_map.items()
        ])
        comp_df, stake_map, _, _ = utils.enrich_comparison_with_staking_basis(
            comp_df, results_map, best_variant_name="Winner [Tuned]", val_era_dates=dates, n_perm=0, verbose=False
        )
        cfg_off = utils.fetch_live_numerai_round_config(allow_network=False)
        lb_off = utils.fetch_live_numerai_leaderboard_snapshot(allow_network=False)
        self.assertEqual(cfg_off["source"], "offline_fallback")
        self.assertEqual(lb_off["source"], "offline_fallback")

        with patch("matplotlib.pyplot.show") as mock_show, tempfile.TemporaryDirectory() as tmp_dir:
            json_path = utils.export_winner_scorecard_json(
                comp_df, best_variant_name="Winner [Tuned]", model_tag="lgbm", output_dir=tmp_dir
            )
            payload = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertIsNotNone(payload["live_round_return_pct"])
            self.assertIsNotNone(payload["live_round_profit_gbp"])
            self.assertNotEqual(payload["live_rounds_span"], "N/A")
            self.assertIsNotNone(payload["cagr_pct"])
            self.assertIsNotNone(payload["excess_over_risk_free_gbp"])
            self.assertLessEqual(abs(float(payload["live_round_12e_corr"])), 1.0)

            ov_df = visual_utils.plot_executive_overview_comparison(
                comp_df,
                best_variant_name="Winner [Tuned]",
                model_tag="lgbm",
                results_root=Path(tmp_dir),
                live_round_config=cfg_off,
                live_leaderboard_snapshot=lb_off,
                allow_network=False,
            )
            self.assertFalse(ov_df.empty)
            card = utils.build_executive_decision_card(
                comp_df,
                best_variant_name="Winner [Tuned]",
                winner_pnl=stake_map["Winner [Tuned]"],
                live_round_config=cfg_off,
                verbose=False,
            )
            self.assertIn(card["verdict"], ("GO (STAKABLE CANDIDATE)", "CAUTION (REVIEW BEFORE STAKING)", "NO-GO"))

            visual_utils.plot_cumulative_validation_corr(results_map, best_variant_name="Winner [Tuned]", era_dates=dates, paired_oracles=True)
            visual_utils.plot_rolling_validation_corr(
                m_corrs,
                window=8,
                comparison_corrs={"v6 Benchmark Ceiling [Empirical]": b_corrs},
                oracle_corrs={"Oracle Ceiling [Upper Bound]": o_corrs, "Anti-Oracle [Lower Bound]": ao_corrs},
                era_dates=dates,
                paired_oracles=True,
            )
            visual_utils.plot_reference_ladder_pnl_overlay(stake_map, best_variant_name="Winner [Tuned]", era_dates=dates, paired_oracles=True)
            visual_utils.plot_per_era_returns_overlay(stake_map, best_variant_name="Winner [Tuned]", era_dates=dates, paired_oracles=True)
            self.assertEqual(mock_show.call_count, 5)


if __name__ == "__main__":
    unittest.main()
