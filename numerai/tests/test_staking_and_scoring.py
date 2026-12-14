"""Acceptance and unit tests for one-wallet staking simulator, drawdown math, plots, and versioned candidate scoring."""

from __future__ import annotations

import ast
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from typing import List
from unittest.mock import MagicMock, patch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from baseline_utils import (
    KalmanFilter,
    RandomShuffle,
    RidgeBaseline,
    SingleBestFeature,
    _generate_ar1_era_corrs,
    evaluate_calibrated_sanity_bounds,
    evaluate_oracle_sanity_bounds,
    evaluate_v6_benchmark_bounds,
)
import config
import utils
import visual_utils
from utils import (
    compute_r1399_churn_retention,
    compute_versioned_candidate_score,
    evaluate_numerai_predictions,
    make_candidate_scorer,
    plot_stake_pnl_dashboard,
    plot_stake_pnl_monte_carlo,
    simulate_stake_pnl,
)


def _collect_nested_callables_and_lambdas(py_file: Path) -> List[str]:
    """Return AST violation strings for any nested `def`/`class` inside a function or any `lambda` in `py_file`."""
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    violations: List[str] = []
    stack: List[tuple[ast.AST, bool, str]] = [(tree, False, "")]
    while stack:
        node, inside_function, owner_name = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if inside_function:
                violations.append(f"{py_file.name}:{node.lineno} nested def '{node.name}' inside '{owner_name}'")
            for child in ast.iter_child_nodes(node):
                stack.append((child, True, node.name))
        elif isinstance(node, ast.ClassDef):
            if inside_function:
                violations.append(f"{py_file.name}:{node.lineno} nested class '{node.name}' inside '{owner_name}'")
            for child in ast.iter_child_nodes(node):
                stack.append((child, inside_function, owner_name))
        elif isinstance(node, ast.Lambda):
            violations.append(f"{py_file.name}:{node.lineno} anonymous lambda inside '{owner_name or '<module>'}'")
            for child in ast.iter_child_nodes(node):
                stack.append((child, inside_function, owner_name))
        else:
            for child in ast.iter_child_nodes(node):
                stack.append((child, inside_function, owner_name))
    return violations


def collect_in_function_imports(py_file: Path) -> List[str]:
    """Return AST violation strings for any `import` or `from ... import` placed inside a function."""
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    violations: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for child in ast.walk(node):
                if child is not node and isinstance(child, (ast.Import, ast.ImportFrom)):
                    violations.append(f"{py_file.name}:{child.lineno} in-function import inside '{node.name}'")
    return violations


class TestCodingStandards(unittest.TestCase):
    """Repository-wide static checks for .iloc, nested callables, lambdas, in-function imports, inplace=True, and records[0]."""

    def test_src_and_tests_coding_standards(self) -> None:
        for py_file in sorted((REPO_ROOT / "src").glob("*.py")):
            with self.subTest(src_file=py_file.name):
                txt = py_file.read_text(encoding="utf-8")
                self.assertNotIn(".iloc", txt, f"Forbidden .iloc found in {py_file}")
                self.assertNotIn("inplace=True", txt, f"Forbidden inplace=True found in {py_file}")
                self.assertNotIn('records")[0]', txt, f"Forbidden records[0] indexing found in {py_file}")
                self.assertNotIn("records')[0]", txt, f"Forbidden records[0] indexing found in {py_file}")
                violations = _collect_nested_callables_and_lambdas(py_file)
                self.assertEqual(violations, [], f"Nested functions/classes/lambdas found in {py_file.name}")
                import_violations = collect_in_function_imports(py_file)
                self.assertEqual(import_violations, [], f"In-function imports found in {py_file.name}")

        for py_file in sorted((REPO_ROOT / "tests").glob("*.py")):
            with self.subTest(test_file=py_file.name):
                violations = _collect_nested_callables_and_lambdas(py_file)
                self.assertEqual(violations, [], f"Nested functions/classes/lambdas found in {py_file.name}")
                import_violations = collect_in_function_imports(py_file)
                self.assertEqual(import_violations, [], f"In-function imports found in {py_file.name}")

    def test_notebooks_coding_standards(self) -> None:
        for nb_file in sorted((REPO_ROOT / "notebooks").glob("*.ipynb")):
            nb = json.loads(nb_file.read_text(encoding="utf-8"))
            for idx, cell in enumerate(nb["cells"]):
                if cell["cell_type"] != "code":
                    continue
                with self.subTest(notebook=nb_file.name, cell=idx):
                    src = "".join(cell.get("source", []))
                    self.assertNotIn(".iloc", src, f"Forbidden .iloc in {nb_file.name} cell {idx}")
                    self.assertIsNone(
                        re.search(r"^\s*(async\s+)?def\s+", src, flags=re.M),
                        f"Forbidden def in {nb_file.name} cell {idx}",
                    )
                    cleaned_src = "\n".join(line for line in src.splitlines() if not line.lstrip().startswith(("%", "!")))
                    if cleaned_src.strip():
                        cell_tree = ast.parse(cleaned_src, filename=f"{nb_file.name}:cell_{idx}")
                        lambdas = [n.lineno for n in ast.walk(cell_tree) if isinstance(n, ast.Lambda)]
                        self.assertEqual(lambdas, [], f"Forbidden lambda in {nb_file.name} cell {idx} lines {lambdas}")
                    if idx > 1:
                        self.assertIsNone(
                            re.search(r"^\s*(import\s+|from\s+\S+\s+import\s+)", src, flags=re.M),
                            f"Mid-notebook import in {nb_file.name} cell {idx}",
                        )


class TestStakingSimulatorAndChurn(unittest.TestCase):
    """Unit and boundary tests for simulate_stake_pnl, R1399 churn, FX lag, and staking plots."""

    def tearDown(self) -> None:
        plt.close("all")

    def test_equity_and_drawdown_bounds(self) -> None:
        # Arrange
        extreme_burns = pd.Series(np.full(200, -0.5), index=np.arange(1000, 1200))
        wipe_then_boom = pd.Series(
            np.concatenate([np.full(100, -0.5), np.full(100, 0.5)]),
            index=np.arange(1000, 1200),
        )
        rng = np.random.default_rng(7)
        vol_corrs = pd.Series(rng.normal(0.005, 0.04, size=300), index=np.arange(900, 1200))

        # Act & Assert
        for mode in ("compound", "constant"):
            with self.subTest(staking_mode=mode):
                res = simulate_stake_pnl(extreme_burns, total_capital=1000.0, staking_mode=mode)
                eq = res["equity_curve"].to_numpy()
                self.assertTrue(np.all(eq >= 0.0), f"Negative equity in {mode}: min={eq.min()}")
                self.assertGreaterEqual(res["money_drawdown_pct"], -100.0)
                self.assertLessEqual(res["money_drawdown_pct"], 0.0)
                self.assertLessEqual(res["max_drawdown_gbp"], 0.0)

                res_vol = simulate_stake_pnl(vol_corrs, total_capital=1000.0, staking_mode=mode)
                self.assertTrue(np.all(res_vol["equity_curve"].to_numpy() >= 0.0))
                self.assertGreaterEqual(res_vol["money_drawdown_pct"], -100.0)
                self.assertLessEqual(res_vol["money_drawdown_pct"], 0.0)

        # Wiped-out constant wallet must stay at 0 even if positive returns follow
        res_wb = simulate_stake_pnl(wipe_then_boom, total_capital=1000.0, staking_mode="constant")
        self.assertTrue(np.all(res_wb["equity_curve"].to_numpy() >= 0.0))
        self.assertGreaterEqual(res_wb["money_drawdown_pct"], -100.0)
        self.assertLessEqual(res_wb["money_drawdown_pct"], 0.0)
        self.assertEqual(res_wb["end_capital"], 0.0)

    def test_simulate_stake_pnl_invalid_mode_and_boundary_inputs(self) -> None:
        corrs = pd.Series([0.01, 0.02], index=[1000, 1001])
        with self.assertRaises(ValueError):
            simulate_stake_pnl(corrs, total_capital=1000.0, staking_mode="martingale")

        # Zero-capital boundary
        res_zero = simulate_stake_pnl(corrs, total_capital=0.0, staking_mode="compound")
        self.assertEqual(res_zero["start_capital"], 0.0)
        self.assertEqual(res_zero["end_capital"], 0.0)
        self.assertEqual(res_zero["money_drawdown_pct"], 0.0)

        # Empty series boundary
        res_empty = simulate_stake_pnl(pd.Series(dtype=np.float64), total_capital=1000.0)
        self.assertEqual(res_empty["end_capital"], 1000.0)
        self.assertEqual(res_empty["total_return_pct"], 0.0)

    def test_constant_corr_single_digit_return(self) -> None:
        const_52_pre = pd.Series(np.full(52, 0.005), index=np.arange(1000, 1052))
        res_pre = simulate_stake_pnl(const_52_pre, total_capital=1000.0, staking_mode="compound")
        self.assertGreater(res_pre["total_return_pct"], 5.0)
        self.assertLess(res_pre["total_return_pct"], 10.0)
        self.assertEqual(res_pre["score_basis"], "CORR only (no True MMC / NMMC)")
        self.assertEqual(res_pre["mmc_status"], "missing")

        const_52_r1393 = pd.Series(np.full(52, 0.005), index=np.arange(1393, 1445))
        res_r1393 = simulate_stake_pnl(const_52_r1393, total_capital=1000.0, staking_mode="compound")
        self.assertGreater(res_r1393["total_return_pct"], 12.0)
        self.assertLess(res_r1393["total_return_pct"], 25.0)

    def test_compute_r1399_churn_retention_boundaries_and_types(self) -> None:
        # Scalar boundaries: <= 0.1 saturates at 1.0; non-finite falls back to 1.0
        self.assertAlmostEqual(compute_r1399_churn_retention(0.0), 1.0, places=12)
        self.assertAlmostEqual(compute_r1399_churn_retention(0.1), 1.0, places=12)
        self.assertAlmostEqual(compute_r1399_churn_retention(0.2), 2.0 / (1.0 + np.exp(1.0)), places=12)
        self.assertLess(compute_r1399_churn_retention(1.0), 1e-3)
        self.assertEqual(compute_r1399_churn_retention(np.nan), 1.0)
        self.assertEqual(compute_r1399_churn_retention(np.inf), 1.0)

        # Array & Series equivalence partitions
        arr = np.array([0.05, 0.2, np.nan], dtype=np.float64)
        arr_out = compute_r1399_churn_retention(arr)
        self.assertEqual(arr_out.shape, (3,))
        self.assertAlmostEqual(arr_out[0], 1.0, places=12)
        self.assertAlmostEqual(arr_out[1], 2.0 / (1.0 + np.exp(1.0)), places=12)
        self.assertEqual(arr_out[2], 1.0)

        ser = pd.Series([0.05, 0.2, np.nan], index=["a", "b", "c"])
        ser_out = compute_r1399_churn_retention(ser)
        self.assertEqual(list(ser_out.index), ["a", "b", "c"])
        np.testing.assert_allclose(ser_out.to_numpy(), arr_out, rtol=1e-12, atol=1e-12)

    def test_r1399_churn_and_nmr_gbp_separation(self) -> None:
        ret_02 = compute_r1399_churn_retention(0.2)
        mixed_eras = pd.Series([0.05, -0.05, 0.05, -0.05], index=[1395, 1396, 1399, 1400])
        rets_ch, _ = utils._compute_clipped_era_returns(mixed_eras, neutral_churn=0.2, payout_rule="auto")
        self.assertAlmostEqual(rets_ch.loc[1395], 0.40, places=12)
        self.assertAlmostEqual(rets_ch.loc[1396], -0.40, places=12)
        self.assertAlmostEqual(rets_ch.loc[1399], 0.40 * ret_02, places=12)
        self.assertAlmostEqual(rets_ch.loc[1400], -0.40, places=12)

        const_52_pre = pd.Series(np.full(52, 0.005), index=np.arange(1000, 1052))
        fx_series = pd.Series(np.linspace(10.0, 20.0, 52), index=np.arange(1000, 1052))
        res_fx = simulate_stake_pnl(const_52_pre, total_capital=1000.0, nmr_gbp_prices=fx_series)
        self.assertAlmostEqual(res_fx["start_nmr"], 100.0, places=9)
        self.assertGreater(res_fx["end_nmr"], 100.0)
        self.assertAlmostEqual(res_fx["end_capital"], res_fx["end_nmr"] * 20.0, places=6)

    @patch("matplotlib.pyplot.show")
    def test_one_wallet_plots(self, mock_show: MagicMock) -> None:
        rng = np.random.default_rng(11)
        vol_corrs = pd.Series(rng.normal(0.005, 0.03, size=120), index=np.arange(1000, 1120))
        dash_res = plot_stake_pnl_dashboard(vol_corrs, total_capital=1000.0, title="Test One-Wallet")
        self.assertNotIn("mean_ending_capital", dash_res)
        self.assertNotIn("window_outcomes_df", dash_res)

        mc_res = plot_stake_pnl_monte_carlo(vol_corrs, total_capital=1000.0, n_sims=50, title="Test One-Wallet MC")
        self.assertNotIn("window_mc_df", mc_res)
        self.assertEqual(len(mc_res["final_stakes"]), 50)
        self.assertEqual(mc_res["sim_equity_paths"].shape, (50, len(vol_corrs)))
        self.assertLess(float(np.min(mc_res["sim_equity_paths"] - mc_res["start_capital"])), 0.0)
        self.assertEqual(mock_show.call_count, 2)

    @patch("matplotlib.pyplot.show")
    def test_one_wallet_plots_forward_per_era_fnc_and_use_fnc_as_ncorr(self, mock_show: MagicMock) -> None:
        rng = np.random.default_rng(29)
        eras = np.arange(1000, 1080)
        per_era_corr = pd.Series(rng.normal(0.004, 0.020, size=len(eras)), index=eras)
        per_era_mmc = pd.Series(rng.normal(0.002, 0.015, size=len(eras)), index=eras)
        per_era_fnc = pd.Series(rng.normal(0.035, 0.018, size=len(eras)), index=eras)

        expected_dash_fnc = simulate_stake_pnl(
            per_era_corr,
            per_era_mmc=per_era_mmc,
            per_era_fnc=per_era_fnc,
            use_fnc_as_ncorr=True,
            mmc_is_proxy=True,
            total_capital=1000.0,
            concurrent_rounds=12.8,
        )
        dash_fnc = plot_stake_pnl_dashboard(
            per_era_corr,
            per_era_mmc=per_era_mmc,
            per_era_fnc=per_era_fnc,
            use_fnc_as_ncorr=True,
            mmc_is_proxy=True,
            conservative_pnl=expected_dash_fnc,
            total_capital=1000.0,
            concurrent_rounds=12.8,
            title="Test FNC Dashboard",
        )
        dash_no_fnc = plot_stake_pnl_dashboard(
            per_era_corr,
            per_era_mmc=per_era_mmc,
            per_era_fnc=per_era_fnc,
            use_fnc_as_ncorr=False,
            mmc_is_proxy=True,
            total_capital=1000.0,
            concurrent_rounds=12.8,
            title="Test No-FNC Dashboard",
        )
        self.assertAlmostEqual(float(dash_fnc["end_capital"]), float(expected_dash_fnc["end_capital"]), places=9)
        self.assertEqual(dash_fnc["score_basis"], expected_dash_fnc["score_basis"])
        pd.testing.assert_series_equal(dash_fnc["equity_curve"], expected_dash_fnc["equity_curve"])
        self.assertNotAlmostEqual(float(dash_fnc["end_capital"]), float(dash_no_fnc["end_capital"]), places=3)

        expected_mc_fnc = utils.simulate_stake_pnl_monte_carlo(
            per_era_corr,
            per_era_mmc=per_era_mmc,
            per_era_fnc=per_era_fnc,
            use_fnc_as_ncorr=True,
            mmc_is_proxy=True,
            total_capital=1000.0,
            concurrent_rounds=12.8,
            n_sims=40,
            random_state=42,
        )
        mc_fnc = plot_stake_pnl_monte_carlo(
            per_era_corr,
            per_era_mmc=per_era_mmc,
            per_era_fnc=per_era_fnc,
            use_fnc_as_ncorr=True,
            mmc_is_proxy=True,
            total_capital=1000.0,
            concurrent_rounds=12.8,
            n_sims=40,
            random_state=42,
            title="Test FNC MC",
        )
        mc_no_fnc = plot_stake_pnl_monte_carlo(
            per_era_corr,
            per_era_mmc=per_era_mmc,
            per_era_fnc=per_era_fnc,
            use_fnc_as_ncorr=False,
            mmc_is_proxy=True,
            total_capital=1000.0,
            concurrent_rounds=12.8,
            n_sims=40,
            random_state=42,
            title="Test No-FNC MC",
        )
        np.testing.assert_allclose(mc_fnc["final_stakes"], expected_mc_fnc["final_stakes"], rtol=1e-9, atol=1e-9)
        self.assertAlmostEqual(float(mc_fnc["mc_prob_profit_pct"]), float(expected_mc_fnc["mc_prob_profit_pct"]), places=9)
        self.assertEqual(mc_fnc["score_basis"], expected_mc_fnc["score_basis"])
        self.assertFalse(np.allclose(mc_fnc["final_stakes"], mc_no_fnc["final_stakes"]))
        self.assertEqual(mock_show.call_count, 4)

    def test_date_aware_r1393_unwind_drawdown_fx_lag_and_circular_mc(self) -> None:
        # 1. Date-aware R1393+ & R1399+ switching on v6.0 remapped sequential eras (< 1393!)
        remapped_corrs = pd.Series([0.05, 0.05, 0.05], index=[1230, 1245, 1247])
        era_dates = pd.Series(["2026-08-21", "2026-11-06", "2026-11-14"], index=[1230, 1245, 1247])
        rets_date, meta_date = utils._compute_clipped_era_returns(
            remapped_corrs,
            neutral_churn=0.2,
            payout_rule="auto",
            era_dates=era_dates,
        )
        self.assertEqual(meta_date["n_pre_1393_eras"], 1)
        self.assertEqual(meta_date["n_r1393_eras"], 2)
        self.assertEqual(meta_date["n_r1399_eras"], 1)
        self.assertAlmostEqual(rets_date.loc[1230], 0.15, places=12)
        self.assertAlmostEqual(rets_date.loc[1245], 0.40, places=12)
        self.assertAlmostEqual(rets_date.loc[1247], 0.40 * compute_r1399_churn_retention(0.2), places=12)

        # 2. Terminal unwind drawdown captured chronologically (burns then recovery during final 12 open rounds)
        tail_burn_then_recover = pd.Series(
            np.concatenate([np.full(12, 0.0), np.full(6, -0.33), np.full(6, 0.33)]),
            index=np.arange(1000, 1024),
        )
        res_unwind = simulate_stake_pnl(
            tail_burn_then_recover,
            total_capital=1000.0,
            concurrent_rounds=12,
            settlement_rounds=12,
            staking_mode="constant",
        )
        self.assertLess(res_unwind["money_drawdown_pct"], -15.0)

        # 3. Settlement-week FX conversion lag (round_pnls_gbp uses fx[t + settlement_rounds], not fx[t])
        const_corrs = pd.Series(np.full(20, 0.05), index=np.arange(1000, 1020))
        fx_step = pd.Series([10.0] * 12 + [30.0] * 8, index=np.arange(1000, 1020))
        res_fx_lag = simulate_stake_pnl(
            const_corrs,
            total_capital=1000.0,
            concurrent_rounds=12,
            settlement_rounds=12,
            staking_mode="constant",
            nmr_gbp_prices=fx_step,
        )
        expected_nmr_pnl_0 = (100.0 / 12.0) * (3.0 * 0.05)
        self.assertAlmostEqual(res_fx_lag["round_pnls_gbp"].loc[1000], expected_nmr_pnl_0 * 30.0, places=6)

        # 4. Circular block bootstrap default block_size=12
        mc_default = utils.simulate_stake_pnl_monte_carlo(
            pd.Series(np.random.default_rng(3).normal(0.01, 0.02, size=60), index=np.arange(1000, 1060)),
            n_sims=40,
        )
        self.assertEqual(mc_default["block_size"], 12)


class TestVersionedCandidateScoring(unittest.TestCase):
    """Unit, boundary, and mock-isolated tests for versioned candidate scoring."""

    def test_versioned_candidate_scoring_and_drawdown_split(self) -> None:
        s_a = pd.Series([0.006 - 0.02 / np.sqrt(2), 0.006 + 0.02 / np.sqrt(2)])
        s_b = pd.Series([0.005 - 0.005 / np.sqrt(2), 0.005 + 0.005 / np.sqrt(2)])
        v0_a, ver0_a, _ = compute_versioned_candidate_score(s_a, score_version="v0_default")
        v0_b, ver0_b, _ = compute_versioned_candidate_score(s_b, score_version="v0_default")
        v1_a, ver1_a, _ = compute_versioned_candidate_score(s_a, score_version="v1_skepta")
        v1_b, ver1_b, _ = compute_versioned_candidate_score(s_b, score_version="v1_skepta")
        self.assertEqual(ver0_a, "v0_default")
        self.assertEqual(ver0_b, "v0_default")
        self.assertAlmostEqual(v0_a, 0.006, places=12)
        self.assertAlmostEqual(v0_b, 0.005, places=12)
        self.assertGreater(v0_a, v0_b)
        self.assertEqual(ver1_a, "v1_skepta")
        self.assertEqual(ver1_b, "v1_skepta")
        self.assertAlmostEqual(v1_a, -0.004, places=12)
        self.assertAlmostEqual(v1_b, 0.0025, places=12)
        self.assertGreater(v1_b, v1_a)

        v2_fb, ver2_fb, fb_flag = compute_versioned_candidate_score(s_b, era_mmcs=None, score_version="v2_skepta_mmc")
        self.assertEqual(ver2_fb, "v1_skepta")
        self.assertTrue(fb_flag)
        self.assertAlmostEqual(v2_fb, v1_b, places=12)

        mmc_s = pd.Series([0.003, 0.003])
        v2_real, ver2_real, fb_flag2 = compute_versioned_candidate_score(s_b, era_mmcs=mmc_s, score_version="v2_skepta_mmc")
        self.assertEqual(ver2_real, "v2_skepta_mmc")
        self.assertFalse(fb_flag2)
        self.assertAlmostEqual(v2_real, 0.005 + 2.0 * 0.003 - 0.5 * 0.005, places=12)

        rng = np.random.default_rng(1)
        y_true = rng.choice([0.0, 0.25, 0.5, 0.75, 1.0], size=300)
        y_pred = y_true + rng.normal(0.0, 0.4, size=300)
        eras = np.repeat(np.arange(1000, 1010), 30)
        ev = evaluate_numerai_predictions(y_true, y_pred, eras=eras, verbose=False)
        self.assertIn("corr_drawdown", ev)
        self.assertNotIn("max_drawdown", ev)
        self.assertTrue(callable(make_candidate_scorer("v1_skepta")))

    def test_versioned_score_boundaries_and_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            compute_versioned_candidate_score([0.01, 0.02], score_version="v99_unknown")

        # Empty series boundary
        score_empty, ver_empty, fb_empty = compute_versioned_candidate_score([], score_version="v2_skepta_mmc")
        self.assertEqual(score_empty, 0.0)
        self.assertEqual(ver_empty, "v1_skepta")
        self.assertTrue(fb_empty)

        # Single-element boundary (std_corr == 0.0)
        score_one, ver_one, fb_one = compute_versioned_candidate_score([0.02], score_version="v1_skepta")
        self.assertAlmostEqual(score_one, 0.02, places=12)
        self.assertEqual(ver_one, "v1_skepta")
        self.assertFalse(fb_one)

        # Non-finite MMC falls back to v1_skepta
        score_inf, ver_inf, fb_inf = compute_versioned_candidate_score(
            [0.02, 0.02], era_mmcs=[np.nan, np.inf], score_version="v2_skepta_mmc"
        )
        self.assertAlmostEqual(score_inf, 0.02, places=12)
        self.assertEqual(ver_inf, "v1_skepta")
        self.assertTrue(fb_inf)

    @patch("utils.compute_per_era_spearman_corr")
    @patch("utils.compute_per_era_numerai_corr")
    def test_make_candidate_scorer_isolated_with_mock(
        self,
        mock_num_corr: MagicMock,
        mock_sp_corr: MagicMock,
    ) -> None:
        # Arrange
        era_series = pd.Series([0.01, 0.03], index=[1, 2], dtype=np.float64)
        mock_num_corr.return_value = era_series
        mock_sp_corr.return_value = era_series
        mock_est = MagicMock(spec=["predict"])
        mock_est.predict.return_value = np.array([0.4, 0.6, 0.5, 0.7])
        X_df = pd.DataFrame({"era": [1, 1, 2, 2], "f1": [0.1, 0.2, 0.3, 0.4]})
        y_arr = np.array([0.0, 1.0, 0.25, 0.75])

        # Act
        scorer = make_candidate_scorer("v1_skepta")
        score = scorer(mock_est, X_df, y_arr)

        # Assert
        mock_est.predict.assert_called_once()
        mock_num_corr.assert_called_once()
        mock_sp_corr.assert_called_once()
        expected = float(era_series.mean() - 0.5 * era_series.std(ddof=1))
        self.assertAlmostEqual(score, expected, places=12)

    def test_build_afml_diagnostics_df_applies_trials_matrix_to_default(self) -> None:
        rng = np.random.default_rng(7)
        eras = np.arange(1, 61)
        era_corrs = pd.Series(rng.normal(0.02, 0.03, size=60), index=eras)
        trials_mat = pd.DataFrame(
            {f"cand_{i}": rng.normal(0.01, 0.03, size=60) for i in range(10)},
            index=eras,
        )
        trial_srs = (trials_mat.mean(axis=0) / trials_mat.std(axis=0, ddof=1)).to_numpy()
        results_by_variant = {
            "LightGBM Regressor [Default]": {
                "validation_era_corrs": era_corrs,
                "validation_sharpe": float(era_corrs.mean() / era_corrs.std(ddof=1)),
                "corr_gap": 0.1861,
                "total_return_pct": 55.0,
            },
            "LightGBM Regressor [Tuned]": {
                "validation_era_corrs": era_corrs,
                "validation_sharpe": float(era_corrs.mean() / era_corrs.std(ddof=1)),
                "corr_gap": 0.031,
                "total_return_pct": 19.3,
            },
        }
        afml_df = utils.build_afml_diagnostics_df(
            results_by_variant,
            cv_trial_stats_by_baseline={
                "LightGBM Regressor": {"trial_srs": trial_srs, "trials_era_corrs_df": trials_mat}
            },
            random_state=42,
        )
        default_row = afml_df.set_index("variant").loc["LightGBM Regressor [Default]"]
        self.assertGreater(float(default_row["effective_n_trials_onc"]), 1.0)
        self.assertTrue(np.isfinite(float(default_row["pbo_cscv"])))
        self.assertTrue(bool(default_row["overfit_flag"]))
        self.assertLess(float(default_row["risk_adjusted_return_pct"]), 55.0)

    def test_simulate_stake_pnl_with_risk_diagnostics(self) -> None:
        era_corrs = pd.Series([0.02] * 24, index=np.arange(1, 25))
        pnl = utils.simulate_stake_pnl(
            era_corrs,
            risk_diagnostics={
                "hhi_pos": 0.02,
                "hhi_neg": 0.01,
                "strategy_fail_prob": 0.0,
                "tuw_max_years": 0.5,
                "lo_adjusted_sharpe": 0.44,
                "numerai_sharpe": 1.0,
                "dsr": 0.8,
                "pbo_cscv": 0.05,
                "corr_gap": 0.03,
            },
        )
        self.assertLess(pnl["afml_risk_multiplier"], 1.0)
        self.assertLess(pnl["risk_adjusted_return_pct"], pnl["total_return_pct"])

    def test_config_constants_reexported_consistently(self) -> None:

        self.assertEqual(config.CLASSIC_CONCURRENT_ROUNDS, 12)
        self.assertEqual(config.CLASSIC_SETTLEMENT_ROUNDS, 12)
        self.assertEqual(utils.CLASSIC_CONCURRENT_ROUNDS, config.CLASSIC_CONCURRENT_ROUNDS)
        self.assertEqual(utils.CLASSIC_SETTLEMENT_ROUNDS, config.CLASSIC_SETTLEMENT_ROUNDS)
        self.assertEqual(utils.R1393_START_ERA, config.R1393_START_ERA)

    def test_random_shuffle_estimator_modes_and_sklearn_params(self) -> None:

        X = pd.DataFrame({"era": [1] * 25 + [2] * 25, "f1": np.linspace(-1.0, 1.0, 50)})
        y = pd.Series(np.tile([0.0, 0.25, 0.5, 0.75, 1.0], 10))
        for mode in ("uniform", "permute_target"):
            est_a = RandomShuffle(shuffle_mode=mode, random_state=42)
            est_b = RandomShuffle(shuffle_mode=mode, random_state=42)
            est_a.set_params(prediction_transform="era_rank")
            est_b.set_params(prediction_transform="era_rank")
            preds_a = est_a.fit(X, y).predict(X)
            preds_b = est_b.fit(X, y).predict(X)
            self.assertEqual(len(preds_a), len(X))
            self.assertTrue(np.all(np.isfinite(preds_a)))
            np.testing.assert_allclose(preds_a, preds_b)
        self.assertIn("random_shuffle", utils.CANONICAL_BASELINES)

    def test_evaluate_oracle_sanity_bounds(self) -> None:

        rng = np.random.default_rng(19)
        eras = pd.Series([1] * 40 + [2] * 40)
        y_val = pd.Series(np.tile(np.linspace(0.0, 1.0, 40), 2))
        val_meta = pd.DataFrame({"id": [f"row_{i}" for i in range(80)], "era": eras})
        weak_bench = rng.uniform(0.0, 1.0, size=80)
        strong_bench = np.clip(0.35 * y_val.to_numpy() + 0.65 * rng.uniform(0.0, 1.0, size=80), 0.0, 1.0)
        with tempfile.TemporaryDirectory() as tmpdir:
            b_path = Path(tmpdir) / "validation_benchmark_models.parquet"
            pd.DataFrame(
                {
                    "id": val_meta["id"],
                    "weak_bench": weak_bench,
                    "strong_bench": strong_bench,
                }
            ).to_parquet(b_path, index=False)
            default_bounds = evaluate_oracle_sanity_bounds(
                y_val,
                eras,
                val_meta_df=val_meta,
                benchmark_path=b_path,
                verbose=False,
            )
            bounds = evaluate_oracle_sanity_bounds(
                y_val,
                eras,
                val_meta_df=val_meta,
                benchmark_path=b_path,
                verbose=False,
                include_sota_ceiling=True,
            )

        self.assertNotIn("SOTA Benchmark Ceiling [Upper Bound]", default_bounds)
        self.assertIn("Oracle Ceiling [Upper Bound]", default_bounds)
        self.assertIn("Anti-Oracle [Lower Bound]", default_bounds)
        self.assertIn("SOTA Benchmark Ceiling [Upper Bound]", bounds)
        self.assertIn("Oracle Ceiling [Upper Bound]", bounds)
        self.assertIn("Anti-Oracle [Lower Bound]", bounds)
        sota = bounds["SOTA Benchmark Ceiling [Upper Bound]"]
        self.assertEqual(sota["params"]["benchmark_model"], "strong_bench")
        self.assertGreater(float(sota["validation_corr"]), 0.15)
        self.assertTrue(np.isnan(float(sota["train_corr"])))
        self.assertTrue(np.isnan(float(sota["corr_gap"])))
        self.assertEqual(sota["sanity_status"], "OK")
        self.assertFalse(utils.is_extreme_unit_test_bound("SOTA Benchmark Ceiling [Upper Bound]", sota))
        oracle = bounds["Oracle Ceiling [Upper Bound]"]
        self.assertGreater(float(oracle["validation_corr"]), 0.90)
        self.assertTrue(utils.is_extreme_unit_test_bound("Oracle Ceiling [Upper Bound]", oracle))
        self.assertLess(float(bounds["Anti-Oracle [Lower Bound]"]["validation_corr"]), -0.95)
        self.assertTrue(utils.is_extreme_unit_test_bound("Anti-Oracle [Lower Bound]", bounds["Anti-Oracle [Lower Bound]"]))

    def test_evaluate_calibrated_sanity_bounds(self) -> None:

        ar1_seq = _generate_ar1_era_corrs(120, target_mean=0.040, target_std=0.018, phi=0.78, random_state=42)
        self.assertAlmostEqual(float(np.mean(ar1_seq)), 0.040, delta=0.002)
        self.assertGreater(float(pd.Series(ar1_seq).autocorr(lag=1)), 0.45)

        rng = np.random.default_rng(7)
        n_eras, per_era = 60, 80
        eras = pd.Series(np.repeat(np.arange(1000, 1000 + n_eras), per_era))
        y_val = pd.Series(rng.uniform(0.0, 1.0, size=n_eras * per_era))
        bounds = evaluate_calibrated_sanity_bounds(
            y_val,
            eras,
            upper_target_corr=0.040,
            lower_target_corr=-0.015,
            era_corr_std=0.018,
            era_corr_phi=0.78,
            random_state=42,
            verbose=False,
        )
        up_key = "Calibrated Noisy Oracle [Elite +0.040]"
        lo_key = "Calibrated Slow-Bleed [Floor -0.015]"
        self.assertIn(up_key, bounds)
        self.assertIn(lo_key, bounds)
        self.assertFalse(utils.is_extreme_unit_test_bound(up_key, bounds[up_key]))
        self.assertAlmostEqual(float(bounds[up_key]["validation_corr"]), 0.040, delta=0.025)
        self.assertAlmostEqual(float(bounds[lo_key]["validation_corr"]), -0.015, delta=0.025)

    def test_evaluate_v6_benchmark_bounds(self) -> None:

        rng = np.random.default_rng(11)
        n_eras, per_era = 10, 40
        eras = pd.Series(np.repeat(np.arange(1000, 1000 + n_eras), per_era))
        y_val = pd.Series(rng.uniform(0.0, 1.0, size=n_eras * per_era))
        dates = pd.to_datetime("2020-01-03") + pd.to_timedelta(np.repeat(np.arange(n_eras) * 7, per_era), unit="D")
        tickers = [f"T{i % per_era}" for i in range(n_eras * per_era)]
        meta_df = pd.DataFrame({"date": dates, "numerai_ticker": tickers})

        sig = np.clip(0.5 + 0.12 * (y_val.to_numpy() - 0.5) + rng.normal(0.0, 0.15, size=len(y_val)), 0.01, 0.99)
        bench_df = pd.DataFrame({"date": dates, "numerai_ticker": tickers, "lgbm_jupiter_60": sig})

        with tempfile.TemporaryDirectory() as tmpdir:
            bench_path = Path(tmpdir) / "validation_benchmark_models.parquet"
            bench_df.to_parquet(bench_path, index=False)
            bounds = evaluate_v6_benchmark_bounds(
                y_val,
                eras,
                val_meta_df=meta_df,
                benchmark_path=bench_path,
                verbose=False,
            )
        self.assertIn("v6 Benchmark Ceiling [Empirical]", bounds)
        self.assertIn("v6 Regime-Inverted [Empirical Floor]", bounds)
        self.assertGreater(float(bounds["v6 Benchmark Ceiling [Empirical]"]["validation_corr"]), 0.0)
        self.assertLess(float(bounds["v6 Regime-Inverted [Empirical Floor]"]["validation_corr"]), 0.0)

    def test_yearly_walk_forward_and_ladder_overlay(self) -> None:
        idx = pd.arange(1000, 1104) if hasattr(pd, "arange") else np.arange(1000, 1104)
        era_dates = pd.Series(pd.date_range("2020-01-03", periods=len(idx), freq="7D"), index=idx)
        rng = np.random.default_rng(9)
        wf_corrs = pd.Series(rng.normal(0.015, 0.02, size=len(idx)), index=idx)
        yearly_df = utils.plot_walk_forward_yearly_performance(
            wf_corrs,
            era_dates=era_dates,
            variant_name="Test [Tuned Walk-Forward]",
        )
        self.assertFalse(yearly_df.empty)
        self.assertIn("year", yearly_df.columns)
        self.assertIn("mean_corr", yearly_df.columns)
        self.assertIn("sharpe", yearly_df.columns)
        self.assertIn("year_return_pct", yearly_df.columns)
        self.assertIn("year_max_drawdown_pct", yearly_df.columns)

        pnl_winner = simulate_stake_pnl(wf_corrs, era_dates=era_dates)
        pnl_oracle = simulate_stake_pnl(pd.Series(0.99, index=idx), era_dates=era_dates)
        pnl_noise = simulate_stake_pnl(pd.Series(rng.normal(0.0, 0.01, size=len(idx)), index=idx), era_dates=era_dates)
        eq_df = visual_utils.plot_reference_ladder_pnl_overlay(
            {
                "Oracle Ceiling [Upper Bound]": pnl_oracle,
                "Test [Tuned Walk-Forward]": pnl_winner,
                "RandomShuffle [Noise Floor]": pnl_noise,
            },
            best_variant_name="Test [Tuned Walk-Forward]",
            era_dates=era_dates,
        )
        self.assertIn("Test [Tuned Walk-Forward]", eq_df.columns)
        self.assertIn("RandomShuffle [Noise Floor]", eq_df.columns)
        self.assertNotIn("Oracle Ceiling [Upper Bound]", eq_df.columns)

        ret_df = visual_utils.plot_per_era_returns_overlay(
            {
                "SOTA Benchmark Ceiling [Upper Bound]": pnl_oracle,
                "Test [Tuned Walk-Forward]": pnl_winner,
                "RandomShuffle [Noise Floor]": pnl_noise,
            },
            best_variant_name="Test [Tuned Walk-Forward]",
            era_dates=era_dates,
        )
        self.assertIn("SOTA Benchmark Ceiling [Upper Bound]", ret_df.columns)
        self.assertIn("Test [Tuned Walk-Forward]", ret_df.columns)
        self.assertNotIn("RandomShuffle [Noise Floor]", ret_df.columns)

    def test_kalman_filter(self) -> None:

        self.assertIn("kalman_filter", utils.CANONICAL_BASELINES)
        self.assertEqual(utils.normalize_baseline_mode("kalman_filter"), ("kalman_filter",))

        rng = np.random.default_rng(123)
        n_eras, per_era, n_feat = 12, 40, 6
        eras = np.repeat(np.arange(1000, 1000 + n_eras), per_era)
        X_feats = rng.normal(0.0, 1.0, size=(n_eras * per_era, n_feat))
        true_beta = np.array([0.18, -0.12, 0.08, 0.0, 0.0, 0.0])
        y_vals = 0.5 + X_feats @ true_beta + rng.normal(0.0, 0.25, size=n_eras * per_era)
        df = pd.DataFrame(X_feats, columns=[f"feature_f{i}" for i in range(n_feat)])
        df["era"] = eras

        for mode in ("none", "inverse_std", "inverse_var"):
            est = KalmanFilter(
                process_noise=1e-4,
                obs_noise=1.0,
                prior_variance=0.05,
                uncertainty_weighting=mode,
                top_k=4,
                prediction_transform="era_rank",
                random_state=42,
            ).fit(df, pd.Series(y_vals))
            preds = est.predict(df)
            self.assertEqual(len(preds), len(df))
            self.assertTrue(np.all(np.isfinite(preds)))
            self.assertTrue(hasattr(est, "posterior_cov_"))
            self.assertEqual(est.posterior_cov_.shape, (len(est.selected_features_), len(est.selected_features_)))
            self.assertGreater(float(np.corrcoef(preds, y_vals)[0, 1]), 0.15)

    def test_kalman_filter_edge_cases_and_clone(self) -> None:

        rng = np.random.default_rng(7)
        df = pd.DataFrame({
            "era": np.repeat([1000], 20),
            "feature_a": rng.normal(size=20).astype(np.float32),
            "feature_b": rng.normal(size=20).astype(np.float32),
        })
        y = pd.Series(rng.uniform(0.0, 1.0, size=20))
        y.loc[0] = np.nan
        est = KalmanFilter(process_noise=1e-3, obs_noise=0.5, top_k=2, random_state=42)
        cloned = clone(est).set_params(uncertainty_weighting="inverse_std")
        cloned.fit(df, y)
        preds = cloned.predict(df)
        self.assertEqual(len(preds), len(df))
        self.assertTrue(np.all(np.isfinite(preds)))

    def test_staking_basis_single_source_of_truth_matches_across_tables(self) -> None:
        rng = np.random.default_rng(77)
        eras = np.repeat(np.arange(1000, 1020, dtype=np.int32), 25)
        y_val = pd.Series(rng.uniform(0.0, 1.0, size=len(eras)), dtype=np.float64)
        p_def = np.clip(0.5 + 0.15 * (y_val.to_numpy() - 0.5) + rng.normal(0.0, 0.2, size=len(eras)), 0.01, 0.99)
        p_tun = np.clip(0.5 + 0.08 * (y_val.to_numpy() - 0.5) + rng.normal(0.0, 0.2, size=len(eras)), 0.01, 0.99)
        c_def = utils.compute_per_era_numerai_corr(y_val, p_def, eras=eras)
        c_tun = utils.compute_per_era_numerai_corr(y_val, p_tun, eras=eras)
        mmc_def = pd.Series(0.002, index=c_def.index, dtype=np.float64)
        mmc_tun = pd.Series(0.001, index=c_tun.index, dtype=np.float64)

        comp_df = pd.DataFrame([
            {"variant": "Model [Default]", "validation_corr": float(c_def.mean()), "validation_sharpe": 1.0, "tuw_max_eras": 3},
            {"variant": "Model [Tuned]", "validation_corr": float(c_tun.mean()), "validation_sharpe": 0.6, "tuw_max_eras": 5},
        ])
        model_results = {
            "Model [Default]": {"validation_era_corrs": c_def, "validation_preds": p_def},
            "Model [Tuned]": {"validation_era_corrs": c_tun, "validation_preds": p_tun},
        }
        enriched, stake_map, null_summary, disagreement = utils.enrich_comparison_with_staking_basis(
            comp_df,
            model_results,
            best_variant_name="Model [Tuned]",
            mmc_by_variant={"Model [Default]": mmc_def, "Model [Tuned]": mmc_tun},
            staking_is_proxy=True,
            y_validation=y_val,
            validation_eras=eras,
            headline_basis=utils.STAKING_BASIS_REALISTIC_LIVE,
            n_perm=10,
            random_state=42,
            verbose=False,
        )
        money_df, _ = utils.build_executive_scorecard_tables(enriched, best_variant_name="Model [Tuned]")
        m_idx = money_df.set_index("variant")
        self.assertAlmostEqual(
            float(m_idx.loc["Model [Default]", "end_capital"]),
            round(float(stake_map["Model [Default]"]["end_capital"]), 2),
            places=2,
        )
        self.assertAlmostEqual(
            float(m_idx.loc["[WINNER] Model [Tuned]", "money_drawdown_pct"]),
            round(float(stake_map["Model [Tuned]"]["money_drawdown_pct"]), 2),
            places=2,
        )
        for col in ("pnl_basis", "textbook_end_capital", "pre_1393_end_capital", "score_only_gbp", "excess_over_null_gbp", "p_null"):
            self.assertIn(col, money_df.columns)
        self.assertEqual(str(m_idx.loc["Model [Default]", "pnl_basis"]), utils.STAKING_BASIS_REALISTIC_LIVE.label)
        self.assertIsNotNone(null_summary)
        self.assertTrue(disagreement["holdout_disagrees"])
        self.assertEqual(disagreement["holdout_best_corr"], "Model [Default]")

    def test_staking_null_mean_near_start_capital(self) -> None:
        rng = np.random.default_rng(19)
        eras = np.repeat(np.arange(1000, 1025, dtype=np.int32), 30)
        y_val = rng.uniform(0.0, 1.0, size=len(eras))
        preds = rng.uniform(0.0, 1.0, size=len(eras))
        null_res = utils.compute_staking_null(
            preds,
            y_val,
            eras,
            basis=utils.STAKING_BASIS_REALISTIC_LIVE,
            total_capital=1000.0,
            n_perm=20,
            random_state=19,
            n_jobs=2,
        )
        self.assertEqual(null_res["n_perm"], 20)
        self.assertAlmostEqual(float(null_res["null_mean_end_capital"]), 1000.0, delta=120.0)
        exc_hi, p_hi = utils.compute_excess_over_null(5000.0, null_res)
        self.assertGreater(exc_hi, 3000.0)
        self.assertLessEqual(p_hi, 0.1)

    def test_staking_pnl_linear_in_payout_factor_and_respects_payout_rule(self) -> None:
        idx = np.arange(1000, 1024)
        corrs = pd.Series(0.015, index=idx, dtype=np.float64)
        b_half = utils.StakingBasis(payout_rule="r1393", payout_factor=0.5, use_mmc=False, staking_mode="constant", label="half")
        b_full = utils.StakingBasis(payout_rule="r1393", payout_factor=1.0, use_mmc=False, staking_mode="constant", label="full")
        p_half = utils.simulate_variant_pnl(corrs, basis=b_half, total_capital=1000.0)
        p_full = utils.simulate_variant_pnl(corrs, basis=b_full, total_capital=1000.0)
        self.assertAlmostEqual(float(p_full["total_profit"]), 2.0 * float(p_half["total_profit"]), places=6)

        p_r1393 = utils.simulate_variant_pnl(corrs, basis=utils.STAKING_BASIS_REALISTIC_LIVE, total_capital=1000.0)
        p_pre = utils.simulate_variant_pnl(corrs, basis=utils.STAKING_BASIS_PRE_1393, total_capital=1000.0)
        self.assertGreater(float(p_r1393["end_capital"]), float(p_pre["end_capital"]))

    def test_v2_staking_score_penalizes_drawdown(self) -> None:
        steady = pd.Series([0.02] * 12)
        bumpy = pd.Series([0.06, -0.04, 0.06, -0.04, 0.06, -0.04, 0.06, -0.04, 0.06, -0.04, 0.06, -0.04])
        s_steady, v1, fb1 = utils.compute_versioned_candidate_score(steady, score_version="v2_staking")
        s_bumpy, v2, fb2 = utils.compute_versioned_candidate_score(bumpy, score_version="v2_staking")
        self.assertEqual((v1, v2, fb1, fb2), ("v2_staking", "v2_staking", False, False))
        self.assertGreater(s_steady, s_bumpy)

    def test_ridge_chunked_parity_and_no_full_predict_matrix(self) -> None:

        rng = np.random.default_rng(101)
        n_rows, n_feat = 400, 6
        X_arr = rng.normal(0.0, 1.0, size=(n_rows, n_feat)).astype(np.float32)
        X_arr[5, 2] = np.nan
        beta_true = np.array([0.2, -0.15, 0.1, 0.05, 0.0, -0.08], dtype=np.float64)
        y_vals = 0.5 + np.nan_to_num(X_arr, nan=0.0) @ beta_true + rng.normal(0.0, 0.1, size=n_rows)
        w = rng.uniform(0.5, 2.0, size=n_rows)
        df = pd.DataFrame(X_arr, columns=[f"feature_f{i}" for i in range(n_feat)])
        df["era"] = np.repeat(np.arange(1000, 1020), 20)

        est = RidgeBaseline(alpha=10.0, top_k=None, random_state=42)
        with patch.object(est, "_prepare_predict_matrix", side_effect=AssertionError("full matrix called")):
            est.fit(df, pd.Series(y_vals), sample_weight=w)
            preds = est.predict(df)

        # Compare against dense closed-form Ridge on the exact same selected columns
        X_dense = np.nan_to_num(df[est.selected_features_].to_numpy(dtype=np.float64), nan=0.0)
        w_norm = w / np.sum(w)
        mu = np.sum(X_dense * w_norm[:, None], axis=0)
        sc = np.sqrt(np.sum(((X_dense - mu) ** 2) * w_norm[:, None], axis=0))
        sc = np.where(sc > 1e-12, sc, 1.0)
        Xs = (X_dense - mu) / sc
        intercept = float(np.sum(y_vals * w_norm))
        sw = np.sqrt(w)
        Xw = Xs * sw[:, None]
        yw = (y_vals - intercept) * sw
        coef_ref = np.linalg.solve(Xw.T @ Xw + 10.0 * np.eye(n_feat), Xw.T @ yw)
        preds_ref = intercept + Xs @ coef_ref
        self.assertTrue(np.allclose(est.coef_, coef_ref, atol=1e-10))
        self.assertTrue(np.allclose(preds, preds_ref, atol=1e-10))

    def test_single_best_feature_and_kalman_skip_full_predict_matrix(self) -> None:

        rng = np.random.default_rng(202)
        n_rows, n_feat = 200, 8
        df = pd.DataFrame(
            rng.integers(0, 5, size=(n_rows, n_feat), dtype=np.int8),
            columns=[f"feature_f{i}" for i in range(n_feat)],
        )
        df["era"] = np.repeat(np.arange(1000, 1010), 20)
        y = pd.Series(0.5 + 0.1 * df["feature_f0"].to_numpy(dtype=np.float64) + rng.normal(0.0, 0.2, size=n_rows))

        for est in (SingleBestFeature(random_state=42), KalmanFilter(top_k=4, random_state=42)):
            with patch.object(est, "_prepare_predict_matrix", side_effect=AssertionError("full matrix called")):
                est.fit(df, y)
                preds = est.predict(df)
            self.assertEqual(len(preds), n_rows)
            self.assertTrue(np.all(np.isfinite(preds)))

    def test_get_available_ram_gb_prefers_cgroup_and_wf_jobs_throttles_wide_features(self) -> None:
        with patch.object(utils, "get_available_memory_bytes", return_value=int(8 * (1024 ** 3))):
            self.assertAlmostEqual(float(utils._get_available_ram_gb()), 8.0, places=6)
        with patch.object(utils, "_get_available_ram_gb", return_value=24.0):
            # 2.4M rows x 1040 features -> work_dtype_bytes=8 -> must throttle to 1 worker
            jobs = utils._compute_ram_budgeted_wf_jobs(4, n_rows=2_400_000, n_features=1040, n_steps=8, has_inner_threads=False)
            self.assertEqual(jobs, 1)

    def test_phase1_to_3_rolling_segment_and_alpha_decay_helpers(self) -> None:
        idx = np.arange(1000, 1160)
        era_dates = pd.Series(pd.date_range("2020-01-03", periods=len(idx), freq="7D"), index=idx)
        rng = np.random.default_rng(77)
        c_model = pd.Series(rng.normal(0.012, 0.018, size=len(idx)), index=idx)
        c_bench = pd.Series(rng.normal(0.025, 0.015, size=len(idx)), index=idx)
        c_bleed = pd.Series(rng.normal(-0.025, 0.012, size=len(idx)), index=idx)

        pnl_m = simulate_stake_pnl(c_model, era_dates=era_dates)
        pnl_b = simulate_stake_pnl(c_bench, era_dates=era_dates)
        pnl_l = simulate_stake_pnl(c_bleed, era_dates=era_dates)
        stake_map = {
            "Model [Tuned]": pnl_m,
            "v6 Benchmark Ceiling [Empirical]": pnl_b,
            "Calibrated Slow-Bleed [Floor -0.015]": pnl_l,
        }
        res_map = {
            "Model [Tuned]": {"validation_era_corrs": c_model},
            "v6 Benchmark Ceiling [Empirical]": {"validation_era_corrs": c_bench},
            "Calibrated Slow-Bleed [Floor -0.015]": {"validation_era_corrs": c_bleed},
        }

        eq_df = visual_utils.plot_reference_ladder_pnl_overlay(
            stake_map,
            best_variant_name="Model [Tuned]",
            era_dates=era_dates,
            log_scale=True,
        )
        self.assertEqual(list(eq_df.columns), list(stake_map.keys()))

        seg_df = utils.build_wallet_segment_table(stake_map, res_map, segment_eras=52)
        self.assertFalse(seg_df.empty)
        self.assertIn("segment_return_pct", seg_df.columns)
        self.assertIn("segment_end_gbp", seg_df.columns)

        sum_df, win_df = utils.compute_rolling_window_staking_summary(
            res_map,
            val_era_dates=era_dates,
            window_eras=104,
            step_eras=26,
        )
        self.assertEqual(len(sum_df), 3)
        self.assertFalse(win_df.empty)
        plotted_win_df = utils.plot_rolling_window_staking_comparison(
            win_df,
            best_variant_name="Model [Tuned]",
        )
        self.assertEqual(plotted_win_df.shape, win_df.shape)

        gap_info = utils.plot_paired_alpha_decay_vs_benchmark(
            {"Model [Tuned]": c_model},
            c_bench,
            best_variant_name="Model [Tuned]",
            era_dates=era_dates,
            rolling_window=52,
            n_boot=50,
        )
        self.assertIn("mean_gap", gap_info)
        self.assertIn("cusum_break_era", gap_info)
        self.assertIn("gap_tuw_max_eras", gap_info)

        # Verify SOTA MC overlay runs cleanly with log/symlog scaling
        p_paths = np.vstack([np.linspace(1000, 1400, 20), np.linspace(1000, 900, 20)])
        b_paths = np.vstack([np.linspace(1000, 1100, 20), np.linspace(1000, 850, 20)])
        s_paths = np.vstack([np.linspace(1000, 66000, 20), np.linspace(1000, 45000, 20)])
        utils.plot_stake_pnl_monte_carlo_overlay(
            _fake_mc_result(np.array([1400.0, 900.0, 1200.0]), p_paths),
            _fake_mc_result(np.array([1100.0, 850.0, 1000.0]), b_paths),
            sota_mc=_fake_mc_result(np.array([66000.0, 45000.0, 55000.0]), s_paths),
        )

    def test_compute_variant_mmc_and_scenarios_handles_missing_validation_preds(self) -> None:
        eras = np.repeat(np.arange(1000, 1008), 5)
        era_corrs = pd.Series(0.02, index=np.arange(1000, 1008), dtype=np.float64)
        results_by_variant = {"SOTA Benchmark Ceiling [Upper Bound]": {"validation_era_corrs": era_corrs}}
        val_mmc_df = pd.DataFrame({"era": eras, "target": np.full(len(eras), 0.5, dtype=np.float32)})
        contrib_info = {"mmc_is_proxy": True, "meta_model_path": None, "benchmark_path": None}

        v_name, v_contrib, v_scenarios = utils.compute_variant_mmc_and_scenarios(
            "SOTA Benchmark Ceiling [Upper Bound]",
            results_by_variant=results_by_variant,
            val_mmc_df=val_mmc_df,
            contrib_info=contrib_info,
            era_col="era",
            target_col="target",
            val_era_dates=None,
            random_state=42,
        )
        self.assertEqual(v_name, "SOTA Benchmark Ceiling [Upper Bound]")
        self.assertIsNone(v_contrib)
        self.assertIn("realistic_live", v_scenarios)

    def test_known_round_r1393_r1399_outcomes_and_edge_cases(self) -> None:
        """Deterministically verify exact R1393/R1399 payouts, clipping, churn, round_configs, and ruin."""
        idx = pd.Index([1400, 1401, 1402, 1403, 1404])
        ncorr = pd.Series([0.02, 0.50, -0.50, 0.02, -0.02], index=idx, dtype=np.float64)
        nmmc = pd.Series([0.01, 0.10, 0.00, 0.00, 0.00], index=idx, dtype=np.float64)
        # Era 1400: no_history (NaN -> 1.0 retention); Era 1403: 0.20 churn -> penalized; Era 1404: negative burn unpenalized
        churn = pd.Series([np.nan, 0.05, 0.30, 0.20, 0.30], index=idx, dtype=np.float64)
        round_cfgs = {1400: {"corr_weight": 8.0, "mmc_weight": 32.0, "payout_factor": 1.0, "clip_min": -1.0, "clip_max": 2.0}}

        res = utils.simulate_stake_pnl(
            ncorr,
            per_era_ncorr=ncorr,
            per_era_nmmc=nmmc,
            total_capital=1000.0,
            concurrent_rounds=5.0,
            settlement_rounds=2,
            payout_factor=1.0,
            payout_rule="r1399",
            neutral_churn=churn,
            staking_mode="constant",
            round_configs=round_cfgs,
        )
        rr = res["round_returns"]
        # Era 1400: 8*0.02 + 32*0.01 = 0.48 (NaN churn -> retention 1.0)
        self.assertAlmostEqual(float(rr.loc[1400]), 0.48, places=6)
        # Era 1401: 8*0.50 + 32*0.10 = 7.20 -> clipped to +2.00; churn 0.05 <= 0.10 -> retention 1.0
        self.assertAlmostEqual(float(rr.loc[1401]), 2.00, places=6)
        # Era 1402: 8*(-0.50) = -4.00 -> clipped to -1.00 (burns are NEVER scaled by churn)
        self.assertAlmostEqual(float(rr.loc[1402]), -1.00, places=6)
        # Era 1403: 8*0.02 = 0.16 * retention(0.20)
        expected_1403 = 0.16 * float(utils.compute_r1399_churn_retention(0.20))
        self.assertAlmostEqual(float(rr.loc[1403]), expected_1403, places=6)
        # Era 1404: negative -0.16 stays -0.16 even with 0.30 churn
        self.assertAlmostEqual(float(rr.loc[1404]), -0.16, places=6)
        # Unwind curve records chronological settlement of final unresolved positions
        self.assertGreaterEqual(len(res["terminal_unwind_curve"]), 1)

        # Permanent ruin check: Anti-Oracle burns wallet to £0 permanently
        ruin_corrs = pd.Series([-0.99] * 25, index=np.arange(1400, 1425), dtype=np.float64)
        ruin_res = utils.simulate_stake_pnl(
            ruin_corrs, total_capital=1000.0, concurrent_rounds=12.0, settlement_rounds=12, payout_factor=0.5, payout_rule="r1393"
        )
        self.assertTrue(ruin_res["wiped_out"])
        self.assertAlmostEqual(float(ruin_res["end_capital"]), 0.0, places=6)

    def test_daily_r64_vs_weekly_r12_8_velocity_parity_and_no_terminal_cliff(self) -> None:
        """Weekly R_eff=12.8 matches daily R=64 velocity within 1.5% CAGR and has zero terminal-cliff return spike."""
        n_weeks = 104
        weekly_corrs = pd.Series(0.012, index=np.arange(1000, 1000 + n_weeks), dtype=np.float64)
        daily_corrs = pd.Series(0.012, index=np.arange(n_weeks * 5), dtype=np.float64)

        w_res = utils.simulate_stake_pnl(
            weekly_corrs,
            total_capital=1000.0,
            concurrent_rounds=utils.CLASSIC_WEEKLY_EFFECTIVE_ROUNDS,
            settlement_rounds=12,
            payout_factor=0.5,
            payout_rule="r1399",
        )
        d_res = utils.simulate_stake_pnl(
            daily_corrs,
            total_capital=1000.0,
            concurrent_rounds=utils.CLASSIC_DAILY_CONCURRENT_ROUNDS,
            settlement_rounds=60,
            payout_factor=0.5,
            payout_rule="r1399",
            periods_per_year=260.0,
        )
        self.assertAlmostEqual(float(w_res["cagr_pct"]), float(d_res["cagr_pct"]), delta=1.5)
        # Per-era wallet return % should be smooth & constant (no 12-era flatline, no 12x terminal cliff!)
        per_era_ret = w_res["per_era_wallet_return_pct"].to_numpy(dtype=np.float64)
        self.assertGreater(float(per_era_ret[0]), 0.1)
        self.assertLess(abs(float(per_era_ret[-1]) - float(np.median(per_era_ret))), 0.15)

    def test_pnl_attribution_exact_sum_and_risk_free_hurdle(self) -> None:
        """Additive waterfall components must sum exactly to net profit and include 4%/yr cash hurdle metrics."""
        rng = np.random.default_rng(77)
        idx = np.arange(1000, 1060)
        corrs = pd.Series(0.015 + rng.normal(0.0, 0.012, size=len(idx)), index=idx, dtype=np.float64)
        mmc = pd.Series(0.004 + rng.normal(0.0, 0.006, size=len(idx)), index=idx, dtype=np.float64)
        churn = pd.Series(np.concatenate([[np.nan], np.full(len(idx) - 1, 0.14)]), index=idx, dtype=np.float64)

        attr = utils.compute_staking_pnl_attribution(
            corrs,
            basis=utils.DEFAULT_HEADLINE_STAKING_BASIS,
            per_era_mmc=mmc,
            mmc_is_proxy=True,
            neutral_churn=churn,
            total_capital=1000.0,
            round_trip_friction_pct=2.0,
        )
        reconstructed = (
            attr["start_capital_gbp"]
            + attr["corr_linear_gbp"]
            + attr["mmc_linear_gbp"]
            + attr["compounding_and_clip_gbp"]
            + attr["churn_impact_gbp"]
            + attr["friction_impact_gbp"]
        )
        self.assertAlmostEqual(reconstructed, attr["end_capital_gbp"], places=6)
        self.assertLessEqual(attr["churn_impact_gbp"], 0.0 + 1e-9)
        self.assertLess(attr["friction_impact_gbp"], 0.0)

        pnl = utils.simulate_variant_pnl(corrs, basis=utils.DEFAULT_HEADLINE_STAKING_BASIS, per_era_mmc=mmc, mmc_is_proxy=True)
        self.assertGreater(float(pnl["risk_free_end_capital_gbp"]), 1000.0)
        self.assertIn("wallet_sortino_ann", pnl)
        self.assertIn("calmar_ratio", pnl)
        self.assertIn("profit_factor", pnl)

        decay_df = utils.compute_edge_decay_stress_mc(
            corrs, basis=utils.DEFAULT_HEADLINE_STAKING_BASIS, per_era_mmc=mmc, mmc_is_proxy=True, n_sims=40, block_size=6, random_state=42
        )
        self.assertEqual(len(decay_df), 3)
        self.assertGreaterEqual(float(decay_df["mc_median_end_gbp"].to_numpy()[0]), float(decay_df["mc_median_end_gbp"].to_numpy()[-1]) - 50.0)


def _fake_mc_result(finals: np.ndarray, paths: np.ndarray) -> dict:
    return {
        "start_capital": 1000.0,
        "final_stakes": finals,
        "mc_median_final_stake": float(np.median(finals)),
        "mc_prob_profit_pct": float(np.mean(finals > 1000.0) * 100.0),
        "sim_equity_paths": paths,
        "example_winning_path": {"equity_path": paths[0], "final_val": float(paths[0, -1]), "max_drawdown_pct": 5.0},
        "example_losing_path": {"equity_path": paths[1], "final_val": float(paths[1, -1]), "max_drawdown_pct": 12.0},
    }


if __name__ == "__main__":
    unittest.main()
