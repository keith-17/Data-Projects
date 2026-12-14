"""Unit and integration tests for Numerai v6.0 Unity two-tier EDA modules and notebooks/eda_unity.ipynb."""

from __future__ import annotations

import json
from pathlib import Path
import re
import tempfile
import unittest

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from _fixtures import NOTEBOOKS_DIR, REPO_ROOT, make_synthetic_numerai_panel
from eda_data_utils import (
    ComputeProfile,
    NumeraiMacroRunner,
    NumeraiParquetStore,
    compute_feature_group_collinearity_and_drift,
    compute_feature_signal_diagnostics,
    compute_multi_target_and_benchmark_diagnostics,
    compute_slice_hygiene_summary,
    compute_ticker_trajectory_and_extraction,
    detect_compute_profile,
    estimate_slice_memory_mb,
    extract_unity_feature_groups,
    prepare_clustering_matrix,
)
from eda_explorer import NumeraiMacroExplorer, NumeraiUnityExplorer
from eda_plots import (
    DBSCANAnalysis,
    GMMAnalysis,
    HierarchicalAnalysis,
    KMeansAnalysis,
    PCAAnalysis,
    TSNEAnalysis,
    build_feature_signal_figure,
    build_group_collinearity_drift_figure,
    build_hygiene_overview_figure,
    build_macro_feature_stability_figure,
    build_macro_regimes_and_drift_figure,
    build_macro_universe_figure,
    build_multi_target_figure,
    build_ticker_extraction_figure,
    export_macro_html_report,
)


def _write_rich_unity_fixture(root_dir: Path, *, seed: int = 123) -> TuplePathAndMeta:
    """Create a rich synthetic v6.0 Unity dataset with RPG groups, signals, feature_country, 3 targets, and benchmark."""
    root_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    train_base, _ = make_synthetic_numerai_panel(
        n_eras=10,
        n_tickers=12,
        n_features=6,
        start_era=1,
        seed=seed,
        data_type="train",
    )
    val_base, _ = make_synthetic_numerai_panel(
        n_eras=8,
        n_tickers=12,
        n_features=6,
        start_era=11,
        seed=seed + 50,
        data_type="validation",
    )

    rpg_cols = [
        "feature_constitution_1",
        "feature_constitution_2",
        "feature_charisma_1",
        "feature_charisma_2",
        "feature_intelligence_1",
        "feature_intelligence_2",
    ]
    rename_map = dict(zip([c for c in train_base.columns if c.startswith("feature_")], rpg_cols))
    train_df = train_base.rename(columns=rename_map).drop(columns=["era"])
    val_df = val_base.rename(columns=rename_map).drop(columns=["era"])

    countries = np.array(["US", "JP", "GB", "DE"])
    for frame in (train_df, val_df):
        n_rows = len(frame)
        frame["feature_country"] = rng.choice(countries, size=n_rows)
        frame["feature_beta_factor"] = rng.normal(0.0, 1.0, size=n_rows).astype(np.float32)
        frame["feature_momentum_12w_factor"] = rng.normal(0.0, 1.0, size=n_rows).astype(np.float32)
        frame["target_jupiter_20"] = np.clip(frame["target"] + rng.normal(0.0, 0.1, size=n_rows), 0.0, 1.0).astype(np.float32)
        frame["target_eleven_60"] = np.clip(frame["target"] + rng.normal(0.0, 0.15, size=n_rows), 0.0, 1.0).astype(np.float32)

    all_feats = rpg_cols + ["feature_beta_factor", "feature_momentum_12w_factor", "feature_country"]
    meta = {
        "feature_sets": {
            "small": rpg_cols[:4] + ["feature_beta_factor"],
            "medium": rpg_cols + ["feature_beta_factor", "feature_momentum_12w_factor"],
            "all": all_feats,
            "signals": ["feature_beta_factor", "feature_momentum_12w_factor", "feature_country"],
        },
        "targets": ["target", "target_jupiter_20", "target_eleven_60"],
    }
    (root_dir / "features.json").write_text(json.dumps(meta), encoding="utf-8")
    train_df.to_parquet(root_dir / "train.parquet", index=False)
    val_df.to_parquet(root_dir / "validation.parquet", index=False)

    bench_df = pd.DataFrame({
        "numerai_ticker": val_df["numerai_ticker"].to_numpy(),
        "date": val_df["date"].to_numpy(),
        "lgbm_jupiter_60": np.clip(val_df["target"].to_numpy(dtype=np.float32) * 0.4 + rng.normal(0.3, 0.1, size=len(val_df)), 0.0, 1.0).astype(np.float32),
    })
    bench_df.to_parquet(root_dir / "validation_benchmark_models.parquet", index=False)
    return root_dir, rpg_cols


TuplePathAndMeta = tuple[Path, list[str]]


class TestEdaNotebookStandards(unittest.TestCase):
    """Verify notebooks/eda_unity.ipynb follows every repository coding standard."""

    def test_eda_notebook_compiles_and_obeys_coding_rules(self) -> None:
        nb_path = NOTEBOOKS_DIR / "eda_unity.ipynb"
        self.assertTrue(nb_path.is_file(), f"Missing {nb_path}")
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        cells = nb.get("cells", [])
        self.assertGreaterEqual(len(cells), 8)

        for idx, cell in enumerate(cells):
            if cell.get("cell_type") != "code":
                continue
            src = "".join(cell.get("source", []))
            self.assertNotIn("." + "iloc", src, f"Forbidden indexer in eda_unity.ipynb cell {idx}")
            self.assertIsNone(re.search(r"^\s*(async\s+)?def\s+", src, flags=re.M), f"Function def in cell {idx}")
            self.assertIsNone(re.search(r"\blambda\b", src), f"Anonymous lambda in cell {idx}")
            if idx > 1:
                self.assertIsNone(
                    re.search(r"^\s*(import\s+|from\s+\S+\s+import\s+)", src, flags=re.M),
                    f"Mid-notebook import in cell {idx}",
                )
            cleaned_lines = [line for line in src.splitlines() if not line.lstrip().startswith(("%", "!"))]
            cleaned_src = "\n".join(cleaned_lines)
            if cleaned_src.strip():
                compile(cleaned_src, f"eda_unity.ipynb:cell_{idx}", "exec")


class TestComputeProfileAndFeatureGroups(unittest.TestCase):
    """Verify laptop vs. Kaggle compute profiles and Unity v6.0 feature group classification."""

    def test_detect_compute_profile_modes(self) -> None:
        laptop = detect_compute_profile(mode="laptop", available_ram_gb=8.0, probe_gpu=False)
        kaggle = detect_compute_profile(mode="kaggle", available_ram_gb=28.0, probe_gpu=False)
        self.assertIsInstance(laptop, ComputeProfile)
        self.assertEqual(laptop.mode, "laptop")
        self.assertEqual(kaggle.mode, "kaggle")
        self.assertGreater(kaggle.micro_max_rows, laptop.micro_max_rows)
        self.assertGreater(kaggle.macro_era_batch_size, laptop.macro_era_batch_size)
        with self.assertRaises(ValueError):
            detect_compute_profile(mode="invalid_mode", probe_gpu=False)

    def test_extract_unity_feature_groups_and_memory_estimate(self) -> None:
        meta = {"feature_sets": {"signals": ["feature_beta_factor", "feature_country"]}}
        feats = ["feature_constitution_1", "feature_intelligence_2", "feature_beta_factor", "feature_country", "feature_misc_9"]
        groups = extract_unity_feature_groups(meta, feats, exclude_non_numeric=("feature_country",))
        self.assertIn("constitution", groups)
        self.assertIn("intelligence", groups)
        self.assertIn("signals", groups)
        self.assertIn("other", groups)
        self.assertNotIn("feature_country", groups.get("signals", []))
        self.assertGreater(estimate_slice_memory_mb(10_000, 100, 10, 2), 0.0)


class TestTwoTierUnityEdaPipeline(unittest.TestCase):
    """End-to-end tests of lazy Polars store, Tier 1 micro explorer, AnalysisBase suite, and Tier 2 macro runner."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls.tmp_root = Path(cls._tmpdir.name)
        cls.data_root, cls.rpg_cols = _write_rich_unity_fixture(cls.tmp_root / "data_folder" / "v6.0")
        cls.profile = detect_compute_profile(mode="laptop", available_ram_gb=8.0, probe_gpu=False)
        cls.store = NumeraiParquetStore(
            data_version="v6.0",
            data_folder="data_folder",
            workspace_root=cls.tmp_root,
            auto_download=False,
            use_numerapi_fallback=False,
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    def test_store_metadata_budget_and_micro_slice_cache(self) -> None:
        self.assertEqual(len(self.store.train_eras), 10)
        self.assertEqual(len(self.store.val_eras), 8)
        self.assertIn("lgbm_jupiter_60", self.store.benchmark_files)
        self.assertNotIn("feature_country", self.store.all_numeric_features)
        self.assertIn("signals", self.store.feature_groups)

        feat_cols = self.store.resolve_feature_columns(feature_set="medium")
        budget = self.store.preview_slice_budget(
            split="validation",
            era_range=(11, 16),
            countries=["US", "JP"],
            feature_cols=feat_cols,
            max_rows=50,
        )
        self.assertEqual(budget["n_selected_eras"], 6)
        self.assertLessEqual(budget["est_rows"], 50)

        df1 = self.store.load_micro_slice(
            split="validation",
            era_range=(11, 18),
            feature_cols=feat_cols,
            target_cols=self.store.available_targets,
            max_rows=80,
            include_benchmark=True,
        )
        df2 = self.store.load_micro_slice(
            split="validation",
            era_range=(11, 18),
            feature_cols=feat_cols,
            target_cols=self.store.available_targets,
            max_rows=80,
            include_benchmark=True,
        )
        self.assertIs(df1, df2)
        self.assertLessEqual(len(df1), 80)
        self.assertIn("benchmark_lgbm_jupiter_60", df1.columns)

    def test_all_tier1_analytics_and_plotly_figures(self) -> None:
        feat_cols = self.store.resolve_feature_columns(feature_set="medium")
        df = self.store.load_micro_slice(
            split="both",
            era_range=(1, 18),
            feature_cols=feat_cols,
            target_cols=self.store.available_targets,
            max_rows=200,
            include_benchmark=True,
        )

        hyg = compute_slice_hygiene_summary(df, feat_cols, self.store.feature_groups)
        self.assertIsInstance(build_hygiene_overview_figure(hyg, boundary_era=self.store.train_val_boundary_era), go.Figure)

        sig = compute_feature_signal_diagnostics(df, feat_cols, self.store.feature_groups, method="pearson")
        self.assertFalse(sig["summary_df"].empty)
        self.assertIsInstance(build_feature_signal_figure(sig, top_n=6, rolling_window=3), go.Figure)

        mt = compute_multi_target_and_benchmark_diagnostics(df, self.store.available_targets, feat_cols)
        self.assertEqual(mt["target_corr_matrix"].shape, (3, 3))
        self.assertFalse(mt["benchmark_summary_df"].empty)
        self.assertIsInstance(build_multi_target_figure(mt), go.Figure)

        tk = str(df["numerai_ticker"].to_numpy()[0])
        tk_res = compute_ticker_trajectory_and_extraction(
            df,
            tk,
            feat_cols,
            extractor_params={"top_k": 5, "basic_group_stats": "mean", "ticker_features": "rolling_mean"},
        )
        self.assertGreater(tk_res["extractor_summary"]["n_output_features"], 0)
        self.assertIsInstance(build_ticker_extraction_figure(tk_res, ticker=tk, raw_features=feat_cols[:4]), go.Figure)

        grp = compute_feature_group_collinearity_and_drift(df, feat_cols, self.store.feature_groups)
        self.assertFalse(grp["drift_df"].empty)
        self.assertIsInstance(build_group_collinearity_drift_figure(grp), go.Figure)

    def test_pluggable_unsupervised_analysis_base_suite(self) -> None:
        feat_cols = self.store.resolve_feature_columns(feature_set="medium")
        df = self.store.load_micro_slice(split="both", era_range=(1, 18), feature_cols=feat_cols, max_rows=180)
        for unit in ("features", "eras", "rows"):
            mat, dim_names, meta_df = prepare_clustering_matrix(df, feat_cols, self.store.feature_groups, unit=unit, max_samples=60)
            self.assertEqual(mat.ndim, 2)
            self.assertGreaterEqual(mat.shape[0], 6)

        mat_rows, dim_names, meta_rows = prepare_clustering_matrix(df, feat_cols, self.store.feature_groups, unit="rows", max_samples=50)
        blocks = [
            KMeansAnalysis(),
            PCAAnalysis(),
            DBSCANAnalysis(),
            GMMAnalysis(),
            HierarchicalAnalysis(),
            TSNEAnalysis(),
        ]
        for block in blocks:
            opts = block.option_values()
            if "scatter_dim" in opts:
                opts["scatter_dim"] = "3D"
            fig, summary = block.run(mat_rows, dim_names, opts, entity_meta_df=meta_rows, color_by="country")
            self.assertIsInstance(fig, go.Figure)
            self.assertTrue(len(summary) > 0)

    def test_tier2_macro_runner_persistence_background_and_html_export(self) -> None:
        out_dir = self.tmp_root / "macro_out"
        runner = NumeraiMacroRunner(self.store, profile=self.profile, output_dir=out_dir)
        results = runner.run_macro_scan(
            split="both",
            feature_set="medium",
            era_stride=1,
            batch_size=5,
            max_workers=2,
            include_all_targets=True,
            n_regimes=3,
            save_artifacts=True,
        )
        self.assertEqual(results["manifest"]["n_eras_processed"], 18)
        self.assertFalse(results["feature_leaderboard_df"].empty)
        self.assertFalse(results["feature_drift_df"].empty)
        self.assertFalse(results["era_regimes_df"].empty)

        self.assertIsInstance(build_macro_universe_figure(results), go.Figure)
        self.assertIsInstance(build_macro_feature_stability_figure(results), go.Figure)
        self.assertIsInstance(build_macro_regimes_and_drift_figure(results), go.Figure)

        reloaded = runner.load_saved_results()
        self.assertIsNotNone(reloaded)
        self.assertEqual(len(reloaded["era_summary_df"]), 18)

        html_path = export_macro_html_report(results, out_dir / "eda_macro_report.html")
        self.assertTrue(html_path.is_file())
        self.assertIn("Numerai v6.0 Unity", html_path.read_text(encoding="utf-8"))

        # Test background thread execution cleanly
        worker = runner.start_background_scan(
            split="validation",
            feature_set="small",
            era_stride=2,
            batch_size=4,
            max_workers=1,
            save_artifacts=False,
        )
        worker.join(timeout=15.0)
        self.assertFalse(worker.is_alive())
        self.assertEqual(runner.get_status()["state"], "completed")

    def test_tier1_and_tier2_widget_explorers_headless_methods(self) -> None:
        explorer = NumeraiUnityExplorer(self.store, profile=self.profile, random_state=42)
        dashboard = explorer.build_dashboard()
        self.assertIsNotNone(dashboard)

        fig1, _ = explorer.render_hygiene_overview(show_fig=False)
        fig2, _ = explorer.render_feature_signal(show_fig=False)
        fig3, _ = explorer.render_multi_target(show_fig=False)
        fig4, _ = explorer.render_ticker_extraction(show_fig=False)
        fig5, _ = explorer.render_group_drift(show_fig=False)
        unsup = explorer.render_unsupervised(show_fig=False)
        for fig in (fig1, fig2, fig3, fig4, fig5):
            self.assertIsInstance(fig, go.Figure)
        self.assertGreaterEqual(len(unsup), 1)

        cfg = explorer.export_slice_config()
        self.assertIn("extractor_params", cfg)

        macro_ui = NumeraiMacroExplorer(
            self.store,
            profile=self.profile,
            output_dir=self.tmp_root / "macro_ui_out",
            tier1_explorer=explorer,
        )
        self.assertIsNotNone(macro_ui.build_dashboard())
        macro_ui._on_pull_tier1(None)


class TestRealV6SmallSliceSmoke(unittest.TestCase):
    """Fast ~1% slice smoke test against real local data_folder/v6.0 Parquets when present."""

    def test_real_v6_micro_slice_and_tiny_macro_scan(self) -> None:
        real_dir = REPO_ROOT / "data_folder" / "v6.0"
        if not (real_dir / "features.json").is_file():
            self.skipTest("Local data_folder/v6.0 not present.")

        profile = detect_compute_profile(mode="laptop", probe_gpu=False)
        store = NumeraiParquetStore(
            data_version="v6.0",
            data_folder="data_folder",
            workspace_root=REPO_ROOT,
            auto_download=False,
            use_numerapi_fallback=False,
        )
        self.assertGreater(len(store.train_eras), 800)
        self.assertGreater(len(store.val_eras), 400)
        self.assertGreaterEqual(len(store.available_targets), 20)
        self.assertNotIn("feature_country", store.all_numeric_features)

        # Tiny ~1% slice: 4 recent validation eras, 15 features, max 2,000 rows
        tail_eras = store.val_eras[-4:]
        feats = store.resolve_feature_columns(feature_set="small", max_features=15)
        df = store.load_micro_slice(
            split="validation",
            era_range=(tail_eras[0], tail_eras[-1]),
            feature_cols=feats,
            target_cols=["target", "target_jupiter_60"],
            max_rows=2_000,
            include_benchmark=True,
        )
        self.assertGreater(len(df), 0)
        self.assertLessEqual(len(df), 2_000)

        hyg = compute_slice_hygiene_summary(df, feats, store.feature_groups)
        self.assertIsInstance(build_hygiene_overview_figure(hyg), go.Figure)

        with tempfile.TemporaryDirectory() as tmp_out:
            runner = NumeraiMacroRunner(store, profile=profile, output_dir=Path(tmp_out))
            macro_res = runner.run_macro_scan(
                split="validation",
                feature_set="small",
                era_range=(store.val_eras[0], store.val_eras[3]),
                era_stride=1,
                batch_size=2,
                max_workers=2,
                include_all_targets=False,
                save_artifacts=True,
            )
            self.assertEqual(macro_res["manifest"]["n_eras_processed"], 4)


if __name__ == "__main__":
    unittest.main()
