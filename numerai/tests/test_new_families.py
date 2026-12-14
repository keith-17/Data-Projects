"""Unit tests for Feature-Wise regime extractors and Family 1 / 4A / 4B estimators."""

from __future__ import annotations

import unittest

import numpy as np
from sklearn.base import clone

from _fixtures import make_synthetic_numerai_panel
from econometric_ts_utils import build_econometric_pipelines
from linear_models_utils import build_linear_pipelines
from state_sequencing_utils import build_state_sequencing_pipelines
from utils import NumeraiExtractions

ERA_COL = "era"
TARGET_COL = "target"


class TestRegimeExtractorFeatures(unittest.TestCase):
    """Verify all Feature-Wise additions (42–47) in NumeraiExtractions."""

    def test_all_feature_wise_options_fit_and_transform(self) -> None:
        df, feature_cols = make_synthetic_numerai_panel(n_eras=10, n_tickers=30, n_features=12)
        train_df = df.loc[df[ERA_COL] <= 7].copy()
        val_df = df.loc[df[ERA_COL] > 7].copy()

        ext = NumeraiExtractions(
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


class TestModelFamilies(unittest.TestCase):
    """Verify clone, fit, and finite predictions for Family 1, 4A, and 4B pipelines."""

    def setUp(self) -> None:
        df, _ = make_synthetic_numerai_panel(n_eras=10, n_tickers=24, n_features=10)
        self.train_df = df.loc[df[ERA_COL] <= 7].copy()
        self.val_df = df.loc[df[ERA_COL] > 7].copy()
        self.y_train = self.train_df[TARGET_COL]

    def _assert_pipeline_suite(self, pipelines: dict) -> None:
        for name, pipe in pipelines.items():
            cloned = clone(pipe)
            cloned.fit(self.train_df, self.y_train)
            preds = cloned.predict(self.val_df)
            self.assertEqual(len(preds), len(self.val_df), f"{name} prediction length mismatch")
            self.assertTrue(np.all(np.isfinite(preds)), f"{name} produced non-finite predictions")

    def test_linear_family_pipelines(self) -> None:
        pipes = build_linear_pipelines()
        self._assert_pipeline_suite(pipes)

    def test_econometric_ts_pipelines(self) -> None:
        pipes = build_econometric_pipelines()
        self._assert_pipeline_suite(pipes)

    def test_state_sequencing_pipelines(self) -> None:
        pipes = build_state_sequencing_pipelines()
        self._assert_pipeline_suite(pipes)


if __name__ == "__main__":
    unittest.main()
