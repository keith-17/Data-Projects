"""Behavioral & mutation-resistant tests for baseline, RF, GBM, and ranking survival adapters."""
from __future__ import annotations

import numpy as np
import pytest
from sklearn.base import clone

from baseline_utils import (
    CoxPHSurvivalEstimator,
    CoxRidgeEstimator,
    RandomShuffleBaseline,
    WeibullAFTSurvivalEstimator,
)
from config import EVENT_COL, TIME_COL
from gbm_utils import (
    LIGHTGBM_AVAILABLE,
    XGBOOST_AVAILABLE,
    DeepLightGBMCoxEstimator,
    LightGBMCoxEstimator,
    LightGBMIPCWEstimator,
    XGBoostAFTEstimator,
    XGBoostCoxEstimator,
)
from metrics import harrell_c_index
from rf_utils import MartingaleForestEstimator, RandomForestSurvivalEstimator
from survival_utils import MultiHorizonClassifier, PairwiseDifferenceClassifier, PairwiseLogitRanker


def _c_index_for(survival_frame, risk_series) -> float:
    return float(
        harrell_c_index(
            survival_frame[TIME_COL].to_numpy(dtype=float),
            survival_frame[EVENT_COL].to_numpy(dtype=int),
            risk_series.to_numpy(dtype=float),
        )
    )


def test_random_shuffle_baseline_is_reproducible_and_aligned(synthetic_survival_dataset):
    # Given a survival dataset and two seeded RandomShuffleBaseline instances
    features, survival = synthetic_survival_dataset
    first = RandomShuffleBaseline(random_state=7).fit(features, survival)
    second = clone(first).fit(features, survival)

    # When predicting risk scores
    pred_first = first.predict(features)
    pred_second = second.predict(features)

    # Then predictions are identical, finite, and aligned to features.index
    assert pred_first.index.equals(features.index)
    assert np.allclose(pred_first.to_numpy(), pred_second.to_numpy())


@pytest.mark.parametrize("estimator_cls", [CoxPHSurvivalEstimator, WeibullAFTSurvivalEstimator])
def test_lifelines_adapters_recover_signal_direction(synthetic_survival_dataset, estimator_cls):
    # Given synthetic survival data with strong true signal
    features, survival = synthetic_survival_dataset
    train_x, test_x = features.head(70), features.tail(30)
    train_y, test_y = survival.head(70), survival.tail(30)
    model = clone(estimator_cls(use_only_five_blocks=False, penalizer=0.2))

    # When fitting on train and predicting on held-out test
    model.fit(train_x, train_y)
    risk = model.predict(test_x)

    # Then held-out concordance exceeds 0.70 (catches inverted risk sign bugs)
    assert risk.index.equals(test_x.index)
    assert np.isfinite(risk).all()
    assert _c_index_for(test_y, risk) > 0.70


def test_random_forest_adapter_clones_fits_and_ranks_correctly(synthetic_survival_dataset):
    # Given synthetic survival data
    features, survival = synthetic_survival_dataset
    train_x, test_x = features.head(70), features.tail(30)
    train_y, test_y = survival.head(70), survival.tail(30)
    model = clone(RandomForestSurvivalEstimator(n_estimators=40, max_depth=4, random_state=42))

    # When fitting and predicting
    model.fit(train_x, train_y)
    risk = model.predict(test_x)

    # Then predictions are finite and concordant
    assert risk.index.equals(test_x.index)
    assert np.isfinite(risk).all()
    assert _c_index_for(test_y, risk) > 0.65


@pytest.mark.skipif(not XGBOOST_AVAILABLE, reason="xgboost not installed")
@pytest.mark.parametrize("objective_mode", ["cox", "aft"])
def test_xgboost_adapter_both_objectives_rank_positively(synthetic_survival_dataset, objective_mode):
    # Given synthetic survival data and XGBoost in Cox or AFT mode
    features, survival = synthetic_survival_dataset
    train_x, test_x = features.head(70), features.tail(30)
    train_y, test_y = survival.head(70), survival.tail(30)
    model = clone(XGBoostCoxEstimator(objective_mode=objective_mode, n_estimators=30, max_depth=3, random_state=42))

    # When fitting and predicting
    model.fit(train_x, train_y)
    risk = model.predict(test_x)

    # Then risk orientation is positive (higher risk = earlier event)
    assert np.isfinite(risk).all()
    assert _c_index_for(test_y, risk) > 0.65


@pytest.mark.skipif(not LIGHTGBM_AVAILABLE, reason="lightgbm not installed")
@pytest.mark.parametrize("estimator_cls", [LightGBMCoxEstimator, DeepLightGBMCoxEstimator])
def test_lightgbm_and_dart_adapters_fit_and_rank(synthetic_survival_dataset, estimator_cls):
    # Given synthetic survival data
    features, survival = synthetic_survival_dataset
    train_x, test_x = features.head(70), features.tail(30)
    train_y, test_y = survival.head(70), survival.tail(30)
    model = clone(estimator_cls(n_estimators=25, max_depth=3, num_leaves=7, min_child_samples=8, random_state=42))

    # When fitting and predicting
    model.fit(train_x, train_y)
    risk = model.predict(test_x)

    # Then predictions are finite and concordant
    assert np.isfinite(risk).all()
    assert _c_index_for(test_y, risk) > 0.60


def test_pairwise_and_multi_horizon_handle_all_censored_gracefully(synthetic_survival_dataset, all_censored_survival_frame):
    # Given a degenerate dataset where zero events occurred
    features, _ = synthetic_survival_dataset
    pairwise = PairwiseDifferenceClassifier(random_state=42)
    multi = MultiHorizonClassifier(random_state=42)

    # When fitting and predicting on all-censored targets
    pairwise.fit(features, all_censored_survival_frame)
    multi.fit(features, all_censored_survival_frame)
    pred_pair = pairwise.predict(features)
    pred_multi = multi.predict(features)

    # Then both return finite zero fallback vectors instead of raising
    assert np.allclose(pred_pair.to_numpy(), 0.0)
    assert np.allclose(pred_multi.to_numpy(), 0.0)


def test_cox_ridge_and_pairwise_logit_recover_signal_direction(synthetic_survival_dataset):
    # Given synthetic survival data with strong true signal
    features, survival = synthetic_survival_dataset
    train_x, test_x = features.head(70), features.tail(30)
    train_y, test_y = survival.head(70), survival.tail(30)

    # When fitting CoxRidgeEstimator and PairwiseLogitRanker
    cox_ridge = clone(CoxRidgeEstimator(l2_penalty=0.5)).fit(train_x, train_y)
    pair_logit = clone(PairwiseLogitRanker(l2_penalty=1.0)).fit(train_x, train_y)

    # Then both produce finite predictions with strong concordance (> 0.70)
    for model in (cox_ridge, pair_logit):
        risk = model.predict(test_x)
        assert risk.index.equals(test_x.index)
        assert np.isfinite(risk).all()
        assert _c_index_for(test_y, risk) > 0.70


def test_martingale_forest_and_ipcw_multi_horizon_rank_positively(synthetic_survival_dataset):
    # Given synthetic survival data
    features, survival = synthetic_survival_dataset
    train_x, test_x = features.head(70), features.tail(30)
    train_y, test_y = survival.head(70), survival.tail(30)

    # When fitting MartingaleForestEstimator and IPCW-weighted MultiHorizonClassifier
    et_mart = clone(MartingaleForestEstimator(n_estimators=40, max_depth=5, random_state=42)).fit(train_x, train_y)
    ipcw_mh = clone(MultiHorizonClassifier(base_model="logistic", use_ipcw_weights=True, random_state=42)).fit(train_x, train_y)

    # Then both rank held-out survival positively
    for model in (et_mart, ipcw_mh):
        risk = model.predict(test_x)
        assert np.isfinite(risk).all()
        assert _c_index_for(test_y, risk) > 0.65


@pytest.mark.skipif(not (XGBOOST_AVAILABLE and LIGHTGBM_AVAILABLE), reason="xgboost or lightgbm not installed")
def test_xgboost_aft_and_lightgbm_ipcw_rank_positively(synthetic_survival_dataset):
    # Given synthetic survival data
    features, survival = synthetic_survival_dataset
    train_x, test_x = features.head(70), features.tail(30)
    train_y, test_y = survival.head(70), survival.tail(30)

    # When fitting XGBoostAFTEstimator and LightGBMIPCWEstimator
    xgb_aft = clone(XGBoostAFTEstimator(n_estimators=30, max_depth=3, aft_loss_distribution="logistic", random_state=42)).fit(train_x, train_y)
    lgb_ipcw = clone(LightGBMIPCWEstimator(n_estimators=30, max_depth=3, num_leaves=7, min_child_samples=8, random_state=42)).fit(train_x, train_y)

    # Then both recover positive survival concordance
    for model in (xgb_aft, lgb_ipcw):
        risk = model.predict(test_x)
        assert np.isfinite(risk).all()
        assert _c_index_for(test_y, risk) > 0.60
