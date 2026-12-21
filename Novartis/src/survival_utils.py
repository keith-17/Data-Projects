"""Ranking & discrete-time survival estimators: FastSurvivalSVM, pairwise-difference classifier,
multi-horizon binary classifiers, and pycox DeepHit / Logistic-Hazard."""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

try:
    from src.config import (
        DEFAULT_RANDOM_STATE,
        EVENT_COL,
        TIME_COL,
        blend_all_survival_name,
        blend_ranking_name,
        default_five_block_scaled_columns,
        fast_survival_svm_name,
        multi_horizon_name,
        pairwise_diff_name,
        penalised_coxph_name,
        pycox_discrete_name,
        random_shuffle_name,
        scaled_feature_prefix,
        weibull_aft_name,
    )
    from src.utils import SurvivalPreprocessor, compute_lifelines_c_index
    from src.baseline_utils import CoxPHSurvivalEstimator, RandomShuffleBaseline, WeibullAFTSurvivalEstimator
except ModuleNotFoundError:
    from config import (
        DEFAULT_RANDOM_STATE,
        EVENT_COL,
        TIME_COL,
        blend_all_survival_name,
        blend_ranking_name,
        default_five_block_scaled_columns,
        fast_survival_svm_name,
        multi_horizon_name,
        pairwise_diff_name,
        penalised_coxph_name,
        pycox_discrete_name,
        random_shuffle_name,
        scaled_feature_prefix,
        weibull_aft_name,
    )
    from utils import SurvivalPreprocessor, compute_lifelines_c_index
    from baseline_utils import CoxPHSurvivalEstimator, RandomShuffleBaseline, WeibullAFTSurvivalEstimator

try:
    from sksurv.svm import FastSurvivalSVM
    from sksurv.util import Surv
    SKSURV_AVAILABLE = True
except ImportError:
    FastSurvivalSVM = None
    Surv = None
    SKSURV_AVAILABLE = False
try:
    import torch
    import torchtuples as tt
    import pycox  # noqa: F401
    from pycox.models import DeepHitSingle, LogisticHazard
    from pycox.preprocessing.label_transforms import LabTransDiscreteTime
    PYCOX_AVAILABLE = True
except ImportError:
    torch = None
    tt = None
    DeepHitSingle = None
    LogisticHazard = None
    LabTransDiscreteTime = None
    PYCOX_AVAILABLE = False


def _select_feature_columns(frame: pd.DataFrame) -> List[str]:
    cols = [c for c in frame.columns if c.startswith(scaled_feature_prefix)]
    cols += [c for c in frame.columns if c.endswith("_na_te") or c.startswith("svd_sparse_")]
    return list(dict.fromkeys(cols))


def _to_sksurv_target(y: pd.DataFrame):
    return Surv.from_arrays(
        event=pd.to_numeric(y[EVENT_COL], errors="coerce").to_numpy(dtype=bool),
        time=pd.to_numeric(y[TIME_COL], errors="coerce").to_numpy(dtype=float),
    )


def _orient_risk_sign(y: pd.DataFrame, raw_scores) -> float:
    """Auto-calibrate orientation on TRAIN ONLY: +1 if higher score already means earlier event."""
    c = compute_lifelines_c_index(y, raw_scores)
    return 1.0 if (np.isfinite(c) and c >= 0.5) else -1.0


class FastSurvivalSVMEstimator(BaseEstimator):
    """Linear survival SVM optimising comparable-pair ordering (rank_ratio=1 => pure C-index surrogate).

    Score orientation auto-calibrated on TRAIN ONLY (sksurv versions differ in sign convention).
    """

    def __init__(self, alpha: float = 0.1, rank_ratio: float = 1.0, max_iter: int = 50,
                 tol: float = 1e-5, random_state: int = DEFAULT_RANDOM_STATE) -> None:
        self.alpha = alpha
        self.rank_ratio = rank_ratio
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: pd.DataFrame) -> "FastSurvivalSVMEstimator":
        self.feature_cols_: List[str] = _select_feature_columns(X)
        matrix = X.loc[:, self.feature_cols_].to_numpy(dtype=float)
        optimizer = "rbtree" if float(self.rank_ratio) >= 1.0 else "direct"
        self.model_ = FastSurvivalSVM(
            alpha=float(self.alpha), rank_ratio=float(self.rank_ratio), optimizer=optimizer,
            max_iter=int(self.max_iter), tol=float(self.tol), random_state=self.random_state,
        )
        self.model_.fit(matrix, _to_sksurv_target(y))
        self.sign_ = _orient_risk_sign(y, self.model_.predict(matrix))
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        matrix = X.loc[:, self.feature_cols_].to_numpy(dtype=float)
        risk = self.sign_ * self.model_.predict(matrix)
        return pd.Series(risk, index=X.index, name=fast_survival_svm_name)


class PairwiseDifferenceClassifier(BaseEstimator):
    """Binary classifier on feature DIFFERENCES of comparable pairs: P(i progresses before j).

    Logistic base => global risk = decision_function (exact win-rate ordering, antisymmetric).
    Tree base => risk = mean win-rate against fixed training anchors.
    """

    def __init__(self, base_model: str = "logistic", C: float = 1.0, tree_max_depth: int = 3,
                 max_pairs: int = 20000, n_anchors: int = 64,
                 random_state: int = DEFAULT_RANDOM_STATE) -> None:
        self.base_model = base_model
        self.C = C
        self.tree_max_depth = tree_max_depth
        self.max_pairs = max_pairs
        self.n_anchors = n_anchors
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: pd.DataFrame) -> "PairwiseDifferenceClassifier":
        self.feature_cols_: List[str] = _select_feature_columns(X)
        matrix = X.loc[:, self.feature_cols_].to_numpy(dtype=float)
        times = pd.to_numeric(y[TIME_COL], errors="coerce").to_numpy(dtype=float)
        events = pd.to_numeric(y[EVENT_COL], errors="coerce").to_numpy(dtype=int)
        rng = np.random.default_rng(self.random_state)
        anchor_idx = rng.choice(len(matrix), size=min(int(self.n_anchors), len(matrix)), replace=False)
        self.anchors_ = matrix[anchor_idx]
        self.fitted_ = False
        event_idx = np.flatnonzero(events == 1)
        if len(event_idx) == 0:
            return self
        event_t = times[event_idx][:, None]
        comparable = (times[None, :] > event_t) | ((times[None, :] == event_t) & (events[None, :] == 0))
        comparable[np.arange(len(event_idx)), event_idx] = False
        rows, cols = np.nonzero(comparable)
        if len(rows) == 0:
            return self
        first, second = event_idx[rows], cols
        sel = rng.choice(len(first), size=min(int(self.max_pairs), len(first)), replace=False)
        diff = matrix[first[sel]] - matrix[second[sel]]
        pair_x = np.vstack([diff, -diff])
        pair_y = np.concatenate([np.ones(len(diff)), np.zeros(len(diff))])
        if self.base_model == "tree":
            self.model_ = DecisionTreeClassifier(max_depth=int(self.tree_max_depth), min_samples_leaf=20, random_state=self.random_state)
        else:
            self.model_ = LogisticRegression(C=float(self.C), fit_intercept=False, max_iter=1000, random_state=self.random_state)
        self.model_.fit(pair_x, pair_y)
        self.fitted_ = True
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        matrix = X.loc[:, self.feature_cols_].to_numpy(dtype=float)
        if not self.fitted_:
            return pd.Series(np.zeros(len(matrix)), index=X.index, name=pairwise_diff_name)
        if self.base_model == "logistic":
            risk = self.model_.decision_function(matrix)
        else:
            risk = np.mean([self.model_.predict_proba(matrix - anchor)[:, 1] for anchor in self.anchors_], axis=0)
        return pd.Series(risk, index=X.index, name=pairwise_diff_name)


class MultiHorizonClassifier(BaseEstimator):
    """Separate binary classifiers at fixed horizons (censored-before-horizon rows excluded);
    risk = mean P(progressed by horizon), letting feature effects change/fade over time."""

    def __init__(self, base_model: str = "logistic", C: float = 1.0, hgb_max_iter: int = 200,
                 hgb_learning_rate: float = 0.05, hgb_max_depth: int = 3,
                 horizons: Sequence[float] = (180.0, 365.0, 540.0, 730.0),
                 random_state: int = DEFAULT_RANDOM_STATE) -> None:
        self.base_model = base_model
        self.C = C
        self.hgb_max_iter = hgb_max_iter
        self.hgb_learning_rate = hgb_learning_rate
        self.hgb_max_depth = hgb_max_depth
        self.horizons = horizons
        self.random_state = random_state

    def _make_base(self):
        if self.base_model == "hgb":
            return HistGradientBoostingClassifier(
                max_iter=int(self.hgb_max_iter), learning_rate=float(self.hgb_learning_rate),
                max_depth=int(self.hgb_max_depth), min_samples_leaf=20, random_state=self.random_state,
            )
        return LogisticRegression(C=float(self.C), max_iter=1000, random_state=self.random_state)

    def fit(self, X: pd.DataFrame, y: pd.DataFrame) -> "MultiHorizonClassifier":
        self.feature_cols_: List[str] = _select_feature_columns(X)
        matrix = X.loc[:, self.feature_cols_].to_numpy(dtype=float)
        times = pd.to_numeric(y[TIME_COL], errors="coerce").to_numpy(dtype=float)
        events = pd.to_numeric(y[EVENT_COL], errors="coerce").to_numpy(dtype=int)
        self.models_: List[Tuple[float, object]] = []
        for horizon in self.horizons:
            known = (events == 1) | (times > float(horizon))
            label = ((times <= float(horizon)) & (events == 1)).astype(int)
            if known.sum() < 20 or label[known].sum() < 5 or (1 - label[known]).sum() < 5:
                continue
            model = self._make_base()
            model.fit(matrix[known], label[known])
            self.models_.append((float(horizon), model))
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        matrix = X.loc[:, self.feature_cols_].to_numpy(dtype=float)
        if not self.models_:
            return pd.Series(np.zeros(len(matrix)), index=X.index, name=multi_horizon_name)
        risk = np.mean([model.predict_proba(matrix)[:, 1] for _, model in self.models_], axis=0)
        return pd.Series(risk, index=X.index, name=multi_horizon_name)


class PycoxDiscreteHazardEstimator(BaseEstimator):
    """pycox discrete-time survival net (Logistic-Hazard or DeepHitSingle) with an MLPVanilla backbone.

    Risk = negative mean predicted survival over the discretised time grid (short-RMST surrogate).
    """

    def __init__(self, model_type: str = "logistic_hazard", num_durations: int = 16,
                 num_nodes: Sequence[int] = (32, 32), dropout: float = 0.1, learning_rate: float = 0.001,
                 batch_size: int = 128, epochs: int = 60, patience: int = 10,
                 alpha: float = 0.2, sigma: float = 0.1,
                 random_state: int = DEFAULT_RANDOM_STATE) -> None:
        self.model_type = model_type
        self.num_durations = num_durations
        self.num_nodes = num_nodes
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.epochs = epochs
        self.patience = patience
        self.alpha = alpha
        self.sigma = sigma
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: pd.DataFrame) -> "PycoxDiscreteHazardEstimator":
        torch.manual_seed(int(self.random_state))
        self.feature_cols_: List[str] = _select_feature_columns(X)
        matrix = X.loc[:, self.feature_cols_].to_numpy(dtype=np.float32)
        times = np.clip(pd.to_numeric(y[TIME_COL], errors="coerce").to_numpy(dtype=float), 1e-3, None)
        events = pd.to_numeric(y[EVENT_COL], errors="coerce").to_numpy(dtype=int)
        rng = np.random.default_rng(self.random_state)
        val_idx = rng.choice(len(times), size=max(8, int(0.15 * len(times))), replace=False)
        train_mask = np.ones(len(times), dtype=bool)
        train_mask[val_idx] = False
        labtrans = LabTransDiscreteTime(int(self.num_durations))
        y_train = labtrans.fit_transform(times[train_mask], events[train_mask])
        y_val = labtrans.transform(times[val_idx], events[val_idx])
        net = tt.practical.MLPVanilla(
            matrix.shape[1], list(self.num_nodes), labtrans.out_features,
            batch_norm=True, dropout=float(self.dropout),
        )
        if self.model_type == "deephit":
            self.model_ = DeepHitSingle(net, tt.optim.Adam, alpha=float(self.alpha), sigma=float(self.sigma), duration_index=labtrans.cuts)
        else:
            self.model_ = LogisticHazard(net, tt.optim.Adam, duration_index=labtrans.cuts)
        self.model_.optimizer.set_lr(float(self.learning_rate))
        self.model_.fit(
            matrix[train_mask], y_train, batch_size=int(self.batch_size), epochs=int(self.epochs),
            callbacks=[tt.cb.EarlyStopping(patience=int(self.patience))],
            val_data=tt.tuplefy(matrix[val_idx], y_val), verbose=False,
        )
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        matrix = X.loc[:, self.feature_cols_].to_numpy(dtype=np.float32)
        surv = self.model_.predict_surv_df(matrix)
        risk = -surv.to_numpy().mean(axis=0)
        return pd.Series(risk, index=X.index, name=pycox_discrete_name)


def build_survival_pipelines(random_state: int = DEFAULT_RANDOM_STATE) -> Dict[str, Pipeline]:
    """Ordered ranking / discrete-time survival pipelines (optional deps skipped gracefully)."""
    pipelines: Dict[str, Pipeline] = {
        random_shuffle_name: Pipeline([("preprocessor", SurvivalPreprocessor()), ("model", RandomShuffleBaseline(random_state=random_state))]),
        pairwise_diff_name: Pipeline([("preprocessor", SurvivalPreprocessor()), ("model", PairwiseDifferenceClassifier(random_state=random_state))]),
        multi_horizon_name: Pipeline([("preprocessor", SurvivalPreprocessor()), ("model", MultiHorizonClassifier(random_state=random_state))]),
    }
    if SKSURV_AVAILABLE:
        pipelines[fast_survival_svm_name] = Pipeline([("preprocessor", SurvivalPreprocessor()), ("model", FastSurvivalSVMEstimator(random_state=random_state))])
    pipelines[penalised_coxph_name] = Pipeline(
        [("preprocessor", SurvivalPreprocessor()), ("model", CoxPHSurvivalEstimator(feature_columns=default_five_block_scaled_columns))]
    )
    pipelines[weibull_aft_name] = Pipeline(
        [("preprocessor", SurvivalPreprocessor()), ("model", WeibullAFTSurvivalEstimator(feature_columns=default_five_block_scaled_columns))]
    )
    if PYCOX_AVAILABLE:
        pipelines[pycox_discrete_name] = Pipeline([("preprocessor", SurvivalPreprocessor()), ("model", PycoxDiscreteHazardEstimator(random_state=random_state))])
    return pipelines