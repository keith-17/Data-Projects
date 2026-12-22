"""Hexagonal ranking & discrete-time survival adapters built on BaseRankingSurvivalEstimator."""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.base import BaseEstimator
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

try:
    from catboost import CatBoostClassifier
    CATBOOST_AVAILABLE = True
except ImportError:
    CatBoostClassifier = None
    CATBOOST_AVAILABLE = False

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
        pairwise_logit_name,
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
        pairwise_logit_name,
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


class BaseRankingSurvivalEstimator(BaseEstimator):
    """Parent class for ranking and discrete-time survival adapters."""

    model_display_name: str = "RankingSurvival"

    @staticmethod
    def select_feature_columns(frame: pd.DataFrame) -> List[str]:
        cols = [col for col in frame.columns if col.startswith(scaled_feature_prefix)]
        cols += [col for col in frame.columns if col.endswith("_na_te") or col.startswith("svd_sparse_")]
        return list(dict.fromkeys(cols))

    def prepare_matrix(self, frame: pd.DataFrame, fit_columns: bool = False, dtype=float) -> np.ndarray:
        if fit_columns:
            self.feature_cols_: List[str] = self.select_feature_columns(frame)
        return frame.loc[:, self.feature_cols_].to_numpy(dtype=dtype)

    @staticmethod
    def unpack_survival(y: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        times = np.clip(pd.to_numeric(y[TIME_COL], errors="coerce").to_numpy(dtype=float), 1e-3, None)
        events = pd.to_numeric(y[EVENT_COL], errors="coerce").to_numpy(dtype=int)
        return times, events

    @staticmethod
    def to_sksurv_target(y: pd.DataFrame):
        times, events = BaseRankingSurvivalEstimator.unpack_survival(y)
        return Surv.from_arrays(event=events.astype(bool), time=times)

    @staticmethod
    def orient_risk_sign(y: pd.DataFrame, raw_scores: np.ndarray) -> float:
        concordance = compute_lifelines_c_index(y, raw_scores)
        return 1.0 if (np.isfinite(concordance) and concordance >= 0.5) else -1.0

    def to_risk_series(self, risk_values: np.ndarray, index: pd.Index) -> pd.Series:
        return pd.Series(np.asarray(risk_values, dtype=float), index=index, name=self.model_display_name)


class FastSurvivalSVMEstimator(BaseRankingSurvivalEstimator):
    """Linear survival SVM adapter optimising comparable-pair ordering."""

    model_display_name = fast_survival_svm_name

    def __init__(
        self, alpha: float = 0.1, rank_ratio: float = 1.0, max_iter: int = 50,
        tol: float = 1e-5, random_state: int = DEFAULT_RANDOM_STATE,
    ) -> None:
        self.alpha = alpha
        self.rank_ratio = rank_ratio
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: pd.DataFrame) -> "FastSurvivalSVMEstimator":
        matrix = self.prepare_matrix(X, fit_columns=True)
        optimizer = "rbtree" if float(self.rank_ratio) >= 1.0 else "direct"
        self.model_ = FastSurvivalSVM(
            alpha=float(self.alpha), rank_ratio=float(self.rank_ratio), optimizer=optimizer,
            max_iter=int(self.max_iter), tol=float(self.tol), random_state=self.random_state,
        ).fit(matrix, self.to_sksurv_target(y))
        self.sign_ = self.orient_risk_sign(y, self.model_.predict(matrix))
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        matrix = self.prepare_matrix(X, fit_columns=False)
        return self.to_risk_series(self.sign_ * self.model_.predict(matrix), X.index)


class PairwiseDifferenceClassifier(BaseRankingSurvivalEstimator):
    """Binary classifier adapter on feature differences of comparable survival pairs."""

    model_display_name = pairwise_diff_name

    def __init__(
        self, base_model: str = "logistic", C: float = 1.0, tree_max_depth: int = 3,
        max_pairs: int = 20000, n_anchors: int = 64, random_state: int = DEFAULT_RANDOM_STATE,
    ) -> None:
        self.base_model = base_model
        self.C = C
        self.tree_max_depth = tree_max_depth
        self.max_pairs = max_pairs
        self.n_anchors = n_anchors
        self.random_state = random_state

    def sample_comparable_pairs(self, matrix: np.ndarray, times: np.ndarray, events: np.ndarray, generator: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
        event_idx = np.flatnonzero(events == 1)
        if len(event_idx) == 0:
            return np.empty((0, matrix.shape[1])), np.empty(0)
        event_t = times[event_idx][:, None]
        comparable = (times[None, :] > event_t) | ((times[None, :] == event_t) & (events[None, :] == 0))
        comparable[np.arange(len(event_idx)), event_idx] = False
        rows, cols = np.nonzero(comparable)
        if len(rows) == 0:
            return np.empty((0, matrix.shape[1])), np.empty(0)
        selected = generator.choice(len(rows), size=min(int(self.max_pairs), len(rows)), replace=False)
        diff = matrix[event_idx[rows[selected]]] - matrix[cols[selected]]
        return np.vstack([diff, -diff]), np.concatenate([np.ones(len(diff)), np.zeros(len(diff))])

    def fit(self, X: pd.DataFrame, y: pd.DataFrame) -> "PairwiseDifferenceClassifier":
        matrix = self.prepare_matrix(X, fit_columns=True)
        times, events = self.unpack_survival(y)
        generator = np.random.default_rng(self.random_state)
        self.anchors_ = matrix[generator.choice(len(matrix), size=min(int(self.n_anchors), len(matrix)), replace=False)]
        pair_x, pair_y = self.sample_comparable_pairs(matrix, times, events, generator)
        self.fitted_ = len(pair_x) > 0
        if not self.fitted_:
            return self
        self.model_ = (
            DecisionTreeClassifier(max_depth=int(self.tree_max_depth), min_samples_leaf=20, random_state=self.random_state)
            if self.base_model == "tree"
            else LogisticRegression(C=float(self.C), fit_intercept=False, max_iter=1000, random_state=self.random_state)
        ).fit(pair_x, pair_y)
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        matrix = self.prepare_matrix(X, fit_columns=False)
        if not self.fitted_:
            return self.to_risk_series(np.zeros(len(matrix)), X.index)
        risk = (
            self.model_.decision_function(matrix)
            if self.base_model == "logistic"
            else np.mean([self.model_.predict_proba(matrix - anchor)[:, 1] for anchor in self.anchors_], axis=0)
        )
        return self.to_risk_series(risk, X.index)


def compute_km_censor_survival(
    times: np.ndarray,
    events: np.ndarray,
    query_times: np.ndarray,
) -> np.ndarray:
    """Evaluate Kaplan-Meier censoring survival probability G(t) at query_times."""
    unique_t, inverse, counts = np.unique(times, return_inverse=True, return_counts=True)
    at_risk = np.cumsum(counts[::-1])[::-1]
    censored = np.bincount(inverse, weights=(1 - events).astype(float))
    surv_after = np.r_[1.0, np.cumprod(1.0 - censored / np.maximum(at_risk, 1.0))]
    return surv_after[np.searchsorted(unique_t, query_times, side="left")]


class MultiHorizonClassifier(BaseRankingSurvivalEstimator):
    """Multi-horizon binary classifier adapter with optional IPCW weights & CatBoost/ET backends."""

    model_display_name = multi_horizon_name

    def __init__(
        self, base_model: str = "logistic", C: float = 1.0, hgb_max_iter: int = 200,
        hgb_learning_rate: float = 0.05, hgb_max_depth: int = 3,
        horizons: Sequence[float] = (180.0, 365.0, 540.0, 730.0),
        use_ipcw_weights: bool = False, ipcw_clip_max: float = 5.0,
        catboost_iterations: int = 200, catboost_depth: int = 4,
        catboost_lr: float = 0.035, catboost_l2: float = 12.0,
        random_state: int = DEFAULT_RANDOM_STATE,
    ) -> None:
        self.base_model = base_model
        self.C = C
        self.hgb_max_iter = hgb_max_iter
        self.hgb_learning_rate = hgb_learning_rate
        self.hgb_max_depth = hgb_max_depth
        self.horizons = horizons
        self.use_ipcw_weights = use_ipcw_weights
        self.ipcw_clip_max = ipcw_clip_max
        self.catboost_iterations = catboost_iterations
        self.catboost_depth = catboost_depth
        self.catboost_lr = catboost_lr
        self.catboost_l2 = catboost_l2
        self.random_state = random_state

    def build_base_classifier(self):
        if self.base_model == "catboost" and CATBOOST_AVAILABLE:
            return CatBoostClassifier(
                iterations=int(self.catboost_iterations), depth=int(self.catboost_depth),
                learning_rate=float(self.catboost_lr), l2_leaf_reg=float(self.catboost_l2),
                random_seed=int(self.random_state), verbose=False, allow_writing_files=False,
            )
        if self.base_model == "extra_trees":
            return ExtraTreesClassifier(
                n_estimators=250, max_depth=int(self.hgb_max_depth) + 3, min_samples_leaf=10,
                max_features=0.5, random_state=self.random_state, n_jobs=1,
            )
        if self.base_model == "hgb":
            return HistGradientBoostingClassifier(
                max_iter=int(self.hgb_max_iter), learning_rate=float(self.hgb_learning_rate),
                max_depth=int(self.hgb_max_depth), min_samples_leaf=20, random_state=self.random_state,
            )
        return LogisticRegression(C=float(self.C), max_iter=1000, random_state=self.random_state)

    def fit(self, X: pd.DataFrame, y: pd.DataFrame) -> "MultiHorizonClassifier":
        matrix = self.prepare_matrix(X, fit_columns=True)
        times, events = self.unpack_survival(y)
        self.models_: List[Tuple[float, object]] = []
        for horizon in self.horizons:
            known = (events == 1) | (times > float(horizon))
            label = ((times <= float(horizon)) & (events == 1)).astype(int)
            if known.sum() < 20 or label[known].sum() < 5 or (1 - label[known]).sum() < 5:
                continue
            clf = self.build_base_classifier()
            if self.use_ipcw_weights:
                censor_surv = compute_km_censor_survival(times, events, np.minimum(times[known], float(horizon)))
                weights = 1.0 / np.clip(censor_surv, 1.0 / float(self.ipcw_clip_max), 1.0)
                clf.fit(matrix[known], label[known], sample_weight=weights)
            else:
                clf.fit(matrix[known], label[known])
            self.models_.append((float(horizon), clf))
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        matrix = self.prepare_matrix(X, fit_columns=False)
        if not self.models_:
            return self.to_risk_series(np.zeros(len(matrix)), X.index)
        risk = np.mean([model.predict_proba(matrix)[:, 1] for _, model in self.models_], axis=0)
        return self.to_risk_series(risk, X.index)


class PairwiseLogitRanker(BaseRankingSurvivalEstimator):
    """Direct L2 comparable-pairs logistic ranker solved via L-BFGS-B (smooth C-index surrogate)."""

    model_display_name = pairwise_logit_name

    def __init__(
        self, l2_penalty: float = 1.0, max_pairs: int = 200000,
        max_iter: int = 400, random_state: int = DEFAULT_RANDOM_STATE,
    ) -> None:
        self.l2_penalty = l2_penalty
        self.max_pairs = max_pairs
        self.max_iter = max_iter
        self.random_state = random_state

    @staticmethod
    def pairwise_logit_objective(
        weights: np.ndarray,
        matrix: np.ndarray,
        i_idx: np.ndarray,
        j_idx: np.ndarray,
        l2_penalty: float,
    ) -> Tuple[float, np.ndarray]:
        """Compute comparable-pairs logistic loss + L2 penalty and gradient."""
        scores = matrix @ weights
        delta = scores[j_idx] - scores[i_idx]
        probs = expit(delta) / max(len(i_idx), 1)
        n_rows = matrix.shape[0]
        row_grad = np.bincount(j_idx, weights=probs, minlength=n_rows) - np.bincount(i_idx, weights=probs, minlength=n_rows)
        loss = float(np.logaddexp(0.0, delta).mean()) + 0.5 * float(l2_penalty) * float(weights @ weights)
        grad = matrix.T @ row_grad + float(l2_penalty) * weights
        return loss, grad

    def fit(self, X: pd.DataFrame, y: pd.DataFrame) -> "PairwiseLogitRanker":
        matrix = self.prepare_matrix(X, fit_columns=True)
        times, events = self.unpack_survival(y)
        comparable = ((times[:, None] < times[None, :]) | ((times[:, None] == times[None, :]) & (events[None, :] == 0))) & (events[:, None] == 1)
        i_idx, j_idx = np.nonzero(comparable)
        if len(i_idx) == 0:
            self.coef_ = np.zeros(matrix.shape[1], dtype=float)
            return self
        if len(i_idx) > int(self.max_pairs):
            rng = np.random.default_rng(self.random_state)
            chosen = rng.choice(len(i_idx), size=int(self.max_pairs), replace=False)
            i_idx, j_idx = i_idx[chosen], j_idx[chosen]
        res = minimize(
            self.pairwise_logit_objective,
            np.zeros(matrix.shape[1], dtype=float),
            args=(matrix, i_idx, j_idx, float(self.l2_penalty)),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": int(self.max_iter)},
        )
        self.coef_ = res.x
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        matrix = self.prepare_matrix(X, fit_columns=False)
        return self.to_risk_series(matrix @ self.coef_, X.index)


class PycoxDiscreteHazardEstimator(BaseRankingSurvivalEstimator):
    """pycox discrete-time survival adapter (Logistic-Hazard or DeepHitSingle)."""

    model_display_name = pycox_discrete_name

    def __init__(
        self, model_type: str = "logistic_hazard", num_durations: int = 16,
        num_nodes: Sequence[int] = (32, 32), dropout: float = 0.1, learning_rate: float = 0.001,
        batch_size: int = 128, epochs: int = 60, patience: int = 10,
        alpha: float = 0.2, sigma: float = 0.1, random_state: int = DEFAULT_RANDOM_STATE,
    ) -> None:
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
        matrix = self.prepare_matrix(X, fit_columns=True, dtype=np.float32)
        times, events = self.unpack_survival(y)
        generator = np.random.default_rng(self.random_state)
        val_idx = generator.choice(len(times), size=max(8, int(0.15 * len(times))), replace=False)
        train_mask = np.ones(len(times), dtype=bool)
        train_mask[val_idx] = False
        labtrans = LabTransDiscreteTime(int(self.num_durations))
        y_train, y_val = labtrans.fit_transform(times[train_mask], events[train_mask]), labtrans.transform(times[val_idx], events[val_idx])
        net = tt.practical.MLPVanilla(matrix.shape[1], list(self.num_nodes), labtrans.out_features, batch_norm=True, dropout=float(self.dropout))
        self.model_ = (
            DeepHitSingle(net, tt.optim.Adam, alpha=float(self.alpha), sigma=float(self.sigma), duration_index=labtrans.cuts)
            if self.model_type == "deephit"
            else LogisticHazard(net, tt.optim.Adam, duration_index=labtrans.cuts)
        )
        self.model_.optimizer.set_lr(float(self.learning_rate))
        self.model_.fit(
            matrix[train_mask], y_train, batch_size=int(self.batch_size), epochs=int(self.epochs),
            callbacks=[tt.cb.EarlyStopping(patience=int(self.patience))],
            val_data=tt.tuplefy(matrix[val_idx], y_val), verbose=False,
        )
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        matrix = self.prepare_matrix(X, fit_columns=False, dtype=np.float32)
        return self.to_risk_series(-self.model_.predict_surv_df(matrix).to_numpy().mean(axis=0), X.index)


def build_survival_pipelines(random_state: int = DEFAULT_RANDOM_STATE) -> Dict[str, Pipeline]:
    """Composition root wiring SurvivalPreprocessor + ranking/discrete-time survival adapters."""
    pipelines: Dict[str, Pipeline] = {
        random_shuffle_name: Pipeline([("preprocessor", SurvivalPreprocessor()), ("model", RandomShuffleBaseline(random_state=random_state))]),
        pairwise_diff_name: Pipeline([("preprocessor", SurvivalPreprocessor()), ("model", PairwiseDifferenceClassifier(random_state=random_state))]),
        pairwise_logit_name: Pipeline([("preprocessor", SurvivalPreprocessor()), ("model", PairwiseLogitRanker(random_state=random_state))]),
        multi_horizon_name: Pipeline([("preprocessor", SurvivalPreprocessor()), ("model", MultiHorizonClassifier(random_state=random_state))]),
    }
    if SKSURV_AVAILABLE:
        pipelines[fast_survival_svm_name] = Pipeline([("preprocessor", SurvivalPreprocessor()), ("model", FastSurvivalSVMEstimator(random_state=random_state))])
    pipelines[penalised_coxph_name] = Pipeline([("preprocessor", SurvivalPreprocessor()), ("model", CoxPHSurvivalEstimator(feature_columns=default_five_block_scaled_columns))])
    pipelines[weibull_aft_name] = Pipeline([("preprocessor", SurvivalPreprocessor()), ("model", WeibullAFTSurvivalEstimator(feature_columns=default_five_block_scaled_columns))])
    if PYCOX_AVAILABLE:
        pipelines[pycox_discrete_name] = Pipeline([("preprocessor", SurvivalPreprocessor()), ("model", PycoxDiscreteHazardEstimator(random_state=random_state))])
    return pipelines
