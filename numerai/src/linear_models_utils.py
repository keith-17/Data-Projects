"""linear_models_utils.py — Family 1 Linear Models inheriting BaseNumeraiEstimator.

Covers all Family 1 models (2–16; #1 RidgeBaseline lives in `baseline_utils.py`):
  - ElasticNet, Huber, Quantile, Fama-MacBeth, Pooled era-weighted regression,
  - PLS, Logistic on sign, Linear SVR, Spline Ridge (GAM), Bayesian Ridge,
  - Sparse linear (Lasso / ARD / Lars / OMP), Classical (OLS / WLS / fixed effects),
  - Robust (RANSAC / Theil-Sen), Online era-by-era (SGD / Passive-Aggressive),
  - Classification (LDA / Gaussian Naive Bayes).
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import (
    ARDRegression,
    BayesianRidge,
    ElasticNet,
    HuberRegressor,
    Lars,
    Lasso,
    LinearRegression,
    LogisticRegression,
    OrthogonalMatchingPursuit,
    QuantileRegressor,
    RANSACRegressor,
    Ridge,
    SGDRegressor,
    TheilSenRegressor,
)
try:
    from sklearn.linear_model import PassiveAggressiveRegressor
except ImportError:
    PassiveAggressiveRegressor = None
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import SplineTransformer
from sklearn.svm import LinearSVR

from baseline_utils import BaseNumeraiEstimator, RidgeBaseline, _slice_cols_float64
from utils import NumeraiExtractions


LINEAR_MODEL_ALIASES: Dict[str, str] = {
    "elasticnet": "elasticnet",
    "huber": "huber",
    "quantile": "quantile",
    "fama_macbeth": "fama_macbeth",
    "pooled_era_weighted": "pooled_era_weighted",
    "pls": "pls",
    "logistic_sign": "logistic_sign",
    "linear_svr": "linear_svr",
    "spline_ridge": "spline_ridge",
    "bayesian_ridge": "bayesian_ridge",
    "lasso": "lasso",
    "ard": "ard",
    "lars": "lars",
    "omp": "omp",
    "ols": "ols",
    "wls": "wls",
    "fixed_effects": "fixed_effects",
    "ransac": "ransac",
    "theil_sen": "theil_sen",
    "sgd": "sgd",
    "passive_aggressive": "passive_aggressive",
    "lda": "lda",
    "gaussian_nb": "gaussian_nb",
}


def _fit_fama_macbeth(
    X_scaled: np.ndarray,
    y_arr: np.ndarray,
    era_values: Optional[np.ndarray],
    weights: np.ndarray,
    alpha: float,
) -> Tuple[float, np.ndarray]:
    """Fit per-era cross-sectional Ridge regressions and return weighted average (intercept, coef)."""
    n_feat = X_scaled.shape[1]
    if era_values is None:
        reg = Ridge(alpha=max(1e-4, float(alpha)))
        reg.fit(X_scaled, y_arr, sample_weight=weights)
        return float(reg.intercept_), np.asarray(reg.coef_, dtype=np.float64).ravel()

    era_arr = np.asarray(era_values).ravel()
    unique_eras = np.sort(np.unique(era_arr))
    coefs: List[np.ndarray] = []
    intercepts: List[float] = []
    era_w: List[float] = []
    eff_alpha = max(1e-4, float(alpha))
    for era_val in unique_eras:
        mask = era_arr == era_val
        if int(np.sum(mask)) < max(5, min(n_feat + 1, 10)):
            continue
        reg = Ridge(alpha=eff_alpha)
        reg.fit(X_scaled[mask], y_arr[mask])
        coefs.append(np.asarray(reg.coef_, dtype=np.float64).ravel())
        intercepts.append(float(reg.intercept_))
        era_w.append(float(np.mean(weights[mask])))

    if not coefs:
        reg = Ridge(alpha=eff_alpha)
        reg.fit(X_scaled, y_arr, sample_weight=weights)
        return float(reg.intercept_), np.asarray(reg.coef_, dtype=np.float64).ravel()

    w_arr = np.maximum(np.asarray(era_w, dtype=np.float64), 0.0)
    w_sum = float(np.sum(w_arr))
    w_norm = (w_arr / w_sum) if w_sum > 1e-12 else np.full(len(coefs), 1.0 / len(coefs))
    coef_mat = np.vstack(coefs)
    avg_coef = np.sum(coef_mat * w_norm[:, None], axis=0)
    avg_intercept = float(np.sum(np.asarray(intercepts, dtype=np.float64) * w_norm))
    return avg_intercept, avg_coef


def _fit_online_era_by_era(
    estimator: Any,
    X_scaled: np.ndarray,
    y_arr: np.ndarray,
    era_values: Optional[np.ndarray],
) -> Any:
    """Fit an online linear model (`SGDRegressor` / `PassiveAggressiveRegressor`) era by era."""
    if era_values is None:
        estimator.fit(X_scaled, y_arr)
        return estimator
    era_arr = np.asarray(era_values).ravel()
    for era_val in np.sort(np.unique(era_arr)):
        mask = era_arr == era_val
        if np.any(mask):
            estimator.partial_fit(X_scaled[mask], y_arr[mask])
    return estimator


def _build_sklearn_linear_estimator(
    model_type: str,
    *,
    alpha: float,
    l1_ratio: float,
    epsilon: float,
    quantile: float,
    c_param: float,
    n_components: int,
    n_knots: int,
    spline_degree: int,
    n_nonzero_coefs: int,
    random_state: int,
    n_features: int,
) -> Any:
    """Construct the underlying scikit-learn estimator for a normalized linear `model_type`."""
    rs = int(random_state)
    if model_type == "elasticnet":
        return ElasticNet(alpha=max(1e-6, float(alpha)), l1_ratio=float(np.clip(l1_ratio, 0.0, 1.0)), max_iter=1000, random_state=rs)
    if model_type == "huber":
        return HuberRegressor(alpha=max(0.0, float(alpha)), epsilon=max(1.01, float(epsilon)), max_iter=300)
    if model_type == "quantile":
        return QuantileRegressor(quantile=float(np.clip(quantile, 0.05, 0.95)), alpha=max(0.0, float(alpha)), solver="highs")
    if model_type == "pooled_era_weighted":
        return Ridge(alpha=max(1e-4, float(alpha)))
    if model_type == "pls":
        eff_nc = max(1, min(int(n_components), max(1, n_features)))
        return PLSRegression(n_components=eff_nc)
    if model_type == "logistic_sign":
        return LogisticRegression(C=max(1e-4, float(c_param)), max_iter=500, random_state=rs)
    if model_type == "linear_svr":
        return LinearSVR(C=max(1e-4, float(c_param)), epsilon=max(0.0, float(epsilon)), max_iter=2000, random_state=rs)
    if model_type == "spline_ridge":
        return Pipeline(
            [
                ("spline", SplineTransformer(n_knots=max(3, int(n_knots)), degree=max(1, min(3, int(spline_degree))))),
                ("ridge", Ridge(alpha=max(1e-4, float(alpha)))),
            ]
        )
    if model_type == "bayesian_ridge":
        return BayesianRidge(alpha_1=max(1e-8, float(alpha)), lambda_1=max(1e-8, float(alpha)))
    if model_type == "lasso":
        return Lasso(alpha=max(1e-6, float(alpha)), max_iter=1000, random_state=rs)
    if model_type == "ard":
        return ARDRegression(alpha_1=max(1e-8, float(alpha)), lambda_1=max(1e-8, float(alpha)), max_iter=200)
    if model_type == "lars":
        return Lars(n_nonzero_coefs=max(1, min(int(n_nonzero_coefs), max(1, n_features))))
    if model_type == "omp":
        return OrthogonalMatchingPursuit(n_nonzero_coefs=max(1, min(int(n_nonzero_coefs), max(1, n_features))))
    if model_type in ("ols", "wls", "fixed_effects"):
        return LinearRegression()
    if model_type == "ransac":
        return RANSACRegressor(estimator=Ridge(alpha=max(1e-4, float(alpha))), min_samples=0.5, random_state=rs, max_trials=50)
    if model_type == "theil_sen":
        return TheilSenRegressor(random_state=rs, max_subpopulation=5000, max_iter=150)
    if model_type == "sgd":
        return SGDRegressor(alpha=max(1e-6, float(alpha)), max_iter=1000, random_state=rs)
    if model_type == "passive_aggressive":
        if PassiveAggressiveRegressor is not None:
            return PassiveAggressiveRegressor(C=max(1e-4, float(c_param)), max_iter=1000, random_state=rs)
        return SGDRegressor(
            loss="epsilon_insensitive",
            epsilon=0.1,
            penalty=None,
            learning_rate="pa1",
            eta0=max(1e-4, float(c_param)),
            max_iter=1000,
            random_state=rs,
        )
    if model_type == "lda":
        return LinearDiscriminantAnalysis()
    if model_type == "gaussian_nb":
        return GaussianNB()
    raise ValueError(f"Unsupported linear model_type: {model_type!r}")


class LinearFamilyNumeraiEstimator(BaseNumeraiEstimator):
    """Unified Family 1 Linear Estimator (models 2–16) inheriting BaseNumeraiEstimator."""

    def __init__(
        self,
        extractor: Optional[NumeraiExtractions] = None,
        model_type: str = "elasticnet",
        alpha: float = 0.01,
        l1_ratio: float = 0.5,
        epsilon: float = 1.35,
        quantile: float = 0.5,
        c_param: float = 1.0,
        n_components: int = 4,
        n_knots: int = 4,
        spline_degree: int = 2,
        n_nonzero_coefs: int = 10,
        max_fit_rows: int = 50_000,
        top_k: Optional[int] = None,
        correlation_method: Optional[str] = "pandas_mean",
        abs_corr: bool = True,
        era_weighting: Optional[str] = None,
        recency_decay: Optional[float] = 0.005,
        prediction_transform: Optional[str] = None,
        bias_correction: Optional[str] = None,
        walk_forward_step_eras: Optional[int] = None,
        walk_forward_window: str = "expanding",
        target_horizon_eras: int = 12,
        era_stride: int = 1,
        era_col: str = "era",
        target_col: str = "target",
        verbose: int = 0,
        random_state: int = 42,
    ):
        super().__init__(
            extractor=extractor,
            top_k=top_k,
            correlation_method=correlation_method,
            abs_corr=abs_corr,
            era_weighting=era_weighting,
            recency_decay=recency_decay,
            prediction_transform=prediction_transform,
            bias_correction=bias_correction,
            walk_forward_step_eras=walk_forward_step_eras,
            walk_forward_window=walk_forward_window,
            target_horizon_eras=target_horizon_eras,
            era_stride=era_stride,
            era_col=era_col,
            target_col=target_col,
            verbose=verbose,
            random_state=random_state,
        )
        self.model_type = model_type
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        self.epsilon = epsilon
        self.quantile = quantile
        self.c_param = c_param
        self.n_components = n_components
        self.n_knots = n_knots
        self.spline_degree = spline_degree
        self.n_nonzero_coefs = n_nonzero_coefs
        self.max_fit_rows = max_fit_rows

    def fit(self, X: Any, y: Any, sample_weight: Optional[Any] = None, eras: Optional[Any] = None) -> "LinearFamilyNumeraiEstimator":
        return self._fit_with_fail_safe(
            self._fit_impl,
            X,
            y,
            sample_weight=sample_weight,
            eras=eras,
            context=f"LinearFamilyNumeraiEstimator[{self.model_type}].fit",
        )

    def _fit_impl(
        self,
        X: Any,
        y: Any,
        sample_weight: Optional[Any] = None,
        eras: Optional[Any] = None,
    ) -> "LinearFamilyNumeraiEstimator":
        mtype = str(self.model_type or "elasticnet").strip().lower()
        if mtype not in LINEAR_MODEL_ALIASES:
            raise ValueError(f"Unknown linear model_type {self.model_type!r}; expected one of {sorted(LINEAR_MODEL_ALIASES)}.")
        mtype = LINEAR_MODEL_ALIASES[mtype]

        features_df, _, target_values, feature_cols, weights, era_values = self._prepare_fit_inputs(
            X, y, sample_weight=sample_weight, eras=eras, return_matrix=False
        )
        if not feature_cols:
            raise ValueError(f"LinearFamilyNumeraiEstimator[{mtype}] requires at least one numeric feature column.")

        col_pos = {str(c): i for i, c in enumerate(feature_cols)}
        sel_names = [str(c) for c in self.selected_feature_names_ if str(c) in col_pos]
        if mtype == "quantile":
            sel_names = sel_names[: min(len(sel_names), 20)]
        elif mtype in ("spline_ridge", "theil_sen", "ard"):
            sel_names = sel_names[: min(len(sel_names), 25)]
        elif mtype == "ransac":
            sel_names = sel_names[: min(len(sel_names), 80)]
        self.selected_features_ = sel_names
        self.selected_indices_ = np.asarray([col_pos[c] for c in sel_names], dtype=np.int64)

        col_arrs = [features_df[c].to_numpy(copy=False) for c in sel_names]
        X_mat = _slice_cols_float64(col_arrs, 0, len(features_df))
        del col_arrs, features_df

        y_arr = target_values.astype(np.float64)
        valid_y = np.isfinite(y_arr)
        if not np.any(valid_y):
            self.feature_mean_ = np.zeros(len(sel_names), dtype=np.float64)
            self.feature_scale_ = np.ones(len(sel_names), dtype=np.float64)
            self.linear_model_ = None
            self.fm_intercept_ = 0.5
            self.fm_coef_ = np.zeros(len(sel_names), dtype=np.float64)
            self.is_classifier_ = mtype in ("logistic_sign", "lda", "gaussian_nb")
            self.learned_bias_offset_ = 0.0
            return self

        if not np.all(valid_y):
            X_mat = X_mat[valid_y]
            y_arr = y_arr[valid_y]
            if weights is not None:
                weights = np.asarray(weights, dtype=np.float64).ravel()[valid_y]
            if era_values is not None:
                era_values = np.asarray(era_values).ravel()[valid_y]

        w = (
            np.ones(len(y_arr), dtype=np.float64)
            if weights is None
            else np.maximum(np.asarray(weights, dtype=np.float64).ravel(), 0.0)
        )
        if mtype == "ols":
            w = np.ones(len(y_arr), dtype=np.float64)

        self.feature_mean_ = np.mean(X_mat, axis=0)
        X_mat -= self.feature_mean_
        self.feature_scale_ = np.std(X_mat, axis=0)
        self.feature_scale_ = np.where(self.feature_scale_ > 1e-12, self.feature_scale_, 1.0)
        X_mat /= self.feature_scale_
        X_scaled = X_mat

        if mtype == "fixed_effects" and era_values is not None:
            era_series = pd.Series(np.asarray(era_values).ravel())
            y_fit_target = pd.Series(y_arr).groupby(era_series).transform("mean").to_numpy(dtype=np.float64)
            y_fit_target = y_arr - y_fit_target
        else:
            y_fit_target = y_arr

        max_rows = max(500, int(self.max_fit_rows or 50_000))
        effective_row_caps = {
            "quantile": min(max_rows, 2_000),
            "theil_sen": min(max_rows, 4_000),
            "ard": min(max_rows, 25_000),
            "ransac": min(max_rows, 25_000),
            "huber": min(max_rows, 50_000),
            "linear_svr": min(max_rows, 50_000),
        }
        row_cap = effective_row_caps.get(mtype)
        if row_cap is not None and len(y_fit_target) > row_cap:
            rng = np.random.default_rng(int(self.random_state))
            sub_idx = np.sort(rng.choice(len(y_fit_target), size=row_cap, replace=False))
            X_fit = X_scaled[sub_idx]
            y_fit = y_fit_target[sub_idx]
            w_fit = w[sub_idx]
            era_fit = np.asarray(era_values).ravel()[sub_idx] if era_values is not None else None
        else:
            X_fit = X_scaled
            y_fit = y_fit_target
            w_fit = w
            era_fit = era_values

        self.is_classifier_ = mtype in ("logistic_sign", "lda", "gaussian_nb")
        self.fm_intercept_ = 0.5
        self.fm_coef_ = None
        self.linear_model_ = None

        if mtype == "fama_macbeth":
            self.fm_intercept_, self.fm_coef_ = _fit_fama_macbeth(
                X_fit, y_fit, era_fit, w_fit, alpha=float(self.alpha)
            )
        else:
            est = _build_sklearn_linear_estimator(
                mtype,
                alpha=float(self.alpha),
                l1_ratio=float(self.l1_ratio),
                epsilon=float(self.epsilon),
                quantile=float(self.quantile),
                c_param=float(self.c_param),
                n_components=int(self.n_components),
                n_knots=int(self.n_knots),
                spline_degree=int(self.spline_degree),
                n_nonzero_coefs=int(self.n_nonzero_coefs),
                random_state=int(self.random_state),
                n_features=len(sel_names),
            )
            if mtype in ("sgd", "passive_aggressive"):
                _fit_online_era_by_era(est, X_fit, y_fit, era_fit)
            elif self.is_classifier_:
                y_bin = (y_fit > float(np.median(y_fit))).astype(np.int64)
                if len(np.unique(y_bin)) < 2:
                    y_bin[0] = 1 - y_bin[0]
                if mtype == "logistic_sign":
                    est.fit(X_fit, y_bin, sample_weight=w_fit)
                else:
                    est.fit(X_fit, y_bin)
            elif mtype in ("elasticnet", "huber", "pooled_era_weighted", "linear_svr", "wls", "bayesian_ridge", "lasso"):
                est.fit(X_fit, y_fit, sample_weight=w_fit)
            elif mtype == "spline_ridge":
                est.fit(X_fit, y_fit, ridge__sample_weight=w_fit)
            else:
                est.fit(X_fit, y_fit)
            self.linear_model_ = est

        raw_train_pred = self._score_scaled_matrix(X_scaled)
        self._fit_bias_correction(y_arr, raw_train_pred, era_values)
        return self

    def _score_scaled_matrix(self, X_scaled: np.ndarray) -> np.ndarray:
        """Compute raw predictions from a standardized feature matrix."""
        if self.fm_coef_ is not None:
            preds = float(self.fm_intercept_) + (X_scaled @ self.fm_coef_)
        elif self.linear_model_ is None:
            return np.full(len(X_scaled), 0.5, dtype=np.float64)
        elif self.is_classifier_:
            proba = np.asarray(self.linear_model_.predict_proba(X_scaled), dtype=np.float64)
            preds = proba[:, 1] if proba.shape[1] > 1 else proba[:, 0]
        else:
            preds = np.asarray(self.linear_model_.predict(X_scaled), dtype=np.float64).ravel()
        return np.where(np.isfinite(preds), preds, 0.5)

    def predict(self, X: Any) -> np.ndarray:
        aborted = self._aborted_predict(X)
        if aborted is not None:
            return aborted
        if not hasattr(self, "selected_features_"):
            raise ValueError("LinearFamilyNumeraiEstimator must be fitted before calling predict.")
        features_df, era_values = self._prepare_predict_df(X)
        col_arrs = [features_df[c].to_numpy(copy=False) for c in self.selected_features_]
        n_rows = len(features_df)
        batch_rows = 32_768
        raw_pred = np.empty(n_rows, dtype=np.float64)
        for s in range(0, n_rows, batch_rows):
            e = min(s + batch_rows, n_rows)
            X_c = _slice_cols_float64(col_arrs, s, e)
            X_c -= self.feature_mean_
            X_c /= self.feature_scale_
            raw_pred[s:e] = self._score_scaled_matrix(X_c)
        return self._apply_prediction_transform(raw_pred, era_values)


def build_linear_pipelines(
    *,
    extractor: Optional[NumeraiExtractions] = None,
    era_col: str = "era",
    target_col: str = "target",
    target_horizon_eras: int = 12,
    era_stride: int = 1,
    walk_forward_step_eras: Optional[int] = None,
    walk_forward_window: str = "expanding",
    random_state: int = 42,
    model_names: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Build scikit-learn Pipelines for Family 1 Linear Models (Ridge control + variants)."""
    specs: Dict[str, Tuple[str, Dict[str, Any]]] = {
        "Ridge": ("ridge_baseline", {"alpha": 100.0}),
        "ElasticNet": ("elasticnet", {"alpha": 0.01, "l1_ratio": 0.5}),
        "Huber": ("huber", {"alpha": 0.01, "epsilon": 1.35}),
        "Quantile": ("quantile", {"quantile": 0.5, "alpha": 0.01}),
        "FamaMacBeth": ("fama_macbeth", {"alpha": 100.0}),
        "PooledEraWeighted": ("pooled_era_weighted", {"alpha": 100.0, "era_weighting": "recency_exp"}),
        "PLS": ("pls", {"n_components": 4}),
        "LogisticSign": ("logistic_sign", {"c_param": 1.0}),
        "LinearSVR": ("linear_svr", {"c_param": 0.1, "epsilon": 0.01}),
        "SplineRidge": ("spline_ridge", {"n_knots": 4, "spline_degree": 2, "alpha": 10.0}),
        "BayesianRidge": ("bayesian_ridge", {"alpha": 1e-6}),
        "SparseLinear": ("lasso", {"alpha": 0.005}),
        "ClassicalLinear": ("fixed_effects", {}),
        "RobustLinear": ("ransac", {"alpha": 10.0}),
        "OnlineLinear": ("sgd", {"alpha": 0.01}),
        "DiscriminantNB": ("lda", {}),
    }
    selected = list(model_names) if model_names is not None else list(specs.keys())
    pipelines: Dict[str, Any] = {}
    for name in selected:
        if name not in specs:
            raise ValueError(f"Unknown linear model name {name!r}; expected one of {list(specs.keys())}.")
        mtype, extra = specs[name]
        model_extractor = clone(extractor) if extractor is not None else NumeraiExtractions(era_col=era_col, target_col=target_col)
        if mtype == "ridge_baseline":
            est: Any = RidgeBaseline(
                extractor=model_extractor,
                era_col=era_col,
                target_col=target_col,
                target_horizon_eras=target_horizon_eras,
                era_stride=era_stride,
                walk_forward_step_eras=walk_forward_step_eras,
                walk_forward_window=walk_forward_window,
                random_state=random_state,
                **extra,
            )
        else:
            est = LinearFamilyNumeraiEstimator(
                extractor=model_extractor,
                model_type=mtype,
                era_col=era_col,
                target_col=target_col,
                target_horizon_eras=target_horizon_eras,
                era_stride=era_stride,
                walk_forward_step_eras=walk_forward_step_eras,
                walk_forward_window=walk_forward_window,
                random_state=random_state,
                **extra,
            )
        pipelines[name] = Pipeline([("estimator", est)])
    return pipelines
