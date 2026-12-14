"""econometric_ts_utils.py — Family 4A Econometric Time Series Models inheriting BaseNumeraiEstimator.

Covers Family 4A models (29–35; #34 KalmanFilter lives in `baseline_utils.py`):
  - 29: ARIMA (statsmodels ARIMA over era factor weights)
  - 30: SARIMA (statsmodels SARIMAX with seasonal period)
  - 31: Holt / Exponential Smoothing (damped linear trend)
  - 32: Dynamic Harmonic Regression (Fourier seasonality + Ridge)
  - 33: GARCH Volatility Features (GARCH(1,1) inverse-variance weighted factor regression)
  - 35: Average / Naive / Seasonal-Naive / Drift baselines (Egor Howell)
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import Ridge
from statsmodels.tsa.arima.model import ARIMA as StatsmodelsARIMA
from statsmodels.tsa.holtwinters import Holt as StatsmodelsHolt
from statsmodels.tsa.statespace.sarimax import SARIMAX as StatsmodelsSARIMAX

from baseline_utils import BaseNumeraiEstimator, KalmanFilter, _slice_cols_float64
from regime_features import compute_causal_garch_volatility_series
from utils import NumeraiExtractions


ECONOMETRIC_MODEL_TYPES: Tuple[str, ...] = (
    "arima",
    "sarima",
    "holt",
    "dynamic_harmonic",
    "garch",
    "average",
    "naive",
    "seasonal_naive",
    "drift",
)


def compute_era_factor_weight_matrix(
    X_scaled: np.ndarray,
    y_arr: np.ndarray,
    era_values: Optional[np.ndarray],
    ridge_alpha: float = 50.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimate per-era cross-sectional Ridge factor weights `(unique_eras, weights_mat, era_mean_weights)`."""
    n_feat = X_scaled.shape[1]
    if era_values is None:
        reg = Ridge(alpha=max(1e-3, float(ridge_alpha)))
        reg.fit(X_scaled, y_arr)
        w_vec = np.asarray(reg.coef_, dtype=np.float64).ravel()
        return np.array([1], dtype=np.int64), w_vec.reshape(1, n_feat), np.array([1.0], dtype=np.float64)

    era_arr = np.asarray(era_values).ravel()
    unique_eras = np.sort(np.unique(era_arr))
    weight_rows: List[np.ndarray] = []
    kept_eras: List[int] = []
    eff_alpha = max(1e-3, float(ridge_alpha))
    for era_val in unique_eras:
        mask = era_arr == era_val
        if int(np.sum(mask)) < 5:
            continue
        reg = Ridge(alpha=eff_alpha)
        reg.fit(X_scaled[mask], y_arr[mask])
        weight_rows.append(np.asarray(reg.coef_, dtype=np.float64).ravel())
        kept_eras.append(int(era_val))

    if not weight_rows:
        reg = Ridge(alpha=eff_alpha)
        reg.fit(X_scaled, y_arr)
        w_vec = np.asarray(reg.coef_, dtype=np.float64).ravel()
        return np.array([1], dtype=np.int64), w_vec.reshape(1, n_feat), np.array([1.0], dtype=np.float64)

    return (
        np.asarray(kept_eras, dtype=np.int64),
        np.vstack(weight_rows),
        np.ones(len(kept_eras), dtype=np.float64),
    )


def _forecast_univariate_series(
    series: np.ndarray,
    model_type: str,
    *,
    ar_order: int = 1,
    diff_order: int = 0,
    ma_order: int = 0,
    seasonal_period: int = 4,
    damped_trend: bool = True,
    fourier_order: int = 2,
    fourier_period: float = 52.0,
    horizon_steps: int = 1,
) -> float:
    """Forecast the next value of a 1D era-ordered factor-weight series."""
    arr = np.asarray(series, dtype=np.float64).ravel()
    n_obs = len(arr)
    if n_obs == 0:
        return 0.0
    if n_obs < 4 or float(np.std(arr)) <= 1e-12:
        return float(np.mean(arr))

    h = max(1, int(horizon_steps))
    if model_type == "average":
        return float(np.mean(arr))
    if model_type == "naive":
        return float(arr[-1])
    if model_type == "seasonal_naive":
        s_len = max(1, int(seasonal_period))
        idx = n_obs - s_len if n_obs > s_len else n_obs - 1
        return float(arr[idx])
    if model_type == "drift":
        slope = (float(arr[-1]) - float(arr[0])) / float(max(1, n_obs - 1))
        return float(arr[-1] + float(h) * slope)
    if model_type == "garch":
        vol = compute_causal_garch_volatility_series(arr)
        inv_var = 1.0 / np.maximum(vol * vol, 1e-8)
        w_sum = float(np.sum(inv_var))
        return float(np.sum(arr * inv_var) / w_sum) if w_sum > 1e-12 else float(np.mean(arr))
    if model_type == "dynamic_harmonic":
        t_idx = np.arange(n_obs, dtype=np.float64)
        period = max(2.0, float(fourier_period))
        k_harm = max(1, int(fourier_order))
        cols: List[np.ndarray] = []
        next_cols: List[float] = []
        t_next = float(n_obs - 1 + h)
        for k_val in range(1, k_harm + 1):
            ang = 2.0 * np.pi * float(k_val) * t_idx / period
            ang_next = 2.0 * np.pi * float(k_val) * t_next / period
            cols.append(np.sin(ang))
            cols.append(np.cos(ang))
            next_cols.append(float(np.sin(ang_next)))
            next_cols.append(float(np.cos(ang_next)))
        X_harm = np.column_stack(cols)
        reg = Ridge(alpha=1.0)
        reg.fit(X_harm, arr)
        return float(reg.predict(np.asarray(next_cols, dtype=np.float64).reshape(1, -1))[0])

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            if model_type == "holt":
                fitted = StatsmodelsHolt(arr, damped_trend=bool(damped_trend), initialization_method="estimated").fit(
                    optimized=True
                )
                return float(fitted.forecast(h)[-1])
            if model_type == "arima":
                order = (max(0, int(ar_order)), max(0, int(diff_order)), max(0, int(ma_order)))
                fitted = StatsmodelsARIMA(arr, order=order).fit()
                return float(fitted.forecast(steps=h)[-1])
            if model_type == "sarima":
                s_len = max(2, int(seasonal_period))
                if n_obs < s_len * 2 + 2:
                    order = (max(0, int(ar_order)), max(0, int(diff_order)), max(0, int(ma_order)))
                    fitted = StatsmodelsARIMA(arr, order=order).fit()
                    return float(fitted.forecast(steps=h)[-1])
                order = (max(0, int(ar_order)), max(0, int(diff_order)), max(0, int(ma_order)))
                s_order = (1, 0, 0, s_len)
                fitted = StatsmodelsSARIMAX(
                    arr, order=order, seasonal_order=s_order, enforce_stationarity=False, enforce_invertibility=False
                ).fit(disp=False)
                return float(fitted.forecast(steps=h)[-1])
        except Exception:
            return float(np.mean(arr))
    return float(np.mean(arr))


class EconometricTSNumeraiEstimator(BaseNumeraiEstimator):
    """Family 4A Econometric Time Series Estimator (ARIMA, SARIMA, Holt, DHR, GARCH, Baselines)."""

    def __init__(
        self,
        extractor: Optional[NumeraiExtractions] = None,
        model_type: str = "arima",
        ar_order: int = 1,
        diff_order: int = 0,
        ma_order: int = 0,
        seasonal_period: int = 4,
        damped_trend: bool = True,
        fourier_order: int = 2,
        fourier_period: float = 52.0,
        ridge_alpha: float = 50.0,
        horizon_steps: int = 1,
        max_ts_features: int = 20,
        top_k: Optional[int] = 20,
        correlation_method: Optional[str] = "pandas_mean",
        abs_corr: bool = True,
        era_weighting: Optional[str] = None,
        recency_decay: Optional[float] = 0.005,
        prediction_transform: Optional[str] = "era_rank",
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
        self.ar_order = ar_order
        self.diff_order = diff_order
        self.ma_order = ma_order
        self.seasonal_period = seasonal_period
        self.damped_trend = damped_trend
        self.fourier_order = fourier_order
        self.fourier_period = fourier_period
        self.ridge_alpha = ridge_alpha
        self.horizon_steps = horizon_steps
        self.max_ts_features = max_ts_features

    def fit(self, X: Any, y: Any, sample_weight: Optional[Any] = None, eras: Optional[Any] = None) -> "EconometricTSNumeraiEstimator":
        return self._fit_with_fail_safe(
            self._fit_impl,
            X,
            y,
            sample_weight=sample_weight,
            eras=eras,
            context=f"EconometricTSNumeraiEstimator[{self.model_type}].fit",
        )

    def _fit_impl(
        self,
        X: Any,
        y: Any,
        sample_weight: Optional[Any] = None,
        eras: Optional[Any] = None,
    ) -> "EconometricTSNumeraiEstimator":
        mtype = str(self.model_type or "arima").strip().lower()
        if mtype not in ECONOMETRIC_MODEL_TYPES:
            raise ValueError(f"Unknown econometric model_type {self.model_type!r}; expected one of {ECONOMETRIC_MODEL_TYPES}.")

        features_df, _, target_values, feature_cols, _, era_values = self._prepare_fit_inputs(
            X, y, sample_weight=sample_weight, eras=eras, return_matrix=False
        )
        if not feature_cols:
            raise ValueError(f"EconometricTSNumeraiEstimator[{mtype}] requires at least one numeric feature.")

        max_f = max(1, int(self.max_ts_features or 20))
        col_pos = {str(c): i for i, c in enumerate(feature_cols)}
        sel_names = [str(c) for c in self.selected_feature_names_ if str(c) in col_pos][:max_f]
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
            self.intercept_ = 0.5
            self.coef_ = np.zeros(len(sel_names), dtype=np.float64)
            self.learned_bias_offset_ = 0.0
            return self

        if not np.all(valid_y):
            X_mat = X_mat[valid_y]
            y_arr = y_arr[valid_y]
            if era_values is not None:
                era_values = np.asarray(era_values).ravel()[valid_y]

        self.feature_mean_ = np.mean(X_mat, axis=0)
        X_c = X_mat - self.feature_mean_
        self.feature_scale_ = np.std(X_c, axis=0)
        self.feature_scale_ = np.where(self.feature_scale_ > 1e-12, self.feature_scale_, 1.0)
        X_scaled = X_c / self.feature_scale_

        self.intercept_ = float(np.mean(y_arr))
        y_c = y_arr - self.intercept_
        _, weight_mat, _ = compute_era_factor_weight_matrix(
            X_scaled, y_c, era_values, ridge_alpha=float(self.ridge_alpha)
        )

        coef_out = np.empty(len(sel_names), dtype=np.float64)
        for j_idx in range(len(sel_names)):
            coef_out[j_idx] = _forecast_univariate_series(
                weight_mat[:, j_idx],
                mtype,
                ar_order=int(self.ar_order),
                diff_order=int(self.diff_order),
                ma_order=int(self.ma_order),
                seasonal_period=int(self.seasonal_period),
                damped_trend=bool(self.damped_trend),
                fourier_order=int(self.fourier_order),
                fourier_period=float(self.fourier_period),
                horizon_steps=int(self.horizon_steps),
            )
        self.coef_ = coef_out
        raw_train_pred = self.intercept_ + (X_scaled @ self.coef_)
        self._fit_bias_correction(y_arr, raw_train_pred, era_values)
        return self

    def predict(self, X: Any) -> np.ndarray:
        aborted = self._aborted_predict(X)
        if aborted is not None:
            return aborted
        if not hasattr(self, "coef_"):
            raise ValueError("EconometricTSNumeraiEstimator must be fitted before calling predict.")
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
            raw_pred[s:e] = self.intercept_ + (X_c @ self.coef_)
        return self._apply_prediction_transform(raw_pred, era_values)


def build_econometric_pipelines(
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
    """Build scikit-learn Pipelines for Family 4A Econometric Time Series Models."""
    from sklearn.pipeline import Pipeline as SkPipeline

    specs: Dict[str, Tuple[str, Dict[str, Any]]] = {
        "ARIMA": ("arima", {"ar_order": 1, "diff_order": 0, "ma_order": 0}),
        "SARIMA": ("sarima", {"ar_order": 1, "seasonal_period": 4}),
        "Holt": ("holt", {"damped_trend": True}),
        "DynamicHarmonic": ("dynamic_harmonic", {"fourier_order": 2, "fourier_period": 52.0}),
        "GARCH": ("garch", {}),
        "KalmanFilter": ("kalman_filter", {"process_noise": 1e-4, "obs_noise": 1.0}),
        "BasicForecast": ("drift", {}),
    }
    selected = list(model_names) if model_names is not None else list(specs.keys())
    pipelines: Dict[str, Any] = {}
    for name in selected:
        if name not in specs:
            raise ValueError(f"Unknown econometric model name {name!r}; expected one of {list(specs.keys())}.")
        mtype, extra = specs[name]
        model_extractor = clone(extractor) if extractor is not None else NumeraiExtractions(era_col=era_col, target_col=target_col)
        if mtype == "kalman_filter":
            est: Any = KalmanFilter(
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
            est = EconometricTSNumeraiEstimator(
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
        pipelines[name] = SkPipeline([("estimator", est)])
    return pipelines
