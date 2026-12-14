"""state_sequencing_utils.py — Family 4B State & Sequencing Models inheriting BaseNumeraiEstimator.

Covers Family 4B models (36–40; #41 MiniRocket lives in `minirocket_utils.py`):
  - 36: Hidden Markov Model (Gaussian HMM regime-weighted factor regression)
  - 37: Markov Chain (Discretized regime transition matrix P & P^h weighted factor regression)
  - 38: Markov-Switching Regression (Regime-dependent factor regression across latent states)
  - 39: State-Space Structural Model (statsmodels UnobservedComponents local linear trend)
  - 40: Particle Filter (Sequential Monte Carlo nonlinear state filtering over factor weights)
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.base import clone
from sklearn.linear_model import Ridge
from statsmodels.tsa.statespace.structural import UnobservedComponents

from baseline_utils import BaseNumeraiEstimator, _slice_cols_float64
from econometric_ts_utils import compute_era_factor_weight_matrix
from regime_features import (
    fit_gaussian_hmm_model,
    fit_markov_regime_model,
    forward_filter_hmm_posteriors,
)
from utils import NumeraiExtractions


STATE_SEQUENCING_MODEL_TYPES: Tuple[str, ...] = (
    "hmm",
    "markov_chain",
    "markov_switching",
    "structural_ssm",
    "particle_filter",
)


def _compute_era_regime_signal(X_scaled: np.ndarray) -> np.ndarray:
    """Compute a 1D per-row dispersion/magnitude signal used to summarize era regimes."""
    return np.mean(np.abs(X_scaled), axis=1)


def _fit_hmm_regime_weights(
    X_scaled: np.ndarray,
    y_c: np.ndarray,
    era_values: Optional[np.ndarray],
    *,
    n_states: int = 3,
    ridge_alpha: float = 50.0,
    random_state: int = 42,
) -> np.ndarray:
    """Learn regime-specific Ridge factor weights blended by causal HMM filtered posteriors."""
    n_feat = X_scaled.shape[1]
    k = max(2, min(5, int(n_states)))
    if era_values is None:
        reg = Ridge(alpha=max(1e-3, float(ridge_alpha)))
        reg.fit(X_scaled, y_c)
        return np.asarray(reg.coef_, dtype=np.float64).ravel()

    era_arr = np.asarray(era_values).ravel()
    unique_eras = np.sort(np.unique(era_arr))
    row_sig = _compute_era_regime_signal(X_scaled)
    era_sig = np.array([float(np.mean(row_sig[era_arr == e])) for e in unique_eras], dtype=np.float64)

    hmm_model = fit_gaussian_hmm_model(era_sig, n_states=k, random_state=int(random_state))
    post = forward_filter_hmm_posteriors(era_sig, hmm_model)
    last_post = post[-1] if len(post) > 0 else np.full(k, 1.0 / k)

    regime_coefs = np.zeros((k, n_feat), dtype=np.float64)
    eff_alpha = max(1e-3, float(ridge_alpha))
    for s_idx in range(k):
        row_weights = np.zeros(len(y_c), dtype=np.float64)
        for era_pos, era_val in enumerate(unique_eras):
            row_weights[era_arr == era_val] = float(post[era_pos, s_idx])
        if float(np.sum(row_weights)) <= 1e-9:
            row_weights = np.ones(len(y_c), dtype=np.float64)
        reg = Ridge(alpha=eff_alpha)
        reg.fit(X_scaled, y_c, sample_weight=row_weights)
        regime_coefs[s_idx] = np.asarray(reg.coef_, dtype=np.float64).ravel()

    next_post = last_post @ np.asarray(hmm_model["trans_mat"], dtype=np.float64)
    next_post = next_post / max(float(np.sum(next_post)), 1e-12)
    return next_post @ regime_coefs


def _fit_markov_chain_weights(
    X_scaled: np.ndarray,
    y_c: np.ndarray,
    era_values: Optional[np.ndarray],
    *,
    n_states: int = 3,
    horizon_steps: int = 1,
    ridge_alpha: float = 50.0,
) -> np.ndarray:
    """Learn discretized Markov-chain regime weights projected forward by P^h."""
    n_feat = X_scaled.shape[1]
    k = max(2, min(5, int(n_states)))
    if era_values is None:
        reg = Ridge(alpha=max(1e-3, float(ridge_alpha)))
        reg.fit(X_scaled, y_c)
        return np.asarray(reg.coef_, dtype=np.float64).ravel()

    era_arr = np.asarray(era_values).ravel()
    unique_eras = np.sort(np.unique(era_arr))
    row_sig = _compute_era_regime_signal(X_scaled)
    era_sig = np.array([float(np.mean(row_sig[era_arr == e])) for e in unique_eras], dtype=np.float64)

    mc_model = fit_markov_regime_model(era_sig, n_states=k)
    eff_k = int(mc_model["n_states"])
    inner_edges = np.asarray(mc_model["inner_edges"], dtype=np.float64)
    trans_mat = np.asarray(mc_model["trans_mat"], dtype=np.float64)
    era_states = np.clip(np.digitize(era_sig, inner_edges, right=False), 0, eff_k - 1)

    regime_coefs = np.zeros((eff_k, n_feat), dtype=np.float64)
    eff_alpha = max(1e-3, float(ridge_alpha))
    for s_idx in range(eff_k):
        active_eras = set(unique_eras[era_states == s_idx].tolist())
        mask = np.isin(era_arr, list(active_eras)) if active_eras else np.ones(len(y_c), dtype=bool)
        reg = Ridge(alpha=eff_alpha)
        reg.fit(X_scaled[mask], y_c[mask])
        regime_coefs[s_idx] = np.asarray(reg.coef_, dtype=np.float64).ravel()

    last_state = int(era_states[-1])
    p_h = np.linalg.matrix_power(trans_mat, max(1, int(horizon_steps)))
    state_probs = p_h[last_state]
    return state_probs @ regime_coefs


def _fit_structural_ssm_weights(
    X_scaled: np.ndarray,
    y_c: np.ndarray,
    era_values: Optional[np.ndarray],
    *,
    ridge_alpha: float = 50.0,
    level_spec: str = "local linear trend",
) -> np.ndarray:
    """Forecast next-era factor weights via statsmodels UnobservedComponents structural state space."""
    _, weight_mat, _ = compute_era_factor_weight_matrix(X_scaled, y_c, era_values, ridge_alpha=ridge_alpha)
    n_eras, n_feat = weight_mat.shape
    coef_out = np.empty(n_feat, dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for j_idx in range(n_feat):
            series = weight_mat[:, j_idx]
            if n_eras < 6 or float(np.std(series)) <= 1e-12:
                coef_out[j_idx] = float(np.mean(series))
                continue
            try:
                mod = UnobservedComponents(series, level=level_spec)
                res = mod.fit(disp=False)
                coef_out[j_idx] = float(res.forecast(steps=1)[-1])
            except Exception:
                coef_out[j_idx] = float(np.mean(series))
    return coef_out


def _systematic_resample(weights: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Deterministic-stride systematic resampling for particle filtering."""
    n_p = len(weights)
    positions = (rng.random() + np.arange(n_p, dtype=np.float64)) / float(n_p)
    cumsum = np.cumsum(weights)
    cumsum[-1] = 1.0
    return np.searchsorted(cumsum, positions)


def _fit_particle_filter_weights(
    X_scaled: np.ndarray,
    y_c: np.ndarray,
    era_values: Optional[np.ndarray],
    *,
    n_particles: int = 128,
    process_noise: float = 1e-3,
    obs_noise: float = 0.05,
    ridge_alpha: float = 50.0,
    random_state: int = 42,
) -> np.ndarray:
    """Run a Sequential Monte Carlo particle filter over era factor weights."""
    _, weight_mat, _ = compute_era_factor_weight_matrix(X_scaled, y_c, era_values, ridge_alpha=ridge_alpha)
    n_eras, n_feat = weight_mat.shape
    if n_eras <= 1:
        return weight_mat[0].copy()

    rng = np.random.default_rng(int(random_state))
    n_p = max(16, int(n_particles))
    q_std = max(1e-5, float(np.sqrt(max(1e-10, float(process_noise)))))
    r_var = max(1e-6, float(obs_noise))

    particles = np.tile(weight_mat[0], (n_p, 1)) + rng.normal(0.0, q_std, size=(n_p, n_feat))
    log_w = np.full(n_p, -np.log(float(n_p)), dtype=np.float64)

    for t_idx in range(1, n_eras):
        particles = particles + rng.normal(0.0, q_std, size=(n_p, n_feat))
        obs = weight_mat[t_idx]
        sq_err = np.mean((particles - obs[None, :]) ** 2, axis=1)
        log_w = log_w - 0.5 * sq_err / r_var
        max_lw = float(np.max(log_w))
        w = np.exp(log_w - max_lw)
        w_sum = float(np.sum(w))
        w = w / w_sum if w_sum > 1e-12 else np.full(n_p, 1.0 / float(n_p))

        ess = 1.0 / max(float(np.sum(w * w)), 1e-12)
        if ess < 0.5 * float(n_p):
            idx = _systematic_resample(w, rng)
            particles = particles[idx]
            log_w = np.full(n_p, -np.log(float(n_p)), dtype=np.float64)
        else:
            log_w = np.log(np.maximum(w, 1e-12))

    final_w = np.exp(log_w - float(np.max(log_w)))
    final_w = final_w / max(float(np.sum(final_w)), 1e-12)
    return final_w @ particles


class StateSequencingNumeraiEstimator(BaseNumeraiEstimator):
    """Family 4B State & Sequencing Estimator (HMM, Markov Chain, Markov-Switching, SSM, Particle Filter)."""

    def __init__(
        self,
        extractor: Optional[NumeraiExtractions] = None,
        model_type: str = "hmm",
        n_states: int = 3,
        horizon_steps: int = 1,
        ridge_alpha: float = 50.0,
        level_spec: str = "local linear trend",
        n_particles: int = 128,
        process_noise: float = 1e-3,
        obs_noise: float = 0.05,
        max_seq_features: int = 25,
        top_k: Optional[int] = 25,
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
        self.n_states = n_states
        self.horizon_steps = horizon_steps
        self.ridge_alpha = ridge_alpha
        self.level_spec = level_spec
        self.n_particles = n_particles
        self.process_noise = process_noise
        self.obs_noise = obs_noise
        self.max_seq_features = max_seq_features

    def fit(self, X: Any, y: Any, sample_weight: Optional[Any] = None, eras: Optional[Any] = None) -> "StateSequencingNumeraiEstimator":
        return self._fit_with_fail_safe(
            self._fit_impl,
            X,
            y,
            sample_weight=sample_weight,
            eras=eras,
            context=f"StateSequencingNumeraiEstimator[{self.model_type}].fit",
        )

    def _fit_impl(
        self,
        X: Any,
        y: Any,
        sample_weight: Optional[Any] = None,
        eras: Optional[Any] = None,
    ) -> "StateSequencingNumeraiEstimator":
        mtype = str(self.model_type or "hmm").strip().lower()
        if mtype not in STATE_SEQUENCING_MODEL_TYPES:
            raise ValueError(
                f"Unknown state sequencing model_type {self.model_type!r}; expected one of {STATE_SEQUENCING_MODEL_TYPES}."
            )

        features_df, _, target_values, feature_cols, _, era_values = self._prepare_fit_inputs(
            X, y, sample_weight=sample_weight, eras=eras, return_matrix=False
        )
        if not feature_cols:
            raise ValueError(f"StateSequencingNumeraiEstimator[{mtype}] requires at least one numeric feature.")

        max_f = max(1, int(self.max_seq_features or 25))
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

        if mtype in ("hmm", "markov_switching"):
            self.coef_ = _fit_hmm_regime_weights(
                X_scaled,
                y_c,
                era_values,
                n_states=int(self.n_states),
                ridge_alpha=float(self.ridge_alpha),
                random_state=int(self.random_state),
            )
        elif mtype == "markov_chain":
            self.coef_ = _fit_markov_chain_weights(
                X_scaled,
                y_c,
                era_values,
                n_states=int(self.n_states),
                horizon_steps=int(self.horizon_steps),
                ridge_alpha=float(self.ridge_alpha),
            )
        elif mtype == "structural_ssm":
            self.coef_ = _fit_structural_ssm_weights(
                X_scaled,
                y_c,
                era_values,
                ridge_alpha=float(self.ridge_alpha),
                level_spec=str(self.level_spec),
            )
        else:
            self.coef_ = _fit_particle_filter_weights(
                X_scaled,
                y_c,
                era_values,
                n_particles=int(self.n_particles),
                process_noise=float(self.process_noise),
                obs_noise=float(self.obs_noise),
                ridge_alpha=float(self.ridge_alpha),
                random_state=int(self.random_state),
            )

        raw_train_pred = self.intercept_ + (X_scaled @ self.coef_)
        self._fit_bias_correction(y_arr, raw_train_pred, era_values)
        return self

    def predict(self, X: Any) -> np.ndarray:
        aborted = self._aborted_predict(X)
        if aborted is not None:
            return aborted
        if not hasattr(self, "coef_"):
            raise ValueError("StateSequencingNumeraiEstimator must be fitted before calling predict.")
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


def build_state_sequencing_pipelines(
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
    """Build scikit-learn Pipelines for Family 4B State & Sequencing Models."""
    from sklearn.pipeline import Pipeline as SkPipeline

    specs: Dict[str, Tuple[str, Dict[str, Any]]] = {
        "HMM": ("hmm", {"n_states": 3, "ridge_alpha": 50.0}),
        "MarkovChain": ("markov_chain", {"n_states": 3, "horizon_steps": 1}),
        "MarkovSwitching": ("markov_switching", {"n_states": 2, "ridge_alpha": 50.0}),
        "StructuralSSM": ("structural_ssm", {"level_spec": "local linear trend"}),
        "ParticleFilter": ("particle_filter", {"n_particles": 128, "process_noise": 1e-3}),
    }
    selected = list(model_names) if model_names is not None else list(specs.keys())
    pipelines: Dict[str, Any] = {}
    for name in selected:
        if name not in specs:
            raise ValueError(f"Unknown state sequencing model name {name!r}; expected one of {list(specs.keys())}.")
        mtype, extra = specs[name]
        model_extractor = clone(extractor) if extractor is not None else NumeraiExtractions(era_col=era_col, target_col=target_col)
        est = StateSequencingNumeraiEstimator(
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
