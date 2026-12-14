"""regime_features.py — Causal Feature-Wise regime & latent-state extractors for NumeraiExtractions.

Implements the Feature-Wise extractor additions (items 43–47):
  - 43: GARCH(1,1) conditional volatility features
  - 44: Markov chain state & transition probability features
  - 45: Hidden Markov Model (HMM) filtered regime features
  - 46: Kalman filtered state & innovation features
  - 47: FactorAnalysis latent factor loadings
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.decomposition import FactorAnalysis
from sklearn.preprocessing import StandardScaler

try:
    from hmmlearn.hmm import GaussianHMM as _HmmlearnGaussianHMM
except ImportError:
    _HmmlearnGaussianHMM = None  # type: ignore[assignment]


def compute_causal_garch_volatility_series(
    values: np.ndarray,
    omega: float = 1e-4,
    alpha: float = 0.10,
    beta: float = 0.85,
) -> np.ndarray:
    """Compute a strictly causal GARCH(1,1) conditional standard deviation series."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    n_obs = len(arr)
    if n_obs == 0:
        return np.empty(0, dtype=np.float64)
    clean = np.where(np.isfinite(arr), arr, 0.0)
    diffs = np.empty(n_obs, dtype=np.float64)
    diffs[0] = 0.0
    if n_obs > 1:
        diffs[1:] = np.diff(clean)
    base_var = max(float(np.var(diffs)) if n_obs > 1 else 1e-4, 1e-6)
    alpha_c = float(np.clip(alpha, 1e-4, 0.45))
    beta_c = float(np.clip(beta, 1e-4, 0.98 - alpha_c))
    omega_c = max(float(omega), base_var * max(1e-4, 1.0 - alpha_c - beta_c))

    sigma2 = np.empty(n_obs, dtype=np.float64)
    sigma2[0] = base_var
    for idx in range(1, n_obs):
        prev_eps2 = diffs[idx - 1] * diffs[idx - 1]
        sigma2[idx] = omega_c + alpha_c * prev_eps2 + beta_c * sigma2[idx - 1]
    return np.sqrt(np.maximum(sigma2, 1e-8))


def build_garch_era_features(
    combined_era_means: pd.DataFrame,
    era_vals: pd.Series,
    top_cols: Sequence[str],
    quantizer_fn: Any,
    quantize_scope: str,
) -> Dict[str, np.ndarray]:
    """Build causal GARCH(1,1) conditional volatility features mapped from era means."""
    out: Dict[str, np.ndarray] = {}
    if not top_cols or len(combined_era_means) == 0:
        return out
    for col in top_cols:
        series_vals = combined_era_means[col].to_numpy(dtype=np.float64, copy=False)
        vol_vals = compute_causal_garch_volatility_series(series_vals)
        vol_series = pd.Series(vol_vals, index=combined_era_means.index)
        mapped = era_vals.map(vol_series).to_numpy(dtype=np.float64)
        feat_name = f"{col}_garch_vol"
        out[feat_name] = quantizer_fn(mapped, era_vals, feat_name, quantize_scope)
    return out


def fit_markov_regime_model(
    era_signal: np.ndarray,
    n_states: int = 3,
) -> Dict[str, Any]:
    """Fit quantile-bucketed Markov chain bin edges and transition matrix on training eras."""
    arr = np.asarray(era_signal, dtype=np.float64).ravel()
    k = max(2, min(5, int(n_states)))
    finite = arr[np.isfinite(arr)]
    if len(finite) < k + 1:
        edges = np.linspace(-1.0, 1.0, k + 1)
    else:
        qs = np.linspace(0.0, 100.0, k + 1)
        edges = np.percentile(finite, qs)
        edges = np.unique(edges)
        if len(edges) < 2:
            edges = np.linspace(float(finite.min()) - 1e-3, float(finite.max()) + 1e-3, k + 1)
    eff_k = max(2, len(edges) - 1)
    inner_edges = edges[1:-1]
    states = np.digitize(np.where(np.isfinite(arr), arr, 0.0), inner_edges, right=False)
    states = np.clip(states, 0, eff_k - 1)

    counts = np.ones((eff_k, eff_k), dtype=np.float64) * 0.5
    for idx in range(len(states) - 1):
        counts[states[idx], states[idx + 1]] += 1.0
    row_sums = np.maximum(counts.sum(axis=1, keepdims=True), 1e-12)
    trans_mat = counts / row_sums
    return {
        "n_states": eff_k,
        "inner_edges": inner_edges,
        "trans_mat": trans_mat,
    }


def build_markov_era_features(
    combined_era_means: pd.DataFrame,
    era_vals: pd.Series,
    top_cols: Sequence[str],
    markov_model: Dict[str, Any],
    quantizer_fn: Any,
    quantize_scope: str,
) -> Dict[str, np.ndarray]:
    """Build Markov state index and transition stay/upside probability features per era."""
    out: Dict[str, np.ndarray] = {}
    if not top_cols or len(combined_era_means) == 0 or not markov_model:
        return out
    agg_signal = combined_era_means[list(top_cols)].mean(axis=1).to_numpy(dtype=np.float64, copy=False)
    eff_k = int(markov_model["n_states"])
    inner_edges = np.asarray(markov_model["inner_edges"], dtype=np.float64)
    trans_mat = np.asarray(markov_model["trans_mat"], dtype=np.float64)

    states = np.digitize(np.where(np.isfinite(agg_signal), agg_signal, 0.0), inner_edges, right=False)
    states = np.clip(states, 0, eff_k - 1)
    stay_prob = np.array([trans_mat[s, s] for s in states], dtype=np.float64)
    high_prob = np.array([trans_mat[s, eff_k - 1] for s in states], dtype=np.float64)

    state_series = pd.Series(states.astype(np.float64), index=combined_era_means.index)
    stay_series = pd.Series(stay_prob, index=combined_era_means.index)
    high_series = pd.Series(high_prob, index=combined_era_means.index)

    out["markov_regime_state"] = quantizer_fn(
        era_vals.map(state_series).to_numpy(dtype=np.float64),
        era_vals,
        "markov_regime_state",
        quantize_scope,
    )
    out["markov_stay_prob"] = quantizer_fn(
        era_vals.map(stay_series).to_numpy(dtype=np.float64),
        era_vals,
        "markov_stay_prob",
        quantize_scope,
    )
    out["markov_high_prob"] = quantizer_fn(
        era_vals.map(high_series).to_numpy(dtype=np.float64),
        era_vals,
        "markov_high_prob",
        quantize_scope,
    )
    return out


def _gaussian_logpdf_1d(x: np.ndarray, means: np.ndarray, vars_: np.ndarray) -> np.ndarray:
    """Compute elementwise 1D Gaussian log-likelihoods of shape (T, K)."""
    diff = x[:, None] - means[None, :]
    safe_vars = np.maximum(vars_[None, :], 1e-6)
    return -0.5 * (np.log(2.0 * np.pi * safe_vars) + (diff * diff) / safe_vars)


def fit_gaussian_hmm_model(
    era_signal: np.ndarray,
    n_states: int = 3,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Fit a causal Gaussian HMM on training era summary series (hmmlearn or pure-NumPy fallback)."""
    arr = np.asarray(era_signal, dtype=np.float64).ravel()
    k = max(2, min(5, int(n_states)))
    clean = np.where(np.isfinite(arr), arr, np.nanmedian(arr) if np.any(np.isfinite(arr)) else 0.0)

    if _HmmlearnGaussianHMM is not None and len(clean) >= k * 3:
        try:
            hmm = _HmmlearnGaussianHMM(
                n_components=k,
                covariance_type="diag",
                n_iter=50,
                random_state=int(random_state),
            )
            hmm.fit(clean.reshape(-1, 1))
            means = hmm.means_.ravel().astype(np.float64)
            order = np.argsort(means)
            means = means[order]
            vars_ = hmm.covars_.ravel()[order].astype(np.float64)
            trans = hmm.transmat_[np.ix_(order, order)].astype(np.float64)
            start = hmm.startprob_[order].astype(np.float64)
            return {
                "n_states": k,
                "means": means,
                "vars": np.maximum(vars_, 1e-5),
                "trans_mat": trans,
                "start_prob": start,
            }
        except Exception:
            pass

    qs = np.linspace(10.0, 90.0, k)
    means = np.percentile(clean, qs) if len(clean) >= k else np.linspace(-0.5, 0.5, k)
    overall_var = max(float(np.var(clean)) if len(clean) > 1 else 0.1, 1e-4)
    vars_ = np.full(k, overall_var, dtype=np.float64)
    trans = np.full((k, k), 0.1 / max(1, k - 1), dtype=np.float64)
    np.fill_diagonal(trans, 0.90)
    start = np.full(k, 1.0 / k, dtype=np.float64)
    return {
        "n_states": k,
        "means": means,
        "vars": vars_,
        "trans_mat": trans,
        "start_prob": start,
    }


def forward_filter_hmm_posteriors(
    era_signal: np.ndarray,
    hmm_model: Dict[str, Any],
) -> np.ndarray:
    """Run strictly causal forward filtering P(s_t | y_{1:t}) over ordered era observations."""
    arr = np.asarray(era_signal, dtype=np.float64).ravel()
    k = int(hmm_model["n_states"])
    if len(arr) == 0:
        return np.empty((0, k), dtype=np.float64)
    clean = np.where(np.isfinite(arr), arr, 0.0)
    means = np.asarray(hmm_model["means"], dtype=np.float64)
    vars_ = np.asarray(hmm_model["vars"], dtype=np.float64)
    trans = np.asarray(hmm_model["trans_mat"], dtype=np.float64)
    start = np.asarray(hmm_model["start_prob"], dtype=np.float64)

    log_lik = _gaussian_logpdf_1d(clean, means, vars_)
    post = np.empty((len(clean), k), dtype=np.float64)
    for t_idx in range(len(clean)):
        prior = start if t_idx == 0 else (post[t_idx - 1] @ trans)
        prior = np.maximum(prior, 1e-12)
        log_unnorm = np.log(prior) + log_lik[t_idx]
        max_lp = float(np.max(log_unnorm))
        weights = np.exp(log_unnorm - max_lp)
        post[t_idx] = weights / max(float(np.sum(weights)), 1e-12)
    return post


def build_hmm_era_features(
    combined_era_means: pd.DataFrame,
    era_vals: pd.Series,
    top_cols: Sequence[str],
    hmm_model: Dict[str, Any],
    quantizer_fn: Any,
    quantize_scope: str,
) -> Dict[str, np.ndarray]:
    """Build strictly causal HMM filtered regime label and top-state posterior features."""
    out: Dict[str, np.ndarray] = {}
    if not top_cols or len(combined_era_means) == 0 or not hmm_model:
        return out
    agg_signal = combined_era_means[list(top_cols)].mean(axis=1).to_numpy(dtype=np.float64, copy=False)
    post = forward_filter_hmm_posteriors(agg_signal, hmm_model)
    regime_idx = np.argmax(post, axis=1).astype(np.float64)
    high_regime_prob = post[:, -1]

    reg_series = pd.Series(regime_idx, index=combined_era_means.index)
    prob_series = pd.Series(high_regime_prob, index=combined_era_means.index)

    out["hmm_regime_label"] = quantizer_fn(
        era_vals.map(reg_series).to_numpy(dtype=np.float64),
        era_vals,
        "hmm_regime_label",
        quantize_scope,
    )
    out["hmm_high_regime_prob"] = quantizer_fn(
        era_vals.map(prob_series).to_numpy(dtype=np.float64),
        era_vals,
        "hmm_high_regime_prob",
        quantize_scope,
    )
    return out


def compute_causal_kalman_1d(
    values: np.ndarray,
    process_noise: float = 1e-4,
    obs_noise: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run a strictly causal scalar random-walk Kalman filter returning (filtered_state, innovation)."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    n_obs = len(arr)
    if n_obs == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    q_val = max(1e-9, float(process_noise))
    r_val = max(1e-6, float(obs_noise))

    state = np.empty(n_obs, dtype=np.float64)
    innov = np.empty(n_obs, dtype=np.float64)
    x_est = float(arr[0]) if np.isfinite(arr[0]) else 0.0
    p_est = 1.0
    for idx in range(n_obs):
        p_pred = p_est + q_val
        obs = float(arr[idx]) if np.isfinite(arr[idx]) else x_est
        err = obs - x_est
        gain = p_pred / (p_pred + r_val)
        x_est = x_est + gain * err
        p_est = (1.0 - gain) * p_pred
        state[idx] = x_est
        innov[idx] = err
    return state, innov


def build_kalman_era_features(
    combined_era_means: pd.DataFrame,
    era_vals: pd.Series,
    top_cols: Sequence[str],
    process_noise: float,
    obs_noise: float,
    quantizer_fn: Any,
    quantize_scope: str,
) -> Dict[str, np.ndarray]:
    """Build causal Kalman filtered level and innovation features per top-N era mean."""
    out: Dict[str, np.ndarray] = {}
    if not top_cols or len(combined_era_means) == 0:
        return out
    for col in top_cols:
        series_vals = combined_era_means[col].to_numpy(dtype=np.float64, copy=False)
        kf_state, kf_innov = compute_causal_kalman_1d(
            series_vals,
            process_noise=process_noise,
            obs_noise=obs_noise,
        )
        state_series = pd.Series(kf_state, index=combined_era_means.index)
        innov_series = pd.Series(kf_innov, index=combined_era_means.index)
        state_name = f"{col}_kalman_state"
        innov_name = f"{col}_kalman_innov"
        out[state_name] = quantizer_fn(
            era_vals.map(state_series).to_numpy(dtype=np.float64),
            era_vals,
            state_name,
            quantize_scope,
        )
        out[innov_name] = quantizer_fn(
            era_vals.map(innov_series).to_numpy(dtype=np.float64),
            era_vals,
            innov_name,
            quantize_scope,
        )
    return out


def fit_factor_analysis_model(
    X_fit: np.ndarray,
    n_components: int,
    random_state: int = 42,
) -> Tuple[StandardScaler, FactorAnalysis]:
    """Fit StandardScaler + FactorAnalysis strictly on training rows."""
    scaler = StandardScaler().fit(X_fit)
    X_scaled = scaler.transform(X_fit)
    eff_k = max(1, min(int(n_components), X_fit.shape[1], max(1, X_fit.shape[0] - 1)))
    fa = FactorAnalysis(n_components=eff_k, random_state=int(random_state), max_iter=200)
    fa.fit(X_scaled)
    return scaler, fa


def transform_factor_analysis_features(
    base_features: pd.DataFrame,
    era_vals: Optional[pd.Series],
    factor_scaler: StandardScaler,
    factor_model: FactorAnalysis,
    quantizer_fn: Any,
    quantize_scope: str,
) -> Dict[str, np.ndarray]:
    """Project rows onto fitted FactorAnalysis loadings and quantize to 5-bin int8."""
    n_rows = len(base_features)
    n_comp = int(getattr(factor_model, "n_components", 1))
    scores = np.empty((n_rows, n_comp), dtype=np.float32)
    batch_size = 65_536
    for start_r in range(0, n_rows, batch_size):
        end_r = min(n_rows, start_r + batch_size)
        chunk = base_features[start_r:end_r].to_numpy(dtype=np.float32, copy=False)
        chunk_scaled = factor_scaler.transform(chunk)
        scores[start_r:end_r] = factor_model.transform(chunk_scaled)
    out: Dict[str, np.ndarray] = {}
    for comp_idx in range(n_comp):
        feat_name = f"factor_loading_{comp_idx}"
        out[feat_name] = quantizer_fn(scores[:, comp_idx], era_vals, feat_name, quantize_scope)
    return out
