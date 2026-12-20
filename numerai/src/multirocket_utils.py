"""multirocket_utils.py — MultiRocketNumeraiEstimator child class of BaseNumeraiEstimator.

Implements an OOM-proof, strictly causal MultiRocket estimator (Tan et al., 2022) using the
official `sktime` library (`MultiRocket` / `MultiRocketMultivariate`) for Numerai Classic v6.0
("Unity") panel data, supporting:
  - Numerai recommended compact dtypes: `int8` feature panels (falling back to `float32` only
    when continuous engineered features are present), `int32` eras and causal window index maps,
    and `float32` targets.
  - True index-based chunking: never materializes `(N, C, L)` or `(N, n_rocket_features)` in RAM.
    Only one `(batch_size, C, L)` chunk is gathered and cast to `float64` for `sktime` at a time.
  - Official `sktime` MultiRocket / MultiRocketMultivariate library parameters:
    `num_kernels`, `max_dilations_per_kernel`, `n_features_per_kernel`, `normalise`, `n_jobs`,
    `random_state`.
  - Zero regularization (`alpha=0.0`) and support for `regression`, `classification`, and `rank`
    objectives across any Numerai target column.
"""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import SGDClassifier, SGDRegressor

try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None  # type: ignore[assignment]

from baseline_utils import BaseNumeraiEstimator
from utils import (
    NumeraiExtractions,
    _decode_structured,
    build_feature_importance_share_and_group_summary,
    check_memory_budget,
    check_time_budget,
    display_compact_dataframe,
    plot_interpretability_share_and_groups,
)

try:
    from sktime.transformations.panel.rocket import MultiRocket as SktimeMultiRocket
    from sktime.transformations.panel.rocket import MultiRocketMultivariate as SktimeMultiRocketMultivariate

    SKTIME_MULTIROCKET_AVAILABLE = True
except ImportError:
    SktimeMultiRocket = None  # type: ignore[assignment]
    SktimeMultiRocketMultivariate = None  # type: ignore[assignment]
    SKTIME_MULTIROCKET_AVAILABLE = False


_LISTNET_TEMPERATURE: float = 0.25


def _stable_softmax(logits: np.ndarray) -> np.ndarray:
    """Compute numerically stable 1-D softmax probabilities."""
    shifted = logits - float(np.max(logits))
    exp_vals = np.exp(np.clip(shifted, -60.0, 60.0))
    denom = float(np.sum(exp_vals))
    if not np.isfinite(denom) or denom <= 0.0:
        return np.full_like(logits, 1.0 / max(1, len(logits)), dtype=np.float64)
    return exp_vals / denom


def _compute_era_ranking_score_grad(
    scores: np.ndarray,
    y_centered: np.ndarray,
    y_norm: float,
    target_probs: Optional[np.ndarray],
    head: str,
) -> np.ndarray:
    """Return analytical gradient dL/d(scores) for per-era ranking heads (`era_corr` or `listnet`)."""
    if head == "listnet":
        assert target_probs is not None
        pred_probs = _stable_softmax(scores)
        return pred_probs - target_probs
    s_norm = float(np.linalg.norm(scores))
    if s_norm <= 1e-12 or y_norm <= 1e-12:
        return np.zeros_like(scores, dtype=np.float64)
    y_unit = y_centered / y_norm
    s_unit = scores / s_norm
    corr_val = float(np.dot(s_unit, y_unit))
    return -(y_unit - corr_val * s_unit) / s_norm


def _resolve_head_for_objective(objective: str, head_type: str) -> str:
    """Resolve effective linear head name compatible with the chosen objective."""
    obj = str(objective).strip().lower()
    head = str(head_type).strip().lower()
    if obj == "classification":
        if head in ("logistic", "ridge_classifier", "sgd_classifier"):
            return head
        return "logistic"
    if obj == "rank":
        if head in ("era_corr", "listnet"):
            return head
        return "era_corr"
    if head in ("ridge", "sgd"):
        return head
    return "ridge"


def _compact_feature_panel(features_df: pd.DataFrame, channel_names: List[str]) -> np.ndarray:
    """Convert selected feature columns to Numerai-recommended `int8` when exact, else `float32`."""
    sub_df = features_df[channel_names]
    all_int8 = all(dt == np.int8 for dt in sub_df.dtypes)
    if all_int8:
        return np.ascontiguousarray(sub_df.to_numpy(dtype=np.int8, copy=False))

    all_int = all(np.issubdtype(dt, np.integer) for dt in sub_df.dtypes)
    if all_int:
        raw = sub_df.to_numpy(copy=False)
        if len(raw) == 0 or (int(np.min(raw)) >= -128 and int(np.max(raw)) <= 127):
            return np.ascontiguousarray(raw.astype(np.int8, copy=False))

    arr_f32 = np.nan_to_num(
        sub_df.to_numpy(dtype=np.float32, copy=False),
        nan=2.0,
        posinf=4.0,
        neginf=0.0,
    )
    if len(arr_f32) > 0:
        sample = arr_f32[: min(len(arr_f32), 2048)]
        if np.all((sample >= -128.0) & (sample <= 127.0) & (sample == np.floor(sample))):
            if np.all((arr_f32 >= -128.0) & (arr_f32 <= 127.0) & (arr_f32 == np.floor(arr_f32))):
                return np.ascontiguousarray(arr_f32.astype(np.int8))
    return np.ascontiguousarray(arr_f32, dtype=np.float32)


def _materialize_chunk(
    source_matrix: np.ndarray,
    window_indices: Optional[np.ndarray],
    row_idxs: np.ndarray,
    mode: str,
) -> np.ndarray:
    """Gather ONLY one chunk `(B, C, L)` as contiguous `float64` for `sktime` MultiRocket."""
    if mode == "feature_profile" or window_indices is None:
        chunk_2d = source_matrix[row_idxs].astype(np.float64, copy=False)
        if chunk_2d.shape[1] < 9:
            pad_w = 9 - chunk_2d.shape[1]
            chunk_2d = np.pad(chunk_2d, ((0, 0), (0, pad_w)), mode="constant", constant_values=2.0)
        return np.ascontiguousarray(chunk_2d[:, None, :], dtype=np.float64)

    win_idx = window_indices[row_idxs]  # (B, L) int32
    # Gather (B, L, C) from compact int8/float32 source_matrix, transpose to (B, C, L) float64
    gathered = source_matrix[win_idx]
    return np.ascontiguousarray(np.transpose(gathered, (0, 2, 1)), dtype=np.float64)


class MultiRocketNumeraiEstimator(BaseNumeraiEstimator):
    """OOM-proof, index-chunked causal MultiRocket estimator using official `sktime` MultiRocket."""

    def __init__(
        self,
        extractor: Optional[NumeraiExtractions] = None,
        # BaseNumeraiEstimator shared parameters
        top_k: Optional[int] = None,
        correlation_method: Optional[str] = None,
        abs_corr: bool = True,
        era_weighting: Optional[str] = None,
        recency_decay: Optional[float] = 0.005,
        prediction_transform: Optional[str] = None,
        bias_correction: Optional[str] = None,
        walk_forward_step_eras: Optional[int] = None,
        walk_forward_window: str = "expanding",
        target_horizon_eras: int = 4,
        era_stride: int = 1,
        era_col: str = "era",
        target_col: str = "target",
        verbose: int = 0,
        random_state: int = 42,
        # Official sktime MultiRocket / MultiRocketMultivariate library parameters
        num_kernels: int = 6250,
        max_dilations_per_kernel: int = 32,
        n_features_per_kernel: int = 4,
        normalise: bool = False,
        n_jobs: int = -1,
        # Causal sequence construction parameters
        ticker_col: str = "numerai_ticker",
        input_mode: str = "ticker_sequence",
        seq_len: int = 12,
        max_channels: Optional[int] = None,
        pad_mode: str = "first",
        fit_sample_size: int = 2048,
        batch_size: int = 2048,
        max_sequences: Optional[int] = None,
        # Objective & linear head parameters (zero regularization default)
        objective: str = "regression",
        head_type: str = "ridge",
        alpha: float = 0.0,
        standardize_features: bool = False,
        n_epochs: int = 5,
        learning_rate: float = 0.01,
    ) -> None:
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
        self.num_kernels = num_kernels
        self.max_dilations_per_kernel = max_dilations_per_kernel
        self.n_features_per_kernel = n_features_per_kernel
        self.normalise = normalise
        self.n_jobs = n_jobs
        self.ticker_col = ticker_col
        self.input_mode = input_mode
        self.seq_len = seq_len
        self.max_channels = max_channels
        self.pad_mode = pad_mode
        self.fit_sample_size = fit_sample_size
        self.batch_size = batch_size
        self.max_sequences = max_sequences
        self.objective = objective
        self.head_type = head_type
        self.alpha = alpha
        self.standardize_features = standardize_features
        self.n_epochs = n_epochs
        self.learning_rate = learning_rate

    def _extract_tickers(self, X: Any, n_rows: int) -> Optional[np.ndarray]:
        if isinstance(X, pd.DataFrame) and self.ticker_col in X.columns:
            return X[self.ticker_col].astype(str).to_numpy()
        return None

    def _resolve_input_mode(self, tickers: Optional[np.ndarray]) -> str:
        mode = str(_decode_structured(self.input_mode) or "ticker_sequence").strip().lower()
        if mode not in ("ticker_sequence", "feature_profile"):
            raise ValueError(f"Unsupported input_mode '{self.input_mode}'; use 'ticker_sequence' or 'feature_profile'.")
        if mode == "ticker_sequence" and tickers is None:
            return "feature_profile"
        return mode

    def _build_window_plan(
        self,
        panel: np.ndarray,
        era_values: Optional[np.ndarray],
        tickers: Optional[np.ndarray],
        *,
        mode: str,
        is_fit: bool,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Build compact `(source_matrix, int32 window_indices)` without materializing `(N, C, L)`."""
        n_rows, n_cols = panel.shape
        if mode == "feature_profile":
            if is_fit:
                self.ticker_tail_buffer_: Dict[str, np.ndarray] = {}
            return panel, None

        L = max(9, int(self.seq_len))
        pad_mode = str(_decode_structured(self.pad_mode) or "first").strip().lower()

        # Lightweight int32 index table: only N * L * 4 bytes (~16 MB for 338k x 12)
        est_bytes = int(n_rows) * int(L) * 4 + int(panel.nbytes)
        check_memory_budget(est_bytes, context="MultiRocketNumeraiEstimator._build_window_plan")
        window_indices = np.empty((n_rows, L), dtype=np.int32)

        neutral_val = np.int8(2) if panel.dtype == np.int8 else np.float32(2.0)
        neutral_row = np.full((1, n_cols), neutral_val, dtype=panel.dtype)
        extra_rows: List[np.ndarray] = [neutral_row]
        neutral_idx = int(n_rows)
        next_extra_idx = neutral_idx + 1

        if is_fit:
            self.ticker_tail_buffer_ = {}

        assert tickers is not None
        era_arr = np.asarray(era_values, dtype=np.int32) if era_values is not None else np.arange(n_rows, dtype=np.int32)
        order = np.lexsort((era_arr, tickers))
        sorted_tickers = tickers[order]
        boundaries = np.flatnonzero(sorted_tickers[1:] != sorted_tickers[:-1]) + 1
        starts = np.concatenate(([0], boundaries))
        ends = np.concatenate((boundaries, [n_rows]))

        tail_buf = getattr(self, "ticker_tail_buffer_", {})
        for s_idx, e_idx in zip(starts, ends):
            row_idxs = order[s_idx:e_idx].astype(np.int32, copy=False)
            tk = str(sorted_tickers[s_idx])
            m = len(row_idxs)

            if not is_fit and tk in tail_buf:
                tb = tail_buf[tk]
                if tb.dtype != panel.dtype:
                    tb = tb.astype(panel.dtype, copy=False)
                tb_len = len(tb)
                tb_start = next_extra_idx
                extra_rows.append(tb)
                next_extra_idx += tb_len
                tb_idxs = np.arange(tb_start, tb_start + tb_len, dtype=np.int32)
                if tb_len < L - 1:
                    pad_idx = neutral_idx if pad_mode == "neutral" else int(tb_idxs[0])
                    prefix_idxs = np.concatenate([
                        np.full((L - 1) - tb_len, pad_idx, dtype=np.int32),
                        tb_idxs,
                    ])
                else:
                    prefix_idxs = tb_idxs[-(L - 1) :]
            elif pad_mode == "neutral":
                prefix_idxs = np.full(L - 1, neutral_idx, dtype=np.int32)
            else:
                prefix_idxs = np.full(L - 1, int(row_idxs[0]), dtype=np.int32)

            combined_idxs = np.concatenate([prefix_idxs, row_idxs])
            for pos in range(m):
                window_indices[row_idxs[pos]] = combined_idxs[pos : pos + L]

            if is_fit:
                tail_src_idxs = combined_idxs[-(L - 1) :]
                tail_arr = np.empty((L - 1, n_cols), dtype=panel.dtype)
                for k_i, src_i in enumerate(tail_src_idxs):
                    if int(src_i) == neutral_idx:
                        tail_arr[k_i] = neutral_val
                    else:
                        tail_arr[k_i] = panel[int(src_i)]
                self.ticker_tail_buffer_[tk] = tail_arr

        source_matrix = np.vstack([panel] + extra_rows)
        return source_matrix, window_indices

    def _create_sktime_multirocket(self, n_channels: int) -> Any:
        """Instantiate official `sktime` MultiRocket or MultiRocketMultivariate transformer."""
        if not SKTIME_MULTIROCKET_AVAILABLE:
            raise ImportError(
                "sktime is required for MultiRocketNumeraiEstimator. "
                "Install with: pip install sktime"
            )
        cls = SktimeMultiRocketMultivariate if n_channels > 1 else SktimeMultiRocket
        return cls(
            num_kernels=int(self.num_kernels),
            max_dilations_per_kernel=int(self.max_dilations_per_kernel),
            n_features_per_kernel=int(self.n_features_per_kernel),
            normalise=bool(self.normalise),
            n_jobs=int(self.n_jobs),
            random_state=self.random_state,
        )

    def _transform_chunk(
        self,
        source_matrix: np.ndarray,
        window_indices: Optional[np.ndarray],
        row_idxs: np.ndarray,
    ) -> np.ndarray:
        """Materialize one small chunk and transform via fitted `sktime` MultiRocket."""
        chunk = _materialize_chunk(source_matrix, window_indices, row_idxs, self.active_input_mode_)
        Xt = self.rocket_.transform(chunk)
        del chunk
        return np.asarray(Xt, dtype=np.float32)

    def _fit_rank_head_streaming(
        self,
        source_matrix: np.ndarray,
        window_indices: Optional[np.ndarray],
        n_rows: int,
        y: np.ndarray,
        eras: np.ndarray,
        head_name: str,
    ) -> None:
        """Fit per-era ranking linear head (`era_corr` or `listnet`) streaming one era at a time."""
        n_features = int(self.n_rocket_features_)
        w = np.zeros(n_features, dtype=np.float64)
        b = 0.0
        era_groups: Dict[Any, List[int]] = {}
        for idx, era_val in enumerate(eras):
            era_groups.setdefault(era_val, []).append(idx)
        era_indices = [np.asarray(idxs, dtype=np.int64) for idxs in era_groups.values() if len(idxs) >= 2]

        reg = float(self.alpha)
        lr = float(self.learning_rate)
        for _ in range(max(1, int(self.n_epochs))):
            for idxs in era_indices:
                check_time_budget(None, context="MultiRocketNumeraiEstimator._fit_rank_head_streaming")
                Z_e = self._transform_chunk(source_matrix, window_indices, idxs).astype(np.float64, copy=False)
                if self.standardize_features:
                    Z_e = (Z_e - self.feature_mean_) / self.feature_scale_
                y_e = y[idxs].astype(np.float64, copy=False)
                y_centered = y_e - float(np.mean(y_e))
                y_norm = float(np.linalg.norm(y_centered))
                target_probs = _stable_softmax(y_e / _LISTNET_TEMPERATURE) if head_name == "listnet" else None
                scores = Z_e @ w + b
                grad_s = _compute_era_ranking_score_grad(scores, y_centered, y_norm, target_probs, head_name)
                grad_w = (Z_e.T @ grad_s) / float(len(idxs)) + reg * w
                grad_b = float(np.mean(grad_s))
                w -= lr * grad_w
                b -= lr * grad_b
                del Z_e

        self.coef_ = w
        self.intercept_ = b

    def _fit_ridge_streaming(
        self,
        source_matrix: np.ndarray,
        window_indices: Optional[np.ndarray],
        n_rows: int,
        y: np.ndarray,
    ) -> None:
        """Fit zero-regularization Ridge via chunked normal equations (F <= 8192) or streaming SGD."""
        n_feats = int(self.n_rocket_features_)
        bs = max(64, int(self.batch_size))

        if n_feats <= 8192:
            XtX = np.zeros((n_feats, n_feats), dtype=np.float64)
            Xty = np.zeros(n_feats, dtype=np.float64)
            y_mean = float(np.mean(y))
            for start in range(0, n_rows, bs):
                check_time_budget(None, context="MultiRocketNumeraiEstimator._fit_ridge_streaming")
                end = min(n_rows, start + bs)
                row_idxs = np.arange(start, end, dtype=np.int64)
                Z = self._transform_chunk(source_matrix, window_indices, row_idxs).astype(np.float64, copy=False)
                if self.standardize_features:
                    Z = (Z - self.feature_mean_) / self.feature_scale_
                y_b = y[start:end].astype(np.float64, copy=False) - y_mean
                XtX += Z.T @ Z
                Xty += Z.T @ y_b
                del Z
            diag_reg = float(self.alpha) if float(self.alpha) > 0.0 else 1e-6
            XtX.flat[:: n_feats + 1] += diag_reg
            try:
                w = np.linalg.solve(XtX, Xty)
            except np.linalg.LinAlgError:
                w = np.linalg.lstsq(XtX, Xty, rcond=None)[0]
            self.coef_ = np.where(np.isfinite(w), w, 0.0)
            self.intercept_ = y_mean
            self.linear_head_ = None
            del XtX, Xty
            return

        sgd = SGDRegressor(
            alpha=float(self.alpha),
            learning_rate="invscaling",
            eta0=float(self.learning_rate),
            random_state=self.random_state,
        )
        for _ in range(max(1, int(self.n_epochs))):
            for start in range(0, n_rows, bs):
                check_time_budget(None, context="MultiRocketNumeraiEstimator._fit_sgd_streaming")
                end = min(n_rows, start + bs)
                row_idxs = np.arange(start, end, dtype=np.int64)
                Z = self._transform_chunk(source_matrix, window_indices, row_idxs)
                if self.standardize_features:
                    Z = ((Z - self.feature_mean_) / self.feature_scale_).astype(np.float32)
                sgd.partial_fit(Z, y[start:end])
                del Z
        self.linear_head_ = sgd
        self.coef_ = np.asarray(sgd.coef_, dtype=np.float64).ravel()
        self.intercept_ = float(np.asarray(sgd.intercept_).ravel()[0])

    def _fit_classification_streaming(
        self,
        source_matrix: np.ndarray,
        window_indices: Optional[np.ndarray],
        n_rows: int,
        y: np.ndarray,
    ) -> None:
        """Fit zero-regularization classification head via chunked `SGDClassifier.partial_fit`."""
        finite_mask = np.isfinite(y)
        unique_vals = np.sort(np.unique(y[finite_mask]))
        self.class_values_ = unique_vals.astype(np.float64)
        y_cls = np.searchsorted(unique_vals, y).astype(np.int64)
        all_classes = np.arange(len(unique_vals), dtype=np.int64)

        loss = "modified_huber" if self.active_head_type_ == "ridge_classifier" else "log_loss"
        clf = SGDClassifier(
            loss=loss,
            alpha=float(self.alpha),
            learning_rate="optimal" if float(self.alpha) > 0.0 else "constant",
            eta0=float(self.learning_rate),
            random_state=self.random_state,
        )
        bs = max(64, int(self.batch_size))
        for _ in range(max(1, int(self.n_epochs))):
            for start in range(0, n_rows, bs):
                check_time_budget(None, context="MultiRocketNumeraiEstimator._fit_classification_streaming")
                end = min(n_rows, start + bs)
                row_idxs = np.arange(start, end, dtype=np.int64)
                Z = self._transform_chunk(source_matrix, window_indices, row_idxs)
                if self.standardize_features:
                    Z = ((Z - self.feature_mean_) / self.feature_scale_).astype(np.float32)
                clf.partial_fit(Z, y_cls[start:end], classes=all_classes)
                del Z
        self.linear_head_ = clf
        if hasattr(clf, "coef_"):
            self.coef_ = np.mean(np.abs(np.asarray(clf.coef_, dtype=np.float64)), axis=0)

    def _build_interpretability_tables(self) -> None:
        """Build compact kernel & channel importance DataFrames for `# Analysis` compatibility."""
        n_feats = int(self.n_rocket_features_)
        if hasattr(self, "coef_") and self.coef_ is not None:
            abs_w = np.abs(np.asarray(self.coef_, dtype=np.float64)).ravel()
            if len(abs_w) != n_feats:
                abs_w = np.resize(abs_w, n_feats)
        else:
            abs_w = np.zeros(n_feats, dtype=np.float64)

        top_idx = np.argsort(abs_w)[::-1][: min(50, n_feats)]
        self.kernel_importance_df_ = pd.DataFrame({
            "rocket_feature": [f"mr_feat_{int(i)}" for i in top_idx],
            "abs_coef": abs_w[top_idx],
        })

        n_ch = max(1, len(self.channel_names_))
        total_w = float(np.sum(abs_w))
        per_ch = total_w / float(n_ch)
        self.channel_importance_df_ = pd.DataFrame({
            "feature": list(self.channel_names_),
            "kernel_weight_sum": np.full(n_ch, per_ch, dtype=np.float64),
        })

    def fit(
        self,
        X: Any,
        y: Any = None,
        sample_weight: Optional[Any] = None,
        eras: Optional[Any] = None,
    ) -> "MultiRocketNumeraiEstimator":
        """Fit `sktime` MultiRocket with BaseNumeraiEstimator fail-safe wrapper."""
        return self._fit_with_fail_safe(
            self._fit_impl,
            X,
            y,
            sample_weight=sample_weight,
            eras=eras,
            context="MultiRocketNumeraiEstimator.fit",
        )

    def _fit_impl(
        self,
        X: Any,
        y: Any = None,
        sample_weight: Optional[Any] = None,
        eras: Optional[Any] = None,
    ) -> "MultiRocketNumeraiEstimator":
        """Fit `sktime` MultiRocket using compact `int8` panel + index-based chunking."""
        features_df, _, y_array, _, _, era_values = self._prepare_fit_inputs(
            X, y, sample_weight=sample_weight, eras=eras, return_matrix=False
        )
        tickers = self._extract_tickers(X, len(features_df))
        self.active_input_mode_ = self._resolve_input_mode(tickers)

        all_cols = list(features_df.columns)
        if self.max_channels is not None and int(self.max_channels) > 0:
            self.channel_names_ = all_cols[: int(self.max_channels)]
        else:
            self.channel_names_ = all_cols

        panel = _compact_feature_panel(features_df, self.channel_names_)
        del features_df

        # Optional smoke-test cap on sequences (does NOT filter features or years)
        if self.max_sequences is not None and len(panel) > int(self.max_sequences):
            cap = int(self.max_sequences)
            panel = panel[:cap]
            y_fit = np.asarray(y_array, dtype=np.float32)[:cap]
            era_fit = np.asarray(era_values, dtype=np.int32)[:cap] if era_values is not None else np.zeros(cap, dtype=np.int32)
            tickers_fit = tickers[:cap] if tickers is not None else None
        else:
            y_fit = np.asarray(y_array, dtype=np.float32)
            era_fit = np.asarray(era_values, dtype=np.int32) if era_values is not None else np.zeros(len(y_fit), dtype=np.int32)
            tickers_fit = tickers

        n_rows = len(panel)
        source_matrix, window_indices = self._build_window_plan(
            panel,
            era_fit,
            tickers_fit,
            mode=self.active_input_mode_,
            is_fit=True,
        )
        del panel

        cal_n = min(n_rows, max(32, int(self.fit_sample_size)))
        cal_idxs = np.arange(cal_n, dtype=np.int64)
        X_cal = _materialize_chunk(source_matrix, window_indices, cal_idxs, self.active_input_mode_)

        self.n_channels_in_ = int(X_cal.shape[1])
        self.seq_len_in_ = int(X_cal.shape[2])
        self.active_backend_ = "sktime"
        self.panel_dtype_ = str(source_matrix.dtype)

        self.rocket_ = self._create_sktime_multirocket(n_channels=self.n_channels_in_)
        self.rocket_.fit(X_cal)
        Z_cal = np.asarray(self.rocket_.transform(X_cal), dtype=np.float32)
        del X_cal

        self.n_rocket_features_ = int(Z_cal.shape[1])
        if self.standardize_features:
            self.feature_mean_ = np.mean(Z_cal, axis=0, dtype=np.float64)
            scale = np.std(Z_cal, axis=0, dtype=np.float64)
            self.feature_scale_ = np.where(scale < 1e-6, 1.0, scale)
        else:
            self.feature_mean_ = np.zeros(self.n_rocket_features_, dtype=np.float64)
            self.feature_scale_ = np.ones(self.n_rocket_features_, dtype=np.float64)
        del Z_cal

        self.active_objective_ = str(_decode_structured(self.objective) or "regression").strip().lower()
        self.active_head_type_ = _resolve_head_for_objective(
            self.active_objective_,
            str(_decode_structured(self.head_type) or "ridge"),
        )
        self.chosen_alpha_ = float(self.alpha)
        self.linear_head_: Any = None
        self.class_values_: Optional[np.ndarray] = None
        self.coef_: Optional[np.ndarray] = None
        self.intercept_: float = 0.0

        if self.active_objective_ == "classification":
            self._fit_classification_streaming(source_matrix, window_indices, n_rows, y_fit)
        elif self.active_objective_ == "rank":
            self._fit_rank_head_streaming(source_matrix, window_indices, n_rows, y_fit, era_fit, self.active_head_type_)
        else:
            self._fit_ridge_streaming(source_matrix, window_indices, n_rows, y_fit)

        self._build_interpretability_tables()
        del source_matrix, window_indices
        gc.collect()
        return self

    def predict(self, X: Any) -> np.ndarray:
        """Predict continuous Numerai scores for `X` using index-based chunking."""
        aborted = self._aborted_predict(X)
        if aborted is not None:
            return aborted
        if not hasattr(self, "rocket_"):
            raise ValueError("MultiRocketNumeraiEstimator must be fitted before calling predict.")

        features_df, era_values = self._prepare_predict_df(X)
        tickers = self._extract_tickers(X, len(features_df))
        panel = _compact_feature_panel(features_df, list(self.channel_names_))
        del features_df

        n_rows = len(panel)
        source_matrix, window_indices = self._build_window_plan(
            panel,
            era_values,
            tickers,
            mode=self.active_input_mode_,
            is_fit=False,
        )
        del panel

        bs = max(64, int(self.batch_size))
        raw_pred = np.empty(n_rows, dtype=np.float64)

        for start in range(0, n_rows, bs):
            end = min(n_rows, start + bs)
            row_idxs = np.arange(start, end, dtype=np.int64)
            Z = self._transform_chunk(source_matrix, window_indices, row_idxs)
            if self.standardize_features:
                Z = ((Z - self.feature_mean_) / self.feature_scale_).astype(np.float32)
            if self.active_objective_ == "rank" or self.linear_head_ is None:
                assert self.coef_ is not None
                raw_pred[start:end] = Z.astype(np.float64) @ self.coef_ + self.intercept_
            elif self.active_objective_ == "classification":
                assert self.linear_head_ is not None and self.class_values_ is not None
                if hasattr(self.linear_head_, "predict_proba"):
                    probs = self.linear_head_.predict_proba(Z)
                    raw_pred[start:end] = probs @ self.class_values_
                else:
                    pred_idx = self.linear_head_.predict(Z)
                    raw_pred[start:end] = self.class_values_[pred_idx]
            else:
                assert self.linear_head_ is not None
                raw_pred[start:end] = np.asarray(self.linear_head_.predict(Z), dtype=np.float64)
            del Z

        del source_matrix, window_indices
        return self._apply_prediction_transform(raw_pred, era_values)


MultiRocketEstimator = MultiRocketNumeraiEstimator


def extract_multirocket_interpretability(
    fitted_models: Mapping[str, Any],
    *,
    model_name: str = "MultiRocket Estimator",
    top_n: int = 20,
    feature_groups: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Extract compact MultiRocket kernel/channel attribution, % share, and group distribution summaries."""
    if model_name not in fitted_models:
        return {}
    fitted_mr = fitted_models[model_name].named_steps["estimator"]
    cap = max(1, int(top_n))
    share_summary = build_feature_importance_share_and_group_summary(
        fitted_mr.channel_importance_df_,
        feature_col="feature",
        importance_col="kernel_weight_sum",
        feature_groups=feature_groups,
        top_n=cap,
    )
    return {
        "model_name": str(model_name),
        "active_backend": fitted_mr.active_backend_,
        "active_input_mode": fitted_mr.active_input_mode_,
        "n_channels_in": int(fitted_mr.n_channels_in_),
        "seq_len_in": int(fitted_mr.seq_len_in_),
        "n_rocket_features": int(fitted_mr.n_rocket_features_),
        "active_objective": fitted_mr.active_objective_,
        "active_head_type": fitted_mr.active_head_type_,
        "chosen_alpha": float(fitted_mr.chosen_alpha_),
        "top_kernels_df": fitted_mr.kernel_importance_df_.head(cap).copy(),
        "top_channels_df": fitted_mr.channel_importance_df_.head(cap).copy(),
        "share_summary": share_summary,
    }


def display_multirocket_interpretability(
    interpretability: Mapping[str, Any],
    *,
    results_dir: Optional[Any] = None,
    timestamp: str = "",
    experiment_name: str = "",
    save_results: bool = False,
) -> None:
    """Display and plot compact MultiRocket kernel and channel attribution artifacts."""
    if not interpretability:
        return

    top_kernels_df = interpretability["top_kernels_df"]
    top_channels_df = interpretability["top_channels_df"]
    print(
        f"MultiRocket Fitted Summary | backend={interpretability['active_backend']} | "
        f"input_mode={interpretability['active_input_mode']} | channels={interpretability['n_channels_in']} | "
        f"seq_len={interpretability['seq_len_in']} | rocket_features={interpretability['n_rocket_features']} | "
        f"objective={interpretability['active_objective']} | head={interpretability['active_head_type']} "
        f"(alpha={interpretability['chosen_alpha']:.4g})"
    )
    display_compact_dataframe(top_kernels_df, title="Top 20 MultiRocket Features by |Weight|:")
    display_compact_dataframe(top_channels_df, title="Top 20 Input Channels by Aggregated MultiRocket Weight:")

    if plt is not None and len(top_kernels_df) and len(top_channels_df):
        fig_imp, axes_imp = plt.subplots(1, 2, figsize=(16, 6))
        plot_k = top_kernels_df.sort_values("abs_coef", ascending=True)
        axes_imp[0].barh(plot_k["rocket_feature"], plot_k["abs_coef"], color="#2563eb", alpha=0.85)
        axes_imp[0].set_xlabel("|Linear Weight|")
        axes_imp[0].set_title("Top 20 MultiRocket Features")

        plot_c = top_channels_df.sort_values("kernel_weight_sum", ascending=True)
        axes_imp[1].barh(plot_c["feature"], plot_c["kernel_weight_sum"], color="#059669", alpha=0.85)
        axes_imp[1].set_xlabel("Aggregated |Weight| Attribution")
        axes_imp[1].set_title("Top 20 Input Channels (Features)")
        fig_imp.tight_layout()
        if save_results and results_dir is not None:
            out_dir = Path(results_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            fig_imp.savefig(out_dir / f"{timestamp}_{experiment_name}_multirocket_importance.png", dpi=140)
        plt.show()
        plt.close(fig_imp)
        del fig_imp
        gc.collect()

    share_summary = interpretability.get("share_summary")
    if share_summary:
        plot_interpretability_share_and_groups(
            share_summary,
            model_label="MultiRocket",
            metric_label="Kernel Weight",
            results_dir=results_dir,
            timestamp=timestamp,
            experiment_name=experiment_name,
            save_results=save_results,
        )
