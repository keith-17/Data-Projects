"""Micro-to-macro linear scale-extrapolation memory profiler for baseline validation."""

from __future__ import annotations

import gc
import sys
import tracemalloc
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

try:
    import psutil
except ImportError:  # pragma: no cover - optional dependency
    psutil = None

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from baseline_utils import RidgeBaseline  # noqa: E402
from utils import NumeraiExtractions, estimate_chunk_memory_floor_gb  # noqa: E402


def _make_synthetic_slice(n_rows: int, n_features: int, n_eras: int = 10, seed: int = 42) -> Tuple[pd.DataFrame, np.ndarray]:
    """Build a synthetic int8 Numerai-like DataFrame and float32 target vector."""
    rng = np.random.default_rng(seed)
    feat_data = rng.integers(0, 5, size=(n_rows, n_features), dtype=np.int8)
    cols = [f"feature_{i}" for i in range(n_features)]
    df = pd.DataFrame(feat_data, columns=cols)
    df.insert(0, "era", np.repeat(np.arange(1, n_eras + 1, dtype=np.int32), int(np.ceil(n_rows / n_eras)))[:n_rows])
    df.insert(1, "numerai_ticker", [f"T{i % 200}" for i in range(n_rows)])
    y = rng.random(n_rows, dtype=np.float32)
    return df, y


def measure_ridge_predict_peak_mb(n_rows: int, n_features: int = 1040) -> float:
    """Measure peak tracemalloc + RSS delta (MB) for RidgeBaseline.predict on a slice."""
    df_tr, y_tr = _make_synthetic_slice(min(4000, n_rows), n_features, n_eras=8, seed=7)
    ext = NumeraiExtractions(
        era_col="era",
        ticker_col="numerai_ticker",
        target_col="target",
        correlation_method="pandas_mean",
        variance_threshold=0.02,
        include_rolling_era=False,
        include_lag_diff=False,
    )
    model = RidgeBaseline(extractor=ext, alpha=1.0, era_col="era").fit(df_tr, y_tr)
    del df_tr, y_tr
    gc.collect()

    df_val, _ = _make_synthetic_slice(n_rows, n_features, n_eras=12, seed=99)
    rss_before = psutil.Process().memory_info().rss if psutil is not None else 0
    tracemalloc.start()
    preds = model.predict(df_val)
    _, tm_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss_after = psutil.Process().memory_info().rss if psutil is not None else 0
    rss_delta_mb = max(0.0, float(rss_after - rss_before) / (1024.0 ** 2))
    tm_peak_mb = float(tm_peak) / (1024.0 ** 2)
    del preds, df_val, model
    gc.collect()
    return max(tm_peak_mb, rss_delta_mb)


def run_scale_extrapolation(
    slice_rows: List[int] | None = None,
    n_features: int = 1040,
    chunk_target_rows: int = 350_000,
    full_val_rows: int = 2_800_000,
) -> Dict[str, float]:
    """Fit Peak_MB = alpha * N_rows + beta on small slices and project chunk vs full RAM."""
    if slice_rows is None:
        slice_rows = [2_000, 5_000, 10_000]
    peaks_mb = [measure_ridge_predict_peak_mb(n, n_features=n_features) for n in slice_rows]
    x = np.asarray(slice_rows, dtype=np.float64)
    y = np.asarray(peaks_mb, dtype=np.float64)
    alpha, beta = np.polyfit(x, y, 1)

    proj_chunk_gb = (alpha * chunk_target_rows + beta) / 1024.0
    proj_full_gb = (alpha * full_val_rows + beta) / 1024.0
    analytical_chunk = estimate_chunk_memory_floor_gb(chunk_target_rows, n_features)
    analytical_full = estimate_chunk_memory_floor_gb(full_val_rows, n_features)

    print(f"Slice rows: {slice_rows} -> Peak MB: {[round(v, 1) for v in peaks_mb]}")
    print(f"Linear fit: Peak_MB = {alpha:.5f} * N_rows + {beta:.1f} MB ({alpha * 1e6 / 1024:.2f} GB / 1M rows)")
    print(f"Projected 52-era chunk ({chunk_target_rows:,} rows): empirical={proj_chunk_gb:.2f} GB | analytical={analytical_chunk['projected_peak_gb']:.2f} GB")
    print(f"Projected full val ({full_val_rows:,} rows):      empirical={proj_full_gb:.2f} GB | analytical={analytical_full['projected_peak_gb']:.2f} GB")
    return {
        "alpha_mb_per_row": float(alpha),
        "beta_mb": float(beta),
        "proj_chunk_gb": float(proj_chunk_gb),
        "proj_full_gb": float(proj_full_gb),
    }


if __name__ == "__main__":
    run_scale_extrapolation()
