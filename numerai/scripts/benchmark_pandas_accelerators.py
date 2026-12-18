"""Micro-benchmark standard `pandas` vs `fireducks.pandas` (CPU) vs `cudf.pandas` (GPU) on Numerai Unity workloads.

Benchmarks three representative Numerai Classic v6.0 ("Unity") tabular operations:
1. Parquet read (`read_parquet` with column projection)
2. Cross-sectional `groupby("era")` mean + std aggregation
3. Causal per-ticker `groupby("numerai_ticker").rolling(window).mean()`

Each backend runs in a clean isolated worker process so `cudf.pandas.install()` and
`fireducks.pandas` activate before `pandas` is imported, and numerical parity is
verified against standard `pandas` reference arrays.
"""

from __future__ import annotations

import argparse
import gc
import importlib
import importlib.util
import json
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

BENCHMARK_BACKENDS: Tuple[str, ...] = ("pandas", "fireducks", "cudf")
JSON_RESULT_PREFIX = "BENCHMARK_JSON::"


def _is_linux_x86_64() -> bool:
    """Return True when running on Linux x86_64."""
    return platform.system().lower() == "linux" and platform.machine().lower() in ("x86_64", "amd64")


def _has_cuda_gpu() -> bool:
    """Detect whether a CUDA-capable GPU is available."""
    try:
        if importlib.util.find_spec("torch") is not None:
            torch_mod = importlib.import_module("torch")
            if hasattr(torch_mod, "cuda") and bool(torch_mod.cuda.is_available()):
                return True
    except (ImportError, RuntimeError, OSError, AttributeError):
        pass

    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        try:
            proc = subprocess.run(
                [nvidia_smi, "-L"],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            if proc.returncode == 0 and bool(proc.stdout.strip()):
                return True
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    return False


def check_backend_availability(backend: str) -> Tuple[bool, str]:
    """Return `(available, reason)` for a requested pandas backend without mutating process state."""
    name = str(backend).strip().lower()
    if name == "pandas":
        return True, "available"
    if name == "fireducks":
        if not _is_linux_x86_64():
            return False, f"requires Linux x86_64 (detected {platform.system()} {platform.machine()})"
        if importlib.util.find_spec("fireducks") is None or importlib.util.find_spec("fireducks.pandas") is None:
            return False, "fireducks not installed"
        return True, "available"
    if name == "cudf":
        if not _has_cuda_gpu():
            return False, "no CUDA GPU detected"
        if importlib.util.find_spec("cudf") is None or importlib.util.find_spec("cudf.pandas") is None:
            return False, "cudf.pandas not installed"
        return True, "available"
    return False, f"unsupported backend '{backend}'"


def _find_unity_parquet_path(
    explicit_path: Optional[str] = None,
    data_version: str = "v6.0",
    data_folder: str = "data_folder",
    kaggle_dataset: str = "svendaj/numerai-data-v6-0-unity",
) -> Optional[Path]:
    """Locate a local or Kaggle Numerai Unity Parquet file if available."""
    if explicit_path:
        candidate = Path(explicit_path).expanduser().resolve()
        if candidate.is_file():
            return candidate
        raise FileNotFoundError(f"Explicit --parquet-path not found: {candidate}")

    dataset_slug_name = kaggle_dataset.split("/")[-1]
    candidate_dirs = (
        Path("/kaggle/input/datasets") / kaggle_dataset,
        Path("/kaggle/input/datasets") / kaggle_dataset / data_version,
        Path("/kaggle/input") / dataset_slug_name,
        REPO_ROOT / data_folder / data_version,
        REPO_ROOT / data_folder / dataset_slug_name,
        REPO_ROOT / data_folder,
    )
    preferred_files = (
        "train_int8.parquet",
        "validation_int8.parquet",
        "train.parquet",
        "validation.parquet",
    )
    for directory in candidate_dirs:
        if not directory.is_dir():
            continue
        for fname in preferred_files:
            fpath = directory / fname
            if fpath.is_file():
                return fpath
    return None


def _prepare_benchmark_parquet(
    temp_dir: Path,
    *,
    explicit_path: Optional[str],
    max_rows: int,
    n_features: int,
    seed: int = 42,
) -> Tuple[Path, List[str], str]:
    """Prepare a Parquet slice from local/Kaggle Unity data or a realistic synthetic Unity panel."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    source_parquet = _find_unity_parquet_path(explicit_path=explicit_path)
    out_path = temp_dir / "unity_benchmark_slice.parquet"

    if source_parquet is not None:
        schema_names = pq.read_schema(source_parquet).names
        feat_cols = [c for c in schema_names if str(c).startswith("feature_")][: max(1, int(n_features))]
        meta_cols = [c for c in ("era", "numerai_ticker") if c in schema_names]
        if "era" in meta_cols and feat_cols:
            read_cols = list(dict.fromkeys(meta_cols + feat_cols))
            pf = pq.ParquetFile(source_parquet)
            batches: List[pa.RecordBatch] = []
            rows_collected = 0
            for batch in pf.iter_batches(batch_size=min(65536, max(1024, int(max_rows))), columns=read_cols):
                remaining = int(max_rows) - rows_collected
                if remaining <= 0:
                    break
                if batch.num_rows > remaining:
                    batch = batch.slice(0, remaining)
                batches.append(batch)
                rows_collected += batch.num_rows
            table = pa.Table.from_batches(batches)
            if "numerai_ticker" not in table.column_names:
                synth_tickers = pa.array([f"T{i % 500:04d}" for i in range(table.num_rows)], type=pa.string())
                table = table.append_column("numerai_ticker", synth_tickers)
            pq.write_table(table, out_path)
            return out_path, feat_cols, f"unity:{source_parquet.name} ({table.num_rows:,} rows x {len(feat_cols)} feats)"

    rng = np.random.default_rng(int(seed))
    n_rows = max(1000, int(max_rows))
    n_feats = max(4, int(n_features))
    n_eras = max(10, min(120, n_rows // 250))
    n_tickers = max(20, min(600, n_rows // max(1, n_eras)))

    eras = np.repeat(np.arange(1, n_eras + 1, dtype=np.int32), int(np.ceil(n_rows / n_eras)))[:n_rows]
    ticker_ids = np.arange(n_rows, dtype=np.int64) % n_tickers
    tickers = [f"T{int(tid):04d}" for tid in ticker_ids]
    feat_cols = [f"feature_{idx:04d}" for idx in range(n_feats)]

    arrays: Dict[str, Any] = {
        "era": pa.array(eras, type=pa.int32()),
        "numerai_ticker": pa.array(tickers, type=pa.string()),
    }
    for col in feat_cols:
        arrays[col] = pa.array(rng.integers(0, 5, size=n_rows, dtype=np.int8), type=pa.int8())

    pq.write_table(pa.table(arrays), out_path)
    return out_path, feat_cols, f"synthetic_unity ({n_rows:,} rows x {n_feats} feats)"


def _materialize_pandas_result(obj: Any) -> np.ndarray:
    """Force lazy evaluation (e.g. FireDucks) and convert a DataFrame/Series to a float64 NumPy array."""
    evaluate_fn = getattr(obj, "_evaluate", None)
    if callable(evaluate_fn):
        evaluate_fn()
    return np.asarray(obj.to_numpy(dtype=np.float64, copy=True), dtype=np.float64)


def _import_backend_pandas(backend: str) -> Any:
    """Import and activate the requested pandas backend in a fresh worker process."""
    name = str(backend).strip().lower()
    if name == "cudf":
        cudf_pandas = importlib.import_module("cudf.pandas")
        cudf_pandas.install()
        return importlib.import_module("pandas")
    if name == "fireducks":
        return importlib.import_module("fireducks.pandas")
    return importlib.import_module("pandas")


def run_single_backend_worker(
    backend: str,
    parquet_path: Path,
    feat_cols: Sequence[str],
    *,
    rolling_window: int,
    rolling_cols_count: int,
    repeats: int,
    output_npz: Path,
) -> Dict[str, Any]:
    """Execute parquet read, `groupby(era)`, and `groupby(ticker).rolling()` timings for one backend."""
    pd_mod = _import_backend_pandas(backend)
    selected_cols = ["era", "numerai_ticker"] + list(feat_cols)
    roll_cols = list(feat_cols[: max(1, min(len(feat_cols), int(rolling_cols_count)))])

    read_times: List[float] = []
    era_times: List[float] = []
    roll_times: List[float] = []
    era_arr: Optional[np.ndarray] = None
    roll_arr: Optional[np.ndarray] = None

    for _ in range(max(1, int(repeats))):
        t0 = time.perf_counter()
        df = pd_mod.read_parquet(parquet_path, columns=selected_cols)
        _ = int(len(df))
        t1 = time.perf_counter()
        read_times.append(t1 - t0)

        t2 = time.perf_counter()
        era_agg = df.groupby("era", sort=True)[list(feat_cols)].agg(["mean", "std"])
        era_arr = _materialize_pandas_result(era_agg)
        t3 = time.perf_counter()
        era_times.append(t3 - t2)

        t4 = time.perf_counter()
        sorted_df = df.sort_values(["numerai_ticker", "era"], kind="stable")
        roll_df = (
            sorted_df.groupby("numerai_ticker", sort=False)[roll_cols]
            .rolling(window=max(2, int(rolling_window)), min_periods=1)
            .mean()
        )
        roll_arr = _materialize_pandas_result(roll_df)
        t5 = time.perf_counter()
        roll_times.append(t5 - t4)

        del df, era_agg, sorted_df, roll_df
        gc.collect()

    np.savez_compressed(
        output_npz,
        era_stats=era_arr if era_arr is not None else np.empty(0, dtype=np.float64),
        rolling_means=roll_arr if roll_arr is not None else np.empty(0, dtype=np.float64),
    )

    read_med = float(np.median(read_times))
    era_med = float(np.median(era_times))
    roll_med = float(np.median(roll_times))
    return {
        "backend": backend,
        "status": "ok",
        "reason": "completed",
        "read_parquet_s": read_med,
        "groupby_era_s": era_med,
        "groupby_ticker_rolling_s": roll_med,
        "total_s": read_med + era_med + roll_med,
    }


def _compute_array_parity(ref_arr: np.ndarray, cand_arr: np.ndarray) -> Tuple[float, bool]:
    """Return `(max_abs_diff, within_tol)` comparing candidate output against pandas reference."""
    if ref_arr.shape != cand_arr.shape:
        return float("inf"), False
    if ref_arr.size == 0:
        return 0.0, True
    ref_nan = np.isnan(ref_arr)
    cand_nan = np.isnan(cand_arr)
    if not np.array_equal(ref_nan, cand_nan):
        return float("inf"), False
    finite_mask = ~ref_nan
    if not np.any(finite_mask):
        return 0.0, True
    abs_diff = np.abs(ref_arr[finite_mask] - cand_arr[finite_mask])
    max_diff = float(np.max(abs_diff))
    within_tol = bool(np.allclose(ref_arr[finite_mask], cand_arr[finite_mask], rtol=1e-4, atol=1e-5))
    return max_diff, within_tol


def _invoke_backend_subprocess(
    backend: str,
    parquet_path: Path,
    feat_cols: Sequence[str],
    *,
    rolling_window: int,
    rolling_cols_count: int,
    repeats: int,
    output_npz: Path,
) -> Dict[str, Any]:
    """Run one backend inside an isolated Python subprocess and parse its JSON timings."""
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker-backend",
        backend,
        "--worker-parquet",
        str(parquet_path),
        "--worker-features-json",
        json.dumps(list(feat_cols)),
        "--worker-output-npz",
        str(output_npz),
        "--rolling-window",
        str(int(rolling_window)),
        "--rolling-cols",
        str(int(rolling_cols_count)),
        "--repeats",
        str(int(repeats)),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        err_tail = (proc.stderr or proc.stdout or "").strip().splitlines()
        msg = err_tail[-1] if err_tail else f"exit code {proc.returncode}"
        return {
            "backend": backend,
            "status": "error",
            "reason": msg[:120],
            "read_parquet_s": float("nan"),
            "groupby_era_s": float("nan"),
            "groupby_ticker_rolling_s": float("nan"),
            "total_s": float("nan"),
        }

    for line in reversed(proc.stdout.splitlines()):
        if line.startswith(JSON_RESULT_PREFIX):
            return json.loads(line[len(JSON_RESULT_PREFIX) :])

    return {
        "backend": backend,
        "status": "error",
        "reason": "missing JSON payload from worker",
        "read_parquet_s": float("nan"),
        "groupby_era_s": float("nan"),
        "groupby_ticker_rolling_s": float("nan"),
        "total_s": float("nan"),
    }


def format_benchmark_table(rows: Sequence[Dict[str, Any]], dataset_label: str) -> str:
    """Format benchmark timing, speedup, and numerical parity rows into a clean ASCII table."""
    header = (
        f"Pandas Accelerator Micro-Benchmark | dataset={dataset_label}\n"
        f"{'Backend':<11} {'Status':<8} {'Read(s)':>9} {'EraGrp(s)':>10} {'TkrRoll(s)':>11} "
        f"{'Total(s)':>9} {'Speedup':>8} {'MaxDiff':>10} {'Parity':<8} Note"
    )
    sep = "-" * len(header.splitlines()[-1])
    lines = [header, sep]
    for row in rows:
        status = str(row["status"])
        if status == "ok":
            read_str = f"{row['read_parquet_s']:.4f}"
            era_str = f"{row['groupby_era_s']:.4f}"
            roll_str = f"{row['groupby_ticker_rolling_s']:.4f}"
            tot_str = f"{row['total_s']:.4f}"
            spd = row.get("speedup", float("nan"))
            spd_str = f"{spd:.2f}x" if np.isfinite(spd) else "n/a"
            mdiff = row.get("max_abs_diff", float("nan"))
            diff_str = f"{mdiff:.2e}" if np.isfinite(mdiff) else "inf"
            parity_str = "PASS" if row.get("parity_ok", False) else "FAIL"
            note = str(row.get("reason", ""))
        else:
            read_str = era_str = roll_str = tot_str = spd_str = diff_str = "-"
            parity_str = "-"
            note = str(row.get("reason", ""))
        lines.append(
            f"{row['backend']:<11} {status:<8} {read_str:>9} {era_str:>10} {roll_str:>11} "
            f"{tot_str:>9} {spd_str:>8} {diff_str:>10} {parity_str:<8} {note}"
        )
    return "\n".join(lines)


def run_benchmark_suite(
    *,
    backends: Sequence[str] = BENCHMARK_BACKENDS,
    parquet_path: Optional[str] = None,
    max_rows: int = 80_000,
    n_features: int = 40,
    rolling_window: int = 8,
    rolling_cols_count: int = 8,
    repeats: int = 2,
) -> List[Dict[str, Any]]:
    """Run the isolated micro-benchmark across requested backends and verify parity against `pandas`."""
    ordered_backends = ["pandas"] + [b for b in backends if str(b).strip().lower() != "pandas"]
    results: List[Dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="numerai_pandas_bench_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        bench_parquet, feat_cols, dataset_label = _prepare_benchmark_parquet(
            tmp_dir,
            explicit_path=parquet_path,
            max_rows=max_rows,
            n_features=n_features,
        )

        ref_era: Optional[np.ndarray] = None
        ref_roll: Optional[np.ndarray] = None
        ref_total_s: Optional[float] = None

        for backend in ordered_backends:
            b_name = str(backend).strip().lower()
            available, reason = check_backend_availability(b_name)
            if not available:
                results.append({
                    "backend": b_name,
                    "status": "skipped",
                    "reason": reason,
                    "read_parquet_s": float("nan"),
                    "groupby_era_s": float("nan"),
                    "groupby_ticker_rolling_s": float("nan"),
                    "total_s": float("nan"),
                    "speedup": float("nan"),
                    "max_abs_diff": float("nan"),
                    "parity_ok": False,
                })
                continue

            out_npz = tmp_dir / f"{b_name}_outputs.npz"
            rec = _invoke_backend_subprocess(
                b_name,
                bench_parquet,
                feat_cols,
                rolling_window=rolling_window,
                rolling_cols_count=rolling_cols_count,
                repeats=repeats,
                output_npz=out_npz,
            )
            if rec["status"] == "ok" and out_npz.is_file():
                with np.load(out_npz) as data:
                    era_arr = data["era_stats"]
                    roll_arr = data["rolling_means"]
                if b_name == "pandas":
                    ref_era = era_arr
                    ref_roll = roll_arr
                    ref_total_s = float(rec["total_s"])
                    rec["speedup"] = 1.0
                    rec["max_abs_diff"] = 0.0
                    rec["parity_ok"] = True
                    rec["reason"] = "reference"
                elif ref_era is not None and ref_roll is not None and ref_total_s is not None:
                    era_diff, era_ok = _compute_array_parity(ref_era, era_arr)
                    roll_diff, roll_ok = _compute_array_parity(ref_roll, roll_arr)
                    rec["speedup"] = ref_total_s / max(1e-9, float(rec["total_s"]))
                    rec["max_abs_diff"] = max(era_diff, roll_diff)
                    rec["parity_ok"] = bool(era_ok and roll_ok)
                    rec["reason"] = "exact parity" if rec["parity_ok"] else "parity mismatch"
            results.append(rec)

        print(format_benchmark_table(results, dataset_label))
    return results


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for orchestrator and isolated worker invocations."""
    parser = argparse.ArgumentParser(description="Benchmark pandas vs fireducks vs cudf.pandas on Numerai workloads.")
    parser.add_argument("--parquet-path", type=str, default=None, help="Optional explicit Unity Parquet file path.")
    parser.add_argument("--rows", type=int, default=80_000, help="Maximum rows to benchmark (default: 80000).")
    parser.add_argument("--features", type=int, default=40, help="Number of feature columns (default: 40).")
    parser.add_argument("--rolling-window", type=int, default=8, help="Per-ticker rolling window size (default: 8).")
    parser.add_argument("--rolling-cols", type=int, default=8, help="Feature columns used in rolling test (default: 8).")
    parser.add_argument("--repeats", type=int, default=2, help="Timing repeats per backend (default: 2).")
    parser.add_argument(
        "--backends",
        nargs="+",
        default=list(BENCHMARK_BACKENDS),
        help="Backends to benchmark (default: pandas fireducks cudf).",
    )
    # Internal isolated-worker flags
    parser.add_argument("--worker-backend", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--worker-parquet", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--worker-features-json", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--worker-output-npz", type=str, default=None, help=argparse.SUPPRESS)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint supporting both benchmark suite mode and isolated worker mode."""
    args = build_arg_parser().parse_args(argv)
    if args.worker_backend:
        feat_cols = json.loads(args.worker_features_json)
        res = run_single_backend_worker(
            backend=args.worker_backend,
            parquet_path=Path(args.worker_parquet),
            feat_cols=feat_cols,
            rolling_window=args.rolling_window,
            rolling_cols_count=args.rolling_cols,
            repeats=args.repeats,
            output_npz=Path(args.worker_output_npz),
        )
        print(f"{JSON_RESULT_PREFIX}{json.dumps(res)}")
        return 0

    run_benchmark_suite(
        backends=args.backends,
        parquet_path=args.parquet_path,
        max_rows=args.rows,
        n_features=args.features,
        rolling_window=args.rolling_window,
        rolling_cols_count=args.rolling_cols,
        repeats=args.repeats,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
