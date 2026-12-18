---
name: numerai-dtypes-and-memory
description: >-
  Preserves Numerai's intentionally released compact quantized data types (`int8`
  features, `int32` eras and indices, `float32` targets) across all data loading,
  feature extraction, sequence construction, and model pipelines. Use whenever
  working with Numerai parquet datasets, building sequence tensors, or writing
  estimators and feature extractors in this repository.
---

# Numerai Recommended Data Types & Memory Discipline

Numerai intentionally ships quantized `int8` feature files (`{0, 1, 2, 3, 4}` values) to help participants fit large multi-era panels (`medium` / `all`, 1,000+ features, 2M+ rows) inside standard 16–30 GB RAM environments (such as Kaggle CPU/GPU VMs).

## 1. Preserve Numerai's Native Dtypes Everywhere Possible
- **Features**: Keep raw Numerai features in **`int8`** (1 byte/value — 4× smaller than `float32`, 8× smaller than `float64`). Only promote to `float32` when continuous engineered features (e.g., z-scores, Fourier harmonics, rolling means) are created, and never promote an entire panel to `float64`.
- **Eras & Row/Window Indices**: Keep `era` columns and precomputed causal history index tables `(N, L)` in **`int32`** (4 bytes/value).
- **Targets & Predictions**: Keep target columns in **`float32`**. Use `float64` only for small per-batch linear algebra accumulators (e.g., normal equations, per-era correlations, or single-chunk library inputs).
- **Tail Buffers**: Store per-ticker validation warm-up buffers in the same compact dtype as the base panel (`int8` whenever possible).

## 2. Never Materialize Full 3D Tensors or Wide Feature Matrices
- **Never** allocate `(N, C, L)` sequence tensors or `(N, n_kernels)` transformed matrices for the full dataset in RAM.
- Instead, keep the base panel in `int8`, precompute a lightweight `int32` `(N, L)` index map, and materialize **only one `(batch_size, C, L)` chunk at a time**, casting only that chunk to `float32`/`float64` if required by a library (e.g., `sktime`, PyTorch, TensorFlow), then freeing it immediately.
- Use streaming / chunked fitting (`partial_fit`, batched normal equations `XtX += Z.T @ Z`, or per-era streaming) and chunked prediction (`batch_size`) so peak RAM stays flat regardless of dataset size.
