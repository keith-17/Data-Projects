---
name: notebook-coding-standards
description: >-
  Enforces strict Jupyter notebook and Python module coding conventions for this
  repository: all imports MUST live at the top of the file (Cell 1 in notebooks,
  module top level in `src/*.py` and `tests/*.py` — NEVER inside functions or
  methods), no `def`/`class`/`lambda` in notebooks, no positional indexers
  anywhere, NO nested functions/classes or anonymous `lambda` functions anywhere,
  short single-purpose functions (< half a page) with descriptive variable names,
  centralized configuration in `src/config.py`, vectorized pandas/NumPy
  operations, and an empty code cell immediately after every non-empty code cell.
  Activate before creating or editing any `.ipynb`, `src/*.py`, or `tests/*.py` file.
---

# Notebook & Module Coding Standards

Follow these non-negotiable rules whenever creating, editing, or refactoring any Jupyter notebook (`.ipynb`), helper module (`src/*.py`), or test file (`tests/*.py`) in this repository:

## 1. All Imports at the Top Only (Cell 1 in Notebooks, Module Top in `src/*.py`)
- **NEVER** place `import ...` or `from ... import ...` statements in any notebook code cell other than the top imports cell (Cell 1).
- **NEVER** place `import ...` or `from ... import ...` statements inside functions, methods, or classes in `src/*.py` or `tests/*.py`. Always put every import at the top of the module (use module-level `try / except ImportError` blocks for optional dependencies such as `torch`, `sksurv`, `pycox`, `pytabkit`).
- Whenever a later cell needs a new library, helper function, or class, add its import to Cell 1 and reference the symbol in the downstream cell.

## 2. No Function Definitions in Notebooks
- **NEVER** define functions (`def` or `async def`), classes (`class`), or `lambda` expressions inside any `.ipynb` file.
- Place all reusable, single-purpose, type-hinted helper and plotting functions in `src/*.py` and import them in Cell 1.

## 3. No Positional `.iloc` Indexing Anywhere
- **NEVER** use positional `iloc` indexing in notebooks or `src/*.py` modules.
- Use label-based `.loc`, boolean masks, `.to_numpy()[...]`, `.head()`, `.tail()`, or index slicing instead.

## 4. No Nested Functions, Nested Classes, or Lambdas — Short, Single-Purpose & Explicitly Named Only
- **NEVER** define a function (`def` or `async def`) or `class` inside another function anywhere in `src/*.py` or `tests/*.py`.
- **NEVER** use anonymous `lambda` expressions anywhere in `src/*.py`, `tests/*.py`, or `notebooks/*.ipynb`; replace them with explicit top-level named helpers (`functools.partial` or `operator.itemgetter` where needed).
- Every function MUST be **short (less than half a page / ~30 lines)**, have a **single clear responsibility**, and use **explicit, descriptive variable names** (no cryptic abbreviations like `tbl`, `df`, `vc`, `hn`, `dcol`, `vcol`, `lo`, `hi`).

## 5. Configuration & Parameterized Defaults (`src/config.py`)
- Store all project constants, column names (`USUBJID`, `PROGRESS`, `PROGRESSDAY`, `STUDYTYPE`), table lists, day columns, feature-group rules, sentinel values, plausibility bounds, and horizon thresholds in `src/config.py`.
- Never hardcode file paths, column names, or magic numbers (`365`, `730`, `1095`, `99`, `"USUBJID"`) inside function bodies — pass them as function parameters with defaults imported from `src/config.py`.

## 6. Vectorized Pandas & NumPy First
- Prefer built-in pandas and NumPy vectorized operations (`.isna().agg(...)`, `.quantile([...])`, `.between(...)`, `.groupby(...).agg(...)`, NumPy broadcasting) over manual Python loops.
- Do not reinvent the wheel — use established library primitives whenever appropriate.

## 7. Empty Code Cell After Every Non-Empty Code Cell
- **ALWAYS** place an empty code cell (`""`) immediately after every non-empty code cell (before the next code cell or markdown/header cell) in `.ipynb` notebooks for visual separation and neatness.

## 8. Automatic Hardware & Thread Detection
- Never hardcode thread counts or assume GPU availability. Automatically detect `avail_cpus = os.cpu_count() or 1` and guard GPU checks cleanly so notebooks run identically locally and on Kaggle.
