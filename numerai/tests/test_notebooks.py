"""Unit & integration tests for the Unity notebooks (baseline, LightGBM, MiniRocket, Deep Learning) and their model utility modules."""

from __future__ import annotations

import ast
import builtins
import gc
import importlib
import inspect
import json
import os
import re
import tempfile
import time
import unittest
import warnings
from functools import partial
from pathlib import Path
from unittest import mock

import joblib
from joblib import parallel_backend
from numerai_tools.scoring import correlation_contribution
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit, cross_validate
from sklearn.pipeline import Pipeline
from skopt.space import Categorical, Integer, Real

from _fixtures import NOTEBOOKS_DIR, REPO_ROOT, make_synthetic_numerai_panel
from config import STAKING_BASIS_SCORE_ONLY
from quant_utils import (
    build_era_cv_splits,
    compute_deflated_sharpe_ratio,
    compute_pbo_cscv,
    purge_train_before_validation,
)
import data_utils
from data_utils import enable_pandas_accelerator
import baseline_utils
from baseline_utils import (
    AutoCorrFlip,
    BaseNumeraiEstimator,
    BestBinLookup,
    GlobalTickerTarget,
    KalmanFilter,
    LocalTickerTarget,
    RidgeBaseline,
    SingleBestFeature,
    _EXTRACTION_CACHE,
    _build_extraction_cache_key,
    clear_extraction_cache,
    configure_extraction_cache,
    display_baseline_interpretability,
    display_top_cv_candidates,
    extract_baseline_interpretability,
    extract_cv_analysis_artifacts,
    run_baseline,
)
import lgbm_utils
from lgbm_utils import (
    LightGBMNumeraiEstimator,
    _lgb_dataset_fingerprint,
    clear_lgb_dataset_cache,
    configure_lgb_dataset_cache,
    extract_lgbm_interpretability,
    make_shared_lgb_datasets,
)
import minirocket_utils
from minirocket_utils import (
    MiniRocketNumeraiEstimator,
    _NumpyMiniRocketTransformer,
    _compute_dilations_and_counts,
)
import dl_utils
from dl_utils import (
    MLPNumeraiEstimator,
    RealMLPNumeraiEstimator,
    ResNetNumeraiEstimator,
    TORCH_AVAILABLE,
    TabMNumeraiEstimator,
    build_dl_pipelines,
    display_dl_interpretability,
    extract_dl_interpretability,
)
import utils
from utils import (
    CANONICAL_BASELINES,
    NumeraiExtractions,
    aggregate_chunked_fnc_series,
    build_conditional_bayesian_spaces,
    build_experiment_setup,
    build_quick_results_df,
    candidate_score,
    check_memory_budget,
    compute_diebold_mariano_against_baseline,
    compute_per_era_numerai_corr,
    compute_pinball_loss,
    compute_residual_acf_ljungbox,
    configure_memory_guard,
    deduplicate_param_grid,
    drop_constant_dims,
    evaluate_numerai_predictions,
    export_diagnostics_predictions,
    export_winner_scorecard_json,
    get_distinct_model_colors,
    get_distinct_model_styles,
    iter_prefetched_chunks,
    load_prior_benchmark_summaries,
    make_candidate_scorer,
    normalize_baseline_mode,
    prepare_bayesian_space,
    prepare_tuned_pipeline,
    reset_cv_metric_log,
    simulate_variant_pnl,
    walk_forward_predict,
)
import utils as utils_mod
import visual_utils


UNITY_NOTEBOOKS = (
    "baseline.ipynb",
    "lightgbm.ipynb",
    "xgboost.ipynb",
    "catboost.ipynb",
    "minirocket.ipynb",
    "dl.ipynb",
    "linear_models.ipynb",
    "econometric_time_series.ipynb",
    "state_sequencing.ipynb",
)

STANDARD_DL_STYLE_ANALYSIS_SECTIONS = (
    "## 1. Executive Scorecard (1A–1B)",
    "## 2. Core Performance & Money Visuals (2A–2D)",
    "### NumerAPI v6.0 Dataset Discovery & True MMC vs BMC Proxy Check",
    "### 2A. Simulated Numerai Staking P&L Dashboard (£)",
    "### 2B. Monte Carlo Block-Bootstrap Risk Analysis (£)",
    "### 2C–2D. Cumulative (2C) & Rolling 20-Era (2D) Validation CORR",
    "## 3. Model Diagnostics & Residual Visuals (3A–3E)",
    "### 3A. Model Diagnostics Table",
    "### 3B. Error-Direction Envelope Analysis",
    "### 3D–3E. Model Interpretability (3D) & Top CV Candidates (3E)",
    "## 4. AFML Backtest Visual Story (4A–4B)",
    "### 4A. Statistical Credibility & Regime Dashboard",
    "### 4B. AFML Backtest Credibility Reference Table",
    "## 5. Optional Community Companion: 5A. `numereval` (Council of Elders)",
    "### 5B. Candidate Scoring & Fit Timing Analysis",
)

_NOTEBOOK_BUILTIN_NAMES = frozenset(dir(builtins)) | frozenset({"display", "get_ipython", "__file__", "__name__"})


def _strip_notebook_magics(code: str) -> str:
    """Replace Jupyter line magics and shell escapes with blank lines while preserving line numbers."""
    lines: list[str] = []
    for line in code.splitlines(True):
        if line.lstrip().startswith(("%", "!")):
            lines.append("\n")
        else:
            lines.append(line)
    return "".join(lines)


def _load_src_modules() -> dict[str, object]:
    """Import all top-level Python modules in `src/` keyed by module stem."""
    src_dir = REPO_ROOT / "src"
    modules: dict[str, object] = {}
    for py_path in sorted(src_dir.glob("*.py")):
        if py_path.name.startswith("_"):
            continue
        modules[py_path.stem] = importlib.import_module(py_path.stem)
    return modules


def _collect_notebook_src_imports(
    nb_path: Path,
    src_modules: dict[str, object],
) -> tuple[dict[str, tuple[str, object]], list[str]]:
    """Collect imported `src/*` symbols from a notebook and report any missing module attributes."""
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    imported: dict[str, tuple[str, object]] = {}
    missing: list[str] = []
    for cell_idx, cell in enumerate(nb.get("cells", [])):
        if cell.get("cell_type") != "code":
            continue
        clean_src = _strip_notebook_magics("".join(cell.get("source", [])))
        tree = ast.parse(clean_src, filename=f"{nb_path.name}:cell_{cell_idx}")
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom) or not node.module:
                continue
            mod_name = node.module.split(".")[-1]
            if mod_name not in src_modules:
                continue
            mod = src_modules[mod_name]
            for alias in node.names:
                asname = alias.asname or alias.name
                if hasattr(mod, alias.name):
                    imported[asname] = (f"{mod_name}.{alias.name}", getattr(mod, alias.name))
                else:
                    missing.append(f"{nb_path.name} cell {cell_idx}: {mod_name}.{alias.name} not found")
    return imported, missing


def _validate_call_node_against_signature(
    node: ast.Call,
    qual_name: str,
    target_obj: object,
    location: str,
) -> list[str]:
    """Validate an AST call node's positional and keyword arguments against `inspect.signature(target_obj)`."""
    if not callable(target_obj):
        return []
    try:
        sig = inspect.signature(target_obj)
    except (TypeError, ValueError):
        return []
    violations: list[str] = []
    params = sig.parameters
    accepts_varkw = any(param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values())
    has_star = any(isinstance(arg, ast.Starred) for arg in node.args)
    has_dstar = any(kw.arg is None for kw in node.keywords)
    kw_args = {kw.arg: object() for kw in node.keywords if kw.arg is not None}
    if not accepts_varkw:
        for kw_name in kw_args:
            if kw_name not in params:
                violations.append(f"{location}: {qual_name}() unexpected keyword argument '{kw_name}'")
    if not has_star and not has_dstar:
        pos_args = [object() for arg in node.args if not isinstance(arg, ast.Starred)]
        try:
            sig.bind(*pos_args, **kw_args)
        except TypeError as exc:
            violations.append(f"{location}: {qual_name}() signature mismatch: {exc}")
    return violations


def _audit_notebook_call_signatures(nb_path: Path, src_modules: dict[str, object]) -> list[str]:
    """Check every call to imported `src/*` functions/classes across all code cells of a notebook."""
    imported, violations = _collect_notebook_src_imports(nb_path, src_modules)
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    for cell_idx, cell in enumerate(nb.get("cells", [])):
        if cell.get("cell_type") != "code":
            continue
        clean_src = _strip_notebook_magics("".join(cell.get("source", [])))
        tree = ast.parse(clean_src, filename=f"{nb_path.name}:cell_{cell_idx}")
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            if isinstance(node.func, ast.Name) and node.func.id in imported:
                qual_name, target_obj = imported[node.func.id]
                violations.extend(
                    _validate_call_node_against_signature(
                        node,
                        qual_name,
                        target_obj,
                        f"{nb_path.name} cell {cell_idx} line {node.lineno}",
                    )
                )
    return violations


def _audit_src_internal_call_signatures(py_path: Path, src_modules: dict[str, object]) -> list[str]:
    """Check internal calls to top-level `src/*` callables within a `src/` Python module."""
    mod_name = py_path.stem
    mod = src_modules.get(mod_name)
    if mod is None:
        return []
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    env: dict[str, tuple[str, object]] = {}
    for top in tree.body:
        if isinstance(top, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and hasattr(mod, top.name):
            env[top.name] = (f"{mod_name}.{top.name}", getattr(mod, top.name))
        elif isinstance(top, ast.ImportFrom) and top.module:
            src_mod_name = top.module.split(".")[-1]
            if src_mod_name in src_modules:
                src_mod = src_modules[src_mod_name]
                for alias in top.names:
                    asname = alias.asname or alias.name
                    if hasattr(src_mod, alias.name):
                        env[asname] = (f"{src_mod_name}.{alias.name}", getattr(src_mod, alias.name))
    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in env:
            qual_name, target_obj = env[node.func.id]
            violations.extend(
                _validate_call_node_against_signature(
                    node,
                    qual_name,
                    target_obj,
                    f"src/{py_path.name}:{node.lineno}",
                )
            )
    return violations


def _find_estimator_init_param_mutations(src_modules: dict[str, object]) -> list[str]:
    """Detect sklearn BaseEstimator subclasses in `src/` whose `__init__` mutates constructor params."""
    violations: list[str] = []
    for mod_name, mod in sorted(src_modules.items()):
        py_path = REPO_ROOT / "src" / f"{mod_name}.py"
        if not py_path.is_file():
            continue
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in tree.body:
            if not isinstance(node, ast.ClassDef):
                continue
            cls_obj = getattr(mod, node.name, None)
            if not (isinstance(cls_obj, type) and issubclass(cls_obj, BaseEstimator)):
                continue
            for item in node.body:
                if not (isinstance(item, ast.FunctionDef) and item.name == "__init__"):
                    continue
                param_names = {arg.arg for arg in item.args.args[1:]} | {arg.arg for arg in item.args.kwonlyargs}
                for stmt in ast.walk(item):
                    if not isinstance(stmt, ast.Assign):
                        continue
                    for target in stmt.targets:
                        if (
                            isinstance(target, ast.Attribute)
                            and isinstance(target.value, ast.Name)
                            and target.value.id == "self"
                            and target.attr in param_names
                        ):
                            if not (isinstance(stmt.value, ast.Name) and stmt.value.id == target.attr):
                                violations.append(
                                    f"src/{mod_name}.py:{stmt.lineno} {node.name}.__init__ mutates '{target.attr}'"
                                )
    return violations


def _find_nested_callables_and_lambdas(py_path: object) -> list[str]:
    """Inspect a Python module AST for nested `def`/`class` inside functions or anonymous `lambda` expressions."""
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    violations: list[str] = []
    stack: list[tuple[ast.AST, bool, str]] = [(tree, False, "")]
    while stack:
        node, inside_function, owner_name = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if inside_function:
                violations.append(f"{py_path.name}:{node.lineno} nested def '{node.name}' inside '{owner_name}'")
            for child in ast.iter_child_nodes(node):
                stack.append((child, True, node.name))
        elif isinstance(node, ast.ClassDef):
            if inside_function:
                violations.append(f"{py_path.name}:{node.lineno} nested class '{node.name}' inside '{owner_name}'")
            for child in ast.iter_child_nodes(node):
                stack.append((child, inside_function, owner_name))
        elif isinstance(node, ast.Lambda):
            violations.append(f"{py_path.name}:{node.lineno} anonymous lambda inside '{owner_name or '<module>'}'")
            for child in ast.iter_child_nodes(node):
                stack.append((child, inside_function, owner_name))
        else:
            for child in ast.iter_child_nodes(node):
                stack.append((child, inside_function, owner_name))
    return violations


def _collect_ast_target_names(target: ast.AST) -> set[str]:
    """Extract all variable identifiers bound by an AST assignment/loop target."""
    names: set[str] = set()
    if isinstance(target, ast.Name):
        names.add(target.id)
    elif isinstance(target, (ast.Tuple, ast.List)):
        for elt in target.elts:
            names.update(_collect_ast_target_names(elt))
    elif isinstance(target, ast.Starred):
        names.update(_collect_ast_target_names(target.value))
    return names


def _check_ast_expr_names(
    node: ast.AST | None,
    cell_idx: int,
    defined: set[str],
    deleted_in_cell: dict[str, tuple[int, int]],
    local_scopes: tuple[str, ...],
    comp_vars: frozenset[str],
    issues: list[str],
) -> None:
    """Recursively inspect an AST expression for undefined names and use-after-del errors."""
    if node is None:
        return
    if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
        inner_vars = set(comp_vars)
        for gen in node.generators:
            _check_ast_expr_names(gen.iter, cell_idx, defined, deleted_in_cell, local_scopes, frozenset(inner_vars), issues)
            inner_vars.update(_collect_ast_target_names(gen.target))
            for if_clause in gen.ifs:
                _check_ast_expr_names(if_clause, cell_idx, defined, deleted_in_cell, local_scopes, frozenset(inner_vars), issues)
        if isinstance(node, ast.DictComp):
            _check_ast_expr_names(node.key, cell_idx, defined, deleted_in_cell, local_scopes, frozenset(inner_vars), issues)
            _check_ast_expr_names(node.value, cell_idx, defined, deleted_in_cell, local_scopes, frozenset(inner_vars), issues)
        else:
            _check_ast_expr_names(node.elt, cell_idx, defined, deleted_in_cell, local_scopes, frozenset(inner_vars), issues)
        return
    if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
        if node.id not in defined and node.id not in comp_vars and node.id not in local_scopes:
            if node.id in deleted_in_cell:
                del_cell, del_line = deleted_in_cell[node.id]
                issues.append(
                    f"cell {cell_idx} line {node.lineno}: use-after-del of '{node.id}' (deleted at cell {del_cell} line {del_line})"
                )
            else:
                issues.append(f"cell {cell_idx} line {node.lineno}: undefined name '{node.id}'")
        return
    for child in ast.iter_child_nodes(node):
        _check_ast_expr_names(child, cell_idx, defined, deleted_in_cell, local_scopes, comp_vars, issues)


def _walk_ast_stmt_names(
    stmt: ast.AST,
    cell_idx: int,
    defined: set[str],
    deleted_in_cell: dict[str, tuple[int, int]],
    setup_keys: set[str],
    local_scopes: tuple[str, ...],
    issues: list[str],
) -> None:
    """Track variable definitions, deletions, and loads across statements in execution order."""
    if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
        fn = stmt.value.func
        if (
            isinstance(fn, ast.Attribute)
            and fn.attr == "update"
            and isinstance(fn.value, ast.Call)
            and isinstance(fn.value.func, ast.Name)
            and fn.value.func.id == "globals"
        ):
            defined.update(setup_keys)
    if isinstance(stmt, ast.Import):
        for alias in stmt.names:
            bound = alias.asname or alias.name.split(".")[0]
            defined.add(bound)
            deleted_in_cell.pop(bound, None)
        return
    if isinstance(stmt, ast.ImportFrom):
        for alias in stmt.names:
            bound = alias.asname or alias.name
            defined.add(bound)
            deleted_in_cell.pop(bound, None)
        return
    if isinstance(stmt, ast.Delete):
        for target in stmt.targets:
            if isinstance(target, ast.Name):
                if target.id not in defined and target.id not in local_scopes:
                    issues.append(f"cell {cell_idx} line {stmt.lineno}: del of undefined name '{target.id}'")
                defined.discard(target.id)
                deleted_in_cell[target.id] = (cell_idx, stmt.lineno)
        return
    if isinstance(stmt, ast.Assign):
        _check_ast_expr_names(stmt.value, cell_idx, defined, deleted_in_cell, local_scopes, frozenset(), issues)
        for target in stmt.targets:
            if isinstance(target, (ast.Subscript, ast.Attribute)):
                _check_ast_expr_names(target.value, cell_idx, defined, deleted_in_cell, local_scopes, frozenset(), issues)
                if isinstance(target, ast.Subscript):
                    _check_ast_expr_names(target.slice, cell_idx, defined, deleted_in_cell, local_scopes, frozenset(), issues)
            for bound in _collect_ast_target_names(target):
                defined.add(bound)
                deleted_in_cell.pop(bound, None)
        return
    if isinstance(stmt, ast.AnnAssign):
        _check_ast_expr_names(stmt.value, cell_idx, defined, deleted_in_cell, local_scopes, frozenset(), issues)
        for bound in _collect_ast_target_names(stmt.target):
            defined.add(bound)
            deleted_in_cell.pop(bound, None)
        return
    if isinstance(stmt, ast.AugAssign):
        _check_ast_expr_names(stmt.target, cell_idx, defined, deleted_in_cell, local_scopes, frozenset(), issues)
        _check_ast_expr_names(stmt.value, cell_idx, defined, deleted_in_cell, local_scopes, frozenset(), issues)
        return
    if isinstance(stmt, ast.For):
        _check_ast_expr_names(stmt.iter, cell_idx, defined, deleted_in_cell, local_scopes, frozenset(), issues)
        for bound in _collect_ast_target_names(stmt.target):
            defined.add(bound)
            deleted_in_cell.pop(bound, None)
        for sub_stmt in stmt.body + stmt.orelse:
            _walk_ast_stmt_names(sub_stmt, cell_idx, defined, deleted_in_cell, setup_keys, local_scopes, issues)
        return
    if isinstance(stmt, ast.With):
        for item in stmt.items:
            _check_ast_expr_names(item.context_expr, cell_idx, defined, deleted_in_cell, local_scopes, frozenset(), issues)
            if item.optional_vars is not None:
                for bound in _collect_ast_target_names(item.optional_vars):
                    defined.add(bound)
                    deleted_in_cell.pop(bound, None)
        for sub_stmt in stmt.body:
            _walk_ast_stmt_names(sub_stmt, cell_idx, defined, deleted_in_cell, setup_keys, local_scopes, issues)
        return
    if isinstance(stmt, ast.If):
        _check_ast_expr_names(stmt.test, cell_idx, defined, deleted_in_cell, local_scopes, frozenset(), issues)
        saved_del = dict(deleted_in_cell)
        for sub_stmt in stmt.body:
            _walk_ast_stmt_names(sub_stmt, cell_idx, defined, deleted_in_cell, setup_keys, local_scopes, issues)
        body_del = dict(deleted_in_cell)
        deleted_in_cell.clear()
        deleted_in_cell.update(saved_del)
        for sub_stmt in stmt.orelse:
            _walk_ast_stmt_names(sub_stmt, cell_idx, defined, deleted_in_cell, setup_keys, local_scopes, issues)
        if stmt.orelse:
            both_del = set(body_del) & set(deleted_in_cell)
            for key in list(deleted_in_cell):
                if key not in both_del:
                    deleted_in_cell.pop(key, None)
        else:
            for key, val in body_del.items():
                if key not in saved_del:
                    deleted_in_cell[key] = val
        return
    if isinstance(stmt, ast.Try):
        for sub_stmt in stmt.body:
            _walk_ast_stmt_names(sub_stmt, cell_idx, defined, deleted_in_cell, setup_keys, local_scopes, issues)
        for handler in stmt.handlers:
            extra_scopes = set(local_scopes)
            if handler.name:
                extra_scopes.add(handler.name)
            for sub_stmt in handler.body:
                _walk_ast_stmt_names(sub_stmt, cell_idx, defined, deleted_in_cell, setup_keys, tuple(extra_scopes), issues)
        for sub_stmt in stmt.orelse + stmt.finalbody:
            _walk_ast_stmt_names(sub_stmt, cell_idx, defined, deleted_in_cell, setup_keys, local_scopes, issues)
        return
    _check_ast_expr_names(stmt, cell_idx, defined, deleted_in_cell, local_scopes, frozenset(), issues)


def _audit_notebook_name_flow(nb_path: Path, setup_keys: set[str]) -> list[str]:
    """Audit a notebook top-to-bottom for undefined variable references and use-after-del bugs."""
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    defined = set(_NOTEBOOK_BUILTIN_NAMES)
    deleted_in_cell: dict[str, tuple[int, int]] = {}
    issues: list[str] = []
    for idx, cell in enumerate(nb.get("cells", [])):
        if cell.get("cell_type") != "code":
            continue
        clean = _strip_notebook_magics("".join(cell.get("source", [])))
        if not clean.strip():
            continue
        tree = ast.parse(clean, filename=f"{nb_path.name}:cell_{idx}")
        for stmt in tree.body:
            _walk_ast_stmt_names(stmt, idx, defined, deleted_in_cell, setup_keys, (), issues)
    return [f"{nb_path.name} {msg}" for msg in issues]


def _audit_notebook_empty_code_cell_spacing(nb_path: Path) -> list[str]:
    """Verify every non-empty code cell is immediately followed by an empty code cell."""
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    cells = nb.get("cells", [])
    violations: list[str] = []
    for idx, cell in enumerate(cells):
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", []))
        if not src.strip():
            continue
        next_ok = (
            (idx + 1) < len(cells)
            and cells[idx + 1].get("cell_type") == "code"
            and "".join(cells[idx + 1].get("source", [])).strip() == ""
        )
        if not next_ok:
            violations.append(f"{nb_path.name} cell {idx}: non-empty code cell not followed by empty code cell")
    return violations


def _noop_plt_show(*args: object, **kwargs: object) -> None:
    """No-op replacement for `matplotlib.pyplot.show` during headless unit tests."""
    return None


class TestNotebookStructureAndStandards(unittest.TestCase):
    """Validate structure, syntax, coding standards, and required sections across all Unity notebooks."""

    def test_no_nested_functions_classes_or_lambdas_in_src_or_tests(self) -> None:
        violations: list[str] = []
        for folder_name in ("src", "tests"):
            for py_path in sorted((REPO_ROOT / folder_name).glob("*.py")):
                violations.extend(_find_nested_callables_and_lambdas(py_path))
        self.assertEqual(violations, [], f"Nested functions/classes/lambdas found: {violations}")

    def test_all_unity_notebooks_exist_and_compile_cleanly(self) -> None:
        for nb_name in UNITY_NOTEBOOKS:
            nb_path = NOTEBOOKS_DIR / nb_name
            with self.subTest(notebook=nb_name):
                self.assertTrue(nb_path.is_file(), f"Missing notebook: {nb_path}")
                nb = json.loads(nb_path.read_text(encoding="utf-8"))
                cells = nb.get("cells", [])
                self.assertGreater(len(cells), 10)

                markdown_headings = []
                for idx, cell in enumerate(cells):
                    src = "".join(cell.get("source", []))
                    if cell["cell_type"] == "markdown":
                        markdown_headings.extend(
                            line.strip() for line in src.splitlines() if line.strip().startswith("#")
                        )
                        continue
                    if cell["cell_type"] != "code":
                        continue

                    # Repository coding standards: no forbidden indexer, no def/lambda in notebooks, imports in Cell 1 only
                    self.assertNotIn("." + "iloc", src, f"Forbidden indexer in {nb_name} cell {idx}")
                    self.assertNotIn("display(comparison_df)", src, f"Truncated 42-col comparison_df dump in {nb_name} cell {idx}")
                    self.assertIsNone(
                        re.search(r"^\s*(async\s+)?def\s+", src, flags=re.M),
                        f"Function definition found in {nb_name} cell {idx}",
                    )
                    self.assertIsNone(
                        re.search(r"\blambda\b", src),
                        f"Anonymous lambda found in {nb_name} cell {idx}",
                    )
                    if idx > 1:
                        self.assertIsNone(
                            re.search(r"^\s*(import\s+|from\s+\S+\s+import\s+)", src, flags=re.M),
                            f"Mid-notebook import found in {nb_name} cell {idx}",
                        )

                    # Every non-empty code cell must be syntactically valid Python (ignoring Jupyter magics)
                    cleaned_lines = [
                        line for line in src.splitlines() if not line.lstrip().startswith(("%", "!"))
                    ]
                    cleaned_src = "\n".join(cleaned_lines)
                    if cleaned_src.strip():
                        compile(cleaned_src, f"{nb_name}:cell_{idx}", "exec")

                # Standard workflow backbone shared across all Unity notebooks, plus notebook-specific Analysis hierarchy
                common_sections = (
                    "# Setup",
                    "# Prep",
                    "## Exploratory Data Analysis (EDA)",
                    "# Params",
                    "## Grid",
                    "## Bayesian",
                    "# Train",
                    "# Analysis",
                )
                analysis_sections_by_nb = {
                    "baseline.ipynb": (
                        "## 1. Ranking & Multi-Horizon Accuracy",
                        "### 1A–1B. Executive Scorecard (Money & Science Tables)",
                        "### 1C. Cumulative & Rolling 20-Era Validation CORR",
                        "## 2. Statistical Credibility & Significance",
                        "### 2A. Statistical Credibility & Regime Dashboard",
                        "### 2B. AFML Backtest Credibility Reference Table",
                        "## 3. Asymmetric, Tail-Risk & Calibration Metrics",
                        "### 3A. Error-Direction Envelope & Residuals vs. Actual",
                        "## 4. Business Cost, Staking P&L & Operational Revenue",
                        "### 4A. NumerAPI v6.0 Discovery & Simulated Staking P&L Dashboard (£)",
                        "### 4B. Monte Carlo Block-Bootstrap Risk Analysis (£)",
                        "### 4C. Candidate Scoring & Fit Timing Analysis",
                        "## 5. Residual Diagnostics, Interpretability & Companion Checks",
                        "### 5A. Model Diagnostics Table & Residual ACF / Ljung-Box Check",
                        "### 5B. Model Interpretability & Top CV Candidates",
                        "### 5C. Optional Community Companion: `numereval` (Council of Elders)",
                    ),
                    "lightgbm.ipynb": STANDARD_DL_STYLE_ANALYSIS_SECTIONS,
                    "xgboost.ipynb": STANDARD_DL_STYLE_ANALYSIS_SECTIONS,
                    "catboost.ipynb": STANDARD_DL_STYLE_ANALYSIS_SECTIONS,
                    "minirocket.ipynb": STANDARD_DL_STYLE_ANALYSIS_SECTIONS,
                    "dl.ipynb": STANDARD_DL_STYLE_ANALYSIS_SECTIONS,
                    "linear_models.ipynb": STANDARD_DL_STYLE_ANALYSIS_SECTIONS,
                    "econometric_time_series.ipynb": STANDARD_DL_STYLE_ANALYSIS_SECTIONS,
                    "state_sequencing.ipynb": STANDARD_DL_STYLE_ANALYSIS_SECTIONS,
                }
                expected_sections = common_sections + analysis_sections_by_nb.get(nb_name, ())
                section_positions = []
                for expected_section in expected_sections:
                    self.assertIn(expected_section, markdown_headings, f"{nb_name} missing {expected_section}")
                    section_positions.append(markdown_headings.index(expected_section))
                self.assertEqual(
                    section_positions,
                    sorted(section_positions),
                    f"{nb_name} header sections are out of order: {list(zip(expected_sections, section_positions))}",
                )

    def test_notebook_cell1_imports_expected_model_modules(self) -> None:
        shared_analysis_symbols = (
            "build_compact_afml_reference_table",
            "build_diagnostics_summary_table",
            "build_executive_scorecard_tables",
            "display_compact_dataframe",
            "export_winner_scorecard_json",
            "plot_afml_backtest_story",
            "plot_cumulative_validation_corr",
            "plot_rolling_validation_corr",
            "plot_top2_residuals_vs_actual",
        )
        expected_symbols = {
            "baseline.ipynb": (
                "BestBinLookup",
                "AutoCorrFlip",
                "LocalTickerTarget",
                "clear_extraction_cache",
                "run_baseline",
            ) + shared_analysis_symbols,
            "lightgbm.ipynb": ("LightGBMNumeraiEstimator",) + shared_analysis_symbols,
            "xgboost.ipynb": ("XGBoostNumeraiEstimator",) + shared_analysis_symbols,
            "catboost.ipynb": ("CatBoostNumeraiEstimator",) + shared_analysis_symbols,
            "minirocket.ipynb": ("MiniRocketNumeraiEstimator",) + shared_analysis_symbols,
            "dl.ipynb": (
                "MLPNumeraiEstimator",
                "RealMLPNumeraiEstimator",
                "TabMNumeraiEstimator",
                "ResNetNumeraiEstimator",
                "build_dl_pipelines",
                "extract_dl_interpretability",
                "display_dl_interpretability",
            ) + shared_analysis_symbols,
            "linear_models.ipynb": (
                "build_linear_pipelines",
                "extract_family_interpretability",
                "display_family_interpretability",
            ) + shared_analysis_symbols,
            "econometric_time_series.ipynb": (
                "build_econometric_pipelines",
                "extract_family_interpretability",
                "display_family_interpretability",
            ) + shared_analysis_symbols,
            "state_sequencing.ipynb": (
                "build_state_sequencing_pipelines",
                "extract_family_interpretability",
                "display_family_interpretability",
            ) + shared_analysis_symbols,
        }
        for nb_name, symbols in expected_symbols.items():
            nb = json.loads((NOTEBOOKS_DIR / nb_name).read_text(encoding="utf-8"))
            cell1_src = "".join(nb["cells"][1].get("source", []))
            for sym in symbols:
                with self.subTest(notebook=nb_name, symbol=sym):
                    self.assertIn(sym, cell1_src)

    def test_all_notebooks_have_zero_undefined_names_or_use_after_del(self) -> None:
        setup_keys = set(
            build_experiment_setup(
                model_tag="baselines",
                baseline_mode=["ridge"],
                search_mode="grid",
                score_version="v1_skepta",
                data_version="v6.0",
                era_stride=12,
                save_results=False,
            ).keys()
        )
        violations: list[str] = []
        for nb_path in sorted(NOTEBOOKS_DIR.glob("*.ipynb")):
            violations.extend(_audit_notebook_name_flow(nb_path, setup_keys))
        self.assertEqual(
            violations,
            [],
            "Undefined names or use-after-del errors detected in notebooks:\n" + "\n".join(violations),
        )

    def test_all_notebooks_follow_empty_code_cell_spacing(self) -> None:
        violations: list[str] = []
        for nb_path in sorted(NOTEBOOKS_DIR.glob("*.ipynb")):
            violations.extend(_audit_notebook_empty_code_cell_spacing(nb_path))
        self.assertEqual(
            violations,
            [],
            "Empty-code-cell spacing rule violated:\n" + "\n".join(violations),
        )

    def test_family_notebooks_have_correct_model_tags_and_no_stale_dl_refs(self) -> None:
        expected_tags = {
            "linear_models.ipynb": "linear_models",
            "econometric_time_series.ipynb": "econometric_ts",
            "state_sequencing.ipynb": "state_sequencing",
        }
        for nb_name, expected_tag in expected_tags.items():
            nb = json.loads((NOTEBOOKS_DIR / nb_name).read_text(encoding="utf-8"))
            full_code = "\n".join(
                "".join(cell.get("source", []))
                for cell in nb.get("cells", [])
                if cell.get("cell_type") == "code"
            )
            with self.subTest(notebook=nb_name):
                self.assertIn(f"model_tag='{expected_tag}'", full_code)
                self.assertNotIn("model_tag='dl'", full_code)
                self.assertNotIn("'model_tag': 'dl'", full_code)
                self.assertNotIn("dl_utils", full_code)
                self.assertNotIn("import torch", full_code)
                self.assertNotIn("dl_models", full_code)
                self.assertIn("include_model_slug=True", full_code)

    def test_baseline_cell_150_hp_effect_summary_executes_without_use_after_del(self) -> None:
        nb = json.loads((NOTEBOOKS_DIR / "baseline.ipynb").read_text(encoding="utf-8"))
        target_cells = [
            "".join(cell.get("source", []))
            for cell in nb.get("cells", [])
            if cell.get("cell_type") == "code"
            and "display_top_cv_candidates(cv_analysis_artifacts)" in "".join(cell.get("source", []))
            and "build_hyperparam_effect_summary(cv_analysis_artifacts)" in "".join(cell.get("source", []))
        ]
        self.assertEqual(len(target_cells), 1, "Expected exactly one Cell 150 HP-effect summary cell in baseline.ipynb")

        sample_cv_df = pd.DataFrame(
            [
                {
                    "rank": 1,
                    "mean_test_score": 0.015,
                    "mean_numerai_corr": 0.015,
                    "mean_sharpe": 0.85,
                    "mean_fit_time": 1.2,
                    "param_estimator__alpha": 100.0,
                    "param_estimator__extractor__correlation_method": "pandas_mean",
                },
                {
                    "rank": 2,
                    "mean_test_score": 0.011,
                    "mean_numerai_corr": 0.011,
                    "mean_sharpe": 0.65,
                    "mean_fit_time": 1.8,
                    "param_estimator__alpha": 10.0,
                    "param_estimator__extractor__correlation_method": "spearman",
                },
            ]
        )
        cv_art = extract_cv_analysis_artifacts({"RidgeBaseline": sample_cv_df}, top_n=5, save_results=False)
        ns = {
            "cv_analysis_artifacts": cv_art,
            "display_top_cv_candidates": display_top_cv_candidates,
            "build_hyperparam_effect_summary": utils_mod.build_hyperparam_effect_summary,
            "display_compact_dataframe": utils_mod.display_compact_dataframe,
            "plot_hyperparam_correlation_bars": visual_utils.plot_hyperparam_correlation_bars,
            "plot_categorical_knob_dumbbell": visual_utils.plot_categorical_knob_dumbbell,
            "results_dir": Path(tempfile.gettempdir()),
            "timestamp": "20261214_000000",
            "experiment_name": "test_baseline_cell150",
            "save_plots": False,
            "gc": gc,
        }
        orig_show = plt.show
        plt.show = _noop_plt_show
        try:
            exec(compile(target_cells[0], "baseline.ipynb:cell_150", "exec"), ns)
        finally:
            plt.show = orig_show
        self.assertNotIn("cv_analysis_artifacts", ns)
        self.assertNotIn("_hp_effects", ns)

    def test_minirocket_interpretability_receives_feature_group_mapping(self) -> None:
        nb = json.loads((NOTEBOOKS_DIR / "minirocket.ipynb").read_text(encoding="utf-8"))
        notebook_src = "\n".join("".join(cell.get("source", [])) for cell in nb.get("cells", []))
        self.assertIn(
            "extract_minirocket_interpretability(fitted_default_models, model_name=model_name, "
            "feature_groups=unity_feature_groups_dict)",
            notebook_src,
        )


class TestBaselineNotebookUtils(unittest.TestCase):
    """Unit tests for baseline.ipynb helpers and estimators in src/baseline_utils.py."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.train_df, cls.feature_cols = make_synthetic_numerai_panel(
            n_eras=12, n_tickers=10, n_features=8, start_era=1, seed=101, signal_strength=0.7
        )
        cls.val_df, _ = make_synthetic_numerai_panel(
            n_eras=6, n_tickers=10, n_features=8, start_era=13, seed=202, signal_strength=0.7
        )
        cls.input_cols = ["era", "numerai_ticker"] + cls.feature_cols

    def tearDown(self) -> None:
        clear_extraction_cache()
        configure_extraction_cache(enabled=True, max_entries=4)
        reset_cv_metric_log()

    def test_extraction_cache_config_and_fold_safe_keys(self) -> None:
        cfg = configure_extraction_cache(enabled=True, max_entries=2)
        self.assertEqual(cfg, {"enabled": True, "max_entries": 2})

        ext = NumeraiExtractions(top_k=4)
        X = self.train_df[self.input_cols]
        y = self.train_df["target"].to_numpy(dtype=np.float32)
        eras = self.train_df["era"].to_numpy()

        k1 = _build_extraction_cache_key(ext, X, eras, y)
        k2 = _build_extraction_cache_key(ext, X, eras, y)
        k_diff_y = _build_extraction_cache_key(ext, X, eras, y + 0.1)
        k_diff_ext = _build_extraction_cache_key(NumeraiExtractions(top_k=6), X, eras, y)
        self.assertEqual(k1, k2)
        self.assertNotEqual(k1, k_diff_y)
        self.assertNotEqual(k1, k_diff_ext)

        configure_extraction_cache(enabled=False, max_entries=0)
        self.assertEqual(len(baseline_utils._EXTRACTION_CACHE), 0)

    def test_clear_extraction_cache_frees_populated_entries_on_100_rows(self) -> None:
        small_df, _ = make_synthetic_numerai_panel(
            n_eras=10, n_tickers=10, n_features=6, start_era=1, seed=77
        )
        self.assertEqual(len(small_df), 100)
        configure_extraction_cache(enabled=True, max_entries=4)
        clear_extraction_cache()
        self.assertEqual(len(baseline_utils._EXTRACTION_CACHE), 0)

        est = BestBinLookup(extractor=NumeraiExtractions(top_k=4), top_k=3)
        est.fit(small_df, small_df["target"])
        self.assertGreaterEqual(len(baseline_utils._EXTRACTION_CACHE), 1)

        cleared_count = clear_extraction_cache()
        self.assertGreaterEqual(cleared_count, 1)
        self.assertEqual(len(baseline_utils._EXTRACTION_CACHE), 0)

    def test_persistence_only_artifact_extraction_on_100_rows(self) -> None:
        train_100, feat_cols = make_synthetic_numerai_panel(
            n_eras=10, n_tickers=10, n_features=4, start_era=1, seed=88
        )
        val_100, _ = make_synthetic_numerai_panel(
            n_eras=10, n_tickers=10, n_features=4, start_era=11, seed=89
        )
        self.assertEqual(len(train_100), 100)
        self.assertEqual(len(val_100), 100)
        persist_cols = ["era", "numerai_ticker"]

        pipe = Pipeline([("estimator", LocalTickerTarget(persistence_mode="last", persistence_lag=2, target_horizon_eras=2))])
        grid = {"estimator__persistence_mode": ["last", "expanding_mean"], "estimator__smoothing": [0.0]}
        b_name, entries, cv_df, _, tuned_model = run_baseline(
            "Baseline P (Persistence)",
            pipe,
            grid,
            train_100[persist_cols],
            train_100["target"],
            train_100["era"],
            val_100[persist_cols],
            val_100["target"],
            val_100["era"],
            [],
            search_mode="grid",
            score_version="v1_skepta",
            eval_mode="static",
            cv_object=TimeSeriesSplit(n_splits=2),
            target_horizon_eras=2,
            era_stride=1,
            verbose=0,
            n_jobs=1,
        )
        self.assertEqual(b_name, "Baseline P (Persistence)")
        self.assertIn("Baseline P (Persistence) [Tuned]", entries)

        interp = extract_baseline_interpretability({b_name: tuned_model})
        self.assertIn(b_name, interp)
        self.assertGreater(interp[b_name]["tracked_tickers"], 0)
        display_baseline_interpretability(interp)

        cv_art = extract_cv_analysis_artifacts({b_name: cv_df}, top_n=5, save_results=False)
        self.assertIn(b_name, cv_art["top_candidates"])
        self.assertIn(b_name, cv_art["trial_stats"])
        self.assertEqual(cv_art["top_candidates"][b_name].attrs, {})
        display_top_cv_candidates(cv_art)

    def test_base_estimator_era_weights_and_prediction_transforms(self) -> None:
        eras = np.array([1, 1, 2, 2, 2, 3], dtype=np.int32)
        for mode in (None, "equal_era", "recency_linear", "recency_exp"):
            with self.subTest(era_weighting=mode):
                base = BaseNumeraiEstimator(era_weighting=mode, recency_decay=0.1)
                w = base._compute_era_weights(eras, None, len(eras))
                if mode is None:
                    self.assertIsNone(w)
                else:
                    self.assertEqual(len(w), len(eras))
                    self.assertAlmostEqual(float(np.mean(w)), 1.0, places=6)
                    if mode in ("recency_linear", "recency_exp"):
                        self.assertGreater(float(w[-1]), float(w[0]))

        with self.assertRaises(ValueError):
            BaseNumeraiEstimator()._compute_era_weights(eras, [1.0, 2.0], len(eras))

        raw = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
        ranked = BaseNumeraiEstimator(prediction_transform="era_rank")._transform_predictions_only(raw, eras)
        self.assertTrue(np.all((ranked > 0.0) & (ranked <= 1.0)))
        zscored = BaseNumeraiEstimator(prediction_transform="era_zscore")._transform_predictions_only(raw, eras)
        self.assertAlmostEqual(float(np.mean(zscored[:2])), 0.0, places=6)

    def test_bin_snapping_estimator_fit_predict_and_modes(self) -> None:
        X_tr = self.train_df[self.input_cols]
        y_tr = self.train_df["target"]
        X_va = self.val_df[self.input_cols]

        with self.assertRaises(ValueError):
            BestBinLookup().predict(X_va)

        for agg_mode in ("mean", "corr_weighted"):
            with self.subTest(agg_mode=agg_mode):
                est = BestBinLookup(
                    extractor=NumeraiExtractions(top_k=5),
                    top_k=4,
                    smoothing=5.0,
                    agg_mode=agg_mode,
                    bias_correction="mean_residual",
                )
                est.fit(X_tr, y_tr)
                preds = est.predict(X_va)
                self.assertEqual(len(preds), len(X_va))
                self.assertTrue(np.all(np.isfinite(preds)))
                self.assertEqual(len(est.lookup_table_), 4)

        with self.assertRaises(ValueError):
            BestBinLookup(agg_mode="bad_agg").fit(X_tr, y_tr)

    def test_lag_reversal_estimator_modes_and_errors(self) -> None:
        X_tr = self.train_df[self.input_cols]
        y_tr = self.train_df["target"]
        X_va = self.val_df[self.input_cols]

        with self.assertRaises(ValueError):
            AutoCorrFlip().predict(X_va)

        configs = [
            {"acf_mode": "feature_mean", "acf_metric": "acf", "sign_mode": "hard"},
            {"acf_mode": "feature_corr", "acf_metric": "pacf", "sign_mode": "soft_threshold"},
            {"acf_mode": "feature_mean", "acf_metric": "acf", "sign_mode": "tanh", "prediction_transform": "era_rank"},
        ]
        for cfg in configs:
            with self.subTest(**cfg):
                est = AutoCorrFlip(lag=1, top_k=5, **cfg).fit(X_tr, y_tr)
                preds = est.predict(X_va)
                self.assertEqual(len(preds), len(X_va))
                self.assertTrue(np.all(np.isfinite(preds)))
                self.assertIn("effective_weight", est.rule_summary_.columns)

        with self.assertRaises(ValueError):
            AutoCorrFlip(acf_mode="invalid").fit(X_tr, y_tr)
        with self.assertRaises(ValueError):
            AutoCorrFlip(acf_metric="invalid").fit(X_tr, y_tr)
        with self.assertRaises(ValueError):
            AutoCorrFlip(sign_mode="invalid").fit(X_tr, y_tr)

    def test_persistence_estimator_modes_and_strict_causality(self) -> None:
        X_tr = self.train_df[self.input_cols]
        y_tr = self.train_df["target"]
        X_va = self.val_df[self.input_cols]

        with self.assertRaises(ValueError):
            LocalTickerTarget().predict(X_va)

        for mode in (None, "zero_rule", "last", "rolling_mean", "expanding_mean"):
            with self.subTest(persistence_mode=mode):
                est = LocalTickerTarget(
                    persistence_mode=mode,
                    persistence_lag=4,
                    persistence_window=3,
                    smoothing=1.0,
                    target_horizon_eras=4,
                ).fit(X_tr, y_tr)
                preds = est.predict(X_va)
                self.assertEqual(len(preds), len(X_va))
                self.assertTrue(np.all(np.isfinite(preds)))

        # Unseen ticker must fall back to global_mean_
        est_last = LocalTickerTarget(persistence_mode="last", persistence_lag=4, target_horizon_eras=4).fit(X_tr, y_tr)
        unseen = pd.DataFrame({"era": [20], "numerai_ticker": ["UNSEEN_TICKER"]})
        self.assertAlmostEqual(float(est_last.predict(unseen)[0]), est_last.global_mean_, places=6)

        # Strict causality: changing targets at eras > (query_era - effective_lag) must NOT affect query_era prediction
        query_era = 8
        y_pert = y_tr.copy()
        y_pert.loc[self.train_df["era"] > (query_era - 4)] = 1.0
        est_orig = LocalTickerTarget(persistence_mode="last", persistence_lag=4, target_horizon_eras=4, smoothing=0.0).fit(X_tr, y_tr)
        est_pert = LocalTickerTarget(persistence_mode="last", persistence_lag=4, target_horizon_eras=4, smoothing=0.0).fit(X_tr, y_pert)
        q_df = self.train_df.loc[self.train_df["era"] == query_era, ["era", "numerai_ticker"]]
        np.testing.assert_allclose(est_orig.predict(q_df), est_pert.predict(q_df))

        with self.assertRaises(ValueError):
            LocalTickerTarget(persistence_mode="invalid").fit(X_tr, y_tr)

    def test_run_baseline_smoke_grid_search(self) -> None:
        X_tr = self.train_df[self.input_cols]
        y_tr = self.train_df["target"]
        X_va = self.val_df[self.input_cols]
        y_va = self.val_df["target"]

        pipe = Pipeline([("estimator", BestBinLookup(top_k=4))])
        grid = {"estimator__top_k": [3, 4], "estimator__smoothing": [0.0]}
        name, entries, cv_df, summary, tuned = run_baseline(
            "Baseline A (Test)",
            pipe,
            grid,
            X_tr,
            y_tr,
            self.train_df["era"],
            X_va,
            y_va,
            self.val_df["era"],
            self.feature_cols,
            search_mode="grid",
            score_version="v1_skepta",
            eval_mode="static",
            cv_object=TimeSeriesSplit(n_splits=2),
            verbose=0,
            n_jobs=1,
        )
        self.assertEqual(name, "Baseline A (Test)")
        self.assertIn("Baseline A (Test) [Default]", entries)
        self.assertIn("Baseline A (Test) [Tuned]", entries)
        self.assertGreaterEqual(len(cv_df), 2)
        self.assertEqual(summary["score_version"], "v1_skepta")
        self.assertTrue(hasattr(tuned.named_steps["estimator"], "bin_table_"))


class TestLightGBMNotebookUtils(unittest.TestCase):
    """Unit tests for lightgbm.ipynb estimator & helpers in src/lgbm_utils.py."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.train_df, cls.feature_cols = make_synthetic_numerai_panel(
            n_eras=10, n_tickers=12, n_features=8, start_era=1, seed=303, signal_strength=0.7
        )
        cls.val_df, _ = make_synthetic_numerai_panel(
            n_eras=5, n_tickers=12, n_features=8, start_era=11, seed=404, signal_strength=0.7
        )
        cls.input_cols = ["era", "numerai_ticker"] + cls.feature_cols

    def tearDown(self) -> None:
        clear_lgb_dataset_cache()

    def test_make_shared_lgb_datasets_and_fingerprint(self) -> None:
        X = self.train_df[self.feature_cols]
        y = self.train_df["target"].to_numpy(dtype=np.float32)
        X_val = self.val_df[self.feature_cols]
        y_val = self.val_df["target"].to_numpy(dtype=np.float32)

        tr_ds, val_ds = make_shared_lgb_datasets(X, y, X_val, y_val, max_bin=63)
        self.assertEqual(tr_ds.num_data(), len(X))
        self.assertIsNotNone(val_ds)
        self.assertEqual(val_ds.num_data(), len(X_val))

        fp1 = _lgb_dataset_fingerprint(X, y, None, {"max_bin": 63})
        fp2 = _lgb_dataset_fingerprint(X, y, None, {"max_bin": 63})
        fp3 = _lgb_dataset_fingerprint(X, y, None, {"max_bin": 127})
        self.assertEqual(fp1, fp2)
        self.assertNotEqual(fp1, fp3)

    def test_build_lgbm_model_parameter_clamping_and_modes(self) -> None:
        # RF boosting auto-enables bagging
        rf_model = LightGBMNumeraiEstimator(
            boosting_type="rf", subsample=1.0, subsample_freq=0, max_depth=3, num_leaves=100,
            force_col_wise=True, force_row_wise=True,
        )._build_lgbm_model()
        params = rf_model.get_params()
        self.assertLess(params["subsample"], 1.0)
        self.assertGreaterEqual(params["subsample_freq"], 1)
        self.assertLessEqual(params["num_leaves"], 8)
        self.assertTrue(params["force_col_wise"])
        self.assertFalse(params["force_row_wise"])

        # DART + quantile / huber / fair objectives
        dart_model = LightGBMNumeraiEstimator(boosting_type="dart", objective="quantile", alpha=0.5)._build_lgbm_model()
        self.assertEqual(dart_model.get_params()["boosting_type"], "dart")
        self.assertAlmostEqual(dart_model.get_params()["alpha"], 0.5)

    def test_lgbm_estimator_standard_and_reused_binned_dataset_paths(self) -> None:
        X_tr = self.train_df[self.input_cols]
        y_tr = self.train_df["target"]
        X_va = self.val_df[self.input_cols]

        with self.assertRaises(ValueError):
            LightGBMNumeraiEstimator().predict(X_va)

        for reuse in (False, True):
            with self.subTest(reuse_binned_dataset=reuse):
                est = LightGBMNumeraiEstimator(
                    extractor=NumeraiExtractions(top_k=6),
                    n_estimators=10,
                    num_leaves=7,
                    max_depth=3,
                    colsample_bytree=0.8,
                    min_child_samples=5,
                    n_jobs=1,
                    reuse_binned_dataset=reuse,
                    bias_correction="mean_residual",
                )
                pipe = Pipeline([("estimator", est)])
                pipe.fit(X_tr, y_tr)
                preds = pipe.predict(X_va)
                self.assertEqual(len(preds), len(X_va))
                self.assertTrue(np.all(np.isfinite(preds)))

                fitted_est = pipe.named_steps["estimator"]
                self.assertSetEqual(
                    set(fitted_est.feature_importance_df_.columns),
                    {"feature", "gain_importance", "split_importance", "train_corr"},
                )
                if reuse:
                    self.assertGreaterEqual(len(lgbm_utils._LGB_DATASET_CACHE), 1)

    def test_threaded_outer_cv_cache_safety_and_parity(self) -> None:
        """Threaded outer CV with `_LGB_DATASET_CACHE_LOCK` matches sequential fold scores cleanly."""
        X_tr = self.train_df[self.input_cols].reset_index(drop=True)
        y_tr = self.train_df["target"].astype(np.float32).reset_index(drop=True)
        eras = self.train_df["era"].astype(np.int32).reset_index(drop=True)
        cv_splits = build_era_cv_splits(eras, cv_strategy="purged_kfold", n_splits=3, target_horizon_eras=1, embargo_eras=0)
        scorer = make_candidate_scorer(score_version="v1_skepta")

        prev_max = lgbm_utils._LGB_DATASET_CACHE_MAX
        try:
            self.assertEqual(configure_lgb_dataset_cache(max_entries=2), 2)
            base_pipe = Pipeline([
                (
                    "estimator",
                    LightGBMNumeraiEstimator(
                        extractor=NumeraiExtractions(top_k=6),
                        n_estimators=12,
                        num_leaves=7,
                        max_depth=3,
                        colsample_bytree=0.8,
                        min_child_samples=5,
                        feature_pre_filter=False,
                        n_jobs=1,
                        reuse_binned_dataset=True,
                        random_state=42,
                        lgbm_verbosity=-1,
                    ),
                )
            ])

            clear_lgb_dataset_cache()
            clear_extraction_cache()
            reset_cv_metric_log()
            seq_res = cross_validate(
                clone(base_pipe),
                X_tr,
                y_tr,
                groups=eras,
                cv=cv_splits,
                scoring=scorer,
                n_jobs=1,
                error_score="raise",
            )

            clear_lgb_dataset_cache()
            clear_extraction_cache()
            reset_cv_metric_log()
            with joblib.parallel_config(backend="threading", n_jobs=2):
                thr_res = cross_validate(
                    clone(base_pipe),
                    X_tr,
                    y_tr,
                    groups=eras,
                    cv=cv_splits,
                    scoring=scorer,
                    n_jobs=2,
                    error_score="raise",
                )
            self.assertEqual(len(utils_mod._CV_FOLD_METRIC_LOG), len(cv_splits))
            np.testing.assert_allclose(thr_res["test_score"], seq_res["test_score"], atol=1e-12)
            self.assertLessEqual(len(lgbm_utils._LGB_DATASET_CACHE), 2)
        finally:
            configure_lgb_dataset_cache(max_entries=prev_max)
            clear_lgb_dataset_cache()
            clear_extraction_cache()
            reset_cv_metric_log()

    def test_lgbm_memory_estimator_cache_bypass_and_linear_tree_guard(self) -> None:
        """Verify memory byte scaling, linear_tree cache bypass, and safe fallback for ranking/multiclass."""
        base_bytes = lgbm_utils.estimate_lgbm_fit_bytes(10_000, 100)
        lin_bytes = lgbm_utils.estimate_lgbm_fit_bytes(10_000, 100, linear_tree=True)
        cached_bytes = lgbm_utils.estimate_lgbm_fit_bytes(10_000, 100, reuse_binned_dataset=True)
        two_fold_bytes = lgbm_utils.estimate_lgbm_fit_bytes(10_000, 100, concurrent_folds=2)
        self.assertGreater(lin_bytes, base_bytes)
        self.assertGreater(cached_bytes, base_bytes)
        self.assertEqual(two_fold_bytes, 2 * base_bytes)

        X_tr = self.train_df[self.input_cols].reset_index(drop=True)
        y_tr = self.train_df["target"].astype(np.float32).reset_index(drop=True)
        clear_lgb_dataset_cache()
        try:
            est_lin = LightGBMNumeraiEstimator(
                extractor=NumeraiExtractions(top_k=6),
                n_estimators=6,
                num_leaves=7,
                max_depth=3,
                min_child_samples=5,
                linear_tree=True,
                reuse_binned_dataset=True,
                n_jobs=1,
                random_state=42,
                lgbm_verbosity=-1,
            )
            est_lin.fit(X_tr, y_tr)
            self.assertEqual(len(lgbm_utils._LGB_DATASET_CACHE), 0)

            for obj in ("classification", "ranking"):
                est_nonreg = LightGBMNumeraiEstimator(
                    extractor=NumeraiExtractions(top_k=6),
                    objective=obj,
                    n_estimators=6,
                    num_leaves=7,
                    max_depth=3,
                    min_child_samples=5,
                    linear_tree=True,
                    n_jobs=1,
                    random_state=42,
                    lgbm_verbosity=-1,
                )
                est_nonreg.fit(X_tr, y_tr)
                preds = est_nonreg.predict(X_tr)
                self.assertEqual(preds.shape, (len(X_tr),))
                self.assertTrue(np.all(np.isfinite(preds)))
        finally:
            clear_lgb_dataset_cache()

    def test_resolve_cv_parallelism_and_variance_threshold_memory_safety(self) -> None:
        """Verify resolve_cv_parallelism scales down on large matrices/tight RAM and column-wise variance matches."""
        cv_small, inner_small = utils_mod.resolve_cv_parallelism(
            20_000, 100, avail_cpus=4, avail_memory_bytes=30 * (1024 ** 3), requested_n_jobs=-1, n_splits=5
        )
        self.assertEqual((cv_small, inner_small), (2, 2))

        cv_large, inner_large = utils_mod.resolve_cv_parallelism(
            965_000, 1040, avail_cpus=4, avail_memory_bytes=30 * (1024 ** 3), requested_n_jobs=-1, n_splits=5
        )
        self.assertEqual((cv_large, inner_large), (1, 4))

        cv_tight, inner_tight = utils_mod.resolve_cv_parallelism(
            50_000, 200, avail_cpus=4, avail_memory_bytes=1 * (1024 ** 3), requested_n_jobs=-1, n_splits=5
        )
        self.assertEqual((cv_tight, inner_tight), (1, 4))

        snap = utils_mod.log_memory_snapshot("unit-test", quiet=True)
        self.assertIn("rss_gb", snap)
        self.assertIn("avail_gb", snap)

        X_tr = self.train_df[self.input_cols].reset_index(drop=True)
        X_tr["feature_const_zero"] = np.int8(2)
        y_tr = self.train_df["target"].astype(np.float32).reset_index(drop=True)
        ext = NumeraiExtractions(variance_threshold=0.02, correlation_method=None)
        ext.fit(X_tr, y_tr)
        self.assertNotIn("feature_const_zero", ext.selected_feature_names_)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            ext_noop = NumeraiExtractions(year_horizon_filter=(99,), correlation_method=None)
            ext_noop.fit(X_tr, y_tr)
            self.assertTrue(any("year_horizon_filter" in str(w.message) for w in caught))



class TestMiniRocketNotebookUtils(unittest.TestCase):
    """Unit tests for minirocket.ipynb estimator & helpers in src/minirocket_utils.py."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.train_df, cls.feature_cols = make_synthetic_numerai_panel(
            n_eras=12, n_tickers=8, n_features=10, start_era=1, seed=505, signal_strength=0.7
        )
        cls.val_df, _ = make_synthetic_numerai_panel(
            n_eras=5, n_tickers=8, n_features=10, start_era=13, seed=606, signal_strength=0.7
        )
        cls.input_cols = ["era", "numerai_ticker"] + cls.feature_cols

    def test_compute_dilations_and_counts_invariants(self) -> None:
        dilations, counts = _compute_dilations_and_counts(seq_len=16, num_kernels=336, max_dilations_per_kernel=8)
        self.assertTrue(np.all(dilations >= 1))
        self.assertEqual(len(dilations), len(np.unique(dilations)))
        self.assertEqual(int(counts.sum()), 336 // 84)

    def test_numpy_minirocket_transformer_shapes_bounds_and_determinism(self) -> None:
        rng = np.random.default_rng(7)
        X_3d = rng.normal(0.0, 1.0, size=(24, 3, 12)).astype(np.float32)

        t1 = _NumpyMiniRocketTransformer(num_kernels=168, max_dilations_per_kernel=4, random_state=42).fit(X_3d)
        t2 = _NumpyMiniRocketTransformer(num_kernels=168, max_dilations_per_kernel=4, random_state=42).fit(X_3d)
        Z1 = t1.transform(X_3d)
        Z2 = t2.transform(X_3d)

        self.assertEqual(Z1.shape, (24, 168))
        self.assertTrue(np.all((Z1 >= 0.0) & (Z1 <= 1.0)))
        np.testing.assert_array_equal(Z1, Z2)

        with self.assertRaises(ValueError):
            _NumpyMiniRocketTransformer(num_kernels=84).fit(np.zeros((10, 5)))

    def test_minirocket_estimator_ticker_sequence_feature_profile_and_heads(self) -> None:
        X_tr = self.train_df[self.input_cols]
        y_tr = self.train_df["target"]
        X_va = self.val_df[self.input_cols]

        with self.assertRaises(ValueError):
            MiniRocketNumeraiEstimator().predict(X_va)

        for head in ("ridge_cv", "ridge", "sgd_elasticnet", "sgd_huber"):
            with self.subTest(head_type=head):
                est = MiniRocketNumeraiEstimator(
                    input_mode="ticker_sequence",
                    seq_len=9,
                    max_channels=4,
                    num_kernels=84,
                    max_dilations_per_kernel=2,
                    fit_sample_size=32,
                    backend="numpy",
                    head_type=head,
                    alpha=10.0,
                    batch_size=32,
                ).fit(X_tr, y_tr)
                preds = est.predict(X_va)
                self.assertEqual(len(preds), len(X_va))
                self.assertTrue(np.all(np.isfinite(preds)))
                self.assertEqual(est.active_input_mode_, "ticker_sequence")
                self.assertGreater(len(est.ticker_tail_buffer_), 0)
                self.assertIn("abs_coef", est.kernel_importance_df_.columns)
                self.assertIn("kernel_weight_sum", est.channel_importance_df_.columns)

        # feature_profile fallback when ticker column is absent (and n_cols < 9 padding)
        X_no_tk = self.train_df[["era"] + self.feature_cols[:4]]
        est_fp = MiniRocketNumeraiEstimator(
            input_mode="ticker_sequence",
            num_kernels=84,
            backend="numpy",
            head_type="ridge",
        ).fit(X_no_tk, y_tr)
        self.assertEqual(est_fp.active_input_mode_, "feature_profile")
        self.assertEqual(est_fp.seq_len_in_, 9)
        preds_fp = est_fp.predict(self.val_df[["era"] + self.feature_cols[:4]])
        self.assertEqual(len(preds_fp), len(self.val_df))

        # Invalid options raise ValueError
        with self.assertRaises(ValueError):
            MiniRocketNumeraiEstimator(input_mode="invalid").fit(X_tr, y_tr)
        with self.assertRaises(ValueError):
            MiniRocketNumeraiEstimator(backend="invalid").fit(X_tr, y_tr)
        with self.assertRaises(ValueError):
            MiniRocketNumeraiEstimator(head_type="invalid", num_kernels=84).fit(X_tr, y_tr)

    def test_minirocket_sequence_tensor_strictly_causal(self) -> None:
        """Perturbing future eras (> cutoff) must NOT alter sequence windows at eras <= cutoff."""
        est = MiniRocketNumeraiEstimator(seq_len=9, pad_mode="first")
        mat = self.train_df[self.feature_cols[:3]].to_numpy(dtype=np.float32)
        eras = self.train_df["era"].to_numpy(dtype=np.int32)
        tickers = self.train_df["numerai_ticker"].to_numpy()
        cutoff = 6

        tensor_orig = est._build_sequence_tensor(mat, eras, tickers, mode="ticker_sequence", is_fit=True)

        mat_pert = mat.copy()
        mat_pert[eras > cutoff] = 4.0 - mat_pert[eras > cutoff]
        tensor_pert = est._build_sequence_tensor(mat_pert, eras, tickers, mode="ticker_sequence", is_fit=True)

        np.testing.assert_array_equal(tensor_orig[eras <= cutoff], tensor_pert[eras <= cutoff])

    def test_minirocket_pipeline_clone_and_extractor_integration(self) -> None:
        pipe = Pipeline([
            (
                "estimator",
                MiniRocketNumeraiEstimator(
                    extractor=NumeraiExtractions(top_k=6),
                    num_kernels=84,
                    seq_len=9,
                    max_channels=4,
                    backend="numpy",
                    head_type="ridge",
                ),
            )
        ])
        cloned = clone(pipe)
        cloned.fit(self.train_df[self.input_cols], self.train_df["target"])
        preds = cloned.predict(self.val_df[self.input_cols])
        self.assertEqual(len(preds), len(self.val_df))
        self.assertTrue(np.all(np.isfinite(preds)))

    def test_numpy_minirocket_column_order_matches_feature_meta_and_no_unpadded_zero_bias(self) -> None:
        """Regression test: Z[:, j] must match feature_meta_[j] (kernel_id, dilation, bias, channels) strictly over valid positions."""
        rng = np.random.default_rng(123)
        X_arr = rng.normal(1.5, 1.0, size=(12, 3, 16)).astype(np.float32)
        tr = _NumpyMiniRocketTransformer(num_kernels=252, max_dilations_per_kernel=2, random_state=42).fit(X_arr)
        Z = tr.transform(X_arr)
        self.assertEqual(Z.shape, (12, len(tr.feature_meta_)))

        # Independently recompute PPV for every feature directly from feature_meta_ and dilation_specs_
        spec_by_dilation = {int(s["dilation"]): s for s in tr.dilation_specs_}
        for j, meta in enumerate(tr.feature_meta_):
            dil = int(meta["dilation"])
            k_id = int(meta["kernel_id"])
            bias = float(meta["bias"])
            spec = spec_by_dilation[dil]
            conv, valid_lengths = tr._convolve_batch_for_dilation(
                X_arr,
                dilation=dil,
                channel_combos=spec["channel_combos"],
                kernel_indices=spec["kernel_indices"],
                padding_flags=spec["padding_flags"],
            )
            v_len = int(valid_lengths[k_id])
            expected_ppv = (conv[:, k_id, :v_len] > bias).mean(axis=1, dtype=np.float32)
            np.testing.assert_allclose(Z[:, j], expected_ppv, atol=1e-6)

    def test_minirocket_stride4_train_to_dense_val_era_alignment(self) -> None:
        """Regression test: training on stride=4 eras and predicting on step=1 dense validation eras aligns physical lookback."""
        # Build single-ticker deterministic ramp where feature value == era number
        tr_eras = np.arange(4, 52, 4, dtype=np.int32)  # 12 strided eras: 4, 8, ..., 48
        va_eras = np.arange(49, 61, 1, dtype=np.int32)  # 12 dense eras: 49..60
        tr_mat = tr_eras[:, None].astype(np.float32)
        va_mat = va_eras[:, None].astype(np.float32)
        tr_tk = np.array(["T0"] * len(tr_eras), dtype=object)
        va_tk = np.array(["T0"] * len(va_eras), dtype=object)

        est = MiniRocketNumeraiEstimator(seq_len=9, pad_mode="first")
        _ = est._build_sequence_tensor(tr_mat, tr_eras, tr_tk, mode="ticker_sequence", is_fit=True)
        self.assertEqual(est.train_era_step_, 4)

        val_tensor = est._build_sequence_tensor(va_mat, va_eras, va_tk, mode="ticker_sequence", is_fit=False)
        # For query era 60 (last row), lookback with train_era_step_=4 must sample eras [28, 32, 36, 40, 44, 48, 52, 56, 60]!
        expected_era60 = np.array([28, 32, 36, 40, 44, 48, 52, 56, 60], dtype=np.float32)
        np.testing.assert_allclose(val_tensor[-1, 0, :], expected_era60, atol=1e-6)

        # Strict causality on dense validation: perturbing era 60 must not alter era 56's sequence
        va_mat_pert = va_mat.copy()
        va_mat_pert[-1, 0] = 999.0
        val_tensor_pert = est._build_sequence_tensor(va_mat_pert, va_eras, va_tk, mode="ticker_sequence", is_fit=False)
        np.testing.assert_array_equal(val_tensor[:-1], val_tensor_pert[:-1])


class TestDeepLearningNotebookUtils(unittest.TestCase):
    """Unit tests for dl.ipynb estimators & helpers in src/dl_utils.py."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.train_df, cls.feature_cols = make_synthetic_numerai_panel(
            n_eras=10, n_tickers=10, n_features=8, start_era=1, seed=707, signal_strength=0.7
        )
        cls.val_df, _ = make_synthetic_numerai_panel(
            n_eras=4, n_tickers=10, n_features=8, start_era=11, seed=808, signal_strength=0.7
        )
        cls.input_cols = ["era", "numerai_ticker"] + cls.feature_cols

    def test_dl_estimators_clone_fit_predict_and_interpretability(self) -> None:
        if not TORCH_AVAILABLE:
            self.skipTest("PyTorch is not installed in this environment.")
        X_tr = self.train_df[self.input_cols]
        y_tr = self.train_df["target"]
        X_va = self.val_df[self.input_cols]
        feature_groups = {
            "group_a": tuple(self.feature_cols[:4]),
            "group_b": tuple(self.feature_cols[4:]),
        }

        specs = [
            ("MLP", MLPNumeraiEstimator(
                extractor=NumeraiExtractions(top_k=6),
                hidden_sizes=(16, 8),
                n_epochs=2,
                batch_size=32,
                val_fraction=0.15,
                prefer_gpu=False,
                bias_correction="mean_residual",
                prediction_transform="era_rank",
                random_state=42,
            )),
            ("RealMLP", RealMLPNumeraiEstimator(
                extractor=NumeraiExtractions(top_k=6),
                hidden_size=16,
                n_layers=2,
                n_epochs=2,
                batch_size=32,
                val_fraction=0.15,
                prefer_gpu=False,
                random_state=42,
            )),
            ("TabM", TabMNumeraiEstimator(
                extractor=NumeraiExtractions(top_k=6),
                hidden_size=16,
                n_layers=1,
                n_ensemble=4,
                n_epochs=2,
                batch_size=32,
                val_fraction=0.15,
                prefer_gpu=False,
                random_state=42,
            )),
            ("ResNet", ResNetNumeraiEstimator(
                extractor=NumeraiExtractions(top_k=6),
                hidden_size=16,
                n_layers=2,
                n_epochs=2,
                batch_size=32,
                val_fraction=0.15,
                prefer_gpu=False,
                random_state=42,
            )),
        ]

        for tag, est in specs:
            with self.subTest(dl_model=tag):
                with self.assertRaises(ValueError):
                    clone(est).predict(X_va)

                pipe = Pipeline([("estimator", clone(est))])
                pipe.fit(X_tr, y_tr)
                preds = pipe.predict(X_va)
                self.assertEqual(len(preds), len(X_va))
                self.assertTrue(np.all(np.isfinite(preds)))

                fitted = pipe.named_steps["estimator"]
                self.assertEqual(len(fitted.feature_importances_), len(fitted.selected_feature_names_))
                self.assertSetEqual(
                    set(fitted.feature_importance_df_.columns),
                    {"feature", "gain_importance", "split_importance", "train_corr"},
                )
                self.assertGreaterEqual(fitted.n_epochs_run_, 1)

                interp = extract_dl_interpretability(
                    {f"{tag} DL": pipe},
                    model_name=f"{tag} DL",
                    top_n=5,
                    feature_groups=feature_groups,
                )
                self.assertEqual(interp["model_name"], f"{tag} DL")
                self.assertGreater(interp["n_parameters"], 0)
                self.assertEqual(len(interp["top_importance_df"]), min(5, len(fitted.selected_feature_names_)))

    def test_dl_batch_norm_trailing_single_sample_and_builders(self) -> None:
        if not TORCH_AVAILABLE:
            self.skipTest("PyTorch is not installed in this environment.")
        # 65 rows with val_fraction=0.0 and batch_size=32 leaves a 1-row final batch; BatchNorm1d must not crash.
        X_65 = self.train_df[self.input_cols].head(65).reset_index(drop=True)
        y_65 = self.train_df["target"].head(65).reset_index(drop=True)
        est = RealMLPNumeraiEstimator(
            hidden_size=8,
            n_layers=1,
            use_batch_norm=True,
            n_epochs=2,
            batch_size=32,
            val_fraction=0.0,
            prefer_gpu=False,
            random_state=42,
        )
        est.fit(X_65, y_65)
        preds = est.predict(X_65)
        self.assertEqual(len(preds), 65)
        self.assertTrue(np.all(np.isfinite(preds)))

        # Pipeline builder & per-model Grid/Bayesian cells in dl.ipynb
        ext = NumeraiExtractions(top_k=4)
        pipes = build_dl_pipelines(["MLP", "RealMLP", "TabM", "ResNet"], ext)
        self.assertEqual(list(pipes.keys()), ["MLP", "RealMLP", "TabM", "ResNet"])
        for p in pipes.values():
            self.assertIsInstance(clone(p), Pipeline)

        with self.assertRaises(ValueError):
            build_dl_pipelines(["UnknownDL"], ext)

        # Verify dl.ipynb defines separate per-model Grid and Bayesian param cells and validates them cleanly
        nb = json.loads((NOTEBOOKS_DIR / "dl.ipynb").read_text(encoding="utf-8"))
        md_headings = [
            line.strip()
            for cell in nb["cells"]
            if cell["cell_type"] == "markdown"
            for line in "".join(cell["source"]).splitlines()
            if line.strip().startswith("#")
        ]
        for expected_heading in (
            "#### MLP (Grid)",
            "#### RealMLP (Grid)",
            "#### TabM (Grid)",
            "#### ResNet (Grid)",
            "#### MLP (Bayesian)",
            "#### RealMLP (Bayesian)",
            "#### TabM (Bayesian)",
            "#### ResNet (Bayesian)",
            "#### Active Search Routing & Parameter Validation",
        ):
            self.assertIn(expected_heading, md_headings)


        params_start = next(
            i for i, c in enumerate(nb["cells"])
            if c["cell_type"] == "markdown" and "".join(c["source"]).strip() == "# Params"
        )
        train_start = next(
            i for i, c in enumerate(nb["cells"])
            if c["cell_type"] == "markdown" and "".join(c["source"]).strip() == "# Train"
        )
        ns = {
            "ERA_COL": "era",
            "TICKER_COL": "numerai_ticker",
            "TARGET_COL": "target",
            "walk_forward_window": "expanding",
            "target_horizon_eras": 4,
            "recency_decay": 0.005,
            "verbose": 0,
            "random_state": 42,
            "n_jobs": 1,
            "SKOPT_AVAILABLE": True,
            "Categorical": Categorical,
            "Integer": Integer,
            "Real": Real,
            "prepare_bayesian_space": prepare_bayesian_space,
            "dl_pipelines": pipes,
            "search_mode": "bayes",
            "experiment_type": "hyperparam_search",
            "DL_MODELS": ["MLP", "RealMLP", "TabM", "ResNet"],
        }
        for c_idx in range(params_start, train_start):
            cell = nb["cells"][c_idx]
            if cell["cell_type"] == "code":
                exec(compile("".join(cell["source"]), f"dl_unity:cell_{c_idx}", "exec"), ns)

        self.assertEqual(set(ns["GRID_PARAM_SPACES"].keys()), {"MLP", "RealMLP", "TabM", "ResNet"})
        self.assertEqual(set(ns["BAYESIAN_PARAM_SPACES"].keys()), {"MLP", "RealMLP", "TabM", "ResNet"})
        self.assertIs(ns["dl_param_spaces"], ns["BAYESIAN_PARAM_SPACES"])
        nb_full_src = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
        self.assertNotIn("prepare_tuned_pipeline(dl_pipelines[_tag], tuned_params)", nb_full_src)
        self.assertIn("prepare_tuned_pipeline(dl_pipelines[_tag], best_params)", nb_full_src)


        for tag, pipe in pipes.items():
            bspace = ns["BAYESIAN_PARAM_SPACES"][tag]
            self.assertGreaterEqual(min(bspace["estimator__n_epochs"].categories), 25)
            self.assertGreaterEqual(min(bspace["estimator__early_stopping_patience"].categories), 0)
            self.assertIn("estimator__dropout", bspace)
            self.assertIn("estimator__weight_decay", bspace)
            self.assertIn("estimator__grad_clip", bspace)
            self.assertIn("estimator__use_amp", bspace)
            self.assertIn("estimator__use_compile", bspace)
            self.assertIn("estimator__extractor__sparse_selector", bspace)
            cond_spaces = build_conditional_bayesian_spaces(
                drop_constant_dims(bspace, pipe),
                total_n_iter=10,
            )
            self.assertGreaterEqual(len(cond_spaces), 1)


class TestPhase1ModelAndNotebookRegressions(unittest.TestCase):
    """Phase 1 regression tests: cache fingerprinting, BinSnapping symmetry, LagReversal weights, and notebook AST hygiene."""

    def test_extraction_cache_key_distinguishes_feature_values(self) -> None:
        df1, feat_cols = make_synthetic_numerai_panel(n_eras=6, n_tickers=8, n_features=4, seed=1)
        df2 = df1.copy()
        df2[feat_cols[0]] = (4 - df2[feat_cols[0]]).astype(np.int8)
        ext = NumeraiExtractions(top_k=3)
        k1 = _build_extraction_cache_key(ext, df1, df1["era"].to_numpy(), df1["target"].to_numpy())
        k2 = _build_extraction_cache_key(ext, df2, df2["era"].to_numpy(), df2["target"].to_numpy())
        self.assertNotEqual(k1, k2)

    def test_bin_snapping_n_bins_3_rescales_symmetrically(self) -> None:
        # Bins 0..4 with target increasing linearly in feature -> n_bins=3 must separate 2 from 4 symmetrically!
        f0 = np.tile(np.array([0, 1, 2, 3, 4], dtype=np.int8), 20)
        y = f0.astype(np.float32) / 4.0
        df = pd.DataFrame({"era": np.repeat(np.arange(1, 11), 10), "f0": f0})
        est = BestBinLookup(n_bins=3, top_k=1, correlation_method="pandas_mean", smoothing=0.0).fit(df, y)
        preds = est.predict(pd.DataFrame({"era": [11, 11, 11], "f0": [0, 2, 4]}))
        # Bin 0 < Bin 1 < Bin 2 strictly (previously 2, 3, 4 all clipped into bin 2!)
        self.assertLess(float(preds[0]), float(preds[1]))
        self.assertLess(float(preds[1]), float(preds[2]))

    def test_lag_reversal_honors_sample_weights_and_uniqueness_decay(self) -> None:
        df, feat_cols = make_synthetic_numerai_panel(n_eras=10, n_tickers=12, n_features=5, seed=19)
        X = df[["era"] + feat_cols]
        y = df["target"]
        w_unweighted = BaseNumeraiEstimator(era_weighting="uniqueness_decay", target_horizon_eras=4)._compute_era_weights(
            df["era"].to_numpy(), None, len(df)
        )
        self.assertIsNotNone(w_unweighted)
        self.assertAlmostEqual(float(np.mean(w_unweighted)), 1.0, places=5)

        est_plain = AutoCorrFlip(lag=1, top_k=5, era_weighting=None).fit(X, y)
        est_decay = AutoCorrFlip(lag=1, top_k=5, era_weighting="uniqueness_decay", recency_decay=0.5).fit(X, y)
        self.assertFalse(np.allclose(est_plain.feature_means_, est_decay.feature_means_))

    def test_all_unity_notebooks_have_zero_undefined_names(self) -> None:
        """AST static check across all Unity notebooks to prevent NameErrors (e.g. missing Cell 1 imports)."""
        setup_globals = set(build_experiment_setup(baseline_mode="all").keys())
        builtin_names = set(dir(builtins)) | {"__name__", "__file__", "display", "get_ipython"}

        for nb_name in UNITY_NOTEBOOKS:
            with self.subTest(notebook=nb_name):
                nb = json.loads((NOTEBOOKS_DIR / nb_name).read_text(encoding="utf-8"))
                defined = set(builtin_names) | setup_globals
                undefined_refs = []

                for cell_idx, cell in enumerate(nb.get("cells", [])):
                    if cell.get("cell_type") != "code":
                        continue
                    src = "".join(cell.get("source", []))
                    if not src.strip():
                        continue
                    tree = ast.parse(src, filename=f"{nb_name}:cell_{cell_idx}")

                    # Walk top-level statements in order so `del x` removes `x` from `defined`
                    # and use-after-del NameErrors are caught across and within cells.
                    for stmt in tree.body:
                        stmt_bound = set()
                        for node in ast.walk(stmt):
                            if isinstance(node, (ast.Import, ast.ImportFrom)):
                                for alias in node.names:
                                    stmt_bound.add((alias.asname or alias.name).split(".")[0])
                            elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                                stmt_bound.add(node.id)
                            elif isinstance(node, ast.ExceptHandler) and node.name:
                                stmt_bound.add(node.name)
                            elif isinstance(node, ast.arg):
                                stmt_bound.add(node.arg)
                            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                                stmt_bound.add(node.name)

                        scope = defined | stmt_bound
                        for node in ast.walk(stmt):
                            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                                if node.id not in scope:
                                    undefined_refs.append((cell_idx, node.id))

                        defined |= stmt_bound
                        for node in ast.walk(stmt):
                            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Del):
                                defined.discard(node.id)
                            elif (
                                isinstance(node, ast.Call)
                                and isinstance(node.func, ast.Attribute)
                                and node.func.attr == "pop"
                                and isinstance(node.func.value, ast.Call)
                                and isinstance(node.func.value.func, ast.Name)
                                and node.func.value.func.id == "globals"
                                and node.args
                                and isinstance(node.args[0], ast.Constant)
                                and isinstance(node.args[0].value, str)
                            ):
                                defined.discard(node.args[0].value)

                self.assertEqual(
                    undefined_refs,
                    [],
                    f"Undefined names detected in {nb_name}: {undefined_refs}",
                )

    def test_baseline_mode_canonical_names_and_list_or_csv_selection(self) -> None:

        self.assertEqual(normalize_baseline_mode("best_bin_lookup"), ("best_bin_lookup",))
        self.assertEqual(normalize_baseline_mode("autocorr_flip"), ("autocorr_flip",))
        self.assertEqual(normalize_baseline_mode("local_ticker_target"), ("local_ticker_target",))
        self.assertEqual(normalize_baseline_mode("global_ticker_target"), ("global_ticker_target",))
        self.assertEqual(normalize_baseline_mode("single_best_feature"), ("single_best_feature",))
        self.assertEqual(normalize_baseline_mode("ridge"), ("ridge",))
        self.assertEqual(normalize_baseline_mode("random_shuffle"), ("random_shuffle",))
        self.assertEqual(
            normalize_baseline_mode("best_bin_lookup, autocorr_flip"),
            ("best_bin_lookup", "autocorr_flip"),
        )
        self.assertEqual(
            normalize_baseline_mode(["local_ticker_target", "best_bin_lookup", "local_ticker_target"]),
            ("local_ticker_target", "best_bin_lookup"),
        )
        self.assertEqual(normalize_baseline_mode("all"), CANONICAL_BASELINES)
        with self.assertRaises(ValueError):
            normalize_baseline_mode("both")

        cfg_list = build_experiment_setup(baseline_mode=["autocorr_flip", "local_ticker_target"])
        self.assertEqual(cfg_list["selected_baselines"], ["autocorr_flip", "local_ticker_target"])
        cfg_csv = build_experiment_setup(baseline_mode="best_bin_lookup, ridge")
        self.assertEqual(cfg_csv["selected_baselines"], ["best_bin_lookup", "ridge"])
        with self.assertRaises(ValueError):
            normalize_baseline_mode([])
        with self.assertRaises(ValueError):
            normalize_baseline_mode("best_bin_lookup, unknown_model")

    def test_memory_guard_explicit_toggle_and_fail_safe(self) -> None:

        try:
            # Explicit boolean toggle OFF bypasses even absurdly large estimates
            cfg_off = build_experiment_setup(memory_guard_enabled=False, memory_guard_min_free_gb=3.0)
            self.assertFalse(cfg_off["memory_guard_enabled"])
            self.assertTrue(check_memory_budget(10 * (1024 ** 4), context="test_disabled"))

            # Explicit boolean toggle ON raises MemoryError so BayesSearchCV/GridSearchCV assigns error_score=-1.0
            cfg_on = build_experiment_setup(memory_guard_enabled=True, memory_guard_min_free_gb=3.0)
            self.assertTrue(cfg_on["memory_guard_enabled"])
            with self.assertRaises(MemoryError):
                check_memory_budget(10 * (1024 ** 4), context="test_oom_candidate")
        finally:
            configure_memory_guard(enabled=True, min_free_gb=3.0)

    def test_lag_reversal_and_bin_snapping_batched_predict_exact_and_cache_teardown(self) -> None:

        df, feat_cols = make_synthetic_numerai_panel(n_eras=10, n_tickers=12, n_features=6, seed=7)
        X = df[["era", "numerai_ticker"] + feat_cols].copy()
        y = df["target"].copy()

        # Verify AutoCorrFlip batched predict matches exact (X - mu) @ w including NaNs
        est = AutoCorrFlip(lag=1, top_k=None, center_features=True).fit(X, y)
        X_val = X.copy()
        X_val[feat_cols[0]] = X_val[feat_cols[0]].astype(np.float32)
        X_val.loc[X_val.index[0], feat_cols[0]] = np.nan
        preds = est.predict(X_val)
        raw_mat = X_val[list(est.feature_names_in_)].to_numpy(dtype=np.float64)
        clean_mat = np.where(np.isfinite(raw_mat), raw_mat, est.feature_means_)
        expected = (clean_mat - est.feature_means_) @ est.weights_
        np.testing.assert_allclose(preds, expected, atol=1e-6)

        # Verify walk_forward_predict suspends _EXTRACTION_CACHE so it does not pollute cache
        configure_extraction_cache(enabled=True, max_entries=2)
        clear_extraction_cache()
        tr_mask = df["era"] <= 6
        va_mask = df["era"] > 6
        wf_est = BestBinLookup(extractor=NumeraiExtractions(top_k=4), top_k=4)
        _ = walk_forward_predict(
            wf_est,
            X.loc[tr_mask], y.loc[tr_mask], df.loc[tr_mask, "era"],
            X.loc[va_mask], y.loc[va_mask], df.loc[va_mask, "era"],
            step_eras=2, target_horizon_eras=1, era_stride=1,
        )
        self.assertEqual(len(_EXTRACTION_CACHE), 0)

        # Verify candidate_score clears _wf_train_X_ on the scored estimator
        cv_est = BestBinLookup(top_k=4, walk_forward_step_eras=2, target_horizon_eras=1).fit(X.loc[tr_mask], y.loc[tr_mask])
        self.assertIsNotNone(cv_est._wf_train_X_)
        _ = candidate_score(cv_est, X.loc[va_mask], y.loc[va_mask])
        self.assertIsNone(cv_est._wf_train_X_)

    def test_new_baselines_cv_sliding_and_v2_diagnostics_10_points(self) -> None:

        # Minimal 10-point synthetic dataset across 5 eras (2 tickers per era)
        rng = np.random.default_rng(7)
        eras = np.repeat(np.arange(1, 6, dtype=np.int32), 2)
        f_sig = np.linspace(0.0, 1.0, 10, dtype=np.float32)
        f_noise = rng.uniform(0.0, 1.0, size=10).astype(np.float32)
        X = pd.DataFrame({
            "era": eras,
            "numerai_ticker": ["A", "B"] * 5,
            "feature_sig": f_sig,
            "feature_noise": f_noise,
        })
        y = pd.Series(f_sig, dtype=np.float32)

        # 1) Sliding-window timeseries CV & strict allow_unpurged_fallback=False
        sliding_splits = build_era_cv_splits(
            eras, cv_strategy="timeseries", n_splits=2, target_horizon_eras=1, window_mode="sliding", sliding_eras=2
        )
        self.assertGreaterEqual(len(sliding_splits), 1)
        with self.assertRaises(ValueError):
            build_era_cv_splits(
                eras, cv_strategy="purged_kfold", n_splits=2, target_horizon_eras=20, allow_unpurged_fallback=False
            )

        # 2) Renamed aliases + new baselines on 10 points
        for est in (
            BestBinLookup(top_k=2, n_bins=2),
            AutoCorrFlip(lag=1, top_k=2),
            LocalTickerTarget(persistence_mode="last", persistence_lag=1),
            GlobalTickerTarget(),
            SingleBestFeature(),
            RidgeBaseline(alpha=1.0),
        ):
            est.fit(X, y)
            preds = est.predict(X)
            self.assertEqual(len(preds), 10)
            self.assertTrue(np.all(np.isfinite(preds)))

        # 3) Distinct colors/styles for >6 overlaid models + v2 metrics on 10 points
        names = [f"Model_{i}" for i in range(10)]
        colors = get_distinct_model_colors(names, winner_name="Model_0")
        styles = get_distinct_model_styles(names, winner_name="Model_0")
        self.assertEqual(colors["Model_0"], "#1d4ed8")
        self.assertEqual(len(set(colors.values())), 10)
        self.assertEqual(styles["Model_0"], "-")

        pb = compute_pinball_loss(y.to_numpy(), f_sig * 0.9)
        self.assertIn("pinball_q10", pb)
        self.assertIn("pinball_q90", pb)

        era_s = pd.Series(np.linspace(0.01, 0.10, 10), index=np.arange(1, 11))
        base_s = pd.Series(np.zeros(10), index=np.arange(1, 11))
        dm_df = compute_diebold_mariano_against_baseline({"cand": era_s, "base": base_s}, "base")
        self.assertEqual(len(dm_df), 1)
        self.assertGreater(float(dm_df["dm_stat"].to_numpy()[0]), 0.0)

        lb = compute_residual_acf_ljungbox(era_s, max_lag=2)
        self.assertEqual(lb["n_eras"], 10)
        self.assertTrue(np.isfinite(lb["ljungbox_pvalue"]))

    def test_baseline_target_search_routing_with_bayes_mode_produces_valid_grid(self) -> None:

        nb = json.loads((NOTEBOOKS_DIR / "baseline.ipynb").read_text(encoding="utf-8"))
        routing_src = next(
            "".join(c["source"])
            for c in nb["cells"]
            if c["cell_type"] == "code" and "Active search_mode=" in "".join(c["source"])
        )
        dummy_pipe = Pipeline([("estimator", LocalTickerTarget())])
        grid_space = {"estimator__persistence_lag": [12], "estimator__persistence_mode": ["expanding_mean"]}
        bayes_space = {"estimator__persistence_lag": Categorical([12, 24]), "estimator__persistence_mode": Categorical(["expanding_mean"])}
        ns = {
            "experiment_type": "target_search",
            "search_mode": "bayes",
            "baseline_mode": "local_ticker_target",
            "SKOPT_AVAILABLE": True,
            "bin_snapping_pipeline": dummy_pipe,
            "lag_reversal_pipeline": dummy_pipe,
            "persistence_pipeline": dummy_pipe,
            "random_shuffle_pipeline": dummy_pipe,
            "single_best_feature_pipeline": dummy_pipe,
            "ridge_pipeline": dummy_pipe,
            "kalman_filter_pipeline": dummy_pipe,
            "global_ticker_target_pipeline": dummy_pipe,
            "GRID_PARAM_SPACE_BIN_SNAPPING": grid_space,
            "GRID_PARAM_SPACE_LAG_REVERSAL": grid_space,
            "GRID_PARAM_SPACE_PERSISTENCE": grid_space,
            "GRID_PARAM_SPACE_RANDOM_SHUFFLE": grid_space,
            "GRID_SINGLE_BEST_FEATURE_PARAM_SPACE": grid_space,
            "GRID_RIDGE_PARAM_SPACE": grid_space,
            "GRID_KALMAN_FILTER_PARAM_SPACE": grid_space,
            "GRID_GLOBAL_TICKER_TARGET_PARAM_SPACE": grid_space,
            "GRID_EXTRACTOR_PARAM_SPACE": {},
            "BAYESIAN_PARAM_SPACE_BIN_SNAPPING": bayes_space,
            "BAYESIAN_PARAM_SPACE_LAG_REVERSAL": bayes_space,
            "BAYESIAN_PARAM_SPACE_PERSISTENCE": bayes_space,
            "BAYESIAN_PARAM_SPACE_RANDOM_SHUFFLE": bayes_space,
            "BAYESIAN_SINGLE_BEST_FEATURE_PARAM_SPACE": bayes_space,
            "BAYESIAN_RIDGE_PARAM_SPACE": bayes_space,
            "BAYESIAN_KALMAN_FILTER_PARAM_SPACE": bayes_space,
            "BAYESIAN_GLOBAL_TICKER_TARGET_PARAM_SPACE": bayes_space,
            "BAYESIAN_EXTRACTOR_PARAM_SPACE": {},
            "Categorical": Categorical,
        }
        exec(compile(routing_src, "baseline_unity:routing", "exec"), ns)
        deduped = deduplicate_param_grid(ns["persistence_param_space"], base_params=dummy_pipe.get_params(deep=True))
        self.assertGreaterEqual(len(deduped), 1)

    def test_lightgbm_target_search_cell_executes_end_to_end(self) -> None:
        """Execute lightgbm.ipynb Cell 39 under experiment_type='target_search' on synthetic multi-target data."""

        # Ensure none of the 3 Unity notebooks pass the invalid min_val_era= kwarg to purge_train_before_validation
        for nb_name in UNITY_NOTEBOOKS:
            nb_obj = json.loads((NOTEBOOKS_DIR / nb_name).read_text(encoding="utf-8"))
            for cell in nb_obj.get("cells", []):
                if cell.get("cell_type") != "code":
                    continue
                tree = ast.parse("".join(cell.get("source", [])))
                for node in ast.walk(tree):
                    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "purge_train_before_validation":
                        kw_names = [kw.arg for kw in node.keywords]
                        self.assertNotIn("min_val_era", kw_names, f"{nb_name} passes invalid min_val_era= kwarg")

        tr_df, feat_cols = make_synthetic_numerai_panel(n_eras=16, n_tickers=20, n_features=6, seed=11)
        va_df, _ = make_synthetic_numerai_panel(n_eras=6, n_tickers=20, n_features=6, seed=29)
        va_df["era"] = (va_df["era"] + 30).astype(np.int32)
        tr_df["target_raw_return_20"] = tr_df["target"].astype(np.float32)
        tr_df.loc[tr_df["era"] == 1, "target_raw_return_20"] = np.nan  # exercise NaN row dropping
        va_df["target_raw_return_20"] = va_df["target"].astype(np.float32)

        input_cols = ["era", "numerai_ticker"] + feat_cols
        mock_loader = partial(_synthetic_unity_cached_loader, tr_df=tr_df, va_df=va_df, feat_cols=feat_cols)
        mock_val_subset = partial(_synthetic_unity_val_subset_loader, va_df=va_df)

        nb = json.loads((NOTEBOOKS_DIR / "lightgbm.ipynb").read_text(encoding="utf-8"))
        cell_39_src = next(
            "".join(c["source"])
            for c in nb["cells"]
            if c.get("cell_type") == "code" and "target_search_results_df = None" in "".join(c.get("source", []))
        )
        lgbm_pipe = Pipeline([
            ("estimator", LightGBMNumeraiEstimator(n_estimators=8, min_child_samples=5, n_jobs=1, lgbm_verbosity=-1))
        ])

        with tempfile.TemporaryDirectory() as tmp_dir:
            ns = {
                "gc": gc,
                "os": os,
                "np": np,
                "pd": pd,
                "time": time,
                "functools": __import__("functools"),
                "clone": clone,
                "GridSearchCV": GridSearchCV,
                "BayesSearchCV": None,
                "SKOPT_AVAILABLE": False,
                "parallel_backend": parallel_backend,
                "use_async_bayes_cv": False,
                "configure_lgb_dataset_cache": configure_lgb_dataset_cache,
                "limit_inner_parallelism": utils.limit_inner_parallelism,
                "run_async_bayes_cv": utils.run_async_bayes_cv,
                "ERA_COL": "era",
                "TICKER_COL": "numerai_ticker",
                "TARGET_COL": "target",
                "experiment_type": "target_search",
                "search_mode": "bayes",
                "score_version": "v1_skepta",
                "eval_mode": "static",
                "feature_set": "small",
                "era_stride": 1,
                "target_horizon_eras": 2,
                "embargo_eras": 1,
                "walk_forward_step_eras": 3,
                "walk_forward_window": "expanding",
                "cv_strategy": "purged_kfold",
                "n_splits": 3,
                "cv_split": 0.8,
                "downsample_mode": None,
                "downsample_frac": 1.0,
                "val_downsample_mode": None,
                "val_downsample_frac": 1.0,
                "random_state": 42,
                "ticker_timeseries_features": False,
                "ticker_rolling_windows": (4,),
                "ticker_lag_steps": (1,),
                "workspace_root": tmp_dir,
                "data_version": "v6.0",
                "data_folder": tmp_dir,
                "kaggle_dataset": None,
                "lgbm_n_jobs": 1,
                "verbose": 0,
                "error_score": "raise",
                "n_iter": 2,
                "save_results": True,
                "results_dir": Path(tmp_dir),
                "timestamp": "20260101_000000",
                "experiment_name": "test_lgbm_ts",
                "extraction_cache_enabled": False,
                "extraction_cache_max_entries": 1,
                "feature_columns": feat_cols,
                "input_columns": input_cols,
                "feature_metadata": {"val_min_era": int(va_df["era"].min()), "val_eras": sorted(va_df["era"].unique().tolist())},
                "X_train": tr_df[input_cols].reset_index(drop=True),
                "y_train": tr_df["target"].astype(np.float32).reset_index(drop=True),
                "train_eras": tr_df["era"].astype(np.int32).reset_index(drop=True),
                "lgbm_pipeline": lgbm_pipe,
                "lgbm_param_space": {"estimator__n_estimators": [8]},
                "GRID_PARAM_SPACE_LGBM": {"estimator__n_estimators": [8], "estimator__min_child_samples": [5]},
                "TARGET_SEARCH_GRID": ["target", "target_raw_return_20"],
                "cv_object": build_era_cv_splits(tr_df["era"], cv_strategy="purged_kfold", n_splits=3, target_horizon_eras=2, embargo_eras=1),
                "build_experiment_setup": build_experiment_setup,
                "build_era_cv_splits": build_era_cv_splits,
                "build_quick_results_df": build_quick_results_df,
                "clear_extraction_cache": clear_extraction_cache,
                "clear_lgb_dataset_cache": clear_lgb_dataset_cache,
                "compute_deflated_sharpe_ratio": compute_deflated_sharpe_ratio,
                "compute_pbo_cscv": compute_pbo_cscv,
                "compute_per_era_numerai_corr": compute_per_era_numerai_corr,
                "configure_extraction_cache": configure_extraction_cache,
                "deduplicate_param_grid": deduplicate_param_grid,
                "evaluate_numerai_predictions": evaluate_numerai_predictions,
                "extract_lgbm_interpretability": extract_lgbm_interpretability,
                "iter_prefetched_chunks": iter_prefetched_chunks,
                "load_unity_numerai_data_cached": mock_loader,
                "load_unity_validation_subset": mock_val_subset,
                "make_candidate_scorer": make_candidate_scorer,
                "prepare_tuned_pipeline": prepare_tuned_pipeline,
                "purge_train_before_validation": purge_train_before_validation,
                "reset_cv_metric_log": reset_cv_metric_log,
                "simulate_variant_pnl": simulate_variant_pnl,
                "aggregate_chunked_fnc_series": aggregate_chunked_fnc_series,
                "STAKING_BASIS_SCORE_ONLY": STAKING_BASIS_SCORE_ONLY,
            }
            exec(compile(cell_39_src, "lightgbm_unity:cell_39", "exec"), ns)

            ts_df = ns["target_search_results_df"]
            self.assertIsNotNone(ts_df)
            self.assertEqual(len(ts_df), 2)
            self.assertEqual(set(ts_df["target_col"]), {"target", "target_raw_return_20"})
            self.assertTrue(np.all(np.isfinite(ts_df["val_corr_on_target"])))
            self.assertTrue(np.all(np.isfinite(ts_df["val_sharpe_on_target"])))
            self.assertEqual(set(ns["target_search_val_preds"].keys()), {"target", "target_raw_return_20"})
            self.assertIn("LightGBM Regressor [Default]", ns["model_results"])
            self.assertIn("LightGBM Regressor [Tuned]", ns["model_results"])
            self.assertTrue((Path(tmp_dir) / "20260101_000000_test_lgbm_ts_target_search.csv").is_file())

    def test_all_unity_notebooks_enforce_single_source_of_truth_and_ordering_guards(self) -> None:
        """Guard against premature prediction stripping, stale hardcoded labels, missing bounds, and pre-enrichment exports."""
        for nb_name in UNITY_NOTEBOOKS:
            nb = json.loads((NOTEBOOKS_DIR / nb_name).read_text(encoding="utf-8"))
            code_cells = [
                (idx, "".join(c.get("source", [])))
                for idx, c in enumerate(nb["cells"])
                if c.get("cell_type") == "code"
            ]
            full_text = "\n".join(src for _, src in code_cells)

            # 1. Zero stale hardcoded '0.5x BMC' strings
            self.assertNotIn("0.5x BMC", full_text, f"{nb_name} still contains stale hardcoded '0.5x BMC' label")

            # 2. All 4 notebooks must include sanity bounds, Executive Overview, Decision Card, and paired With/Without Oracle charts
            for required_call in (
                "evaluate_oracle_sanity_bounds(",
                "evaluate_calibrated_sanity_bounds(",
                "evaluate_v6_benchmark_bounds(",
                "plot_executive_overview_comparison(",
                "build_executive_decision_card(",
                "plot_cumulative_validation_corr(",
                "plot_reference_ladder_pnl_overlay(",
                "plot_per_era_returns_overlay(",
                "paired_oracles=True",
                "compute_staking_pnl_attribution(",
                "compute_edge_decay_stress_mc(",
                "plot_quant_alpha_regime_stability_dashboard(",
            ):
                self.assertIn(required_call, full_text, f"{nb_name} missing required call {required_call}")

            # 3. Single Source of Truth ordering: enrich_comparison_with_staking_basis BEFORE export_winner_scorecard_json & overview
            enrich_pos = next((idx for idx, src in code_cells if "enrich_comparison_with_staking_basis(" in src), None)
            export_pos = next((idx for idx, src in code_cells if "export_winner_scorecard_json(" in src), None)
            overview_pos = next((idx for idx, src in code_cells if "plot_executive_overview_comparison(" in src), None)
            self.assertIsNotNone(enrich_pos, f"{nb_name} missing enrich_comparison_with_staking_basis")
            self.assertIsNotNone(export_pos, f"{nb_name} missing export_winner_scorecard_json")
            self.assertIsNotNone(overview_pos, f"{nb_name} missing plot_executive_overview_comparison")
            self.assertLessEqual(enrich_pos, export_pos, f"{nb_name} exports JSON before staking enrichment!")
            self.assertLessEqual(enrich_pos, overview_pos, f"{nb_name} plots Executive Overview before staking enrichment!")

            # 4. strip_validation_predictions MUST NEVER run before MMC, churn, pinball, or residual ACF!
            strip_pos = next((idx for idx, src in code_cells if "strip_validation_predictions(" in src and idx > 1), None)
            self.assertIsNotNone(strip_pos, f"{nb_name} missing strip_validation_predictions call")
            for pred_dep in (
                "compute_variant_mmc_and_scenarios",
                "compute_per_era_prediction_churn(",
                "compute_pinball_loss(",
                "compute_residual_acf_ljungbox(",
            ):
                dep_positions = [idx for idx, src in code_cells if pred_dep in src and idx > 1]
                for dep_idx in dep_positions:
                    self.assertLessEqual(
                        dep_idx,
                        strip_pos,
                        f"{nb_name}: {pred_dep} at cell {dep_idx} runs AFTER strip_validation_predictions at cell {strip_pos}!",
                    )


def _synthetic_unity_cached_loader(*, tr_df, va_df, feat_cols, split="both", **kwargs):
    meta = {"val_min_era": int(va_df["era"].min()), "val_eras": sorted(va_df["era"].unique().tolist())}
    if split == "train":
        return tr_df.copy(), None, feat_cols, meta
    if split == "validation":
        return None, va_df.copy(), feat_cols, meta
    return tr_df.copy(), va_df.copy(), feat_cols, meta


def _synthetic_unity_val_subset_loader(eras_subset, *, va_df, **kwargs):
    return va_df.loc[va_df["era"].isin(eras_subset)].reset_index(drop=True)


class TestExperimentLogFixes(unittest.TestCase):
    """Targeted regression tests for workspace_root Path coercion, LocalTickerTarget cold-start scoring, target-aligned MAE/bias, MiniRocket backend, and DL budget/execution."""

    def test_workspace_root_path_handling_in_notebooks_and_reporting_pipeline(self) -> None:
        for nb_name in UNITY_NOTEBOOKS:
            nb = json.loads((NOTEBOOKS_DIR / nb_name).read_text(encoding="utf-8"))
            code_sources = ["".join(c.get("source", [])) for c in nb["cells"] if c.get("cell_type") == "code"]
            cell1_src = code_sources[0]
            full_src = "\n".join(code_sources)
            self.assertIn("current_dir = Path.cwd()", cell1_src, f"{nb_name} Cell 1 must use Path.cwd()")
            self.assertIn(
                "results_root=Path(workspace_root) / 'results',",
                full_src,
                f"{nb_name} In [16] must defensively coerce workspace_root with Path(...)",
            )

        with tempfile.TemporaryDirectory() as tmp_dir:
            for raw_root in (tmp_dir, Path(tmp_dir)):
                setup_cfg = build_experiment_setup(
                    target_col="target",
                    model_tag="lightgbm",
                    search_mode="bayes",
                    workspace_root=raw_root,
                )
                self.assertIsInstance(setup_cfg["workspace_root"], Path)
                self.assertIsInstance(setup_cfg["results_root"], Path)
                self.assertIsInstance(setup_cfg["results_dir"], Path)

                comp_df = pd.DataFrame(
                    [
                        {
                            "variant": "LightGBM (Tuned)",
                            "train_corr": 0.032,
                            "validation_corr": 0.0284,
                            "validation_sharpe": 1.15,
                            "end_capital": 1620.0,
                            "start_capital": 1000.0,
                            "cagr_pct": 12.5,
                            "n_validation_eras": 200,
                            "pnl_basis": "R1399/R=64",
                        }
                    ]
                )
                results_root_arg = str(Path(tmp_dir) / "results") if isinstance(raw_root, str) else Path(tmp_dir) / "results"
                current_dir_arg = str(setup_cfg["results_dir"]) if isinstance(raw_root, str) else setup_cfg["results_dir"]
                prior_dir = Path(tmp_dir) / "results" / "prior_run"
                json_path = export_winner_scorecard_json(
                    comp_df,
                    best_variant_name="LightGBM (Tuned)",
                    model_tag="baseline",
                    output_dir=str(prior_dir) if isinstance(raw_root, str) else prior_dir,
                )
                self.assertTrue(json_path.is_file())

                loaded_prior = load_prior_benchmark_summaries(
                    results_root_arg,
                    exclude_dir=current_dir_arg,
                    current_model_tag="lightgbm",
                )
                self.assertFalse(loaded_prior.empty)

                diag_meta = pd.DataFrame({"era": [1, 1, 2, 2], "numerai_ticker": ["A", "B", "A", "B"]})
                diag_path = export_diagnostics_predictions(
                    diag_meta,
                    np.array([0.1, 0.9, 0.2, 0.8], dtype=np.float64),
                    str(Path(current_dir_arg) / "validation_predictions.parquet")
                    if isinstance(raw_root, str)
                    else Path(current_dir_arg) / "validation_predictions.parquet",
                    era_col="era",
                )
                self.assertTrue(diag_path.is_file())

                overview_df = visual_utils.plot_executive_overview_comparison(
                    comp_df,
                    best_variant_name="LightGBM (Tuned)",
                    model_tag="lightgbm",
                    results_root=results_root_arg,
                    current_output_dir=current_dir_arg,
                    allow_network=False,
                    save_path=str(Path(current_dir_arg) / "overview.png")
                    if isinstance(raw_root, str)
                    else Path(current_dir_arg) / "overview.png",
                )
                self.assertFalse(overview_df.empty)
                self.assertTrue((Path(current_dir_arg) / "overview.png").is_file())

    def test_local_ticker_target_cold_start_fold_vs_degenerate_constant_fold(self) -> None:
        df, _ = make_synthetic_numerai_panel(n_eras=25, n_tickers=20, n_features=4, seed=17)
        # Inject mild ticker-level target persistence so non-cold-start folds have non-constant predictions
        rng = np.random.default_rng(17)
        tickers = df["numerai_ticker"].astype(str).to_numpy()
        unique_tickers = np.unique(tickers)
        ticker_bias = {t: float(rng.uniform(-0.18, 0.18)) for t in unique_tickers}
        bias_arr = np.array([ticker_bias[t] for t in tickers], dtype=np.float64)
        df["target"] = np.clip(0.5 + bias_arr + rng.normal(0.0, 0.08, size=len(df)), 0.0, 1.0)

        X_all = df[["era", "numerai_ticker", "feature_alpha_0"]].copy()
        y_all = df["target"].to_numpy(dtype=np.float64)
        eras_all = df["era"].to_numpy(dtype=np.int64)
        splits = build_era_cv_splits(
            eras_all,
            cv_strategy="purged_kfold",
            n_splits=5,
            target_horizon_eras=2,
            embargo_eras=2,
        )
        self.assertEqual(len(splits), 5)

        # Fold 1 (earliest eras): strictly causal history is empty -> unpenalized 0.0, NOT -1.0
        f1_train_idx, f1_val_idx = splits[0]
        X_tr1 = X_all.loc[X_all.index[f1_train_idx]]
        y_tr1 = y_all[f1_train_idx]
        X_va1 = X_all.loc[X_all.index[f1_val_idx]]
        y_va1 = y_all[f1_val_idx]

        reset_cv_metric_log()
        ltt_f1 = LocalTickerTarget(
            persistence_mode="last",
            persistence_lag=2,
            target_horizon_eras=2,
            era_col="era",
            ticker_col="numerai_ticker",
        )
        ltt_f1.fit(X_tr1, y_tr1)
        self.assertTrue(ltt_f1.is_causal_cold_start_fold(X_va1))
        score_f1 = candidate_score(ltt_f1, X_va1, y_va1)
        self.assertEqual(score_f1, 0.0)

        # Fold 2 (has valid prior history): LocalTickerTarget produces non-constant signal, not penalized
        f2_train_idx, f2_val_idx = splits[1]
        X_tr2 = X_all.loc[X_all.index[f2_train_idx]]
        y_tr2 = y_all[f2_train_idx]
        X_va2 = X_all.loc[X_all.index[f2_val_idx]]
        y_va2 = y_all[f2_val_idx]

        ltt_f2 = LocalTickerTarget(
            persistence_mode="last",
            persistence_lag=2,
            target_horizon_eras=2,
            era_col="era",
            ticker_col="numerai_ticker",
        )
        ltt_f2.fit(X_tr2, y_tr2)
        self.assertFalse(ltt_f2.is_causal_cold_start_fold(X_va2))
        score_f2 = candidate_score(ltt_f2, X_va2, y_va2)
        self.assertGreater(score_f2, -0.5)

        # Degenerate constant predictor on non-cold-start Fold 2 MUST still be penalized to -1.0
        zero_rule_f2 = LocalTickerTarget(
            persistence_mode="zero_rule",
            persistence_lag=2,
            target_horizon_eras=2,
            era_col="era",
            ticker_col="numerai_ticker",
        )
        zero_rule_f2.fit(X_tr2, y_tr2)
        self.assertFalse(zero_rule_f2.is_causal_cold_start_fold(X_va2))
        score_zero_f2 = candidate_score(zero_rule_f2, X_va2, y_va2)
        self.assertEqual(score_zero_f2, -1.0)

    def test_target_scale_aligned_mae_and_bias_preserve_rank_corr(self) -> None:
        rng = np.random.default_rng(99)
        eras = np.repeat(np.arange(1, 7), 40)
        raw_signal = rng.normal(0.0, 1.0, size=len(eras))
        targets = np.clip(0.5 + 0.12 * raw_signal + rng.normal(0.0, 0.18, size=len(eras)), 0.0, 1.0)
        # Simulate era_zscore predictions (mean ~0.0, std ~1.0) vs target-scale [0, 1] predictions
        z_preds = (raw_signal - np.mean(raw_signal)) / np.std(raw_signal)
        unit_preds = np.clip(0.5 + 0.12 * z_preds, 0.0, 1.0)

        res_z = evaluate_numerai_predictions(targets, z_preds, eras=eras, verbose=False)
        res_u = evaluate_numerai_predictions(targets, unit_preds, eras=eras, verbose=False)

        self.assertTrue(res_z["prediction_scale_mismatch"])
        self.assertFalse(res_u["prediction_scale_mismatch"])
        self.assertAlmostEqual(res_z["numerai_corr"], res_u["numerai_corr"], places=3)
        self.assertAlmostEqual(res_z["spearman"], res_u["spearman"], places=3)
        self.assertLess(abs(res_z["forecast_bias"]), 0.05)
        self.assertGreater(abs(res_z["raw_forecast_bias"]), 0.40)
        self.assertLess(res_z["mae"], 0.35)
        self.assertGreater(res_z["raw_mae"], 0.70)

    def test_minirocket_numpy_backend_and_dl_unity_budget_config(self) -> None:
        mr_nb = json.loads((NOTEBOOKS_DIR / "minirocket.ipynb").read_text(encoding="utf-8"))
        mr_src = "\n".join("".join(c.get("source", [])) for c in mr_nb["cells"] if c.get("cell_type") == "code")
        self.assertIn("backend='numpy'", mr_src)
        self.assertIn("Categorical(['numpy'])", mr_src)

        dl_nb = json.loads((NOTEBOOKS_DIR / "dl.ipynb").read_text(encoding="utf-8"))
        dl_src = "\n".join("".join(c.get("source", [])) for c in dl_nb["cells"] if c.get("cell_type") == "code")
        self.assertIsNone(re.search(r"(?m)^\s*n_iter\s*=", dl_src))
        for per_model_var in (
            "n_iter_mlp",
            "n_iter_realmlp",
            "n_iter_tabm",
            "n_iter_resnet",
        ):
            self.assertIsNotNone(
                re.search(rf"(?m)^\s*{per_model_var}\s*=\s*[1-9]\d*\b", dl_src),
                f"Expected positive integer budget assignment for {per_model_var} in dl.ipynb",
            )
        for token in (
            "DL_N_ITER_BY_MODEL",
            "model_n_iter = int(DL_N_ITER_BY_MODEL[_tag])",
            "time_guard_enabled = True",
            "max_candidate_seconds = 900.0",
        ):
            self.assertIn(token, dl_src)

        if TORCH_AVAILABLE:
            df, feat_cols = make_synthetic_numerai_panel(n_eras=8, n_tickers=24, n_features=6, seed=21)
            X_tr = df.loc[df["era"] <= 6, ["era"] + feat_cols].copy()
            y_tr = df.loc[df["era"] <= 6, "target"].to_numpy(dtype=np.float32)
            X_va = df.loc[df["era"] > 6, ["era"] + feat_cols].copy()
            y_va = df.loc[df["era"] > 6, "target"].to_numpy(dtype=np.float32)

            t0 = time.perf_counter()
            est = MLPNumeraiEstimator(
                hidden_sizes=(32,),
                n_epochs=2,
                batch_size=64,
                prefer_gpu=True,
                era_col="era",
                random_state=21,
            )
            est.fit(X_tr, y_tr)
            score = candidate_score(est, X_va, y_va)
            elapsed = time.perf_counter() - t0
            self.assertTrue(np.isfinite(score))
            self.assertGreater(score, -1.0)
            self.assertLess(elapsed, 30.0)

    def test_all_notebook_and_src_call_signatures_match_definitions(self) -> None:
        src_modules = _load_src_modules()
        self.assertGreaterEqual(len(src_modules), 10)
        violations: list[str] = []
        for nb_path in sorted(NOTEBOOKS_DIR.glob("*.ipynb")):
            violations.extend(_audit_notebook_call_signatures(nb_path, src_modules))
        for py_path in sorted((REPO_ROOT / "src").glob("*.py")):
            if py_path.name.startswith("_"):
                continue
            violations.extend(_audit_src_internal_call_signatures(py_path, src_modules))
        self.assertEqual(
            violations,
            [],
            "Notebook or src/ call-site signature mismatches detected:\n" + "\n".join(violations),
        )

    def test_all_sklearn_estimators_clone_cleanly_including_none_and_numpy_scalars(self) -> None:
        src_modules = _load_src_modules()
        mutations = _find_estimator_init_param_mutations(src_modules)
        self.assertEqual(
            mutations,
            [],
            "sklearn BaseEstimator __init__ must store params verbatim without mutation:\n" + "\n".join(mutations),
        )

        # Regression: KalmanFilter with uncertainty_weighting=None and np.float64 params from BayesSearchCV
        kf_pipe = Pipeline([("estimator", KalmanFilter(era_col="era"))])
        kf_best = {
            "estimator__uncertainty_weighting": None,
            "estimator__process_noise": np.float64(1.2e-5),
            "estimator__obs_noise": np.float64(3.95),
            "estimator__prior_variance": np.float64(0.019),
            "estimator__uncertainty_strength": np.float64(1.35),
        }
        kf_tuned = prepare_tuned_pipeline(kf_pipe, kf_best)
        kf_cloned = clone(kf_tuned)
        self.assertIsNone(kf_cloned.named_steps["estimator"].uncertainty_weighting)

        df, feat_cols = make_synthetic_numerai_panel(n_eras=8, n_tickers=16, n_features=6, seed=31)
        X_in = df[["era"] + feat_cols].copy()
        y_in = df["target"].to_numpy(dtype=np.float32)
        kf_none = clone(kf_tuned).fit(X_in, y_in)
        kf_str_none = clone(prepare_tuned_pipeline(kf_pipe, {**kf_best, "estimator__uncertainty_weighting": "none"})).fit(X_in, y_in)
        np.testing.assert_allclose(kf_none.predict(X_in), kf_str_none.predict(X_in), rtol=1e-9, atol=1e-9)

        # Regression: RidgeBaseline with np.float64 alpha from BayesSearchCV
        ridge_pipe = Pipeline([("estimator", RidgeBaseline(era_col="era"))])
        ridge_tuned = prepare_tuned_pipeline(ridge_pipe, {"estimator__alpha": np.float64(25.0)})
        ridge_cloned = clone(ridge_tuned)
        self.assertEqual(float(ridge_cloned.named_steps["estimator"].alpha), 25.0)


class TestOptimizationAndParallelizationPhases(unittest.TestCase):
    """Unit tests covering Phases 1-5: correlation short-circuit, DL GPU optimizations,
    inner thread limiting, async BO fold queue, vectorized MMC, and Pandas accelerators."""

    def test_phase1a_extractor_short_circuits_unused_feature_correlations(self) -> None:
        df, feat_cols = make_synthetic_numerai_panel(n_eras=8, n_tickers=12, n_features=6, seed=11)
        X = df[["era", "numerai_ticker"] + feat_cols].copy()
        y = df["target"].to_numpy(dtype=np.float32)

        ext_noop = NumeraiExtractions(correlation_method="numerai_mean", top_k=None, feature_selection_percentile=None)
        self.assertFalse(utils._extractor_needs_feature_correlations(ext_noop))
        with mock.patch.object(utils, "compute_feature_target_correlations", side_effect=AssertionError("should be skipped")):
            ext_noop.fit(X, y)
            out = ext_noop.transform(X)
        self.assertEqual(len(out), len(X))
        self.assertEqual(len(ext_noop.feature_corrs_series_), 0)

        ext_ranked = NumeraiExtractions(correlation_method="pandas_mean", top_k=3)
        self.assertTrue(utils._extractor_needs_feature_correlations(ext_ranked))
        ext_ranked.fit(X, y)
        self.assertEqual(len(ext_ranked.feature_corrs_series_), len(feat_cols))

    def test_phase2_dl_amp_vram_init_and_multi_gpu_pool(self) -> None:
        self.assertFalse(dl_utils._resolve_use_amp(None, dl_utils.torch.device("cpu")) if TORCH_AVAILABLE else False)
        if not TORCH_AVAILABLE:
            return
        torch_mod = dl_utils.torch

        self.assertTrue(dl_utils._resolve_use_amp(None, torch_mod.device("cuda:0")))
        self.assertFalse(dl_utils._resolve_use_amp(False, torch_mod.device("cuda:0")))

        # Clone & param preservation for use_amp / use_compile across all 4 estimators
        for cls in (MLPNumeraiEstimator, RealMLPNumeraiEstimator, TabMNumeraiEstimator, ResNetNumeraiEstimator):
            est = cls(use_amp=True, use_compile=False, n_epochs=1, batch_size=32, random_state=7)
            cloned = clone(est)
            self.assertIs(cloned.use_amp, True)
            self.assertIs(cloned.use_compile, False)

        # Mocked 2x GPU round-robin device pool distributes concurrent workers across cuda:0 and cuda:1
        with mock.patch.object(torch_mod.cuda, "is_available", return_value=True), mock.patch.object(
            torch_mod.cuda, "device_count", return_value=2
        ):
            dl_utils._DL_GPU_ACTIVE_COUNTS.clear()
            d0 = dl_utils._acquire_dl_device(True)
            d1 = dl_utils._acquire_dl_device(True)
            try:
                self.assertEqual({str(d0), str(d1)}, {"cuda:0", "cuda:1"})
            finally:
                dl_utils._release_dl_device(d0)
                dl_utils._release_dl_device(d1)

        # Mocked VRAM fit check (<= 35% of free VRAM)
        with mock.patch.object(torch_mod.cuda, "is_available", return_value=True), mock.patch.object(
            torch_mod.cuda, "mem_get_info", return_value=(10 * 1024 ** 3, 15 * 1024 ** 3)
        ), mock.patch.object(
            torch_mod.cuda, "memory_reserved", return_value=0
        ), mock.patch.object(torch_mod.cuda, "memory_allocated", return_value=0):
            self.assertTrue(dl_utils._check_cuda_vram_fits(2 * 1024 ** 3, torch_mod.device("cuda:0")))
            self.assertFalse(dl_utils._check_cuda_vram_fits(5 * 1024 ** 3, torch_mod.device("cuda:0")))

    def test_phase3_limit_inner_parallelism_nesting_and_restore(self) -> None:
        prev = utils._INNER_CORR_MAX_WORKERS
        try:
            with utils.limit_inner_parallelism(2):
                self.assertEqual(utils._resolve_inner_corr_max_workers(4), 2)
                with utils.limit_inner_parallelism(1):
                    self.assertEqual(utils._resolve_inner_corr_max_workers(4), 1)
                self.assertEqual(utils._resolve_inner_corr_max_workers(4), 2)
            self.assertEqual(utils._INNER_CORR_MAX_WORKERS, prev)
        finally:
            utils._INNER_CORR_MAX_WORKERS = prev

    def test_phase4_run_async_bayes_cv_and_quick_results_df(self) -> None:
        df, feat_cols = make_synthetic_numerai_panel(n_eras=12, n_tickers=16, n_features=6, seed=41)
        X = df[["era", "numerai_ticker"] + feat_cols].reset_index(drop=True)
        y = df["target"].astype(np.float32).reset_index(drop=True)
        eras = df["era"].astype(np.int32).reset_index(drop=True)
        cv_splits = build_era_cv_splits(eras, cv_strategy="purged_kfold", n_splits=3, target_horizon_eras=1, embargo_eras=0)
        scorer = utils.make_candidate_scorer(score_version="v1_skepta")
        pipe = Pipeline([("estimator", RidgeBaseline(era_col="era", random_state=42))])
        space = {
            "estimator__alpha": Real(1.0, 500.0, prior="log-uniform"),
            "estimator__era_weighting": Categorical([None, "equal_era"]),
        }

        utils.reset_cv_metric_log()
        search = utils.run_async_bayes_cv(
            estimator=pipe,
            search_spaces=space,
            X=X,
            y=y,
            groups=eras,
            cv=cv_splits,
            scoring=scorer,
            n_iter=4,
            n_jobs=2,
            max_in_flight=2,
            random_state=42,
            error_score=0.0,
        )
        self.assertEqual(len(search.cv_results_["mean_test_score"]), 4)
        self.assertTrue(np.isfinite(search.best_score_))
        self.assertIn("estimator__alpha", search.best_params_)
        self.assertEqual(len(utils._CV_FOLD_METRIC_LOG), 4 * len(cv_splits))

        quick_df = build_quick_results_df(search)
        self.assertEqual(len(quick_df), 4)
        self.assertIsNotNone(quick_df.attrs.get("trials_era_corrs_df"))

    def test_phase5a_vectorized_compute_per_era_mmc_matches_reference(self) -> None:
        rng = np.random.default_rng(123)
        eras = np.repeat(np.arange(1, 7), 40)
        ids = [f"row_{i}" for i in range(len(eras))]
        preds = rng.normal(size=len(eras)).astype(np.float64)
        meta = rng.normal(size=len(eras)).astype(np.float64)
        target = rng.choice([0.0, 0.25, 0.5, 0.75, 1.0], size=len(eras)).astype(np.float64)

        val_df = pd.DataFrame({"id": ids, "era": eras, "target": target})
        meta_df = pd.DataFrame({"id": ids, "numerai_meta_model": meta})
        with tempfile.TemporaryDirectory() as tmpdir:
            meta_path = Path(tmpdir) / "meta_model.parquet"
            meta_df.to_parquet(meta_path, index=False)
            fast_mmc = utils.compute_per_era_mmc(val_df, preds, meta_model_path=meta_path)

        self.assertIsNotNone(fast_mmc)
        ref_vals = {}
        for era_val in np.unique(eras):
            mask = eras == era_val
            val = correlation_contribution(
                pd.DataFrame({"p": preds[mask]}),
                pd.Series(meta[mask], name="meta"),
                pd.Series(target[mask], name="target"),
            )
            ref_vals[int(era_val)] = float(val.to_numpy()[0])
        ref_s = pd.Series(ref_vals, name=fast_mmc.name)
        ref_s.index.name = fast_mmc.index.name
        np.testing.assert_allclose(fast_mmc.to_numpy(), ref_s.to_numpy(), rtol=1e-10, atol=1e-10)

    def test_phase5b_enable_pandas_accelerator_safe_fallback(self) -> None:
        self.assertEqual(enable_pandas_accelerator("none", verbose=False), "pandas")
        self.assertEqual(enable_pandas_accelerator("pandas", verbose=False), "pandas")
        self.assertIn(enable_pandas_accelerator("auto", verbose=False), {"pandas", "fireducks", "cudf"})
        with self.assertWarns(UserWarning):
            self.assertEqual(enable_pandas_accelerator("invalid_backend", verbose=False), "pandas")

    def test_vectorized_numerai_mean_matches_reference(self) -> None:
        rng = np.random.default_rng(777)
        n_eras, per_era, n_feat = 6, 40, 24
        n_rows = n_eras * per_era
        eras = pd.Series(np.repeat(np.arange(1, n_eras + 1, dtype=np.int32), per_era))
        x_arr = rng.integers(0, 5, size=(n_rows, n_feat)).astype(np.int8)
        x_arr[:, 0] = 2  # constant column
        x_df = pd.DataFrame(x_arr, columns=[f"f_{i}" for i in range(n_feat)])
        x_df["f_cont"] = rng.normal(size=n_rows).astype(np.float32)
        y = pd.Series(rng.choice([0.0, 0.25, 0.5, 0.75, 1.0], size=n_rows).astype(np.float32), name="target")

        ref_eras = []
        for _, grp in x_df.groupby(eras, sort=True):
            yt = y.loc[grp.index]
            active = [c for c in grp.columns if grp[c].std() > 1e-12]
            s = pd.Series(0.0, index=grp.columns, dtype=np.float64)
            if active:
                s.loc[active] = utils.numerai_corr(grp[active].astype(np.float32), yt).fillna(0.0)
            ref_eras.append(s)
        ref_mean = pd.concat(ref_eras, axis=1).mean(axis=1)

        vec_mean = utils.compute_feature_target_correlations(
            x_df, y, correlation_method="numerai_mean", era_series=eras
        )
        np.testing.assert_allclose(vec_mean.to_numpy(), ref_mean.to_numpy(), atol=1e-7)
        self.assertEqual(float(vec_mean.loc["f_0"]), 0.0)

        ref_pool = pd.Series(0.0, index=x_df.columns, dtype=np.float64)
        active_all = [c for c in x_df.columns if x_df[c].std() > 1e-12]
        ref_pool.loc[active_all] = utils.numerai_corr(x_df[active_all].astype(np.float32), y).fillna(0.0)
        vec_pool = utils.compute_feature_target_correlations(
            x_df, y, correlation_method="numerai_mean", era_series=None
        )
        np.testing.assert_allclose(vec_pool.to_numpy(), ref_pool.to_numpy(), atol=1e-7)

        # NaN column handling in _safe_numerai_corr_frame
        x_nan = x_df.astype(np.float64).copy()
        x_nan.loc[0:5, "f_cont"] = np.nan
        nan_out = utils._safe_numerai_corr_frame(x_nan, y)
        self.assertTrue(np.all(np.isfinite(nan_out.to_numpy())))
        self.assertEqual(float(nan_out.loc["f_0"]), 0.0)


if __name__ == "__main__":
    unittest.main()
