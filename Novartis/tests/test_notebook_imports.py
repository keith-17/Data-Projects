"""Unit tests verifying that every Cell 1 import in every notebook resolves against src/."""
from __future__ import annotations

import ast
import importlib
import json
from pathlib import Path

import pytest


NOTEBOOK_DIR = Path(__file__).resolve().parents[1] / "notebooks"
SRC_DIR = Path(__file__).resolve().parents[1] / "src"
SRC_MODULES = {path.stem for path in SRC_DIR.glob("*.py") if path.stem != "__init__"}


@pytest.mark.parametrize("notebook_path", sorted(NOTEBOOK_DIR.glob("*.ipynb")))
def test_notebook_cell1_src_imports_resolve(notebook_path: Path):
    # Given a notebook's Cell 1 source code
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    code_cells = [cell for cell in notebook["cells"] if cell.get("cell_type") == "code" and "".join(cell.get("source", [])).strip()]
    assert code_cells, f"{notebook_path.name} has no non-empty code cells"
    cell1_source = "\n".join(
        line for line in "".join(code_cells[0]["source"]).splitlines() if not line.lstrip().startswith(("!", "%"))
    )
    tree = ast.parse(cell1_source)

    # When inspecting every import referencing a src/ module
    missing: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            module_name = node.module.removeprefix("src.")
            if module_name in SRC_MODULES:
                loaded_mod = importlib.import_module(module_name)
                for alias in node.names:
                    if alias.name != "*" and not hasattr(loaded_mod, alias.name):
                        missing.append(f"{module_name}.{alias.name}")

    # Then every imported symbol exists in its src/ module
    assert not missing, f"{notebook_path.name} Cell 1 missing symbols: {missing}"
