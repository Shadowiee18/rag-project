"""Every package the code imports is declared in pyproject.toml, not only present because another package brings it:
that other package may drop it in any release, and the image (or the tests) would then fail at import."""

import ast
import re
import sys
import tomllib
from importlib.metadata import packages_distributions
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def _normal(name: str) -> str:
    return name.lower().replace("_", "-")


def _declared(specs: list[str]) -> set[str]:
    return {_normal(re.split(r"[<>=!~ \[;]", spec)[0]) for spec in specs}


def _undeclared(folders: list[str], declared: set[str]) -> list[str]:
    """Packages the .py files in `folders` import that no declared distribution provides."""
    imported = set()
    for folder in folders:
        for path in (ROOT / folder).glob("*.py"):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.Import):
                    imported |= {alias.name.split(".")[0] for alias in node.names}
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    imported.add(node.module.split(".")[0])
    own = {"ragapp"} | {path.stem for folder in folders for path in (ROOT / folder).glob("*.py")}  # conftest, run_eval
    providers = packages_distributions()  # import name -> the installed distributions that provide it
    return sorted(name for name in imported - set(sys.stdlib_module_names) - own
                  if not {_normal(d) for d in providers.get(name, [])} & declared)


def test_every_package_the_app_imports_is_a_declared_dependency():
    assert _undeclared(["src/ragapp"], _declared(PROJECT["project"]["dependencies"])) == []


def test_every_package_the_tests_evals_and_load_test_import_is_declared_too():
    """They may also use the dev dependencies (uv sync installs those; the image does not)."""
    declared = _declared(PROJECT["project"]["dependencies"] + PROJECT["dependency-groups"]["dev"])
    assert _undeclared(["tests", "evals", "loadtest"], declared) == []
