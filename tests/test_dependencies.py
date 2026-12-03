"""Every package the app's code imports is declared in pyproject.toml, not only present because another package
brings it: that other package may drop it in any release, and the image would then fail at import."""

import ast
import re
import sys
import tomllib
from importlib.metadata import packages_distributions
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _normal(name: str) -> str:
    return name.lower().replace("_", "-")


def test_every_imported_package_is_a_declared_dependency():
    declared = {_normal(re.split(r"[<>=!~ \[;]", spec)[0])
                for spec in tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["dependencies"]}
    imported = set()
    for path in (ROOT / "src" / "ragapp").glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                imported |= {alias.name.split(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                imported.add(node.module.split(".")[0])
    providers = packages_distributions()  # import name -> the installed distributions that provide it
    undeclared = sorted(name for name in imported - set(sys.stdlib_module_names) - {"ragapp"}
                        if not {_normal(d) for d in providers.get(name, [])} & declared)
    assert undeclared == []
