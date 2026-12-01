"""AST-based architecture checks, independent of import-linter.

Covers static `import` / `from ... import` statements only; dynamic imports through
`__import__()` or `importlib` are not detected by this test or by import-linter.
"""

import ast
from pathlib import Path

ROOT_PACKAGE = "grounded_docs"
SRC_ROOT = Path(__file__).resolve().parents[2] / "src"

LLM_SDKS = frozenset({"ollama", "anthropic", "openai"})
LLM_ALLOWED = "grounded_docs.llm.adapters"

DB_DRIVERS = frozenset(
    {"psycopg", "psycopg2", "psycopg_pool", "asyncpg", "sqlalchemy", "alembic", "pgvector"}
)
DB_ALLOWED = "grounded_docs.store"

ENTRY_POINTS = ("grounded_docs.api", "grounded_docs.cli")
DOMAIN = "grounded_docs.domain"

INGEST_RETRIEVAL = ("grounded_docs.ingest", "grounded_docs.retrieval")
NOT_FROM_INGEST_RETRIEVAL = ("grounded_docs.agent", "grounded_docs.llm.adapters")


def module_name(path: Path, src_root: Path = SRC_ROOT) -> str:
    """Dotted module name of a file under the src root (`pkg/__init__.py` -> `pkg`)."""
    parts = list(path.relative_to(src_root).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _resolve_from(node: ast.ImportFrom, module: str, is_package: bool) -> str | None:
    """Absolute module named by a `from ... import` node (None if it escapes the root)."""
    if node.level == 0:
        return node.module
    package = module.split(".")
    if not is_package:
        package = package[:-1]
    drop = node.level - 1
    if drop >= len(package):
        return None
    base = package[: len(package) - drop]
    if node.module:
        base = [*base, node.module]
    return ".".join(base)


def collect_imports(source: str, module: str, is_package: bool = False) -> list[tuple[int, str]]:
    """Return (line, absolute imported module) for every import in `source`."""
    found: list[tuple[int, str]] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            found.extend((node.lineno, alias.name) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            target = _resolve_from(node, module, is_package)
            if target is None:
                continue
            found.append((node.lineno, target))
            found.extend(
                (node.lineno, f"{target}.{alias.name}") for alias in node.names if alias.name != "*"
            )
    return found


def _is_within(module: str, package: str) -> bool:
    return module == package or module.startswith(package + ".")


def find_violations(source: str, module: str, is_package: bool = False) -> list[str]:
    """Describe each architecture violation in one module's source."""
    problems: list[str] = []
    for line, target in collect_imports(source, module, is_package):
        top = target.split(".")[0]
        if top in LLM_SDKS and not _is_within(module, LLM_ALLOWED):
            problems.append(f"{module}:{line} imports LLM SDK '{target}' outside {LLM_ALLOWED}")
        if top in DB_DRIVERS and not _is_within(module, DB_ALLOWED):
            problems.append(f"{module}:{line} imports DB driver '{target}' outside {DB_ALLOWED}")
        for entry in ENTRY_POINTS:
            if _is_within(target, entry) and not _is_within(module, entry):
                problems.append(f"{module}:{line} imports entry point '{target}'")
        if (
            _is_within(module, DOMAIN)
            and _is_within(target, ROOT_PACKAGE)
            and target != ROOT_PACKAGE
            and not _is_within(target, DOMAIN)
        ):
            problems.append(f"{module}:{line} domain imports '{target}' from outside domain")
        if any(_is_within(module, p) for p in INGEST_RETRIEVAL) and any(
            _is_within(target, f) for f in NOT_FROM_INGEST_RETRIEVAL
        ):
            problems.append(f"{module}:{line} imports '{target}' from ingest/retrieval")
    return problems


def missing_init_dirs(src_root: Path = SRC_ROOT) -> list[Path]:
    """Directories holding Python files without an __init__.py (import-linter skips them)."""
    package_root = src_root / ROOT_PACKAGE
    dirs: set[Path] = set()
    for path in package_root.rglob("*.py"):
        parent = path.parent
        while parent.is_relative_to(package_root):
            dirs.add(parent)
            parent = parent.parent
    return sorted(d for d in dirs if not (d / "__init__.py").is_file())


def scan_tree(src_root: Path = SRC_ROOT) -> list[str]:
    """Check every .py file under src_root/grounded_docs."""
    problems: list[str] = []
    for path in sorted((src_root / ROOT_PACKAGE).rglob("*.py")):
        problems.extend(
            f"{path}: {msg}"
            for msg in find_violations(
                path.read_text(encoding="utf-8"),
                module_name(path, src_root),
                is_package=path.name == "__init__.py",
            )
        )
    return problems


def test_package_respects_import_boundaries() -> None:
    problems = scan_tree()
    assert not problems, "\n".join(problems)


def test_every_package_dir_has_init() -> None:
    missing = missing_init_dirs()
    assert not missing, f"add __init__.py (import-linter can't see these): {missing}"


def test_missing_init_is_detected(tmp_path: Path) -> None:
    sub = tmp_path / ROOT_PACKAGE / "retrieval" / "sub"
    sub.mkdir(parents=True)
    (tmp_path / ROOT_PACKAGE / "__init__.py").write_text("")
    (sub.parent / "__init__.py").write_text("")
    (sub / "x.py").write_text("")
    assert missing_init_dirs(tmp_path) == [sub]


def test_ingest_and_retrieval_never_import_agent_or_adapters() -> None:
    assert find_violations("import grounded_docs.agent", "grounded_docs.retrieval.sub.x")
    assert find_violations("from ..llm.adapters import client", "grounded_docs.ingest.pdf")
    assert not find_violations("from grounded_docs.llm import base", "grounded_docs.retrieval.emb")


def test_scan_finds_the_package() -> None:
    assert (SRC_ROOT / ROOT_PACKAGE / "__init__.py").is_file()


def test_collect_plain_import() -> None:
    assert collect_imports("import os\nimport a.b", "grounded_docs.x") == [
        (1, "os"),
        (2, "a.b"),
    ]


def test_collect_from_import() -> None:
    assert collect_imports("from anthropic import Client", "grounded_docs.x") == [
        (1, "anthropic"),
        (1, "anthropic.Client"),
    ]


def test_collect_relative_import_in_module() -> None:
    found = collect_imports("from . import y\nfrom ..z import w", "grounded_docs.a.b")
    assert (1, "grounded_docs.a") in found
    assert (2, "grounded_docs.z") in found


def test_collect_relative_import_in_package_init() -> None:
    found = collect_imports("from .y import w", "grounded_docs.a", is_package=True)
    assert (1, "grounded_docs.a.y") in found


def test_detects_nested_llm_sdk_import() -> None:
    problems = find_violations("import ollama.x", "grounded_docs.agent.loop")
    assert len(problems) == 1
    assert "grounded_docs.agent.loop:1" in problems[0]
    assert "ollama.x" in problems[0]


def test_detects_db_driver_from_import() -> None:
    assert find_violations("from psycopg import connect", "grounded_docs.retrieval.search")


def test_allows_sdk_in_adapters_and_driver_in_store() -> None:
    assert not find_violations("import anthropic", "grounded_docs.llm.adapters.claude")
    assert not find_violations("import psycopg", "grounded_docs.store.db")


def test_detects_cli_import_except_from_cli_itself() -> None:
    assert find_violations("from grounded_docs import cli", "grounded_docs.api.app")
    assert find_violations("from .. import cli", "grounded_docs.api.app")
    assert not find_violations("import grounded_docs.cli", "grounded_docs.cli")


def test_detects_api_import_from_any_module() -> None:
    assert find_violations("from grounded_docs.api import app", "grounded_docs.config")
    assert not find_violations("from .routes import ask", "grounded_docs.api.app")


def test_domain_imports_nothing_else_from_the_package() -> None:
    assert find_violations("from grounded_docs import config", "grounded_docs.domain.models")
    assert find_violations("from ..store import repo", "grounded_docs.domain.models")
    assert not find_violations("from .citation import Citation", "grounded_docs.domain.models")
    assert not find_violations("from pydantic import BaseModel", "grounded_docs.domain.models")
