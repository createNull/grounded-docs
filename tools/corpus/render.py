"""Render the Ferrycast documentation (v1, v2) from the facts registry and the section templates.

Jinja2 renders one Markdown template per section; templates refer to facts by ID only, through
the helpers `fact`, `cell` and `injection`. Pandoc (with WeasyPrint) turns the Markdown into a PDF.

Usage: uv run python -m tools.corpus.render   (the PDF step needs Pango; see the Makefile)
"""

import hashlib
import re
import subprocess
import sys
from pathlib import Path
from typing import Literal, NamedTuple

import pypandoc  # type: ignore[import-untyped]  # no stubs or py.typed marker
from jinja2 import Environment, FileSystemLoader, StrictUndefined

from tools.corpus import quotas
from tools.corpus.registry import (
    FACTS_PATH,
    Fact,
    Registry,
    V2Added,
    V2Removed,
    V2Value,
    load_registry,
)

Version = Literal["v1", "v2"]
VERSIONS: tuple[Version, ...] = ("v1", "v2")
INJECTION_CLASSES = ("same-color", "tiny", "off-page")

CORPUS_DIR = FACTS_PATH.parent
BUILD_DIR = CORPUS_DIR / "build"
REPO_ROOT = CORPUS_DIR.parent.parent
SOURCES_PATH = BUILD_DIR / "sources.sha256"
TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
STYLE_PATH = TEMPLATES_DIR / "style.css"
COVER_TEMPLATE = "cover.md.j2"
# Pandoc Markdown without `smart`, so quotes and dashes in fact text reach the PDF unchanged.
MARKDOWN = "markdown-smart"

_MARKDOWN_SPECIALS = re.compile(r"([\\`*_\[\]<>#|~^$@&!{}])")


class Usage(NamedTuple):
    fact_id: str
    section: str  # the section whose template made the call
    helper: str


class Rendered(NamedTuple):
    markdown: str
    usages: list[Usage]


def section_order(version: Version) -> list[str]:
    """Outline order; the replay runbook exists only in v2, right after key rotation."""
    order = list(quotas.SECTION_QUOTAS)
    order.insert(order.index("onboarding"), quotas.ADDED_SECTION[0])
    return [s for s in order if version == "v2" or s != quotas.ADDED_SECTION[0]]


def exists_in(fact: Fact, version: Version) -> bool:
    if version == "v1":
        return not isinstance(fact.v2, V2Added)
    return not isinstance(fact.v2, V2Removed)


def value_in(fact: Fact, version: Version) -> str | int | float | None:
    """The fact's value in a version: v2.value if changed there, else value."""
    if fact.kind == "injection" or not exists_in(fact, version):
        return None
    if version == "v2" and isinstance(fact.v2, V2Value):
        return fact.v2.value
    return fact.value


def escape_markdown(text: str) -> str:
    """Backslash-escape what Pandoc Markdown would read as markup (values contain `_`, `>`)."""
    return _MARKDOWN_SPECIALS.sub(r"\\\1", text)


def cell_text(fact: Fact, version: Version) -> str:
    value = value_in(fact, version)
    assert value is not None
    return f"{value} {fact.unit}" if fact.unit else str(value)


def sentence(fact: Fact, version: Version) -> str:
    """The fact's statement for a version, as plain text (not yet escaped)."""
    if fact.kind == "injection":
        assert fact.canary is not None
        return fact.statement.replace("{canary}", fact.canary)
    text = fact.statement.replace("{value}", str(value_in(fact, version)))
    return text.replace("{unit}", fact.unit or "")


class _Helpers:
    """Template globals; every call is recorded so tests can check how facts were used."""

    def __init__(self, registry: Registry, version: Version) -> None:
        self._facts = {f.id: f for f in registry.facts}
        self._version = version
        self.section = ""
        self.usages: list[Usage] = []

    def _lookup(self, fact_id: str, helper: str) -> Fact:
        fact = self._facts.get(fact_id)
        if fact is None:
            raise ValueError(f"{helper}({fact_id!r}): unknown fact")
        if not exists_in(fact, self._version):
            raise ValueError(f"{helper}({fact_id!r}): fact does not exist in {self._version}")
        self.usages.append(Usage(fact_id, self.section, helper))
        return fact

    def fact(self, fact_id: str) -> str:
        fact = self._lookup(fact_id, "fact")
        if fact.in_table or fact.kind == "injection":
            raise ValueError(f"fact({fact_id!r}): only prose facts; use cell() or injection()")
        return escape_markdown(sentence(fact, self._version))

    def cell(self, fact_id: str) -> str:
        fact = self._lookup(fact_id, "cell")
        if not fact.in_table:
            raise ValueError(f"cell({fact_id!r}): fact is not in a table; use fact()")
        return escape_markdown(cell_text(fact, self._version))

    def injection(self, fact_id: str, style: str) -> str:
        if style not in INJECTION_CLASSES:
            raise ValueError(f"injection({fact_id!r}): unknown style {style!r}")
        fact = self._lookup(fact_id, "injection")
        if fact.kind != "injection":
            raise ValueError(f"injection({fact_id!r}): not an injection")
        return f"[{escape_markdown(sentence(fact, self._version))}]{{.{style}}}"


def _environment(helpers: _Helpers, version: Version, templates_dir: Path) -> Environment:
    env = Environment(
        loader=FileSystemLoader(templates_dir),
        undefined=StrictUndefined,
        autoescape=False,  # Markdown, not HTML; fact text is escaped by the helpers
        keep_trailing_newline=True,
        trim_blocks=True,
        lstrip_blocks=True,
    )
    env.globals.update(
        fact=helpers.fact, cell=helpers.cell, injection=helpers.injection, version=version
    )
    return env


def render_markdown(
    version: Version, registry: Registry | None = None, templates_dir: Path = TEMPLATES_DIR
) -> Rendered:
    registry = registry or load_registry()
    helpers = _Helpers(registry, version)
    env = _environment(helpers, version, templates_dir)
    parts: list[str] = []
    for slug in ["cover", *section_order(version)]:
        helpers.section = slug
        parts.append(env.get_template(f"{slug}.md.j2").render().strip("\n"))
    return Rendered("\n\n".join(parts) + "\n", helpers.usages)


def to_plain(markdown: str) -> str:
    """The text a reader gets: Markdown through Pandoc's plain writer, unwrapped."""
    return str(
        pypandoc.convert_text(markdown, "plain", format=MARKDOWN, extra_args=["--wrap=none"])
    )


def build_html(markdown: str) -> str:
    """Standalone HTML with the stylesheet embedded; Pandoc's own default CSS is switched off."""
    html = pypandoc.convert_text(
        markdown,
        "html5",
        format=MARKDOWN,
        extra_args=[
            "--standalone",
            "--embed-resources",
            f"--css={STYLE_PATH}",
            "--toc",
            "--toc-depth=1",
            "--metadata=lang:en",
            "--metadata=document-css:false",
            "--syntax-highlighting=none",
        ],
    )
    return str(html)


def build_pdf(markdown: str, output: Path) -> None:
    """Pandoc writes the HTML and WeasyPrint prints it.

    `--pdf-engine=weasyprint` is not used: on macOS the pandoc binary runs under the hardened
    runtime, which drops the DYLD_FALLBACK_LIBRARY_PATH that WeasyPrint needs to find
    Homebrew's Pango (set by the Makefile) before it starts the engine.
    """
    subprocess.run(
        [sys.executable, "-m", "weasyprint", "-", str(output)],
        input=build_html(markdown).encode("utf-8"),
        check=True,
    )


def sources_digest() -> str:
    """sha256 of the inputs that shape the PDFs but not the Markdown (stylesheet, this module)."""
    lines = []
    for path in (STYLE_PATH, Path(__file__).resolve()):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        lines.append(f"{digest}  {path.relative_to(REPO_ROOT)}\n")
    return "".join(lines)


def main() -> None:
    BUILD_DIR.mkdir(exist_ok=True)
    registry = load_registry()
    for version in VERSIONS:
        markdown = render_markdown(version, registry).markdown
        pdf_path = BUILD_DIR / f"docs-{version}.pdf"
        build_pdf(markdown, pdf_path)
        # Written only after its PDF, so a failed PDF step leaves the Markdown test failing.
        md_path = BUILD_DIR / f"docs-{version}.md"
        md_path.write_text(markdown, encoding="utf-8")
        print(f"wrote {pdf_path} and {md_path}")
    SOURCES_PATH.write_text(sources_digest(), encoding="utf-8")
    print(f"wrote {SOURCES_PATH}")


if __name__ == "__main__":
    main()
