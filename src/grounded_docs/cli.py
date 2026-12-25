"""Command line entry point: `gdocs`."""

import hashlib
import re
import textwrap
from pathlib import Path
from typing import Annotated, NoReturn

import typer

from grounded_docs.agent.loop import (
    AnswerError,
    QuestionError,
    VersionError,
    answer_question,
)
from grounded_docs.agent.prompts import load_validator_prompt
from grounded_docs.agent.tools import DocumentTools
from grounded_docs.config import (
    AgentSettings,
    BudgetSettings,
    DatabaseSettings,
    RetrievalSettings,
    ValidatorSettings,
)
from grounded_docs.domain.answer import Answer
from grounded_docs.domain.document import ScoredChunk, SearchMode, Strategy
from grounded_docs.domain.text import visible_text
from grounded_docs.ingest.pdf import PdfSource
from grounded_docs.llm.adapters.ollama import OllamaEmbedder, OllamaProvider
from grounded_docs.llm.base import ProviderError
from grounded_docs.llm.budget import Budget, BudgetExceededError, BudgetGuard
from grounded_docs.retrieval.embedder import MODEL_ID
from grounded_docs.retrieval.indexing import UnknownVersionError, index_version
from grounded_docs.retrieval.search import NotIndexedError, search
from grounded_docs.store.db import connect
from grounded_docs.store.repository import load_file_sha256, save_document
from grounded_docs.validate.entailment import Validator

app = typer.Typer()

# Control characters other than tab and newline; a terminal would act on them.
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


@app.callback()
def main() -> None:
    """Command line for grounded-docs."""


@app.command()
def ingest(
    path: Annotated[
        Path,
        typer.Argument(exists=True, dir_okay=False, readable=True, help="The PDF to store."),
    ],
    version: Annotated[
        str, typer.Option(help="The documentation version that the PDF holds, for example v1.")
    ],
) -> None:
    """Store a PDF as one documentation version.

    Nothing happens if the version already holds this file; another file replaces the version.
    """
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    with connect(DatabaseSettings()) as conn:
        stored = load_file_sha256(conn, version)
        if stored == digest:
            message = f"{version}: unchanged, {path} is already stored"
        else:
            document = PdfSource(path, version).load()
            save_document(conn, document, digest)
            verb = "ingested" if stored is None else "replaced with"
            message = f"{version}: {verb} {len(document.sections)} sections from {path}"
    typer.echo(message)


@app.command()
def index(
    version: Annotated[str, typer.Option(help="The stored documentation version to index.")],
) -> None:
    """Chunk a stored version and embed the chunks, replacing its earlier index."""
    tokens: list[int] = []
    embedder = OllamaEmbedder(MODEL_ID, on_tokens=tokens.append)
    with connect(DatabaseSettings()) as conn:
        try:
            counts = index_version(conn, version, embedder)
        except UnknownVersionError:
            message = f"{version} is not stored; run `gdocs ingest` first"
            raise typer.BadParameter(message, param_hint="--version") from None
        except ProviderError as error:
            _fail(error)
    typer.echo(
        f"{version}: indexed {counts['fixed']} fixed and {counts['section']} section chunks,"
        f" {sum(tokens)} tokens embedded"
    )


@app.command("search")
def search_command(
    query: Annotated[str, typer.Argument(help="The words to search for.")],
    version: Annotated[str, typer.Option(help="The stored documentation version to search.")],
    mode: Annotated[
        SearchMode | None,
        typer.Option(help="How to search. Default: GDOCS_RETRIEVAL."),
    ] = None,
    chunker: Annotated[
        Strategy | None,
        typer.Option(help="Which chunks to search. Default: GDOCS_CHUNKER."),
    ] = None,
    k: Annotated[int, typer.Option(min=1, help="How many chunks to print.")] = 5,
) -> None:
    """Print the chunks of a version that match a query best, best first."""
    settings = RetrievalSettings()
    search_mode = mode or settings.retrieval
    strategy = chunker or settings.chunker
    embedder = OllamaEmbedder(MODEL_ID)
    with connect(DatabaseSettings()) as conn:
        try:
            results = search(
                conn, embedder, query, version=version, strategy=strategy, mode=search_mode, k=k
            )
        except NotIndexedError:
            message = f"{version} has no index for {strategy} chunks; run `gdocs index` first"
            raise typer.BadParameter(message, param_hint="--version") from None
        except ProviderError as error:
            _fail(error)
    header = f"{version}: {search_mode} search in {strategy} chunks"
    if not results:
        typer.echo(f"{header} found nothing")
        return
    blocks = [header, *(f"\n{_shown(rank, result)}" for rank, result in enumerate(results, 1))]
    typer.echo("\n".join(blocks))


@app.command()
def ask(
    question: Annotated[str, typer.Argument(help="The question to answer.")],
    version: Annotated[str, typer.Option(help="The stored documentation version to answer from.")],
    model: Annotated[
        str | None,
        typer.Option(help="The chat model. Default: GDOCS_AGENT_MODEL."),
    ] = None,
) -> None:
    """Answer a question from a version, with the passages that support the answer."""
    budget_settings = BudgetSettings()
    budget = Budget(budget_settings.max_tokens, budget_settings.max_seconds)
    provider = BudgetGuard(OllamaProvider(model or AgentSettings().agent_model), budget)
    embedder = OllamaEmbedder(MODEL_ID, on_tokens=budget.add_tokens)
    retrieval = RetrievalSettings()
    validator = _validator(ValidatorSettings(), budget)
    with connect(DatabaseSettings()) as conn:
        documents = DocumentTools(
            conn, embedder, strategy=retrieval.chunker, mode=retrieval.retrieval
        )
        try:
            answer = answer_question(
                question, version, provider=provider, documents=documents, validator=validator
            )
        except QuestionError as error:
            raise typer.BadParameter(str(error), param_hint="question") from None
        except VersionError as error:
            message = f"{error}; run `gdocs ingest` and `gdocs index` first"
            raise typer.BadParameter(message, param_hint="--version") from None
        except (AnswerError, BudgetExceededError, ProviderError) as error:
            _fail(error)
    typer.echo(_answer_text(answer))


def _validator(settings: ValidatorSettings, budget: Budget) -> Validator | None:
    if not settings.validator:
        return None
    # Its own guard over the same budget, so that both models share the caps.
    provider = BudgetGuard(OllamaProvider(settings.validator_model), budget)
    try:
        prompt = load_validator_prompt(settings.validator_prompt)
    except FileNotFoundError:
        _fail(ValueError(f"there is no prompt {settings.validator_prompt}"))
    return Validator(provider, prompt, settings.validator_prompt)


def _fail(error: Exception) -> NoReturn:
    # An error of Ollama can hold text of the model.
    typer.echo(f"error: {_one_line(str(error))}", err=True)
    raise typer.Exit(1)


def _answer_text(answer: Answer) -> str:
    """The answer, its claims with their citations, and the cost. All text of the model and of the
    documents is marked or put on one line, or it could pass for a checked citation."""
    sides = answer.conflict or ()
    text = f"status: {answer.status}\n\nanswer:\n{_marked(answer.answer_text)}\n"
    if answer.claims:
        lines: list[str] = []
        for rank, claim in enumerate(answer.claims, 1):
            lines.append(f"{rank}. {_one_line(claim.text)}")
            for citation in claim.citations:
                conflict = ", one side of the conflict" if citation in sides else ""
                lines.append(
                    f"   {citation.doc_version}, page {citation.page},"
                    f" {citation.section_id}{conflict}"
                )
                lines.append(_marked(citation.quote))
        text += "\n" + "\n".join(lines) + "\n"
    if answer.validation is not None and answer.validation.dropped_claims:
        text += f"\n{_dropped_line(answer.validation.dropped_claims)}\n"
    usage = answer.usage
    seconds = usage.latency_ms / 1000
    return (
        f"{text}\n{usage.input_tokens} input and {usage.output_tokens} output tokens,"
        f" {seconds:.1f} s, {answer.model_id}"
    )


def _dropped_line(count: int) -> str:
    claims, they = ("claim was", "it") if count == 1 else ("claims were", "they")
    return f"{count} {claims} dropped, because {they} could not be confirmed."


def _marked(text: str) -> str:
    return textwrap.indent(visible_text(text), "   | ", lambda line: True)


def _one_line(text: str) -> str:
    return " ".join(visible_text(text).split())


def _shown(rank: int, result: ScoredChunk) -> str:
    """One result: a heading line, then the text indented under it."""
    chunk = result.chunk
    if chunk.page_start == chunk.page_end:
        pages = f"page {chunk.page_start}"
    else:
        pages = f"pages {chunk.page_start}-{chunk.page_end}"
    flag = ", hidden_suspect" if chunk.hidden_suspect else ""
    heading = f"{rank}. {chunk.section_id}, {pages}, score {result.score:.4f}{flag}"
    # Before the indent, which would take some control characters for line ends.
    text = _CONTROL.sub("\ufffd", chunk.text)
    return f"{heading}\n{textwrap.indent(text, '   ')}"
