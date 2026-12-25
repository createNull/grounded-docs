"""Command line entry point: `gdocs`."""

import hashlib
import re
import textwrap
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Sequence
from pathlib import Path
from typing import Annotated, NoReturn, TextIO, get_args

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
from grounded_docs.diffing.answers import (
    AnswerDiff,
    DiffQuestion,
    DocumentsChangedError,
    Group,
    Outcome,
    choose,
    diff_answers,
    load_questions,
)
from grounded_docs.diffing.sections import SectionChange, changed_sections
from grounded_docs.domain.answer import Answer, Citation
from grounded_docs.domain.document import Document, ScoredChunk, SearchMode, Strategy
from grounded_docs.domain.text import visible_text
from grounded_docs.domain.usage import Usage
from grounded_docs.ingest.pdf import PdfSource
from grounded_docs.llm.adapters.ollama import OllamaEmbedder, OllamaProvider
from grounded_docs.llm.base import ProviderError
from grounded_docs.llm.budget import Budget, BudgetExceededError, BudgetGuard
from grounded_docs.retrieval.embedder import MODEL_ID
from grounded_docs.retrieval.indexing import UnknownVersionError, index_version
from grounded_docs.retrieval.search import NotIndexedError, search
from grounded_docs.store.db import Conn, connect
from grounded_docs.store.repository import load_document, load_file_sha256, save_document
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
    answer_from = _answerer(model)
    with connect(DatabaseSettings()) as conn:
        try:
            answer = answer_from(conn, question, version)
        except QuestionError as error:
            raise typer.BadParameter(str(error), param_hint="question") from None
        except VersionError as error:
            message = f"{error}; run `gdocs ingest` and `gdocs index` first"
            raise typer.BadParameter(message, param_hint="--version") from None
        except (AnswerError, BudgetExceededError, ProviderError) as error:
            _fail(error)
    typer.echo(_answer_text(answer))


@app.command("diff")
def diff_command(
    old_version: Annotated[str, typer.Option("--from", help="The older stored version.")],
    new_version: Annotated[str, typer.Option("--to", help="The newer stored version.")],
    questions: Annotated[
        Path | None,
        typer.Option(
            exists=True,
            dir_okay=False,
            readable=True,
            help="A JSON file of questions to answer from both versions.",
        ),
    ] = None,
    control: Annotated[
        int,
        typer.Option(min=0, help="How many questions about other sections to answer as well."),
    ] = 5,
    model: Annotated[
        str | None,
        typer.Option(help="The chat model. Default: GDOCS_AGENT_MODEL."),
    ] = None,
    out: Annotated[
        Path | None,
        typer.Option(help="Write each result to this new JSONL file."),
    ] = None,
) -> None:
    """Show which sections differ between two versions, and which answers."""
    if out is not None and questions is None:
        raise typer.BadParameter("it needs --questions", param_hint="--out")
    asked = None if questions is None else _questions(questions)
    with connect(DatabaseSettings()) as conn:
        old = _document(conn, old_version, "--from")
        new = _document(conn, new_version, "--to")
        # Each tool call is a transaction of its own only on an idle connection.
        conn.commit()
        changes = changed_sections(old, new)
        if asked is None:
            typer.echo(_sections_text(old, new, changes))
            return
        try:
            chosen = choose(asked, old, new, changes, control)
        except ValueError as error:
            raise _bad_questions(error) from None
        file = None if out is None else _opened(out)
        typer.echo(_sections_text(old, new, changes))
        typer.echo(f"\n{_chosen_line(chosen, len(asked))}")
        try:
            _run_diff(conn, chosen, old, new, model, file)
        finally:
            if file is not None:
                file.close()
                if not Path(file.name).stat().st_size:  # else the next run could not write it
                    Path(file.name).unlink()


def _answerer(model: str | None) -> Callable[[Conn, str, str], Answer]:
    """What answers one question from one version, with a budget of its own."""
    budget_settings = BudgetSettings()
    budget = Budget(budget_settings.max_tokens, budget_settings.max_seconds)
    provider = BudgetGuard(OllamaProvider(model or AgentSettings().agent_model), budget)
    embedder = OllamaEmbedder(MODEL_ID, on_tokens=budget.add_tokens)
    retrieval = RetrievalSettings()
    validator = _validator(ValidatorSettings(), budget)

    def answer(conn: Conn, question: str, version: str) -> Answer:
        documents = DocumentTools(
            conn, embedder, strategy=retrieval.chunker, mode=retrieval.retrieval
        )
        return answer_question(
            question, version, provider=provider, documents=documents, validator=validator
        )

    return answer


def _questions(path: Path) -> tuple[DiffQuestion, ...]:
    try:
        return load_questions(path.read_text(encoding="utf-8"))
    except ValueError as error:
        raise _bad_questions(error) from None


def _bad_questions(error: ValueError) -> typer.BadParameter:
    return typer.BadParameter(_one_line(str(error)), param_hint="--questions")


def _document(conn: Conn, version: str, option: str) -> Document:
    document = load_document(conn, version)
    if document is None:
        message = f"version {version!r} is not stored; run `gdocs ingest` and `gdocs index` first"
        raise typer.BadParameter(message, param_hint=option)
    return document


def _opened(path: Path) -> TextIO:
    try:
        # Not over a file that exists: it can hold the results of a long run.
        return path.open("x", encoding="utf-8")
    except OSError as error:
        raise typer.BadParameter(str(error), param_hint="--out") from None


def _run_diff(
    conn: Conn,
    chosen: Sequence[tuple[DiffQuestion, Group]],
    old: Document,
    new: Document,
    model: str | None,
    file: TextIO | None,
) -> None:
    """Asks the chosen questions, and writes and prints each result when it exists."""

    def ask_version(question: str, version: str) -> Answer:
        return _answerer(model)(conn, question, version)

    results: list[AnswerDiff] = []
    try:
        for result in diff_answers(chosen, old, new, ask_version):
            if file is not None:
                file.write(result.model_dump_json() + "\n")
                file.flush()
            typer.echo(f"\n{_diff_text(result, old.version, new.version)}")
            results.append(result)
    except VersionError as error:
        raise typer.BadParameter(f"{error}; run `gdocs ingest` and `gdocs index` first") from None
    except (DocumentsChangedError, ProviderError) as error:
        _fail(error)
    typer.echo(f"\n{_totals_text(results, model or AgentSettings().agent_model)}")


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
    text = f"status: {answer.status}\n\nanswer:\n{_marked(answer.answer_text)}\n"
    if answer.claims:
        text += "\n" + "\n".join(_claim_lines(answer)) + "\n"
    if answer.validation is not None and answer.validation.dropped_claims:
        text += f"\n{_dropped_line(answer.validation.dropped_claims)}\n"
    return f"{text}\n{_cost_line(_usage_of([answer]), answer.model_id)}"


def _claim_lines(answer: Answer, marked: Collection[Citation] = (), mark: str = "") -> list[str]:
    """The claims with their citations; `mark` is added to the citations that are in `marked`."""
    sides = answer.conflict or ()
    lines: list[str] = []
    for rank, claim in enumerate(answer.claims, 1):
        lines.append(f"{rank}. {_one_line(claim.text)}")
        for citation in claim.citations:
            conflict = ", one side of the conflict" if citation in sides else ""
            lines.append(
                f"   {citation.doc_version}, page {citation.page},"
                f" {citation.section_id}{conflict}{mark if citation in marked else ''}"
            )
            lines.append(_marked(citation.quote))
    return lines


def _usage_of(answers: Iterable[Answer]) -> Usage:
    usages = [answer.usage for answer in answers]
    return Usage(
        input_tokens=sum(usage.input_tokens for usage in usages),
        output_tokens=sum(usage.output_tokens for usage in usages),
        latency_ms=sum(usage.latency_ms for usage in usages),
    )


def _cost_line(usage: Usage, model_id: str) -> str:
    return (
        f"{usage.input_tokens} input and {usage.output_tokens} output tokens,"
        f" {usage.latency_ms / 1000:.1f} s, {model_id}"
    )


def _sections_text(old: Document, new: Document, changes: Sequence[SectionChange]) -> str:
    total = len({section.section_id for section in (*old.sections, *new.sections)})
    versions = f"{_one_line(old.version)} to {_one_line(new.version)}"
    head = f"{versions}: {len(changes)} of {total} sections differ"
    if not changes:
        return head
    lines = [f"{change.kind:<9}{_one_line(change.section_id)}" for change in changes]
    return "\n".join([head, "", *lines])


def _chosen_line(chosen: Sequence[tuple[DiffQuestion, Group]], total: int) -> str:
    affected = sum(group == "affected" for _, group in chosen)
    return (
        f"questions: {affected} about these sections, and {len(chosen) - affected} of the"
        f" {total - affected} others as a control"
    )


def _diff_text(result: AnswerDiff, old: str, new: str) -> str:
    question = result.question
    head = f"{_one_line(question.id)} {result.outcome}: {_one_line(question.question)}"
    if result.error is not None:
        return f"{head}\n   {_one_line(result.error)}"
    if result.outcome == "unchanged" or result.old is None or result.new is None:
        return head
    return "\n\n".join(
        [
            head,
            _side_text(old, result.old, result.gone, f", not the same in {_one_line(new)}"),
            _side_text(new, result.new, result.added, f", not the same in {_one_line(old)}"),
        ]
    )


def _side_text(version: str, answer: Answer, marked: Collection[Citation], mark: str) -> str:
    head = f"{_one_line(version)}: {answer.status}"
    lines = [head, _marked(answer.answer_text), *_claim_lines(answer, marked, mark)]
    return "\n".join(lines)


def _totals_text(results: Sequence[AnswerDiff], model_id: str) -> str:
    """`model_id` is the agent model. The cost is that of the answers that exist."""
    outcomes = Counter(result.outcome for result in results)
    control = [result for result in results if result.group == "control"]
    changed = sum(result.outcome == "changed" for result in control)
    answers = [a for result in results for a in (result.old, result.new) if a is not None]
    counts = ", ".join(f"{name} {outcomes[name]}" for name in get_args(Outcome))
    return (
        f"{counts}\ncontrol questions: changed {changed} of {len(control)}\n"
        f"{_cost_line(_usage_of(answers), model_id)}"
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
