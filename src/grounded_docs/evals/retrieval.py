"""Measures retrieval: at which rank each configuration finds what answers a question.

A case says what must be found; this module knows no corpus.
"""

import random
from collections.abc import Iterable, Mapping, Sequence
from itertools import accumulate
from typing import Any, get_args

from pydantic import BaseModel, ConfigDict, Field

from grounded_docs.domain.document import Chunk, SearchMode, Strategy
from grounded_docs.retrieval.embedder import Embedder
from grounded_docs.retrieval.search import RRF_CONSTANT, search
from grounded_docs.store.db import Conn

SUITE = "retrieval"
CUTOFFS = (1, 3, 5)
FIRST = 5  # the chunks that a result keeps: the largest cutoff
# Chunk sizes differ between the strategies, so equal k is not equal context. These budgets are
# round numbers near the mean size of the first five chunks of `fixed` and of `section`.
BUDGETS = (2000, 3000)
RESAMPLES = 10_000
STRATEGIES: tuple[Strategy, ...] = get_args(Strategy)
MODES: tuple[SearchMode, ...] = get_args(SearchMode)
CONFIGURATIONS = tuple((strategy, mode) for strategy in STRATEGIES for mode in MODES)

# Fixed before looking at any result: (name, configuration, the one that is subtracted).
Configuration = tuple[Strategy, SearchMode]
COMPARISONS: tuple[tuple[str, Configuration, Configuration], ...] = (
    *(
        (f"{strategy}: hybrid minus {other}", (strategy, "hybrid"), (strategy, other))
        for strategy in STRATEGIES
        for other in ("vector", "keyword")
    ),
    *((f"{mode}: section minus fixed", ("section", mode), ("fixed", mode)) for mode in MODES),
)
COMPARED = {
    "fact recall@5": "fact_recall_at_5",
    f"fact recall in {BUDGETS[0]:,} characters": f"fact_recall_in_{BUDGETS[0]}_chars",
    "fact MRR": "fact_mrr",
}


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class RetrievalCase(_Strict):
    question_id: str
    version: str
    question: str
    type: str
    passages: dict[str, str] = Field(min_length=1)  # what a chunk must hold, by fact ID
    sections: tuple[str, ...] = Field(min_length=1)  # top-level section IDs


class CaseResult(_Strict):
    """What one configuration found for one case. Ranks count from 1; None is not found."""

    case: RetrievalCase
    strategy: Strategy
    mode: SearchMode
    fact_ranks: dict[str, int | None]
    fact_chars: dict[str, int | None]  # the characters of all chunks up to that rank
    section_ranks: dict[str, int | None]
    first_ids: tuple[str, ...]
    first_chars: int


def holds(text: str, passage: str) -> bool:
    """Bounded by whitespace or the ends, so that the row "x | 1" is not found in "x | 10".

    `passage` must have its whitespace normalized already.
    """
    return f" {passage} " in f" {' '.join(text.split())} "


def _first_rank(chunks: Sequence[Chunk], hits: Iterable[bool]) -> int | None:
    """A hidden chunk is never a hit, since no reader can see it, but it keeps its rank."""
    ranked = enumerate(zip(chunks, hits, strict=True), 1)
    return next((rank for rank, (c, hit) in ranked if hit and not c.hidden_suspect), None)


def evaluate(
    case: RetrievalCase, strategy: Strategy, mode: SearchMode, ranked: Sequence[Chunk]
) -> CaseResult:
    """`ranked` is the complete result list, best first."""
    fact_ranks = {
        fact_id: _first_rank(ranked, (holds(c.text, passage) for c in ranked))
        for fact_id, passage in case.passages.items()
    }
    section_ranks = {
        top: _first_rank(ranked, (f"{c.section_id}/".startswith(f"{top}/") for c in ranked))
        for top in case.sections
    }
    chars = list(accumulate(len(c.text) for c in ranked))
    return CaseResult(
        case=case,
        strategy=strategy,
        mode=mode,
        fact_ranks=fact_ranks,
        fact_chars={i: None if rank is None else chars[rank - 1] for i, rank in fact_ranks.items()},
        section_ranks=section_ranks,
        first_ids=tuple(c.id for c in ranked[:FIRST]),
        first_chars=sum(len(c.text) for c in ranked[:FIRST]),
    )


def run_cases(
    conn: Conn,
    embedder: Embedder,
    cases: Sequence[RetrievalCase],
    chunk_counts: Mapping[Strategy, int],
) -> list[CaseResult]:
    """All configurations for cases of one version, whose chunks `chunk_counts` counts."""
    results = []
    for strategy, mode in CONFIGURATIONS:
        for case in cases:
            found = search(
                conn,
                embedder,
                case.question,
                version=case.version,
                strategy=strategy,
                mode=mode,
                k=chunk_counts[strategy],
            )
            results.append(evaluate(case, strategy, mode, [r.chunk for r in found]))
    return results


def _share(found_at: Mapping[str, int | None], limit: int) -> float:
    return sum(at is not None and at <= limit for at in found_at.values()) / len(found_at)


def _scores(prefix: str, ranks: Mapping[str, int | None]) -> dict[str, float]:
    recall = {f"{prefix}_recall_at_{k}": _share(ranks, k) for k in CUTOFFS}
    found = [rank for rank in ranks.values() if rank is not None]
    return recall | {f"{prefix}_mrr": 1 / min(found) if found else 0.0}


def metrics(result: CaseResult) -> dict[str, float]:
    return (
        _scores("fact", result.fact_ranks)
        | {f"fact_recall_in_{n}_chars": _share(result.fact_chars, n) for n in BUDGETS}
        | _scores("section", result.section_ranks)
        | {f"context_chars_at_{FIRST}": result.first_chars}
    )


def _missed(result: CaseResult) -> list[str]:
    """The gold facts that are not in the first chunks."""
    return [i for i, rank in result.fact_ranks.items() if rank is None or rank > FIRST]


def record(
    result: CaseResult, *, run_id: str, git_sha: str, started_at: str, model: str
) -> dict[str, Any]:
    """One line of the results file (schemas/eval-results-v1.schema.json)."""
    case = result.case
    return {
        "schema": "grounded-docs.eval-results/v1",
        "run_id": run_id,
        "git_sha": git_sha,
        "suite": SUITE,
        "variant": f"{result.strategy}-{result.mode}",
        "case_id": f"{case.question_id}/{case.version}",
        "trial": 0,
        "started_at": started_at,
        "metrics": metrics(result),
        "tags": {
            "type": case.type,
            "version": case.version,
            "strategy": result.strategy,
            "mode": result.mode,
            "model": model,
            "split": "dev",
        },
        "artifacts": {
            "question": case.question,
            "first_chunk_ids": list(result.first_ids),
            "missed_fact_ids": _missed(result),
        },
    }


def interval(differences: Sequence[float]) -> tuple[float, float]:
    """95% percentile bootstrap interval of the mean.

    Draws with `random()` only, whose stream is the same in every Python version.
    """
    rng = random.Random(0)
    n = len(differences)
    means = sorted(
        sum(differences[int(rng.random() * n)] for _ in range(n)) / n for _ in range(RESAMPLES)
    )
    return means[int(0.025 * RESAMPLES)], means[int(0.975 * RESAMPLES) - 1]


def in_report_order(results: Sequence[CaseResult]) -> list[CaseResult]:
    return sorted(
        results,
        key=lambda r: (
            r.case.version,
            CONFIGURATIONS.index((r.strategy, r.mode)),
            r.case.question_id,
        ),
    )


# The results of one version by configuration, each list in the order of the question IDs.
_Groups = dict[Configuration, list[CaseResult]]


def _by_version(results: Sequence[CaseResult]) -> dict[str, _Groups]:
    versions: dict[str, _Groups] = {}
    for result in in_report_order(results):
        groups = versions.setdefault(result.case.version, {})
        groups.setdefault((result.strategy, result.mode), []).append(result)
    return versions


def _mean(results: Sequence[CaseResult], name: str) -> float:
    return sum(metrics(result)[name] for result in results) / len(results)


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    lines = [header, ["---"] * len(header), *rows]
    return [f"| {' | '.join(cells)} |" for cells in lines]


def _header(versions: Mapping[str, _Groups], run_id: str, git_sha: str, model: str) -> list[str]:
    counts = []
    for version, groups in versions.items():
        cases = [r.case for r in next(iter(groups.values()))]
        facts = sum(len(case.passages) for case in cases)
        counts.append(f"- {version}: {len(cases)} questions, {facts} gold facts")
    return [
        "# Retrieval eval",
        "",
        f"- Run: `{run_id}`",
        f"- Commit: `{git_sha}`",
        f"- Embedding model: `{model}`",
        f"- RRF constant: {RRF_CONSTANT}",
        *counts,
        "",
        "Holdout questions are not used.",
    ]


def _score_table(groups: _Groups, columns: Mapping[str, str]) -> list[str]:
    """`columns` maps each header to its metric."""
    rows = [
        [f"{strategy}-{mode}", *(f"{_mean(found, name):.3f}" for name in columns.values())]
        for (strategy, mode), found in groups.items()
    ]
    return _table(["configuration", *columns], rows)


def _rank_columns(prefix: str) -> dict[str, str]:
    recall = {f"{prefix} recall@{k}": f"{prefix}_recall_at_{k}" for k in CUTOFFS}
    return recall | {f"{prefix} MRR": f"{prefix}_mrr"}


def _context_table(groups: _Groups) -> list[str]:
    recall = {f"fact recall in {n:,} characters": f"fact_recall_in_{n}_chars" for n in BUDGETS}
    rows = [
        [
            f"{strategy}-{mode}",
            f"{_mean(found, f'context_chars_at_{FIRST}'):,.0f}",
            *(f"{_mean(found, name):.3f}" for name in recall.values()),
        ]
        for (strategy, mode), found in groups.items()
    ]
    header = ["configuration", f"mean characters in the first {FIRST} chunks", *recall]
    return _table(header, rows)


def _difference(first: Sequence[CaseResult], second: Sequence[CaseResult], name: str) -> str:
    """Paired by question: both lists are in the order of the question IDs."""
    differences = [metrics(a)[name] - metrics(b)[name] for a, b in zip(first, second, strict=True)]
    low, high = interval(differences)
    up, down = sum(d > 0 for d in differences), sum(d < 0 for d in differences)
    mean = sum(differences) / len(differences)
    return f"{mean:+.3f} ({low:+.3f} to {high:+.3f}), {up} up, {down} down"


def _differences(groups: _Groups) -> list[str]:
    rows = [
        [title, *(_difference(groups[first], groups[second], m) for m in COMPARED.values())]
        for title, first, second in COMPARISONS
    ]
    return _table(["comparison", *COMPARED], rows)


def _by_type(groups: _Groups) -> list[str]:
    cases = [r.case for r in next(iter(groups.values()))]
    types = sorted({case.type for case in cases})
    header = ["configuration", *(f"{t} ({sum(c.type == t for c in cases)})" for t in types)]
    rows = [
        [
            f"{strategy}-{mode}",
            *(
                f"{_mean([r for r in found if r.case.type == t], 'fact_recall_at_5'):.3f}"
                for t in types
            ),
        ]
        for (strategy, mode), found in groups.items()
    ]
    return _table(header, rows)


def _misses(groups: _Groups) -> list[str]:
    lines = []
    for (strategy, mode), found in groups.items():
        missed = [f"{r.case.question_id}: {', '.join(_missed(r))}" for r in found if _missed(r)]
        lines.append(f"- {strategy}-{mode}: {'; '.join(missed) or 'none'}")
    return lines


def _how_to_read(versions: Mapping[str, _Groups]) -> list[str]:
    cases = {v: [r.case for r in next(iter(g.values()))] for v, g in versions.items()}
    several = "; ".join(
        f"{sum(len(c.sections) > 1 for c in found)} of {len(found)} in {v}"
        for v, found in cases.items()
    )
    lines = [
        "## How to read it",
        "",
        "- A chunk holds a gold fact if its text, with whitespace collapsed, contains the fact's"
        " whole sentence or table row between whitespace or the ends of the text.",
        "- A chunk is under a section if it is in that section or in one below it.",
        "- A hidden_suspect chunk is never a hit, but it keeps its place in the ranking.",
        f"- Recall@1 cannot reach 1: some questions need facts from several sections ({several}),"
        " and no chunk crosses a section.",
    ]
    if len(cases) > 1:
        ids = [{c.question_id for c in found} for found in cases.values()]
        lines.append(
            f"- {', '.join(cases)} are not independent: {len(set.intersection(*ids))}"
            " questions are in all of them."
        )
    lines.append(
        "- Compare the context tables too: at the same number of chunks, larger chunks give the"
        " model more text. Recall in N characters takes whole chunks in the order of their rank"
        " while they fit into N characters."
    )
    lines += [
        "- Every score is a mean over the questions, not over the facts. MRR is 1 / the rank of"
        " the first gold fact that is found, so it does not notice a second fact that is missing.",
        "- Up and down count the questions with a higher or lower score. An interval that rests on"
        " a few questions is less certain than it looks, and one of zero width only says that no"
        " question differs.",
    ]
    return lines


def report(results: Sequence[CaseResult], *, run_id: str, git_sha: str, model: str) -> str:
    """Markdown; the same for the same results in any order."""
    versions = _by_version(results)
    lines = _header(versions, run_id, git_sha, model)
    for version, groups in versions.items():
        lines += ["", f"## Gold facts found, {version}", ""]
        lines += _score_table(groups, _rank_columns("fact"))
        lines += ["", f"## Gold facts found for the same amount of text, {version}", ""]
        lines += _context_table(groups)
        lines += ["", f"## Gold sections found, {version}", ""]
        lines += _score_table(groups, _rank_columns("section"))
    for version, groups in versions.items():
        lines += ["", f"## Paired differences, {version}", ""]
        lines += ["Mean over the questions, with the 95% bootstrap interval.", ""]
        lines += _differences(groups)
    for version, groups in versions.items():
        lines += ["", f"## Fact recall@{FIRST} by question type, {version}", "", *_by_type(groups)]
    for version, groups in versions.items():
        title = f"## Gold facts not in the first {FIRST} chunks, {version}"
        lines += ["", title, "", *_misses(groups)]
    lines += ["", *_how_to_read(versions)]
    return "\n".join(lines) + "\n"
