"""T3.2 spike: compare local embedding models on the corpus, with the facts registry as truth.

Usage: uv run python -m tools.spikes.embedding_compare

Needs Ollama with the models of SETUPS. A chunk counts as a hit only if it holds the gold fact: its
whole sentence, or its table row. Holdout questions are not read (CLAUDE.md rule 7).
"""

import json
import platform
import random
import time
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from grounded_docs.domain.document import BLOCK_SEPARATOR, Chunk, Document
from grounded_docs.ingest.pdf import PdfSource
from grounded_docs.retrieval.chunkers import chunk_fixed, chunk_sections
from tools.corpus.questions import load_questions
from tools.corpus.registry import load_registry
from tools.corpus.render import BUILD_DIR, exists_in, sentence
from tools.spikes.parser_compare import expected_rows, norm

OLLAMA = "http://localhost:11434"
BATCH = 32
CUTOFFS = (1, 3, 5)
RESAMPLES = 10_000

Vector = list[float]


@dataclass(frozen=True)
class Setup:
    """A model, and how its own card says to write a search query and a document."""

    model: str
    query: str
    document: str  # with {title} if the chunk's heading path goes there


GEMMA = "embeddinggemma-2:270m"
GEMMA_QUERY = "task: search result | query: {}"
QWEN_QUERY = (
    "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:{}"
)
CHOSEN = "nomic-embed-text:v1.5"
SETUPS = {
    CHOSEN: Setup(CHOSEN, "search_query: {}", "search_document: {text}"),
    GEMMA: Setup(GEMMA, GEMMA_QUERY, "title: none | text: {text}"),
    f"{GEMMA} with titles": Setup(GEMMA, GEMMA_QUERY, "title: {title} | text: {text}"),
    "qwen3-embedding:0.6b": Setup("qwen3-embedding:0.6b", QWEN_QUERY, "{text}"),
}
CHUNKERS: dict[str, Callable[[Document], list[Chunk]]] = {
    "fixed": chunk_fixed,
    "section": chunk_sections,
}


# --- truth and scores ---


def gold_texts() -> dict[str, str]:
    """What a chunk must contain to hold a v1 fact, by fact ID."""
    registry = load_registry()
    rows = {fact_id: " | ".join(row) for fact_id, row in expected_rows(registry).items()}
    prose = {
        fact.id: norm(sentence(fact, "v1"))
        for fact in registry.facts
        if fact.kind != "injection" and not fact.in_table and exists_in(fact, "v1")
    }
    return rows | prose


def gold_questions(texts: Mapping[str, str]) -> dict[str, list[str]]:
    """The gold texts of each tuning question that v1 answers, by question text."""
    return {
        question.text: [texts[i] for i in question.gold_fact_ids]
        for question in load_questions().questions
        if not question.holdout
        and question.gold_fact_ids
        and all(i in texts for i in question.gold_fact_ids)
    }


def score(ranked: Sequence[str], gold: Sequence[str]) -> dict[str, float]:
    """`ranked` holds the normalized chunk texts, best first."""
    ranks = [
        next((rank for rank, text in enumerate(ranked, 1) if fact in text), None) for fact in gold
    ]
    found = [rank for rank in ranks if rank is not None]
    recall = {f"recall@{k}": sum(rank <= k for rank in found) / len(gold) for k in CUTOFFS}
    return recall | {"MRR": 1 / min(found) if found else 0.0}


def rank_texts(query: Vector, vectors: Sequence[Vector], texts: Sequence[str]) -> list[str]:
    """By cosine similarity, which is the dot product of Ollama's unit-length vectors."""
    scores = [sum(a * b for a, b in zip(query, vector, strict=True)) for vector in vectors]
    return [texts[i] for i in sorted(range(len(texts)), key=lambda i: (-scores[i], i))]


def interval(differences: Sequence[float]) -> tuple[float, float]:
    """95% bootstrap interval of the mean of per-question differences between two models."""
    rng = random.Random(0)
    n = len(differences)
    means = sorted(
        sum(differences[int(rng.random() * n)] for _ in range(n)) / n for _ in range(RESAMPLES)
    )
    return means[int(0.025 * RESAMPLES)], means[int(0.975 * RESAMPLES) - 1]


def mean(rows: Sequence[Mapping[str, float]]) -> dict[str, float]:
    return {name: sum(row[name] for row in rows) / len(rows) for name in rows[0]}


def model_input(setup: Setup, chunk: Chunk) -> str:
    title = " > ".join(chunk.heading_path)
    text = chunk.text
    if "{title}" in setup.document:  # do not give the heading twice
        text = text.removeprefix(title + BLOCK_SEPARATOR)
    return setup.document.format(title=title, text=text)


# --- Ollama ---


def call(path: str, payload: Mapping[str, Any] | None = None) -> Any:
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(OLLAMA + path, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=300) as response:
        return json.load(response)


def embed(model: str, texts: Sequence[str]) -> tuple[list[Vector], int]:
    """The vectors and the number of tokens read; an input over the context limit is an error."""
    vectors: list[Vector] = []
    tokens = 0
    for start in range(0, len(texts), BATCH):
        batch = list(texts[start : start + BATCH])
        result = call("/api/embed", {"model": model, "input": batch, "truncate": False})
        vectors += result["embeddings"]
        tokens += result["prompt_eval_count"]
    return vectors, tokens


def measure(
    setup: Setup, documents: Mapping[str, Document], gold: Mapping[str, list[str]]
) -> tuple[dict[str, str], dict[str, list[float]]]:
    """One column of the report, and the MRR of each question by strategy."""
    made = {
        (version, name): chunker(document)
        for version, document in documents.items()
        for name, chunker in CHUNKERS.items()
    }
    inputs = [model_input(setup, chunk) for chunks in made.values() for chunk in chunks]
    model = setup.model
    embed(model, inputs[:1])  # loads the model, which is not part of the time
    seconds = []
    for _ in range(2):  # other programs on the machine change the time
        start = time.perf_counter()
        vectors, _ = embed(model, inputs)
        seconds.append(time.perf_counter() - start)
    longest = max(embed(model, [text])[1] for text in inputs)
    questions, _ = embed(model, [setup.query.format(text) for text in gold])

    details = call("/api/show", {"model": model})["details"]
    column = {
        "number format": details["quantization_level"],
        "vector length": str(len(vectors[0])),
        "chunks embedded (v1 and v2, both strategies)": str(len(inputs)),
        "first pass over all chunks (s)": f"{seconds[0]:.1f}",
        "second pass over all chunks (s)": f"{seconds[1]:.1f}",
        "longest chunk (model tokens)": str(longest),
    }
    mrr: dict[str, list[float]] = {}
    offset = 0
    for (version, name), chunks in made.items():
        own = vectors[offset : offset + len(chunks)]
        offset += len(chunks)
        if version != "v1":  # the gold labels are those of v1
            continue
        texts = [chunk.text for chunk in chunks]
        rows = [
            score([norm(text) for text in rank_texts(query, own, texts)], facts)
            for query, facts in zip(questions, gold.values(), strict=True)
        ]
        column |= {f"{name}: {metric}": f"{value:.3f}" for metric, value in mean(rows).items()}
        mrr[name] = [row["MRR"] for row in rows]
    return column, mrr


def markdown_report(columns: Mapping[str, Mapping[str, str]]) -> str:
    names = list(columns)
    lines = [f"| Metric | {' | '.join(f'`{n}`' for n in names)} |", "|---" * (len(names) + 1) + "|"]
    for metric in columns[names[0]]:
        lines.append(f"| {metric} | {' | '.join(columns[n][metric] for n in names)} |")
    return "\n".join(lines)


def main() -> None:
    documents = {v: PdfSource(BUILD_DIR / f"docs-{v}.pdf", v).load() for v in ("v1", "v2")}
    gold = gold_questions(gold_texts())
    columns: dict[str, dict[str, str]] = {}
    mrr: dict[str, dict[str, list[float]]] = {}
    for name, setup in SETUPS.items():
        columns[name], mrr[name] = measure(setup, documents, gold)
    facts = sum(len(texts) for texts in gold.values())
    print(f"Machine: {platform.platform()}; Ollama {call('/api/version')['version']}")
    print(f"Questions: {len(gold)} without holdout, with {facts} gold facts, searched in v1\n")
    print(markdown_report(columns))
    print(
        f"\nMRR of `{CHOSEN}` minus another, with the 95% bootstrap interval over the questions:\n"
    )
    for other in list(SETUPS)[1:]:
        for strategy in CHUNKERS:
            pairs = zip(mrr[CHOSEN][strategy], mrr[other][strategy], strict=True)
            differences = [a - b for a, b in pairs]
            low, high = interval(differences)
            average = sum(differences) / len(differences)
            print(f"- {strategy}, minus `{other}`: {average:+.3f} ({low:+.3f} to {high:+.3f})")


if __name__ == "__main__":
    main()
