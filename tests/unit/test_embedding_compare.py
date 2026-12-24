"""The embedding spike's truth and scores; no model is called."""

import pytest

from grounded_docs.ingest.pdf import PdfSource
from tools.corpus.questions import load_questions
from tools.corpus.render import BUILD_DIR
from tools.spikes.embedding_compare import (
    CHOSEN,
    CHUNKERS,
    GEMMA,
    SETUPS,
    gold_questions,
    gold_texts,
    interval,
    mean,
    model_input,
    rank_texts,
    score,
)
from tools.spikes.parser_compare import norm


def test_score_counts_the_gold_facts_up_to_each_cutoff() -> None:
    ranked = ["other", "has fact A", "other", "has fact B", "has fact A"]
    assert score(ranked, ["fact A", "fact B"]) == {
        "recall@1": 0.0,
        "recall@3": 0.5,
        "recall@5": 1.0,
        "MRR": 0.5,
    }


def test_score_of_a_fact_that_no_chunk_holds() -> None:
    assert set(score(["other"], ["fact A"]).values()) == {0.0}
    assert score(["has fact A"], ["fact A", "fact B"])["recall@5"] == 0.5


def test_rank_is_by_similarity_and_keeps_the_order_of_ties() -> None:
    vectors = [[0.0, 1.0], [1.0, 0.0], [0.0, 1.0]]
    assert rank_texts([0.0, 1.0], vectors, ["a", "b", "c"]) == ["a", "c", "b"]


def test_mean() -> None:
    assert mean([{"x": 1.0}, {"x": 0.0}]) == {"x": 0.5}


def test_interval_holds_the_mean_and_is_a_point_without_spread() -> None:
    low, high = interval([0.0, 1.0] * 20)
    assert 0.3 < low < 0.5 < high < 0.7
    assert interval([0.25] * 10) == (0.25, 0.25)


def test_a_title_replaces_the_heading_prefix_of_a_section_chunk() -> None:
    chunk = CHUNKERS["section"](PdfSource(BUILD_DIR / "docs-v1.pdf", "v1").load())[0]
    title = " > ".join(chunk.heading_path)
    assert model_input(SETUPS[CHOSEN], chunk) == f"search_document: {chunk.text}"
    titled = model_input(SETUPS[f"{GEMMA} with titles"], chunk)
    assert titled.startswith(f"title: {title} | text: ")
    assert titled.count(title) == 1


def test_no_holdout_question_is_used() -> None:
    holdout = {q.text for q in load_questions().questions if q.holdout}
    used = gold_questions(gold_texts())
    assert used and not holdout & used.keys()


@pytest.mark.parametrize("name", CHUNKERS)
def test_every_gold_fact_can_be_found(name: str) -> None:
    chunks = CHUNKERS[name](PdfSource(BUILD_DIR / "docs-v1.pdf", "v1").load())
    texts = [norm(chunk.text) for chunk in chunks]
    gold = {fact for facts in gold_questions(gold_texts()).values() for fact in facts}
    assert [fact for fact in gold if not any(fact in text for text in texts)] == []
