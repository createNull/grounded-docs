"""The real embedding model. Needs Ollama with `MODEL_ID` pulled."""

import math

import pytest

from grounded_docs.llm.adapters.ollama import OllamaEmbedder
from grounded_docs.llm.base import ProviderError
from grounded_docs.retrieval.embedder import DIMENSION, DOCUMENT_PREFIX, MODEL_ID, QUERY_PREFIX

pytestmark = pytest.mark.live


def test_the_model_returns_unit_vectors_that_rank_the_answer_first() -> None:
    tokens: list[int] = []

    question, answer, other = OllamaEmbedder(MODEL_ID, on_tokens=tokens.append).embed(
        [
            QUERY_PREFIX + "How long are log files kept?",
            DOCUMENT_PREFIX + "Log files are deleted after a fixed retention period.",
            DOCUMENT_PREFIX + "The office kitchen is cleaned on Fridays.",
        ]
    )

    for vector in (question, answer, other):
        assert len(vector) == DIMENSION
        assert math.hypot(*vector) == pytest.approx(1.0, abs=1e-5)
    assert math.sumprod(question, answer) > math.sumprod(question, other)
    assert sum(tokens) > 0


def test_a_text_over_the_input_limit_is_refused_and_not_cut() -> None:
    with pytest.raises(ProviderError, match="status"):
        OllamaEmbedder(MODEL_ID).embed([DOCUMENT_PREFIX + "retention " * 5000])
