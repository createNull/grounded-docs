import math

import pytest

from grounded_docs.retrieval.embedder import DIMENSION
from tests.fakes import FakeEmbedder


def test_fake_vectors_are_repeatable_unit_vectors_and_alike_for_common_words() -> None:
    texts = ["the retry limit", "retry limit", "something else entirely"]
    first, near, far = FakeEmbedder().embed(texts)

    assert FakeEmbedder().embed(texts) == [first, near, far]
    assert len(first) == DIMENSION
    assert math.hypot(*first) == pytest.approx(1.0)
    assert math.sumprod(first, near) > math.sumprod(first, far)
