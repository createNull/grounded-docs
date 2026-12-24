import pytest

from grounded_docs.retrieval.search import RRF_CONSTANT, fuse


def test_each_ranking_adds_one_over_constant_plus_rank() -> None:
    fused = fuse([["a", "b", "c"], ["c", "a", "d"]])

    assert RRF_CONSTANT == 60
    assert list(fused) == ["a", "c", "b", "d"]
    assert fused == pytest.approx(
        {"a": 1 / 61 + 1 / 62, "c": 1 / 63 + 1 / 61, "b": 1 / 62, "d": 1 / 63}
    )


def test_an_empty_ranking_adds_nothing() -> None:
    assert fuse([["a", "b"], []]) == pytest.approx({"a": 1 / 61, "b": 1 / 62})
    assert fuse([[], []]) == {}


def test_a_tie_is_won_by_the_first_ranking() -> None:
    assert list(fuse([["z", "a"], ["a", "z"]])) == ["z", "a"]
    assert list(fuse([["z"], ["a"]])) == ["z", "a"]
    assert list(fuse([["a"], ["z"]])) == ["a", "z"]


def test_the_constant_changes_the_order() -> None:
    # "once" is first in one ranking; "twice" is fourth in both.
    rankings = [["once", "p", "q", "twice"], ["r", "s", "t", "twice"]]

    small, large = fuse(rankings, 1), fuse(rankings, 60)

    assert small["once"] == pytest.approx(1 / 2)
    assert small["twice"] == pytest.approx(1 / 5 + 1 / 5)
    assert large["twice"] == pytest.approx(1 / 64 + 1 / 64)
    assert list(small).index("once") < list(small).index("twice")
    assert list(large).index("twice") < list(large).index("once")
