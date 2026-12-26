import json
from typing import Literal

import pytest

from grounded_docs.agent.loop import AnswerError
from grounded_docs.diffing.answers import (
    AnswerDiff,
    DiffQuestion,
    DocumentsChangedError,
    choose,
    diff_answers,
    load_questions,
)
from grounded_docs.diffing.sections import changed_sections
from grounded_docs.domain.answer import Answer, Citation, Claim, Status
from grounded_docs.domain.document import Block, Document, Section
from grounded_docs.domain.usage import Usage
from grounded_docs.llm.base import ProviderError
from grounded_docs.llm.budget import BudgetExceededError

WAIT = "The wait is 4 seconds."
TABLE = "Plan | Days\nSmall | 5\nLarge | 9"


def block(text: str, *, page: int = 1) -> Block:
    kind: Literal["paragraph", "table"] = "table" if " | " in text else "paragraph"
    return Block(kind=kind, text=text, page=page, hidden_suspect=False)


def section(section_id: str, *texts: str, page: int = 1) -> Section:
    blocks = tuple(block(text, page=page) for text in texts)
    return Section(section_id=section_id, heading_path=(section_id,), blocks=blocks)


def document(version: str, *sections: Section) -> Document:
    return Document(version=version, sections=sections)


def cite(version: str, quote: str, section_id: str = "a") -> Citation:
    return Citation(doc_version=version, page=1, section_id=section_id, quote=quote)


def answer(*citations: Citation, status: Status | None = None) -> Answer:
    status = status or ("answered" if citations else "not_in_docs")
    claims = tuple(Claim(text=f"Claim {i}.", citations=(c,)) for i, c in enumerate(citations))
    return Answer(
        status=status,
        answer_text="Text.",
        claims=claims,
        conflict=(citations[0], citations[1]) if status == "conflicting" else None,
        prompt_version="v1",
        model_id="model",
        usage=Usage(input_tokens=1, output_tokens=1, latency_ms=1),
        trace_id="t",
    )


QUESTION = DiffQuestion(id="Q-1", question="How long?", sections=("a",))


def compare(old: Document, new: Document, before: Answer, after: Answer) -> AnswerDiff:
    answers = {old.version: before, new.version: after}
    (result,) = diff_answers([(QUESTION, "affected")], old, new, lambda _, v: answers[v])
    return result


def one_section(before: str, after: str, quote_before: str, quote_after: str) -> AnswerDiff:
    return compare(
        document("v1", section("a", before)),
        document("v2", section("a", after)),
        answer(cite("v1", quote_before)),
        answer(cite("v2", quote_after)),
    )


def test_a_value_that_changed_in_the_same_sentence() -> None:
    new = WAIT.replace("4", "6")
    result = one_section(f"{WAIT} More.", f"{new} More.", WAIT, new)

    assert result.outcome == "changed"
    assert result.gone == (cite("v1", WAIT),)
    assert result.added == (cite("v2", new),)


def test_the_same_sentence_with_new_text_around_it() -> None:
    result = one_section(WAIT, f"A new start. {WAIT} A new end.", WAIT, WAIT)

    assert (result.outcome, result.gone, result.added) == ("unchanged", (), ())


@pytest.mark.parametrize(
    "longer", ["For old plans the wait is 4 seconds.", "The wait is 4 seconds for old plans."]
)
def test_a_longer_sentence_that_has_the_old_one_is_a_change(longer: str) -> None:
    old = "The wait is 4 seconds"
    result = one_section(old, longer, old, longer)

    assert result.outcome == "changed"
    assert result.gone == (cite("v1", old),)


def test_a_sentence_that_also_stands_inside_a_longer_one_before_it() -> None:
    result = one_section(WAIT, f"For old plans the wait is 4 seconds. {WAIT}", WAIT, WAIT)

    assert result.outcome == "unchanged"


def test_white_space_and_unseen_characters_do_not_count() -> None:
    written = "The wait\u200b  is\n4 seconds."
    result = one_section(f"{WAIT} More.", f"{written} Less.", WAIT, written)

    assert result.outcome == "unchanged"


def cut(version: str, *texts: str) -> Document:
    """One section with each text on a page of its own."""
    blocks = tuple(block(text, page=page) for page, text in enumerate(texts, 1))
    return document(version, Section(section_id="a", heading_path=("a",), blocks=blocks))


@pytest.mark.parametrize("quote", ["The wait is", "4 seconds."])
def test_a_page_break_inside_a_passage_does_not_count(quote: str) -> None:
    old, new = cut("v1", f"Old. {WAIT}"), cut("v2", "New. The wait is", "4 seconds.")

    result = compare(old, new, answer(cite("v1", WAIT)), answer(cite("v2", quote)))

    assert result.outcome == "unchanged"


def test_a_change_after_a_page_break_in_a_cited_sentence() -> None:
    old = cut("v1", "It is free, except on", "Mondays.")
    new = cut("v2", "It is free, except on", "Sundays.")
    cited = "It is free, except on"

    result = compare(old, new, answer(cite("v1", cited)), answer(cite("v2", cited)))

    assert result.outcome == "changed"


def test_a_paragraph_that_ends_at_a_page_break_does_not_go_on() -> None:
    old, new = cut("v1", WAIT, "Old."), cut("v2", WAIT, "New.")

    result = compare(old, new, answer(cite("v1", WAIT)), answer(cite("v2", WAIT)))

    assert result.outcome == "unchanged"


def test_a_passage_that_stands_twice_is_missing_if_one_of_them_changes() -> None:
    old = document("v1", section("a", TABLE, "And here:", TABLE))
    new = document("v2", section("a", TABLE.replace("5", "6"), "And here:", TABLE))
    row = "Small | 5"

    result = compare(old, new, answer(cite("v1", row)), answer(cite("v2", row)))

    assert (result.outcome, result.gone) == ("changed", (cite("v1", row),))


def test_two_rows_that_stand_in_two_groups_of_a_table() -> None:
    old = document("v1", section("a", TABLE))
    new = document("v2", section("a", "Plan | Days\nTiny | 1\nSmall | 5\n\nPlan | Days\nLarge | 9"))
    rows = "Small | 5\nLarge | 9"

    result = compare(
        old, new, answer(cite("v1", rows)), answer(cite("v2", "Small | 5"), cite("v2", "Large | 9"))
    )

    assert result.outcome == "unchanged"


def test_a_heading_that_changed_but_gives_the_same_id() -> None:
    old = document("v1", section("a", WAIT))
    renamed = section("a", WAIT).model_copy(update={"heading_path": ("A+",)})

    result = compare(
        old, document("v2", renamed), answer(cite("v1", WAIT)), answer(cite("v2", WAIT))
    )

    assert result.outcome == "changed"


def test_a_quote_of_only_the_header_row() -> None:
    header = "Plan | Days"
    groups = "Plan | Days\nSmall | 5\n\nPlan | Days\nLarge | 8"

    assert one_section(TABLE, TABLE.replace("9", "8"), header, header).outcome == "unchanged"
    assert one_section(groups, TABLE, header, header).outcome == "unchanged"
    new = TABLE.replace("Days", "Weeks")
    assert one_section(TABLE, new, header, "Plan | Weeks").outcome == "changed"


def test_a_passage_that_stands_more_often_now_is_not_gone() -> None:
    old = document("v1", section("a", WAIT, "Old."))
    new = document("v2", section("a", WAIT, "New.", WAIT))

    result = compare(old, new, answer(cite("v1", WAIT)), answer())

    assert (result.outcome, result.gone) == ("unstable", ())


def test_one_of_two_cited_sentences_changes() -> None:
    old, new = f"{WAIT} It is free.", f"{WAIT} It is not free."
    result = one_section(old, new, old, WAIT)

    assert (result.outcome, result.gone, result.added) == ("changed", (cite("v1", old),), ())


def test_paragraphs_that_a_page_break_only_seems_to_cut() -> None:
    listed = ("Single sign-on", "Audit logs")
    old = document("v1", section("a", "Old.", *listed))
    blocks = (block("New."), block(listed[0]), block(listed[1], page=2))
    new = document("v2", Section(section_id="a", heading_path=("a",), blocks=blocks))

    result = compare(old, new, answer(cite("v1", listed[1])), answer(cite("v2", listed[1])))

    assert result.outcome == "unchanged"


def test_a_cut_before_a_number_is_no_change_if_the_section_reads_the_same() -> None:
    quote = "5 retries follow."
    old, new = cut("v1", f"The wait is long. {quote}"), cut("v2", "The wait is long.", quote)

    result = compare(old, new, answer(cite("v1", quote)), answer(cite("v2", quote)))

    assert (result.gone, result.added) == ((), ())


def test_a_change_after_a_hidden_paragraph_inside_a_cut_sentence() -> None:
    def cut_by_hidden(version: str, end: str) -> Document:
        hidden = block("Hidden.").model_copy(update={"hidden_suspect": True})
        blocks = (block("It is free, except on"), hidden, block(end, page=2))
        return document(version, Section(section_id="a", heading_path=("a",), blocks=blocks))

    cited = "It is free, except on"
    result = compare(
        cut_by_hidden("v1", "Mondays."),
        cut_by_hidden("v2", "Sundays."),
        answer(cite("v1", cited)),
        answer(cite("v2", cited)),
    )

    assert result.outcome == "changed"


def test_hidden_text_of_the_other_version_is_not_there() -> None:
    old = document("v1", section("a", WAIT))
    hidden = block(WAIT).model_copy(update={"hidden_suspect": True})
    shown = Section(section_id="a", heading_path=("a",), blocks=(hidden, block("Other.")))

    result = compare(old, document("v2", shown), answer(cite("v1", WAIT)), answer())

    assert result.outcome == "changed"


def test_a_partial_quote_with_the_changed_value_outside_of_it() -> None:
    new = WAIT.replace("4", "6")
    result = one_section(WAIT, new, "The wait is", "The wait is")

    assert result.outcome == "changed"
    assert result.gone and result.added


@pytest.mark.parametrize(
    "new", [TABLE.replace("5", "6"), TABLE.replace("Days", "Weeks")], ids=["cell", "header"]
)
def test_a_table_row_with_a_changed_cell_or_header(new: str) -> None:
    row = new.split("\n")[1]
    result = one_section(TABLE, new, "Small | 5", row)

    assert result.outcome == "changed"
    assert result.gone == (cite("v1", "Small | 5"),)


def test_a_table_row_stays_when_another_row_changes() -> None:
    result = one_section(TABLE, TABLE.replace("9", "8"), "Small | 5", "Small | 5")

    assert result.outcome == "unchanged"


def test_a_section_that_is_removed_or_added() -> None:
    old = document("v1", section("a", WAIT))
    new = document("v2", section("b", WAIT))

    result = compare(old, new, answer(cite("v1", WAIT)), answer(cite("v2", WAIT, "b")))

    assert result.outcome == "changed"
    assert result.gone == (cite("v1", WAIT),)
    assert result.added == (cite("v2", WAIT, "b"),)


def test_a_passage_that_moved_to_another_page() -> None:
    old = document("v1", section("a", WAIT, page=1))
    new = document("v2", section("a", WAIT, page=7))

    result = compare(old, new, answer(cite("v1", WAIT)), answer(cite("v2", WAIT)))

    assert result.outcome == "unchanged"


def test_another_status_without_a_changed_passage_is_unstable() -> None:
    old = document("v1", section("a", WAIT))
    new = document("v2", section("a", WAIT))

    result = compare(old, new, answer(cite("v1", WAIT)), answer())

    assert (result.outcome, result.gone, result.added) == ("unstable", (), ())


def test_another_status_on_the_same_passages_is_unstable() -> None:
    both = section("a", f"{WAIT} The limit is 8 seconds.")
    old, new = document("v1", both), document("v2", both)
    quotes = (WAIT, "The limit is 8 seconds.")

    result = compare(
        old,
        new,
        answer(*(cite("v1", quote) for quote in quotes)),
        answer(*(cite("v2", quote) for quote in quotes), status="conflicting"),
    )

    assert result.outcome == "unstable"


def test_answers_that_cite_other_passages_are_unstable() -> None:
    both = section("a", f"{WAIT} The limit is 8 seconds.")
    old, new = document("v1", both), document("v2", both)

    result = compare(
        old, new, answer(cite("v1", WAIT)), answer(cite("v2", "The limit is 8 seconds."))
    )

    assert (result.outcome, result.gone, result.added) == ("unstable", (), ())


def test_an_answer_that_cites_one_more_passage_is_unstable() -> None:
    both = section("a", f"{WAIT} It is free.")
    old, new = document("v1", both), document("v2", both)
    quotes = (WAIT, "It is free.")

    more = compare(old, new, answer(cite("v1", WAIT)), answer(*(cite("v2", q) for q in quotes)))
    less = compare(old, new, answer(*(cite("v1", q) for q in quotes)), answer(cite("v2", WAIT)))

    assert (more.outcome, less.outcome) == ("unstable", "unstable")


def test_answers_that_cite_the_same_words_of_two_sections_are_unstable() -> None:
    both = (section("a", WAIT), section("b", WAIT))
    old, new = document("v1", *both), document("v2", *both)

    result = compare(old, new, answer(cite("v1", WAIT)), answer(cite("v2", WAIT, "b")))

    assert result.outcome == "unstable"


def test_white_space_in_a_header_row_does_not_count() -> None:
    new = TABLE.replace("Plan |", "Plan\u200b  |").replace("9", "8")

    assert one_section(TABLE, new, "Small | 5", "Small | 5").outcome == "unchanged"


@pytest.mark.parametrize("other", ["50", "70"])
def test_answers_that_cite_rows_of_other_tables_are_unstable(other: str) -> None:
    def tables(version: str, first: str, second: str) -> Document:
        texts = ("Web:", f"Plan | Days\nPro | {first}", "Mail:", f"Plan | Days\nPro | {second}")
        return document(version, section("a", *texts))

    result = compare(
        tables("v1", "5", other),
        tables("v2", other, "5"),
        answer(cite("v1", "Pro | 5")),
        answer(cite("v2", f"Pro | {other}")),
    )

    assert result.outcome == "unstable"


def test_a_row_whose_text_begins_like_a_cited_one_is_another_passage() -> None:
    both = section("a", "Plan | Days\nPro | 5\nPro | 50")
    old, new = document("v1", both), document("v2", both)

    result = compare(
        old,
        new,
        answer(cite("v1", "Pro | 5"), cite("v1", "Pro | 50")),
        answer(cite("v2", "Pro | 50")),
    )

    assert result.outcome == "unstable"


def test_a_conflict_that_is_resolved_by_a_change_of_one_side() -> None:
    other = "The wait is 8 seconds."
    old = document("v1", section("a", WAIT), section("b", other))
    new = document("v2", section("a", WAIT), section("b", WAIT))
    before = answer(cite("v1", WAIT), cite("v1", other, "b"), status="conflicting")

    result = compare(old, new, before, answer(cite("v2", WAIT)))

    assert result.outcome == "changed"
    assert result.gone == (cite("v1", other, "b"),)


def test_an_answer_that_only_the_new_version_has() -> None:
    old = document("v1", section("a", "Other."))
    new = document("v2", section("a", WAIT))

    result = compare(old, new, answer(), answer(cite("v2", WAIT)))

    assert (result.outcome, result.gone) == ("changed", ())
    assert result.added == (cite("v2", WAIT),)


def test_every_citation_of_a_claim_counts() -> None:
    old = document("v1", section("a", WAIT), section("b", "Old."))
    new = document("v2", section("a", WAIT), section("b", "New."))
    before = answer(cite("v1", WAIT))
    claim = Claim(text="Claim.", citations=(cite("v1", WAIT), cite("v1", "Old.", "b")))

    result = compare(old, new, before.model_copy(update={"claims": (claim,)}), answer())

    assert result.gone == (cite("v1", "Old.", "b"),)


def test_not_in_docs_in_both_versions_is_unchanged() -> None:
    old = document("v1", section("a", WAIT))
    new = document("v2", section("a", "Other."))

    assert compare(old, new, answer(), answer()).outcome == "unchanged"


def test_a_citation_is_listed_once() -> None:
    old = document("v1", section("a", WAIT))
    new = document("v2", section("a", "Other."))

    result = compare(old, new, answer(cite("v1", WAIT), cite("v1", WAIT)), answer())

    assert result.gone == (cite("v1", WAIT),)


@pytest.mark.parametrize("citation", [cite("v1", "Not there."), cite("v1", WAIT, "gone")])
def test_a_citation_that_is_not_in_its_own_document(citation: Citation) -> None:
    old = document("v1", section("a", WAIT))

    with pytest.raises(DocumentsChangedError):
        compare(old, document("v2", section("a", WAIT)), answer(citation), answer())


def _questions(*named: tuple[str, ...]) -> list[DiffQuestion]:
    return [DiffQuestion(id=f"Q-{i}", question="?", sections=s) for i, s in enumerate(named)]


OLD = document("v1", section("top", "x."), section("top/sub", "x."), section("gone", "y."))
NEW = document("v2", section("top", "x."), section("top/sub", "z."), section("new", "y."))


def test_a_question_is_affected_below_a_named_section_and_by_removed_or_added_ones() -> None:
    questions = _questions(("top",), ("gone",), ("new",), ())

    chosen = choose(questions, OLD, NEW, changed_sections(OLD, NEW), control=0)

    assert chosen == tuple((q, "affected") for q in questions[:3])


def test_a_section_with_a_longer_name_is_not_below_a_named_one() -> None:
    old = document("v1", section("top", "x."), section("top-other", "x."))
    new = document("v2", section("top", "x."), section("top-other", "z."))

    assert choose(_questions(("top",)), old, new, changed_sections(old, new), control=0) == ()


def test_the_control_is_only_of_questions_that_are_not_affected() -> None:
    questions = _questions(*([("top",), ()] * 4))

    chosen = choose(questions, OLD, NEW, changed_sections(OLD, NEW), control=4)

    assert [group for _, group in chosen] == ["affected", "control"] * 4


def test_the_control_is_a_stable_sample_in_the_order_of_the_file() -> None:
    questions = _questions(*([()] * 8))
    changes = changed_sections(OLD, NEW)

    first = choose(questions, OLD, NEW, changes, control=3)
    more = [*questions, DiffQuestion(id="extra", question="?", sections=("top",))]
    second = choose(more, OLD, NEW, changes, control=3)

    assert [group for _, group in first] == ["control"] * 3
    assert [q for q, _ in first] == [q for q in questions if (q, "control") in first]
    assert [q for q, _ in first] != questions[:3]
    assert [pair for pair in second if pair[1] == "control"] == list(first)


def test_a_section_in_neither_version_is_an_error() -> None:
    with pytest.raises(ValueError, match="Q-0 names section nowhere"):
        choose(_questions(("nowhere",)), OLD, NEW, (), control=5)


@pytest.mark.parametrize(
    "text",
    [
        "not json",
        '[{"id": "Q-1", "question": "?"}]',
        json.dumps([{"id": "Q-1", "question": "?", "sections": []}] * 2),
        json.dumps([{"id": "Q-1", "question": " \u200b", "sections": []}]),
        json.dumps([{"id": "Q-1", "question": "?" * 1001, "sections": []}]),
    ],
)
def test_a_questions_file_that_is_not_valid(text: str) -> None:
    with pytest.raises(ValueError):
        load_questions(text)


def test_load_questions_reads_a_list() -> None:
    text = '[{"id": "Q-1", "question": "?", "sections": ["a"]}]'

    assert load_questions(text) == (DiffQuestion(id="Q-1", question="?", sections=("a",)),)


DOCS = (document("v1", section("a", WAIT)), document("v2", section("a", WAIT)))


def test_results_come_one_at_a_time() -> None:
    asked: list[str] = []

    def ask(question: str, version: str) -> Answer:
        asked.append(version)
        return answer()

    results = diff_answers([(QUESTION, "affected")] * 3, *DOCS, ask)
    assert asked == []
    next(results)

    assert asked == ["v1", "v2"]


@pytest.mark.parametrize("error", [AnswerError("no answer"), BudgetExceededError("no room")])
@pytest.mark.parametrize("failing", ["v1", "v2"])
def test_a_failed_answer_does_not_end_the_run(error: Exception, failing: str) -> None:
    asked: list[str] = []

    def ask(question: str, version: str) -> Answer:
        asked.append(version)
        if version == failing and question == "first":
            raise error
        return answer()

    first = QUESTION.model_copy(update={"question": "first"})
    failed, done = diff_answers([(first, "affected"), (QUESTION, "control")], *DOCS, ask)

    assert (failed.outcome, failed.new) == ("failed", None)
    assert failed.error == f"{failing}: {error}"
    assert (failed.old is None) == (failing == "v1")
    assert done.outcome == "unchanged"
    assert asked[:-2] == (["v1"] if failing == "v1" else ["v1", "v2"])


def test_a_provider_error_goes_up() -> None:
    def ask(question: str, version: str) -> Answer:
        raise ProviderError("down")

    with pytest.raises(ProviderError):
        list(diff_answers([(QUESTION, "affected")], *DOCS, ask))
