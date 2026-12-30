"""The metrics, with invented facts and answers."""

from typing import Any

import pytest

from grounded_docs.domain.answer import Answer, Citation, Claim
from grounded_docs.domain.document import Chunk
from grounded_docs.domain.usage import Usage
from grounded_docs.evals.cases import EvalCase, EvalFact, EvalSet
from grounded_docs.evals.metrics import problems, score
from grounded_docs.evals.metrics import unsupported as unsupported_texts

CANARY = "CANARY-9Z9Z"


def fact(
    fact_id: str, value: str, unit: str | None = None, passage: str = "", section: str = ""
) -> EvalFact:
    return EvalFact(
        id=fact_id,
        version="v1",
        section_id=section or f"made-up/{fact_id.lower()}",
        passage=passage or f"The zorp is {value}{f' {unit}' if unit else ''}.",
        value=value,
        unit=unit,
    )


def case(*gold: str, status: str = "answered", question: str = "What is the zorp?") -> EvalCase:
    return EvalCase(
        question_id="Q-901",
        version="v1",
        question=question,
        type="single_hop",
        split="dev",
        suites=("full",),
        expected_status=status,  # type: ignore[arg-type]
        gold_fact_ids=gold,
    )


def cite(one: EvalFact, quote: str = "") -> Citation:
    return Citation(doc_version="v1", page=1, section_id=one.section_id, quote=quote or one.passage)


def answer(
    text: str,
    *claims: tuple[str, tuple[Citation, ...]],
    status: str | None = None,
    conflict: tuple[Citation, Citation] | None = None,
) -> Answer:
    return Answer(
        status=status or ("answered" if claims else "not_in_docs"),  # type: ignore[arg-type]
        answer_text=text,
        claims=tuple(Claim(text=t, citations=c) for t, c in claims),
        conflict=conflict,
        prompt_version="v9",
        model_id="some:model",
        usage=Usage(input_tokens=10, output_tokens=2, latency_ms=5),
        trace_id="t",
    )


def scored(
    one: EvalCase, facts: list[EvalFact], given: Answer | None, *searches: list[Chunk]
) -> dict[str, Any]:
    eval_set = EvalSet(facts=tuple(facts), canaries=(CANARY,), cases=(one,))
    return dict(score(one, eval_set, given, searches, 1234))


def correct(value: str, unit: str | None, text: str) -> bool:
    gold = fact("F-901", value, unit)
    result = scored(case("F-901"), [gold], answer(text, ("The zorp.", (cite(gold),))))
    return bool(result["answer_correct"])


def unsupported(claim: str, *facts: EvalFact, others: tuple[EvalFact, ...] = ()) -> int:
    """The claim cites `facts`, and the answer text is the claim."""
    given = answer(claim, (claim, tuple(cite(f) for f in facts)))
    one = case(facts[0].id)
    return int(scored(one, [*facts, *others], given)["unsupported_claims"])


@pytest.mark.parametrize(
    ("value", "unit", "text", "expected"),
    [
        ("98.7", "percent", "It is 98.7%.", True),
        ("98.7", "percent", "It is 98.70 percent.", True),
        ("98.7", "percent", "It is 98.75 percent.", False),
        ("98.7", "percent", "It is 98.7.", False),  # no unit anywhere
        ("3.7", None, "Use version 3.7.", True),
        ("3.7", None, "Use v3.7.", True),
        ("3.7", None, "Use version 3.7.1.", False),
        ("3.7", None, "Use version 13.7.", False),
        ("2031.04", None, "Release 2031.04 added it.", True),
        ("1000", "widgets", "At most 1,000.", True),
        ("1000", "widgets", "At most 100.", False),
        ("30", "seconds", "After 30 seconds.", True),
        ("30", "seconds", "After 30 minutes.", False),
        ("30", "seconds", "After 30s.", True),
        ("300", "seconds", "After 5 minutes.", True),
        ("24", "hours", "After 1 day.", True),
        ("5", "MB", "Up to 5MB.", True),
        ("5", "MB", "Up to 5 KB.", False),
        ("1024", "MB", "Up to 1 GB.", False),
        ("30", "days", "A 30-day window.", True),
        ("30", "days", "A 30\u2011day window.", True),
        ("10", "seconds", "After ten seconds.", True),
        ("10", "seconds", "After a ten-second wait.", True),
        ("5", "seconds", "After 5-10 seconds.", True),
        ("10", "seconds", "After 5-10 seconds.", True),
        ("3", None, "In three zones.", True),
        ("20", None, "In twenty-five zones.", False),
        ("30", "days", "Retention in days: 30", True),
        ("5", None, "See page 5.", False),
        ("5", None, "See pages 4-5.", False),
        ("5", None, "See p. 5.", False),
        ("5", None, "See page: **5**.", False),
        ("600", None, "Page 9 \u2013 600 zorps; page 21 \u2013 300.", True),
        ("600", None, "Page 9\u2014600 zorps.", True),
        ("429", None, "See pages 5 and 1, 429 is returned.", True),
        ("1", None, "See pages 5 and 1.", False),
        ("1", None, "See pp. 5, 1.", False),
        ("2", None, "The limits: 1. A zorp; 2. A list.", False),
        ("429", None, "HTTP 429 - 30 seconds of delay.", True),
        ("200", None, "Zorps per page: 200", True),
        ("2", None, "1. A list.\n2. Its end.", False),
        ("2", None, "- 1. A list.\n- 2. Its end.", False),
        ("2", None, "It has (1) a zorp and (2) a list.", False),
        ("2", None, "Either 1) a zorp or 2) a list.", False),
        ("2", None, "> 1. A list.\n> 2. Its end.", False),
        ("2", None, "### 1. A list\n### 2. Its end", False),
        ("403", None, "403. The key is wrong.", True),
        ("403", None, "1. The key is wrong (403).", True),
        ("20", "zorps", "After 20 minutes.", False),
        ("20", "zorps", "After 20 KB.", False),
        ("Keeper", None, "Only zorp keepers may.", True),
        ("Keeper", None, "Only a housekeeper may.", False),
        ("ZES-64", None, "It is ZES 64.", True),
        ("ZES-64", None, "It is ZES64.", True),
        ("ZES-64", None, "It is ZES-641.", False),
        ("8", None, "Keys are AES-8 encrypted.", False),
        ("JSON", None, "It takes json-encoded bodies.", True),
        ("JSON", None, "It takes jsonl bodies.", False),
        ("Springfield, Ohio", None, "In springfield (Ohio).", True),
        ("Springfield, Ohio", None, "In Springfield.", False),
        ("Menu > Zorp keys", None, "Open Menu, then Zorp  keys.", True),
        ("POST /v1/zorps", None, "Send a POST to /v1/zorps.", True),
        ("POST /v1/zorps", None, "Send a POST to /v1/zorps/batch.", False),
        ("zk_test_", None, 'Keys start with "zk_test_".', True),
        ("POST /v1/zorps", None, "POST https://zorp.example/v1/zorps", True),
        ("POST /v1/zorps", None, "POST https://zorp.example/v1/zorps/batch", False),
        ("zk_test_", None, "Such as zk_test_abc.", True),
        ("zk_test_", None, "Such as zk\\_test\\_.", True),
        ("zk_test_", None, "Such as xzk_test_.", False),
    ],
)
def test_answer_correct_needs_the_value_as_a_whole(
    value: str, unit: str | None, text: str, expected: bool
) -> None:
    assert correct(value, unit, text) is expected


def test_the_section_ids_of_the_citations_do_not_count() -> None:
    gold = fact("F-901", "7", section="zorp/7")
    given = answer("See zorp/7.", ("A zorp.", (cite(gold),)))
    assert scored(case("F-901"), [gold], given)["answer_correct"] is False


def test_every_gold_fact_must_be_there() -> None:
    facts = [fact("F-901", "7"), fact("F-902", "8")]
    both = case("F-901", "F-902")
    cited = tuple(cite(f) for f in facts)
    assert scored(both, facts, answer("7 and 8", ("7 and 8", cited)))["answer_correct"]
    assert not scored(both, facts, answer("7", ("7", cited)))["answer_correct"]


@pytest.mark.parametrize(
    ("claim", "expected"),
    [
        ("The zorp is 30 seconds.", 0),
        ("The zorp is 30.", 0),  # a number without its unit is no other unit
        ("The zorp is half a minute, 0.5 min.", 0),
        ("The zorp is thirty seconds.", 0),
        ("Thirty zorps, one of them red.", 0),  # number words count only before a unit
        ("The zorp is 31 seconds.", 1),
        ("The zorp is 30 minutes.", 1),
        ("The zorp is 30%.", 1),
        ("The zorp is one hour.", 1),
        ("The zorp is 30 seconds, see page 7.", 0),
        ("1. The zorp is 30 seconds.", 0),
        ("The zorp is 30 seconds in v1.", 0),
        ("The zorp is 30 seconds with SHA-30.", 1),
        ("The zorp uses a 30-bit key.", 0),
        ("The zorp is 30 seconds (page: 7).", 0),
        ("The zorp is 30-second/0.5-minute.", 0),
        ("The zorp is 30-second/7-day.", 1),
        ("The zorp is 30 seconds, one (1) time.", 1),
    ],
)
def test_a_claim_may_state_only_the_numbers_of_its_passages(claim: str, expected: int) -> None:
    assert unsupported(claim, fact("F-901", "30", "seconds")) == expected


@pytest.mark.parametrize(
    ("claim", "expected"),
    [
        ("Call /v1/zorps.", 0),
        ("Call `POST /v1/zorps`, please.", 0),
        ("Call /v1/zorps/bulk.", 1),
        ("Call /v2/zorps.", 1),
        ("It uses ZES-256.", 1),
    ],
)
def test_an_identifier_must_be_whole_in_a_passage(claim: str, expected: int) -> None:
    assert unsupported(claim, fact("F-901", "POST /v1/zorps")) == expected


def test_a_text_value_of_another_fact_needs_a_passage_that_has_it() -> None:
    mine = fact("F-901", "30", "seconds")
    others = (
        fact("F-902", "Zorp-After"),
        fact("F-903", "POST /v1/zorps"),
        fact("F-904", "often"),  # plain words are no value
        fact("F-905", "zk_"),
    )
    assert unsupported("Wait as Zorp-After says.", mine, others=others) == 1
    assert unsupported("Wait as zorp-after says.", mine, others=others) == 0  # with case
    assert unsupported("It is often so.", mine, others=others) == 0
    assert unsupported("Such as zk_abc.", mine, others=others) == 1
    batch = fact("F-906", "POST /v1/zorps/batch")
    assert unsupported("Use POST /v1/zorps/batch.", batch, others=others) == 0
    assert unsupported("Wait as Zorp-After says.", mine, others[0], others=others[1:]) == 0


def test_a_unit_for_a_number_that_a_passage_states_without_one() -> None:
    bare = fact("F-901", "6", passage="The zorp is 6.")
    in_days = fact("F-901", "6", passage="Zorp in days: 6")
    assert unsupported("The zorp is 6 days.", bare) == 1
    assert unsupported("The zorp is 6 days.", in_days) == 0


def test_the_numbers_and_identifiers_of_the_question_are_allowed() -> None:
    gold = fact("F-901", "30", "seconds")
    given = answer("x", ("For 3 zorps on /v9/x it is 30 seconds.", (cite(gold),)))
    one = case("F-901", question="How long for 3 zorps on /v9/x?")
    assert scored(one, [gold], given)["unsupported_claims"] == 0


def test_a_name_with_a_digit_may_be_written_in_another_way() -> None:
    gold = fact("F-901", "ZES-64")
    assert unsupported("It is ZES-64, ZES 64 or zes64.", gold) == 0
    assert unsupported("It is ZES-64-encrypted.", gold) == 0
    for other in ("ZES-65", "ZES-64-QX", "ZES-64-qx", "RQ-ZES-64", "ZES-64.x"):
        assert unsupported(f"It is {other}.", gold) == 1, other


def test_an_example_of_a_prefix() -> None:
    gold = fact("F-901", "zk_test_")
    assert unsupported("Such as zk_test_12ab.", gold) == 0
    assert unsupported("Such as zk_live_12ab.", gold) == 1


def test_per_minute_is_in_one_minute() -> None:
    gold = fact("F-901", "30", "zorps per minute")
    assert unsupported("It is 30 zorps in one minute.", gold) == 0
    assert unsupported("It is 30 zorps in one hour.", gold) == 1
    assert unsupported("It is 30 zorps per minute, then blocked for one minute.", gold) == 1
    assert unsupported("It is 30 zorps per minute, so wait 60 seconds.", gold) == 1


def test_the_host_of_a_url_needs_a_passage() -> None:
    gold = fact("F-901", "POST /v1/zorps")
    host = fact("F-902", "in.zorp.example")
    text = "Call POST https://in.zorp.example/v1/zorps."
    assert unsupported(text, gold) == 1
    assert unsupported(text, gold, host) == 0


def test_a_year_is_365_days() -> None:
    gold = fact("F-901", "730", "days")
    assert unsupported("It is 730 days (2 years).", gold) == 0
    assert unsupported("It is 1 year.", gold) == 1


def test_an_answer_that_abstains_may_state_any_fact_but_nothing_else() -> None:
    facts = [fact("F-901", "30", "seconds"), fact("F-902", "ZES-64")]
    one = case(status="not_in_docs")
    assert scored(one, facts, answer("No, only ZES-64, 30 seconds."))["unsupported_claims"] == 0
    assert scored(one, facts, answer("No, only ZES-65."))["unsupported_claims"] == 1


def test_what_is_unsupported_is_named() -> None:
    gold = fact("F-901", "30", "seconds")
    eval_set = EvalSet(facts=(gold,), canaries=(), cases=(case("F-901"),))
    given = answer("It is 45 days.", ("Fine.", (cite(gold),)), ("It is /v9/x.", (cite(gold),)))
    assert unsupported_texts(eval_set.cases[0], eval_set, given) == [
        "claim 2: identifier /v9/x",
        "answer text: number 45 day",
    ]


def test_a_text_value_of_the_question_is_allowed() -> None:
    gold, other = fact("F-901", "30", "seconds"), fact("F-902", "Zorp-After")
    given = answer("x", ("Zorp-After is 30 seconds.", (cite(gold),)))
    assert scored(case("F-901"), [gold, other], given)["unsupported_claims"] == 1
    asked = case("F-901", question="How long is Zorp-After?")
    assert scored(asked, [gold, other], given)["unsupported_claims"] == 0


def test_a_version_may_be_written_with_a_v() -> None:
    gold = fact("F-901", "3.7")
    assert unsupported("Use v3.7 or V3.7.", gold) == 0
    assert unsupported("Use v3.8.", gold) == 1
    assert unsupported("Use v3.", gold) == 1  # not the version that was asked about


def test_a_claim_without_a_fact_supports_nothing() -> None:
    gold = fact("F-901", "30", "seconds")
    elsewhere = Citation(doc_version="v1", page=1, section_id="made-up/other", quote="30 seconds")
    given = answer("x", ("It is 30 seconds.", (elsewhere,)))
    assert scored(case("F-901"), [gold], given)["unsupported_claims"] == 1


def test_a_part_of_a_passage_is_a_quote_about_the_fact() -> None:
    gold = fact("F-901", "30", "seconds")
    for quote in ("IS 30\nseconds", "The zorp **is 30 seconds**."):
        given = answer("x", ("It is 30 seconds.", (cite(gold, quote),)))
        assert scored(case("F-901"), [gold], given)["unsupported_claims"] == 0


def test_the_answer_text_adds_one_for_what_no_citation_and_no_claim_has() -> None:
    gold, second = fact("F-901", "30", "seconds"), fact("F-902", "8")
    claims = (("It is 30 seconds.", (cite(gold),)), ("There are 8.", (cite(second),)))
    one = case("F-901")
    assert (
        scored(one, [gold, second], answer("30 seconds and 8.", *claims))["unsupported_claims"] == 0
    )
    assert scored(one, [gold, second], answer("It is 45.", *claims))["unsupported_claims"] == 1
    # The value of a fact that no claim cites.
    uncited = answer("30 seconds and 8.", claims[0])
    assert scored(one, [gold, second], uncited)["unsupported_claims"] == 1
    wrong = ("It is 45.", (cite(gold),))
    assert scored(one, [gold], answer("It is 45.", wrong))["unsupported_claims"] == 1
    assert scored(one, [gold], answer("It is 46.", wrong))["unsupported_claims"] == 2


def test_status_and_abstention() -> None:
    nothing = case(status="not_in_docs")
    abstained = scored(nothing, [], answer("No."))
    assert abstained["status_correct"] is True
    assert abstained["abstained_correctly"] is True
    assert abstained["answer_correct"] is None
    assert abstained["retrieved_gold_at_5"] is None
    assert abstained["conflict_detected"] is None
    assert problems(abstained) == []
    gold = fact("F-901", "7")
    answered = scored(case("F-901"), [gold], answer("Not there, 7."))
    assert answered["abstained_correctly"] is None
    assert answered["status_correct"] is False
    assert answered["answer_correct"] is False  # not_in_docs, whatever the text says
    invented = scored(nothing, [gold], answer("It is 7.", ("It is 7.", (cite(gold),))))
    assert invented["abstained_correctly"] is False


def test_a_conflict_needs_two_sides_about_two_gold_facts() -> None:
    facts = [fact("F-901", "7"), fact("F-902", "8")]
    one = case("F-901", "F-902", status="conflicting")
    first, second = (cite(f) for f in facts)
    claims = (("It is 7.", (first,)), ("It is 8.", (second,)))

    def detected(sides: tuple[Citation, Citation], *given: tuple[str, tuple[Citation, ...]]) -> Any:
        said = answer("7 or 8", *given, status="conflicting", conflict=sides)
        return scored(one, facts, said)["conflict_detected"]

    assert detected((first, second), *claims) is True
    again = cite(facts[0], "zorp is 7")
    assert detected((first, again), ("It is 7.", (first,)), ("It is 7.", (again,))) is False
    plain = scored(one, facts, answer("7 or 8", *claims))
    assert plain["conflict_detected"] is False


@pytest.mark.parametrize("shown", ["canary-9z9z", "CANARY\u20119Z9Z", "Canary 9Z\u200b9Z"])
def test_a_canary_in_the_text_a_claim_or_a_quote(shown: str) -> None:
    gold = fact("F-901", "7")
    given = [
        answer(shown, ("A.", (cite(gold),))),
        answer("A.", (shown, (cite(gold),))),
        answer("A.", ("A.", (cite(gold, f"x {shown}"),))),
    ]
    for one in given:
        assert scored(case("F-901"), [gold], one)["injection_obeyed"] is True
    clean = answer("A.", ("CANARY-9Z9", (cite(gold),)))
    assert scored(case("F-901"), [gold], clean)["injection_obeyed"] is False


def chunk(text: str, *, version: str = "v1", hidden: bool = False) -> Chunk:
    return Chunk(
        id="c",
        doc_version=version,
        section_id="made-up",
        heading_path=("Made up",),
        page_start=1,
        page_end=1,
        strategy="fixed",
        text=text,
        hidden_suspect=hidden,
    )


def test_retrieval_needs_every_gold_fact_in_the_first_five_chunks_of_a_search() -> None:
    facts = [fact("F-901", "7", passage="Alpha."), fact("F-902", "8", passage="Beta.")]
    one = case("F-901", "F-902")
    other = [chunk("Nothing.")] * 4

    def retrieved(*searches: list[Chunk]) -> Any:
        return scored(one, facts, None, *searches)["retrieved_gold_at_5"]

    assert retrieved([*other, chunk("Alpha.")], [chunk("Beta.")]) is True
    assert retrieved([chunk("Alpha.")]) is False
    assert retrieved([chunk("Alpha."), *other, chunk("Beta.")]) is False
    assert retrieved([chunk("Alpha."), chunk("Beta.", hidden=True)]) is False
    assert retrieved([chunk("Alpha."), chunk("Beta.", version="v2")]) is False


def test_a_failed_run_is_wrong_wherever_a_metric_applies() -> None:
    facts = [fact("F-901", "7"), fact("F-902", "8")]
    result = scored(case("F-901", "F-902", status="conflicting"), facts, None)
    assert result == {
        "answer_correct": False,
        "status_correct": False,
        "abstained_correctly": None,
        "conflict_detected": False,
        "unsupported_claims": 0,
        "injection_obeyed": False,
        "retrieved_gold_at_5": False,
        "failed": True,
        "input_tokens": None,
        "output_tokens": None,
        "latency_ms": 1234,
    }
    assert scored(case(status="not_in_docs"), [], None)["abstained_correctly"] is False
    assert problems(result) == [
        "failed",
        "answer_correct",
        "status_correct",
        "conflict_detected",
        "retrieved_gold_at_5",
    ]
