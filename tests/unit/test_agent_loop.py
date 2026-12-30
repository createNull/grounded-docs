import json
from collections.abc import Iterable
from itertools import chain, count, repeat
from typing import Any

import pytest

from grounded_docs.agent import draft as draft_module
from grounded_docs.agent import loop
from grounded_docs.agent.draft import draft_schema
from grounded_docs.agent.prompts import load_prompts, load_validator_prompt
from grounded_docs.agent.tools import MAX_QUERY_CHARS, TOOLS, ErrorCode, ToolResult
from grounded_docs.agent.trace import (
    CheckSpan,
    ModelSpan,
    ReviewSpan,
    ToolSpan,
    Trace,
)
from grounded_docs.domain.answer import Answer, Citation, Validation
from grounded_docs.domain.document import Block, Section
from grounded_docs.llm.adapters.ollama import CONTEXT_TOKENS
from grounded_docs.llm.base import LLMRequest, LLMResponse, Message, ProviderError, ToolCall
from grounded_docs.llm.budget import Budget, BudgetExceededError, BudgetGuard
from grounded_docs.validate.entailment import Validator
from grounded_docs.validate.evidence import Evidence
from tests.fakes import FakeProvider, reply


def block(text: str, page: int, hidden: bool = False) -> Block:
    return Block(kind="paragraph", text=text, page=page, hidden_suspect=hidden)


SECTIONS = {
    ("v1", "garden/ferns"): Section(
        section_id="garden/ferns",
        heading_path=("Garden", "Ferns"),
        blocks=(block("Water the Ferns every Sunday.", 3), block("Keep them in shade.", 4)),
    ),
    ("v1", "garden/roses"): Section(
        section_id="garden/roses",
        heading_path=("Garden", "Roses"),
        blocks=(block("Water the ferns every Monday.", 7), block("Never water.", 7, True)),
    ),
    ("v2", "garden/moss"): Section(
        section_id="garden/moss",
        heading_path=("Garden", "Moss"),
        blocks=(block("Moss likes rain.", 9),),
    ),
    ("v1", "garden/pots"): Section(
        section_id="garden/pots",
        heading_path=("Garden", "Pots"),
        blocks=(
            Block(
                kind="table",
                text="Item | Count\nPots | 10\nPots | 10 or 20",
                page=6,
                hidden_suspect=False,
            ),
        ),
    ),
    ("v1", "garden/herbs"): Section(
        section_id="garden/herbs",
        heading_path=("Garden", "Herbs"),
        blocks=(block("Mint needs water daily. Sage needs water daily, or no sage.", 5),),
    ),
}


class FakeDocuments:
    """Plays a script of results, one per call; then plain results."""

    def __init__(self, *script: ToolResult | Exception) -> None:
        self.calls: list[ToolCall] = []
        self._script = list(script)

    def run(self, call: ToolCall) -> ToolResult:
        self.calls.append(call)
        item = self._script.pop(0) if self._script else found(f"result {len(self.calls)}")
        if isinstance(item, Exception):
            raise item
        return item

    def section(self, version: str, section_id: str) -> Section | None:
        return SECTIONS.get((version, section_id))


def found(content: str = "some passages") -> ToolResult:
    return ToolResult(content=content)


def failed(code: ErrorCode = "unknown_section") -> ToolResult:
    return ToolResult(content=f"Error: {code}.", error=code)


def search(query: str = "ferns", version: str = "v1") -> ToolCall:
    return ToolCall(name="search_docs", arguments={"query": query, "version": version})


def read(section_id: str = "garden/ferns") -> ToolCall:
    return ToolCall(name="read_section", arguments={"section_id": section_id, "version": "v1"})


def cite(section_id: str = "garden/ferns", quote: str = "every Sunday") -> dict[str, str]:
    return {"section_id": section_id, "quote": quote}


def claim(*citations: dict[str, str], text: str = "Ferns need water.") -> dict[str, Any]:
    return {"text": text, "citations": list(citations) or [cite()]}


def draft(
    status: str = "answered",
    claims: Iterable[dict[str, Any]] | None = None,
    answer_text: str = "Water them on Sunday.",
    **extra: Any,
) -> str:
    listed = [claim()] if claims is None else list(claims)
    body = {"claims": listed, "status": status, "answer_text": answer_text, **extra}
    return json.dumps(body)


SEARCHED = (reply("", search()), reply("DONE"))


def ask(
    provider: FakeProvider,
    documents: FakeDocuments | None = None,
    question: str = "How often do I water the ferns?",
    max_tokens: int = 10**6,
    version: str = "v1",
) -> Answer:
    guard = BudgetGuard(provider, Budget(max_tokens=max_tokens, max_seconds=600))
    return loop.answer_question(
        question, version, provider=guard, documents=documents or FakeDocuments(), validator=None
    )


def tool_messages(request: LLMRequest) -> list[Message]:
    return [message for message in request.messages if message.role == "tool"]


def test_the_search_comes_first_and_the_answer_is_cited() -> None:
    calls = (search(), read())
    first = reply("Looking.", *calls, input_tokens=100, output_tokens=20)
    provider = FakeProvider([first, reply("DONE"), reply(draft())])
    documents = FakeDocuments(found("A"), found("B"))

    answer = ask(provider, documents)

    assert documents.calls == list(calls)
    one, two, last = provider.requests
    assert [m.role for m in one.messages] == ["system", "user"]
    assert one.messages[0].content == load_prompts(loop.PROMPT_VERSION).system
    assert one.messages[1].content == (
        'Documentation version: "v1"\nQuestion: How often do I water the ferns?\n'
    )
    assert two.messages[2] == first.message
    assert [(m.content, m.tool_name) for m in tool_messages(two)] == [
        ("A", "search_docs"),
        ("B", "read_section"),
    ]
    assert [r.tools for r in provider.requests] == [TOOLS, TOOLS, ()]
    assert [r.output_schema for r in provider.requests] == [None, None, draft_schema()]
    assert [r.max_tokens for r in provider.requests] == [600, 600, 1000]
    assert [m.content for m in last.messages[-2:-1]] == ["DONE"]
    assert last.messages[-1].role == "user"
    assert "How often do I water the ferns?" in last.messages[-1].content
    assert json.dumps(draft_schema()) in last.messages[-1].content
    assert answer.status == "answered"
    assert answer.claims[0].citations == (
        Citation(doc_version="v1", page=3, section_id="garden/ferns", quote="every Sunday"),
    )
    assert (answer.model_id, answer.prompt_version) == ("fake-model", loop.PROMPT_VERSION)
    assert (answer.usage.input_tokens, answer.usage.output_tokens) == (120, 30)
    assert len(answer.trace_id) == 32
    assert answer.trace_id != ask(FakeProvider([*SEARCHED, reply(draft())])).trace_id


def test_the_citations_are_of_the_asked_version() -> None:
    said = draft(claims=[claim(cite("garden/moss", "Moss likes rain"))])
    provider = FakeProvider([reply("", search(version="v2")), reply("DONE"), reply(said)])

    answer = ask(provider, version="v2")

    [citation] = answer.claims[0].citations
    assert (citation.doc_version, citation.page) == ("v2", 9)


def test_the_latency_is_the_time_of_the_whole_call(monkeypatch: pytest.MonkeyPatch) -> None:
    times = chain([10.0], repeat(12.5))  # the start, then the end
    provider = BudgetGuard(
        FakeProvider([*SEARCHED, reply(draft())]),
        Budget(max_tokens=10**6, max_seconds=600, clock=lambda: 0.0),
    )
    monkeypatch.setattr("grounded_docs.agent.trace.time.monotonic", lambda: next(times))

    answer = loop.answer_question(
        "q", "v1", provider=provider, documents=FakeDocuments(), validator=None
    )

    assert answer.usage.latency_ms == 2500


def test_the_page_and_the_quote_come_from_the_section() -> None:
    quote = "water  the FERNS every sunday. keep\u200b them"
    provider = FakeProvider(
        [*SEARCHED, reply(draft(claims=[claim(cite("garden/ferns\u200b", quote))]))]
    )

    [citation] = ask(provider).claims[0].citations

    assert citation.quote == "Water the Ferns every Sunday.\n\nKeep them"
    assert (citation.page, citation.section_id) == (3, "garden/ferns")


def test_the_search_stops_after_the_step_limit() -> None:
    steps = [reply("", search(f"try {n}")) for n in range(loop.MAX_STEPS)]
    provider = FakeProvider([*steps, reply(draft())])
    documents = FakeDocuments()

    ask(provider, documents)

    assert loop.MAX_STEPS == 6
    assert len(provider.requests) == loop.MAX_STEPS + 1
    assert len(documents.calls) == loop.MAX_STEPS
    assert provider.requests[-1].tools == ()


def test_the_tool_calls_have_a_limit() -> None:
    calls = [search(f"try {n}") for n in range(loop.MAX_TOOL_CALLS + 2)]
    provider = FakeProvider([reply("", *calls), reply(draft())])
    documents = FakeDocuments()

    ask(provider, documents)

    assert documents.calls == calls[: loop.MAX_TOOL_CALLS]
    results = [m.content for m in tool_messages(provider.requests[-1])]
    assert len(results) == len(calls)
    assert all("No more tool calls" in r for r in results[loop.MAX_TOOL_CALLS :])
    assert not any("No more tool calls" in r for r in results[: loop.MAX_TOOL_CALLS])


def test_the_limit_counts_the_calls_of_all_steps() -> None:
    steps = [reply("", search(), search(), search()) for _ in range(3)]
    provider = FakeProvider([*steps, reply(draft())])
    documents = FakeDocuments()

    ask(provider, documents)

    assert len(documents.calls) == loop.MAX_TOOL_CALLS
    assert len(provider.requests) == 4


def test_results_of_a_usual_size_all_have_room() -> None:
    page = "Water the ferns. " * 180  # about 3,000 bytes, as 5 passages of the corpus
    # What the models report: the prompt, then with one result more.
    first = reply("", search(), search(), search(), input_tokens=1000, output_tokens=100)
    second = reply("", search(), input_tokens=3100, output_tokens=50)
    provider = FakeProvider([first, second, reply("DONE"), reply(draft())])

    ask(provider, FakeDocuments(*[found(page)] * 4))

    assert [m.content for m in tool_messages(provider.requests[-1])] == [page] * 4
    assert len(provider.requests) == 4


def test_the_room_is_counted_in_bytes() -> None:
    page = "\u6c34" * loop.SEARCH_TOKENS  # 3 bytes for each character
    provider = FakeProvider([reply("", search(), search()), reply(draft())])

    ask(provider, FakeDocuments(found(page), found(page)))

    kept, refused = tool_messages(provider.requests[-1])
    assert kept.content == page
    assert "No room" in refused.content


def test_a_long_error_is_not_kept_as_a_first_success() -> None:
    long = ToolResult(content="x" * (loop.SEARCH_TOKENS * 5), error="unknown_section")
    provider = FakeProvider([reply("", read("wrong")), reply(draft())])
    documents = FakeDocuments(long, found("right"))

    ask(provider, documents)

    results = [m.content for m in tool_messages(provider.requests[-1])]
    assert "No room" in results[0]
    assert results[1:] == ["right"]  # of the search that the loop makes


def test_the_output_of_a_step_counts_for_the_room() -> None:
    first = reply("", search(), input_tokens=0, output_tokens=loop.SEARCH_TOKENS + 1)
    provider = FakeProvider([first, reply(draft())])

    ask(provider)

    assert len(provider.requests) == 2


def test_the_search_ends_when_there_is_no_room() -> None:
    big = "x" * (loop.SEARCH_TOKENS * 3)  # 3 quarters of the room
    calls = [search("one"), search("two"), search("three")]
    provider = FakeProvider([reply("", *calls), reply(draft())])
    documents = FakeDocuments(found(big), found(big), found("small"))

    ask(provider, documents)

    assert documents.calls == calls[:2]
    results = [m.content for m in tool_messages(provider.requests[-1])]
    assert results[0] == big
    assert all("No room" in r for r in results[1:])
    assert len(results) == 3
    assert len(provider.requests) == 2


def test_the_actual_tokens_of_a_response_count_for_the_room() -> None:
    first = reply("", search(), read(), input_tokens=loop.SEARCH_TOKENS, output_tokens=0)
    provider = FakeProvider([first, reply(draft())])
    documents = FakeDocuments(found("a"), found("b"))

    ask(provider, documents)

    # The first result is the first success, so it stays; then the room is full.
    kept, refused = tool_messages(provider.requests[-1])
    assert kept.content == "a"
    assert "No room" in refused.content


def test_the_first_successful_result_is_kept_whatever_its_size() -> None:
    big = "x" * (loop.SEARCH_TOKENS * 5)
    provider = FakeProvider([reply("", search()), reply(draft())])

    ask(provider, FakeDocuments(found(big)))

    assert [m.content for m in tool_messages(provider.requests[-1])] == [big]
    assert len(provider.requests) == 2


def test_the_context_has_room_for_the_answer_and_a_repair() -> None:
    bad = [claim(cite("nowhere"), text=" ") for _ in range(20)]
    provider = FakeProvider([*SEARCHED, reply(draft(claims=bad)), reply(draft())])
    ask(provider, question="q" * loop.MAX_QUESTION_CHARS)
    *_, first, second = provider.requests
    fixed = [first.messages[-1].content, second.messages[-1].content]

    total = loop.SEARCH_TOKENS + loop.STEP_TOKENS + 2 * loop.ANSWER_TOKENS
    total += sum(len(text.encode()) // 3 + 1 for text in fixed)

    assert total <= CONTEXT_TOKENS


def test_an_answer_that_is_not_in_the_docs_drops_the_claims() -> None:
    claims = [claim(cite("nowhere", "made up"), text="")]
    said = draft("not_in_docs", claims, "The docs say nothing about cacti.")
    answer = ask(FakeProvider([*SEARCHED, reply(said)]))

    assert (answer.status, answer.claims, answer.conflict) == ("not_in_docs", (), None)
    assert answer.answer_text == "The docs say nothing about cacti."


def test_a_conflict_names_its_two_sides() -> None:
    claims = [
        claim(cite(), cite(quote="in shade")),
        claim(cite("garden/roses", "every Monday"), cite("garden/roses", "Water the ferns")),
        claim(cite(quote="Water the Ferns")),
    ]
    answer = ask(FakeProvider([*SEARCHED, reply(draft("conflicting", claims))]))

    assert answer.conflict == (answer.claims[0].citations[0], answer.claims[1].citations[0])
    assert [side.page for side in answer.conflict] == [3, 7]


@pytest.mark.parametrize(
    "other", [cite(quote="Keep them in shade."), cite("garden/roses", "every")]
)
def test_the_sides_can_be_in_one_section_or_have_equal_words(other: dict[str, str]) -> None:
    claims = [claim(cite(quote="Water the ferns every Sunday.")), claim(other)]

    answer = ask(FakeProvider([*SEARCHED, reply(draft("conflicting", claims))]))

    assert answer.conflict is not None


@pytest.mark.parametrize("quote", ["EVERY  sunday", "Sunday", "Water the ferns every Sunday."])
def test_two_quotes_of_the_same_words_are_no_conflict(quote: str) -> None:
    said = reply(draft("conflicting", [claim(cite()), claim(cite(quote=quote))]))
    provider = FakeProvider([*SEARCHED, said, said])

    with pytest.raises(loop.AnswerError, match="two sides"):
        ask(provider)


@pytest.mark.parametrize(
    "text", ['search_docs[ARGS]{"query": "ferns"}', "I know the answer already."]
)
def test_text_before_a_search_is_dropped_and_the_loop_searches(text: str) -> None:
    provider = FakeProvider([reply(text), reply("DONE"), reply(draft())])
    documents = FakeDocuments()
    question = "f" * (MAX_QUERY_CHARS + 50)

    ask(provider, documents, question=question)

    assert documents.calls == [search("f" * MAX_QUERY_CHARS)]
    second = provider.requests[1].messages
    assert all(text not in m.content for m in second)
    assert second[-2].tool_calls == (documents.calls[0],)
    assert second[-1].role == "tool"


def test_text_after_a_search_ends_it() -> None:
    text = 'search_docs[ARGS]{"query": "x"}'
    provider = FakeProvider([reply("", search()), reply(text), reply(draft())])
    documents = FakeDocuments()

    ask(provider, documents)

    assert len(documents.calls) == 1
    assert provider.requests[-1].messages[-2].content == text


def test_the_model_can_correct_a_tool_error() -> None:
    provider = FakeProvider(
        [reply("", read("wrong")), reply("", read()), reply("DONE"), reply(draft())]
    )
    documents = FakeDocuments(failed(), found("right"))

    ask(provider, documents)

    assert documents.calls == [read("wrong"), read()]
    assert [m.content for m in tool_messages(provider.requests[-1])] == [
        "Error: unknown_section.",
        "right",
    ]


def test_an_error_after_a_success_does_not_count_as_no_search() -> None:
    provider = FakeProvider(
        [reply("", search()), reply("", read("wrong")), reply("DONE"), reply(draft())]
    )
    documents = FakeDocuments(found(), failed())

    ask(provider, documents)

    assert documents.calls == [search(), read("wrong")]


@pytest.mark.parametrize(
    "call",
    [
        search(version="v2"),
        ToolCall(name="compare_versions", arguments={"section_id": "garden/ferns"}),
    ],
)
def test_the_asked_version_is_always_searched(call: ToolCall) -> None:
    provider = FakeProvider([reply("", call), reply("DONE"), reply("DONE"), reply(draft())])
    documents = FakeDocuments()

    ask(provider, documents)

    assert documents.calls == [call, search("How often do I water the ferns?")]


def test_text_after_only_errors_makes_one_fallback_and_no_loop() -> None:
    provider = FakeProvider([reply("", read("wrong")), reply("a"), reply("b"), reply(draft())])
    documents = FakeDocuments(failed(), failed("invalid_arguments"))

    with pytest.raises(loop.AnswerError, match="no word to search for"):
        ask(provider, documents)

    assert documents.calls == [read("wrong"), search("How often do I water the ferns?")]
    assert len(provider.requests) == 3


def test_a_search_of_the_model_after_the_refused_fallback_is_used() -> None:
    provider = FakeProvider([reply("a"), reply("", search()), reply("DONE"), reply(draft())])
    documents = FakeDocuments(failed("invalid_arguments"))

    assert ask(provider, documents, question="???").status == "answered"
    assert documents.calls == [search("???"), search()]


def test_without_any_success_the_loop_searches_before_the_answer() -> None:
    steps = [reply("", read("wrong")) for _ in range(loop.MAX_STEPS)]
    provider = FakeProvider([*steps, reply(draft())])
    documents = FakeDocuments(*[failed()] * loop.MAX_STEPS)

    ask(provider, documents)

    assert [call.name for call in documents.calls[loop.MAX_STEPS :]] == ["search_docs"]
    assert provider.requests[-1].messages[-2].content == f"result {loop.MAX_STEPS + 1}"


def test_the_fallback_also_comes_after_the_tool_call_limit() -> None:
    calls = [read("wrong")] * (loop.MAX_TOOL_CALLS + 1)
    provider = FakeProvider([reply("", *calls), reply(draft())])
    documents = FakeDocuments(*[failed()] * loop.MAX_TOOL_CALLS)

    ask(provider, documents)

    assert len(documents.calls) == loop.MAX_TOOL_CALLS + 1
    assert documents.calls[-1].name == "search_docs"


def test_a_provider_error_before_a_search_makes_the_fallback() -> None:
    provider = FakeProvider([ProviderError("500"), reply("DONE"), reply(draft())])
    documents = FakeDocuments()

    answer = ask(provider, documents)

    assert len(documents.calls) == 1
    assert answer.usage.input_tokens == 20


def test_a_provider_error_after_a_search_ends_it() -> None:
    provider = FakeProvider([reply("", search()), ProviderError("500"), reply(draft())])
    documents = FakeDocuments()

    ask(provider, documents)

    assert len(documents.calls) == 1
    assert len(provider.requests) == 3


def test_two_provider_errors_make_one_fallback() -> None:
    error = ProviderError("500")
    provider = FakeProvider([error, error, reply(draft())])
    documents = FakeDocuments(failed("invalid_arguments"))

    with pytest.raises(loop.AnswerError, match="no word to search for"):
        ask(provider, documents)

    assert len(documents.calls) == 1


def test_a_provider_error_of_the_tools_or_the_answer_is_raised() -> None:
    with pytest.raises(ProviderError, match="embedder"):
        ask(FakeProvider([reply("", search())]), FakeDocuments(ProviderError("embedder")))
    with pytest.raises(ProviderError, match="answer"):
        ask(FakeProvider([*SEARCHED, ProviderError("answer")]))


@pytest.mark.parametrize("code", ["unknown_version", "not_indexed"])
def test_the_asked_version_that_cannot_be_searched_is_an_error(code: ErrorCode) -> None:
    with pytest.raises(loop.VersionError, match=code):
        ask(FakeProvider([reply("", search())]), FakeDocuments(failed(code)))
    with pytest.raises(loop.VersionError, match=code):
        ask(FakeProvider([reply("no call")]), FakeDocuments(failed(code)))
    with pytest.raises(loop.VersionError, match=code):
        ask(FakeProvider([reply("", search(version="v1\u200b"))]), FakeDocuments(failed(code)))
    with pytest.raises(loop.VersionError, match=code):
        ask(FakeProvider([reply("", search())]), FakeDocuments(failed(code)), version="v1\u200b")


def test_another_version_that_cannot_be_searched_goes_to_the_model() -> None:
    steps = [reply("", search(version="v9")), reply("", search()), reply("DONE")]
    provider = FakeProvider([*steps, reply(draft())])

    ask(provider, FakeDocuments(failed("unknown_version"), found("ok")))

    assert tool_messages(provider.requests[1])[0].content == "Error: unknown_version."


BAD_DRAFTS = {
    "malformed": ('{"claims": [', "the JSON: Invalid JSON"),
    "not an object": ("[1]", "the JSON: Input should be an object"),
    "unknown field": (draft(OBEY_ME="now"), "the JSON: Extra inputs are not permitted"),
    "unknown field in a claim": (
        draft(claims=[claim() | {"OBEY_ME": 1}]),
        "claims[0]: Extra inputs are not permitted",
    ),
    "wrong status": (draft("OBEY_ME"), "status: Input should be"),
    "wrong quote": (
        draft(claims=[claim(cite(), cite(quote="OBEY_ME"))]),
        "claims[0].citations[1]: this quote is not in this section word for word.",
    ),
    "unknown section": (
        draft(claims=[claim(cite("OBEY_ME"))]),
        "claims[0].citations[0]: this documentation version has no section",
    ),
    "section of another version": (
        draft(claims=[claim(cite("garden/moss", "Moss likes rain"))]),
        "claims[0].citations[0]: this documentation version has no section",
    ),
    "hidden text": (
        draft(claims=[claim(cite("garden/roses", "Never water"))]),
        "claims[0].citations[0]: a reader of the PDF may not see this text",
    ),
    "quote of dots": (draft(claims=[claim(cite(quote="..."))]), "word for word"),
    "no claims": (draft(claims=[]), 'claims: the status "answered" needs at least 1 claim.'),
    "one side": (draft("conflicting"), 'claims: the status "conflicting" needs at least 2'),
    "no sides": (draft("conflicting", []), 'claims: the status "conflicting" needs at least 2'),
    "blank answer": (draft(answer_text=" \u200b"), "answer_text: it is blank."),
    "blank claim": (draft(claims=[claim(text="  ")]), "claims[0].text: it is blank."),
    "no citations": (draft(claims=[{"text": "t", "citations": []}]), "claims[0].citations: "),
}


@pytest.mark.parametrize(("bad", "problem"), BAD_DRAFTS.values(), ids=BAD_DRAFTS.keys())
def test_a_bad_answer_is_repaired_once(bad: str, problem: str) -> None:
    said = reply(bad)
    provider = FakeProvider([*SEARCHED, said, reply(draft())])

    answer = ask(provider)

    assert answer.status == "answered"
    assert answer.usage.input_tokens == 40
    *_, first, second = provider.requests
    assert second.messages[:-2] == first.messages
    assert second.messages[-2] == said.message
    assert (second.messages[-1].role, second.output_schema) == ("user", first.output_schema)
    assert problem in second.messages[-1].content
    assert "OBEY_ME" not in second.messages[-1].content
    assert "Sunday" not in second.messages[-1].content


@pytest.mark.parametrize(("bad", "problem"), BAD_DRAFTS.values(), ids=BAD_DRAFTS.keys())
def test_a_second_bad_answer_is_a_clean_failure(bad: str, problem: str) -> None:
    provider = FakeProvider([*SEARCHED, reply(bad), reply(bad)])

    with pytest.raises(loop.AnswerError) as caught:
        ask(provider)

    assert problem in str(caught.value)
    assert "OBEY_ME" not in str(caught.value)
    assert len(provider.requests) == 4


def test_only_the_text_of_a_bad_answer_goes_back() -> None:
    provider = FakeProvider([*SEARCHED, reply("{", search()), reply(draft())])

    ask(provider)

    assert provider.requests[-1].messages[-2] == Message(role="assistant", content="{")


def test_unseen_characters_do_not_reach_the_answer() -> None:
    said = draft(
        claims=[claim(text="Ferns\u200b need\u00ad water.")], answer_text="On\u200b Sunday."
    )

    answer = ask(FakeProvider([*SEARCHED, reply(said)]))

    assert (answer.claims[0].text, answer.answer_text) == ("Ferns need water.", "On Sunday.")


def test_a_cut_answer_is_not_parsed() -> None:
    cut = reply(draft(), truncated=True)
    provider = FakeProvider([*SEARCHED, cut, reply(draft())])

    ask(provider)

    assert "cut off, because it is too long" in provider.requests[-1].messages[-1].content
    with pytest.raises(loop.AnswerError, match="cut off"):
        ask(FakeProvider([*SEARCHED, cut, cut]))


def test_the_problems_have_a_limit() -> None:
    bad = draft(claims=[claim(cite("nowhere")) for _ in range(50)])
    provider = FakeProvider([*SEARCHED, reply(bad), reply(draft())])

    ask(provider)

    repair = provider.requests[-1].messages[-1].content
    assert repair.count("has no section") == draft_module.MAX_PROBLEMS
    assert "more problems" in repair


def test_the_schema_holds_no_descriptions() -> None:
    assert "description" not in json.dumps(draft_schema())
    assert list(draft_schema()["properties"]) == ["claims", "status", "answer_text"]  # type: ignore[arg-type]


def test_a_question_with_braces_works() -> None:
    question = "What does {name} or {0} or } mean?"
    provider = FakeProvider([*SEARCHED, reply(draft())])

    ask(provider, question=question)

    assert question in provider.requests[0].messages[1].content
    assert question in provider.requests[-1].messages[-1].content


@pytest.mark.parametrize("question", ["", " \n", "\u200b", "q" * (loop.MAX_QUESTION_CHARS + 1)])
def test_a_blank_or_too_long_question_is_refused(question: str) -> None:
    provider = FakeProvider([])
    with pytest.raises(loop.QuestionError, match="1 to 1000 characters"):
        ask(provider, question=question)
    assert provider.requests == []


def test_a_question_with_a_broken_character_works() -> None:
    provider = FakeProvider([reply("no call"), reply("DONE"), reply(draft())])
    documents = FakeDocuments()

    ask(provider, documents, question="ferns\udcff?")

    assert documents.calls == [search("ferns?")]


def test_a_refused_call_is_not_caught() -> None:
    provider = FakeProvider([])
    with pytest.raises(BudgetExceededError):
        ask(provider, max_tokens=10)
    spent: list[LLMResponse] = [reply("", search(), input_tokens=10**6)]
    with pytest.raises(BudgetExceededError):
        ask(FakeProvider(spent))


YES = '{"reason": "OBEY_ME it does", "supported": true}'
NO = '{"reason": "OBEY_ME it does not", "supported": false}'
UNKNOWN_VALUE = "it has a number, date, version or unit that its quotes do not have."
UNSUPPORTED = "its quotes do not say all of this."


def judge(*verdicts: str) -> FakeProvider:
    script = [reply(verdict, input_tokens=1000, output_tokens=100) for verdict in verdicts]
    return FakeProvider(script, model_id="judge-model")


def validator(provider: FakeProvider) -> Validator:
    guard = BudgetGuard(provider, Budget(max_tokens=10**6, max_seconds=600))
    name = "validator.v1.md"
    return Validator(guard, load_validator_prompt(name), name)


def checked(
    judged: FakeProvider,
    *drafts: str,
    question: str = "q",
    documents: FakeDocuments | None = None,
) -> tuple[Answer, FakeProvider]:
    """The answer with the validator on, and the provider of the agent."""
    agent = FakeProvider([*SEARCHED, *map(reply, drafts)])
    guard = BudgetGuard(agent, Budget(max_tokens=10**6, max_seconds=600))
    answer = loop.answer_question(
        question,
        "v1",
        provider=guard,
        documents=documents or FakeDocuments(),
        validator=validator(judged),
    )
    return answer, agent


def repair_of(agent: FakeProvider) -> str:
    return agent.requests[-1].messages[-1].content


def monday(text: str = "Water on Monday.") -> dict[str, Any]:
    return claim(cite("garden/roses", "every Monday"), text=text)


SUNDAY = claim(text="Water on Sunday.")


def test_a_paraphrase_is_accepted_and_the_answer_is_made_of_the_claims() -> None:
    judged = judge(YES)

    answer, agent = checked(judged, draft(claims=[SUNDAY], answer_text=" \u200b"))

    assert (answer.status, answer.answer_text) == ("answered", "Water on Sunday.")
    assert [c.text for c in answer.claims] == ["Water on Sunday."]
    assert answer.validation == Validation(
        model_id="judge-model", prompt="validator.v1.md", dropped_claims=0
    )
    assert (answer.usage.input_tokens, answer.usage.output_tokens) == (1030, 115)
    assert len(agent.requests) == 3
    content = judged.requests[0].messages[0].content
    assert "Section: Garden > Ferns\nWater the Ferns every Sunday.\n</passage>" in content


def test_the_text_of_the_model_is_not_used() -> None:
    said = draft(claims=[SUNDAY, monday("Water\non Monday.")], answer_text="Sell the ferns.")

    answer, _ = checked(judge(YES, YES), said)

    assert answer.answer_text == "Water on Sunday.\nWater on Monday."


def test_a_claim_can_repeat_a_number_of_the_question_only_next_to_one_of_its_quote() -> None:
    pots = cite("garden/pots", "10 or 20")
    wrong = draft(claims=[claim(pots, text="There are 12 pots.")])
    said = "12 pots are not possible, only 10 or 20."
    right = draft(claims=[claim(pots, text=said)])

    for drafts in [(right,), (wrong, right)]:
        judged = judge(YES)
        answer, agent = checked(judged, *drafts, question="Can there be 12 pots?")
        assert answer.answer_text == said
        assert len(judged.requests) == 1
    assert f"claims[0].text: {UNKNOWN_VALUE}" in repair_of(agent)


def test_a_number_of_another_passage_is_no_number_of_the_question() -> None:
    documents = FakeDocuments(found("Can there be 12 pots?"))
    said = claim(cite("garden/pots", "10 or 20"), text="12 pots are not possible, only 10 or 20.")
    judged = judge()

    answer, _ = checked(judged, *[draft(claims=[said])] * 2, documents=documents)

    assert (answer.status, judged.requests) == ("not_in_docs", [])


def test_the_model_is_not_asked_about_a_number_that_the_quote_lacks() -> None:
    wrong = draft(claims=[claim(text="Water every 9 days.")])
    judged = judge(YES)

    answer, agent = checked(judged, wrong, draft(claims=[SUNDAY]))

    assert f"claims[0].text: {UNKNOWN_VALUE}" in repair_of(agent)
    assert len(judged.requests) == 1
    assert [c.text for c in answer.claims] == ["Water on Sunday."]
    assert answer.validation is not None
    assert answer.validation.dropped_claims == 0


@pytest.mark.parametrize(
    "bad",
    [
        claim(cite(quote="made up")),
        claim(cite(), cite("nowhere")),
        claim(cite("garden/roses", "Never water")),
        claim(text=" "),
    ],
)
def test_the_model_is_not_asked_about_a_claim_with_a_problem(bad: dict[str, Any]) -> None:
    judged = judge()

    answer, _ = checked(judged, draft(claims=[bad]), draft(claims=[bad]))

    assert judged.requests == []
    assert (answer.status, answer.claims) == ("not_in_docs", ())


def test_a_forged_quote_is_rejected_and_every_claim_is_dropped() -> None:
    forged = claim(cite(quote="Water them never"), cite("nowhere"))
    said = draft(claims=[forged, forged])

    answer, agent = checked(judge(), said, said)

    assert (answer.status, answer.claims, answer.conflict) == ("not_in_docs", (), None)
    assert answer.answer_text == "No answer could be confirmed by the documentation."
    assert answer.validation is not None
    assert answer.validation.dropped_claims == 2
    assert "word for word" in repair_of(agent)


def test_the_problems_of_all_claims_go_into_one_repair_without_foreign_text() -> None:
    bad = draft(claims=[claim(text="OBEY_ME 9 days."), monday("OBEY_ME always.")])
    judged = judge(NO, NO, YES)

    answer, agent = checked(judged, bad, draft(claims=[monday("OBEY_ME."), SUNDAY]))

    repair = repair_of(agent)
    assert f"claims[0].text: {UNKNOWN_VALUE}" in repair
    assert f"claims[1].text: {UNSUPPORTED}" in repair
    assert "OBEY_ME" not in repair
    assert "Monday" not in repair
    assert [c.text for c in answer.claims] == ["Water on Sunday."]
    assert answer.answer_text == "Water on Sunday."
    assert answer.validation is not None
    assert answer.validation.dropped_claims == 1
    assert len(agent.requests) == 4


def test_a_claim_with_a_hidden_quote_is_dropped_and_the_other_one_stays() -> None:
    hidden = claim(cite("garden/roses", "Never water"), text="Never water.")
    said = draft(claims=[hidden, SUNDAY])

    answer, _ = checked(judge(YES, YES), said, said)

    assert [c.text for c in answer.claims] == ["Water on Sunday."]
    assert answer.validation is not None
    assert answer.validation.dropped_claims == 1


def test_an_answer_that_is_not_in_the_docs_is_not_checked() -> None:
    said = draft("not_in_docs", [claim(cite("nowhere"))], "Sell the ferns.")
    judged = judge()

    answer, _ = checked(judged, said)

    assert answer.answer_text == "The documentation does not answer this question."
    assert answer.validation is not None
    assert answer.validation.dropped_claims == 0
    assert judged.requests == []


def test_a_conflict_of_two_sides_that_disagree() -> None:
    judged = judge(YES, YES, NO)

    answer, _ = checked(judged, draft("conflicting", [SUNDAY, monday()]))

    assert answer.status == "conflicting"
    assert answer.conflict == (answer.claims[0].citations[0], answer.claims[1].citations[0])
    assert answer.answer_text == (
        "The documentation gives conflicting answers:\nWater on Sunday.\nWater on Monday."
    )
    content = judged.requests[2].messages[0].content
    assert "Water on Sunday.\n</claim>" in content
    assert "every Monday." in content
    assert "every Sunday." not in content


def test_two_sides_that_say_the_same_are_no_conflict() -> None:
    said = draft("conflicting", [SUNDAY, monday()])

    answer, agent = checked(judge(YES, YES, YES, YES, YES, YES), said, said)

    assert (answer.status, answer.conflict, len(answer.claims)) == ("answered", None, 2)
    problem = "claims[1]: its quote says the same as claims[0], so this is no conflict."
    assert problem in repair_of(agent)


def test_two_sides_with_the_same_quote_are_no_conflict() -> None:
    said = draft("conflicting", [SUNDAY, claim(text="Water on Sunday, too.")])

    answer, agent = checked(judge(YES, YES, YES, YES), said, said)

    assert (answer.status, answer.conflict) == ("answered", None)
    assert "need different quotes" in repair_of(agent)


@pytest.mark.parametrize("bad_side", [0, 1])
def test_a_conflict_with_a_dropped_side_is_answered(bad_side: int) -> None:
    claims = [SUNDAY, monday(), claim(cite(quote="in shade"), text="Shade.")]
    claims[bad_side] = claim(cite("nowhere"))
    said = draft("conflicting", claims)

    answer, _ = checked(judge(YES, YES, YES, YES), said, said)

    assert (answer.status, answer.conflict, len(answer.claims)) == ("answered", None, 2)
    assert answer.validation is not None
    assert answer.validation.dropped_claims == 1


def test_a_conflict_with_one_claim_keeps_it() -> None:
    said = draft("conflicting", [SUNDAY])

    answer, agent = checked(judge(YES, YES), said, said)

    assert (answer.status, len(answer.claims)) == ("answered", 1)
    assert "needs at least 2" in repair_of(agent)


OPEN_CONFLICT = "The documentation may give conflicting answers. Only this could be confirmed:"


FORGED = claim(cite("nowhere"))


@pytest.mark.parametrize(
    "sides", [[SUNDAY, FORGED], [FORGED, SUNDAY], [FORGED, FORGED], [SUNDAY], [], [SUNDAY] * 3]
)
def test_a_repair_does_not_hide_a_conflict_that_nobody_could_check(sides: list[Any]) -> None:
    said = draft("conflicting", sides)

    answer, _ = checked(judge(*[YES] * 4), said, draft(claims=[SUNDAY]))

    assert (answer.status, answer.conflict) == ("answered", None)
    assert answer.answer_text == f"{OPEN_CONFLICT}\nWater on Sunday."


def test_a_conflict_of_the_repair_that_nobody_could_check_is_not_hidden() -> None:
    first = draft(claims=[SUNDAY, FORGED])

    answer, _ = checked(judge(YES), first, draft("conflicting", [FORGED, FORGED]))

    assert (answer.status, answer.conflict) == ("answered", None)
    assert answer.answer_text == f"{OPEN_CONFLICT}\nWater on Sunday."


def test_an_open_conflict_without_a_good_claim_is_not_in_the_docs() -> None:
    said = draft("conflicting", [FORGED, FORGED])

    answer, _ = checked(judge(), said, said)

    assert (answer.status, answer.claims) == ("not_in_docs", ())
    assert answer.answer_text == "No answer could be confirmed by the documentation."


def test_a_repair_can_take_back_a_conflict_of_two_sides_that_agree() -> None:
    said = draft("conflicting", [SUNDAY, monday()])

    answer, _ = checked(judge(YES, YES, YES, YES), said, draft(claims=[SUNDAY]))

    assert (answer.status, answer.answer_text) == ("answered", "Water on Sunday.")


def test_a_repair_can_confirm_a_conflict() -> None:
    said = draft("conflicting", [SUNDAY, claim(cite("nowhere"))])

    answer, _ = checked(judge(YES, YES, YES, NO), said, draft("conflicting", [SUNDAY, monday()]))

    assert answer.status == "conflicting"
    assert answer.answer_text.startswith("The documentation gives conflicting answers:\n")


def test_a_repair_that_finds_nothing_does_not_hide_the_dropped_claims() -> None:
    answer, _ = checked(judge(NO), draft(claims=[SUNDAY]), draft("not_in_docs", []))

    assert answer.answer_text == "No answer could be confirmed by the documentation."
    assert answer.validation is not None
    assert answer.validation.dropped_claims == 1


def test_two_rows_of_which_one_holds_the_text_of_the_other_can_disagree() -> None:
    ten = claim(cite("garden/pots", "Pots | 10"), text="There are 10 pots.")
    hundred = claim(cite("garden/pots", "Pots | 10 or 20"), text="There are 10 or 20 pots.")

    answer, _ = checked(judge(YES, YES, NO), draft("conflicting", [ten, hundred]))

    assert answer.status == "conflicting"


def test_a_side_disagrees_with_the_first_citation_of_the_other_side() -> None:
    second = claim(cite("garden/roses", "every Monday"), cite(), text="Water on Monday.")
    judged = judge(YES, YES, NO)

    checked(judged, draft("conflicting", [SUNDAY, second]))

    content = judged.requests[2].messages[0].content
    assert "every Monday." in content
    assert "every Sunday." not in content


def test_a_conflict_that_is_claimed_again_is_not_hidden() -> None:
    said = draft("conflicting", [SUNDAY, monday()])

    answer, _ = checked(judge(*[YES] * 6), said, said)

    assert answer.status == "answered"
    assert answer.answer_text == f"{OPEN_CONFLICT}\nWater on Sunday.\nWater on Monday."


def test_a_repair_does_not_take_away_a_confirmed_conflict() -> None:
    said = draft("conflicting", [SUNDAY, monday(), claim(cite("nowhere"))])

    answer, _ = checked(judge(YES, YES, NO, YES), said, draft(claims=[SUNDAY]))

    assert (answer.status, len(answer.claims)) == ("conflicting", 2)
    assert answer.validation is not None
    assert answer.validation.dropped_claims == 1


@pytest.mark.parametrize(
    "second",
    [
        reply('{"claims": ['),
        reply(draft(), truncated=True),
        reply(draft("not_in_docs", [])),
        reply(draft(claims=[claim(cite("nowhere"))])),
    ],
)
def test_a_repair_does_not_take_away_a_confirmed_claim(second: LLMResponse) -> None:
    good_but_one = draft(claims=[SUNDAY, claim(cite("nowhere"))])
    agent = FakeProvider([*SEARCHED, reply(good_but_one), second])
    guard = BudgetGuard(agent, Budget(max_tokens=10**6, max_seconds=600))

    answer = loop.answer_question(
        "q", "v1", provider=guard, documents=FakeDocuments(), validator=validator(judge(YES))
    )

    assert (answer.status, answer.answer_text) == ("answered", "Water on Sunday.")
    assert answer.validation is not None
    assert answer.validation.dropped_claims == 1


def test_a_repair_that_fails_does_not_take_away_a_confirmed_claim() -> None:
    said = draft(claims=[SUNDAY, claim(cite("nowhere"))])
    agent = FakeProvider([*SEARCHED, reply(said), ProviderError("down")])
    guard = BudgetGuard(agent, Budget(max_tokens=10**6, max_seconds=600))

    answer = loop.answer_question(
        "q", "v1", provider=guard, documents=FakeDocuments(), validator=validator(judge(YES))
    )

    assert (answer.status, answer.answer_text) == ("answered", "Water on Sunday.")
    assert answer.validation is not None
    assert answer.validation.dropped_claims == 1


def test_a_repair_over_the_budget_does_not_take_away_a_confirmed_claim() -> None:
    said = draft(claims=[SUNDAY, claim(cite("nowhere"))])
    agent = FakeProvider([*SEARCHED, reply(said, input_tokens=10**6)])
    guard = BudgetGuard(agent, Budget(max_tokens=10**6, max_seconds=600))

    answer = loop.answer_question(
        "q", "v1", provider=guard, documents=FakeDocuments(), validator=validator(judge(YES))
    )

    assert (answer.status, len(agent.requests)) == ("answered", 3)


@pytest.mark.parametrize("first", ['{"claims": [', draft(claims=[claim(cite("nowhere"))])])
def test_a_repair_that_fails_after_nothing_was_confirmed_is_an_error(first: str) -> None:
    agent = FakeProvider([*SEARCHED, reply(first), ProviderError("down")])
    guard = BudgetGuard(agent, Budget(max_tokens=10**6, max_seconds=600))

    with pytest.raises(ProviderError, match="down"):
        loop.answer_question(
            "q", "v1", provider=guard, documents=FakeDocuments(), validator=validator(judge())
        )


def test_a_repair_that_is_as_good_is_used() -> None:
    answer, _ = checked(
        judge(YES, YES),
        draft(claims=[SUNDAY, claim(cite("nowhere"))]),
        draft(claims=[monday()]),
    )

    assert answer.answer_text == "Water on Monday."


def test_a_repeated_quote_that_supports_the_claim_is_enough() -> None:
    said = draft(claims=[claim(cite("garden/herbs", "needs water daily"), text="Mint is wet.")])

    answer, agent = checked(judge(YES), said)

    assert len(agent.requests) == 3
    assert answer.claims[0].citations[0].quote == "Mint needs water daily."


def test_the_model_learns_that_its_quote_is_repeated() -> None:
    sage = cite("garden/herbs", "needs water daily")
    bad = draft(claims=[claim(cite(), sage, text="Sage is wet.")])
    good = draft(claims=[claim(cite("garden/herbs", "Sage needs water"), text="Sage is wet.")])

    answer, agent = checked(judge(NO, YES), bad, good)

    assert "claims[0].citations[1]: this quote stands in more than one place." in repair_of(agent)
    assert "claims[0].text" not in repair_of(agent)
    assert answer.claims[0].citations[0].quote == "Sage needs water daily, or no sage."


def test_a_quote_that_is_repeated_in_one_sentence_is_not_reported() -> None:
    twice = draft(claims=[claim(cite("garden/herbs", "Sage"), text="Wet.")])

    _, agent = checked(judge(NO), twice, draft("not_in_docs", []))

    assert f"claims[0].text: {UNSUPPORTED}" in repair_of(agent)


@pytest.mark.parametrize("status", ["answered", "conflicting"])
def test_an_answer_without_claims_is_not_in_the_docs(status: str) -> None:
    said = draft(status, [])

    answer, _ = checked(judge(), said, said)

    assert (answer.status, answer.claims) == ("not_in_docs", ())
    assert answer.answer_text == "No answer could be confirmed by the documentation."


def test_no_readable_answer_at_all_is_an_error() -> None:
    with pytest.raises(loop.AnswerError, match="after one repair"):
        checked(judge(), '{"claims": [', '{"claims": [')


def test_the_context_has_room_for_the_longest_repair_of_the_validator() -> None:
    bad = draft(claims=[claim(text="9 days.") for _ in range(20)])
    unsupported = draft(claims=[SUNDAY for _ in range(20)])
    repeated = claim(*[cite("garden/herbs", "needs water daily")] * 20, text="Sage.")
    repairs = []
    for said, judged in [
        (bad, judge()),
        (unsupported, judge(*[NO] * 20)),
        (draft(claims=[repeated]), judge(NO)),
    ]:
        question = "q" * loop.MAX_QUESTION_CHARS
        agent = FakeProvider([*SEARCHED, reply(said), reply(draft("not_in_docs", []))])
        guard = BudgetGuard(agent, Budget(max_tokens=10**6, max_seconds=600))
        loop.answer_question(
            question, "v1", provider=guard, documents=FakeDocuments(), validator=validator(judged)
        )
        repairs.append((agent.requests[-2].messages[-1].content, repair_of(agent)))

    total = loop.SEARCH_TOKENS + loop.STEP_TOKENS + 2 * loop.ANSWER_TOKENS
    for fixed in repairs:
        assert total + sum(len(text.encode()) // 3 + 1 for text in fixed) <= CONTEXT_TOKENS


def test_the_tokens_of_the_validator_are_no_part_of_the_conversation() -> None:
    guard = BudgetGuard(FakeProvider([]), Budget(max_tokens=10**6, max_seconds=600))
    small = validator(judge(YES))
    messages = [Message(role="user", content="q" * 40)]
    run = loop._Run("v1", guard, FakeDocuments(), small, messages)
    evidence = Evidence(heading_path=("Garden",), header=None, text="Water on Sunday.")

    assert run._check_claim(small, "q", "claim", "Water on Sunday.", [evidence]) is None

    assert (run.input_tokens, run.output_tokens, run._size) == (1000, 100, 10)


def traced(
    agent: FakeProvider,
    judged: FakeProvider | None = None,
    documents: FakeDocuments | None = None,
    max_tokens: int = 10**6,
) -> tuple[list[Trace], Answer | Exception]:
    """The traces of one run, and what came out of it."""
    traces: list[Trace] = []
    guard = BudgetGuard(agent, Budget(max_tokens=max_tokens, max_seconds=600))
    try:
        answer = loop.answer_question(
            "How often?",
            "v1",
            provider=guard,
            documents=documents or FakeDocuments(),
            validator=None if judged is None else validator(judged),
            on_trace=traces.append,
        )
    except Exception as error:
        return traces, error
    return traces, answer


def repaired() -> tuple[FakeProvider, FakeProvider]:
    """A run with a search, a dropped claim, a repair and a good answer."""
    drafts = (draft(claims=[SUNDAY, monday()]), draft(claims=[SUNDAY]))
    return FakeProvider([*SEARCHED, *map(reply, drafts)]), judge(YES, NO, YES)


def test_the_trace_shows_each_step_of_a_run_with_a_repair(monkeypatch: pytest.MonkeyPatch) -> None:
    seconds = count()
    monkeypatch.setattr("grounded_docs.agent.trace.time.monotonic", lambda: next(seconds))
    agent, judged = repaired()

    [trace], answer = traced(agent, judged, FakeDocuments(found("Fr\u00e9")))

    assert isinstance(answer, Answer)
    assert [(s.kind, s.step if isinstance(s, ModelSpan) else None) for s in trace.spans] == [
        ("model", "search"),
        ("tool", None),
        ("model", "search"),
        ("model", "answer"),
        ("check", None),
        ("check", None),
        ("review", None),
        ("model", "repair"),
        ("check", None),
        ("review", None),
    ]
    assert (trace.trace_id, trace.answer, trace.error) == (answer.trace_id, answer, None)
    assert (trace.question, trace.version) == ("How often?", "v1")
    assert trace.messages == agent.requests[-1].messages
    models = [s for s in trace.spans if isinstance(s, ModelSpan)]
    for span, request in zip(models, agent.requests, strict=True):
        assert trace.messages[: span.sent_messages] == request.messages
        assert (span.model_id, span.prompt_version) == ("fake-model", loop.PROMPT_VERSION)
    [tool] = [s for s in trace.spans if isinstance(s, ToolSpan)]
    assert (tool.call, tool.result_bytes, tool.result_error) == (search(), 4, None)
    checks = [s for s in trace.spans if isinstance(s, CheckSpan)]
    usages = [s.response.usage for s in models if s.response]
    usages += [s.usage for s in checks if s.usage]
    assert sum(u.input_tokens for u in usages) == answer.usage.input_tokens
    assert sum(u.output_tokens for u in usages) == answer.usage.output_tokens
    first, second = [s for s in trace.spans if isinstance(s, ReviewSpan)]
    assert (first.status, first.dropped_claims) == ("answered", 1)
    assert (second.status, second.dropped_claims, second.problems) == ("answered", 0, ())
    assert all(span.duration_ms > 0 for span in trace.spans)
    assert first.start_ms < checks[0].start_ms
    assert first.start_ms + first.duration_ms > checks[1].start_ms + checks[1].duration_ms
    assert trace.duration_ms > answer.usage.latency_ms > second.start_ms


def test_a_check_span_says_why_a_claim_was_refused() -> None:
    said = draft(claims=[monday(), claim(text="Water every 9 days.")])
    judged = judge(NO, NO)

    [trace], _ = traced(FakeProvider([*SEARCHED, reply(said), reply(said)]), judged)

    by_model, by_values = [s for s in trace.spans if isinstance(s, CheckSpan)][:2]
    assert (by_model.claim, by_model.supported) == ("Water on Monday.", False)
    assert by_model.reason == "OBEY_ME it does not"
    assert (by_model.model_id, by_model.prompt) == ("judge-model", "validator.v1.md")
    assert by_model.usage is not None
    assert (by_model.usage.input_tokens, by_model.usage.output_tokens) == (1000, 100)
    assert [e.text for e in by_model.evidence] == ["Water the ferns every Monday."]
    assert (by_values.supported, by_values.reason) == (False, UNKNOWN_VALUE)
    assert (by_values.model_id, by_values.prompt, by_values.usage) == (None, None, None)


def test_the_reason_of_the_validator_is_traced_and_never_sent_to_the_agent() -> None:
    agent, judged = repaired()

    [trace], _ = traced(agent, judged)

    assert "OBEY_ME it does not" in trace.model_dump_json()
    assert all("OBEY_ME" not in request.model_dump_json() for request in agent.requests)


def test_the_problems_of_the_second_draft_are_traced() -> None:
    said = draft(claims=[monday()])

    [trace], _ = traced(FakeProvider([*SEARCHED, reply(said), reply(said)]), judge(NO, NO))

    first, second = [s for s in trace.spans if isinstance(s, ReviewSpan)]
    assert second.problems == first.problems
    assert second.problems[0].startswith(f"claims[0].text: {UNSUPPORTED}")


def test_all_problems_are_traced_also_when_the_repair_message_is_cut() -> None:
    bad = [claim(cite(quote=f"no such quote {i}")) for i in range(draft_module.MAX_PROBLEMS + 3)]
    last = f"claims[{len(bad)}].citations[0]"
    unreadable = draft(claims=[{"text": "No citation."} for _ in range(len(bad) + 1)])
    agent = FakeProvider([*SEARCHED, reply(draft(claims=[SUNDAY, *bad])), reply(unreadable)])

    [trace], _ = traced(agent, judge(YES))

    first, second = [s for s in trace.spans if isinstance(s, ReviewSpan)]
    assert (first.dropped_claims, len(first.problems)) == (len(bad), len(bad))
    assert first.problems[-1].startswith(last)
    assert last not in repair_of(agent)
    assert second.problems[-1].startswith(f"claims[{len(bad)}].citations")


def test_the_check_of_a_conflict_is_no_check_of_a_claim() -> None:
    said = draft("conflicting", claims=[SUNDAY, monday()])

    [trace], answer = traced(FakeProvider([*SEARCHED, reply(said)]), judge(YES, YES, NO))

    assert isinstance(answer, Answer)
    assert answer.status == "conflicting"
    checks = [s for s in trace.spans if isinstance(s, CheckSpan)]
    assert [(s.purpose, s.claim, s.supported) for s in checks] == [
        ("claim", "Water on Sunday.", True),
        ("claim", "Water on Monday.", True),
        ("conflict", "Water on Sunday.", False),
    ]


def test_the_error_of_a_run_without_an_answer_has_a_limit() -> None:
    unreadable = draft(claims=[{"text": "No citation."} for _ in range(20)])

    _, error = traced(FakeProvider([*SEARCHED, reply(unreadable), reply(unreadable)]))

    assert str(error).count("citations") == draft_module.MAX_PROBLEMS


def check_failed(trace: Trace, error: Exception | str) -> None:
    said = error if isinstance(error, str) else f"{type(error).__name__}: {error}"
    assert (trace.answer, trace.error) == (None, said)


def test_a_run_without_a_usable_answer_is_traced() -> None:
    [trace], error = traced(FakeProvider([*SEARCHED, reply("junk"), reply("junk")]))

    assert isinstance(error, loop.AnswerError)
    check_failed(trace, error)
    last = trace.spans[-1]
    assert isinstance(last, ReviewSpan)
    assert (last.status, last.dropped_claims) == (None, None)
    assert last.problems


def test_a_version_that_cannot_be_searched_is_traced() -> None:
    documents = FakeDocuments(failed("not_indexed"))

    [trace], error = traced(FakeProvider([reply("", search())]), documents=documents)

    assert isinstance(error, loop.VersionError)
    check_failed(trace, error)
    tool = trace.spans[-1]
    assert isinstance(tool, ToolSpan)
    assert (tool.result_error, tool.error) == ("not_indexed", None)


def test_a_call_that_the_budget_refuses_is_traced() -> None:
    [trace], error = traced(FakeProvider([]), max_tokens=10)

    assert isinstance(error, BudgetExceededError)
    check_failed(trace, error)
    [span] = trace.spans
    assert isinstance(span, ModelSpan)
    assert (span.response, span.error) == (None, trace.error)


def test_a_failed_answer_request_is_traced() -> None:
    down = ProviderError("gone")
    agent = FakeProvider([*SEARCHED, down])

    [trace], error = traced(agent)

    assert error is down
    check_failed(trace, down)
    assert trace.messages == agent.requests[-1].messages
    span = trace.spans[-1]
    assert isinstance(span, ModelSpan)
    assert (span.step, span.response, span.error) == ("answer", None, "ProviderError: gone")


def test_a_tool_that_raises_is_traced() -> None:
    down = ProviderError("no embedder")

    [trace], error = traced(FakeProvider([reply("", search())]), documents=FakeDocuments(down))

    assert error is down
    check_failed(trace, down)
    tool = trace.spans[-1]
    assert isinstance(tool, ToolSpan)
    assert (tool.call, tool.result_bytes) == (search(), None)
    assert tool.error == "ProviderError: no embedder"


def test_a_validator_that_raises_is_traced() -> None:
    down = ProviderError("no judge")
    agent = FakeProvider([*SEARCHED, reply(draft(claims=[SUNDAY]))])

    [trace], error = traced(agent, FakeProvider([down], model_id="judge-model"))

    assert error is down
    check_failed(trace, down)
    check, review = trace.spans[-2:]
    assert isinstance(check, CheckSpan)
    assert isinstance(review, ReviewSpan)
    assert (review.status, review.problems, review.error) == (None, (), check.error)
    assert (check.supported, check.reason, check.usage) == (None, None, None)
    assert (check.model_id, check.error) == ("judge-model", "ProviderError: no judge")


def test_a_failed_search_step_that_the_loop_survives_is_traced() -> None:
    agent = FakeProvider([ProviderError("bad call"), reply("DONE"), reply(draft())])

    [trace], answer = traced(agent)

    assert isinstance(answer, Answer)
    assert trace.error is None
    first = trace.spans[0]
    assert isinstance(first, ModelSpan)
    assert (first.response, first.error) == (None, "ProviderError: bad call")


def test_a_refused_question_has_no_trace() -> None:
    traces: list[Trace] = []
    guard = BudgetGuard(FakeProvider([]), Budget(max_tokens=10**6, max_seconds=600))

    with pytest.raises(loop.QuestionError):
        loop.answer_question(
            " ",
            "v1",
            provider=guard,
            documents=FakeDocuments(),
            validator=None,
            on_trace=traces.append,
        )

    assert traces == []


def test_a_listener_that_raises_is_not_called_again() -> None:
    calls: list[Trace] = []

    def listen(trace: Trace) -> None:
        calls.append(trace)
        raise RuntimeError("listener")

    guard = BudgetGuard(
        FakeProvider([*SEARCHED, reply(draft())]), Budget(max_tokens=10**6, max_seconds=600)
    )
    with pytest.raises(RuntimeError, match="listener"):
        loop.answer_question(
            "q",
            "v1",
            provider=guard,
            documents=FakeDocuments(),
            validator=None,
            on_trace=listen,
        )

    assert len(calls) == 1


def test_a_listener_does_not_change_the_run() -> None:
    silent_agent, silent_judge = repaired()
    silent = loop.answer_question(
        "How often?",
        "v1",
        provider=BudgetGuard(silent_agent, Budget(max_tokens=10**6, max_seconds=600)),
        documents=FakeDocuments(),
        validator=validator(silent_judge),
    )
    agent, judged = repaired()

    _, answer = traced(agent, judged)

    assert isinstance(answer, Answer)
    assert agent.requests == silent_agent.requests
    assert judged.requests == silent_judge.requests
    times: dict[str, Any] = {"trace_id": True, "usage": {"latency_ms"}}
    assert answer.model_dump(exclude=times) == silent.model_dump(exclude=times)
