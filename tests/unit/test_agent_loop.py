import json
from collections.abc import Iterable
from typing import Any

import pytest

from grounded_docs.agent import draft as draft_module
from grounded_docs.agent import loop
from grounded_docs.agent.draft import draft_schema
from grounded_docs.agent.prompts import load_prompts, load_validator_prompt
from grounded_docs.agent.tools import MAX_QUERY_CHARS, TOOLS, ErrorCode, ToolResult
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
    times = iter([10.0, 12.5])
    provider = BudgetGuard(
        FakeProvider([*SEARCHED, reply(draft())]),
        Budget(max_tokens=10**6, max_seconds=600, clock=lambda: 0.0),
    )
    monkeypatch.setattr("grounded_docs.agent.loop.time.monotonic", lambda: next(times))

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
    documents = FakeDocuments(failed(), failed("unknown_section"))

    ask(provider, documents)

    assert documents.calls == [read("wrong"), search("How often do I water the ferns?")]
    assert len(provider.requests) == 4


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
    documents = FakeDocuments(failed())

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

    assert run._check_claim(small, "q", "Water on Sunday.", [evidence]) is None

    assert (run.input_tokens, run.output_tokens, run._size) == (1000, 100, 10)
