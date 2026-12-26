import json
import re
from collections.abc import Sequence

import psycopg
import pytest
from pydantic import JsonValue

from grounded_docs.agent.loop import answer_question
from grounded_docs.agent.tools import DocumentTools, ToolResult
from grounded_docs.config import DatabaseSettings
from grounded_docs.domain.answer import Citation
from grounded_docs.domain.document import Block, Document, SearchMode, Section, Strategy
from grounded_docs.domain.text import visible_text
from grounded_docs.llm.base import ProviderError, ToolCall
from grounded_docs.llm.budget import Budget, BudgetGuard
from grounded_docs.retrieval.indexing import index_version
from grounded_docs.store import repository as repo
from grounded_docs.store.db import Conn, connect
from tests.fakes import FakeEmbedder, FakeProvider, reply

pytestmark = pytest.mark.integration

PASSAGE = re.compile(
    r'<untrusted_passage version="([^"]*)" section_id="([^"]*)" page="([^"]*)"'
    r'( hidden_suspect="true")?>\n(.*?)\n</untrusted_passage>',
    re.DOTALL,
)


def block(text: str, page: int = 1, hidden: bool = False) -> Block:
    return Block(kind="paragraph", text=text, page=page, hidden_suspect=hidden)


def section(section_id: str, *blocks: Block) -> Section:
    path = tuple(part.title() for part in section_id.split("/"))
    return Section(section_id=section_id, heading_path=path, blocks=blocks)


LAMPS = (
    block("Lamps are dusted on Mondays.\u00ad"),
    block("Each lamp has a brass switch."),
    block("Spare bulbs sit in the blue drawer.", page=2),
    block("A secret note about lamps.", page=2, hidden=True),
)


def save(
    conn: Conn,
    version: str,
    *sections: Section,
    index: bool = True,
    model: str = "fake",
) -> None:
    repo.save_document(conn, Document(version=version, sections=sections), "hash")
    if index:
        index_version(conn, version, FakeEmbedder(model))


@pytest.fixture
def stored(conn: Conn) -> Conn:
    save(conn, "v1", section("garden", block("Water the ferns.")), section("house/lamps", *LAMPS))
    return conn


def document_tools(
    conn: Conn, strategy: Strategy = "section", mode: SearchMode = "hybrid", model: str = "fake"
) -> DocumentTools:
    return DocumentTools(conn, FakeEmbedder(model), strategy=strategy, mode=mode)


def run(
    conn: Conn,
    name: str,
    *,
    strategy: Strategy = "section",
    mode: SearchMode = "hybrid",
    **arguments: JsonValue,
) -> ToolResult:
    return document_tools(conn, strategy, mode).run(ToolCall(name=name, arguments=arguments))


def passages(result: ToolResult) -> list[tuple[str, str, str, bool, str]]:
    return [(v, s, p, bool(h), text) for v, s, p, h, text in PASSAGE.findall(result.content)]


def assert_quotable(conn: Conn, found: Sequence[tuple[str, str, str, bool, str]]) -> None:
    assert found
    for version, section_id, _, _, text in found:
        source = repo.load_section(conn, version, section_id)
        assert source is not None
        assert text in visible_text(source.text)


@pytest.mark.parametrize("strategy", ["fixed", "section"])
def test_search_shows_quotable_passages(stored: Conn, strategy: Strategy) -> None:
    result = run(stored, "search_docs", strategy=strategy, query="brass lamp", version="v1")

    assert result.error is None
    assert result.content.startswith(
        'You asked: search_docs with query "brass lamp", version "v1".\n'
    )
    found = passages(result)
    assert_quotable(stored, found)
    assert "House > Lamps" not in result.content
    flags = {(text, hidden) for _, _, _, hidden, text in found}
    assert ("A secret note about lamps.", True) in flags
    assert all(hidden == ("secret" in text) for text, hidden in flags)
    assert "text that a reader of the PDF may not see" in result.content


def test_the_found_chunks_go_to_on_found(stored: Conn) -> None:
    found: list[list[str]] = []
    tools = DocumentTools(
        stored,
        FakeEmbedder("fake"),
        strategy="section",
        mode="keyword",
        on_found=lambda chunks: found.append([chunk.section_id for chunk in chunks]),
    )

    def call(name: str, **arguments: JsonValue) -> None:
        tools.run(ToolCall(name=name, arguments=arguments))

    call("search_docs", query="ferns", version="v1")
    call("search_docs", query="submarine", version="v1")
    call("search_docs", query="ferns", version="v9")  # an error is no search
    call("read_section", section_id="garden", version="v1")

    assert found == [["garden"], []]


def test_search_uses_the_chunks_of_its_strategy(conn: Conn) -> None:
    long = [block(f"Lamp number {n} has a brass switch and a green shade.") for n in range(12)]
    save(conn, "v1", section("house/lamps", *long, block("The last lamp.", page=2)))
    for strategy in ("fixed", "section"):
        chunks = repo.load_chunks(conn, "v1", strategy)
        assert any(chunk.page_end == 2 for chunk in chunks)

        found = passages(run(conn, "search_docs", strategy=strategy, query="lamp", version="v1"))

        assert {(page, text) for _, _, page, _, text in found} == {
            ("1" if c.page_end == 1 else f"{c.page_start}-2", c.section_text) for c in chunks
        }
    fixed, whole = (repo.load_chunks(conn, "v1", s) for s in ("fixed", "section"))
    assert {c.section_text for c in fixed} != {c.section_text for c in whole}


def test_search_returns_at_most_k(stored: Conn) -> None:
    result = run(stored, "search_docs", query="lamps", version="v1", k="1")
    assert len(passages(result)) == 1


def test_search_without_a_hit_is_a_normal_result(stored: Conn) -> None:
    result = run(stored, "search_docs", mode="keyword", query="submarine", version="v1")
    assert result.error is None
    assert "No passage matches" in result.content


@pytest.mark.parametrize("query", ["lamp\x00s", "lamp\ud800s", "lamp\u200bs"])
def test_a_query_with_unseen_characters_works(stored: Conn, query: str) -> None:
    result = run(stored, "search_docs", query=query, version="v1")
    assert result.error is None
    assert 'query "lamps"' in result.content
    assert passages(result)


def test_read_section_joins_blocks_of_one_page_and_flag(stored: Conn) -> None:
    result = run(stored, "read_section", section_id="house/lamps", version="v1")

    assert result.error is None
    assert result.content.startswith(
        'You asked: read_section with section_id "house/lamps", version "v1".\n'
    )
    assert passages(result) == [
        (
            "v1",
            "house/lamps",
            "1",
            False,
            "Lamps are dusted on Mondays.\n\nEach lamp has a brass switch.",
        ),
        ("v1", "house/lamps", "2", False, "Spare bulbs sit in the blue drawer."),
        ("v1", "house/lamps", "2", True, "A secret note about lamps."),
    ]
    assert_quotable(stored, passages(result))


def test_read_section_does_not_join_to_something_too_long(conn: Conn) -> None:
    small = [f"{n} " + "lamp " * 180 for n in range(3)]  # about 900 bytes each
    big = [f"{n} " + "lamp " * 400 for n in range(4)]  # about 2,000 bytes each
    save(conn, "v1", section("house", *map(block, [*small, *big])), index=False)

    result = run(conn, "read_section", section_id="house", version="v1")

    shown = [f"{small[0]}\n\n{small[1]}", small[2], *big[:2]]
    assert [text for *_, text in passages(result)] == shown
    assert "Shown: 4 of 6 passages." in result.content


def test_a_section_without_text(conn: Conn) -> None:
    save(conn, "v1", section("house"), section("house/lamps", block("Text.")))
    result = run(conn, "read_section", section_id="house", version="v1")
    assert result.error is None
    assert "no text of its own" in result.content


@pytest.mark.parametrize(
    ("name", "arguments", "code"),
    [
        ("read_section", {"section_id": "house/roof", "version": "v1"}, "unknown_section"),
        ("read_section", {"section_id": "a\x00b\ud800", "version": "v1"}, "unknown_section"),
        ("read_section", {"section_id": "house/lamps", "version": "v9"}, "unknown_version"),
        ("search_docs", {"query": "lamps", "version": "v9"}, "unknown_version"),
        ("compare_versions", {"section_id": "house/roof"}, "unknown_section"),
    ],
)
def test_unknown_things_are_typed_errors(
    stored: Conn, name: str, arguments: dict[str, JsonValue], code: str
) -> None:
    result = document_tools(stored).run(ToolCall(name=name, arguments=arguments))

    assert result.error == code
    assert f"Error from {name}: {code}." in result.content
    if code == "unknown_version":
        assert 'stored versions: "v1".' in result.content


def test_a_version_without_an_index(conn: Conn) -> None:
    save(conn, "v1", section("garden", block("Ferns.")), index=False)

    result = run(conn, "search_docs", query="ferns", version="v1")

    assert result.error == "not_indexed"
    assert result.content.startswith('You asked: search_docs with query "ferns", version "v1".')
    assert "Do not answer from another version" in result.content


def test_a_failure_that_is_not_the_mistake_of_the_model_is_raised(
    stored: Conn, test_settings: DatabaseSettings
) -> None:
    class Broken(FakeEmbedder):
        def embed(self, texts: Sequence[str]) -> list[list[float]]:
            raise ProviderError("Ollama is not reachable")

    call = ToolCall(name="search_docs", arguments={"query": "a new query", "version": "v1"})
    with pytest.raises(ProviderError, match="not reachable"):
        DocumentTools(stored, Broken(), strategy="section", mode="hybrid").run(call)
    # The connection can still be used.
    assert run(stored, "read_section", section_id="garden", version="v1").error is None

    closed = connect(test_settings)
    closed.close()
    with pytest.raises(psycopg.OperationalError):
        run(closed, "read_section", section_id="garden", version="v1")


def test_compare_shows_what_changed(conn: Conn) -> None:
    old = (
        block("Lamps are dusted on Mondays."),
        block("Each lamp has a brass switch."),
        block("Shades are green."),
        block("Old bulbs.", page=2),
    )
    new = (
        block("Lamps are dusted on Fridays."),
        block("Each  lamp has a\nbrass switch.", page=5),  # another page and wrap: no change
        block("Shades are\u200b green.", page=5),
        block("Old bulbs.", page=6, hidden=True),
    )
    save(conn, "v1", section("house/lamps", *old), index=False)
    save(conn, "v2", section("house/lamps", *new), index=False)

    result = run(conn, "compare_versions", section_id="house/lamps")

    assert result.error is None
    assert result.content.startswith('You asked: compare_versions with section_id "house/lamps".\n')
    assert (
        '"v1" to "v2": the section changed. Paragraphs and tables that stay the same: 2.'
        in result.content
    )
    assert [(v, p, h, text) for v, _, p, h, text in passages(result)] == [
        ("v1", "1", False, "Lamps are dusted on Mondays."),
        ("v1", "2", False, "Old bulbs."),
        ("v2", "1", False, "Lamps are dusted on Fridays."),
        ("v2", "6", True, "Old bulbs."),
    ]
    lines = result.content.splitlines()
    removed = lines.index('Changed, moved or removed text of "v1", passages: 2.')
    added = lines.index('Changed, moved or new text of "v2", passages: 2.')
    assert removed < lines.index("Lamps are dusted on Mondays.") < added
    assert_quotable(conn, passages(result))


def test_a_paragraph_that_a_page_end_cuts_is_no_change(conn: Conn) -> None:
    cut = (block("Each lamp has"), block("a brass switch.", page=2))
    save(conn, "v1", section("lamps", block("Each lamp has a brass switch.")), index=False)
    save(conn, "v2", section("lamps", *cut), index=False)

    result = run(conn, "compare_versions", section_id="lamps")

    assert '"v1" to "v2": the section has the same text.' in result.content


def test_compare_shows_a_text_that_moved_to_another_row(conn: Conn) -> None:
    texts = ("Basic | 5\nnew Pro | 9", "Basic | 5 new\nPro | 9")
    for version, text in zip(("v1", "v2"), texts, strict=True):
        table = Block(kind="table", text=text, page=1, hidden_suspect=False)
        save(conn, version, section("lamps", table), index=False)

    result = run(conn, "compare_versions", section_id="lamps")

    assert "the section changed. Paragraphs and tables that stay the same: 0." in result.content
    assert [text for *_, text in passages(result)] == list(texts)


def test_compare_goes_through_the_versions_in_natural_order(conn: Conn) -> None:
    lamps = section("house/lamps", block("Lamps."))
    other = section("garden", block("Ferns."))
    save(conn, "v10", lamps, index=False)
    save(conn, "v1", other, index=False)
    save(conn, "v2", lamps, index=False)
    save(conn, "v11", other, index=False)

    result = run(conn, "compare_versions", section_id="house/lamps")

    assert result.content.splitlines()[2:] == [
        '"v1" to "v2": the section is only in "v2", not in "v1".',
        '"v2" to "v10": the section has the same text.',
        '"v10" to "v11": the section is only in "v10", not in "v11".',
    ]


def test_compare_with_one_version(stored: Conn) -> None:
    result = run(stored, "compare_versions", section_id="house/lamps")
    assert result.error is None
    assert 'Only version "v1" is stored: there is nothing to compare.' in result.content


def test_no_transaction_stays_open(test_settings: DatabaseSettings) -> None:
    version = model = "tools-commit-test"
    try:
        with connect(test_settings) as setup:
            save(setup, version, section("garden", block("Ferns.")), model=model)
        with connect(test_settings) as idle:
            tools = document_tools(idle, model=model)
            for asked in (version, "v9"):
                arguments: dict[str, JsonValue] = {"query": "ferns", "version": asked}
                tools.run(ToolCall(name="search_docs", arguments=arguments))
                assert idle.info.transaction_status.name == "IDLE"
            idle.rollback()
            # The vector of the query was committed with the call.
            assert repo.load_cached_embeddings(idle, model, ["search_query: ferns"])
    finally:
        with connect(test_settings) as cleanup:
            cleanup.execute("DELETE FROM documents WHERE version = %s", (version,))
            cleanup.execute("DELETE FROM embedding_cache WHERE model_id = %s", (model,))


def test_a_section_is_read_by_version_and_id(stored: Conn) -> None:
    tools = document_tools(stored)
    assert tools.section("v1", "house/lamps") == section("house/lamps", *LAMPS)
    assert tools.section("v1", "house/roof") is None
    assert tools.section("v9", "house/lamps") is None


def test_the_loop_answers_from_the_stored_documents(stored: Conn) -> None:
    quote = "each lamp has a brass SWITCH. spare bulbs"
    draft = {
        "claims": [
            {
                "text": "Lamps have a switch.",
                "citations": [{"section_id": "house/lamps", "quote": quote}],
            }
        ],
        "status": "answered",
        "answer_text": "Each lamp has a switch.",
    }
    call = ToolCall(name="search_docs", arguments={"query": "brass lamp", "version": "v1"})
    provider = FakeProvider([reply("", call), reply("DONE"), reply(json.dumps(draft))])
    guard = BudgetGuard(provider, Budget(max_tokens=100_000, max_seconds=60))

    answer = answer_question(
        "Do lamps have a switch?",
        "v1",
        provider=guard,
        documents=document_tools(stored),
        validator=None,
    )

    assert "brass switch" in provider.requests[1].messages[-1].content
    assert answer.claims[0].citations == (
        Citation(
            doc_version="v1",
            page=1,
            section_id="house/lamps",
            quote="Each lamp has a brass switch.\n\nSpare bulbs",
        ),
    )
