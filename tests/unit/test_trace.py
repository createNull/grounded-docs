import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from grounded_docs.agent.trace import (
    CheckSpan,
    ModelSpan,
    Recorder,
    ReviewSpan,
    ToolSpan,
    Trace,
    write_trace,
)
from grounded_docs.llm.base import Message, ToolCall
from grounded_docs.validate.evidence import Evidence
from tests.fakes import reply

UNSEEN = "moss\u200b \u202e \x1b[2J caf\u00e9"


def trace(question: str = UNSEEN) -> Trace:
    """One span of each kind."""
    recorder = Recorder()
    call = ToolCall(name="search_docs", arguments={"query": UNSEEN, "version": "v1"})
    evidence = Evidence(heading_path=("Garden", "Moss"), header=None, text=UNSEEN)
    recorder.measure(
        lambda: reply("", call),
        lambda measured, response: ModelSpan(
            **measured,
            step="search",
            model_id="m",
            prompt_version="v2",
            sent_messages=1,
            response=response,
        ),
    )
    recorder.measure(
        lambda: 3,
        lambda measured, size: ToolSpan(
            **measured, call=call, result_bytes=size, result_error="unknown_section"
        ),
    )
    recorder.measure(
        lambda: False,
        lambda measured, supported: CheckSpan(
            **measured,
            purpose="claim",
            claim="Moss likes rain.",
            evidence=(evidence,),
            supported=supported,
            reason="no",
            model_id=None,
            prompt=None,
            usage=None,
        ),
    )
    recorder.measure(
        lambda: ("p",),
        lambda measured, problems: ReviewSpan(
            **measured, problems=problems or (), status=None, dropped_claims=None
        ),
    )
    return recorder.trace(question, "v1", [Message(role="user", content=UNSEEN)], None, "E: x")


def test_a_trace_is_written_under_its_id_and_can_be_read_again(tmp_path: Path) -> None:
    written = trace()
    folder = tmp_path / "not" / "there"

    write_trace(written, folder)

    [path] = folder.iterdir()
    assert path.name == f"{written.trace_id}.json"
    content = path.read_text(encoding="utf-8")
    assert content.endswith("}\n")
    assert Trace.model_validate_json(content) == written
    assert written.started_at.utcoffset() == timedelta(0)


def test_characters_that_nobody_sees_are_escaped_in_the_file(tmp_path: Path) -> None:
    written = trace()

    write_trace(written, tmp_path)

    content = (tmp_path / f"{written.trace_id}.json").read_bytes()
    assert content.isascii()
    for escape in (rb"\u200b", rb"\u202e", rb"\u001b"):
        assert escape in content
    assert b"\x1b" not in content


def test_the_start_is_not_the_time_when_the_trace_is_made() -> None:
    recorder = Recorder()
    later = datetime.now(UTC)

    assert recorder.trace("q", "v1", [], None, None).started_at <= later


def test_a_file_that_cannot_be_finished_is_not_left_as_a_trace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def fill_the_disk(path: Path, content: str, encoding: str) -> None:
        path.write_bytes(content[:10].encode(encoding))
        raise OSError("no space")

    monkeypatch.setattr(Path, "write_text", fill_the_disk)

    write_trace(trace(), tmp_path)

    assert [record.getMessage() for record in caplog.records] == [
        "the trace could not be written: no space"
    ]
    assert list(tmp_path.glob("*.json")) == []


def test_a_home_folder_that_does_not_exist_is_only_a_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.chdir(tmp_path)

    write_trace(trace(), Path("~no-such-user/traces"))

    [record] = caplog.records
    assert "the trace could not be written" in record.getMessage()
    assert list(tmp_path.iterdir()) == []


def test_a_folder_that_cannot_be_made_is_only_a_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    blocked = tmp_path / "file"
    blocked.write_text("in the way", encoding="utf-8")

    with caplog.at_level(logging.WARNING, logger="grounded_docs.agent.trace"):
        write_trace(trace(), blocked)

    [record] = caplog.records
    assert record.levelno == logging.WARNING
    assert "the trace could not be written" in record.getMessage()
    assert blocked.read_text(encoding="utf-8") == "in the way"


def test_text_that_is_no_valid_unicode_is_only_a_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    write_trace(trace("moss \udcff"), tmp_path)

    [record] = caplog.records
    assert "the trace could not be written" in record.getMessage()
    assert list(tmp_path.iterdir()) == []
