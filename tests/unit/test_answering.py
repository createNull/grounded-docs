from pathlib import Path

import pytest

from grounded_docs.answering import UnknownPromptError, answerer, ask_settings


def test_a_validator_prompt_that_does_not_exist_is_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)  # away from the developer's `.env`
    monkeypatch.setenv("GDOCS_VALIDATOR", "on")
    monkeypatch.setenv("GDOCS_VALIDATOR_PROMPT", "validator.v999.md")

    with pytest.raises(UnknownPromptError, match="there is no prompt validator.v999.md"):
        answerer(ask_settings("answer-model"))
