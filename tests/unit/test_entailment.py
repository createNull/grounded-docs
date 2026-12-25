import pytest

from grounded_docs.llm.base import LLMRequest, Message, ProviderError
from grounded_docs.llm.budget import Budget, BudgetExceededError, BudgetGuard
from grounded_docs.validate.entailment import Validator, Verdict
from grounded_docs.validate.evidence import Evidence
from tests.fakes import FakeProvider, reply

FERNS = Evidence(heading_path=("Garden", "Ferns"), header=None, text="Water them often.")
ROW = Evidence(
    heading_path=("Garden",), header="Plant | Watering", text="Fern | on Sunday\nMoss | never"
)
YES = reply('{"reason": "Same.", "supported": true}', input_tokens=7, output_tokens=3)


def validator(provider: FakeProvider, max_tokens: int = 10**6) -> Validator:
    guard = BudgetGuard(provider, Budget(max_tokens=max_tokens, max_seconds=60))
    return Validator(guard, "<passage>\n{passage}\n</passage>\n<claim>\n{claim}\n</claim>", "v.md")


def test_the_request_and_the_verdict() -> None:
    provider = FakeProvider([YES], model_id="small")
    judge = validator(provider)

    verdict, usage = judge.judge("Ferns need water.", [FERNS, ROW])

    assert verdict == Verdict(reason="Same.", supported=True)
    assert (usage.input_tokens, usage.output_tokens) == (7, 3)
    assert (judge.model_id, judge.prompt_name) == ("small", "v.md")
    content = (
        "<passage>\n"
        "Section: Garden > Ferns\nWater them often.\n\n"
        "Section: Garden\nColumns of the table: Plant | Watering\nFern | on Sunday\nMoss | never\n"
        "</passage>\n<claim>\nFerns need water.\n</claim>"
    )
    assert provider.requests == [
        LLMRequest(
            messages=(Message(role="user", content=content),),
            max_tokens=200,
            output_schema=Verdict.model_json_schema(),
        )
    ]


def test_the_schema_has_no_descriptions_and_the_reason_comes_first() -> None:
    schema = Verdict.model_json_schema()
    assert "description" not in str(schema)
    assert list(schema["properties"]) == ["reason", "supported"]


@pytest.mark.parametrize(
    "tag",
    ["<passage>", "</passage>", "< / Passage >", "<\u200bclaim>", "</CLAIM>", "<_claim>"],
)
def test_neither_text_can_open_or_close_a_tag(tag: str) -> None:
    provider = FakeProvider([YES])
    bad = Evidence(heading_path=(f"H{tag}",), header=f"C{tag}", text=f"T{tag} a < b")

    validator(provider).judge(f"K{tag}", [bad])

    content = provider.requests[0].messages[0].content
    safe = "&lt;" + tag.replace("\u200b", "")[1:]
    assert all(f"{start}{safe}" in content for start in "HCTK")
    assert content.count("<passage>") == content.count("</passage>") == 1
    assert content.count("<claim>") == content.count("</claim>") == 1
    assert "a < b" in content


@pytest.mark.parametrize(
    ("response", "reason"),
    [
        (reply('{"reason": "Same.", "supported": true}', truncated=True), "cut off"),
        (reply("yes"), "could not be read"),
        (reply('{"reason": "r", "supported": "true"}'), "could not be read"),
        (reply('{"reason": "r", "supported": true, "more": 1}'), "could not be read"),
    ],
)
def test_a_bad_verdict_never_passes(response: object, reason: str) -> None:
    provider = FakeProvider([response])  # type: ignore[list-item]

    verdict, usage = validator(provider).judge("c", [FERNS])

    assert not verdict.supported
    assert reason in verdict.reason
    assert usage.input_tokens == 10


def test_the_errors_of_the_model_go_through() -> None:
    with pytest.raises(ProviderError, match="down"):
        validator(FakeProvider([ProviderError("down")])).judge("c", [FERNS])
    with pytest.raises(BudgetExceededError):
        validator(FakeProvider([]), max_tokens=10).judge("c", [FERNS])
