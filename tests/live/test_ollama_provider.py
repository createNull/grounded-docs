"""The real chat models. Needs Ollama with both agent models and the validator model pulled."""

import httpx
import pytest
from pydantic import BaseModel, ConfigDict

from grounded_docs.agent.prompts import load_validator_prompt
from grounded_docs.llm.adapters.ollama import OllamaProvider, _as_text
from grounded_docs.llm.base import LLMRequest, Message, ProviderError
from grounded_docs.llm.budget import Budget, BudgetGuard, max_input_tokens
from grounded_docs.validate.entailment import Validator
from grounded_docs.validate.evidence import Evidence
from tools.record_ollama import (
    AGENT_MODELS,
    ANSWER_SCHEMA,
    QUESTION,
    SCHEDULE_TOOL,
    SMALL_CONTEXT,
    SYSTEM,
    TOO_LONG,
    long_conversation,
)

pytestmark = pytest.mark.live

OLLAMA = "http://localhost:11434"
VALIDATOR_MODEL = "qwen3.5:2b-q4_K_M"  # ADR-0004

REQUESTS = {
    "system_and_user": LLMRequest(messages=(SYSTEM, QUESTION), max_tokens=20),
    # Without a system message, a chat template can add a long one of its own.
    "user_only": LLMRequest(messages=(QUESTION,), max_tokens=20),
    "tools": LLMRequest(messages=(SYSTEM, QUESTION), max_tokens=20, tools=(SCHEDULE_TOOL,)),
    "output_schema": LLMRequest(
        messages=(SYSTEM, QUESTION), max_tokens=20, output_schema=ANSWER_SCHEMA
    ),
}


class Answer(BaseModel):
    """The model of `ANSWER_SCHEMA`."""

    model_config = ConfigDict(extra="forbid", strict=True)

    evidence: str
    answer: str


@pytest.fixture(params=AGENT_MODELS)
def model(request: pytest.FixtureRequest) -> str:
    return str(request.param)


def test_a_tool_loop_ends_in_an_answer_that_fits_the_schema(model: str) -> None:
    provider = OllamaProvider(model)
    messages = [Message(role="system", content="Look up the schedule before you answer."), QUESTION]
    called = False
    for _ in range(4):
        request = LLMRequest(messages=tuple(messages), max_tokens=500, tools=(SCHEDULE_TOOL,))
        message = provider.generate(request).message
        messages.append(message)
        if not message.tool_calls:
            break
        called = True
        messages += [
            Message(
                role="tool",
                content="The coffee machine is descaled on Friday afternoon.",
                tool_name=call.name,
            )
            for call in message.tool_calls
        ]
    assert called

    # Tools and the schema never go into one request, so the answer is asked for last.
    messages.append(Message(role="user", content="Now answer as JSON."))
    final = provider.generate(
        LLMRequest(messages=tuple(messages), max_tokens=500, output_schema=ANSWER_SCHEMA)
    )

    assert not final.truncated
    assert "friday" in Answer.model_validate_json(final.message.content).answer.lower()


@pytest.mark.parametrize("name", REQUESTS)
def test_the_input_tokens_stay_within_the_estimate(model: str, name: str) -> None:
    request = REQUESTS[name]

    usage = OllamaProvider(model).generate(request).usage

    assert 0 < usage.input_tokens <= max_input_tokens(request)


def test_a_prompt_over_the_context_is_refused_and_not_cut(model: str) -> None:
    provider = OllamaProvider(model, context_tokens=SMALL_CONTEXT)
    request = LLMRequest(messages=long_conversation(), max_tokens=20)

    with pytest.raises(ProviderError, match=TOO_LONG):
        provider.generate(request)


@pytest.mark.parametrize("name", [*AGENT_MODELS, VALIDATOR_MODEL])
def test_no_text_of_a_message_is_a_control_token(name: str) -> None:
    """Every special token of the vocabulary stays text: it then takes more than one token."""
    shown = httpx.post(f"{OLLAMA}/api/show", json={"model": name, "verbose": True}, timeout=60)
    info = shown.json()["model_info"]
    kinds = zip(info["tokenizer.ggml.tokens"], info["tokenizer.ggml.token_type"], strict=True)
    special = {token for token, kind in kinds if kind in (3, 4)}  # control and user-defined
    assert special

    changed = {token: str(_as_text(token)) for token in special}

    assert [token for token, text in changed.items() if any(s in text for s in special)] == []

    # And the model's tokenizer agrees.
    def tokens(text: str) -> int:
        messages = (SYSTEM, Message(role="user", content=f"x {text}"))
        request = LLMRequest(messages=messages, max_tokens=1)
        return OllamaProvider(name).generate(request).usage.input_tokens

    sample = sorted(special)[:20]
    assert tokens("".join(sample)) - tokens("") > 2 * len(sample)


def test_the_validator_accepts_a_paraphrase_and_refuses_another_thing() -> None:
    budget = Budget(max_tokens=20_000, max_seconds=300)
    name = "validator.v1.md"
    provider = BudgetGuard(OllamaProvider(VALIDATOR_MODEL), budget)
    validator = Validator(provider, load_validator_prompt(name), name)
    passage = Evidence(
        heading_path=("Garden", "Ferns"), header=None, text="Water the ferns every Sunday."
    )

    paraphrase, _ = validator.judge("Ferns are watered each Sunday.", [passage])
    other_thing, _ = validator.judge("Roses are watered each Sunday.", [passage])

    assert paraphrase.supported
    assert not other_thing.supported
