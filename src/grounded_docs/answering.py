"""What `api` and `cli` share: an agent, a validator and a budget, made from the settings."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial

from grounded_docs.agent.loop import answer_question
from grounded_docs.agent.prompts import load_validator_prompt
from grounded_docs.agent.tools import DocumentTools
from grounded_docs.agent.trace import write_trace
from grounded_docs.config import (
    AgentSettings,
    BudgetSettings,
    RetrievalSettings,
    TraceSettings,
    ValidatorSettings,
)
from grounded_docs.domain.answer import Answer
from grounded_docs.domain.document import Chunk
from grounded_docs.llm.adapters.ollama import OllamaEmbedder, OllamaProvider
from grounded_docs.llm.budget import Budget, BudgetGuard
from grounded_docs.retrieval.embedder import MODEL_ID
from grounded_docs.store.db import Conn
from grounded_docs.validate.entailment import Validator


class UnknownPromptError(ValueError):
    """GDOCS_VALIDATOR_PROMPT names a file that does not exist."""


@dataclass(frozen=True)
class AskSettings:
    """What answers the questions. Read once for a run, or a changed `.env` would change it in the
    middle."""

    model: str
    budget: BudgetSettings
    retrieval: RetrievalSettings
    validator: ValidatorSettings
    trace: TraceSettings


def ask_settings(model: str | None) -> AskSettings:
    return AskSettings(
        model=model or AgentSettings().agent_model,
        budget=BudgetSettings(),
        retrieval=RetrievalSettings(),
        validator=ValidatorSettings(),
        trace=TraceSettings(),
    )


def answerer(
    settings: AskSettings, on_found: Callable[[Sequence[Chunk]], None] | None = None
) -> Callable[[Conn, str, str], Answer]:
    """What answers one question from one version, with a budget of its own."""
    seconds = settings.budget.max_seconds
    budget = Budget(settings.budget.max_tokens, seconds)
    # The same limit for one call: a call that uses it up leaves no time for another one.
    provider = BudgetGuard(OllamaProvider(settings.model, max_seconds=seconds), budget)
    embedder = OllamaEmbedder(MODEL_ID, on_tokens=budget.add_tokens)
    retrieval = settings.retrieval
    validator = _validator(settings.validator, budget, seconds)
    folder = settings.trace.trace_dir
    on_trace = None if folder is None else partial(write_trace, folder=folder)

    def answer(conn: Conn, question: str, version: str) -> Answer:
        documents = DocumentTools(
            conn,
            embedder,
            strategy=retrieval.chunker,
            mode=retrieval.retrieval,
            on_found=on_found,
        )
        return answer_question(
            question,
            version,
            provider=provider,
            documents=documents,
            validator=validator,
            on_trace=on_trace,
        )

    return answer


def _validator(settings: ValidatorSettings, budget: Budget, seconds: float) -> Validator | None:
    if not settings.validator:
        return None
    # Its own guard over the same budget, so that both models share the caps.
    provider = BudgetGuard(OllamaProvider(settings.validator_model, max_seconds=seconds), budget)
    try:
        prompt = load_validator_prompt(settings.validator_prompt)
    except FileNotFoundError:
        raise UnknownPromptError(f"there is no prompt {settings.validator_prompt}") from None
    return Validator(provider, prompt, settings.validator_prompt)
