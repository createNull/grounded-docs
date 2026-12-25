"""Whether the passages that a claim cites say what it says, as a small model judges it."""

import re
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, ValidationError

from grounded_docs.domain.text import visible_text
from grounded_docs.domain.usage import Usage
from grounded_docs.llm.base import LLMRequest, Message
from grounded_docs.llm.budget import BudgetGuard
from grounded_docs.validate.evidence import Evidence

VERDICT_TOKENS = 200
# The "<" of a tag of the prompt, however it is written.
_TAG = re.compile(r"<(?=[\W_]{0,20}(?:passage|claim))", re.IGNORECASE)


# No docstring: it would go into the schema that the model reads.
class Verdict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    reason: str  # first, so that the model writes it before it decides
    supported: bool


def _neutralized(text: str) -> str:
    """Invisible characters go first, or one inside a tag would hide it."""
    return _TAG.sub("&lt;", visible_text(text))


def _passage(evidence: Evidence) -> str:
    lines = [f"Section: {' > '.join(evidence.heading_path)}"]
    if evidence.header is not None:
        lines.append(f"Columns of the table: {evidence.header}")
    return "\n".join([*lines, evidence.text])


class Validator:
    def __init__(self, provider: BudgetGuard, prompt: str, prompt_name: str) -> None:
        self._provider = provider
        self._prompt = prompt  # with the fields passage and claim
        self._prompt_name = prompt_name

    @property
    def prompt_name(self) -> str:
        return self._prompt_name

    @property
    def model_id(self) -> str:
        return self._provider.model_id

    def judge(self, claim: str, evidence: Sequence[Evidence]) -> tuple[Verdict, Usage]:
        """Raises `ProviderError` and `BudgetExceededError`."""
        passage = "\n\n".join(_passage(one) for one in evidence)
        content = self._prompt.format(passage=_neutralized(passage), claim=_neutralized(claim))
        request = LLMRequest(
            messages=(Message(role="user", content=content),),
            max_tokens=VERDICT_TOKENS,
            output_schema=Verdict.model_json_schema(),
        )
        response = self._provider.generate(request)
        # A claim never passes unchecked.
        if response.truncated:
            return Verdict(reason="the verdict was cut off", supported=False), response.usage
        try:
            verdict = Verdict.model_validate_json(response.message.content)
        except ValidationError:
            verdict = Verdict(reason="the verdict could not be read", supported=False)
        return verdict, response.usage
