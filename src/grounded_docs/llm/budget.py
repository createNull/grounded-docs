"""The caps on one run, and the provider that holds every call to them."""

import time
from collections.abc import Callable

from grounded_docs.llm.base import LLMProvider, LLMRequest, LLMResponse

# Room for what a model's chat template adds to the text, such as tool instructions. Without a
# system message, the template of Ministral 3 adds a default one of 550 tokens.
TEMPLATE_TOKENS = 1024


class BudgetExceededError(Exception):
    """A call was refused because it could break a cap of the run."""


class Budget:
    """The caps and counters of one run. The time starts when it is made."""

    def __init__(
        self, max_tokens: int, max_seconds: float, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self._max_tokens = max_tokens
        self._max_seconds = max_seconds
        self._clock = clock
        self._start = clock()
        self._used_tokens = 0

    @property
    def used_tokens(self) -> int:
        return self._used_tokens

    def add_tokens(self, tokens: int) -> None:
        self._used_tokens += tokens

    def check(self, tokens: int) -> None:
        """Raises `BudgetExceededError` if a call that could take `tokens` must not start."""
        elapsed = self._clock() - self._start
        if elapsed >= self._max_seconds:
            raise BudgetExceededError(
                f"time cap of {self._max_seconds} s is used up: {elapsed:.1f} s used, "
                f"{self._used_tokens} tokens used, the call could take {tokens}"
            )
        if self._used_tokens + tokens > self._max_tokens:
            raise BudgetExceededError(
                f"token cap of {self._max_tokens} is too low: {self._used_tokens} used, "
                f"the call could take {tokens}"
            )


def max_input_tokens(request: LLMRequest) -> int:
    """A high estimate of the input tokens of `request`."""
    # The Ollama docs name no way to count tokens without a call. A token of the text stands for at
    # least one byte, so for English the bytes are several times too high. That only matters near
    # the cap, because the budget records the actual tokens after the call.
    return len(request.model_dump_json().encode("utf-8")) + TEMPLATE_TOKENS


class BudgetGuard:
    """An `LLMProvider` that refuses a call which could break the budget. Guards of several models
    can share one budget."""

    def __init__(self, provider: LLMProvider, budget: Budget) -> None:
        self._provider = provider
        self._budget = budget

    @property
    def model_id(self) -> str:
        return self._provider.model_id

    def generate(self, request: LLMRequest) -> LLMResponse:
        """A call that raises adds no tokens, because its count is unknown; it still uses up
        time."""
        self._budget.check(max_input_tokens(request) + request.max_tokens)
        response = self._provider.generate(request)
        self._budget.add_tokens(response.usage.input_tokens + response.usage.output_tokens)
        return response
