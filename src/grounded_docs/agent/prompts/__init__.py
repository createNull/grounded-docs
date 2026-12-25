"""The prompt files of one version. The system prompt is used as it is; the others have fields
for `str.format`."""

from dataclasses import dataclass
from importlib.resources import files


@dataclass(frozen=True)
class Prompts:
    system: str
    question: str  # fields: version, question
    answer: str  # fields: question, schema
    repair: str  # fields: problems


def _read(name: str, version: str) -> str:
    return files(__name__).joinpath(f"{name}.{version}.md").read_text(encoding="utf-8")


def load_prompts(version: str) -> Prompts:
    return Prompts(
        system=_read("system", version),
        question=_read("question", version),
        answer=_read("answer", version),
        repair=_read("repair", version),
    )


def load_validator_prompt(name: str) -> str:
    """A prompt of its own, with a version of its own. Fields: passage, claim."""
    return files(__name__).joinpath(name).read_text(encoding="utf-8")
