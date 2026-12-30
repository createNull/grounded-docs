"""HTTP entry point. It has no authentication, so serve it on this machine only
(docs/threat-model.md)."""

import logging

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict

from grounded_docs.agent.loop import AnswerError, QuestionError, VersionError
from grounded_docs.answering import UnknownPromptError, answerer, ask_settings
from grounded_docs.config import DatabaseSettings, SettingsError
from grounded_docs.domain.answer import Answer
from grounded_docs.llm.base import ProviderError
from grounded_docs.llm.budget import BudgetExceededError
from grounded_docs.store.db import StoreError, session


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str
    version: str
    model: str | None = None  # default: GDOCS_AGENT_MODEL


app = FastAPI(title="grounded-docs")
_log = logging.getLogger(__name__)


@app.get("/healthz")
def healthz() -> dict[str, str]:
    """The server runs. This does not look at Postgres or Ollama."""
    return {"status": "ok"}


# `def`, not `async def`: an answer blocks for many seconds, and FastAPI runs a `def` in a thread.
@app.post("/ask")
def ask(request: AskRequest) -> Answer:
    """Answer a question from a version, with the passages that support the answer."""
    try:
        answer_from = answerer(ask_settings(request.model))
        with session(DatabaseSettings()) as conn:
            return answer_from(conn, request.question, request.version)
    except QuestionError as error:
        raise HTTPException(422, str(error)) from None
    except VersionError as error:
        raise HTTPException(404, str(error)) from None
    except (SettingsError, UnknownPromptError) as error:
        _log.error("bad settings: %s", error)
        raise HTTPException(500, str(error)) from None
    except (AnswerError, BudgetExceededError, ProviderError) as error:
        raise HTTPException(502, str(error)) from None
    except StoreError as error:
        _log.error("%s", error)
        raise HTTPException(503, str(error)) from None
