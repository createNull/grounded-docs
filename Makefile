.PHONY: setup lint fmt type test test-int arch corpus eval-smoke eval-full eval-estimate eval-retrieval up down migrate

setup:
	uv sync

lint:
	uv run ruff check .
	uv run ruff format --check .

fmt:
	uv run ruff check --fix .
	uv run ruff format .

type:
	uv run mypy

test:
	uv run pytest

test-int:
	uv run pytest -m integration

arch:
	uv run lint-imports
	uv run pytest tests/architecture

up:
	docker compose up -d --wait

down:
	docker compose down

migrate:
	uv run alembic upgrade head

# DYLD_FALLBACK_LIBRARY_PATH lets WeasyPrint find Homebrew's Pango on macOS (WeasyPrint docs,
# "First steps"); it is set for the render step only. Linux needs nothing.
corpus:
	uv run python -m tools.corpus.changes
	uv run python -m tools.corpus.stats
	DYLD_FALLBACK_LIBRARY_PATH="$(shell brew --prefix 2>/dev/null)/lib" uv run python -m tools.corpus.render

eval-retrieval:
	uv run python -m tools.corpus.retrieval_eval

eval-smoke eval-full eval-estimate:
	@echo "$@: not implemented" >&2
	@exit 1
