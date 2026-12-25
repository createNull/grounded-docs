.PHONY: setup lint fmt type test test-int arch corpus eval-smoke eval-full eval-estimate eval-retrieval eval-diff up down migrate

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
	uv run python -m tools.corpus.diff_questions

eval-retrieval:
	uv run python -m tools.corpus.retrieval_eval

# A run takes long, so its results stay in a temporary file. The command that is printed first
# scores them again.
CONTROL ?= 10

eval-diff:
	sha=$$(git describe --always --dirty --exclude '*') && out=$$(mktemp -d)/results.jsonl && \
	echo "to score again: uv run python -m tools.corpus.diff_eval $$out $$sha" && \
	uv run gdocs diff --from v1 --to v2 --questions data/corpus/diff-questions.json \
		--control $(CONTROL) $(if $(MODEL),--model $(MODEL)) --out "$$out" && \
	uv run python -m tools.corpus.diff_eval "$$out" "$$sha"

eval-smoke eval-full eval-estimate:
	@echo "$@: not implemented" >&2
	@exit 1
