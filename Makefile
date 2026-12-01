.PHONY: setup lint fmt type test test-int arch corpus eval-smoke eval-full eval-estimate up down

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

corpus eval-smoke eval-full eval-estimate:
	@echo "$@: not implemented" >&2
	@exit 1
