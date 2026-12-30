.PHONY: setup lint fmt type test test-int arch corpus eval-smoke eval-full eval-holdout eval-estimate eval-retrieval eval-diff readme up down migrate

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
	docker compose up -d --wait db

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
	uv run python -m tools.corpus.eval_cases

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

# Fills the tables of README.md from the reports that tools/readme_results.py names.
readme:
	uv run python -m tools.readme_results

# HOLDOUT=1 also asks the holdout questions, and eval-holdout asks only them; for a release only.
TRIALS ?= 1
VARIANT ?= baseline
EVAL_CASES := data/corpus/eval-cases.json
EVAL_HOLDOUT = $(if $(filter eval-holdout,$@)$(filter 1 yes true,$(HOLDOUT)),--holdout)

eval-smoke eval-full eval-holdout:
	suite=$(patsubst eval-%,%,$@) && sha=$$(git describe --always --dirty --exclude '*') && \
	out="$(OUT)" && out=$${out:-eval/reports/$$suite-$$(date +%Y%m%d-%H%M%S)-$(VARIANT).jsonl} && \
	mkdir -p "$$(dirname "$$out")" && \
	uv run gdocs eval $(EVAL_CASES) --suite $$suite --trials $(TRIALS) --variant $(VARIANT) \
		$(if $(MODEL),--model $(MODEL)) $(EVAL_HOLDOUT) --commit "$$sha" --out "$$out" && \
	uv run gdocs eval-report "$$out"

# The time of `eval-full`, from the times of a smoke run; FROM=... takes another results file.
eval-estimate:
	from="$(FROM)" && from=$${from:-$$(ls eval/reports/smoke-*.jsonl 2>/dev/null | sort | tail -n 1)} && \
	if [ -z "$$from" ]; then echo "no eval/reports/smoke-*.jsonl; run make eval-smoke or set FROM" >&2; exit 1; fi && \
	uv run gdocs eval $(EVAL_CASES) --suite full --trials $(TRIALS) $(EVAL_HOLDOUT) \
		--estimate-from "$$from"
