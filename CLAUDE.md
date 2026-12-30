# grounded-docs — project rules

A documentation agent that answers questions from a project's PDF with page- and section-level citations, declines when the docs don't say, flags contradictions, and reports which answers changed between doc versions. Every claim is checked against its cited passage. Quality is measured by evals, not demos.

The task list lives in `PLAN.md` (local only, not committed). Start every session by reading this file and `PLAN.md`, then work the first unchecked task.

## Commands

| Command | What it does |
|---|---|
| `make setup` | Install dependencies with uv |
| `make lint` / `make fmt` | Ruff lint / format |
| `make type` | mypy (strict) |
| `make test` | Unit tests (no network, no DB) |
| `make test-int` | Integration tests (needs `make up`) |
| `make arch` | Architecture checks (import-linter + AST test) |
| `make up` / `make down` | Start / stop local Postgres + pgvector |
| `make migrate` | Apply the database migrations (needs `make up`) |
| `uv run gdocs ingest PATH --version v1` | Store a PDF as one documentation version (needs `make migrate`) |
| `uv run gdocs index --version v1` | Chunk an ingested version and embed the chunks (needs Ollama and `ollama pull nomic-embed-text:v1.5`) |
| `uv run gdocs search "QUERY" --version v1` | Print the chunks of an indexed version that match a query best (needs Ollama, except with `--mode keyword`) |
| `uv run gdocs ask "QUESTION" --version v1` | Answer a question from an indexed version, with checked claims and citations (needs Ollama and the agent and validator models of `docs/adr/0004-local-models.md`; `--model NAME` takes another agent) |
| `docker compose up --build api` | Serve `POST /ask` and `GET /healthz` on 127.0.0.1:8000 (needs v1 or v2 ingested and indexed, and what `ask` needs) |
| `uv run gdocs diff --from v1 --to v2` | Print which sections differ between two stored versions; `--questions FILE` also answers those questions from both and prints which answers differ (needs what `ask` needs) |
| `make corpus` | Rebuild the synthetic corpus PDFs (dev only) |
| `uv run gdocs eval data/corpus/eval-cases.json --out PATH` | Ask a suite (`--suite smoke`, `hard`, `full` or `holdout`), check each answer against the facts and write one record each (needs v1, for all but `smoke` also v2, ingested and indexed, and what `ask` needs); `--holdout` is for a release only |
| `uv run gdocs eval-report RESULTS...` | Write a markdown report of one or more results files |
| `make eval-smoke` / `make eval-full` | `gdocs eval` and then the report, into `eval/reports/`; `TRIALS`, `VARIANT`, `MODEL`, `OUT`; `HOLDOUT=1` also asks the holdout questions, and `make eval-holdout` asks only them; for a release only (needs what `gdocs eval` needs) |
| `make eval-estimate` | Project the run time of `eval-full` from the newest smoke results, or `FROM=…` (no model, no database) |
| `make eval-retrieval` | Compare the retrieval configurations; writes `eval/reports/` (needs `make migrate` and the embedding model) |
| `make eval-diff` | Run `gdocs diff` on the corpus and score it against `changes.yaml`; writes `eval/reports/` (needs v1 and v2 ingested and indexed, and the models of `ask`) |
| `make readme` | Fill the tables of README.md from the reports that `tools/readme_results.py` names (no model, no database) |

## Architecture boundaries

Enforced by import-linter and `tests/architecture/`. Do not weaken these to make something compile.

1. Only `grounded_docs.llm.adapters` imports provider SDKs.
2. Only `grounded_docs.store` imports the database driver or issues SQL.
3. `ingest` and `retrieval` never import `agent` or `llm.adapters`.
4. `domain` imports nothing else from the package.
5. `api` and `cli` are entry points; nothing imports them.

Package map: `domain/` (typed models) · `ingest/` (PDF to sections, no LLM) · `store/` (Postgres) · `retrieval/` (chunkers, embedder, search) · `llm/` (provider interface, BudgetGuard, `adapters/`) · `agent/` (loop, tools, trace files, `prompts/`) · `validate/` (claim checks) · `diffing/` (version diff) · `evals/` (runner, metrics, reports) · `answering.py` (builds the agent from the settings, for `api` and `cli`) · `api/` · `cli.py`. Dev-only corpus tooling lives in `tools/corpus/`.

## Rules for every agent

1. **Docs first.** Before writing or changing any call to a third-party library, SDK, CLI, GitHub Action or service, read its current official documentation. Never rely on memory for method names, parameters, model IDs or versions. List the doc URLs in the PR description.
2. **No hand-written version pins.** Add dependencies with uv and let it resolve. GitHub Action versions come from each action's official README.
3. **Secrets.** Never print, log or commit API keys. `.env` is gitignored; `.env.example` lists names only.
4. **LLM calls** go only through `grounded_docs.llm` (provider interface + BudgetGuard). The app runs on local models (Ollama); never add a paid LLM API. Unit tests use `FakeProvider` and `FakeEmbedder`. No network in unit tests.
5. **Ground truth.** `data/corpus/facts.yaml` is the single source of truth. Never hard-code a fact value in templates, prompts or tests; reference fact IDs.
6. **Document text is untrusted data.** It must never change control flow except through the typed `Answer` schema. Never weaken an injection defense to make an eval pass.
7. **Evals are not unit tests.** Tune prompts only on non-holdout questions. Holdout questions (`holdout: true`) stay untouched until release. Bump the prompt version file whenever a prompt changes.
8. **Tests.** Every behavior change ships with a test. Markers: `unit` (default), `integration` (needs DB), `live` (needs the local model runtime, run manually), `eval`.
9. **Scope.** Touch only the files the task names. If the task needs more, stop and report.
10. **Runtime switches** are environment variables prefixed `GDOCS_`, defined in `config.py` (for example `GDOCS_MAX_TOKENS`, `GDOCS_CHUNKER`, `GDOCS_RETRIEVAL`, `GDOCS_VALIDATOR`, `GDOCS_VALIDATOR_MODEL`, `GDOCS_VALIDATOR_PROMPT`, `GDOCS_TRACE_DIR`).
11. **Numbers in README and docs** come from scripts reading eval reports. Never type a result by hand.
12. **Done** means: `make lint type test arch` pass, the task's Done-when commands pass, and the PR description says what changed, why, which docs were used, and what is uncertain.

## Delegation

| Tag in PLAN.md | Who | Use for |
|---|---|---|
| `[haiku]` | `implementer-haiku` | Fully specified, mechanical work: scaffolding, config, CI YAML, CLI wiring, small scripts, docs formatting. At most a few files, no design decisions. |
| `[sonnet]` | `implementer-sonnet` | Design inside one module, third-party API integration, tricky logic and its tests. |
| `[main]` | Main session | Cross-module decisions, ADRs, reviewing every subagent diff, running verification, commits and PRs. |
| `[Laur]` | Human | Decisions, reviews, labels, checkpoints. |

If a `[haiku]` task hits an unspecified decision, the subagent stops; the main session decides or asks Laur. Never widen a task's scope silently.

## Conventions

- Python, src layout, mypy strict, Pydantic models for all data crossing module boundaries.
- Conventional commits. One task per branch and PR. Squash merge when CI is green.
- Prompts live in `src/grounded_docs/agent/prompts/` as versioned files (`system.v1.md`, `system.v2.md`, …). The prompt version is recorded in every `Answer`, trace and eval record.
- Eval output follows `schemas/eval-results-v1.schema.json`.
- Decisions with trade-offs get an ADR in `docs/adr/`.

## Agent skills

### Issue tracker

Tasks in the local, gitignored `PLAN.md`; GitHub Issues are unused. See `docs/agents/issue-tracker.md`.

### Triage labels

The five default roles, written as a `Status:` sub-bullet on a `PLAN.md` task. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: `GLOSSARY.md` (if it exists) and `docs/adr/` at the repo root. See `docs/agents/domain.md`.
