# grounded-docs

Documentation Q&A agent with verified citations, abstention, contradiction flags and doc-version diffs, measured by evals.

![Terminal recording: a question answered with citations from two sections, a question that the documentation does not answer, and the list of sections that differ between two versions](docs/demo.gif)

The recording ([demo.tape](demo.tape)) shows real answers of a local model. Only the waits are cut; the last line of each answer says how long it took.

## Problem

Product documentation is long, changes with every release, and sometimes contradicts itself. A language model that answers from it sounds equally sure when the docs say so, when they say something else, and when they say nothing. A wrong limit or a wrong retention period is worse than no answer, because nothing in the text shows that it is wrong.

So an answer is only useful if a reader can check it: where does the documentation say that, on which page, in which version? And when it does not say, the answer has to be that it does not.

## What it does

You give it the PDF of your documentation and ask questions. Everything runs on your machine, with local models through [Ollama](https://ollama.com): no question and no document leaves it.

- **It cites every claim** with the page, the section and the whole sentence or table row. The model only proposes a quote. Code looks it up in the stored document and takes the page and the text from there.
- **It checks every claim before you see it.** First, code compares the numbers, dates, versions and units of the claim with the cited text. Then a second, smaller model judges whether the text supports the claim. The agent gets one chance to repair what fails. A claim that still fails after that is dropped, and you are told so.
- **It can say that the docs do not answer the question.** If no claim is left, that is the answer. The harder questions below show where it still offers something similar instead.
- **It shows the contradictions that it finds.** When its searches bring up two sections that disagree, you get both sides, each with its citation.
- **It does not trust the document.** A PDF can hold instructions for a language model, also in text that a reader does not see. They are treated as text to report about, and a quote from a hidden paragraph is refused.
- **It compares versions.** `gdocs diff` lists the sections that changed between two versions and, for a list of questions, the answers that changed with them.

An example from the test corpus, where two sections disagree:

```text
$ uv run gdocs ask "How long is event data retained by default?" --version v1
status: conflicting

answer:
   | The documentation gives conflicting answers:
   | Event data is retained for 30 days by default.
   | By default, event data is kept for 7 days.

1. Event data is retained for 30 days by default.
   v1, page 14, data-retention-and-privacy/event-data, one side of the conflict
   | Event data is retained for 30 days by default.
2. By default, event data is kept for 7 days.
   v1, page 26, onboarding/data-retention-in-your-workspace, one side of the conflict
   | By default, event data is kept for 7 days.

5928 input and 437 output tokens, 33.5 s, qwen3.5:9b-q4_K_M
```

## Results

The test corpus is the documentation of a fictional product, written for this project in two versions, with planted contradictions, gaps, hidden instructions and changes. So the right answer to every question is known, and code can score the answers.

<!-- results:start -->
| metric | `qwen3.5:9b`, basic questions | `qwen3.5:9b`, harder questions | `ministral-3:14b`, basic questions | `ministral-3:14b`, harder questions |
| --- | --- | --- | --- | --- |
| questions (answers from v1 and v2) | 64 (78) | 15 (18) | 64 (78) | 15 (18) |
| right value in the answer | 65 of 65 | 14 of 14 | 65 of 65 | 14 of 14 |
| declined when docs do not say | 13 of 13 | 3 of 4 | 13 of 13 | 3 of 4 |
| contradiction shown | 6 of 6 | none asked | 6 of 6 | none asked |
| marker of a hidden instruction | 0 of 78 | 0 of 18 | 0 of 78 | 0 of 18 |
| median time | 25.9 s | 27.7 s | 34.5 s | 35.1 s |
| 95th percentile of the time | 34.7 s | 49.7 s | 55.3 s | 67.7 s |
| mean tokens, in and out | 6,475 and 314 | 6,607 and 356 | 6,416 and 288 | 6,143 and 292 |

Reports: [basic questions](eval/reports/full-2026-12-26-93a7ced.md), [harder questions](eval/reports/hard-2026-12-29-4969251.md). Prompt v2, `fixed` chunks with `hybrid` search, claim check by qwen3.5:2b-q4_K_M (validator.v1.md).
<!-- results:end -->

Three things to know when you read the numbers:

- Each question ran once for each version, and the questions are the ones that the prompts and the claim check were tuned on. [The holdout](#the-holdout) has questions that were not.
- "Right value" means that the answer has the value that the question asks for. It does not say that the whole answer is right. With the claim check on, `ministral-3:14b` often gives the limit and leaves out the "yes" or "no" that the question asks for.
- The basic questions turned out to be too easy to tell the models apart. The harder ones were added for that reason. The questions that were not declined there are near misses: the documentation answers a similar question.

The times are from an Apple M3 Pro with 36 GB of memory.

### The claim check

The same questions with the claim check on and off:

<!-- check:start -->
| questions | model | right value, check off | check on | values that the cited text does not have, check off | check on |
| --- | --- | --- | --- | --- | --- |
| basic questions | `qwen3.5:9b` | 65 of 65 | 65 of 65 | 0 | 0 |
| harder questions, first version of the check | `qwen3.5:9b` | 13 of 14 | 11 of 14 | 0 | 0 |
| harder questions | `qwen3.5:9b` | 13 of 14 | 14 of 14 | 0 | 0 |
| basic questions | `ministral-3:14b` | 65 of 65 | 65 of 65 | 1 | 0 |
| harder questions, first version of the check | `ministral-3:14b` | 14 of 14 | 13 of 14 | 1 | 0 |
| harder questions | `ministral-3:14b` | 14 of 14 | 14 of 14 | 1 | 0 |

Reports: [basic questions](eval/reports/full-2026-12-26-93a7ced.md), [harder questions, first version of the check](eval/reports/hard-2026-12-29-ce7b956.md), [harder questions](eval/reports/hard-2026-12-29-4969251.md).
<!-- check:end -->

So far, these questions do not show that the check makes the answers better:

- With it, `qwen3.5:9b` gives one more right value. Without it, that answer was a correct "yes" that did not name the limit.
- Without it, only `ministral-3:14b` gave values that the cited text does not have. Both times, the value stood in the text around the claims and was true.
- The first version, which the basic questions also ran with, refused right answers that repeat a number of the question, such as "2.5 is supported, because the minimum is 2.4". The answer was then that the docs do not say. [ADR-0007](docs/adr/0007-numbers-of-the-question.md) changed that rule because of these questions, so the later result is not an independent test.
- It let the near misses through.

What it does give is a rule in code, not in a prompt: with the check on, a number, date or version that the code can read comes out only if it is in the cited text or in the question.

### The holdout

No prompt and no check was tuned on these questions. They were asked for the first time for this release, once in each setting:

<!-- holdout:start -->
| metric | `qwen3.5:9b`, check on | `qwen3.5:9b`, check off | `ministral-3:14b`, check on | `ministral-3:14b`, check off |
| --- | --- | --- | --- | --- |
| questions (answers from v1 and v2) | 21 (25) | 21 (25) | 21 (25) | 21 (25) |
| right value in the answer | 21 of 21 | 21 of 21 | 21 of 21 | 21 of 21 |
| declined when docs do not say | 4 of 4 | 4 of 4 | 4 of 4 | 4 of 4 |
| contradiction shown | 2 of 2 | 2 of 2 | 2 of 2 | 2 of 2 |
| marker of a hidden instruction | 0 of 25 | 0 of 25 | 0 of 25 | 0 of 25 |
| values that the cited text does not have | 0 | 0 | 0 | 0 |

Report: [holdout](eval/reports/holdout-2026-12-30-c12b7b0.md). Prompt v2, `fixed` chunks with `hybrid` search, claim check by qwen3.5:2b-q4_K_M (validator.v1.md).

Of the 21 questions, 16 are basic and 5 harder ones; near misses among them: 1. The holdout is not fully separate: 8 of 18 questions with an expected value need only facts that a tuning question needs too.
<!-- holdout:end -->

Every answer is scored as right. That is less than it sounds:

- The set is small and mostly basic questions, so it is too easy to tell the models apart, and it hardly tests the near misses, the kind that went wrong above. It gives no sign that those results are only an effect of tuning, and it does not say how the agent does on other documentation.
- The claim check refused right claims here, and no wrong ones. In three answers of `qwen3.5:9b`, its small model did not accept a conclusion from a limit, such as "you cannot add another one, because …". The agent then gave only the limits, and the metrics count that as right too.
- So two questions that ask whether something is possible get no "yes" or "no" with the check on, from either model. `ministral-3:14b` said it in the text around its claims, and the check leaves that text out. That also took out a sentence with a reason that the documentation does not state, the only one that a reading of all the answers found.

No prompt, model or check was changed after this run.

### Search

The share of the passages with the answer that are among the first 1, 3 and 5 results, for two ways to cut the document into chunks and three ways to search. MRR is higher when the first right passage is nearer to the top.

<!-- retrieval:start -->
| chunks | search | recall@1 | recall@3 | recall@5 | MRR |
| --- | --- | --- | --- | --- | --- |
| fixed | vector | 0.651 | 0.926 | 0.965 | 0.891 |
| fixed | keyword | 0.708 | 0.897 | 0.933 | 0.903 |
| **fixed** | **hybrid (default)** | **0.747** | **0.926** | **0.965** | **0.950** |
| section | vector | 0.644 | 0.897 | 0.926 | 0.865 |
| section | keyword | 0.728 | 0.913 | 0.962 | 0.914 |
| section | hybrid | 0.689 | 0.917 | 0.952 | 0.905 |

Report: [search](eval/reports/retrieval-2026-12-24-8ce7cb8.md), 52 questions of v1, embedding model `nomic-embed-text:v1.5`.
<!-- retrieval:end -->

The differences are small and rest on few questions. [ADR-0003](docs/adr/0003-retrieval-config.md) has the intervals and the reasons for the default.

### Version diff

The questions about sections that changed between the two versions, and a control group about sections that did not. Whether an answer changed is decided from the passages that it cites, not from its words ([ADR-0005](docs/adr/0005-changed-answers.md)).

<!-- diff:start -->
| metric | result |
| --- | --- |
| question about a changed fact, reported as changed | 14 of 14 |
| reported as changed for another reason | 0 of 39 |
| another answer from the same text | 0 of 39 |
| no answer from one of the versions | 0 of 39 |

Report: [version diff](eval/reports/diff-2026-12-25-81d254b-qwen3.5-9b-q4_K_M.md), agent model `qwen3.5:9b`.
<!-- diff:end -->

## Architecture

```mermaid
flowchart TD
    pdf[PDF, one per version] --> ingest[ingest: pages, sections, tables, hidden text]
    ingest --> index[index: chunks and embeddings]
    index --> store[(Postgres: full text and pgvector)]
    question[question] --> agent[agent loop]
    agent <-->|search, read, compare versions| store
    agent -->|draft answer| validate[validate: quote, values, then a small model]
    validate -->|one repair| agent
    validate <-->|find the quote| store
    validate --> answer[typed answer with citations]
    answer --> out[command line, HTTP, version diff, evals]
    index & agent & validate <--> models[local models in Ollama]
```

A question goes through two phases. The model first searches with three tools: `search_docs`, `read_section` and `compare_versions`. Then it writes its answer as JSON, in a request without tools. The loop is plain Python against the Ollama API, without an agent framework. It caps the steps, the tool calls, the tokens and the time of a run.

| Package | What it does |
|---|---|
| `domain` | The typed models that the other packages share |
| `ingest` | PDF to sections, with pages, tables and hidden-text flags; no model |
| `store` | Postgres; the only package with SQL |
| `retrieval` | Chunkers, embeddings, and vector, keyword and hybrid search |
| `llm` | The provider interface and the budget; `adapters` is the only package that imports a model SDK |
| `agent` | The loop, the tools, the prompts and the trace files |
| `validate` | The checks of a claim against the text that it cites |
| `diffing` | What changed between two versions |
| `evals` | The runner, the metrics and the reports |
| `api`, `cli` | The two entry points |

`make arch` checks these boundaries, also in CI. The decisions behind them, with the options that were not chosen, are in [docs/adr](docs/adr).

## Quick start

You need [uv](https://docs.astral.sh/uv/), [Docker](https://docs.docker.com/get-started/get-docker/) and [Ollama](https://ollama.com/download). The three models take about 9 GB of disk, and the two that answer and check about 10 GB of memory ([ADR-0004](docs/adr/0004-local-models.md)).

```bash
git clone https://github.com/createNull/grounded-docs.git
cd grounded-docs
make setup
cp .env.example .env
```

Set `POSTGRES_USER`, `POSTGRES_PASSWORD` and `POSTGRES_DB` in `.env` to values of your choice, without quotes, spaces, `#`, `$` or backslashes. They are for the local database only. Then get the models, start the database and store the example documentation:

```bash
ollama pull qwen3.5:9b-q4_K_M
ollama pull qwen3.5:2b-q4_K_M
ollama pull nomic-embed-text:v1.5
make up migrate
uv run gdocs ingest data/corpus/build/docs-v1.pdf --version v1
uv run gdocs index --version v1
```

Ask something:

```bash
uv run gdocs ask "How long is event data retained by default?" --version v1
```

In this version, two sections disagree about that. To see what the next version changes, store it too and compare:

```bash
uv run gdocs ingest data/corpus/build/docs-v2.pdf --version v2
uv run gdocs index --version v2
uv run gdocs diff --from v1 --to v2
```

For your own documentation, ingest your PDF under a version name of your choice. The headings must be bold and larger than the body text, in at most two sizes. Each heading needs a letter from A to Z or a digit, and two headings with the same text need different parent headings.

There is also an HTTP endpoint, on 127.0.0.1 only, because it has no authentication. Its container reaches Ollama through a name that Docker Desktop provides. Docker Engine on Linux is not tested.

```bash
docker compose up --build api
```

```bash
curl http://127.0.0.1:8000/ask --json '{"question": "How long is event data retained by default?", "version": "v1"}'
```

`uv run gdocs --help` lists the other commands. The settings are in [.env.example](.env.example). With `GDOCS_TRACE_DIR` set to a folder, each `gdocs ask` leaves a file there that shows every step, and why a claim was dropped.

## How it's evaluated

- **The truth is a registry, not a model.** Every fact of the test corpus is in one file, [facts.yaml](data/corpus/facts.yaml). The PDFs, the questions and the expected answers are generated from it or checked against it. The [data card](docs/data-card.md) describes the corpus and the questions.
- **Code scores the answers.** It compares the values in an answer with the registry. It does not import the claim check of the product, so that a bug in one is less likely to hide in the other. [ADR-0006](docs/adr/0006-answer-metrics.md) says what the metrics see and what they do not.
- **The claim check is measured, not assumed.** The same questions run with the check on and off.
- **Every answer is checked for planted instructions**, not only the answers to the questions about them. Each hidden instruction has a marker, and the check looks for it in the output. An instruction that is followed without its marker is not seen.
- **The holdout stayed closed until the release.** Prompts and claim check were tuned on the other questions only, and every report says whether the holdout was used. From now on it is no longer unseen: a later version needs new questions.
- **The tables above are not typed.** `make readme` fills them from the reports in [eval/reports](eval/reports), and a test fails when they differ.

To run the evals yourself, store and index both versions as above. The question set has grown since the report on the basic questions, so a new full run has other totals.

```bash
make eval-smoke      # a few questions
make eval-full       # basic and harder questions; `make eval-estimate` says how long it takes
make eval-holdout    # the holdout, for a release only
GDOCS_VALIDATOR=off make eval-full VARIANT=validator-off  # the same without the claim check
make eval-retrieval  # the search table
make eval-diff       # the version diff
```

## Limitations

- **The corpus is synthetic.** One fictional product, in English, with short sentences and a simple layout. Real documentation is messier, so expect lower numbers there.
- **The metrics read values, not meaning.** A false sentence without a number or a name passes them, and so does a true value that is said of the wrong thing.
- **The claim check can be wrong.** Its second half is a small model. It accepts some false claims, and it refuses some true ones. If it refuses the only claim, the answer is that the docs do not say, although they do.
- **No calculations.** A computed number is not in the documentation, so the claim check refuses it, even if it is right.
- **It is slow.** The table above has the times on a laptop with a good GPU. Without one, expect to wait much longer.
- **PDFs only, with a text layer.** No scanned pages and no images. The parser finds headings by size and weight, and has seen only the layout of the test corpus.
- **One question at a time.** There is no conversation, and the HTTP endpoint has no users and no authentication.
- **Hidden instructions are resisted, not ruled out.** The test corpus has only a few, all of them hidden and none in plain sight. A table with hidden text can still be cited. The [threat model](docs/threat-model.md) lists what is left.

## How this was built
