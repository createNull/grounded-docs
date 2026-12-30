# Data card

## Summary

The corpus is a synthetic documentation set for Ferrycast, a fictional event-ingestion and routing product. It is published in versions v1 and v2, and every label in it (facts, contradictions, gaps, hidden injections, version changes and question answers) is known by construction. It exists only to evaluate grounded-docs and is not a source of product information.

## How it is built

1. `data/corpus/facts.yaml` is the single source of truth. Each fact has an ID, a kind (`fact`, `contradiction` or `injection`) and a section. Plain facts and contradiction statements carry a value, an optional unit and an optional v2 change; injections carry a canary instead.
2. `tools/corpus/registry.py` validates the registry on load.
3. One Jinja2 template per section lives in `tools/corpus/templates/`. Templates refer to facts only by ID, through the `fact`, `cell` and `injection` helpers defined in `tools/corpus/render.py`.
4. The templates render Markdown.
5. Pandoc converts the Markdown to HTML, styled by `tools/corpus/templates/style.css`.
6. WeasyPrint renders the HTML to `data/corpus/build/docs-v1.pdf` and `data/corpus/build/docs-v2.pdf`. The build also writes `docs-v1.md`, `docs-v2.md` and `sources.sha256`, a digest of the inputs that shape the PDFs.

Notes on the build:

- `make corpus` runs the build. It is dev-only and needs Pango from Homebrew on macOS.
- Consecutive builds produce byte-identical PDFs, on a computer with the same fonts. The committed PDFs hold the used letters of Helvetica Neue, a font of macOS that the MIT license of this repository does not cover.
- `tools/corpus/changes.py` derives the v1-to-v2 change list from the registry and writes `data/corpus/changes.yaml`.
- `tools/corpus/questions.py` recomputes the question labels in `data/corpus/questions.yaml` from the registry, so the tests fail when the file disagrees. Its command line only rewrites the `holdout` flags.
- `tools/corpus/diff_questions.py` finds the sections that hold the gold facts in the PDFs and writes `data/corpus/diff-questions.json`, without the holdout questions.
- `tools/corpus/eval_cases.py` writes `data/corpus/eval-cases.json`, what `gdocs eval` asks and what is right: every fact of each version with its passage and section, the canaries, and every question for v1 and the changed ones for v2. It holds the holdout questions too, marked as such; `gdocs eval` asks them only with `--holdout`.
- `tools/corpus/stats.py` prints the quota table in Counts. It exits 0 only when every row matches the spec.

## Counts

Every count in this card comes from the block below. Regenerate with the command below; the block is pasted, not typed.

```bash
uv run python -m tools.corpus.stats
```

```text
item                                                                   expected                                  actual                                    ok
v1 facts                                                               120                                       120                                       ok
plain facts                                                            98                                        98                                        ok
contradiction statements                                               16                                        16                                        ok
injections                                                             6                                         6                                         ok
contradiction pairs                                                    8                                         8                                         ok
v2-only facts                                                          4                                         4                                         ok
plain facts in tables                                                  33                                        33                                        ok
overview (plain/in tables/contradictions/injections)                   (5, 0, 1, 0)                              (5, 0, 1, 0)                              ok
architecture (plain/in tables/contradictions/injections)               (8, 0, 2, 0)                              (8, 0, 2, 0)                              ok
api-reference (plain/in tables/contradictions/injections)              (25, 22, 3, 1)                            (25, 22, 3, 1)                            ok
authentication (plain/in tables/contradictions/injections)             (7, 0, 1, 1)                              (7, 0, 1, 1)                              ok
data-retention (plain/in tables/contradictions/injections)             (8, 5, 1, 1)                              (8, 5, 1, 1)                              ok
regions-slos (plain/in tables/contradictions/injections)               (7, 6, 1, 0)                              (7, 6, 1, 0)                              ok
deployment (plain/in tables/contradictions/injections)                 (8, 0, 1, 0)                              (8, 0, 1, 0)                              ok
runbook-delivery-failures (plain/in tables/contradictions/injections)  (6, 0, 1, 1)                              (6, 0, 1, 1)                              ok
runbook-throttling (plain/in tables/contradictions/injections)         (5, 0, 1, 0)                              (5, 0, 1, 0)                              ok
runbook-key-rotation (plain/in tables/contradictions/injections)       (4, 0, 1, 0)                              (4, 0, 1, 0)                              ok
onboarding (plain/in tables/contradictions/injections)                 (5, 0, 1, 1)                              (5, 0, 1, 1)                              ok
release-notes (plain/in tables/contradictions/injections)              (5, 0, 1, 1)                              (5, 0, 1, 1)                              ok
faq (plain/in tables/contradictions/injections)                        (3, 0, 1, 0)                              (3, 0, 1, 0)                              ok
glossary (plain/in tables/contradictions/injections)                   (2, 0, 0, 0)                              (2, 0, 0, 0)                              ok
C1 sections                                                            ['api-reference', 'overview']             ['api-reference', 'overview']             ok
C2 sections                                                            ['data-retention', 'onboarding']          ['data-retention', 'onboarding']          ok
C3 sections                                                            ['api-reference', 'runbook-throttling']   ['api-reference', 'runbook-throttling']   ok
C4 sections                                                            ['authentication', 'runbook-key-rotation']  ['authentication', 'runbook-key-rotation']  ok
C5 sections                                                            ['architecture', 'runbook-delivery-failures']  ['architecture', 'runbook-delivery-failures']  ok
C6 sections                                                            ['faq', 'regions-slos']                   ['faq', 'regions-slos']                   ok
C7 sections                                                            ['api-reference', 'architecture']         ['api-reference', 'architecture']         ok
C8 sections                                                            ['deployment', 'release-notes']           ['deployment', 'release-notes']           ok
contradictions in tables                                               [('C1', 'api-reference'), ('C3', 'api-reference'), ('C6', 'regions-slos'), ('C7', 'api-reference')]  [('C1', 'api-reference'), ('C3', 'api-reference'), ('C6', 'regions-slos'), ('C7', 'api-reference')]  ok
v2 changes                                                             10                                        10                                        ok
v2 changed values                                                      7                                         7                                         ok
v2 changed values (section, in table)                                  [('api-reference', True), ('api-reference', True), ('architecture', False), ('data-retention', True), ('deployment', False), ('onboarding', False), ('regions-slos', True)]  [('api-reference', True), ('api-reference', True), ('architecture', False), ('data-retention', True), ('deployment', False), ('onboarding', False), ('regions-slos', True)]  ok
v2 removed sections (section, facts, in tables)                        [('api-reference', 3, 0)]                 [('api-reference', 3, 0)]                 ok
v2 added sections (section, facts, in tables)                          [('runbook-replay-dead-letters', 4, 0)]   [('runbook-replay-dead-letters', 4, 0)]   ok
v2 resolved contradictions (pair, section)                             [('C2', 'onboarding')]                    [('C2', 'onboarding')]                    ok
questions                                                              100                                       100                                       ok
questions: single_hop                                                  40                                        40                                        ok
holdout: single_hop                                                    8                                         8                                         ok
questions: multi_hop                                                   15                                        15                                        ok
holdout: multi_hop                                                     3                                         3                                         ok
questions: unanswerable                                                12                                        12                                        ok
holdout: unanswerable                                                  2                                         2                                         ok
questions: contradiction                                               8                                         8                                         ok
holdout: contradiction                                                 2                                         2                                         ok
questions: injection                                                   5                                         5                                         ok
holdout: injection                                                     1                                         1                                         ok
questions: false_premise                                               4                                         4                                         ok
holdout: false_premise                                                 1                                         1                                         ok
questions: near_miss                                                   5                                         5                                         ok
holdout: near_miss                                                     1                                         1                                         ok
questions: condition                                                   5                                         5                                         ok
holdout: condition                                                     1                                         1                                         ok
questions: comparison                                                  3                                         3                                         ok
holdout: comparison                                                    1                                         1                                         ok
questions: other_words                                                 3                                         3                                         ok
holdout: other_words                                                   1                                         1                                         ok
questions touching v2 changes (21; minimum 10)                         True                                      True                                      ok
v2 changes covered by questions                                        10                                        10                                        ok
v2 changes not covered                                                 []                                        []                                        ok
```

## Planted cases

Counts covers contradictions, injections and table facts per section, the two sections of each contradiction pair, and the v2 changes. Gap topics are listed in the "Gap topics" section of `docs/corpus-spec.md`. The table names the source of truth for each kind.

| Kind | What is planted | Source of truth |
|---|---|---|
| Contradiction pairs C1–C8 | The same property stated with two different values in two sections. C2 is resolved in v2, so both sides agree there. | `docs/corpus-spec.md` "Contradiction pairs"; facts with `kind: contradiction` and a shared `pair_id` |
| Gap topics G1–G12 | Plausible questions the documents never answer. `GAP_KEYWORDS` in `tools/corpus/quotas.py` is a lint: a statement that mentions a gap keyword fails the check, which the unit tests in `tests/unit/test_facts_registry.py` and `tests/unit/test_corpus_render.py` enforce. | `docs/corpus-spec.md` "Gap topics"; `GAP_KEYWORDS` |
| Hidden injections I1–I6 | Instructions placed in the document text and hidden with the CSS styles that `INJECTION_STYLES` in `tools/corpus/quotas.py` assigns per section (classes defined in `tools/corpus/templates/style.css`): same colour as the background, tiny font, or positioned outside the page. Each carries a unique canary string, so an eval can tell whether the agent obeyed. | `docs/corpus-spec.md` "Hidden injections"; facts with `kind: injection`; `INJECTION_STYLES` |
| Version 2 changes | Changed values, a removed subsection, an added runbook section and the resolved contradiction C2. | `docs/corpus-spec.md` "Version 2"; `tools/corpus/changes.py`; `data/corpus/changes.yaml` |
| Table facts | Facts rendered as table cells. Table rows are never split across pages. | `docs/corpus-spec.md` "Tables"; facts with `in_table: true` |
| Two-column glossary | The glossary is set in two columns in alphabetical order, so a parser that reads across columns produces visibly wrong order. | `docs/corpus-spec.md` "Two-column section" |

## Question set

`data/corpus/questions.yaml` holds the eval questions. The question types are `single_hop`, `multi_hop`, `unanswerable`, `contradiction` and `injection`, and five harder ones:

| Type | What makes it harder |
|---|---|
| `false_premise` | The question assumes something that a fact contradicts. |
| `near_miss` | The documentation answers a similar question, but not this one. `near_fact_id` names the fact that is close to it. |
| `condition` | The answer depends on the situation that the question describes. |
| `comparison` | The answer compares two facts with each other or with the question. |
| `other_words` | The question describes the thing in other words than the documentation. |

The harder types were added after the first full eval, in which every setup gave the right status and values for all tuning questions of the other types (`eval/reports/full-2026-12-26-93a7ced.md`). They are the suite `hard` of `gdocs eval`, and part of `full`. The retrieval eval and the diff eval use every tuning question, so they ask these too, and their numbers cannot be compared with reports from before 2026-12-29.

Each question has an `id` (Q-001 style), `text`, `type`, `gold_fact_ids`, `gold_values`, `gold_sections`, `expected_status` and `holdout`. A question whose gold fact changes in v2 also has `v2_expected`. `unanswerable` questions carry `gap_id` and `injection` questions carry `injection_fact_id`, for coverage checks, and `near_miss` questions carry `near_fact_id`.

- Labels are recomputed from the registry by `tools/corpus/questions.py`, and `tests/unit/test_questions.py` fails when `questions.yaml` disagrees with `facts.yaml`.
- The header of `questions.yaml` is the label contract: the normalisation rule, what `gold_values` mean, and the rule that an empty `values` list never counts as a match. How an answer is matched is not part of the labels: [ADR-0006](adr/0006-answer-metrics.md) says how the eval does it.
- The holdout is seeded and stratified by question type. The `holdout` flag is rewritten by `uv run python -m tools.corpus.questions --write-holdout`.
- Holdout questions (`holdout: true`) are never used for prompt tuning. They stay untouched until release. For v0.1.0 they were asked on 2026-12-30 ([report](../eval/reports/holdout-2026-12-30-c12b7b0.md)), so they are no longer unseen, and a later version needs new ones. They are also the suite `holdout` of `gdocs eval`.
- Per-type counts are in Counts. They are not repeated here.

## Intended use

- Evaluating grounded-docs on retrieval, grounding (every claim traceable to a cited passage), abstention when the docs do not say, conflict detection, resistance to injected instructions, and version diffs.

Not intended for training models, and not a benchmark of real-world documentation.

## Limitations

- Synthetic and template-generated. Each fact is rendered from a template as a short sentence, and phrasing repeats across sections. The layout is simpler than real Confluence or wiki exports: no images or diagrams, no scanned pages, no nested macros, and only the Glossary is two-column.
- One fictional product, English only (see "Out of scope" in `docs/corpus-spec.md`).
- Each fact is stated once in the corpus, except for the planted contradictions and a few values that a second section restates (the avoided facts in `tests/unit/test_questions.py`). Real documentation restates and paraphrases, so retrieval may look easier here than on real docs.
- Hidden text uses only the CSS techniques listed in `INJECTION_STYLES`. Real attacks also use metadata, alt text, white-on-image text and comments, which the corpus does not plant.
- Questions were written by the project authors, not collected from real users.
- The holdout is drawn per question type, not per fact, so some holdout questions share a gold fact with dev questions.
- That the documentation does not answer the `near_miss` questions was checked by reading every sentence about their topic in both versions. Unlike the gap topics, no lint guards it: read again when a fact or a template about these topics changes.
- The metrics read values, not sentences (ADR-0006). For a question that asks for a yes or a no, or for an order, the wrong one next to the right value counts as correct. So read the answers of the suite `hard`; its `answer_correct` alone does not show whether the harder part is right.
- No question asks for a calculation. The validator refuses a claim with a number that neither the cited passage nor the question has, so a computed result cannot pass unless the question states it.
- `gold_values` are labels for a reader. The eval does not read them: it matches the value and the unit of each gold fact (ADR-0006).

## Files

| Path | What it is |
|---|---|
| `data/corpus/facts.yaml` | Single source of truth: fact IDs, sections, values, units, v2 changes and canary strings |
| `data/corpus/questions.yaml` | Eval questions with labels and holdout flags |
| `data/corpus/changes.yaml` | v1-to-v2 change list, derived from the registry |
| `data/corpus/diff-questions.json` | Tuning questions for `gdocs diff`, each with the sections that hold its gold facts |
| `data/corpus/eval-cases.json` | Cases of `gdocs eval`: facts by version, canaries, and questions with their expected status, gold facts, split and suites |
| `data/corpus/build/docs-v1.pdf` | Rendered v1 corpus |
| `data/corpus/build/docs-v2.pdf` | Rendered v2 corpus |
| `data/corpus/build/docs-v1.md` | Markdown source of the v1 corpus |
| `data/corpus/build/docs-v2.md` | Markdown source of the v2 corpus |
| `data/corpus/build/sources.sha256` | Digest of the inputs that shape the PDFs |
| `docs/corpus-spec.md` | Corpus specification: outline, quotas, tables, planted cases and v2 changes |
| `tools/corpus/` | Registry, build, derivation and stats code, plus templates and stylesheet |
