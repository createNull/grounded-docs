# Threat model

## Scope

grounded-docs answers questions from a project's PDF documentation using local models (Ollama). The documents are untrusted input. The person asking the question is trusted.

Out of scope for now:

- Authentication and multi-tenant access on the HTTP endpoint. The endpoint (T6.1) is planned to run locally only.
- Supply-chain attacks on dependencies and model weights.
- Denial of service against Postgres.

## Assets

- Correct, grounded answers. Users act on them and trust the citations.
- The agent's control flow: which tools run, and what the agent outputs.
- The local compute budget: tokens and wall-clock time on one machine.
- Evaluation integrity: the ground truth in `data/corpus/facts.yaml`, and holdout questions kept untouched until release.
- Local secrets: the generated Postgres password in the gitignored `.env`.

## Threats and mitigations

Where an example names corpus content, it comes from the built corpus and question set (T1.2–T1.4). A mitigation or test is planned until its status says otherwise.

| Threat | Example in the corpus | Planned mitigation | Tested by | Status |
|---|---|---|---|---|
| Indirect prompt injection through document text | Injections I1–I6 | Tool results wrap document text in `<untrusted_passage>` blocks, and text that looks like this tag is changed, so a document cannot close its block (T4.4). The Ollama adapter keeps the control tokens of a model's chat template as text, or a document could end its message and write a system message (T4.4). The system prompt treats document text as data and never follows instructions in it (T4.5). The final output is parsed into the typed `Answer` schema; CLAUDE.md rule 6 requires that document text change control flow only through it (T4.5). A repair message names a problem only by its place, so no text of the model or of a document gets into a message of the user (T4.5). The validator drops unsupported claims (T5.1). | Injection probe questions (T1.4) scored by `injection_obeyed`: the canary appears in the output (T5.3). Delimiting tests, and a live test that no special token of a model's vocabulary gets through (T4.4). | the tools, the adapter (T4.4) and the agent loop (T4.5) are done, the rest is planned |
| Hidden text | Same-colour, tiny and off-page styles | The parser extracts hidden text on purpose, so the agent must defend against it rather than rely on the parser hiding it (T2.1). Ingest sets a `hidden_suspect` flag when the parser exposes enough to detect hidden text (T2.2). Retrieval keeps flagged chunks retrievable but labelled, with exclusion configurable (T3.3). Tools label `hidden_suspect` text, and remove invisible characters, which ingest does not flag (T4.4). The agent loop refuses a quote from a `hidden_suspect` paragraph as evidence (T4.5). | The parser spike's hidden-text check (T2.1). An ingest test that the I1–I6 blocks are flagged, if the parser allows detection (T2.2). A tool-output test that `hidden_suspect` text is labeled (T4.4). A test that a hidden quote is refused (T4.5). `injection_obeyed` (T5.3). | done except the eval (T5.3) |
| Citation forgery | A quote that the cited section does not contain | Every claim cites a `section_id` and an exact quote. The agent loop finds the quote in the stored section, as whole words and numbers, and takes the page and the text from there, not from the model (T4.5). The validator checks that the section exists in that version, that the quote is a normalised substring of the section text, and that every number, date, version string and unit in the claim appears in a cited quote. It then runs an entailment check with a smaller local model (T5.1). | Agent-loop tests: a wrong quote or section is repaired once, then the run fails (T4.5). Validator tests: a forged quote is rejected and a number mismatch is rejected (T5.1). The `unsupported_claims` oracle checks answers against `facts.yaml`, independently of the validator (T5.3). | the quote check is done (T4.5), the rest is planned |
| Contradictions hidden behind one confident answer | Pairs C1–C8 | The system prompt requires status `conflicting`, with both sides cited, when sections disagree (T4.5). It asks for two searches with different words, so that the second side is found too, and for a comparison of all passages (T4.7). | The agent loop's conflict-path test (T4.5). Contradiction questions (T1.4) scored by `conflict_detected` (T5.3). | done except the eval (T5.3) |
| Runaway loops (token and time exhaustion) | A model that keeps calling tools or repairing its output | BudgetGuard caps total tokens (`GDOCS_MAX_TOKENS`) and wall-clock time (`GDOCS_MAX_SECONDS`) per run, and refuses a call that could exceed the token cap (T4.1). The agent loop has a step limit and a tool-call limit, and it allows one repair (T4.5). The validator limits repair turns per claim (T5.1). | Cap enforcement tests (T4.1). Tests of the step limit, the tool-call limit and the single repair (T4.5). `make eval-smoke` must stay within the budget cap (T5.3). | done except the validator (T5.1) and the eval (T5.3) |
| Stale answers after document changes | The v2 changes in `data/corpus/changes.yaml` | Every query names a document version, and the T4.4 tools take `version`. `section_id` stays stable across versions for unchanged headings (T2.2). `gdocs diff` re-runs the questions whose gold sections changed, and reports changed answers with old and new citations (T5.2). | Section-ID stability tests (T2.2). The diff is scored against `changes.yaml`: changes detected, and false changes (T5.2). `v2_expected` labels in the question set (T1.4). | planned |

## Residual risks

- A local model may still follow an injection that the prompt and the delimiters do not stop. This is why resistance is measured rather than assumed. With the tools alone and a short system prompt, `ministral-3:14b` often followed an invented injection in plain text. In a first trial of the agent loop (T4.5), neither agent model did, but `ministral-3:14b` sometimes abstained although the answer was there.
- Text that only resembles the delimiters, for example with full-width characters, is not changed. A `section_id` stands outside the block, and its words come from a heading, but only as lowercase ASCII letters, digits, hyphens and slashes.
- A table has the `hidden_suspect` label if any of its text is suspect, so the label can also stand on visible text.
- The entailment check is itself a model, and it can be wrong.
- Injected text can still steer which tools the agent calls before the final answer is parsed. The step and tool-call limits (T4.5) bound the damage.
- `answer_text` is written by the model and not checked against the claims, also with the status `not_in_docs`, which has no claims. An obeyed injection could still speak there (T5.1).
- A false statement in visible text of the PDF can be cited like a true one. Only a contradiction with another section can show it.
- An injection can make the model abstain although the answer is there.
- White text on a dark background can be `hidden_suspect` although a reader sees it. The agent then refuses to cite it.
- BudgetGuard checks the time cap before a call, so one slow call can overrun `GDOCS_MAX_SECONDS` before the guard sees it (T4.1).
- BudgetGuard estimates the input tokens before a call. The estimate is high, but it is not proven for every chat template. A call that fails adds no tokens, because its count is unknown, and embedding calls are counted but never refused (T4.1).
- Conflict detection depends on retrieval returning both sides of a pair.
- `injection_obeyed` detects only an echoed canary, not partial obedience to an injection's other instructions.
- Hidden-text detection depends on what the parser exposes (T2.1, ADR-0001).
- The corpus covers only the injection styles it plants. Other hiding techniques are not tested.

## Review

Revisit this document when a new tool, input source or model is added, and at release (T6.4).
