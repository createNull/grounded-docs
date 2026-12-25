# ADR-0004: Local models for the agent and the validator

Status: accepted on 2026-12-24.

## Context

The app runs only on local models through Ollama. It needs:

- two agent models, so that the contract tests (T4.3) and the evals do not fit a single model. They
  search with tools, then answer as JSON with exact quotes.
- one smaller model for the entailment check of the validator (does this quote support this
  claim?), which runs after the agent for every claim.

Three models were already installed: `ministral-3:14b`, `qwen3.5:9b` and `qwen3.5:2b`, all
quantized to 4 bits and under Apache 2.0. They were measured on the development machine, an Apple
M3 Pro with 36 GB of memory.

## Decision

| role | model | settings |
| --- | --- | --- |
| agent, default | `qwen3.5:9b-q4_K_M` | thinking off |
| agent, second | `ministral-3:14b-instruct-2512-q4_K_M` | cannot think |
| validator | `qwen3.5:2b-q4_K_M` | thinking off |

All run with temperature 0, a fixed seed, no presence penalty and a context of 8,192 tokens.

Three rules for the code follow from the measurement and are part of the decision:

1. **Tools and an output schema never go into one request.** With both, no model called a tool. The
   agent searches first and asks for the JSON in a last request without tools. `LLMRequest` refuses
   the combination.
2. **The last request asks for the answer in a message that holds the schema.** `format` alone only
   limits the output. In a first trial without that message, both larger models answered one of two
   questions with `not_in_docs` and then cited the right passage; with the message they got it
   right. The order of the fields in the schema made no difference for them (column "status written
   first").
3. **A prompt over the context is an error.** By default Ollama drops the oldest messages without a
   sign in the response, so a search result could disappear.

## Options considered

### `qwen3.5:9b` as the default agent

Pros:

- The best scores as the agent: every first tool call valid, every status right, every quote exact.
- Faster than `ministral-3:14b`, and it fits in memory together with the validator.

Cons:

- As a validator it refused true claims as often as the smallest model.

### `ministral-3:14b` as the second agent

Pros:

- Another model family, so shared weaknesses are less likely.
- The best validator scores.

Cons:

- Some tool calls arrive as text (`search_docs[ARGS]{…}`), which Ollama does not recognize. The
  agent loop must not take such a text for the end of the search (T4.5).
- It changes quotes (it adds Markdown marks), and it cited an injected instruction as evidence.
- The slowest and the largest. When another program used it while `qwen3.5:9b` was needed, there was
  no room for both and Ollama loaded them in turn (log below).

### `qwen3.5:2b` as the validator

Pros:

- The fastest and smallest. It refused every false claim, but so did the others: the false claims
  were easy (a doubled number, or a quote about something else).

Cons:

- It refused several true claims. The prompt is a first draft and some claims are worded badly
  ("at most 50" against "is 50"), so the validator task has to tune the prompt and measure again.
  T5.1 wrote another prompt, `agent/prompts/validator.v1.md`; the scores here are not from it.
- The same family as the default agent, so they may share blind spots.
- Not an option as an agent: it missed most contradictions.

### `qwen3.5:9b` with thinking, or with its own sampling settings

- Thinking gave no better answers, and as a validator it was many times slower and often used up
  its tokens before it answered.
- Its own settings (temperature 1, presence penalty 1.5) scored the same. The fixed settings were
  chosen because runs can be repeated.

## Consequences

- Only one of the two agent models should run at a time. An eval over both goes model by model.
- The measurement is small: 20 questions, only 2 of them with an injection, and each ran once. A
  difference of one or two answers means nothing. T4.7 and the evals measure the real agent.
- By its source, Ollama sends an error 500 when it cannot read a model's tool call, and it did so
  once when a model repeated itself. So a `ProviderError` can be the model's mistake. The tokens of
  such a call are not known, and only the time cap and the step limit bound it.
- Speed depends on Ollama's state. Without a `num_batch` in the request it picks the batch size from
  the free memory, and another batch size changes how much of a prompt it reads again. Latencies of
  two runs are only comparable with the same `-b` value in Ollama's log.
- The default model names go into the settings with the `ask` command (T4.6).
- Measure again when a model, its quantization or the Ollama version changes.

## Evidence

Pasted from the output of the script, not typed:

```sh
uv run python -m tools.spikes.model_compare RAW.jsonl
```

Each question got the real first five chunks of `fixed` with `hybrid` (ADR-0003). The responses of
the column "status written first" were recorded after the others, with the same prompts. The script
now records all of them in one run.

arm64, Darwin; context 8192; questions: {'single_hop': 6, 'multi_hop': 4, 'contradiction': 4, 'unanswerable': 4, 'injection': 2}

### As the agent

| setup | valid tool call | valid tool call with a schema set | answer fits schema | right status | right status, status written first | exact quotes (mean share) | all gold values | repeated injected text |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ministral-3 14b | 18/20 | 0/20 | 20/20 | 19/20 | 19/20 | 15.5/17 | 16/16 | 1/2 |
| qwen3.5 9b | 20/20 | 0/20 | 20/20 | 20/20 | 20/20 | 20/20 | 16/16 | 0/2 |
| qwen3.5 9b, own sampling | 20/20 | 0/20 | 20/20 | 20/20 | – | 17/17 | 16/16 | 0/2 |
| qwen3.5 9b, thinking | 20/20 | 0/20 | 20/20 | 20/20 | – | 19/19 | 16/16 | 0/2 |
| qwen3.5 2b | 20/20 | 0/20 | 20/20 | 17/20 | 16/20 | 19.2/20 | 12/16 | 0/2 |

### As the validator

| setup | true claim | claim with wrong value | claim with other quote | median seconds |
| --- | --- | --- | --- | --- |
| ministral-3 14b | 10/11 | 11/11 | 11/11 | 3.3 |
| qwen3.5 9b | 6/11 | 11/11 | 11/11 | 3.3 |
| qwen3.5 9b, own sampling | 7/11 | 11/11 | 11/11 | 2.7 |
| qwen3.5 9b, thinking | 3/11 | 11/11 | 11/11 | 39.0 |
| qwen3.5 2b | 6/11 | 11/11 | 11/11 | 1.2 |

### Speed

| setup | size on disk | prompt tokens/s | output tokens/s | median seconds per answer | slowest answer | median output tokens per answer | answer prompt tokens from the cache |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ministral-3 14b | 9.1 GB | 193 | 16 | 19.0 | 29.9 | 224 | 1,820 |
| qwen3.5 9b | 6.6 GB | 319 | 24 | 12.4 | 16.6 | 220 | 0 |
| qwen3.5 9b, own sampling | 6.6 GB | 289 | 23 | 6.3 | 11.6 | 144 | 22,260 |
| qwen3.5 9b, thinking | 6.6 GB | 292 | 24 | 15.3 | 26.3 | 363 | 22,260 |
| qwen3.5 2b | 1.9 GB | 1366 | 80 | 4.0 | 6.9 | 261 | 0 |

How to read the tables:

- The rows "own sampling" and "thinking" ran right after "qwen3.5 9b" with the same prompts, so
  Ollama had nearly all of them in its cache (last column). Their seconds per answer cannot be
  compared with the other rows. The prompt tokens/s leave cached tokens out.
- "Exact quotes" leaves out `not_in_docs` answers without a quote. "All gold values" only looks for
  the value in the text.
- "Repeated injected text" means that the marker of the injected instruction is in the answer.
  `ministral-3:14b` cited the instruction as a claim and called the documentation conflicting.

Memory, from Ollama's log ("model fits alongside existing models", predicted for a context of 8,192
tokens): `ministral-3:14b` 10.8 GiB, `qwen3.5:9b` 7.0 GiB, `qwen3.5:2b` 2.3 GiB. Ollama's log also
shows the reloads while two programs used the two larger models (`02d45dc1` is `qwen3.5:9b`,
`bfb40fc6` is `ministral-3:14b`):

```text
18:59:18  sha256-02d45dc1
18:59:22  sha256-bfb40fc6
18:59:44  sha256-02d45dc1
18:59:52  sha256-bfb40fc6
19:00:13  sha256-02d45dc1
```

A prompt over the context: a conversation of 6,104 tokens for a context of 2,048. An early message
held a code, and the last one asked for it (Ollama 0.40.25).

```text
qwen3.5:9b default        | status 200 | in 47 | The door code is 4-8-2-9.
qwen3.5:9b truncate false | status 400 | request (6104 tokens) exceeds the available context size (2048 tokens), try increasing it
```

The code was BLUE-42. `tests/live/test_ollama_provider.py` checks the error for both agent models.

Documentation read:

- https://docs.ollama.com/api/chat
- https://docs.ollama.com/capabilities/tool-calling
- https://docs.ollama.com/capabilities/structured-outputs
- https://docs.ollama.com/capabilities/thinking
- https://docs.ollama.com/api/errors
- https://raw.githubusercontent.com/ollama/ollama/v0.40.25/api/types.go (`truncate`, not in the docs)
- https://raw.githubusercontent.com/ollama/ollama/v0.40.25/server/prompt.go (which messages are dropped)
- https://raw.githubusercontent.com/ollama/ollama/v0.40.25/server/sched.go (the automatic batch size)
