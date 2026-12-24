# ADR-0002: Embedding model

Status: accepted on 2026-12-24.

## Context

Vector search (T3.3) needs a model that turns chunks and questions into vectors. It must run locally
in Ollama, like every model of this project. The corpus is English technical documentation, and a
chunk is short. The database column has a fixed dimension, so a later change of model needs a
migration and a new index.

## Decision

Use **`nomic-embed-text:v1.5`** with its 768 dimensions.

It is the fastest and the smallest download, and its scores on our corpus are at least level with
the others. The scores alone do not decide: nearly all MRR differences are within the noise.

## Options considered

All three have the Apache 2.0 license.

### `nomic-embed-text:v1.5`

Pros:

- The highest score in every `fixed` row of the table. On the `section` chunks it is level with the
  others.
- About 5 seconds for the whole corpus, and a 274 MB download.

Cons:

- The oldest of the three, for English only.
- Ollama limits its input to 2,048 tokens, the smallest limit of the three (the model itself can
  take 8,192). Our longest chunk is far below that (row "longest chunk").

### `embeddinggemma-2:270m`

Pros:

- The highest recall@1 and MRR on the `section` chunks, by a small margin.
- Its document format has a field for a title, where a heading path fits. Column "with titles": it
  raises the MRR on the `fixed` chunks a little and does not help the `section` chunks, which have
  the heading already.

Cons:

- The lowest MRR on the `fixed` chunks. Without titles this is the only interval that leaves out
  zero; with titles it does not.
- On this Mac, Ollama installs a 4-bit version (row "number format"), so it ran at a lower precision
  than the other two.

### `qwen3-embedding:0.6b`

Pros:

- The highest recall@5 on the `section` chunks, by a small margin.
- The highest score on its model card (MTEB, English), and the longest input limit.

Cons:

- The slowest, with the largest download (639 MB) and longer vectors (1,024 numbers).

### Not measured

- `mxbai-embed-large`: its input limit is 512 tokens.
- `bge-m3`: a 1.2 GB download, and its strength is other languages.

## Consequences

- The migration pins `vector(768)`. Another model means a new migration, a new model ID and a new
  index. `chunks.embedding_model` names the model of each vector.
- The model expects a prefix: `search_document: ` for chunks and `search_query: ` for questions. The
  cache key includes the prefix.
- Text over the input limit must raise an error. Ollama cuts it silently by default.
- The scores come from 52 questions, and one of the six intervals below leaves out zero, which can
  happen by chance. Measure again if the corpus grows or changes language.
- The hit rule of the spike (the chunk holds the exact fact) leaves room below 1 for T3.4 to compare
  configurations. T3.4 should use a rule like it.

## Evidence

Output of `tools/spikes/embedding_compare.py`, pasted, not typed:

```sh
uv run python -m tools.spikes.embedding_compare
```

Machine: macOS-26.6.2-arm64-arm-64bit-Mach-O; Ollama 0.40.25
Questions: 52 without holdout, with 71 gold facts, searched in v1

| Metric | `nomic-embed-text:v1.5` | `embeddinggemma-2:270m` | `embeddinggemma-2:270m with titles` | `qwen3-embedding:0.6b` |
|---|---|---|---|---|
| number format | F16 | nvfp4 | nvfp4 | Q8_0 |
| vector length | 768 | 768 | 768 | 1024 |
| chunks embedded (v1 and v2, both strategies) | 480 | 480 | 480 | 480 |
| first pass over all chunks (s) | 4.9 | 7.7 | 7.8 | 12.9 |
| second pass over all chunks (s) | 4.9 | 7.7 | 7.8 | 12.9 |
| longest chunk (model tokens) | 216 | 237 | 235 | 223 |
| fixed: recall@1 | 0.651 | 0.567 | 0.596 | 0.606 |
| fixed: recall@3 | 0.926 | 0.862 | 0.869 | 0.881 |
| fixed: recall@5 | 0.965 | 0.917 | 0.907 | 0.917 |
| fixed: MRR | 0.891 | 0.802 | 0.825 | 0.844 |
| section: recall@1 | 0.644 | 0.654 | 0.612 | 0.631 |
| section: recall@3 | 0.897 | 0.891 | 0.878 | 0.888 |
| section: recall@5 | 0.926 | 0.917 | 0.907 | 0.933 |
| section: MRR | 0.865 | 0.872 | 0.843 | 0.850 |

MRR of `nomic-embed-text:v1.5` minus another, with the 95% bootstrap interval over the questions:

- fixed, minus `embeddinggemma-2:270m`: +0.089 (+0.017 to +0.165)
- section, minus `embeddinggemma-2:270m`: -0.008 (-0.070 to +0.053)
- fixed, minus `embeddinggemma-2:270m with titles`: +0.066 (-0.007 to +0.146)
- section, minus `embeddinggemma-2:270m with titles`: +0.022 (-0.044 to +0.089)
- fixed, minus `qwen3-embedding:0.6b`: +0.047 (-0.019 to +0.116)
- section, minus `qwen3-embedding:0.6b`: +0.014 (-0.042 to +0.074)

How to read it:

- A chunk is a hit only if it holds the gold fact: its whole sentence, or its table row. Recall@k is
  the share of a question's facts found in the first k chunks, averaged over the questions. MRR is the
  average of 1 / rank of the first hit.
- Recall@1 cannot reach 1, because some questions need two facts from different sections.
- Only questions that v1 answers count. Holdout questions were not used.
- Each model got the prompt format that its own card asks for.
- The corpus is embedded in both versions and with both chunkers, in batches of 32. The model was
  loaded before the clock started. Other programs that use the GPU change the time.

Documentation read:

- https://ollama.com/library/nomic-embed-text
- https://ollama.com/library/embeddinggemma-2
- https://ollama.com/library/qwen3-embedding
- https://ollama.com/library/mxbai-embed-large
- https://ollama.com/library/bge-m3
- https://huggingface.co/nomic-ai/nomic-embed-text-v1.5
- https://huggingface.co/google/embeddinggemma-2
- https://huggingface.co/Qwen/Qwen3-Embedding-0.6B
- https://docs.ollama.com/api/embed.md
