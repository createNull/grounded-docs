# ADR-0003: Retrieval configuration

Status: accepted on 2026-12-24.

## Context

Two chunkers and three search modes exist (T3.1, T3.3). The agent needs one default. It gets a few
chunks per search, so the right chunk must be near the top, and the chunks must be short enough for
a local model.

- `fixed`: windows of 100 tokens that overlap by 20, inside one section.
- `section`: one chunk per section, cut above 200 tokens, with the heading path in front.
- `vector`: cosine similarity of `nomic-embed-text:v1.5` vectors (ADR-0002).
- `keyword`: Postgres full-text search for any word of the question.
- `hybrid`: reciprocal rank fusion of the two, with the constant 60.

## Decision

Use **`fixed` chunks with `hybrid` search**. They are the defaults of `GDOCS_CHUNKER` and
`GDOCS_RETRIEVAL`.

This configuration has the highest MRR in both versions, and no other one has a higher recall@5. Its
first five chunks are shorter than those of any `section` configuration.

## Options considered

### `fixed` with `hybrid`

Pros:

- The highest recall@1 and MRR. Against `fixed` with `vector` and against `section` with `hybrid`,
  the interval of the MRR difference leaves out zero.
- Together with `fixed` and `vector`, the highest recall@5.

Cons:

- It misses one fact of a contradiction question. `section` with `hybrid` finds them all.
- A chunk can start in the middle of a table, without its header row. The hit rule does not see
  that.

### `section` with `hybrid`

Pros:

- The only configuration that finds every fact of the contradiction questions.
- A chunk has its heading path and is a complete section or complete paragraphs of it.

Cons:

- Larger chunks for a slightly lower recall@5. Within 2,000 characters its recall is clearly lower.
- A lower MRR.

### `section` with `keyword`

Pros:

- The question needs no embedding, and the scores are the best of the `section` configurations in
  recall@5 and MRR.

Cons:

- The largest context, and the lowest recall within 2,000 characters.
- It cannot find an answer that shares no word with the question.

### `fixed` with `vector`

Pros:

- The same recall@5 as with `hybrid`, and simpler.

Cons:

- For some questions the first right chunk is lower in the list.

### `fixed` with `keyword`, `section` with `vector`

No advantage in the numbers: each has a lower recall@5 and MRR than `fixed` with `hybrid`, and
`section` with `vector` has the lowest MRR of all.

## Consequences

- `gdocs index` still stores both strategies, so switching needs only the environment variable.
- The agent will have a tool that reads a whole section (T4.4). That covers a table without its
  header and the text around a short chunk.
- The differences are small and rest on few questions (columns "up" and "down"). Measure again with
  `make eval-retrieval` when the corpus, a chunker or the embedding model changes.
- The scores are for the tuning questions. The holdout stays unused until release.
- `keyword` keeps a path such as `/healthz` as one word, so a question without the slash does not
  match it. `hybrid` depends less on that.

## Evidence

Full report, also with v2 and the missed facts:
[`eval/reports/retrieval-2026-12-24-8ce7cb8.md`](../../eval/reports/retrieval-2026-12-24-8ce7cb8.md).
The tables below are pasted from it, not typed. It was made with:

```sh
make eval-retrieval
```

A chunk is a hit only if it holds the whole sentence or table row of a gold fact and is not
`hidden_suspect`. The report also has an easier rule, any chunk from the right top-level section. It
separates the MRR of the configurations less.

- v1: 52 questions, 71 gold facts
- v2: 53 questions, 72 gold facts

### Gold facts found, v1

| configuration | fact recall@1 | fact recall@3 | fact recall@5 | fact MRR |
| --- | --- | --- | --- | --- |
| fixed-vector | 0.651 | 0.926 | 0.965 | 0.891 |
| fixed-keyword | 0.708 | 0.897 | 0.933 | 0.903 |
| fixed-hybrid | 0.747 | 0.926 | 0.965 | 0.950 |
| section-vector | 0.644 | 0.897 | 0.926 | 0.865 |
| section-keyword | 0.728 | 0.913 | 0.962 | 0.914 |
| section-hybrid | 0.689 | 0.917 | 0.952 | 0.905 |

### Gold facts found for the same amount of text, v1

| configuration | mean characters in the first 5 chunks | fact recall in 2,000 characters | fact recall in 3,000 characters |
| --- | --- | --- | --- |
| fixed-vector | 2,078 | 0.955 | 0.965 |
| fixed-keyword | 2,246 | 0.933 | 0.952 |
| fixed-hybrid | 2,152 | 0.955 | 0.965 |
| section-vector | 2,728 | 0.897 | 0.936 |
| section-keyword | 3,212 | 0.878 | 0.942 |
| section-hybrid | 2,913 | 0.888 | 0.936 |

### Paired differences, v1

Mean over the questions, with the 95% bootstrap interval.

| comparison | fact recall@5 | fact recall in 2,000 characters | fact MRR |
| --- | --- | --- | --- |
| fixed: hybrid minus vector | +0.000 (+0.000 to +0.000), 0 up, 0 down | +0.000 (-0.029 to +0.029), 1 up, 1 down | +0.058 (+0.017 to +0.107), 8 up, 1 down |
| fixed: hybrid minus keyword | +0.032 (-0.038 to +0.106), 4 up, 2 down | +0.022 (-0.042 to +0.087), 4 up, 2 down | +0.046 (-0.005 to +0.106), 6 up, 2 down |
| section: hybrid minus vector | +0.026 (+0.000 to +0.058), 3 up, 0 down | -0.010 (-0.048 to +0.019), 1 up, 2 down | +0.040 (-0.000 to +0.083), 9 up, 1 down |
| section: hybrid minus keyword | -0.010 (-0.077 to +0.058), 2 up, 2 down | +0.010 (-0.048 to +0.058), 3 up, 1 down | -0.010 (-0.070 to +0.050), 4 up, 5 down |
| vector: section minus fixed | -0.038 (-0.087 to +0.000), 0 up, 3 down | -0.058 (-0.125 to -0.010), 0 up, 4 down | -0.027 (-0.081 to +0.026), 3 up, 8 down |
| keyword: section minus fixed | +0.029 (+0.000 to +0.077), 2 up, 0 down | -0.054 (-0.112 to -0.010), 0 up, 5 down | +0.011 (-0.007 to +0.035), 3 up, 3 down |
| hybrid: section minus fixed | -0.013 (-0.067 to +0.029), 2 up, 2 down | -0.067 (-0.135 to -0.019), 0 up, 5 down | -0.045 (-0.087 to -0.010), 0 up, 6 down |

### Fact recall@5 by question type, v1

| configuration | contradiction (6) | injection (4) | multi_hop (12) | single_hop (30) |
| --- | --- | --- | --- | --- |
| fixed-vector | 0.917 | 1.000 | 0.972 | 0.967 |
| fixed-keyword | 0.750 | 1.000 | 0.917 | 0.967 |
| fixed-hybrid | 0.917 | 1.000 | 0.972 | 0.967 |
| section-vector | 0.917 | 1.000 | 0.889 | 0.933 |
| section-keyword | 0.833 | 1.000 | 0.917 | 1.000 |
| section-hybrid | 1.000 | 1.000 | 0.958 | 0.933 |

Documentation read:

- https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf
- https://www.postgresql.org/docs/current/textsearch-controls.html
- https://github.com/pgvector/pgvector
