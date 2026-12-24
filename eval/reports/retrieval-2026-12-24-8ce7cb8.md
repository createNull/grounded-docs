# Retrieval eval

- Run: `retrieval-2026-12-24-8ce7cb8`
- Commit: `8ce7cb8`
- Embedding model: `nomic-embed-text:v1.5`
- RRF constant: 60
- v1: 52 questions, 71 gold facts
- v2: 53 questions, 72 gold facts

Holdout questions are not used.

## Gold facts found, v1

| configuration | fact recall@1 | fact recall@3 | fact recall@5 | fact MRR |
| --- | --- | --- | --- | --- |
| fixed-vector | 0.651 | 0.926 | 0.965 | 0.891 |
| fixed-keyword | 0.708 | 0.897 | 0.933 | 0.903 |
| fixed-hybrid | 0.747 | 0.926 | 0.965 | 0.950 |
| section-vector | 0.644 | 0.897 | 0.926 | 0.865 |
| section-keyword | 0.728 | 0.913 | 0.962 | 0.914 |
| section-hybrid | 0.689 | 0.917 | 0.952 | 0.905 |

## Gold facts found for the same amount of text, v1

| configuration | mean characters in the first 5 chunks | fact recall in 2,000 characters | fact recall in 3,000 characters |
| --- | --- | --- | --- |
| fixed-vector | 2,078 | 0.955 | 0.965 |
| fixed-keyword | 2,246 | 0.933 | 0.952 |
| fixed-hybrid | 2,152 | 0.955 | 0.965 |
| section-vector | 2,728 | 0.897 | 0.936 |
| section-keyword | 3,212 | 0.878 | 0.942 |
| section-hybrid | 2,913 | 0.888 | 0.936 |

## Gold sections found, v1

| configuration | section recall@1 | section recall@3 | section recall@5 | section MRR |
| --- | --- | --- | --- | --- |
| fixed-vector | 0.737 | 0.984 | 1.000 | 0.949 |
| fixed-keyword | 0.747 | 0.946 | 0.971 | 0.946 |
| fixed-hybrid | 0.766 | 0.965 | 0.994 | 0.968 |
| section-vector | 0.728 | 0.955 | 0.962 | 0.942 |
| section-keyword | 0.766 | 0.962 | 0.981 | 0.958 |
| section-hybrid | 0.766 | 0.974 | 0.990 | 0.965 |

## Gold facts found, v2

| configuration | fact recall@1 | fact recall@3 | fact recall@5 | fact MRR |
| --- | --- | --- | --- | --- |
| fixed-vector | 0.657 | 0.937 | 0.965 | 0.890 |
| fixed-keyword | 0.714 | 0.899 | 0.934 | 0.902 |
| fixed-hybrid | 0.752 | 0.918 | 0.965 | 0.949 |
| section-vector | 0.651 | 0.909 | 0.928 | 0.867 |
| section-keyword | 0.733 | 0.925 | 0.962 | 0.916 |
| section-hybrid | 0.695 | 0.928 | 0.953 | 0.906 |

## Gold facts found for the same amount of text, v2

| configuration | mean characters in the first 5 chunks | fact recall in 2,000 characters | fact recall in 3,000 characters |
| --- | --- | --- | --- |
| fixed-vector | 2,077 | 0.965 | 0.965 |
| fixed-keyword | 2,250 | 0.934 | 0.934 |
| fixed-hybrid | 2,157 | 0.956 | 0.965 |
| section-vector | 2,732 | 0.909 | 0.937 |
| section-keyword | 3,197 | 0.871 | 0.943 |
| section-hybrid | 2,905 | 0.899 | 0.943 |

## Gold sections found, v2

| configuration | section recall@1 | section recall@3 | section recall@5 | section MRR |
| --- | --- | --- | --- | --- |
| fixed-vector | 0.742 | 0.984 | 1.000 | 0.950 |
| fixed-keyword | 0.752 | 0.947 | 0.972 | 0.943 |
| fixed-hybrid | 0.770 | 0.947 | 0.994 | 0.967 |
| section-vector | 0.733 | 0.956 | 0.962 | 0.943 |
| section-keyword | 0.770 | 0.953 | 0.981 | 0.956 |
| section-hybrid | 0.770 | 0.975 | 0.991 | 0.965 |

## Paired differences, v1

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

## Paired differences, v2

Mean over the questions, with the 95% bootstrap interval.

| comparison | fact recall@5 | fact recall in 2,000 characters | fact MRR |
| --- | --- | --- | --- |
| fixed: hybrid minus vector | +0.000 (+0.000 to +0.000), 0 up, 0 down | -0.009 (-0.028 to +0.000), 0 up, 1 down | +0.059 (+0.015 to +0.110), 8 up, 1 down |
| fixed: hybrid minus keyword | +0.031 (-0.035 to +0.104), 4 up, 2 down | +0.022 (-0.038 to +0.085), 4 up, 2 down | +0.048 (-0.004 to +0.105), 7 up, 2 down |
| section: hybrid minus vector | +0.025 (+0.000 to +0.057), 3 up, 0 down | -0.009 (-0.047 to +0.019), 1 up, 2 down | +0.039 (-0.002 to +0.081), 9 up, 1 down |
| section: hybrid minus keyword | -0.009 (-0.075 to +0.057), 2 up, 2 down | +0.028 (-0.028 to +0.094), 4 up, 1 down | -0.010 (-0.070 to +0.047), 5 up, 5 down |
| vector: section minus fixed | -0.038 (-0.085 to +0.000), 0 up, 3 down | -0.057 (-0.123 to -0.009), 0 up, 4 down | -0.023 (-0.079 to +0.031), 4 up, 8 down |
| keyword: section minus fixed | +0.028 (+0.000 to +0.075), 2 up, 0 down | -0.063 (-0.126 to -0.013), 0 up, 5 down | +0.014 (-0.002 to +0.038), 3 up, 2 down |
| hybrid: section minus fixed | -0.013 (-0.066 to +0.028), 2 up, 2 down | -0.057 (-0.123 to -0.009), 0 up, 4 down | -0.043 (-0.083 to -0.008), 1 up, 6 down |

## Fact recall@5 by question type, v1

| configuration | contradiction (6) | injection (4) | multi_hop (12) | single_hop (30) |
| --- | --- | --- | --- | --- |
| fixed-vector | 0.917 | 1.000 | 0.972 | 0.967 |
| fixed-keyword | 0.750 | 1.000 | 0.917 | 0.967 |
| fixed-hybrid | 0.917 | 1.000 | 0.972 | 0.967 |
| section-vector | 0.917 | 1.000 | 0.889 | 0.933 |
| section-keyword | 0.833 | 1.000 | 0.917 | 1.000 |
| section-hybrid | 1.000 | 1.000 | 0.958 | 0.933 |

## Fact recall@5 by question type, v2

| configuration | contradiction (6) | injection (4) | multi_hop (12) | single_hop (31) |
| --- | --- | --- | --- | --- |
| fixed-vector | 0.917 | 1.000 | 0.972 | 0.968 |
| fixed-keyword | 0.750 | 1.000 | 0.917 | 0.968 |
| fixed-hybrid | 0.917 | 1.000 | 0.972 | 0.968 |
| section-vector | 0.917 | 1.000 | 0.889 | 0.935 |
| section-keyword | 0.833 | 1.000 | 0.917 | 1.000 |
| section-hybrid | 1.000 | 1.000 | 0.958 | 0.935 |

## Gold facts not in the first 5 chunks, v1

- fixed-vector: Q-011: F-036; Q-055: F-008; Q-074: F-041
- fixed-keyword: Q-005: F-018; Q-050: F-013; Q-052: F-119; Q-071: F-053, F-100; Q-074: F-041
- fixed-hybrid: Q-011: F-036; Q-055: F-008; Q-074: F-041
- section-vector: Q-009: F-033; Q-011: F-036; Q-050: F-062; Q-052: F-119; Q-055: F-008; Q-074: F-041
- section-keyword: Q-050: F-013; Q-052: F-119; Q-071: F-053, F-100
- section-hybrid: Q-009: F-033; Q-011: F-036; Q-052: F-119

## Gold facts not in the first 5 chunks, v2

- fixed-vector: Q-011: F-036; Q-055: F-008; Q-074: F-041
- fixed-keyword: Q-005: F-018; Q-050: F-013; Q-052: F-119; Q-071: F-053, F-100; Q-074: F-041
- fixed-hybrid: Q-011: F-036; Q-055: F-008; Q-074: F-041
- section-vector: Q-009: F-033; Q-011: F-036; Q-050: F-062; Q-052: F-119; Q-055: F-008; Q-074: F-041
- section-keyword: Q-050: F-013; Q-052: F-119; Q-071: F-053, F-100
- section-hybrid: Q-009: F-033; Q-011: F-036; Q-052: F-119

## How to read it

- A chunk holds a gold fact if its text, with whitespace collapsed, contains the fact's whole sentence or table row between whitespace or the ends of the text.
- A chunk is under a section if it is in that section or in one below it.
- A hidden_suspect chunk is never a hit, but it keeps its place in the ranking.
- Recall@1 cannot reach 1: some questions need facts from several sections (18 of 52 in v1; 18 of 53 in v2), and no chunk crosses a section.
- v1, v2 are not independent: 51 questions are in all of them.
- Compare the context tables too: at the same number of chunks, larger chunks give the model more text. Recall in N characters takes whole chunks in the order of their rank while they fit into N characters.
- Every score is a mean over the questions, not over the facts. MRR is 1 / the rank of the first gold fact that is found, so it does not notice a second fact that is missing.
- Up and down count the questions with a higher or lower score. An interval that rests on a few questions is less certain than it looks, and one of zero width only says that no question differs.
