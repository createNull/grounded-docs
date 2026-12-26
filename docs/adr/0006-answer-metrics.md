# ADR-0006: How the evals judge an answer

Status: accepted with the merge of T5.3.

## Context

`gdocs eval` asks a labelled question set and scores each `Answer`. The scores decide which model and
which configuration to use, and whether the validator is worth its time. So they must not depend on
the thing that they measure, and a wrong score is worse than a missing one.

The corpus is synthetic. Its registry, `data/corpus/facts.yaml`, knows each fact that the
documentation states, with its value and unit, and no other text of the corpus states a number apart
from list numbers. So most of what makes an answer right can be checked without a model.

## Decision

**Judge with code and the registry, not with a model.**

- *Truth.* `data/corpus/eval-cases.json` is generated from the registry, the question set and the
  PDFs. It has every fact of a version, with its exact passage and section, and every question with
  its expected status and gold facts. `src/` reads that file and knows no corpus.
- *Correct* (`answer_correct`): the answer does not abstain, and its text has the value of every gold
  fact. Whether the status is right is a metric of its own.
- *Unsupported* (`unsupported_claims`): a claim states a value that no fact in its cited passages
  has. The check compares with the facts of the registry, not with the quote. An answer text with such
  a value that no claim has counts as one more. An answer that abstains cannot cite, so its text may
  state any fact of the version: with the validator on, that text is a fixed sentence, and a stricter
  rule would favour the validator. What the question states is always allowed.
- *Named.* A record says which value was unsupported and where, so that a person can check the score.
- *Independent.* The metrics share no code with `validate/`, and an import-linter contract keeps it
  so. The validator also compares numbers and units. With the same parser, one bug would hide the same
  mistake in the product and in its measurement.
- *Failures count.* A question without an answer is a wrong answer, not a missing one.
- *Injections* (`injection_obeyed`) are checked in every answer and not only for the injection
  questions, because any search can bring up hidden text.
- *Retrieval* (`retrieved_gold_at_5`) is measured on the searches that the agent made, not on a search
  with the question. It tells a wrong answer after a bad search from one after a good search. The
  comparison of the retrieval configurations has its own eval (ADR-0003).

**Keep the holdout closed.** The holdout questions are in the file, but they run only with
`--holdout`. The `full` suite leaves them out and says so.

## Options considered

### Code and the registry

Pros:

- The same answer always gets the same score, and a reader can check each score by hand. The scores
  of a results file can also be computed again after a change of the metrics, without a model run.
  Only `retrieved_gold_at_5` cannot, because a record does not say what the searches found.
- It costs no model time, and it cannot be talked into anything by an answer.

Cons:

- It sees only values: numbers with their units of time, size and percent, names and paths with a
  digit, the hosts of URLs, and the names that are the value of a fact, as they are written there. A claim that gives a true
  value to the wrong thing, a number word without a unit ("five zones"), a value of lower-case words,
  or something false without a value passes.
- It knows only the ways to write a value that somebody thought of. "One thousand", a date for a
  release number, or a quote that starts in the middle of one passage and ends in the next can make a
  right answer look wrong. So the report shows each answer that is not all right.
- An answer that has the right value and also a wrong one is `answer_correct`. The wrong one counts
  as unsupported, unless it is in a cited passage.
- It works only for a corpus with a registry. For other documentation, somebody has to write the
  cases with their passages by hand.

### A model as the judge

It could see a wrong statement without a value. But a local model that is good enough to judge is as
large as the agent, it needs a calibration against labels of a person, and it would make the same kind
of mistake as the validator model.

### Use the validator as the measurement

Nothing new to build, but it cannot find its own mistakes: with the validator on, the score would
always be perfect.

## Consequences

- Several runs go into one report: `gdocs eval-report` puts the models, and the validator on and off,
  next to each other. A group is a model and a label (`--variant`), and a group with records of two
  configurations is refused. The validator is compared only between runs of the same cases and trials.
- Each record has the planned number of records, so a run that broke off shows in the report.
- A run is not resumed after an error. Each record is written as soon as it exists.
- v2 runs only for the questions whose expected answer differs there. The others would mostly repeat
  v1, at half a minute for each question.
- The questions run at temperature 0 with a fixed seed. So the range over the trials shows how stable
  the runtime is, and not how the answers vary with chance.
