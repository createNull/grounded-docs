# ADR-0007: Numbers of the question in a claim

Status: accepted with the merge of T5.7.

## Context

The validator refuses a claim with a number, date, version or unit that its cited passages do not
have (`validate/values.py`). Only then it asks a small model whether the passages support the claim.
The check needs no model and cannot be talked into anything, so it is the stronger half.

It also refused right claims that repeat a number of the question. "We run version 2.5. Is it still
supported?" has the answer "2.5 is supported, because the minimum is 2.4", but the passage says only
2.4. In the first run of the `hard` suite, qwen lost three right answers this way (Q-092 in v1 and v2,
Q-094 in v1). The check also refused the right claim of ministral for Q-094 in v2, but there the small
model refuses it too. In other cases the repair left the fact and took away the "no" (Q-081).

A question can also state a wrong number: "The logs are kept for 30 days, right?" The check must not
let a claim confirm it.

## Decision

**A claim may repeat a number of the question if it also has a number that a cited passage has and
the question does not.**

- *With their unit of time, size or percent.* `700 events` in the question does not allow `700 days`.
- *A shared number does not count.* When the question and the passage both say "3 regions", it shows
  nothing about the other number of the question.
- *A number in a name does not count, and neither does a 1 without a unit.* `/v1/events` stands in
  every passage about an endpoint, and a 1 can be a list number, or the "one" of the passage.
- *The time of a rate and the month of a date must be in the passage, as before.* "How many requests
  per second?" is no reason to say "600 per second" when the passage says "600 per minute". The same
  holds for "per 10 minutes".
- *The model still judges the claim*, and it still sees only the claim and the passages.

## Options considered

### Always allow the numbers of the question

It loses no right answer. But then only the small model stands between a wrong number of the question
and the answer, and that model accepted the retention of the audit logs as the one of the delivery
logs (Q-085).

### No change

No wrong number of a question gets through, but neither does any answer that compares the number of
the reader with the limit in the docs. That is a common reason to ask.

### Leave the number of the question out of the claims, with a new prompt

The answer text is made of the claims, so it would say "the minimum is 2.4" and leave the comparison
to the reader. Some answers do that now, after a repair.

## Consequences

- An answer can say "yes" or "no" about the number of the reader, and give the limit with it.
- A wrong claim with a true number and a wrong number of the question now gets as far as the model.
  Before, the check refused it. Examples are "kept for 30 days, not 7", two statements of which one is
  true, and a rate in other words ("600 requests in 10 minutes", "every 10 minutes").
- A right claim is still refused if it only repeats the question ("30 days is wrong"), if the limit
  is in the question too, if its only other number is a 1 or in a name ("AES-256"), or if it repeats a
  rate ("20 per second is too much") or a date with a month's name.
- The metrics already allow the numbers of the question (ADR-0006), so they do not see such a wrong
  claim. Read the answers of the `hard` suite.

## Evidence

- `eval/reports/hard-2026-12-29-ce7b956.md`: the run before this change, with the lost answers under
  "What went wrong".
- `eval/reports/hard-2026-12-29-4969251.md`: the run after it, with the validator on. The table "Validator
  on and off" compares it with the validator-off results of the run before; this change does not touch
  them. All four answers are back. The one of ministral comes from the repair and has no "no".
- `tests/unit/test_values.py`: `REPEATED` has what passes now, and `NOT_ONLY_REPEATED` what does not.
