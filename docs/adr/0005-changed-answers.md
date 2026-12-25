# ADR-0005: When an answer counts as changed

Status: accepted with the merge of T5.2.

## Context

`gdocs diff` asks the same question about two documentation versions and must say whether the
documentation changed the answer. The two answers come from a model. It writes the same fact in other
words, it cites one sentence more or less, and sometimes it abstains although the answer is there. A
diff that reports all of that is useless, and one that hides a real change is worse.

An `Answer` (T4.5, T5.1) has a status, claims, and for each claim citations. With the validator on,
the quote of a citation is made of whole sentences or whole table rows, exactly as they stand in the
section. Only a page or column break can still cut a sentence.

## Decision

Compare **the cited passages, not the words of the answers**, and use no model for it. A passage is
a sentence, or a table row together with the header of its table. A sentence that a page break cuts
is one passage.

- `changed`: a cited passage of one answer is not in the other version. It is there if the section
  with the same `section_id` and the same headings has it at least as many times.
- `unstable`: all cited passages are in both versions, but the two answers have another status or
  rest on other passages. The cited text gives no reason for that, so it is most likely the model. It
  is reported apart, with both answers.
- `unchanged`: both answers have the same status and rest on the same passages.

## Options considered

### Compare the cited passages

Pros:

- Deterministic, so the same two answers always give the same result, and a reader can check it: the
  report marks the passage that is missing on the other side.
- It separates a change of the documentation from the noise of the model.

Cons:

- It sees only the cited passages. If a sentence next to them changes their meaning, such as "All
  values are in seconds" above a table, the result is `unchanged`. The same holds for the rest of a
  sentence after a column break, for a table that is flagged as hidden in one version only, and for the
  first row of a table without a header if another table has the same one. The list of changed
  sections still names the section.
- A change of another cell in a cited table row, of the header of its table, or of another part of a
  cited sentence counts as a change. The reader sees both passages and can tell.
- A section with a new heading has a new `section_id`, so its answers count as changed.
- Some differences that mean nothing also count as a change: other quotation marks, a hyphen at a page
  break, a table that goes on after a page break without its header, or a page break next to a list
  item without a period or a sentence that starts with a number.
- The comparison of the sections ignores where paragraphs end, because a page break also ends them. So
  it does not see words that move from the end of one paragraph to the start of the next.
- If a passage stands twice in one version and once in the other, it counts as changed, because the
  citation can be of either place. So the report says "not the same in", and not "not in".

### Compare the text of the answers

Simple, but nearly every answer would count as changed: the wording differs from run to run.

### Compare the numbers and dates in the answers

It ignores the wording, but it misses each change without a number, such as another location or a
removed feature.

### Let the validator model decide if the new passages support the old claims

It could ignore the other cells of a row, and see the text around a passage. But the validator can
accept a false claim (`docs/threat-model.md`), and here each of those is a change that nobody sees.

## Consequences

- `gdocs diff` runs each question twice, once per version. No answers are stored between runs.
- Which questions to ask comes from a file that names, for each question, the sections that hold its
  answer. For the corpus, `data/corpus/diff-questions.json` is generated from the registry and the
  PDFs, with the exact sections. The labels in `questions.yaml` name only the top-level section, and
  with them more questions would run.
- A few questions without a changed section run as a control group. A question that names no section,
  because the documentation did not have the answer, runs only there. So `gdocs diff` prints how many
  of the other questions run.
- If the agent abstains in both versions, or never cites the changed passage, the change is missed.
  The score against `changes.yaml` measures that.
- The validator should be on. Without it, a quote can be a part of a sentence, and the comparison has
  to guess which sentence it came from if the quote stands in several.
