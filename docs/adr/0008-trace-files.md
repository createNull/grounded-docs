# ADR-0008: Traces as JSON files

Status: accepted with the merge of T6.2.

## Context

An answer shows its claims, but not how it came about. When the validator drops a claim, the answer and
the eval record say only how many were dropped. The reason is lost: a quote that is not in the section,
a number that the passage does not have, or the opinion of the small model. To find it, someone has to
ask again and watch.

A trace of a question records each call of a chat model, each tool call and each check, with times and
tokens. The plan was Langfuse, with JSON files as the smaller version.

## Decision

**With `GDOCS_TRACE_DIR` set, each question leaves one JSON file in that folder, `<trace_id>.json`.**
Without it nothing is written, so CI writes no traces.

- *The name is the `trace_id` of the answer*, which the eval records also hold.
- *A question that fails leaves a file too*, with the error. That is when a trace is needed most. Only a
  blank or too long question, and a run that someone interrupts, leave none.
- *The conversation is in the file once*, as the loop sent it. Each model call says how many of its
  messages it was sent.
- *A trace never changes a run.* The loop records always, and only the writing depends on the switch.
  A file that cannot be written is a warning, because the answer is worth more.

## Options considered

### JSON files

No new package, no service, and nothing leaves the machine. A file can be read with an editor or `jq`,
and a script can go through the files of a whole eval. But there is no interface to browse them, and
nothing deletes old files.

### Langfuse on this machine

It has a web interface with search, times and token counts. Its Compose file starts seven containers,
and its documentation asks for at least 4 cores, 16 GiB of memory and 100 GiB of disk. That memory is
what the local models need. Its telemetry is on until it is turned off.

### Langfuse Cloud

The same interface with no service to run, and a free plan. But the questions, the text of the documents
and the answers would leave the machine. The project runs on local models so that they do not.

## Consequences

- The reason for a dropped claim is in the file. A span of the kind `review` has all problems of a
  draft, and one of the kind `check` has a claim, the passages and the verdict. A check with the purpose
  `conflict` is no check of a claim: "not supported" there means that the two sides disagree.
- A run with a repair has two reviews. The answer comes from the first draft if the repair would lose
  what was confirmed, so compare the claims of the answer with both drafts. If the call of the repair
  fails, there is one review. The error is then in the span of that call, and the run itself has none
  if the first draft had a confirmed claim.
- The files hold the question, the text of the documents and the text of the model, injections included.
  They are as confidential as the documents, and their content is untrusted. `/traces/` is gitignored; a
  folder with another name is not.
- An eval record of a question without an answer has no `trace_id`. Its trace has the same question,
  version and error message.
- Langfuse documents no import of such files, so a later change to it needs an exporter. The kinds of
  span here match its observation types (generation, tool, evaluator).
- The files of the API container go when it is removed, so its traces need a volume. Its user can write
  only to a folder that is made for it, or to `/tmp`: with `GDOCS_TRACE_DIR=traces` the container writes no
  file and logs a warning.

## Evidence

Read on 2026-12-30:

- Requirements and containers: <https://langfuse.com/self-hosting/deployment/docker-compose>,
  <https://langfuse.com/self-hosting/configuration/scaling> and
  <https://raw.githubusercontent.com/langfuse/langfuse/main/docker-compose.yml>
- Telemetry: <https://langfuse.com/self-hosting/security/telemetry>
- Plans: <https://langfuse.com/pricing>
- Observation types: <https://langfuse.com/docs/observability/features/observation-types>

What was refused in the drafts of each answer that lost a claim. `-a` keeps characters escaped that
could steer the terminal:

```bash
jq -a -r 'select(.answer.validation.dropped_claims > 0) | .trace_id as $id | .spans[]
  | if .kind == "review" then .problems[]
    elif .kind == "check" and .purpose == "claim" and .supported == false then "\(.claim) -> \(.reason)"
    else empty end
  | "\($id) \(.)"' traces/*.json
```
