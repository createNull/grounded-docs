# Issue tracker: PLAN.md

Issues, specs and tickets for this repo are tasks in `PLAN.md` at the repo root. `PLAN.md` is local and gitignored, and this repo is public, so plan content reaches GitHub only as task IDs and short quotes in PR descriptions. GitHub Issues are unused.

A task is a checkbox line, ``- [ ] **T2.1 Title** `[tag]` · 2 h``, followed by indented sub-bullets (`**Read first:**`, `**Do:**`, `**Done when:**`, `**Commit:**`). Tasks sit under `### Milestone N` headings in `## 4. Tasks`. The tag names who does the task; see `## Delegation` in `CLAUDE.md`. Copy the shape of a neighbouring task when adding one.

## Operations

- **Create an issue:** add a task block under the milestone it belongs to, with the next free ID in that milestone (`T2.5` after `T2.4`). Task IDs are permanent: PRs, docs and other tasks cite them.
- **Read an issue:** `grep -n '\*\*T2.1 ' PLAN.md`, then read the block down to the next task line.
- **List issues:** open tasks are the `- [ ]` lines; the next one is the first unchecked task from the top.
- **Comment on an issue:** add a sub-bullet to the task that names its source, e.g. `- Decided in PR #10 (T1.4): …`.
- **Apply / remove labels:** set or change a `- **Status:** <label>` sub-bullet; the label strings are in `triage-labels.md`. A task with no Status line is ready to work.
- **Close:** tick the box (`- [x]`) once the task's Done-when passes and its PR is merged. A dropped task is ticked with a dated note saying why.

## When a skill says "publish to the issue tracker"

Add task blocks to `PLAN.md`. A spec spanning several tickets becomes its own milestone section, or a run of tasks under an existing milestone, one task per ticket.

## When a skill says "fetch the relevant ticket"

Read the task block by its ID, as in **Read an issue**. The user usually names the ID.

## Wayfinding operations

Used by `/wayfinder`. The **map** is a milestone section; its tasks are the **child** tickets.

- **Map:** the milestone's opening lines hold the Notes / Decisions-so-far / Fog.
- **Child ticket:** a task block with a `- **Type:** research|prototype|grilling|task` sub-bullet.
- **Blocking:** a `- **Blocked by:** T2.1, T2.3` sub-bullet. A task is unblocked when every task it lists is ticked.
- **Frontier:** the first unchecked, unblocked, unclaimed task from the top.
- **Claim:** set `- **Status:** claimed` before any work.
- **Resolve:** add `- **Answer:** …` to the task, tick it, then add a one-line pointer to the map's Decisions-so-far.
