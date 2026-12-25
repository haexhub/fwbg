---
name: speckit-reuse-tasks
description: Check that the task list carries out the plan's Reuse section
compatibility: Requires spec-kit project structure with .specify/ directory
metadata:
  author: haexmas
  source: reuse:commands/speckit.reuse.tasks.md
---

# Check the tasks against the Reuse section

Runs after `/speckit-tasks`. `/speckit-reuse-plan` decided what is reused,
extended and new; neither planning nor task generation checks that the decision
survived.

## User Input

```text
$ARGUMENTS
```

## Steps

1. **Read `## Reuse` in the feature's `plan.md`.** When the section is missing,
   say so and stop: `/speckit-reuse-plan` has to run and the plan has to carry
   its result before the tasks can be trusted.

2. **Check every "Extended" entry against `tasks.md`.** There must be a task
   that extends the artifact and covers each caller the entry names, ordered
   before every task that depends on the extension.

3. **Check every "Reused as it is" and "New" entry.** No task may write a
   second version of a reused artifact; every new one is created in the file the
   entry names.

4. **Repair `tasks.md`** where a check fails, in its own format, and list what
   changed. When the failure shows that the decision itself is wrong, stop for
   the operator instead.