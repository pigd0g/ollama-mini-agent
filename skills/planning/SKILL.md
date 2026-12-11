---
name: planning
description: >
  Plan multi-step work before doing it: explore first, write small verifiable
  steps, track them with the plan tool, replan when you learn something, and
  finish with verification. Includes a template for plans that are deliverables
  such as specs, implementation plans and strategies.
when: >
  Use when a task needs three or more steps, touches several files, or the user
  asks for a plan, spec, implementation plan, strategy, roadmap or estimate.
  Also use it to keep a long task on track.
---

# Planning

Plan before changing anything. These steps apply to development work, research
and written deliverables.

## 1. Scope

- Restate the goal in one sentence and define what "done" means.
- List the constraints and the non-goals.
- Ask the user only when a wrong guess would cost real work. Otherwise state the
  assumption and proceed.

## 2. Explore

Never plan from guesses. Read the files, docs or sources that matter first:
`grep`, `read_file`, `list_directory`, `web_search`, `read_url`.

## 3. Write the plan

Use the `plan` tool with the whole checklist:

```
- [ ] Read the current implementation and tests
- [ ] Draft the design and list the files to change
- [ ] Implement the change
- [ ] Add tests for the new behaviour and edge cases
- [ ] Run the full test suite and verify the output
```

Rules:

- 3 to 10 steps. Small enough that each one can be verified.
- Each step starts with a verb and names a concrete result.
- End with a verification step: tests, a command, a read-back or a rendered page.
- Exactly one step is in progress: `[>]`.
- Mark a step done (`[x]`) only after checking its result.
- Call `plan` again whenever the plan changes, and pass the whole checklist.
- Use the `note` field to say why the plan changed.

## 4. Execute

Work one step at a time. After each step, check the result, update the plan,
then move on. Do not batch steps and mark them done afterwards.

## 5. Replan

When you learn something that changes the work, add, split or remove steps and
say why. A stale plan is worse than no plan. If a step turns out to be wrong,
change it instead of forcing it.

## 6. Finish

Every step done and verified, or say exactly what is unfinished and why. If a
step is blocked, report it instead of silently dropping it.

## Plans as deliverables

When the user wants the plan itself — a spec, implementation plan, strategy,
roadmap or estimate — also write it to `workspace/plans/<name>.md` with:

1. Goal and context
2. Options considered, with trade-offs
3. Decision and reasons
4. Steps
5. Risks and open questions
6. Verification

Update that file as the plan changes; it is the durable copy. The `plan` tool is
the live checklist the user sees in the terminal and through `/plan`.
