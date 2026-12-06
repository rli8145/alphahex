# Workstreams: running multiple agents

How to split [TASKS.md](../TASKS.md) across parallel agents without merge conflicts.
Shared rules and file ownership are in [AGENTS.md](../AGENTS.md).

## Lanes

Five lanes. Each owns a disjoint set of files, so they can run at the same time.

| Lane | Agent focus | Tasks | Starts |
| --- | --- | --- | --- |
| **eval** | Tests/CI, agent registry, shared runner, arena, reports | T0.1, T0.2, T0.7, T0.8, T1.1, T1.5, T1.6, T1.8, T2.10, T3.5, T6.1 | Wave 0 (first) |
| **engine** | Rules, chance/RNG, replays, bank, observation, engine speed | T0.4, T0.5, T0.9, T1.2, T1.3, T1.4, T2.1, T2.2, T2.3, T2.6, T2.7 (engine side) | Wave 1 |
| **search** | Bot behavior: candidates, heuristic, determinization, search, deadline, telemetry | T0.3, T0.6, T2.5, T2.7 (bot side), T2.8, T2.9, T3.1, T3.2, T3.3, T3.4, T3.6, T6.2 | Wave 1 |
| **web** | API endpoints + React: replay viewer, UI parity, live watch, local play | T1.7, T2.4, T3.7, T5.1, T5.2 | Wave 2 |
| **ml** | Training data, checkpoints, models, self-play loop | T4.1–T4.9 | Wave 3 |

**How many agents at once:** 3 in Waves 0–1 (eval, engine, search), 4 from Wave 2
(+ web), 5 from Wave 3 (+ ml). More than one agent per lane is not recommended:
`rules.py` and `mcts_bot.py` are single hot files, and two agents in them will conflict
constantly. You act as **integrator**: review PRs into `dev`, resolve cross-lane
questions, and run the arena checks.

## Providers and cross-review

Both Claude and Codex are used. Every implementation branch gets a review from the
*other* provider before the orchestrator merges it into `dev`:
- Claude implements → Codex (`gpt-6.2-sol`, high effort) reviews.
- Codex implements → Claude (Opus, high effort) reviews.

**Usage balancing (2026-12-06):** the owner has more Codex capacity than Claude. Codex takes most implementation (engine, eval, web, ml). Claude keeps the search lane and the orchestrator. Reviews of Codex work use Claude Sonnet (high effort) unless the change is a contract or high-risk, in which case Opus is used.

Reviewers are read-only. They report findings (correctness, rule-compliance, test gaps,
lane-ownership violations), and the implementing agent fixes them. If a fix is large,
a re-review is a fresh review task.

Default provider per lane (the orchestrator may rebalance by load):

| Lane | Implementer | Reviewer | Rationale |
| --- | --- | --- | --- |
| eval | Claude (Wave 0–1), then Codex | the other | infra-heavy. Alternate to keep both busy |
| engine | Claude (Wave 1), then Codex for contract-heavy T1.2/T1.3/T2.1/T2.3 | the other | precise, spec-driven rule work suits Codex. Claude reviews rules against docs |
| search | Claude | Codex | iterative design + experiments |
| web | Codex (from T1.7) | Claude | rebalanced for usage |
| ml | Codex | Claude | schema/training-loop engineering. Claude reviews methodology |

## Waves

A wave is a set of tasks that can run in parallel. Start the next wave's task in a
lane as soon as its dependencies (TASKS.md) are merged into `dev`. You don't need to wait
for the whole wave.

| Wave | eval | engine | search | web | ml |
| --- | --- | --- | --- | --- | --- |
| **0** (½ day) | **T0.1** test harness + CI (everyone else waits for this, or starts and rebases) | - | - | - | - |
| **1** (M0) | T0.2 invariants, T0.7 eval-report, T0.8 hygiene | T0.4 → T0.5 Longest Road, T0.9 turn owner | T0.3 freeze legacy → T0.6 keep wins/END_TURN | - | - |
| **2** (M1) | T1.1 registry → T1.5 runner → T1.6 arena → T1.8 pilot | **T1.2 chance interface (contract PR first)** → T1.3 replay schema (contract first) → T1.4 | T2.9 deadline mechanism, T3.1 chooser-correct search | T1.7 replay viewer (build against the T1.3 schema contract) | - |
| **3** (M2) | arena runs for every behavior PR | **T2.1 bank → T2.2 YoP → T2.3 observation schema (contract first)** → T2.6 perf 1 | T2.5 determinizer (after the T2.3 contract), T3.2 chance nodes (after T1.2) | T2.4 UI parity, replay viewer polish | T4.1 data schema, T4.2 checkpoint compat, T4.5 symmetry |
| **4** (M2→M3) | T2.10 rebaseline, T3.5 equal-time comparison | T2.7 award caching / perf 2, engine support requests | T2.8 better heuristic, T3.3 expansion, T3.4 greedy/shallow, T3.6 telemetry | T3.7 live watch (after the T3.6 contract) | T4.3 value baseline, T4.4 action scorer |
| **5** (M4) | promotion protocol support, gauntlets | profiling-driven speedups | neural leaf eval integration in search (pairs with ml on T4.7) | T5.1 prep (difficulty picker, model display) | T4.6 pilot → T4.7 self-play loop → T4.8 → T4.9 |
| **6** (M5/M6) | T6.1 sunset gate | - | T6.2 remove heuristic | T5.1, T5.2 | continue T4.9 |

Two dependency relaxations versus TASKS.md, to keep the search lane busy early:
- **T2.9 deadline**: build the mechanism now. Tune budgets after T2.6.
- **T3.1 chooser-correct search**: implement on the current state access now, then rebase onto T2.5 (same lane, so no conflict).

## Contract PRs (merge these early, they unblock other lanes)

| Contract | Owner | Unblocks |
| --- | --- | --- |
| Chance/RNG interface (T1.2) | engine | eval runner T1.5, search T3.2, replay T1.3 |
| Replay schema v1 (T1.3) | engine | web T1.7, eval T1.6 |
| Agent protocol + registry spec (T1.1) | eval | search (registering agents), web T3.7 |
| Observation schema v1 (T2.3) | engine | search T2.5, web T2.4, ml T4.1 |
| Telemetry schema (T3.6) | search | web T3.7 |
| Training record + checkpoint schema (T4.1/T4.2) | ml | search (neural leaf eval) |

A contract PR contains: dataclasses/types, a version constant, docstrings, one
round-trip test, and no implementation beyond stubs.

## Setup for you (the integrator)

```bash
git checkout docs/engine-audit-plan
git checkout -b dev                 # integration branch; all agent PRs target dev
git push -u origin dev
# one worktree per agent, e.g.:
git worktree add ../catan-eval   -b eval/T0.1-test-harness dev
git worktree add ../catan-engine -b engine/T0.4-road-traversal dev
git worktree add ../catan-search -b search/T0.3-freeze-legacy dev
```

Tracking: either the 🚧/✅ markers in TASKS.md, or (recommended) create one GitHub issue per
task with labels `lane:<lane>`, `phase:<n>` and `contract` where relevant, then assign
issues to agents.

## Agent briefs (copy-paste)

Give each agent its brief plus the task ID it should do next.

**eval agent**
> You are the **eval** lane agent for AlphaHex. Read AGENTS.md, PLAN.md (sections 2, 8),
> TASKS.md and docs/WORKSTREAMS.md. You own test infrastructure, CI, the agent registry, the
> shared game runner and the arena. Only edit files your lane owns per AGENTS.md. Work in your
> own worktree on branch `eval/<task-id>-<slug>` and open PRs against `dev`, never `main`.
> Current task: **T0.1**. Then continue with your lane's tasks in wave order once their
> dependencies are merged.

**engine agent**
> You are the **engine** lane agent for AlphaHex. Read AGENTS.md, PLAN.md (sections 3, 5.1, 6),
> TASKS.md and docs/WORKSTREAMS.md. You own `packages/catan_engine` rules, state, chance,
> replay and observation code. Land shared interfaces as contract PRs before implementations.
> Branch `engine/<task-id>-<slug>`, PRs against `dev`, never `main`.
> Current task: **T0.4** (then T0.5, T0.9).

**search agent**
> You are the **search** lane agent for AlphaHex. Read AGENTS.md, PLAN.md (sections 3.3, 5.1, 7),
> TASKS.md and docs/WORKSTREAMS.md. You own bot behavior in `packages/catan_bots/mcts_bot.py`
> and new search modules. Every behavior change needs fixed-seed before/after evidence, and
> arena evidence once T1.6 exists. Branch `search/<task-id>-<slug>`, PRs against `dev`, never `main`.
> Current task: **T0.3** (then T0.6).

**web agent**
> You are the **web** lane agent for AlphaHex. Read AGENTS.md, PLAN.md (section 7), TASKS.md
> and docs/WORKSTREAMS.md. You own `web/` and `packages/catan_api/`. Build against the
> published contracts (replay schema, observation schema, telemetry schema). Don't
> reimplement game rules in JS: render what the API returns. Everything is local-only.
> Deployment is out of scope. Branch `web/<task-id>-<slug>`, PRs against `dev`.
> Current task: **T1.7** (start once the T1.3 replay-schema contract is merged).

**ml agent**
> You are the **ml** lane agent for AlphaHex. Read AGENTS.md, PLAN.md (sections 4, 5),
> TASKS.md and docs/WORKSTREAMS.md. You own training data, checkpoints, models and the
> self-play loop. Use the shared runner (T1.5) and observation schema (T2.3). Don't fork
> game loops or features from state. The learner runs locally on a GTX 1660 Super. Branch
> `ml/<task-id>-<slug>`, PRs against `dev`.
> Current task: **T4.1** (start once the T2.3 observation-schema contract is merged).

## Integration checklist (per PR you review)

1. Lane ownership respected, or a linked `cross-lane` PR.
2. Acceptance criteria from TASKS.md quoted and met.
3. CI green. Rebased on current `dev`.
4. Behavior changes: before/after evidence attached.
5. Contract changes: version bumped, dependents notified (comment on their issues).
