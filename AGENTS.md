# Agent instructions

Rules for every coding agent (Claude, Codex, GPT or others) working in this repo. Read this
first, then [PLAN.md](PLAN.md) (why), [TASKS.md](TASKS.md) (what) and
[docs/WORKSTREAMS.md](docs/WORKSTREAMS.md) (who and when).

## Hard rules

1. **Never push to or merge into `main`.** Pushing to `main` triggers a Vercel production
   deploy (`.github/workflows/vercel-production.yml`). All work targets the integration branch
   **`dev`**. The repo owner promotes `dev` to `main`.
2. **One task per branch, one branch per worktree.** Branch name: `<lane>/<task-id>-<slug>`,
   e.g. `engine/T0.4-road-traversal`. Use a separate git worktree per agent so agents never
   share a working directory.
3. **Stay in your lane's files** (ownership table below). If you need a change in a file you
   don't own, make the smallest possible interface change in a separate PR tagged
   `cross-lane`, or ask the owner lane. Don't refactor other lanes' code.
4. **Contracts first.** If your task introduces or changes a shared interface (chance/RNG
   interface, replay schema, observation schema, agent protocol, telemetry schema,
   checkpoint schema), land the interface (types, docstring, version constant, one test) as
   its own small PR *before* the implementation, so dependent lanes can start.
5. **Tests ship with the change.** Put them in `tests/<lane>/`. `pytest` and
   `python -m catan_engine.validation` must pass. Rebase on `dev` before opening a PR.
6. **Version anything persisted.** Rules, observation, replay and checkpoint formats get a
   version constant. A change comes with a migration or an explicit rejection of old data.
7. **No silent strength changes.** If a change can alter how a bot plays, include a paired
   arena comparison vs the frozen `legacy` agent in the PR description once the arena exists
   (T1.6). Until then, include fixed-seed before/after decisions.
8. **Don't edit planning docs** (PLAN.md, ROADMAP.md, TASKS.md, WORKSTREAMS.md) except to mark
   your task's status in TASKS.md (🚧 in progress, ✅ done, prefixed to the task ID). Propose plan changes in the PR description.
9. **Don't commit generated data:** `data/`, checkpoints, replays, logs, `node_modules`.

## File ownership

| Lane | Owns | Notes |
| --- | --- | --- |
| **engine** | `packages/catan_engine/{rules,state,board,scoring,robber,dice,dev_cards,resources,actions,observation,replay}.py` | Rules, transitions, chance interface, replay format, observation schema, engine performance |
| **search** | `packages/catan_bots/{mcts_bot,base}.py`, new `packages/catan_bots/search/`, `packages/catan_bots/legacy/` | Agents, candidate generation, heuristic, determinization, search, deadlines, telemetry production |
| **eval** | `packages/catan_engine/{simulator,validation}.py`, new `packages/catan_eval/`, `tests/conftest.py`, `pyproject.toml`, `.github/workflows/ci.yml` | Test harness and CI, agent registry, shared runner, arena, reports |
| **web** | `web/`, `packages/catan_api/` | Replay viewer, watch mode, UI parity, local play. API endpoints wrap other lanes' interfaces |
| **ml** | `packages/catan_bots/{value_network,train_mcts_nn,train_mcts}.py`, new `packages/catan_ml/` | Data schema, checkpoints, models, training loop |

Shared, edit with care: `tests/` (only your lane's subfolder), `README.md` and `docs/`
(only the sections about your lane's code).

## Definition of done (every PR)

- [ ] Task acceptance criteria from TASKS.md met and quoted in the PR description
- [ ] Tests added. `pytest` + `catan_engine.validation` green
- [ ] Only owned files touched (or a `cross-lane` PR is linked)
- [ ] Persisted formats versioned
- [ ] Strength impact shown (arena or fixed-seed decisions) if behavior changed
- [ ] TASKS.md status marked ✅
