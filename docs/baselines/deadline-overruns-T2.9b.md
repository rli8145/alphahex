# T2.9b: `mcts` deadline overruns

## Result

**At 1.5 s, `mcts` no longer overruns.** On the paired `dev2` panels the
default, `widen=1` and `chance=1` variants went from 6 overruns to 0 over
14,604 `mcts` decisions. The maximum fell from 1,561 ms to 1,441 ms. At
0.1 s, overruns fell from 24 to 5 (0.6% to 0.13% of decisions) and the
maximum from 210 ms to 104 ms. p95 is unchanged at about 1,404 ms and
92 ms, because the soft deadline still sits 100 ms (1.5 s) or 10 ms (0.1 s)
before the hard deadline.

Fixed-work play is unchanged. The fixed-seed decision goldens pass
byte-identical, the RNG streams are untouched and the bot stays
observation-only. Agent identities and digests are unchanged, so there is
no registry bump.

## Root cause

**Full garbage collections inside the search.** The deadline is checked
between Python steps. A cyclic-GC pass is one uninterruptible step, and a
full (gen-2) pass walks every GC-tracked object in the process. After the
arena imports torch, that is about 165k objects, or 50–100 ms on an idle
machine and up to 250 ms under load. That length matches the 100–250 ms
overshoots past the soft deadline in T3.5.

Two sources fed those collections with cyclic garbage. About 11k cyclic
objects came out of each 0.5 s decision:

1. **`catan_engine.scoring._recompute_longest_road`** used a self-recursive
   nested function. A closure that refers to itself is a reference cycle,
   so every call left its graph dict, sets and closure for the collector.
   The search calls it thousands of times per decision. This was about 7.5k
   of the 11k objects.
2. **`_Node.parent`** strong back-pointers made every search tree a cycle,
   so each decision's tree and its `GameState` copies could only be freed
   by a full collection.

Profiling ruled out the other candidates:

| Candidate | Evidence (1.5 s, 861 timed decisions, old code) |
| --- | --- |
| Work before the first deadline check | None observed |
| Final choice and `best_so_far` | p99 1.3 ms, max 6.3 ms |
| `_publish` and `search_shape()` | p99 0.4 ms, max 4.0 ms |
| Adapter snapshot and deepcopy, return to runner | p99 1.7 ms, max 8.3 ms |
| Soft-deadline margin | Adequate once no GC pause lands after it |
| **GC inside the decision** | **p95 119 ms, max 223 ms; a gen-2 pass in 155 of 861 decisions** |

In the first 0.1 s profile (6 games), in every overrun with a lateness above 20 ms, the longest gap
between deadline checks contained a gen-2 collection. The remaining
lateness at 0.1 s comes from 20–45 ms gaps between checks with no GC in
them. These are ordinary search steps stretched by CPU contention.

## Fix

- **Engine (`cross-lane(engine)` commit).** The trail search in
  `_recompute_longest_road` is now a module-level function. This is a pure
  refactor, and the oracle and award tests pass.
  `tests/engine/test_longest_road_garbage.py` asserts that no cycles remain.
- **Search.**
  - `_Node` keeps a weak parent reference, and `node.parent` still reads
    it. Trees are freed by refcounting.
  - A timed decision that has a choice pauses automatic collection for the
    search.
  - On return, one young-generation collection runs. An explicit `gc.collect(0)`
    never escalates, and it resets the young count so the next automatic
    collection falls past the call.
  - Nested pauses from concurrent API threads resume once. A caller that
    disabled GC keeps it disabled.
  - The previous decision's tree is released before the search, inside the
    budget.
  - Fixed-work mode does not touch the collector.

The young collection costs about 1 ms (p95 3 ms, max 37 ms) after a 1.5 s
search. It falls inside the 100 ms margin. Full collections still run, but
now outside `mcts`'s timed window: in the runner, in the opponent's turn,
or before the pause. The opponent's latency did not move. `greedy`'s p95
was 16.5 ms before and 16.9 ms after at 1.5 s.

`tests/search/test_deadline_gc.py` uses controlled clocks. It checks that
no collection runs inside a timed search in MAIN, a large MAIN position,
MOVE_ROBBER and SETUP_SETTLEMENT. With every collection escalating and a
fake clock charging 0.2 s per older-generation pass, the decision still
reports zero overshoot; the pre-fix code reported 0.103 s. Other tests
check:

- the young count is reset on return;
- GC resumes after an exception;
- a caller that disabled GC keeps it disabled;
- overlapping decisions resume once;
- no cyclic garbage is left for any phase × {default, `widen=1`, `chance=1`};
- weak parents stay readable;
- the previous tree is released before the next search.

On the pre-fix code, 21 of these 25 tests fail.

## Measurements

Both arms ran **at the same time on the same seeds**, each with 3 arena
workers (6 in total). Before is `dev` 113214a and after is this branch.
Timing comparisons are relative to that concurrent baseline. The T4.7 agent
was running self-play and training on the same 12-core machine throughout,
so absolute times carry extra load noise. Both arms see the same load.

Every run used `--target-vp 15 --max-turns 300 --max-actions 60000`. All
games finished, with no errors or caps. An overrun is a decision at or
after the deadline. Every overrun triggered the runner's fallback.

### Latency (the `mcts` seat)

| Panel | Seeds | Arm | Decisions | p95 ms | Max ms | Overruns = fallbacks |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `mcts` vs `greedy`, 1.5 s | 25478–25507 | before | 9,193 | 1,401.4 | 1,561.2 | 2 (MAIN 2) |
| | | after | 9,601 | 1,403.6 | 1,440.9 | **0** |
| `mcts:widen=1` vs `greedy`, 1.5 s | 25508–25515 | before | 2,803 | 1,402.6 | 1,500.4 | 1 (MAIN 1) |
| | | after | 2,815 | 1,405.6 | 1,427.4 | **0** |
| `mcts:chance=1` vs `greedy`, 1.5 s | 25516–25523 | before | 2,362 | 1,402.1 | 1,550.2 | 3 (MAIN 2, MOVE_ROBBER 1) |
| | | after | 2,188 | 1,404.9 | 1,426.9 | **0** |
| `mcts` vs `greedy`, 0.1 s | 25524–25537 | before | 3,950 | 92.0 | 209.9 | 24 (MAIN 17, MOVE_ROBBER 4, SETUP_SETTLEMENT 3) |
| | | after | 3,874 | 92.3 | 104.3 | **5** (MAIN 3, MOVE_ROBBER 1, SETUP_SETTLEMENT 1) |

By phase, for the default `mcts` at 1.5 s. Cells give p95 / max in ms.

| Phase | Before | After |
| --- | ---: | ---: |
| MAIN | 1,402.1 / 1,561.2 | 1,404.5 / 1,440.9 |
| MOVE_ROBBER | 1,405.4 / 1,436.5 | 1,405.7 / 1,423.0 |
| SETUP_SETTLEMENT | 1,404.5 / 1,459.2 | 1,407.0 / 1,417.4 |
| SETUP_ROAD | 1,402.7 / 1,461.5 | 1,411.3 / 1,422.0 |
| DISCARD | 10.0 / 18.6 | 7.2 / 16.6 |
| ROLL | 0.1 / 13.3 | 1.4 / 22.7 |
| STEAL | 0.1 / 1.0 | 1.1 / 6.4 |

Forced and near-forced phases (ROLL, STEAL) now pay for the young
collection: about 1 ms at p95. Single-action decisions skip the pause.

### Strength (paired score of the `mcts` seat vs `greedy`)

Only timed play changed. Fixed-work decisions are identical.

| Panel | Before | After |
| --- | --- | --- |
| `mcts`, 1.5 s, 30 pairs | 40.0% (24–0–36), CI 30.0%–50.0% | 45.0% (27–0–33), CI 33.3%–55.0% |
| `mcts:widen=1`, 1.5 s, 8 pairs | 37.5% (6–0–10) | 43.8% (7–0–9) |
| `mcts:chance=1`, 1.5 s, 8 pairs | 50.0% (8–0–8) | 37.5% (6–0–10) |
| `mcts`, 0.1 s, 14 pairs | 42.9% (12–0–16), CI 25.0%–60.7% | 28.6% (8–0–20), CI 14.3%–42.9% |

Pooled over the three 1.5 s panels, the score went from 41.3% to 43.5%. No
difference is significant. The 0.1 s drop is inside both intervals.

The fix changes no search logic. It removes fallback substitutions, and
gives the search the same or slightly more time, so a real strength loss
is not expected. Timed games are not reproducible: the two arms diverge
after the first decision with different iteration counts. The 14 pairs
used the end of this task's seed block. A larger 0.1 s panel would need a
new allocation.

### Opponent

`greedy` has no internal deadline checks. Its overruns come from its own
cost, not from GC moved into its turn.

- At 1.5 s it overran 0 times before and 2 times after. Both after-arm
  overruns were consecutive decisions in game 25488 (seat 0, plies
  226–227), with 384 legal actions.
- Replayed in isolation after an explicit `gc.collect()`, `greedy` takes
  1,104 ms on that position with the new code and 1,075 ms with the old.
  The before-arm game took a different path and never reached it.
- At 0.1 s, `greedy` overran 8 times before and 7 after.

T3.5 had already recorded a 1,053 ms `greedy` maximum. A `greedy` deadline
path is a separate follow-up for the eval lane.

## Profiling

`mcts` vs `greedy` used profile-only seeds 900001–900026 (outside every
suite), with an in-process tracer. The tracer records GC callbacks, the
longest gap between deadline checks and its stack, and timestamps for the
deadline raise, publish and return. Before and after ran concurrently.

| Run | Arm | Timed decisions | Overruns | In-window gen-2 | Max gap between checks |
| --- | --- | ---: | ---: | ---: | ---: |
| 0.1 s, 12 games | before | 697 | 10 | 11 decisions, up to 129 ms | 141 ms |
| | after | 759 | 1 | 0 | 23 ms |
| 1.5 s, 12 games | before | 861 | 2 | 155 decisions, up to 215 ms | 218 ms |
| | after | 902 | 0 | 0 | 44 ms |

## Reproduction

The tracer and pairing scripts are not committed.
`base` is a detached worktree at 113214a.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
# Run once per arm, concurrently: code=<113214a worktree> arm=before, and code=<this branch> arm=after.
while read -r name spec start pairs deadline; do
  PYTHONPATH="$code/packages" python -m catan_eval.arena --agent-a "$spec" --agent-b greedy \
    --suite dev2 --seed-start "$start" --pairs "$pairs" --workers 3 --deadline-s "$deadline" \
    --target-vp 15 --max-turns 300 --max-actions 60000 \
    --output-dir "data/eval/T2.9b/$arm/$name" > /dev/null || exit 1
done <<'RUNS'
mcts-greedy-1.5 mcts 25478 30 1.5
widen-greedy-1.5 mcts:widen=1 25508 8 1.5
chance-greedy-1.5 mcts:chance=1 25516 8 1.5
mcts-greedy-0.1 mcts 25524 14 0.1
RUNS
```

The first 1.5 s attempt was killed partway when the machine shut down
overnight, at 38 and 32 of 60 games. It was discarded, and both arms were
rerun from scratch on the same seeds. The partial results agreed: 3
overruns before and 0 after.
