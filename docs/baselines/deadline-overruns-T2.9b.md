# T2.9b: `mcts` deadline overruns

## Result

**At 1.5 s the fixed `mcts` no longer overruns.** Across four paired 1.5 s panels
(the default, `widen=1` and `chance=1` against `greedy`, and the default against
frozen `legacy`), overruns fell from 25 to 0 over 25,237 `mcts` decisions. The
maximum fell from 1,655 ms to 1,484 ms.

At 0.1 s the change degrades gracefully. On the 100-pair confirmation panel,
overruns fell from 212 to 39 (0.66% to 0.12% of decisions), and the maximum fell
from 351 ms to 137 ms.

p95 is unchanged, at about 1,404 ms and 92 ms. The soft deadline still sits
100 ms (1.5 s) or 10 ms (0.1 s) before the hard deadline.

**Strength did not drop.**

| Panel | After − before | 95% CI |
| --- | ---: | --- |
| 100-pair 0.1 s vs `greedy` | +5.0 pp | −1.5 to +12.0 |
| 30-pair 1.5 s vs frozen `legacy` | +8.3 pp | −3.3 to +20.0 |

The 0.1 s loss on the first 14-pair panel did not replicate. On the same
positions, the fixed bot runs 3.5% more iterations at 0.1 s and 2.5% more at 1.5 s
(see [Iterations](#iterations)).

Fixed-work play is unchanged:
- The fixed-seed decision goldens pass byte-identical.
- The RNG streams are untouched, and the bot stays observation-only.
- Agent identities and digests are unchanged, so there is no registry bump.

## Root cause

**Full garbage collections ran inside the search.** The search checks its
deadline between Python steps. A cyclic-GC pass is a single uninterruptible
step, and a full (gen-2) pass walks every GC-tracked object in the process. Once
the arena imports torch, that is about 165k objects. A full pass takes 50–100 ms
on an idle machine and up to 250 ms under load. That matches the 100–250 ms
overshoots past the soft deadline in T3.5.

Two sources fed those collections with cyclic garbage, about 11k cyclic objects
per 0.5 s decision:

1. **`catan_engine.scoring._recompute_longest_road`** used a self-recursive
   nested function. A closure that refers to itself is a reference cycle, so
   every call left its graph dict, sets and closure for the collector. The
   search calls it thousands of times per decision. This source was about 7.5k
   of the 11k objects.
2. **`_Node.parent`** strong back-pointers made every search tree a cycle, so a
   decision's tree and its `GameState` copies could only be freed by a full
   collection.

Profiling ruled out the other candidates:

| Candidate | Evidence (1.5 s, 861 timed decisions, old code) |
| --- | --- |
| Work before the first deadline check | None observed |
| Final choice and `best_so_far` | p99 1.3 ms, max 6.3 ms |
| `_publish` and `search_shape()` | p99 0.4 ms, max 4.0 ms |
| Adapter snapshot, deepcopy and return to the runner | p99 1.7 ms, max 8.3 ms |
| Soft-deadline margin | Adequate once no GC pause lands after it |
| **GC inside the decision** | **p95 119 ms, max 223 ms; a gen-2 pass in 155 of 861 decisions** |

In the first 0.1 s profile (6 games), every overrun more than 20 ms past the
soft deadline had a gen-2 collection in its longest gap between deadline checks.

The lateness that remains at 0.1 s comes from 20–45 ms gaps between checks with
no GC in them. These are ordinary search steps stretched by CPU contention.

## Fix

### Engine (`cross-lane(engine)` commit)

The trail search in `_recompute_longest_road` is now a module-level function.
This is a pure refactor, and the oracle and award tests pass.
`tests/engine/test_longest_road_garbage.py` asserts that no cycles remain.

### Search

**Trees.**
- `_Node` keeps a weak parent reference. `node.parent` still reads it.
- Refcounting now frees each tree.

**GC pause.**
- A timed decision that has a choice pauses automatic collection for its search.
- On return it collects only the young generation. This costs about 1 ms (p95
  3 ms) after a 1.5 s search. It never escalates, and it resets the young count,
  so the next automatic collection falls a full threshold of allocations later,
  between decisions.
- Full collections still run on CPython's own schedule, but outside `mcts`'s
  timed window.

**Starvation guard.** A host that allocates almost nothing between decisions
would never reach those automatic collections. To bound that case, a timed
decision runs one older-generation collection before its search, charged to its
own budget:
- the middle generation, when CPython's counts say it would be collected next;
- a full collection, once that is overdue by 10× its threshold.

Each runs before the deadline loop, so it shortens the search instead of
overshooting it. The exception is a decision whose whole budget is smaller than
a full collection, which can only happen in such a host.

In the same-position benchmark (one process, no opponent), 36 of 400 decisions
at 0.1 s and 13 of 150 at 1.5 s ran the middle-generation collection. None ran
a full one.

**Safety.**
- No collection runs under the pause lock, so a GC callback that starts a timed
  decision cannot deadlock.
- Re-enabling sits in a `finally`, so an interrupted collection (for example by
  KeyboardInterrupt) cannot leave collection disabled.
- Overlapping decisions (API threads) re-enable once.
- A caller that disabled GC keeps it disabled.

**Timing.** The previous decision's tree is released after the decision's clock
starts, so `time_budget_s` and the elapsed telemetry include its cost.

Fixed-work mode never touches the collector.

### Tests

`tests/search/test_deadline_gc.py` uses controlled clocks. These tests:

- check that no collection runs inside a timed search in MAIN, a large MAIN
  position, MOVE_ROBBER and SETUP_SETTLEMENT;
- charge 0.2 s per older-generation pass on a fake clock with every collection
  escalating, and still see zero overshoot (the original code overshoots);
- reclaim 1,000 old-generation cycles over many timed decisions, with nothing
  allocated in between;
- reclaim request cycles that outlive the decision they were made in (the review
  case);
- run a timed decision started from a GC callback during the resume collection,
  with no deadlock;
- re-enable GC after an interrupted resume collection and after an interrupted
  pre-search collection;
- count a slow tree release against the budget;
- cover the earlier cases: young-count reset, resume after an exception, a
  caller that disabled GC, overlapping decisions, no cyclic garbage for every
  phase × {default, `widen=1`, `chance=1`}, readable weak parents, and the tree
  released before the next search.

On the previous head (c618381), the six tests added for the review fail. The
deadlock test there hits the reproduced deadlock.

## Measurements

Before is `dev` 113214a. Both arms ran **at the same time on the same seeds**,
with 3 arena workers each (6 in total), so timings are relative to that
concurrent baseline.

The T4.7 agent was running self-play and training on the same 12-core machine
throughout. Absolute times carry that load, which varied between runs, but both
arms of a run saw the same load.

Every run used `--target-vp 15 --max-turns 300 --max-actions 60000`. All games
finished, with no errors or caps. An overrun is a decision at or after the
deadline, and every overrun triggered the runner's fallback.

**Two code versions were measured.**
- The first round (`dev2` 25478–25537) ran on c618381: pause plus young
  collection, with the tree released before the clock started.
- The review round (27000–27129) and the iteration benchmark ran on the final
  code, 945b8b8.

### Latency (the `mcts` seat)

| Panel | Seeds | After code | Arm | Decisions | p95 ms | Max ms | Overruns = fallbacks |
| --- | --- | --- | --- | ---: | ---: | ---: | --- |
| `mcts` vs `greedy`, 1.5 s | 25478–25507 | c618381 | before | 9,193 | 1,401.4 | 1,561.2 | 2 (MAIN 2) |
| | | | after | 9,601 | 1,403.6 | 1,440.9 | **0** |
| `mcts:widen=1` vs `greedy`, 1.5 s | 25508–25515 | c618381 | before | 2,803 | 1,402.6 | 1,500.4 | 1 (MAIN 1) |
| | | | after | 2,815 | 1,405.6 | 1,427.4 | **0** |
| `mcts:chance=1` vs `greedy`, 1.5 s | 25516–25523 | c618381 | before | 2,362 | 1,402.1 | 1,550.2 | 3 (MAIN 2, MOVE_ROBBER 1) |
| | | | after | 2,188 | 1,404.9 | 1,426.9 | **0** |
| `mcts` vs `legacy`, 1.5 s | 27100–27129 | 945b8b8 | before | 10,725 | 1,401.8 | 1,655.2 | 19 (MAIN 16, MOVE_ROBBER 2, SETUP_ROAD 1) |
| | | | after | 10,633 | 1,404.6 | 1,483.8 | **0** |
| `mcts` vs `greedy`, 0.1 s | 25524–25537 | c618381 | before | 3,950 | 92.0 | 209.9 | 24 (MAIN 17, MOVE_ROBBER 4, SETUP_SETTLEMENT 3) |
| | | | after | 3,874 | 92.3 | 104.3 | 5 (MAIN 3, MOVE_ROBBER 1, SETUP_SETTLEMENT 1) |
| `mcts` vs `greedy`, 0.1 s | 27000–27099 | 945b8b8 | before | 32,249 | 92.2 | 351.2 | 212 (MAIN 155, MOVE_ROBBER 33, SETUP_SETTLEMENT 13, SETUP_ROAD 10, DISCARD 1) |
| | | | after | 32,088 | 92.6 | 136.6 | 39 (MAIN 32, MOVE_ROBBER 4, SETUP_SETTLEMENT 2, SETUP_ROAD 1) |

By phase, p95 / max in ms:

| Phase | 1.5 s vs `greedy`, before | after (c618381) | 1.5 s vs `legacy`, before | after (945b8b8) | 0.1 s 100 pairs, before | after (945b8b8) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MAIN | 1,402.1 / 1,561.2 | 1,404.5 / 1,440.9 | 1,402.4 / 1,655.2 | 1,405.3 / 1,433.8 | 92.7 / 351.2 | 93.0 / 136.6 |
| MOVE_ROBBER | 1,405.4 / 1,436.5 | 1,405.7 / 1,423.0 | 1,402.7 / 1,554.3 | 1,406.3 / 1,483.8 | 94.1 / 327.1 | 93.7 / 124.2 |
| SETUP_SETTLEMENT | 1,404.5 / 1,459.2 | 1,407.0 / 1,417.4 | 1,403.8 / 1,471.1 | 1,412.7 / 1,442.8 | 96.1 / 262.6 | 95.3 / 106.4 |
| SETUP_ROAD | 1,402.7 / 1,461.5 | 1,411.3 / 1,422.0 | 1,402.3 / 1,502.2 | 1,411.5 / 1,422.1 | 93.7 / 282.9 | 93.7 / 101.0 |
| DISCARD | 10.0 / 18.6 | 7.2 / 16.6 | 9.1 / 13.9 | 8.7 / 13.6 | 9.2 / 245.0 | 7.8 / 91.2 |
| ROLL | 0.1 / 13.3 | 1.4 / 22.7 | 0.2 / 7.3 | 2.0 / 17.0 | 0.2 / 12.8 | 0.4 / 14.3 |
| STEAL | 0.1 / 1.0 | 1.1 / 6.4 | 0.2 / 4.2 | 2.4 / 9.6 | 0.4 / 4.3 | 0.6 / 6.3 |

Near-forced ROLL and STEAL decisions that still offer a choice now pay for the
young collection, about 1–2 ms at p95. Single-action decisions skip the pause.

### Iterations

Positions came from the before arm's 0.1 s and 1.5 s replays: every `mcts`-seat
decision with a real choice outside ROLL, STEAL and DISCARD, sampled at a fixed
stride. Each was decided once by the old (113214a) and the final (945b8b8) code,
through the arena adapter, in two concurrent processes.

| Budget | Positions | Mean iterations before | Mean after | Median before / after | After more / fewer / equal | Overruns before / after |
| --- | ---: | ---: | ---: | --- | --- | --- |
| 0.1 s | 400 | 10.49 | 10.86 (+3.5%; geometric ratio 1.050) | 9 / 9 | 155 / 123 / 122 | 10 / 0 |
| 1.5 s | 150 | 165.26 | 169.41 (+2.5%; geometric ratio 1.024) | 145.5 / 150 | 90 / 51 / 9 | 2 / 0 |

By phase at 0.1 s, mean iterations before → after:

| Phase | Positions | Before | After |
| --- | ---: | ---: | ---: |
| MAIN | 337 | 10.55 | 10.99 |
| MOVE_ROBBER | 36 | 10.14 | 10.31 |
| SETUP_ROAD | 7 | 15.71 | 15.00 |
| SETUP_SETTLEMENT | 20 | 8.30 | 8.20 |

Neither the weak-reference lookup nor the GC bookkeeping costs search time.
Removing in-search collections gives a little back. The search logic is
unchanged, as the fixed-work goldens show.

### Strength

Only timed play changed. Each cell is the `mcts` seat's paired score. The
difference is after minus before per seed pair, each pair being the mean of its
two seat-swapped games, with the arena's paired bootstrap (seed 0).

| Panel | Pairs | Before | After | After − before | 95% CI | Pairs better / worse / tied |
| --- | ---: | --- | --- | ---: | --- | --- |
| `mcts` vs `greedy`, 1.5 s | 30 | 40.0% (24–0–36) | 45.0% (27–0–33) | +5.0 pp | −5.0 to +15.0 | 6 / 3 / 21 |
| `mcts:widen=1` vs `greedy`, 1.5 s | 8 | 37.5% (6–0–10) | 43.8% (7–0–9) | +6.2 pp | 0.0 to +18.8 | 1 / 0 / 7 |
| `mcts:chance=1` vs `greedy`, 1.5 s | 8 | 50.0% (8–0–8) | 37.5% (6–0–10) | −12.5 pp | −31.2 to 0.0 | 0 / 2 / 6 |
| **`mcts` vs frozen `legacy`, 1.5 s** | 30 | 68.3% (41–0–19) | 76.7% (46–0–14) | **+8.3 pp** | −3.3 to +20.0 | 8 / 4 / 18 |
| `mcts` vs `greedy`, 0.1 s (first panel) | 14 | 42.9% (12–0–16) | 28.6% (8–0–20) | −14.3 pp | **−28.6 to −3.6** | 0 / 4 / 10 |
| **`mcts` vs `greedy`, 0.1 s (confirmation)** | 100 | 28.5% (57–0–143) | 33.5% (67–0–133) | **+5.0 pp** | −1.5 to +12.0 | 24 / 16 / 60 |

**The first 0.1 s panel showed a loss whose interval excludes zero.** Its
before arm, on the same 14 seeds, scored 42.9%, well above the 28.5% that the
same code scored on the 100-pair panel.

A 7× larger panel on fresh seeds, with the final code, shows no loss (+5.0 pp,
interval −1.5 to +12.0). The iteration benchmark finds no mechanism for one.
The 14-pair result is best read as small-sample noise, compounded by timed
play: the two arms' games diverge after the first decision.

The small `chance=1` panel's interval touches zero from below, and its 8 pairs
are too few to separate a 12.5 pp effect from noise. No 1.5 s panel shows a
loss whose interval excludes zero.

**`legacy` itself overruns.** The frozen `legacy` adapter has no in-search
deadline. It overran on about 1% of its moves in both arms: 116 before and 98
after, with maxima of 18.3 s and 14.8 s. The `legacy` panel therefore measures
`mcts` against "`legacy` with about 1% of its moves replaced by the first legal
action", as in the T2.10 pilot. That replacement applies equally to both arms.

### Opponent

**`greedy` has no internal deadline checks.** Its overruns come from its own
cost, not from GC moved into its turn.

At 1.5 s it overran 0 times before and 2 times after:
- Both after-arm overruns were consecutive decisions in game 25488 (seat 0,
  plies 226–227), with 384 legal actions.
- Replayed in isolation after an explicit `gc.collect()`, `greedy` takes
  1,104 ms on that position with the new code and 1,075 ms with the old.
- The before arm's game took a different path and never reached it.

At 0.1 s it overran 8 → 7 times on the first panel, and 106 → 85 on the
100-pair panel.

T3.5 had already recorded a 1,053 ms `greedy` maximum. A `greedy` deadline path
is a separate follow-up for the eval lane.

## Profiling

The profile ran `mcts` vs `greedy` on profile-only seeds 900001–900026, which are
outside every suite, with an in-process tracer. The tracer records GC callbacks,
the longest gap between deadline checks and its stack, and timestamps for the
deadline raise, publish and return. Before and after ran concurrently. These
runs predate the review round and used the first-round code.

| Run | Arm | Timed decisions | Overruns | In-window gen-2 | Max gap between checks |
| --- | --- | ---: | ---: | ---: | ---: |
| 0.1 s, 12 games | before | 697 | 10 | 11 decisions, up to 129 ms | 141 ms |
| | after | 759 | 1 | 0 | 23 ms |
| 1.5 s, 12 games | before | 861 | 2 | 155 decisions, up to 215 ms | 218 ms |
| | after | 902 | 0 | 0 | 44 ms |

## Reproduction

The tracer, iteration-benchmark and pairing scripts are not committed. `$code`
is a detached worktree at 113214a for `before`, and this branch for `after`. Run
both arms of each block concurrently.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
while read -r name a b start pairs deadline; do
  PYTHONPATH="$code/packages" python -m catan_eval.arena --agent-a "$a" --agent-b "$b" \
    --suite dev2 --seed-start "$start" --pairs "$pairs" --workers 3 --deadline-s "$deadline" \
    --target-vp 15 --max-turns 300 --max-actions 60000 \
    --output-dir "data/eval/T2.9b/$arm/$name" > /dev/null || exit 1
done <<'RUNS'
mcts-greedy-1.5 mcts greedy 25478 30 1.5
widen-greedy-1.5 mcts:widen=1 greedy 25508 8 1.5
chance-greedy-1.5 mcts:chance=1 greedy 25516 8 1.5
mcts-greedy-0.1 mcts greedy 25524 14 0.1
mcts-greedy-0.1-r2 mcts greedy 27000 100 0.1
mcts-legacy-1.5 mcts legacy 27100 30 1.5
RUNS
```

The first 1.5 s attempt was killed partway when the machine shut down overnight,
at 38 and 32 of 60 games. It was discarded, and both arms were rerun from
scratch on the same seeds. The partial results agreed: 3 overruns before and 0
after.
