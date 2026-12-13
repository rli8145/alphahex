# T2.9b: `mcts` deadline overruns

## Result

The final design removes the two sources of cyclic garbage that fed the long garbage
collections inside timed searches. The bot no longer touches the collector.

Measured on the final code, paired against `dev` 113214a, with both arms run
concurrently:

| Panel (final code) | Decisions | Overruns | Max ms | Paired score change | 95% CI |
| --- | ---: | --- | --- | ---: | --- |
| `mcts` vs `greedy`, 1.5 s, 40 pairs | 12,604 | 3 → **0** | 1,552 → 1,498 | −5.0 pp | −13.8 to +5.0 |
| `mcts` vs frozen `legacy`, 1.5 s, 30 pairs | 11,048 | 8 → **1** | 1,543 → 1,523 | −10.0 pp | −21.7 to +1.7 |
| `mcts` vs `greedy`, 0.1 s, 30 pairs | 9,408 | 56 → **15** (0.58% → 0.16%) | 177 → 167 | +10.0 pp | −3.3 to +23.3 |

The decision count is from the after arm. At 1.5 s, overruns went from 11 to 1 over
23,652 decisions. p95 is unchanged, at 1,401 ms and 91 ms.

**The strength intervals allow a loss, and at 1.5 s the data lean toward one.** Both
final-code 1.5 s panels are negative. Pooled over their 70 pairs, the difference is
−7.1 pp, with an interval of −14.3 to 0.0. No single panel's interval excludes zero.

No mechanism for a loss has been found:
- Given the same work, the search is unchanged. With fixed work, the old and final
  code choose identical actions on 60 of 60 positions from these boards at 150
  iterations, and the decision goldens are byte-identical.
- In timed play, the final code reaches 2–5% more iterations per decision.

What remains is timing. Timed games diverge after the first decision, so these panels
compare different games on the same boards. A panel several times larger would be
needed to tell a few points of loss from noise.

Fixed-work play is unchanged:
- The fixed-seed decision goldens pass byte-identical.
- The RNG streams are untouched, and the bot stays observation-only.
- Agent identities and configs are unchanged, so there is no registry bump.

**Residual risk.** Full collections still happen inside timed decisions. They now
have nothing to free and run less often, but each still walks the whole process heap
([Final-code GC benchmark](#final-code-gc-benchmark)). On this machine they took
70–145 ms. The 100 ms soft margin at 1.5 s absorbs most of them, but not one that
lands late in a search and runs past the margin. They remain the main overrun
risk:
- **At 0.1 s.** The margin is 10 ms.
- **In a host with a larger heap.** The cost of a full collection scales with live
  objects, so a server holding millions of objects can take far longer than 100 ms
  per collection.
- **Under heavier load.**

The follow-up for the host lanes is at the end of this report.

## Root cause

**Full garbage collections ran inside the search.** The deadline is checked between
Python steps. A cyclic-GC pass is one uninterruptible step, and a full (gen-2) pass
walks every GC-tracked object in the process. In the arena, with torch imported, that
is about 165–210k objects. On this machine one full pass took 50–100 ms with no
garbage to free, and up to 250 ms when it also freed the search's garbage. That
matches the 100–250 ms overshoots past the soft deadline in T3.5.

The search created large amounts of cyclic garbage. On game positions, the old code
left a mean of 6,179 cyclic objects per 0.1 s decision (max 28,678) and 72,750 per
1.5 s decision (max 173,187). That garbage made full collections both more frequent
and slower. It came from two sources:

1. **`catan_engine.scoring._recompute_longest_road`** used a self-recursive nested
   function. A closure that refers to itself is a reference cycle, so each call left
   its graph dict, sets and closure for the collector. The search calls it thousands
   of times per decision.
2. **`_Node.parent`** strong back-pointers made every search tree a cycle, so a
   decision's tree and its `GameState` copies could only be freed by the collector.

Profiling ruled out the other candidates:

| Candidate | Evidence (1.5 s, 861 timed decisions, old code) |
| --- | --- |
| Work before the first deadline check | None observed |
| Final choice and `best_so_far` | p99 1.3 ms, max 6.3 ms |
| `_publish` and `search_shape()` | p99 0.4 ms, max 4.0 ms |
| Adapter snapshot, deepcopy and return to runner | p99 1.7 ms, max 8.3 ms |
| **GC inside the decision** | **p95 119 ms, max 223 ms; a gen-2 pass in 155 of 861 decisions** |

## Final design

### Engine (`cross-lane(engine)` commit)

The trail search in `_recompute_longest_road` is now a module-level function. This
is a pure refactor, and the oracle and award tests pass.

### Search

- **Weak tree parents.** `_Node` keeps a weak parent reference, and `node.parent`
  still reads it. Refcounting frees a dropped tree immediately.
- **Timed tree release.** The previous decision's tree is released after the
  decision's clock starts. Its cost therefore counts against `time_budget_s` and
  appears in the elapsed telemetry, and it happens before the search, not after the
  deadline.
- **Telemetry covers concurrent releases.** `_publish` stores the debug views
  (`last_search_root`, `last_root_evaluations`) before reading its end clock.
  Another call on the same bot may have stored a tree in the meantime, and freeing
  it is then also inside this call's elapsed time and overshoot.
- **Weak-parent lifetime.** A node holds its parent only weakly, so the root must
  outlive every use of `parent` (documented on `_Node`). The search keeps its root
  for the whole decision. A caller that keeps only a detached subtree sees
  `parent` return None once the root is freed.

### Why the GC pause was removed

Two earlier revisions also paused automatic collection during timed searches. The
first was c618381. The second, 945b8b8, collected the young generation on resume,
plus a budgeted pre-search older-generation pass.

Review found that this process-global state could not be made safe for a library
bot sharing a process with API threads, torch and other agents:
- Overlapping API workers could starve collection indefinitely.
- A pre-search collection could consume the whole budget.
- One worker's resume collection could land inside another worker's search.
- An interrupt at the wrong point could leave collection disabled.
- The generation policy depended on the CPython version.

The orchestrator dropped the design. The bot now contains no `gc` calls.

### Tests

**`tests/engine/test_longest_road_garbage.py`.** A Longest Road recomputation creates
no reference cycles.

**`tests/search/test_search_garbage.py`.** Timed decisions run on a stepping fake
clock (1 ms per read), so a scheduling stall cannot cut a search short. With the
collector off for the whole test:
- a timed decision and the release of its tree leave no cyclic garbage, for every
  phase (MAIN, a large MAIN position, MOVE_ROBBER, SETUP_SETTLEMENT) × {default,
  `widen=1`, `chance=1`};
- a fixed-work decision leaves none either;
- the tree is freed by refcounting alone;
- weak parents stay readable;
- the previous tree is released before the next search.

The release-timing tests use a forced move on a clock that only the release advances:
- elapsed time equals the release cost exactly;
- a release that takes longer than the budget is reported as overshoot;
- a tree stored by a concurrent publish is freed inside the call that replaces it.

On 113214a, 17 of these 18 tests fail; only the weak-parent readability check passes.
On f860902, the concurrent-publish test fails.

**`tests/search/test_gc_benchmark.py`.** A smoke test for the benchmark script.

## Measurements

Before is `dev` 113214a. Both arms ran **at the same time on the same seeds**, with 3
arena workers each (6 in total), so timings are relative to that concurrent baseline.

The T4.7 agent was running self-play and training on the same 12-core machine for most
of this work. The load varied between runs, so absolute times are noisy, but both arms
of a run saw the same load.

Every arena run used `--target-vp 15 --max-turns 300 --max-actions 60000`. All games
finished, with no errors or caps. An overrun is a decision at or after the deadline,
and every overrun triggered the runner's fallback.

### Revisions

| Revision | What it ran | Pre-rebase SHA | Rebased SHA |
| --- | --- | --- | --- |
| r1 | Cycle fixes + GC pause with a young collection on resume | c618381 | 702bdfa |
| r2 | r1 + starvation guard, lock and interrupt fixes | 945b8b8 | 4da7438 |
| **final** | **Cycle fixes only, no GC calls** | **d6a269b** | **a0dd595** |
| **final + telemetry** | **final + publish-before-clock and tests (review 3)** | — | **77bd66e** |

The `greedy` panels and the first benchmark ran on d6a269b. The rebase onto `dev`
3ea07fd adds T4.7's opt-in `leaf_value` hook, which is off by default, so registered
`mcts` play is the same.

The `legacy` panel and the committed-script benchmark ran on 77bd66e. That revision
changes only when the debug views are stored relative to the end clock, which affects
telemetry, not play.

### Final-code arena panels

These panels give the headline.

| Panel | Seeds | Revision | Arm | Decisions | p95 ms | Max ms | Overruns = fallbacks |
| --- | --- | --- | --- | ---: | ---: | ---: | --- |
| `mcts` vs `greedy`, 1.5 s | 27130–27169 | d6a269b | before | 12,542 | 1,400.9 | 1,552.2 | 3 (MAIN 2, MOVE_ROBBER 1) |
| | | | final | 12,604 | 1,400.8 | 1,497.7 | **0** |
| `mcts` vs frozen `legacy`, 1.5 s | 27200–27229 | 77bd66e | before | 11,039 | 1,400.9 | 1,543.5 | 8 (MAIN 8) |
| | | | final | 11,048 | 1,400.9 | 1,523.1 | **1** (MAIN 1) |
| `mcts` vs `greedy`, 0.1 s | 27170–27199 | d6a269b | before | 9,604 | 90.8 | 177.1 | 56 (MAIN 37, MOVE_ROBBER 15, SETUP_SETTLEMENT 3, SETUP_ROAD 1) |
| | | | final | 9,408 | 90.8 | 166.9 | **15** (MAIN 11, MOVE_ROBBER 4) |

The one final-code overrun at 1.5 s (1,523 ms, MAIN) is in the `legacy` panel. On
the benchmark evidence below, it is most likely a full collection landing late in the
search: one took 144 ms at 1.5 s there. The runner records no GC data, so this was
not traced.

By phase, p95 / max in ms:

| Phase | 1.5 s before | 1.5 s final | 0.1 s before | 0.1 s final |
| --- | ---: | ---: | ---: | ---: |
| MAIN | 1,401.0 / 1,552.2 | 1,400.9 / 1,497.7 | 90.8 / 177.1 | 90.9 / 166.9 |
| MOVE_ROBBER | 1,401.2 / 1,504.5 | 1,401.0 / 1,464.1 | 91.3 / 159.8 | 91.1 / 138.5 |
| SETUP_SETTLEMENT | 1,401.5 / 1,479.3 | 1,401.5 / 1,429.2 | 91.7 / 156.1 | 91.6 / 92.5 |
| SETUP_ROAD | 1,400.9 / 1,467.3 | 1,401.2 / 1,481.8 | 90.9 / 119.6 | 90.7 / 91.1 |
| DISCARD | 5.5 / 17.3 | 5.2 / 11.6 | 3.9 / 5.4 | 4.0 / 5.9 |
| ROLL | 0.1 / 2.0 | 1.6 / 6.9 | 0.1 / 2.2 | 0.3 / 2.3 |
| STEAL | 0.1 / 0.6 | 1.4 / 3.8 | 0.1 / 0.3 | 0.3 / 1.8 |

ROLL and STEAL p95 rose by about 1.5 ms at 1.5 s. That is the previous tree's release,
which now runs inside the next decision's clock. Those decisions are near-forced, and
the cost is far below the budget.

Paired score of the `mcts` seat. The difference is after minus before per seed pair,
using the arena's paired bootstrap (seed 0):

| Panel | Pairs | Before | Final | Final − before | 95% CI | Pairs better / worse / tied |
| --- | ---: | --- | --- | ---: | --- | --- |
| vs `greedy`, 1.5 s | 40 | 46.3% (37–0–43) | 41.3% (33–0–47) | −5.0 pp | −13.8 to +5.0 | 5 / 9 / 26 |
| vs frozen `legacy`, 1.5 s (rule 7) | 30 | 70.0% (42–0–18) | 60.0% (36–0–24) | −10.0 pp | −21.7 to +1.7 | 5 / 11 / 14 |
| Both 1.5 s panels pooled | 70 | | | −7.1 pp | −14.3 to 0.0 | 10 / 20 / 40 |
| vs `greedy`, 0.1 s | 30 | 33.3% (20–0–40) | 43.3% (26–0–34) | +10.0 pp | −3.3 to +23.3 | 10 / 5 / 15 |

Every interval includes zero and allows a loss. At 1.5 s the point estimates are
negative, and the pooled interval reaches zero only at its upper end; see
[Result](#result) for what was checked.

The frozen `legacy` adapter has no in-search deadline. It overran on 55 and 53 of its
own moves, with maxima of 8.7 s and 12.0 s, and the runner replaced each of those
moves equally in both arms.

### Final-code GC benchmark

The benchmark is `packages/catan_bots/search/gc_benchmark.py`, committed; the
commands are under [Reproduction](#reproduction).

The positions came from the before arm's 0.1 s and 1.5 s replays (panels 25524–25537
and 25478–25507). They are every `mcts`-seat decision with a real choice outside
ROLL, STEAL and DISCARD, sampled at a fixed stride. Each was decided once by 113214a
and once by the final code (77bd66e), through the arena adapter, in two concurrent
processes, with the collector running normally. The process held about 200k tracked
objects.

A second pass repeated the first positions with the collector off. It released the
tree and counted what `gc.collect()` found: the cyclic objects that the decision left
behind.

| | 0.1 s before | 0.1 s final | 1.5 s before | 1.5 s final |
| --- | ---: | ---: | ---: | ---: |
| Positions | 400 | 400 | 150 | 150 |
| Mean iterations | 13.51 | 13.99 | 211.2 | 221.6 |
| p95 / max ms | 91.3 / 270.9 | 91.1 / 154.3 | 1,401.1 / 1,453.0 | 1,401.0 / 1,479.8 |
| Overruns | 8 | 3 | 0 | 0 |
| **Cyclic objects left per decision** (100 / 30 positions) | mean 6,140, max 26,630 | **0** | mean 71,858, max 164,113 | **0** |
| Objects freed by the collector per decision | 4,917 | 0 | 64,122 | 0 |
| Collections per decision, gen 0 / 1 / 2 | 5.43 / 0.50 / 0.025 | 2.22 / 0.20 / 0.007 | 67.97 / 6.18 / 0.193 | 30.63 / 2.78 / 0.153 |
| **Decisions with a full collection inside** | 10 (2.5%) | **3 (0.75%)** | 29 (19%) | **23 (15%)** |
| Full collection, median / max ms | 88.4 / 223.1 | 78.2 / 78.4 | 108.0 / 157.0 | 81.1 / 143.7 |

In this run, the before arm's first cycle sample also counted the previous timed
decision's tree, so its cyclic mean is slightly high. On 113214a, an identical
33-iteration decision left 12,657 cyclic objects as the first sample and 10,990 after.
The script now clears that tree first, which doesn't change the final code's zero.

An earlier uncommitted run of the same procedure on d6a269b agreed. It found 0 cyclic
objects, 3 and 23 decisions with a full collection, and 6 → 1 overruns at 0.1 s.

**The cycle sources are gone.** The final code leaves no cyclic objects, and the
collector frees nothing during a decision.

**The full collections that remain are not cycles.** They are CPython's normal
promotion schedule: live tree objects survive young collections, and once enough
reach the old generation, a full pass runs. These passes are cheaper (median 78–81 ms,
against 88–108 ms before) and less frequent per decision.

They can still exceed the 100 ms margin: one took 144 ms at 1.5 s. It landed early
enough that the decision did not overrun, but one landing late would.

In the 0.1 s benchmark, all 8 overruns before contained a full collection. After,
2 of the 3 did, and the third (104 ms) had none, so CPU contention is the likely
cause there.

**The cause of the remaining arena overruns was not traced.** The arena runner
records no per-decision GC data. On the benchmark evidence, the likely cause is a
full collection that lands late in the search, compounded by CPU contention.

### Earlier panels (r1 and r2, superseded)

These panels ran on the GC-pause revisions, which are not the final code. They are
kept for the record and are not part of the headline. Each before arm is 113214a.

| Panel | Seeds | Revision | Overruns before → after | Max ms before → after | Score change | 95% CI |
| --- | --- | --- | --- | --- | ---: | --- |
| `mcts` vs `greedy`, 1.5 s, 30 pairs | 25478–25507 | r1 | 2 → 0 | 1,561 → 1,441 | +5.0 pp | −5.0 to +15.0 |
| `mcts:widen=1` vs `greedy`, 1.5 s, 8 pairs | 25508–25515 | r1 | 1 → 0 | 1,500 → 1,427 | +6.2 pp | 0.0 to +18.8 |
| `mcts:chance=1` vs `greedy`, 1.5 s, 8 pairs | 25516–25523 | r1 | 3 → 0 | 1,550 → 1,427 | −12.5 pp | −31.2 to 0.0 |
| `mcts` vs `greedy`, 0.1 s, 14 pairs | 25524–25537 | r1 | 24 → 5 | 210 → 104 | −14.3 pp | −28.6 to −3.6 |
| `mcts` vs `greedy`, 0.1 s, 100 pairs | 27000–27099 | r2 | 212 → 39 | 351 → 137 | +5.0 pp | −1.5 to +12.0 |
| `mcts` vs frozen `legacy`, 1.5 s, 30 pairs | 27100–27129 | r2 | 19 → 0 | 1,655 → 1,484 | +8.3 pp | −3.3 to +20.0 |

**The r1 14-pair 0.1 s panel showed a loss whose interval excludes zero.** On the
same positions r2 ran 3.5% more iterations than 113214a, and a 100-pair r2 panel on
fresh seeds did not reproduce the loss.

The frozen `legacy` adapter has no in-search deadline. It overran on about 1% of its
own moves in both arms (116 and 98), which applies equally to both.

The final-code `legacy` panel (27200–27229) is in the [strength table](#final-code-arena-panels).

### Opponent

`greedy` has no internal deadline checks, and its overruns come from its own cost.
It overran 0 → 0 times on the final 1.5 s panel and 14 → 7 on the final 0.1 s panel.

On r1, one position from game 25488, with 384 legal actions, took `greedy` 1.1 s in
isolation on both the old and the new code. T3.5 had already recorded a 1,053 ms
`greedy` maximum. A `greedy` deadline path is a separate follow-up for the eval lane.

## Profiling (old code vs r1)

The profile ran `mcts` vs `greedy` on profile-only seeds 900001–900026, which are
outside every suite, with an in-process tracer. The tracer records GC callbacks, the
longest gap between deadline checks and its stack, and the deadline raise, publish
and return timestamps. This profiling located the root cause.

| Run | Arm | Timed decisions | Overruns | In-window gen-2 | Max gap between checks |
| --- | --- | ---: | ---: | ---: | ---: |
| 0.1 s, 12 games | 113214a | 697 | 10 | 11 decisions, up to 129 ms | 141 ms |
| | r1 | 759 | 1 | 0 | 23 ms |
| 1.5 s, 12 games | 113214a | 861 | 2 | 155 decisions, up to 215 ms | 218 ms |
| | r1 | 902 | 0 | 0 | 44 ms |

## Follow-up (not in this PR): host-side `gc.freeze()`

A full collection's cost is proportional to the live heap. In these processes, most
of that heap is objects that live as long as the process: torch, modules and
precomputed tables.

Hosts own the process and can call `gc.freeze()` once after startup, for example
after importing torch and building agents. That moves those objects to the permanent
generation, so later full collections walk only the dynamic heap. Candidates are the
arena runner and the self-play workers (eval lane) and the API server (web lane).

This would shrink the residual risk above without any library-level GC control. Each
host should measure it there; for example, the runner could record per-decision GC
pauses as telemetry.

## Reproduction

The arena commands are below. The GC benchmark is committed as
`packages/catan_bots/search/gc_benchmark.py`; the profiling tracer and the pairing
helper were one-off scratch scripts and are not committed.

`$before` is a detached worktree at 113214a and `$after` is this branch. Run each
block once per arm, with `code` and `arm` set as shown, and run both arms concurrently.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
# once with: code=$before arm=before   and once with: code=$after arm=after
while read -r name a b start pairs deadline; do
  PYTHONPATH="$code/packages" python -m catan_eval.arena --agent-a "$a" --agent-b "$b" \
    --suite dev2 --seed-start "$start" --pairs "$pairs" --workers 3 --deadline-s "$deadline" \
    --target-vp 15 --max-turns 300 --max-actions 60000 \
    --output-dir "data/eval/T2.9b/$arm/$name" > /dev/null || exit 1
done <<'RUNS'
final-mcts-greedy-1.5 mcts greedy 27130 40 1.5
final-mcts-greedy-0.1 mcts greedy 27170 30 0.1
final-mcts-legacy-1.5 mcts legacy 27200 30 1.5
RUNS
```

The GC benchmark replays the before arm's games from the first r1 panels. Generate
those replays with the same loop, before arm only (`code=$before arm=before`), on:

```
mcts-greedy-1.5 mcts greedy 25478 30 1.5
mcts-greedy-0.1 mcts greedy 25524 14 0.1
```

The script is standalone, so it can run against the 113214a checkout from this tree:

```bash
for budget in "0.1 400 100 mcts-greedy-0.1" "1.5 150 30 mcts-greedy-1.5"; do
  set -- $budget
  for arm in before after; do   # concurrently, one process per arm
    if [ "$arm" = before ]; then code=$before; else code=$after; fi
    PYTHONPATH="$code/packages" python packages/catan_bots/search/gc_benchmark.py run \
      "gc-$1-$arm.jsonl" --deadline-s "$1" --positions "$2" --cycle-sample "$3" \
      --replays "data/eval/T2.9b/before/$4/replays" &
  done
  wait
done
python packages/catan_bots/search/gc_benchmark.py compare gc-*.jsonl
```

The paired differences use the arena's own bootstrap. Each seed pair's score is the
mean of its two seat-swapped games, and the difference is after minus before on the
same seed, resampled 2,000 times with `random.Random(0)` and percentile bounds, as
in `catan_eval.arena._paired_analysis`.

The earlier panels used the same command with the seeds in their table, run on r1 or
r2. The first r1 1.5 s attempt was killed partway when the machine shut down
overnight, at 38 and 32 of 60 games. It was discarded, and both arms were rerun from
scratch on the same seeds.
