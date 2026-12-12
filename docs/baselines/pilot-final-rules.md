# T2.10 pilot baseline under final rules

Games were recorded from clean commit `211b0415cf5d5d1f1b973666ab85ab55f426dafd`.
This run used rules v4 (19-card resource bank), observation v3, registry v5,
chance v2, replay v2, arena report v5, suite v3, and pilot summary v1. The
[pilot summary JSON](pilot-final-rules.summary.json) retains the pinned agent specs,
model digests, seeds, per-pair scores, and per-phase latency. It records fixed work as
`pass1` and the 1.5 s deadline panel as `pass2`. In this report "equal-time" and "timed"
mean an equal per-move *deadline*, not equal compute: see [Agents and time control](#agents-and-time-control).

## Headline results

The table gives A's paired score, its 95% percentile bootstrap interval over seed
pairs, and game-level wins, draws, and losses. Caps score as draws. The arena
resampled complete pairs 2,000 times. Ten pairs give coarse intervals, and a sweep
can produce a zero-width interval.

| A vs B | Pairs (fixed/timed) | Fixed work, A score (95% CI) | W–D–L | 1.5 s per move, A score (95% CI) | W–D–L |
| --- | ---: | ---: | ---: | ---: | ---: |
| `greedy` vs `random` | 10/10 | 100.0% (100.0%–100.0%) | 20–0–0 | 100.0% (100.0%–100.0%) | 20–0–0 |
| `heuristic@4` vs `greedy` | 10/10 | 40.0% (20.0%–60.0%) | 8–0–12 | 60.0% (40.0%–80.0%) | 12–0–8 |
| `heuristic@12` vs `greedy` | 10/10 | 50.0% (25.0%–75.0%) | 10–0–10 | 40.0% (15.0%–65.0%) | 8–0–12 |
| `heuristic@12` vs `heuristic@4` | 10/10 | 40.0% (20.0%–60.0%) | 8–0–12 | 40.0% (20.0%–60.0%) | 8–0–12 |
| `heuristic@4` vs `legacy` | 10/10 | 65.0% (45.0%–85.0%) | 13–0–7 | 50.0% (35.0%–65.0%) | 10–0–10 |
| `heuristic@12` vs `legacy` | 10/10 | 50.0% (30.0%–70.0%) | 10–0–10 | 80.0% (65.0%–95.0%) | 16–0–4 |
| `legacy` vs `greedy` | 10/10 | 30.0% (10.0%–50.0%) | 6–0–14 | 30.0% (10.0%–50.0%) | 6–0–14 |
| `legacy` vs `random` | 10/10 | 100.0% (100.0%–100.0%) | 20–0–0 | 100.0% (100.0%–100.0%) | 20–0–0 |
| `heuristic@4` vs `random` | 10/10 | 100.0% (100.0%–100.0%) | 20–0–0 | 100.0% (100.0%–100.0%) | 20–0–0 |
| `heuristic@12` vs `random` | 10/10 | 100.0% (100.0%–100.0%) | 20–0–0 | 100.0% (100.0%–100.0%) | 20–0–0 |
| `mcts` vs `greedy` | 10/10 | 40.0% (15.0%–70.0%) | 8–0–12 | 45.0% (30.0%–60.0%) | 9–0–11 |
| `lookahead1` vs `greedy` | 10/10 | 45.0% (35.0%–50.0%) | 9–0–11 | 45.0% (35.0%–50.0%) | 9–0–11 |
| `lookahead2` vs `greedy` | 10/10 | 50.0% (35.0%–65.0%) | 10–0–10 | 50.0% (35.0%–65.0%) | 10–0–10 |

| Mode | Games | Finished | Turn caps | Action caps | Errors | Telemetry omissions | Starting-seat wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed work | 260 | 260 | 0 | 0 | 0 | 0 | 146 |
| 1.5 s per move | 260 | 260 | 0 | 0 | 0 | 0 | 148 |

All 520 games have complete replays. The runner made 177 deadline fallbacks
across the timed panel and recorded zero late proven wins.

## Agents and time control

| Agent | Fixed-work profile | Information available |
| --- | --- | --- |
| `random` | Uniform over legal actions | Legal actions only |
| `greedy` | One-ply scoring in a sampled world | Acting-seat observation and legal actions |
| `heuristic@4` | Default 4 iterations, depth 6, branch limit 6 | Acting-seat observation and legal actions |
| `heuristic@12` | T1.8 settings of 12 iterations, depth 5, branch limit 8 | Acting-seat observation and legal actions |
| `legacy` | Frozen T0.3 search with 4 iterations, depth 6, branch limit 6 | Private GameState snapshot, including opponent dev cards and deck order |
| `mcts` | Default search, 4 iterations, depth 6, branch limit 6 | Acting-seat observation and legal actions |
| `lookahead1` | One-ply chance-aware lookahead | Acting-seat observation and legal actions |
| `lookahead2` | Two-ply chance-aware lookahead with branch limit 4 | Acting-seat observation and legal actions |

Observation v3 exposes both resource hands and the bank. The observation-based agents
sample hidden development cards from the unseen pool. In this checkout `mcts` ran
without a serving checkpoint and used the same search settings and weights as
`heuristic@4`. Its games against `greedy` use the extension's separate seeds.

The timed arena gave both seats the same **1.5 s per move** deadline. Current MCTS
searches until its soft deadline on non-shortcut moves, so `@4` and `@12` denote
the fixed-work profiles. Rollout depth and branch limit still differ. Lookahead
checks the deadline while evaluating its candidates. The frozen `legacy` and
`greedy` adapters have no in-search deadline. The referee waits for the call to
return and substitutes the first legal action after an overrun unless it verifies a
proven immediate win. A shared deadline sets the same return threshold for both
seats. Actual decision cost varies by agent: the MCTS profiles spend about 1.4 s
because they search until their soft deadline, which is the budget they choose to
spend rather than a measured need (their fixed-work p95 is 239–422 ms). `greedy` and
the lookahead agents finish in milliseconds and never reach the deadline, so the
lookahead rows are identical in both modes.

### Decision latency

The clock covers the agent call and legal-list copy after the referee builds the
observation and enumerates legal actions. The quantiles pool all decisions for
each agent and mode, including forced moves. Other arena and test processes shared
the desktop during part of the run. Overruns count calls at or beyond 1.5 s.
Runner fallbacks count overruns where the runner replaced the result.

| Mode | Agent | Decisions | p50 ms | p95 ms | Max ms | Deadline overruns | Runner fallbacks |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| fixed-work | `greedy` | 22,885 | 0.006 | 14.142 | 778.830 | — | — |
| fixed-work | `heuristic@4` | 13,612 | 0.054 | 245.796 | 3,088.110 | — | — |
| fixed-work | `heuristic@12` | 13,480 | 0.054 | 422.176 | 2,299.661 | — | — |
| fixed-work | `legacy` | 14,561 | 0.021 | 703.580 | 22,493.353 | — | — |
| fixed-work | `lookahead1` | 3,212 | 0.005 | 11.471 | 116.244 | — | — |
| fixed-work | `lookahead2` | 3,359 | 0.005 | 35.226 | 575.339 | — | — |
| fixed-work | `mcts` | 3,180 | 0.053 | 239.466 | 1,749.424 | — | — |
| fixed-work | `random` | 10,510 | 0.004 | 0.009 | 13.278 | — | — |
| equal-time | `greedy` | 23,447 | 0.008 | 16.408 | 1,095.976 | 0 | 0 |
| equal-time | `heuristic@4` | 13,912 | 0.062 | 1,401.450 | 2,053.368 | 13 | 13 |
| equal-time | `heuristic@12` | 13,794 | 0.062 | 1,401.564 | 2,009.557 | 16 | 16 |
| equal-time | `legacy` | 14,788 | 0.025 | 647.467 | 13,017.043 | 140 | 140 |
| equal-time | `lookahead1` | 3,212 | 0.006 | 10.637 | 111.226 | 0 | 0 |
| equal-time | `lookahead2` | 3,359 | 0.006 | 34.078 | 625.790 | 0 | 0 |
| equal-time | `mcts` | 3,250 | 0.072 | 1,403.950 | 1,756.740 | 8 | 8 |
| equal-time | `random` | 10,940 | 0.005 | 0.012 | 11.770 | 0 | 0 |

## Pair variance and sizing

The seed pair is the statistical unit. Each pair's score averages the two seat
assignments, with 1 for a win, 0.5 for a cap and 0 for a loss. These are normal
approximations for 80% power and a two-sided 5% test against 50%. The estimate is
`ceil(((z_0.975 + z_0.8) × pair_SD / (target − 0.5))²)`.

"Core" means the six non-random matchups among the T1.8 profiles on seeds
26000–26009; it leaves out the three newer agents' matchups on 26010–26019, which
used a different seed block. The core rows are derived by hand from the per-matchup
variances in the JSON. The pilot tool's own `sizing` block pools all nine
non-random fixed-work matchups, and its largest variance is `mcts` vs `greedy`;
both are shown below. Pooled rows weight each matchup's variance by its degrees of
freedom. The same boards recur across matchups, so pooling describes within-matchup
variance. Each variance comes from only 10 pairs (9 degrees of freedom), so these
estimates are very noisy; treat the spread across rows as the uncertainty.

| Variance source | Pair variance | 55% | 60% | 65% |
| --- | ---: | ---: | ---: | ---: |
| Fixed work, pooled core | 0.1190 | 374 | 94 | 42 |
| Fixed work, largest core (heuristic@12 vs greedy) | 0.1667 | 524 | 131 | 59 |
| Fixed work, pooled full panel (pilot tool, 9 matchups) | 0.1117 | 351 | 88 | 39 |
| Fixed work, largest full panel (mcts vs greedy) | 0.2111 | 663 | 166 | 74 |
| 1.5 s deadline, pooled core | 0.1093 | 344 | 86 | 39 |
| 1.5 s deadline, largest core (heuristic@12 vs greedy) | 0.1556 | 489 | 123 | 55 |
| Independent fair games | 0.1250 | 393 | 99 | 44 |

## Interpretation

- **The fair matchups remain exploratory.** Every interval for an
  observation-based agent against `greedy` contains 50% (for `lookahead1` only at
  the boundary: its interval is 35%–50%). The 12 non-random intervals per mode are
  not corrected for multiple comparisons, and the implied ordering is not
  transitive. `heuristic@4` scored 40%
  at fixed work and 60% under the deadline. `heuristic@12` scored 40% against
  `heuristic@4` in both modes, with a 20%–60% interval each time. The fixed-work
  profiles vary iterations, rollout depth and branch limit together.
- **Lookahead is a lower-cost candidate for follow-up.** `lookahead1` scored 45%
  against `greedy` in both modes and `lookahead2` scored 50%. Their p95 decision
  latencies were 10.6 ms and 34.1 ms, against 239–422 ms for the MCTS profiles at
  fixed work (the timed MCTS profiles spend about 1.4 s by design). `mcts` vs
  `greedy` is effectively a replicate of `heuristic@4` vs `greedy` on other seeds,
  because both use the same settings and weights; don't count it as independent
  evidence about a different agent. Use a new seed block and a
  larger equal-time comparison to test whether that cost difference comes with
  a strength difference. The largest timed core variance suggests 123 pairs
  for a 60% target score or 55 for a 65% target score.
- **The `legacy` comparison includes private information and deadline fallbacks.**
  `heuristic@12` scored 50% at fixed work and 80% timed against `legacy`, while
  `heuristic@4` went from 65% to 50%. `legacy` has no in-search deadline, so each
  overrun replaced its move with the first legal action: 140 of the 177 runner
  fallbacks, about 1% of its timed moves, and its slowest decision took 13.0 s. The
  timed `legacy` rows measure "`legacy` with about 1% of its moves replaced by the
  first legal action", not a strength ordering.
- **Random remains the floor.** It lost all 160 games against the four core
  profiles (80 per mode). Those sweeps contribute no variance estimate for close matchups.
- **Historical comparison.** Both pilots used rules v4. The
  [post-bank pilot](pilot-post-bank.md) used the pre-search-fix registry, private
  state for its non-random agents, fixed work, and different seeds. Its larger
  `heuristic@12` versus `heuristic@4` held-out run scored 57.7% with a
  44.9%–69.2% interval. Differences from the new development panel are
  descriptive because the agents, observation contract and seed samples differ.

## Run protocol

- Ran on 2026-12-11 in Toronto local time on Windows 11 Pro, Python 3.12.3, AMD Ryzen 5 3600
  (6 cores, 12 logical processors), using 8 arena workers and one BLAS thread per worker.
- 15 VP target, 300-turn cap, 60,000-action cap. Each seed was played twice with
  the seats swapped, sharing its board, starting seat and environment chance streams.
  Agent RNG streams were separate from the environment.
- The five T1.8 profiles played a full round robin on `dev2` seeds **26000–26009**.
  Each of the three newer registry entries played `greedy` on **26010–26019**.
  Both modes reused the same seeds within each matchup. All games were exploratory
  development games. See the [seed log](../EVALUATION.md#arena).

### Reproduce

Run from a clean checkout of `211b041` in Git Bash. Use a fresh output root.

```bash
export PYTHONPATH="$PWD/packages"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -c 'import catan_eval.arena; print(catan_eval.arena.__file__)'

root=data/eval/pilot-final-rules
fixed=()
timed=()
while read -r a b slug start; do
  common=(--agent-a "$a" --agent-b "$b" --suite dev2 --seed-start "$start"
          --pairs 10 --workers 8 --target-vp 15 --max-turns 300 --max-actions 60000)
  python -m catan_eval.arena "${common[@]}" --output-dir "$root/fixed-work/$slug"
  python -m catan_eval.arena "${common[@]}" --deadline-s 1.5 --output-dir "$root/equal-time/$slug"
  fixed+=("$root/fixed-work/$slug")
  timed+=(--follow-up "$root/equal-time/$slug")
done <<'PANEL'
greedy random greedy-random 26000
heuristic greedy h4-greedy 26000
heuristic:it=12,d=5,b=8 greedy h12-greedy 26000
heuristic:it=12,d=5,b=8 heuristic h12-h4 26000
heuristic legacy h4-legacy 26000
heuristic:it=12,d=5,b=8 legacy h12-legacy 26000
legacy greedy legacy-greedy 26000
legacy random legacy-random 26000
heuristic random h4-random 26000
heuristic:it=12,d=5,b=8 random h12-random 26000
mcts greedy mcts-greedy 26010
lookahead1 greedy lookahead1-greedy 26010
lookahead2 greedy lookahead2-greedy 26010
PANEL

python -m catan_eval.pilot "${fixed[@]}" "${timed[@]}" \
  --output "$root/pilot-final-rules.summary.json" --tables "$root/tables.md"
```

Fixed-work outcomes are reproducible with the pinned agents. Equal-time outcomes
can vary with scheduling and CPU load.
