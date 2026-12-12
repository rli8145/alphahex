# T1.8 pilot baseline: post-bank (rules v4), pre-search-fixes

> **Label: post-bank (rules v4), pre-search-fixes.** These numbers describe commit
> `07487de8210bb20e7f0e690008553047a19298a9`. The search bots have none of the planned search
> fixes, and every agent except `random` reads the true game state, hidden information included,
> through `observation["_state"]`. T2.10 rebaselines under the final rules and observation
> contract. Don't compare these numbers with later ones as if the conditions matched.

The pilot sizes later paired benchmarks. Raw numbers are in
[pilot-post-bank.summary.json](pilot-post-bank.summary.json).

## Headline

| Matchup (A vs B) | Suite | Pairs | A paired score (95% CI) | A W-D-L |
| --- | --- | ---: | ---: | ---: |
| `heuristic@12` vs `heuristic@4` | `heldout` | 39 | 57.7% (44.9% to 69.2%) | 45-0-33 |
| `heuristic@12` vs `greedy` | `dev` | 10 | 35.0% (15.0% to 55.0%) | 7-0-13 |
| `heuristic@4` vs `greedy` | `dev` | 10 | 30.0% (15.0% to 45.0%) | 6-0-14 |
| `greedy` vs `random` | `dev` | 10 | 97.5% (92.5% to 100%) | 19-1-0 |
| `heuristic@4`, `heuristic@12` or `legacy` vs `random` | `dev` | 10 each | 100% | 20-0-0 each |

No game failed, in 278 games. One hit the 300-turn cap.

**Sample sizes.** To detect a 55% / 60% / 65% paired score, plan on **436 / 109 / 49 seed pairs**.

## Interpretation

- **`greedy` is the strongest agent measured here, and the cheapest of the non-random ones.** It
  scored 65% against `heuristic@12` and 70% against `heuristic@4`, with a p95 decision time of
  48 ms against 1.05 s and 1.74 s. Ten pairs is a small sample: the interval against
  `heuristic@12` includes 50%, and bootstrap intervals on so few pairs run narrow. Treat the
  ordering as a lead to confirm. The pilot doesn't show why the search loses.
- **`heuristic@12` vs `heuristic@4` is unresolved.** 57.7% on 39 held-out pairs has an interval
  that includes 50%. The run was sized from the 10 `dev` pairs to detect a 65% score, so it
  can't settle a gap this small. The two settings differ in iterations (12 vs 4), rollout depth
  (5 vs 6) and branch limit (8 vs 6) at once, so it says nothing about iterations alone.
  `heuristic@12` took about twice as long per decision.
- **`random` is a floor.** It won no game and drew one.
- **Decision times have a long tail.** The slowest decision took 64 s. The slow cases are real
  positions, not scheduling noise: two runs that played identical games (`heuristic@4` and
  `legacy` against `greedy`) both peaked on the same robber decision, at 43 s and 46 s
  (seed 10006, `a_seat` 1). T2.9 needs this.
- **Seat order.** The starting seat won 99 of 199 finished games in pass 1 and 40 of 78 in
  pass 2. Per-agent rates are in the tables; `greedy` won 33 of the 40 games it started.

### `heuristic@4` and `legacy` are the same player

This is expected at this commit, not a registry bug.

- `legacy` is a frozen copy of `MCTSBot` (T0.3). At this commit
  `packages/catan_bots/mcts_bot.py` is unchanged since the snapshot, and the two files differ only
  in the docstring, class name, value-network default and trained-weight loading.
- `heuristic:it=4,d=6,b=6` is also the default configuration of both. The recorded identities
  have the same settings, weights and model digest (`dff0f8a5…`).
- The options in the spec are applied: `heuristic@12` played different games from `heuristic@4`
  in all 20 games against `greedy` and all 20 against `random`.
- In all 10 `heuristic@4` vs `legacy` pairs, the two seatings have identical action, chance and
  final-state traces. Swapping one agent for the other also reproduced all 60 games against the
  other three opponents.

So each of those pairs scores exactly 0.5 and the zero variance is built in. The panel has three
distinct non-random players, not four.

One difference could appear later: `heuristic` loads `packages/catan_bots/mcts_weights.json` when
that file exists, and `legacy` never does. No such file existed here.

## Pair variance and sizing

The seed pair is the statistical unit. A pair's score is the mean of its two games, with a win
as 1, a cap as 0.5 and a loss as 0. For a two-sided test against 50% at α = 0.05 with 80% power:

`pairs = ceil(((z_0.975 + z_0.8) × pair_SD / (target − 0.5))²)`

This is a normal approximation. A t correction would add about two pairs.

- **Pooled (306 / 77 / 34).** Within-matchup variance over the three distinct non-random matchups
  in pass 1, weighted by degrees of freedom (27 in total). The `heuristic@4` vs `legacy` mirror is
  left out, as are the two matchups that replay the same games under the `legacy` name. Including
  them would give 246 / 62 / 28, which understates what's needed.
- **Largest pass 1 matchup (358 / 90 / 40).** `heuristic@12` vs `greedy`.
- **Pass 2 (436 / 109 / 49).** Variance 0.1387 from 39 pairs, the best single estimate here and
  the recommended planning value. The pass 1 estimates rest on 10 pairs per matchup.

The pass 2 variance is no lower than two independent games would give (0.122 at a 57.7% score).
For this matchup, seat swapping and shared chance streams bought no measurable reduction.
39 pairs are too few to say they added variance either.

At pass 2's speed on this machine (39 pairs in 22 minutes on 8 workers), 49 pairs take about half
an hour, 109 about an hour and 436 about four hours. Cheaper agents run faster.

## Protocol

- Run on 2026-12-07, Windows 11 Pro, Python 3.12.3, Ryzen 5 3600 (6 cores, 12 threads).
- Every game was recorded from clean commit `07487de`. Rules v4 (19-card bank), chance v2,
  replay v1, observation unversioned, arena report v2, suite v2, agent registry v1, pilot summary v1.
- 15 VP target, fixed simulations, 300-turn cap, 60,000-action cap. Caps count as draws, declared
  in advance.
- Each seed is played twice with the agents swapping seats on the same board, starting seat and
  chance streams.
- Pass 1: full round robin of `random`, `greedy`, `legacy`, `heuristic@4` and `heuristic@12`,
  10 pairs per matchup on `dev` (seeds 10000–10009), 200 games, 9 workers.
- Pass 2: `heuristic@12` vs `heuristic@4`, 39 pairs on `heldout` (seeds 20000–20038), 78 games,
  8 workers. A first attempt with 9 workers stopped after writing 38 of 39 pairs, so the whole
  pass was rerun. All 77 games the first attempt finished matched the rerun trace for trace. Only
  the rerun is reported.
- Seeds 20000–20038 were used in this pilot. For a fresh held-out confirmation, use
  `--suite heldout --seed-start 20039` or a later start. [Arena seed selection](../EVALUATION.md#arena)
- Decision time covers legal-move generation, observation creation and the agent call, measured
  with other arena workers running. Pass 2 also shared the machine with another 3-worker arena
  and test runs. Don't read these as idle-machine latencies.
- **Equal-time play was not run,** although T1.8 names it. The search bots take no deadline inside
  their search at this commit, so a time budget can't be enforced. T2.9 adds it and T3.5 makes the
  equal-time comparison.

## Tables

First-seat wins counts games won by the starting seat out of finished games.

### Pass 1 matchups

| A vs B | Pairs | A score | 95% CI | A W-D-L | Caps | Failures | First-seat wins | A VP margin | Pair variance |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| heuristic@12 vs heuristic@4 | 10/10 | 50.0% | 30.0% to 70.0% | 10-0-10 | 0 | 0 | 6/20 | +0.35 | 0.1111 |
| heuristic@12 vs legacy | 10/10 | 50.0% | 30.0% to 70.0% | 10-0-10 | 0 | 0 | 6/20 | +0.35 | 0.1111 |
| heuristic@12 vs greedy | 10/10 | 35.0% | 15.0% to 55.0% | 7-0-13 | 0 | 0 | 11/20 | -2.05 | 0.1139 |
| heuristic@4 vs legacy | 10/10 | 50.0% | 50.0% to 50.0% | 10-0-10 | 0 | 0 | 12/20 | +0.00 | 0.0000 |
| heuristic@4 vs greedy | 10/10 | 30.0% | 15.0% to 45.0% | 6-0-14 | 0 | 0 | 12/20 | -2.90 | 0.0667 |
| legacy vs greedy | 10/10 | 30.0% | 15.0% to 45.0% | 6-0-14 | 0 | 0 | 12/20 | -2.90 | 0.0667 |
| greedy vs random | 10/10 | 97.5% | 92.5% to 100.0% | 19-1-0 | 1 | 0 | 10/19 | +11.05 | 0.0063 |
| legacy vs random | 10/10 | 100.0% | 100.0% to 100.0% | 20-0-0 | 0 | 0 | 10/20 | +11.70 | 0.0000 |
| heuristic@4 vs random | 10/10 | 100.0% | 100.0% to 100.0% | 20-0-0 | 0 | 0 | 10/20 | +11.70 | 0.0000 |
| heuristic@12 vs random | 10/10 | 100.0% | 100.0% to 100.0% | 20-0-0 | 0 | 0 | 10/20 | +11.80 | 0.0000 |

### Pass 1 agents

| Agent | Games | Caps | Failures | Win rate when starting |
| --- | --- | --- | --- | --- |
| greedy | 80 | 1 | 0 | 33/40 (82.5%) |
| heuristic@4 | 80 | 0 | 0 | 23/40 (57.5%) |
| heuristic@12 | 80 | 0 | 0 | 20/40 (50.0%) |
| legacy | 80 | 0 | 0 | 23/40 (57.5%) |
| random | 80 | 1 | 0 | 0/39 (0.0%) |

### Pass 2 matchups

| A vs B | Pairs | A score | 95% CI | A W-D-L | Caps | Failures | First-seat wins | A VP margin | Pair variance |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| heuristic@12 vs heuristic@4 | 39/39 | 57.7% | 44.9% to 69.2% | 45-0-33 | 0 | 0 | 40/78 | +1.03 | 0.1387 |

### Pass 2 agents

| Agent | Games | Caps | Failures | Win rate when starting |
| --- | --- | --- | --- | --- |
| heuristic@4 | 78 | 0 | 0 | 17/39 (43.6%) |
| heuristic@12 | 78 | 0 | 0 | 23/39 (59.0%) |

### Pairs needed

| Variance source | Pair variance | Pair SD | 55% score | 60% score | 65% score |
| --- | --- | --- | --- | --- | --- |
| Pooled, 3 distinct matchups | 0.0972 | 0.3118 | 306 | 77 | 34 |
| Largest of those matchups | 0.1139 | 0.3375 | 358 | 90 | 40 |
| Reference: independent fair games | 0.1250 | 0.3536 | 393 | 99 | 44 |
| Pass 2: heuristic@12 vs heuristic@4 | 0.1387 | 0.3724 | 436 | 109 | 49 |

### Pass 1 decision latency

| Agent | Phase | Decisions | Mean ms | p50 ms | p95 ms | Max ms |
| --- | --- | --- | --- | --- | --- | --- |
| greedy | ALL | 14036 | 9.6 | 0.8 | 47.6 | 1881.1 |
| greedy | DISCARD | 138 | 1.9 | 0.8 | 7.3 | 31.4 |
| greedy | MAIN | 8200 | 13.9 | 4.8 | 55.0 | 1881.1 |
| greedy | MOVE_ROBBER | 665 | 13.7 | 13.4 | 22.5 | 149.4 |
| greedy | ROLL | 4286 | 0.5 | 0.3 | 0.8 | 73.3 |
| greedy | SETUP_ROAD | 160 | 2.5 | 2.2 | 4.3 | 10.3 |
| greedy | SETUP_SETTLEMENT | 160 | 56.2 | 51.7 | 85.3 | 143.4 |
| greedy | STEAL | 427 | 0.4 | 0.3 | 0.7 | 4.3 |
| heuristic@4 | ALL | 14920 | 225.4 | 0.5 | 1054.4 | 42721.3 |
| heuristic@4 | DISCARD | 32 | 0.8 | 0.7 | 1.4 | 2.4 |
| heuristic@4 | MAIN | 8692 | 293.7 | 51.0 | 1340.5 | 28521.9 |
| heuristic@4 | MOVE_ROBBER | 729 | 864.7 | 419.3 | 1564.4 | 42721.3 |
| heuristic@4 | ROLL | 4664 | 0.5 | 0.3 | 0.8 | 146.2 |
| heuristic@4 | SETUP_ROAD | 160 | 354.9 | 340.8 | 603.8 | 852.0 |
| heuristic@4 | SETUP_SETTLEMENT | 160 | 758.4 | 785.9 | 1300.4 | 1606.6 |
| heuristic@4 | STEAL | 483 | 0.4 | 0.3 | 0.6 | 9.4 |
| heuristic@12 | ALL | 14624 | 419.6 | 0.5 | 1744.8 | 58799.1 |
| heuristic@12 | DISCARD | 79 | 0.6 | 0.5 | 1.0 | 1.2 |
| heuristic@12 | MAIN | 8413 | 604.3 | 192.7 | 2184.7 | 34787.8 |
| heuristic@12 | MOVE_ROBBER | 722 | 1079.2 | 623.2 | 2348.4 | 58799.1 |
| heuristic@12 | ROLL | 4638 | 0.4 | 0.3 | 0.6 | 80.9 |
| heuristic@12 | SETUP_ROAD | 160 | 500.1 | 479.2 | 842.1 | 1308.5 |
| heuristic@12 | SETUP_SETTLEMENT | 160 | 1190.2 | 1216.5 | 2066.5 | 2543.4 |
| heuristic@12 | STEAL | 452 | 0.4 | 0.3 | 0.6 | 3.0 |
| legacy | ALL | 14920 | 217.5 | 0.5 | 1030.0 | 46158.8 |
| legacy | DISCARD | 32 | 0.7 | 0.6 | 1.1 | 1.2 |
| legacy | MAIN | 8692 | 281.8 | 48.0 | 1283.8 | 33862.4 |
| legacy | MOVE_ROBBER | 729 | 852.5 | 405.2 | 1488.5 | 46158.8 |
| legacy | ROLL | 4664 | 0.5 | 0.3 | 0.7 | 131.2 |
| legacy | SETUP_ROAD | 160 | 339.2 | 324.4 | 550.2 | 1025.1 |
| legacy | SETUP_SETTLEMENT | 160 | 733.7 | 755.5 | 1227.9 | 1684.3 |
| legacy | STEAL | 483 | 0.4 | 0.3 | 0.6 | 3.5 |
| random | ALL | 11696 | 0.6 | 0.4 | 1.0 | 106.9 |
| random | DISCARD | 5 | 0.5 | 0.5 | 0.6 | 0.6 |
| random | MAIN | 5914 | 0.7 | 0.4 | 1.1 | 106.9 |
| random | MOVE_ROBBER | 708 | 0.5 | 0.4 | 1.1 | 6.6 |
| random | ROLL | 4453 | 0.4 | 0.3 | 0.8 | 96.0 |
| random | SETUP_ROAD | 160 | 0.4 | 0.3 | 0.9 | 3.1 |
| random | SETUP_SETTLEMENT | 160 | 0.9 | 0.7 | 2.1 | 6.9 |
| random | STEAL | 296 | 0.4 | 0.3 | 0.8 | 3.8 |

### Pass 2 decision latency

| Agent | Phase | Decisions | Mean ms | p50 ms | p95 ms | Max ms |
| --- | --- | --- | --- | --- | --- | --- |
| heuristic@4 | ALL | 14637 | 221.9 | 0.5 | 1047.2 | 24982.8 |
| heuristic@4 | DISCARD | 52 | 0.8 | 0.6 | 1.5 | 5.0 |
| heuristic@4 | MAIN | 8391 | 308.9 | 57.9 | 1365.7 | 23610.4 |
| heuristic@4 | MOVE_ROBBER | 755 | 659.5 | 445.5 | 1475.6 | 24982.8 |
| heuristic@4 | ROLL | 4539 | 0.4 | 0.3 | 0.7 | 96.4 |
| heuristic@4 | SETUP_ROAD | 156 | 315.4 | 304.4 | 525.3 | 1807.0 |
| heuristic@4 | SETUP_SETTLEMENT | 156 | 684.1 | 703.3 | 1173.2 | 1567.0 |
| heuristic@4 | STEAL | 588 | 0.6 | 0.3 | 0.7 | 95.3 |
| heuristic@12 | ALL | 14797 | 447.0 | 0.5 | 1850.9 | 63803.4 |
| heuristic@12 | DISCARD | 74 | 0.8 | 0.6 | 1.2 | 7.1 |
| heuristic@12 | MAIN | 8510 | 630.0 | 264.9 | 2289.7 | 63803.4 |
| heuristic@12 | MOVE_ROBBER | 773 | 1298.2 | 704.4 | 2678.1 | 47499.0 |
| heuristic@12 | ROLL | 4545 | 0.5 | 0.3 | 0.7 | 121.6 |
| heuristic@12 | SETUP_ROAD | 156 | 455.8 | 445.2 | 777.2 | 997.9 |
| heuristic@12 | SETUP_SETTLEMENT | 156 | 1123.6 | 1145.8 | 2008.8 | 2388.2 |
| heuristic@12 | STEAL | 583 | 0.4 | 0.3 | 0.7 | 4.6 |

## Reproduce

Games come from commit `07487de`. In Git Bash, from a clean checkout of it:

```bash
export PYTHONPATH=packages OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
ROOT=data/eval/pilot-post-bank/rules-v4
H4=heuristic:it=4,d=6,b=6
H12=heuristic:it=12,d=5,b=8
run() {  # agent-a agent-b suite pairs workers name
  python -m catan_eval.arena --agent-a "$1" --agent-b "$2" --suite "$3" --pairs "$4" --workers "$5" \
    --target-vp 15 --max-turns 300 --max-actions 60000 --output-dir "$ROOT/$3/$6"
}

run $H12   $H4    dev 10 9 h12-h4
run $H12   legacy dev 10 9 h12-legacy
run $H12   greedy dev 10 9 h12-greedy
run $H4    legacy dev 10 9 h4-legacy
run $H4    greedy dev 10 9 h4-greedy
run legacy greedy dev 10 9 legacy-greedy
run greedy random dev 10 9 greedy-random
run legacy random dev 10 9 legacy-random
run $H4    random dev 10 9 h4-random
run $H12   random dev 10 9 h12-random

run $H12 $H4 heldout 39 8 h12-h4
```

Then, from the commit that adds this report (it has the `catan_eval.pilot` used here; the ignored
`data/` outputs survive the checkout):

```bash
D=$ROOT/dev
python -m catan_eval.pilot \
  $D/h12-h4 $D/h12-legacy $D/h12-greedy $D/h4-legacy $D/h4-greedy \
  $D/legacy-greedy $D/greedy-random $D/legacy-random $D/h4-random $D/h12-random \
  --follow-up $ROOT/heldout/h12-h4 \
  --output docs/baselines/pilot-post-bank.summary.json \
  --tables data/eval/pilot-post-bank/tables.md
```

The second command writes the summary JSON and the tables above. The arena keeps per-game logs
and replays under the ignored `data/eval/` tree. Outcomes reproduce at fixed simulations; timings
don't.
