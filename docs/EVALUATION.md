# Evaluation framework (proposal)

> **Superseded in part:** [PLAN.md section 8](../PLAN.md#8-evaluation-framework) corrects
> this protocol. It treats the seed pair as the statistical unit instead of
> game-level Wilson intervals and independent-game SPRT, couples dice by roll ordinal,
> scores caps as predeclared draws reported separately, and sizes benchmarks from
> measured variance. Where they differ, follow PLAN.md.

A repeatable way to answer "how strong is agent X?" across hundreds of
games, for **random**, **heuristic MCTS** and **NN-MCTS** agents (and future
variants). The arena below provides fixed-budget, paired evaluation. The
remaining sections outline the broader proposal and record the original audit
measurements.

## Goals

1. Strength: win rate and Elo with confidence intervals, on a fixed benchmark suite.
2. Cost: decision latency (p50 / p95 / max), NN evaluations per move, peak memory.
3. Health: illegal actions, crashes, turn-cap hits, first-seat advantage.
4. Watchability: every arena game can be saved as a replay and opened in the web spectator view.
5. Gating: the trainer uses the same code to accept or reject checkpoints.

## Agent registry

One factory, `create_agent(spec: str) -> Bot`, so every tool (arena, simulator,
API, trainer) builds agents the same way.

| Spec | Agent | Purpose |
| --- | --- | --- |
| `random` | uniform over legal actions | floor, sanity check |
| `greedy` | One-ply heuristic scoring in a world sampled from the acting seat's observation | cheap heuristic floor without search |
| `heuristic:it=4,d=6,b=6` | current `MCTSBot(use_value_network=False)` | **the current production bot**. Parameterized budget |
| `legacy` | Frozen T0.3 MCTS with a private state snapshot | historical comparison |
| `nn:ckpt=PATH,sims=200` | NN-guided MCTS from a checkpoint | candidate / champion |
| `policy:ckpt=PATH` | argmax of the NN policy over legal actions, no search | isolates policy quality |
| `value:ckpt=PATH` | 1-ply on NN value, no search | isolates value quality |

Specs are strings so they can go in CLI flags, JSON reports and API query
params (`?bot=nn:ckpt=live,sims=200`).

The runner gives agents the acting seat's observation and its legal actions. The
`greedy`, `heuristic`, `mcts`, and `optimal` agents sample hypothetical opponent
development cards and deck order using their own RNG. `random` uses only the
legal actions. The frozen `legacy` adapter alone receives a private snapshot
to preserve the historical baseline.

Registry version 2 identified the observation-based agents (T2.5b). Version 3
(T2.8) pins every heuristic flag in canonical `heuristic`/`mcts` specs and in the
digest, so agents with different flags are distinguishable in replay headers.
The version is included in the model digest used by training rows. Greedy
samples a fresh hypothetical world whenever it previews actions and shares
that world across the candidates for the move.

## Match protocol

- **Benchmark suite:** a fixed, versioned list of board seeds (e.g.
  `suite=std-v1` = seeds 10,000-10,499). Reports always name the suite and the
  engine/encoder versions.
- **Mirrored pairs:** each seed is played twice with seats swapped. The trainer
  already does this.
- **Common random numbers:** split the RNG into an *environment stream* (dice,
  steals, seeded by `(seed, step)`) and per-agent *search streams*. Today one
  `rng` feeds both dice and MCTS, so the two games of a mirrored pair see
  different dice. With CRN they see the same dice sequence, which removes most
  of Catan's luck variance from the comparison and cuts the games needed for a
  given precision to roughly half. Exact savings to be measured.
- **Time controls:** either fixed search budget (`sims=N`, reproducible,
  for research) or fixed wall time per move (`movetime=1.5s`, matches what the
  web user experiences). Report which one was used.
- **Turn cap:** 300 half-turns. Report the cap-hit rate separately. A capped game
  is scored as a draw for Elo, not as a VP-leader win.
- **Parallelism:** process pool, one game per worker, results streamed to JSONL.

## Formats

```text
round-robin   every agent vs every agent, N mirrored pairs each -> Bradley-Terry Elo table
gauntlet      one candidate vs a fixed panel (random, greedy, heuristic, champion)
sprt          candidate vs champion until SPRT(elo0=0, elo1=+30, alpha=beta=0.05) decides -> gating
```

## Metrics per run

| Metric | Definition |
| --- | --- |
| score | (wins + 0.5 draws) / games, with a Wilson 95% CI |
| Elo diff | `-400 log10(1/score - 1)`, CI by bootstrap over seed pairs |
| VP margin | mean final VP difference |
| game length | mean / median half-turns, cap-hit % |
| seat bias | win rate of the first player across all games |
| latency | p50 / p95 / max seconds per non-forced decision, per agent |
| search | mean simulations and NN evaluations per decision |
| memory | peak RSS per worker |
| health | illegal-action and crash counts. **Must be 0 for gating** |

## Sample sizes

Mirrored pairs without CRN behave roughly like independent games. Games needed
to detect a true score `p` vs 50% (two-sided alpha = 0.05, power 0.8):

| True score | ~Elo | Games |
| --- | --- | --- |
| 55% | +35 | ~780 |
| 60% | +70 | ~195 |
| 65% | +108 | ~85 |
| 70% | +147 | ~47 |

The current gate (at most 20 games, accept if wins > losses, or a tie with
average VP margin >= 0) accepts a candidate of *exactly equal* strength about
**half the time**: 41% clear wins, P(X > 10) for X ~ Bin(20, 0.5), plus about half
of the 18% exact ties. Logged history shows candidates accepted on **1-1 over 2
games**.

## Arena

```bash
python -m catan_eval.arena --agent-a greedy --agent-b legacy --suite dev2 --seed-start 25000 --pairs 10
```

The CLI's `--seed-start` and the Python API's `run_arena(..., suite="dev2", seed_start=25000)`
select the first seed in the suite. `pairs` selects that many consecutive seeds,
with both seat orders played for each seed. The selection must fit within the
suite. When the start is omitted, it defaults to the suite's first seed. The
summary and config record the suite name, suite version, starting seed and full
seed list. The Markdown report shows the inclusive range.

| Suite | Seed range | Use |
| --- | --- | --- |
| `dev` | 10000–10499 | Exhausted by exploratory runs through 2026-12-09. Use for reproduction. |
| `dev2` | 25000–29999 | Use for new exploratory and paired development arenas. |
| `heldout` | 20000–20499 | Reserved for held-out benchmarks. Seeds 20000–20127 and 20498–20499 are used. T4.6 starts at 20128. |

Suite version 3 adds `dev2`. The pilot reader accepts summaries from both suite
versions 2 and 3, and the existing `dev` and `heldout` ranges remain selectable.
The `dev2` range fits between the held-out allocation and the value pilot's
training seeds starting at 30000. The policy pilot starts training at 40000 and
validation at 41000. The range is clear of the tracked seed allocations in
source, tests and reports.

**`dev2` seed log.** Allocate a contiguous, non-overlapping block per task and
record the task and inclusive range here.

| Task | Seeds | Use |
| --- | --- | --- |
| T3.4 | 25000–25019 | `lookahead1` vs `legacy`, fixed work |
| T3.4 | 25020–25039 | `lookahead2` vs `legacy`, fixed work |
| T3.4 | 25040–25059 | `lookahead1` vs `mcts`, fixed work |
| T3.4 | 25060–25079 | `lookahead2` vs `mcts`, fixed work |
| T3.4 | 25080–25099 | `lookahead2` vs `mcts`, `--deadline-s 0.1` |

The next free block starts at 25100.

The T1.8 pilot's `greedy` and `heuristic`
results came from agent registry v1 and do not reproduce at registry v2 (T2.5b), which
changed both agents to decide from seat observations. Default `heuristic` and `mcts`
results from registry v2 likewise do not reproduce at v3 (T2.8 enabled retained-hand
discards and viable-site roads by default). Registry v4 adds the `chance` flag (T3.2 chance
nodes, default 0); default play is unchanged from v3, but identities and digests differ.
Registry v5 (T3.4) adds `lookahead1` and `lookahead2` (`b=` branch limit, default 4):
one- and two-ply chance-aware lookahead from the seat observation. The arena's
`--deadline-s` gives both seats the same per-move deadline and is recorded in the run.
Registry v6 (T3.3) adds the `widen` flag to `heuristic`/`mcts` specs, on by default:
progressive widening in merit order, first-play urgency for unvisited moves, and MAIN
priors from candidate scores. Default `heuristic` and `mcts` play changes, so v5 results
for them do not reproduce at v6; `widen=0` reproduces the v5 search exactly (same
decision goldens). Decision telemetry v2 adds `root_child_visits`, `root_coverage`, `max_depth`
and `mean_depth` for decisions that ran a search.
[T1.8 pilot report](baselines/pilot-post-bank.md)

### T2.5b observation-based agents

Both comparisons used dev seeds 10100–10119 with both seat assignments per
seed. `heuristic` used the default fixed budget of 4 iterations, rollout
depth 6, and branch limit 6.

| Agent vs frozen `legacy` | Wins | Draws | Losses | Paired score | 95% bootstrap interval | Truncations | Errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `greedy` | 34 | 0 | 6 | 85.0% | 75.0%–95.0% | 0 | 0 |
| `heuristic` | 23 | 0 | 17 | 57.5% | 50.0%–65.0% | 0 | 0 |

The fixed-seed `heuristic` comparison used 20 decisions from each baseline
self-play game on seeds 10100–10103. At each position both versions received
the same legal actions and started from the same seat RNG state. Nine of 80
decisions changed from the `0dc0bb1` baseline.

| Seed | Ply (zero-based) | Seat | Baseline | Observation-based |
| ---: | ---: | ---: | --- | --- |
| 10101 | 2 | 1 | Place settlement at node 20 | Place settlement at node 34 |
| 10101 | 9 | 0 | Build road at edge 53 | Build road at edge 55 |
| 10101 | 12 | 1 | Move robber to hex 17 | Move robber to hex 2 |
| 10102 | 6 | 0 | Place settlement at node 40 | Place settlement at node 44 |
| 10102 | 12 | 1 | Buy development card | End turn |
| 10102 | 15 | 0 | Move robber to hex 3 | Move robber to hex 0 |
| 10102 | 17 | 0 | Build road at edge 41 | Build road at edge 46 |
| 10103 | 2 | 1 | Place settlement at node 33 | Place settlement at node 16 |
| 10103 | 16 | 1 | End turn | Buy development card |

### Recording and scoring errors

Arena output uses report version 5 (adds `deadline_s`). The pilot reader also accepts
versions 2, 3 and 4 (v4 runs are fixed work).

- `recorder_error` covers replay recorder setup, recording a move, or finalizing
  the replay. The game record includes `failure.agent: null`, `phase`, `ply`,
  `exception_type`, and `message`. Ply is one-based for a move, zero for setup of
  the recorder, and the number of committed moves at finalization. A recorder
  fault that stops a game before the engine decides a winner excludes that game
  from game-level W/D/L and drops its pair from paired scoring. The other game
  can still count toward game-level W/D/L. A decided winner counts in both
  scoring views, and the game record retains the final VP.
  An additional recorder fault is stored in `recorder_failure` when a failure
  already exists. The gating warning counts failure entries and affected games
  separately.
- `replay_complete` is false when recording fails. `replay_path` can point to
  a reconstructable prefix, or it can be `null` if no replay is available.
  Archives currently encode recorder faults using `kind: "crash"` and the
  acting seat. The player view omits the detail that identifies the recorder
  fault. A neutral replay failure kind is an engine follow-up.
- Replays are written to a temporary file and published atomically. A failed save
  leaves `replay_path: null`, `replay_complete: false`, and a separate
  `replay_save_error` with the exception type and message. The game and pair
  keep their gameplay scores. Recording and save failures invalidate gating.
  The pilot reports scores for games with missing replays and excludes matchups
  whose traces cannot be compared from sample sizing.
- A raising telemetry read is logged in the decision's `telemetry_error` field
  for replay recording and action observers alike. The move proceeds and the
  observer receives `None` for telemetry. Replay telemetry must also be JSON-safe,
  including finite numbers and string object keys. Invalid replay data is
  omitted and reported in the same field. These warnings retain the move, scores,
  and any replay event. Reports count the omissions by agent.

### Output layout

```text
data/eval/<run-id>/
  config.json        agents, suite, starting seed and seed list, game caps, engine versions
  games.jsonl        one line per game (seed, seats, winner, VP, turns, latencies, replay path)
  replays/<seed>-a<seat>.json   replay including resolved chance events
  summary.json       run configuration, scores, truncations, errors, latency and paired analysis
  report.md          human-readable table
```

## Proposed CLI

```bash
python -m catan_eval.arena gauntlet --candidate nn:ckpt=data/training/ckpt.json,sims=200 \
    --panel random,greedy,heuristic:it=4,d=6,b=6 --pairs 100 --suite std-v1 --workers 11
python -m catan_eval.arena roundrobin --agents random,heuristic,nn:ckpt=live --pairs 50
python -m catan_eval.arena sprt --candidate nn:ckpt=new.json --champion nn:ckpt=live --max-games 800
python -m catan_eval.watch data/eval/<run-id>/replays/10003-0.json   # opens in the web spectator
```

## Baseline measurements (audit, 2026-12-05)

Machine: 12 logical CPUs, Python 3.12, PyTorch 2.10 (CUDA available, unused
by inference). Scripts lived in the session scratchpad. They will be rebuilt as
`catan_eval` in Phase 1.

**Engine speed (random agents):** ~4,800 actions/s, including ~0.3 ms
`apply_action` (half of it is the legality re-check) and ~30 us `clone`.
Board generation averages 0.78 s per seeded board (rejection sampling;
`_numbers_have_invalid_adjacency` dominates).

**Decision latency vs a random opponent, 120 half-turns, one game:**

| Config | Mean | p50 | p95 | Max | Peak traced mem |
| --- | --- | --- | --- | --- | --- |
| heuristic, 4 it / d6 / b6 (**production**) | 1.64 s | 1.05 s | 6.3 s | 9.5 s | 4.8 MB |
| + random-init NN (H = 128), 4 / 6 / 6 | 3.39 s | 2.43 s | 9.1 s | 29.4 s | 3.4 MB |
| + random-init NN, 12 / 5 / 8 (**training profile**) | 4.05 s | 3.14 s | 9.3 s | 19.2 s | 4.0 MB |

Setup and robber decisions are the slowest (5-16 s) because `_effective_budget`
raises their iterations.

**Profile (NN, 12 / 5 / 8, 80 s sample):** `occupied_nodes()` was called 8.7 M
times (11.4 s self time). `can_place_settlement` + `can_build_road` account for
45 s cumulative (56%). `extract_state_features` takes 42 s cumulative (53%,
4.3 ms per call). The NN forward pass itself is negligible.

**Strength:** see the table in [../PLAN.md](../PLAN.md#2-baseline-evaluation).
No current-encoder NN checkpoint exists, so **NN-MCTS strength can't be
measured yet**. Producing one is the first deliverable of the plan.
