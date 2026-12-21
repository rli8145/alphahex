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
| `heldout` | 20000–20499 | Seeds 20000–20373 and 20498–20499 are allocated. Next free block is 20374–20497. |
| `heldout2` | 20500–24999 | T3.5 and its follow-up cover 20500–20868. T4.7 reserves through 20991. T4.9 reserves 20992–23999 and the separate final block 24000–24999. |

Suite version 3 adds `dev2` and version 4 adds `heldout2`. The pilot reader accepts
suite versions 2 through 4. Existing seed ranges remain selectable. All arena
suites end before the value pilot's training seeds starting at 30000 and the
policy pilot's training and validation seeds starting at 40000 and 41000.

**`heldout` seed log.** T4.3 and T4.4 used 20000–20127 and 20498–20499.

| Task | Seeds | Use |
| --- | --- | --- |
| T4.6 | 20128–20250 | `blend` vs `lookahead1`, 123 pairs, `--deadline-s 1.5` |
| T4.6 | 20251–20373 | `blend` vs `greedy`, 123 pairs, `--deadline-s 1.5` |

**`heldout2` seed log.** Record the inclusive range and matchup before running
each new held-out comparison.

| Task | Seeds | Use |
| --- | --- | --- |
| T3.5 | 20500–20622 | `lookahead1` vs `mcts`, `lookahead1` vs `greedy` and `greedy` vs `mcts` on the same 123 boards, `--deadline-s 1.5` |
| T3.5 follow-up | 20623–20745 | `lookahead1` vs `mcts`, 123 pairs, `--deadline-s 1.5` |
| T3.5 follow-up | 20746–20868 | `lookahead1` vs `greedy`, 123 pairs, `--deadline-s 1.5` |
| T4.7 | 20869–20991 | Cycle one selected NN-MCTS vs model-free mcts, 123 pairs, `--deadline-s 1.5` |
| T4.9 | 20992–23999 | NN-MCTS vs entering champion, 123 fresh pairs per qualifying cycle at 1.5 s, starting at 20992 |
| T4.9 | 24000–24999 | Reserved exclusively for final replication vs model-free mcts, first 123 pairs at 1.5 s |
| P4.1 | 21115–21237 | ISMCTS vs cycle 6 held-out confirmation, 123 pairs at 10 s (750 ms margin). Taken from the closed T4.9 phase 3 reservation |
| P4.2 | 21238–22098 | ISMCTS nets vs entering champion, 123 fresh pairs per qualifying cycle at 10 s, starting at 21238 (at most seven blocks). Taken from the closed T4.9 phase 3 reservation |
| P4.3 | 22099–22218 | Root-parallel ISMCTS (`workers=6`) vs single-core ISMCTS, same cycle 6 model. Sequential screen at 5 s (500 ms margin), cap 120 pairs. Taken from the closed T4.9 phase 3 reservation |
| P4.3 | 22219–22222 | Deployment check at 15 s (1,000 ms margin), 4 pairs, only after a screen H1 |
| P4.3 v2 | 22223–22342 | v2 sequential screen, started after v1 paused at 11 pairs on a partial worker pool. Same matchup and stopping rule. v1's 22099–22222 stays retired |
| P4.3 v2 | 22343–22346 | v2 deployment check at 15 s (1,000 ms margin), 4 pairs, only after a v2 H1 |
| P5.3 | 22347–22466 | Style arm S (`hw_port=0.5,hw_expansion=1.4,hw_road_length=0.45`) vs cycle 6 SO-ISMCTS champion. Sequential screen at 5 s (500 ms margin), cap 120 pairs. [Protocol](search/P5.3-protocol.md). Taken from the closed T4.9 phase 3 reservation |
| P5.3 | 22467–22586 | Pure-network leaf arm P (`leaf=1`) vs the same champion, same screen |
| P5.3 | 22587–22594 | Deployment checks at 15 s (1,000 ms margin), 4 pairs per arm (S 22587–22590, P 22591–22594), only after that arm's H1 |

**`dev2` seed log.** Allocate a contiguous, non-overlapping block per task and
record the task and inclusive range here.

| Task | Seeds | Use |
| --- | --- | --- |
| T3.4 | 25000–25019 | `lookahead1` vs `legacy`, fixed work |
| T3.4 | 25020–25039 | `lookahead2` vs `legacy`, fixed work |
| T3.4 | 25040–25059 | `lookahead1` vs `mcts`, fixed work |
| T3.4 | 25060–25079 | `lookahead2` vs `mcts`, fixed work |
| T3.4 | 25080–25099 | `lookahead2` vs `mcts`, `--deadline-s 0.1` |
| T3.3 | 25100–25101 | Self-play telemetry probes (`mcts:widen=1`, `mcts:widen=0`), not arenas. |
| P5.1 bridge smoke | 25102–25106 | [Catanatron AlphaBeta vs greedy](eval/P5.1-catanatron-bridge.md), both seats, including repeat integration checks |
| P5.3 dry run | 25107–25109 | End-to-end runner check of style arm S vs champion at 1 s (200 ms margin), before the protocol commit. Not evidence |
| P5.3 review | 25110–25119 | Pre-launch review checks of the P5.3 runner (STOP and resume on Windows). Not evidence |
| P5.3 dry run 2 | 25120–25122 | End-to-end check of the revised runner (style arm S vs champion at 1 s, 200 ms margin). Not evidence. 25123–25199 unused |
| T3.3 | 25200–25219 | `mcts:widen=1` vs `mcts:widen=0`, fixed work |
| T3.3 | 25220–25239 | `mcts:widen=1` vs `legacy` and `mcts:widen=0` vs `legacy`, fixed work |
| T3.3 | 25240–25259 | `mcts:widen=1` vs `lookahead1` and `mcts:widen=0` vs `lookahead1`, fixed work |
| T3.3 | 25260–25279 | `mcts:widen=1` vs `mcts:widen=0`, `--deadline-s 0.1` |
| T3.3 | 25280–25299 | `mcts:widen=1` vs `lookahead1` and `mcts:widen=0` vs `lookahead1`, `--deadline-s 0.1` |
| T3.3 | 25300–25319 | `mcts:widen=1` vs `mcts:widen=0`, `--deadline-s 0.5` |
| T3.3 | 25320–25359 | Two uncommitted tuning variants vs `mcts:widen=0`, `--deadline-s 0.5` |
| T3.3 | 25360–25379 | `mcts:widen=1,chance=1` vs `mcts:widen=0`, `--deadline-s 0.5` |
| T3.3 | 25380–25409 | `mcts:widen=1` vs `mcts:widen=0`, fixed work (extends 25200–25219) |
| T3.5 | 25410–25433 | `lookahead1`, `lookahead2`, `mcts:widen=1` and `mcts:chance=1` each vs both `greedy` and `mcts`, plus `mcts` vs `greedy`, `--deadline-s 1.5` |
| T4.6 | 25434–25457 | `policy`, `value`, `blend`, `prior-mcts`, `lookahead1` and `mcts` vs `greedy`, 24 pairs each, `--deadline-s 1.5` |
| T4.6 | 25458–25477 | Pilot finalist vs frozen `legacy`, 20 pairs fixed work |
| T2.9b | 25478–25507 | `mcts` vs `greedy`, 30 pairs, `--deadline-s 1.5`, before (113214a) and after (r1 GC-pause revision) |
| T2.9b | 25508–25515 | `mcts:widen=1` vs `greedy`, 8 pairs, `--deadline-s 1.5`, before and after (r1 GC-pause revision) |
| T2.9b | 25516–25523 | `mcts:chance=1` vs `greedy`, 8 pairs, `--deadline-s 1.5`, before and after (r1 GC-pause revision) |
| T2.9b | 25524–25537 | `mcts` vs `greedy`, 14 pairs, `--deadline-s 0.1`, before and after (r1 GC-pause revision) |
| T4.7 | 25538–25543 | cycle-pure, cycle-blend and cycle-prior vs greedy, 6 pairs each, 1.5 s |
| T4.7 | 25544–25549 | Finalist vs lookahead1, 6 pairs, 1.5 s |
| T4.7 | 25550–25555 | Finalist vs legacy, 6 pairs, fixed work |
| P4.2 amendment 1 | 25682–25765 | Cycles 12 and 13 start at 25682 and 25724. Each reserves 36 qualifier pairs at 5 s followed by 6 promotion-check pairs at 15 s |
| P4.2 amendment 1 | 25836–25961 | Cycles 14–16 start at 25836, 25878 and 25920 with the same 36 + 6 split |
| T2.10 | 26000–26009 | T1.8 round robin, fixed work and `--deadline-s 1.5` |
| T2.10 | 26010–26019 | `mcts`, `lookahead1` and `lookahead2` vs `greedy`, fixed work and `--deadline-s 1.5` |
| T2.9b | 27000–27099 | `mcts` vs `greedy`, 100 pairs, `--deadline-s 0.1`, before and after (r2 GC-pause revision) |
| T2.9b | 27100–27129 | `mcts` vs frozen `legacy`, 30 pairs, `--deadline-s 1.5`, before and after (rule 7; r2 GC-pause revision) |
| T2.9b | 27130–27169 | `mcts` vs `greedy`, 40 pairs, `--deadline-s 1.5`, before and after (final code) |
| T2.9b | 27170–27199 | `mcts` vs `greedy`, 30 pairs, `--deadline-s 0.1`, before and after (final code) |
| T2.9b | 27200–27229 | `mcts` vs frozen `legacy`, 30 pairs, `--deadline-s 1.5`, before and after (final code, rule 7) |
| T5.1 | 29000–29016 | Interrupted 1.5 s greedy panel. Discarded unread, including partial pairs. Retire the original 29000–29167 allocation |
| T5.1 | 29200–29367 | Deferred until after phase 3. Cycle 6 vs greedy, lookahead1, legacy and mcts, respectively, 42 pairs each at 5 s |
| P4.2 | 27230–27265 | Cycles 10 and 11 each reserve 12 qualifier pairs at 5 s followed by 6 promotion-check pairs at 15 s |
| P4.2 | 27266–27283 | Original cycle 12 reservation superseded by amendment 1 |
| P4.1 | 27300–27899 | ISMCTS vs cycle 6 sequential screen at 5 s, cohorts of 6, cap 600 |
| P4.1 | 27900–27923 | 15 s deployment check, ISMCTS vs cycle 6, 24 pairs |
| P4.2 | 27924–27995 | Original cycles 13–16 reservation superseded by amendment 1 |

T4.7 used 25538–25555. [P4.2 amendment 1](ml/P4.2-amendment-1.md) takes
the two blocks above from the closed T4.9 reservation at 25556–25999.
Skip **25766–25835**. [T4.9 cycle 9](ml/T4.9-cycle9.md) used 25800–25817
for its time comparison. The preceding 34 seeds cannot fit a 42-seed block.
Keep the unused cycle 7–9 deployment reservations at 25818–25835 untouched.
Early stops do not release seeds. Seeds 25962–25999 stay in the closed T4.9 reservation, unreleased.

T4.9 holds 28000–28999 for fixed-challenger tracking. T5.1 holds 29000–29999. T2.9b holds 27000–27229. P4.2 and P4.1 hold 27230–27995. Non-arena P4.2 self-play uses runner seeds 4000000–4699999. T2.10 holds
26000–26999; its next free seed is 26020.

The T1.8 pilot's `greedy` and `heuristic`
results came from agent registry v1 and do not reproduce at registry v2 (T2.5b), which
changed both agents to decide from seat observations. Default `heuristic` and `mcts`
results from registry v2 likewise do not reproduce at v3 (T2.8 enabled retained-hand
discards and viable-site roads by default). Registry v4 adds the `chance` flag (T3.2 chance
nodes, default 0); default play is unchanged from v3, but identities and digests differ.
Registry v5 (T3.4) adds `lookahead1` and `lookahead2` (`b=` branch limit, default 4):
one- and two-ply chance-aware lookahead from the seat observation. The arena's
`--deadline-s` gives both seats the same per-move deadline and is recorded in the run.
Registry v6 (T3.3) adds the `widen` flag to `heuristic`/`mcts` specs, default 0. `widen=1`
turns on progressive widening in merit order, first-play urgency for unvisited moves, and
MAIN priors from candidate scores. It stays opt-in after T3.5, where it scored 45.8%
against the default on the development screen.
Default play is unchanged from v5: at fixed work the default makes the same decisions as
the v5 search (the v5 decision goldens). Identities and digests differ because `widen` is
always listed. Decision telemetry v2 adds `root_child_visits`, `root_coverage`,
`max_depth` and `mean_depth` for decisions that ran a search.
Decision telemetry v3 (T3.6) gives each `root_child_visits` entry its canonical action,
root `prior` and `search_estimate` (the uncalibrated mean value for the acting seat, not a
win probability), and lists `stopped_by_deadline`. The change is additive: v2 replay
telemetry lacks these keys and stays readable.

Registry v7 (T4.6) reserves `policy:ckpt=PATH` and `prior-mcts:ckpt=PATH`
for a T4.4 scorer and `value:ckpt=PATH` and `blend:ckpt=PATH` for a T4.3
observation MLP. Each pins verified weights and effective settings at creation.
Only the trusted local arena opts into file paths via
`create_agent(spec, allow_local_checkpoints=True)`. The web catalog and
default factory exclude them. The recorded pilot predates this caller
restriction and used the same pinned agents.
Default play stays unchanged. Registry-dependent digests change. The ML
pilot reserves 50000–59999 outside all arena suites, using 50000–50255 to
train, 51000–51047 to validate and 52000–52063 for offline testing.

Registry v8 adds local-only `cycle-pure`, `cycle-blend` and `cycle-prior`
with `:ckpt=PATH` pointing to a two-head JSON manifest. The identity pins
both file and tensor digests and the leaf weight. Defaults play as before.
T4.7 reserves 60000–69999 outside the suites. Cycle one uses 60000–60095
for training, 61000–61015 for validation, 62000–62019 for offline tests
and 63000–63059 for rollout continuation randomness. The initial v7
recorder trial reused the same self-play boards and supplied no fit rows.
See the [cycle protocol](ml/T4.7-cycle1.md).

T4.9 reserves 1000000–1999999 outside all suites for self-play, validation,
offline tests and leaf probes. See the [cycle allocations](ml/T4.9-protocol.md).

[T4.9 phase 2](ml/T4.9-phase2-protocol.md) reserves the following
sub-blocks. Phase 1 used dev2 25556-25591 and 28000-28011, with no
held-out play. Phase 2 continues at 25592 and 28012 on dev2, 20992
on heldout2 for confirmations and 24000-24999 for final replication only.

| Non-arena reservation | Use |
| --- | --- |
| 1100000-1199999 | Nested scaling and regularization from 1100000, fixed val 1120000-1120239 and test 1130000-1130239 |
| 1200000-1299999 | Prior isolation 1200000-1200095 |
| 1300000-1399999 | Teacher-depth comparison 1300000-1300047 |
| 1400000-1499999 | Diagnostic fixtures |
| 1500000-1999998 | Follow-on training at 100000 stride, excluding phase 1 fixture 1999999 |

[Phase 2 cycles 4-6](ml/T4.9-phase2-protocol.md) use 1500000, 1600000,
1700000 as bases. Inclusive offsets are 0-2003 for train, 20000-20239
for validation, 30000-30239 for test and 40000-40059 for continuations.
Dev2 uses 25592-25609, 25610-25627 and 25628-25645 (six greedy
screen pairs then twelve timed qualifiers vs mcts), plus 28012-28017,
28018-28023 and 28024-28029 for fixed-work tracking. The first
qualifying tempered model vs mcts reserves 20992-21114, then 21115-21237
and 21238-21360 if needed. One successful candidate replicates against
mcts at 24000-24122 only. Reservations do not imply games were played.

[Cycle 6](ml/T4.9-cycle6.md) consumed heldout2 20992-21114 for
confirmation and 24000-24122 for the single final replication, 123
complete pairs each. Cycles 4 and 5 used no held-out seeds. The series
is closed. Seeds 21115-23999 remain unused and 24123-24999 stay sealed.
All listed cycle 4-6 development and training blocks were used.

[T4.9 phase 3](ml/T4.9-phase3-protocol.md) reserves 2000000-2999999
outside the suites at stride 100000 for cycles 7-16. Offsets are
0-2999 train, 20000-20239 validation, 30000-30239 offline test and
40000-40059 continuations. Dev2 uses 25646-25765 at stride 12 for
qualification, 28030-28209 at stride 18 for tracking and 25800-25817
once for time scaling. Phase 3 stopped at cycle 9, so its unplayed
25682–25765 and 25836–25877 now belong to P4.2 amendment 1 (see the dev2
log above). Fresh heldout2 confirmations start at 21115
in blocks of 123 below 24000. Only a series with a promotion may
use 24123-24245 once for final replication. Keep 24246-24999 sealed.
These are reservations, not results.

The phase 3 teacher comparison uses 2050000-2050047, 2050100-2050147
and 2050200-2050247 only for non-arena diagnostic games. Every promotion
in cycle n gets six distinct dev2 pairs at 15 s vs the displaced champion
starting at 25818 + 6 (n - 7), within 25818-25877.
All three diagnostic blocks were consumed before cycle 7 (144 games).

[Cycle 7](ml/T4.9-cycle7.md) used 2000000-2002999, 2020000-2020239,
2030000-2030239 and 2040000-2040059 for training, validation, test
and leaf probes respectively. Dev2 used 25646-25657 for qualification
and 28030-28047 for tracking. No phase 3 held-out claim opened.

[Cycle 8](ml/T4.9-cycle8.md) used 2100000-2102999, 2120000-2120239,
2130000-2130239 and 2140000-2140059 for training, validation, test
and leaf probes respectively. Dev2 used 25658-25669 for qualification
and 28048-28065 for tracking. No phase 3 held-out claim opened.

Under the [cycle 9 amendment](ml/T4.9-phase3-protocol.md), permanently
retire 2200000-2299999 without generation. Reserve dev2 25670-25681
for the frozen cycle 8 challenger and 28066-28083 for tracking.
Only qualification can open 21115-21237. Reserve 25830-25835 for a
promotion and 25800-25817 for the once-only time comparison.

[Cycle 9](ml/T4.9-cycle9.md) used dev2 25670-25681 and missed the
score gate. Leave 25830-25835 unused and both phase 3 held-out
allocations sealed. The incumbent remains cycle 6. Completed fixed-work
tracking on 28066-28083 and the once-only cycle 6 vs mcts comparison
on 25800-25817. Phase 3 stopped at three retentions.

Within the T4.7 ML block, [T4.8](ml/T4.8-compute.md) used 64000–64071 for
matched self-play and fit timing, including 64000–64017 for one-action
latency probes. Smoke runs used 64960–64961, warm-up used 64980–64991
and the capped unit fixture uses 64999. Repeats across configurations
reuse boards. No arena seeds were consumed.

[T1.8 pilot report](baselines/pilot-post-bank.md)
· [T2.10 final-rules pilot report](baselines/pilot-final-rules.md)
· [T3.5 equal-time comparison](baselines/search-comparison-T3.5.md)

### T3.3 expansion and selection

`mcts:widen=1` (progressive widening by merit, first-play urgency, MAIN score priors) is
compared with `mcts:widen=0`, the default and v5 search. When these runs were made,
`widen=1` was the branch default and the arena specs read plain `mcts`. They are relabelled
here. After the runs, `widen=0` was kept as the default pending T3.5. Every block has 20 or
30 seed pairs with both seat orders and is **exploratory**. Intervals are 95% paired
bootstrap intervals. Latency is MAIN p50 / p95 in milliseconds (A / B). Runs marked *
shared the 12-CPU machine with another arena or the test suite, so their latency is
inflated. Under a deadline that load also causes extra fallbacks.

| Agent A vs agent B | Seeds | Budget | Pairs | A score | 95% interval | W-D-L | A latency | B latency | Deadline fallbacks |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mcts:widen=1` vs `mcts:widen=0` | 25200–25219 | fixed work | 20 | 57.5% | 45.0%–70.0% | 23-0-17 | 40 / 383 | 34 / 356 | 0 |
| `mcts:widen=1` vs `mcts:widen=0` | 25380–25409 | fixed work | 30 | 46.7% | 33.3%–60.0% | 28-0-32 | 48 / 493 | 44 / 448 | 0 |
| `mcts:widen=1` vs `legacy` * | 25220–25239 | fixed work | 20 | 70.0% | 57.5%–82.5% | 28-0-12 | 43 / 436 | 35 / 1112 | 0 |
| `mcts:widen=0` vs `legacy` * | 25220–25239 | fixed work | 20 | 65.0% | 50.0%–80.0% | 26-0-14 | 27 / 267 | 26 / 638 | 0 |
| `mcts:widen=1` vs `lookahead1` * | 25240–25259 | fixed work | 20 | 42.5% | 30.0%–57.5% | 17-0-23 | 37 / 429 | 3 / 31 | 0 |
| `mcts:widen=0` vs `lookahead1` * | 25240–25259 | fixed work | 20 | 37.5% | 25.0%–52.5% | 15-0-25 | 34 / 410 | 4 / 45 | 0 |
| `mcts:widen=1` vs `mcts:widen=0` * | 25260–25279 | `--deadline-s 0.1` | 20 | 47.5% | 31.2%–63.7% | 18-2-20 | 90 / 97 | 90 / 93 | 409 |
| `mcts:widen=1` vs `lookahead1` * | 25280–25299 | `--deadline-s 0.1` | 20 | 20.0% | 10.0%–30.0% | 8-0-32 | 90 / 109 | 3 / 34 | 370 |
| `mcts:widen=0` vs `lookahead1` | 25280–25299 | `--deadline-s 0.1` | 20 | 47.5% | 37.5%–55.0% | 19-0-21 | 90 / 91 | 3 / 24 | 50 |
| `mcts:widen=1` vs `mcts:widen=0` | 25300–25319 | `--deadline-s 0.5` | 20 | 40.0% | 27.5%–52.5% | 16-0-24 | 450 / 451 | 450 / 452 | 41 |
| `mcts:widen=1,chance=1` vs `mcts:widen=0` | 25360–25379 | `--deadline-s 0.5` | 20 | 32.5% | 17.5%–47.5% | 13-0-27 | 450 / 452 | 450 / 452 | 44 |

Pooled over the 50 fixed-work pairs, `mcts:widen=1` scores 51.0% against `mcts:widen=0` (95%
interval 41.0%–60.0%), so no difference is measured at the served fixed budget. Against
`legacy` and `lookahead1` the new search scores 5 points above the old on the same
seeds, which is within noise. At equal time the evidence leans against the change:
47.5% at 0.1 s and 40.0% at 0.5 s. Neither interval excludes 50%.

The 0.1 s `lookahead1` comparisons are not comparable with each other. The `widen=1` run
shared the machine with another arena and fell back to the first legal action 370
times, against 50 for the `mcts:widen=0` run. That includes 21 of 80 setup settlements.
Under shared load at 0.1 s (25260–25279), both MCTS variants miss the deadline on
3–4% of MAIN moves and 13 of 80 setup settlements each. The new search's rate is 4.4%,
against 3.3% for the old. Without load, `mcts:widen=0` misses about 1% of MAIN moves at
0.1 s. Small-budget deadline margins under load are a T2.9 follow-up.

Two variants were tried at 0.5 s and not adopted. Uniform priors at the MAIN root scored
45.0% (seeds 25320–25339). Playing the most-visited root child once the root has
2 × children visits scored 40.0% (seeds 25340–25359). Enabling chance nodes with
widening also lowered the score (32.5%, above). A likely cause, not yet confirmed: at
0.5 s the new search plays a MAIN root child other than its most visited in 54% of
decisions, against 6% for `widen=0`. The final choice compares Q values that mix one
static preview with very unequal rollout counts.

Search-shape telemetry from the arena replays, for decisions that ran a search. The
depth > 1 result at the default budget is for `widen=1`, which is opt-in and off by default
pending T3.5. The default search is the `widen=0` rows:

| Budget | Search | Phase | Decisions | Iterations | Max depth | Max depth > 1 | Mean depth | Root coverage |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| fixed work (25200–25219) | `widen=1` | MAIN | 2576 | 5.9 | 2.79 | 87% | 1.77 | 0.48 |
| fixed work (25200–25219) | `widen=0` | MAIN | 2308 | 5.6 | 1.48 | 37% | 1.17 | 0.77 |
| fixed work (25200–25219) | `widen=1` | setup and robber | 513 | 12.6 | 3.56 | 100% | 1.95 | 0.57 |
| fixed work (25200–25219) | `widen=0` | setup and robber | 520 | 12.6 | 2.12 | 100% | 1.28 | 1.00 |
| 0.1 s (25260–25279) | `widen=1` | MAIN | 2156 | 9.9 | 3.91 | 88% | 2.26 | 0.61 |
| 0.1 s (25260–25279) | `widen=0` | MAIN | 2172 | 10.2 | 2.45 | 67% | 1.61 | 0.85 |
| 0.5 s (25300–25319) | `widen=1` | MAIN | 2133 | 54.9 | 9.11 | 100% | 4.55 | 0.92 |
| 0.5 s (25300–25319) | `widen=0` | MAIN | 2343 | 47.5 | 5.04 | 96% | 2.98 | 0.99 |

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

### T5.1 local opponent preregistration (deferred until after phase 3)

**2026-12-14 amendment, before any 5 s games.** The interrupted 1.5 s greedy
panel played 29000–29012 in both seats. Replay filenames also show one game
each for 29013–29016. All results were discarded unread and quarantined under
`data/eval/quarantine-T5.1-1.5s-20261214/`. Retire the entire original block
29000–29167. Start all four panels on fresh seeds at the 5 s local default
after phase 3 training finishes, with no concurrent training load.
Until then, cycle 6 is the provisional default based on its T4.9 promotion
against mcts alone. No broader strength claim is implied.

Before play, pin T4.9 cycle 6 `tempered-blend:ckpt=PATH` to manifest SHA-256
`f8061e975af2f71a7835be9be7122550a4770ebf6d43f85f1e7fc91af6647928`.
Run the shared arena on CPU with one inference thread per worker, six workers,
15 VP, 300 turns, 60,000 actions, and a 5 s deadline for both seats.
Use exactly 42 mirrored dev2 pairs each against `greedy` (29200–29241),
`lookahead1` (29242–29283), frozen `legacy` (29284–29325) and model-free
`mcts` (29326–29367). No interim selection or optional stopping.

Score wins as 1, draws including caps as 0.5 and losses as 0. Use the arena's
95% whole-pair percentile bootstrap (2,000 resamples, RNG seed 0). Require
complete panels without game errors. Exclude a player whose upper confidence
bound against any tested opponent falls below 50%. Among remaining fair
agents choose the highest mean score over tested fair matchups, breaking
ties in order tempered-blend, lookahead1, greedy, mcts. Legacy gets private
state and serves only as the historical check. This is a development screen
with unequal opponent coverage, not a round robin or a held-out promotion.
