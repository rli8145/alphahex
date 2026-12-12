# T3.5 equal-time search comparison

## Decision

**Keep `mcts` as the local default.** `lookahead1` scored highest and
cleared the required 52.5% lower bound against MCTS. Against greedy its
lower bound was **52.439%**, missing the threshold by 0.061 percentage
points. Both intervals exclude parity, but the practical margin against
greedy remains inconclusive. Greedy also failed the two-opponent gate.
The fixed sample is closed. A new promotion attempt needs fresh boards.

Both challengers met the held-out latency and cap requirements. The
incumbent exceeded 1.5 seconds 24 times, with a 1,645.537 ms maximum.
Retention follows the preregistered fallback rule. **MCTS still needs a
deadline fix** before it can meet the same maximum-latency requirement.
No default, search behavior or registry identity changed.

The [separate follow-up](#follow-up-results) also retained MCTS. It used
fresh boards and a different requirement against greedy.

**The retained default is measured weaker than two other agents.** On held-out
boards `lookahead1` beat `mcts` (60.6%, and 64.6% in the follow-up, both lower
bounds above 52.5%) and `greedy` beat `mcts` too (57.3%, lower bound 51.6%).
`mcts` stays only because no challenger met its promotion rule; the promotion
criteria apply to challengers, and the incumbent's latency violations are a
recorded follow-up (T2.9 deadline path), not a pass. Later baselines (T4.6)
should treat `lookahead1` and `greedy` as the strongest fair agents.

### Held-out results

Each row uses 123 pairs on `heldout2` 20500–20622. Scores, 95% paired
intervals, W–D–L and mean final VP differences are from A's perspective.
All games finished, so finished-only scores equal the scores with caps.

| A vs B | Score | 95% CI | W–D–L | VP margin | Pair variance |
| --- | ---: | ---: | ---: | ---: | ---: |
| `lookahead1` vs `mcts` | 60.6% | 54.1%–67.1% | 149–0–97 | +0.79 | 0.1240 |
| `lookahead1` vs `greedy` | 57.7% | 52.4%–62.6% | 142–0–104 | +0.70 | 0.0944 |
| `greedy` vs `mcts` | 57.3% | 51.6%–63.0% | 141–0–105 | +0.94 | 0.0971 |

### Development screen

Each row uses 24 pairs on `dev2` 25410–25433. These exploratory intervals
have no adjustment for selecting the finalist. Widening and chance nodes
remain opt-in. Neither outscored `lookahead1` across the two baselines.

| A vs B | Score | 95% CI | W–D–L | VP margin | Pair variance |
| --- | ---: | ---: | ---: | ---: | ---: |
| `lookahead1` vs `greedy` | 60.4% | 50.0%–70.8% | 29–0–19 | +0.73 | 0.0865 |
| `lookahead2` vs `greedy` | 39.6% | 25.0%–54.2% | 19–0–29 | -0.94 | 0.1300 |
| `mcts` vs `greedy` | 54.2% | 39.6%–68.8% | 26–0–22 | -0.38 | 0.1504 |
| `lookahead1` vs `mcts` | 70.8% | 58.3%–83.3% | 34–0–14 | +1.98 | 0.1069 |
| `lookahead2` vs `mcts` | 50.0% | 37.5%–64.6% | 24–0–24 | +0.88 | 0.1304 |
| `mcts:widen=1` vs `greedy` | 43.8% | 33.3%–54.2% | 21–0–27 | -0.85 | 0.0720 |
| `mcts:chance=1` vs `greedy` | 41.7% | 29.2%–54.2% | 20–0–28 | -0.50 | 0.1014 |
| `mcts:widen=1` vs `mcts` | 45.8% | 33.3%–60.4% | 22–0–26 | +0.42 | 0.1069 |
| `mcts:chance=1` vs `mcts` | 54.2% | 39.6%–68.8% | 26–0–22 | +1.00 | 0.1286 |

| Panel | Games | Finished | Turn caps | Action caps | Errors | Starting-seat wins | Complete replays |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Screen | 432 | 432 | 0 | 0 | 0 | 203 | 432 |
| Confirmation | 738 | 738 | 0 | 0 | 0 | 373 | 738 |

The [pilot JSON](search-comparison-T3.5.summary.json) records the screen
in `pass1` and confirmation in `pass2`. It includes pair scores, seed lists,
stop reasons, resolved settings and digests, and phase counts and timings.
The [seed log](../EVALUATION.md#arena) records both blocks.

## Preregistered confirmation

The development screen on `dev2` 25410–25433 selected **`lookahead1`** at
65.6% averaged over its two matchups. The largest observed pair variance
was 0.1504 (MCTS vs greedy), implying 119 pairs. The T2.10 floor therefore
sets **123 pairs per matchup**. Play `lookahead1` vs `mcts`, `lookahead1`
vs `greedy` and `greedy` vs `mcts` on the same **`heldout2` 20500–20622**
boards (738 games). Freeze the code at `9c5fbe604dd03d51ed03c292bf5be0b9d1d37319`
with only these documentation changes for confirmation.

Give each seat 1.5 seconds per decision, with a 15 VP target, 300 turns
and 60,000 actions. Score a win as 1, either cap as 0.5 and a loss as 0.
Average both seat orders within each seed, then average seeds. Use the
arena's percentile bootstrap over whole pairs (2,000 draws, RNG seed 0).
Reuse boards across opponents without treating the matchups as independent.

### Selection and gates

The selection rule in the first paragraph below was written down at 00:55, just
after the development screen finished (00:54). It only chose the finalist; the
held-out gates that decide promotion were committed before any held-out game.

Run a development gauntlet on the same 24 boards per matchup, then confirm one
finalist alongside both baselines. Rank the four non-baseline candidates by
their mean of the scores against greedy and default MCTS, breaking ties by
higher score against MCTS, then lower pooled p95. Screen results select the
finalist and sample size only.

On fresh heldout2 boards play the complete three-way panel. Either the
finalist or greedy can displace MCTS only by clearing **52.5%** (a practical
2.5 percentage point margin above parity) against **both** other agents.
Require the entire paired 95% interval above this threshold, reversing
the endpoints with 1 − score for B. A crossing or touching interval is
inconclusive. Each candidate must pass two one-sided tests at nominal 2.5%
each, so testing two candidates spends at most 5% by the union bound under
nominal coverage. Bootstrap coverage is approximate.

Size each matchup for a 62.5% alternative against 52.5% (the same 10-point
gap as 60% against parity). Use the larger of the T2.10 largest timed core
estimate (123 pairs) and the largest 60% sizing estimate from the screen.
Use the pilot normal approximation, two-sided 5% and 80% power per matchup.
This does not guarantee 80% joint power. Fix the sample before play, with
no interim stopping or extensions.

Require complete, error-free held-out games and replays, candidate p95 and
maximum below 1,500 ms in every phase, zero candidate deadline overruns and
runner fallbacks, and no increase in either turn or action caps against the
common third opponent compared with the incumbent. Also require no caps in
the direct match against the incumbent. If neither qualifies, retain MCTS
and report any latency violations even for the retained agent.

## Agents and time control

At the measured revision the local web used `create_agent("mcts", reload=True)`.
With no serving checkpoint, the pinned arena `mcts` and `heuristic` had identical
configs and model digest `e9f5148784c57ddfee020fde8876b853b3e7acd8b3065d050600b89031ca5a97`.
Both enabled T2.8 retained-hand discards and viable-site roads. One row
therefore covers both. Default MCTS uses depth 6, branch limit 6, widening
off and chance nodes off. Its four-iteration setting applies to fixed work.
Each opt-in variant changes only its named flag.

Greedy scores actions in a sampled world. The one- and two-ply lookaheads
evaluate chance outcomes, with branch limit 4 for two plies. All contestants
use the acting seat's observation. Frozen `legacy` sees private state and
ignores the deadline, so the timed panel excludes it. No behavior change
triggered a fixed-work legacy comparison.

The arena gives both seats the same **deadline**. MCTS typically spends
about 1.4 s on a searched move, while the faster agents often finish in
milliseconds. The clock includes the legal-list copy and agent call,
including initial ranking. It excludes referee legal generation, observation
construction and HTTP overhead. The local human game uses fixed work.
After T3.6 and T3.7 the web pins `mcts` per game and allows a deadline in
spectator sessions. These measurements cover the arena decision only.

### Decision latency

All decisions including forced moves are pooled per agent within each
panel. An overrun occurs at or after 1,500 ms. Every overrun here triggered
the runner's first-legal-action fallback. There were no late proven wins,
telemetry errors or reported determinization fallbacks. The scores include
the substituted moves.

| Panel | Agent | Decisions | p95 ms | Max ms | Overruns | Fallbacks |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Screen | `greedy` | 39,705 | 14.083 | 1053.184 | 0 | 0 |
| Screen | `lookahead1` | 16,832 | 12.783 | 235.741 | 0 | 0 |
| Screen | `lookahead2` | 16,893 | 36.623 | 1405.332 | 0 | 0 |
| Screen | `mcts` | 40,140 | 1400.813 | 1652.922 | 28 | 28 |
| Screen | `mcts:widen=1` | 15,828 | 1400.912 | 1739.400 | 17 | 17 |
| Screen | `mcts:chance=1` | 15,830 | 1401.078 | 1639.088 | 13 | 13 |
| Confirmation | `greedy` | 79,695 | 13.344 | 820.206 | 0 | 0 |
| Confirmation | `lookahead1` | 81,089 | 12.541 | 271.529 | 0 | 0 |
| Confirmation | `mcts` | 79,347 | 1400.654 | 1645.537 | 24 | 24 |

### Phase detail

Cells give p95 / maximum in milliseconds. Screen columns use the two
opt-in flags as shorthand for the respective MCTS variants.

**Screen**

| Phase | `greedy` | `lookahead1` | `lookahead2` | `mcts` | `widen=1` | `chance=1` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DISCARD | 0.243 / 0.884 | 3.796 / 18.830 | 17.960 / 19.469 | 5.949 / 16.404 | 5.421 / 106.091 | 5.767 / 119.949 |
| MAIN | 15.572 / 1053.184 | 17.380 / 235.741 | 60.823 / 1405.332 | 1401.055 / 1652.116 | 1401.178 / 1739.400 | 1401.558 / 1639.088 |
| MOVE_ROBBER | 12.716 / 88.430 | 10.211 / 138.384 | 10.761 / 165.298 | 1401.810 / 1652.922 | 1402.443 / 1571.756 | 1402.254 / 1558.544 |
| ROLL | 0.010 / 1.590 | 0.009 / 0.087 | 0.009 / 1.429 | 0.081 / 24.601 | 0.087 / 44.029 | 0.079 / 4.170 |
| SETUP_ROAD | 2.983 / 7.908 | 2.921 / 10.870 | 11.216 / 70.479 | 1401.682 / 1480.318 | 1402.841 / 1486.005 | 1401.718 / 1467.719 |
| SETUP_SETTLEMENT | 27.002 / 101.296 | 10.736 / 27.788 | 9.023 / 31.037 | 1402.223 / 1496.951 | 1402.337 / 1437.420 | 1401.855 / 1629.385 |
| STEAL | 0.010 / 0.493 | 0.009 / 0.046 | 0.009 / 0.108 | 0.102 / 4.418 | 0.110 / 4.639 | 0.102 / 5.321 |

**Confirmation**

| Phase | `greedy` | `lookahead1` | `mcts` |
| --- | ---: | ---: | ---: |
| DISCARD | 0.272 / 27.788 | 4.529 / 96.475 | 5.247 / 126.274 |
| MAIN | 14.885 / 820.206 | 17.374 / 271.529 | 1400.819 / 1557.005 |
| MOVE_ROBBER | 11.800 / 129.796 | 9.883 / 105.627 | 1400.989 / 1645.537 |
| ROLL | 0.009 / 1.270 | 0.008 / 0.840 | 0.071 / 5.087 |
| SETUP_ROAD | 2.494 / 19.663 | 2.476 / 79.028 | 1400.960 / 1490.807 |
| SETUP_SETTLEMENT | 25.990 / 181.484 | 10.655 / 85.141 | 1401.435 / 1513.308 |
| STEAL | 0.009 / 0.484 | 0.008 / 2.028 | 0.078 / 7.631 |

Screen fallback counts by phase were 23 MAIN and 5 MOVE_ROBBER for MCTS,
16 MAIN and 1 MOVE_ROBBER for widening, and 9 MAIN, 2 MOVE_ROBBER and 2
SETUP_SETTLEMENT for chance nodes. Held-out MCTS had 17 MAIN, 6 MOVE_ROBBER
and 1 SETUP_SETTLEMENT. All other counts were zero. The search lane should
investigate long steps near the soft deadline, especially during MAIN.

### Search telemetry

Means below cover MAIN decisions with completed iterations, from the
archived decision telemetry. Widening reached greater depth on this screen
without improving its score against the incumbent.

| Panel | Search | Decisions | Iterations | Max depth | Mean depth | Root coverage |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Screen | `mcts` | 14,086 | 164.5 | 8.27 | 4.65 | 99.98% |
| Screen | `mcts:widen=1` | 5,537 | 179.5 | 13.58 | 6.56 | 98.87% |
| Screen | `mcts:chance=1` | 5,886 | 119.7 | 4.37 | 2.76 | 99.89% |
| Confirmation | `mcts` | 28,473 | 183.6 | 8.77 | 4.91 | 99.99% |

## Provenance

- Screen commit `9c5fbe604dd03d51ed03c292bf5be0b9d1d37319`. Confirmation
  used [the original preregistration commit](https://github.com/rli8145/alphahex/commit/c3381fcacc2c1091222735715709425ffdc5dc6f),
  which changed only this report and the seed log. The publication branch
  was subsequently rebased onto `dev`; the rebased copy `e6ac6db` has the same
  text, and tag `t3.5-prereg` keeps `c3381fc` reachable. Both panels used pre-T3.6 bot code.
- Rules v4, chance v2, observation v3, replay v2, agent registry v6,
  decision telemetry v2, runner telemetry v1, suite v4, arena report v5,
  pilot summary v1.
- December 11–12, 2026, Toronto time. Windows, Python 3.12.3, Ryzen 5 3600,
  eight workers, one arena at a time, one BLAS thread per worker. Other
  processes shared the host. Timed outcomes can change with scheduling.
- An unexpected Windows shutdown interrupted the screen after all 48
  `lookahead1` vs `mcts` game records and replays were written. The run
  summary was rebuilt with the pinned arena's `_summarize` on those
  original seat pairs. No games were replaced. Across both panels we
  checked complete replay coverage, clean Git metadata, agent identities,
  decision actors and phases against the game records. Each local replay
  is identified by the JSON's `run_dir` plus `replays/<seed>-a<seat>.json`.
  Archives contain private state and remain untracked.

### Reproduction

Run in Git Bash from a clean checkout at the measured code revision with
no serving checkpoint. Use a fresh output root. The seat swap preserves
the board, starting player and environment streams. Agent randomness is
separate. The second pass here reproduces an already used benchmark.

```bash
export PYTHONPATH="$PWD/packages"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -c 'import catan_eval.arena; print(catan_eval.arena.__file__)'
root=data/eval/T3.5
screen=()
confirm=()
while read -r stage a b slug; do
  dir="$root/$stage/$slug"
  if [[ $stage == screen ]]; then
    suite=dev2 start=25410 pairs=24
    screen+=("$dir")
  else
    suite=heldout2 start=20500 pairs=123
    confirm+=(--follow-up "$dir")
  fi
  python -m catan_eval.arena --agent-a "$a" --agent-b "$b" --suite "$suite" \
    --seed-start "$start" --pairs "$pairs" --deadline-s 1.5 --workers 8 \
    --target-vp 15 --max-turns 300 --max-actions 60000 --output-dir "$dir" || exit 1
done <<'PANEL'
screen lookahead1 greedy l1-g
screen lookahead2 greedy l2-g
screen mcts greedy m-g
screen lookahead1 mcts l1-m
screen lookahead2 mcts l2-m
screen mcts:widen=1 greedy w-g
screen mcts:chance=1 greedy c-g
screen mcts:widen=1 mcts w-m
screen mcts:chance=1 mcts c-m
confirm lookahead1 mcts f-m
confirm lookahead1 greedy f-g
confirm greedy mcts g-m
PANEL
python -m catan_eval.pilot "${screen[@]}" "${confirm[@]}" \
  --output "$root/panel.json" --tables "$root/tables.md"
```

## Follow-up confirmation (preregistered 2026-12-12T02:50:43-05:00)

Should `lookahead1` replace the incumbent `mcts` as the local default?
This is a second test, proposed after seeing the original results. The
original decision to retain MCTS stands under its two-superiority rule.
Its 52.439% lower bound against greedy missed 52.5%. Both faster agents
scored above parity against MCTS, which also missed the deadline 24 times
(maximum 1,645.537 ms). The T2.9 deadline path needs work regardless of
the outcome here.

Use only fresh, disjoint `heldout2` blocks on the code at `5ebf978`, plus
this preregistration. No earlier games or results enter the calculations.

| Candidate | Opponent | Seeds inclusive | Pairs | Required lower 95% bound |
| --- | --- | --- | ---: | ---: |
| `lookahead1` | `mcts` | 20623–20745 | 123 | > 52.5% (superiority) |
| `lookahead1` | `greedy` | 20746–20868 | 123 | > 47.5% (non-inferiority) |

Run both seats with `--deadline-s 1.5`, target 15 VP, 300 turns and
60,000 actions. Swap seats on each board and average the two scores
(win 1, cap 0.5, loss 0). For each matchup separately use the arena's
95% percentile bootstrap over whole seed pairs, 2,000 resamples with RNG
seed 0. Fix 492 games in advance, with no interim looks or extensions.
These are per-test intervals. There is no combined error-rate claim
across the original and follow-up tests. The 47.5% non-inferiority margin
was chosen after the original near miss, by mirroring the 2.5-point practical
margin; it was not part of the original protocol.

Promote only if both unrounded intervals clear their respective thresholds
strictly, every game and replay is complete and error-free, and
`lookahead1` meets all operational requirements. Require p95 and maximum
below 1,500 ms in every phase in each matchup and zero candidate overruns
or runner fallbacks. Require zero turn or action caps against MCTS and no
increase against greedy. With no third matchup in this test, require zero
of either cap against greedy too. Otherwise retain MCTS.

Only upon promotion, run 20 fixed-work seat pairs against frozen `legacy`
on `dev2` 25434–25453 for the behavior-change record. That comparison
does not participate in the decision.

### Follow-up results

**Retain `mcts`.** The fresh interval against MCTS established superiority.
Against greedy, the lower bound was **46.341%**, below the required 47.5%.
The data leave non-inferiority unresolved. The original decision is
unchanged, and neither sample was extended or pooled. No default or
registry change was made. The conditional fixed-work comparison was
therefore unnecessary, leaving `dev2` 25434–25453 unused.

| Opponent | Pairs | `lookahead1` score | Paired 95% CI | W–D–L | Mean VP margin | Lower-bound test |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `mcts` | 123 | 64.6% | 58.9–70.3% | 159–0–87 | +1.86 | 58.943% > 52.5%, pass |
| `greedy` | 123 | 50.8% | 46.3–55.7% | 125–0–121 | +0.31 | 46.341% < 47.5%, inconclusive |

All 492 games finished with zero turn caps, action caps, errors or
telemetry omissions. All 492 archives reconstructed through the final
state and matched the recorded winner and turn count. Starting-seat wins
were 120/246 against MCTS and 122/246 against greedy. The next unused
`heldout2` seed is **20869**.

#### Follow-up latency

Each cell gives p95 / maximum in milliseconds. Columns are separate
agent samples from the two matchups. All 81,841 candidate decisions
were within budget, with zero overruns or fallbacks. Greedy also had
none. MCTS had 20 overruns and 20 runner fallbacks, including 15 MAIN,
2 MOVE_ROBBER, 2 SETUP_ROAD and 1 SETUP_SETTLEMENT. This repeats the
T2.9 deadline issue from the original panel.

| Phase | `lookahead1` vs MCTS | MCTS | `lookahead1` vs greedy | Greedy |
| --- | ---: | ---: | ---: | ---: |
| ALL | 13.971 / 306.651 | 1400.967 / 1610.888 | 11.222 / 236.452 | 13.197 / 705.945 |
| DISCARD | 7.372 / 20.450 | 5.152 / 18.647 | 4.154 / 9.742 | 0.187 / 5.902 |
| MAIN | 19.705 / 306.651 | 1401.160 / 1581.078 | 15.074 / 236.452 | 14.545 / 705.945 |
| MOVE_ROBBER | 10.669 / 135.129 | 1401.613 / 1584.500 | 8.942 / 96.230 | 11.148 / 97.258 |
| ROLL | 0.014 / 3.279 | 0.125 / 17.184 | 0.010 / 0.918 | 0.010 / 0.256 |
| SETUP_ROAD | 3.008 / 104.920 | 1401.152 / 1610.888 | 2.195 / 5.468 | 2.033 / 4.251 |
| SETUP_SETTLEMENT | 11.417 / 120.609 | 1402.373 / 1507.249 | 9.285 / 81.863 | 23.011 / 87.601 |
| STEAL | 0.014 / 0.252 | 0.149 / 4.313 | 0.010 / 0.048 | 0.011 / 0.051 |

#### Follow-up provenance and reproduction

Both runs used the clean [preregistration commit](https://github.com/rli8145/alphahex/commit/693c16c3e57dad18cd092735a18d9d1a053c78e3)
on December 12, 2026, with T3.6 decision telemetry v3 and no serving
checkpoint. Other versions, hardware and timing boundaries match the
original panel. The [follow-up pilot JSON](search-comparison-T3.5.followup.summary.json)
uses `pass1` for MCTS and `pass2` for greedy to keep the candidate's
latency separate for each opponent. Regenerating the original pilot JSON
produced an identical file. The follow-up's sample was fixed before play,
independent of the pilot tool's retrospective sizing output.

```bash
export PYTHONPATH="$PWD/packages"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -c 'import catan_eval.arena; print(catan_eval.arena.__file__)'
root=data/eval/T3.5/followup
while read -r opponent start; do
  python -m catan_eval.arena --agent-a lookahead1 --agent-b "$opponent" \
    --suite heldout2 --seed-start "$start" --pairs 123 --workers 8 \
    --deadline-s 1.5 --target-vp 15 --max-turns 300 --max-actions 60000 \
    --output-dir "$root/$opponent" > /dev/null || exit 1
done <<'MATCHES'
mcts 20623
greedy 20746
MATCHES
python -m catan_eval.pilot "$root/mcts" --follow-up "$root/greedy" \
  --output "$root/search-comparison-T3.5.followup.summary.json"
```

## Appendix: crash recovery script

The script that rebuilt `screen/l1-m`'s `config.json`, `summary.json` and
`report.md` from the 48 original game records, using the arena's own
`_summarize` and `_report`. Its asserts check seat order, report version,
config, agent identities and replay presence before writing.

```python
from pathlib import Path
from catan_eval.arena import _summarize, _report, create_agent, ARENA_REPORT_VERSION, SUITE_VERSION
import json
path = Path('data/eval/T3.5/screen/l1-m')
games = [json.loads(line) for line in (path/'games.jsonl').read_text().splitlines()]
specs = ['lookahead1','mcts']
agents = [create_agent(s).describe() for s in specs]
seeds = list(range(25410,25434))
assert [(g['seed'],g['a_seat']) for g in games] == [(s,a) for s in seeds for a in (0,1)]
for game in games:
    assert game['report_version'] == ARENA_REPORT_VERSION
    assert game['config'] == dict(games[0]['config'], starting_player=game['starting_seat']) and game['versions'] == games[0]['versions']
    assert game['agents_by_seat'] == (agents if not game['a_seat'] else agents[::-1])
    assert game['replay_complete'] and (path/game['replay_path']).exists()
metadata = dict(report_version=ARENA_REPORT_VERSION, suite='dev2', suite_version=SUITE_VERSION,
                seed_start=seeds[0],seeds=seeds,requested_specs=specs,agents=agents,
                versions=games[0]['versions'],config=games[0]['config'],max_turns=300,
                max_actions=60000,deadline_s=1.5,workers=8)
summary = {**metadata, **_summarize(list(zip(games[::2],games[1::2]))), 'run_dir':path.as_posix()}
assert not summary['errors'] and summary['paired']['complete_pairs'] == len(seeds)
for name, data in [('config.json', metadata), ('summary.json', summary)]:
    with (path/name).open('x',encoding='utf-8') as out:
        out.write(json.dumps(data,indent=2,allow_nan=False)+'\n')
with (path/'report.md').open('x',encoding='utf-8') as out:
    out.write(_report(summary))
print(summary['paired'])
```
