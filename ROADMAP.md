# Roadmap

From today's heuristic-only bot to a strong, fair **NN-MCTS bot you can play and
watch locally**. The heuristic is removed from play at the end. Why each step
exists is in [PLAN.md](PLAN.md). The individual tasks, sizes and acceptance
criteria are in [TASKS.md](TASKS.md). For parallel agents, see [docs/WORKSTREAMS.md](docs/WORKSTREAMS.md). Deployment is deferred.

## Milestones

| Milestone | Outcome you can see | Key tasks | Effort* | Exit evidence |
| --- | --- | --- | --- | --- |
| **M0. Trustworthy rules** | The bot takes a guaranteed win and can end its turn. Longest Road scores correctly. CI guards it all | T0.1–T0.9 | ~1 week | Phase 0 fixtures green in CI |
| **M1. Watch and measure** | Open any bot-vs-bot game in a **replay viewer**. One command runs a paired arena and writes a report | T1.1–T1.8 | ~2 weeks | Replays reconstruct exactly. Arena results reproduce. Pilot baseline published |
| **M2. Final rules, fast fair baseline** | 19-card bank. The bot plays from observations only (counts your resources, never sees your dev cards). Moves in about 1.5 s | T2.1–T2.10 | ~3 weeks | Leak and determinization tests pass. Heuristic meets the latency budget. Rebaseline published |
| **M3. Real search + live watch** | Search that models the opponent and dice correctly. **Live watch mode** with the bot's candidate moves and estimates | T3.1–T3.7 | ~2 weeks | Equal-time report picks the default agent. Telemetry shows real depth |
| **M4. First NN that wins** | A trained NN-MCTS checkpoint that beats the best non-neural agent at equal time | T4.1–T4.9 | ~4–6 weeks + compute | Repeatable paired-suite improvement. Calibrated value head |
| **M5. Play it** | The local web app plays the NN by default, with a difficulty picker | T5.1–T5.2 | ~1 week | QA checklist complete |
| **M6. NN only** | The heuristic leaves the play path | T6.1–T6.3 | ~3 days + compute | Sunset criteria met (about 70% vs the strongest heuristic, pure NN ≥ blends, no regressions) |

\*Focused developer time, roughly additive along the critical path. Training compute
runs unattended on your PC alongside other work.

## Dependency graph

```mermaid
flowchart LR
  subgraph M0[M0 Trustworthy rules]
    T01[T0.1 tests+CI] --> T02[T0.2 invariants]
    T01 --> T03[T0.3 freeze legacy] --> T06[T0.6 keep wins/END_TURN]
    T01 --> T04[T0.4 road traversal] --> T05[T0.5 road award]
    T01 --> T07[T0.7 eval-report]
  end
  subgraph M1[M1 Watch and measure]
    T11[T1.1 registry]
    T12[T1.2 chance+RNG split] --> T13[T1.3 replay format] --> T14[T1.4 replay test]
    T13 --> T17[T1.7 replay viewer]
    T11 --> T15[T1.5 shared runner]
    T12 --> T15 --> T16[T1.6 arena] --> T18[T1.8 pilot baseline]
    T13 --> T16
  end
  subgraph M2[M2 Final rules + fast baseline]
    T21[T2.1 bank] --> T22[T2.2 YoP] 
    T21 --> T23[T2.3 observation] --> T24[T2.4 UI parity]
    T23 --> T25[T2.5 determinizer]
    T26[T2.6 perf 1] --> T27[T2.7 perf 2]
    T26 --> T29[T2.9 deadline]
    T25 --> T28[T2.8 better heuristic]
    T28 --> T210[T2.10 rebaseline]
    T29 --> T210
  end
  subgraph M3[M3 Search + live watch]
    T31[T3.1 chooser-correct] --> T33[T3.3 expansion]
    T32[T3.2 chance nodes] --> T33
    T32 --> T34[T3.4 greedy/shallow]
    T33 --> T35[T3.5 equal-time pick]
    T34 --> T35
    T33 --> T36[T3.6 telemetry] --> T37[T3.7 live watch]
  end
  subgraph M4[M4 First NN that wins]
    T41[T4.1 data schema] --> T42[T4.2 ckpt compat]
    T41 --> T43[T4.3 value baseline]
    T41 --> T44[T4.4 action scorer]
    T41 --> T45[T4.5 symmetry]
    T43 --> T46[T4.6 pilot] 
    T44 --> T46 --> T47[T4.7 self-play loop] --> T48[T4.8 compute profile] --> T49[T4.9 scale]
    T42 --> T47
  end
  T02 --> T12
  T03 --> T11
  T05 --> T27
  T12 --> T21
  T12 --> T26
  T16 --> T28
  T25 --> T31
  T25 --> T32
  T12 --> T32
  T29 --> T35
  T15 --> T41
  T23 --> T41
  T35 --> T46
  T11 --> T37
  T49 --> T51[T5.1 play locally] --> T52[T5.2 QA]
  T37 --> T51
  T49 --> T61[T6.1 sunset gate] --> T62[T6.2 remove heuristic] --> T63[T6.3 docs]
```

## Critical path

`T0.1 → T0.2 → T1.2 → T2.1 → T2.3 → T2.5 → T3.1/T3.2 → T3.3 → T3.5 → T4.6 → T4.7 → T4.8 → T4.9 → T6.1 → T6.2`

Everything else can run in parallel with it. The most useful side tracks:

| Track | Runs alongside | Why |
| --- | --- | --- |
| Watching: T1.3 → T1.7 replay viewer, then T3.6 → T3.7 live watch | M1 and M3 | You can watch bots from M1 onward and judge each change by eye |
| Speed: T2.6 → T2.7 → T2.9 | M2 | Unblocks responsive play and cheaper arena runs. Doesn't block the rules work |
| Correctness: T0.4 → T0.5, T0.6 | M0 | Independent fixes that land first |
| ML groundwork: T4.1, T4.2, T4.5 | late M3 | Data schema and compatibility don't need the final search to exist |

## Decision points along the way

| When | Decision | Input |
| --- | --- | --- |
| Before T2.1 | One-card Year of Plenty rule when the bank holds only one of the chosen resource | PLAN.md R1 |
| Before T2.1 | Pre-roll dev cards and the friendly-robber variant (separate decisions) | PLAN.md R6 |
| After T1.8 | Benchmark size and promotion margin, from measured pair variance | PLAN.md 8 #4 |
| After T3.5 | Which search family becomes the default and the base for neural search | Equal-time report |
| After T4.6 | Whether to scale training and with which architecture | Pilot learning curves |
| Before T6.2 | Keep a frozen heuristic as an eval-only yardstick, or delete it entirely | PLAN.md 11.4 |

## Out of scope for now

Vercel deployment, server-authoritative sessions, public API hardening and
hosting choices. See the "Deferred" table in [TASKS.md](TASKS.md).
