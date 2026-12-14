# Tasks

The work in [PLAN.md](PLAN.md), split into implementable tasks. Each task is
sized to land as **one branch / one PR** with its own tests. For sequencing and
milestones, see [ROADMAP.md](ROADMAP.md). For lane ownership and how to run several agents in parallel, see [docs/WORKSTREAMS.md](docs/WORKSTREAMS.md) and [AGENTS.md](AGENTS.md).

**Status:** mark a task done by prefixing its ID with ✅ (e.g. `✅ T0.4`) in the PR that completes it. Mark it in progress with 🚧. Use GitHub issues instead if you've set them up.

**Size:** S ≈ ≤1 focused day · M ≈ 2–4 days · L ≈ 1–2 weeks. Estimates are
for a single developer and exclude unattended training compute.
**Refs** point to PLAN.md sections and finding IDs (R = rules, S = search).

Conventions for every task:
- Tests come with the change. Nothing merges with a red suite.
- Behavior changes that affect strength get an arena comparison against the frozen `legacy` agent once T1.6 exists.
- Rules, observation, replay and checkpoint formats carry versions, and a version bump comes with a migration or rejection path.

---

## Phase 0: Correctness and safety net

| ID | Task | Size | Depends on | Refs | Done when |
| --- | --- | --- | --- | --- | --- |
| ✅ T0.1 | **Test harness + CI.** Add a `tests/` directory, a `dev` extra with pytest, and a GitHub Actions workflow running pytest and `catan_engine.validation` on every push and PR. Leave the existing Vercel workflow alone | S | - | 9 #1 | CI runs and is green on the branch |
| ✅ T0.2 | **Port smoke checks and add invariants.** Turn the six `validation.py` checks into pytest tests. Add random-game invariants over a fixed seed set: no negative hands or pieces, no empty legal set before game over, no duplicate action keys, every legal action applies, true outcome vs cap recorded | S | T0.1 | 2.2 | Invariant suite passes on ≥8 seeds with a 300-half-turn cap |
| ✅ T0.3 | **Freeze a `legacy` agent.** Snapshot today's `MCTSBot` behavior (code copy or pinned module) so later changes can be compared with the original | S | T0.1 | 0 #2 | `legacy` plays a full game and its decisions match `6c3145a` on a fixed seed |
| ✅ T0.4 | **Fix Longest Road traversal.** Stop at an opponent-blocked node on *every* arrival, including a return to the start node. Add an independent small-graph trail oracle | M | T0.1 | R5 | Seed-0 hex-0 loop + edge-27 spur with an opponent at node 18 scores 6, and the oracle agrees on branch, loop and split cases |
| ✅ T0.5 | **Fix Longest Road award rules.** Clear the award when nobody qualifies. A longer qualifying challenger takes it, and a qualifying incumbent keeps it on a tie | S | T0.4 | R5 | Shrink-to-3 fixture clears the award. Tie and transfer fixtures pass |
| ✅ T0.6 | **Keep winning moves and END_TURN in candidates.** Detect guaranteed immediate wins among deterministic legal actions and always keep them. Always score legal `END_TURN`. Reserve per-type coverage so no single type (trades, Year of Plenty) fills the cap | M | T0.3 | S4 | Target-4 fixture plays the winning road. Trade-only fixture keeps `END_TURN`. `legacy` comparison recorded |
| ✅ T0.7 | **Fix `--eval-report`.** Remove the bad keyword and add a test using a tiny generated checkpoint | S | T0.1 | 4, B1 | `--eval-report` runs end to end in a test |
| ✅ T0.8 | **Repo hygiene.** Delete the stale tracked `packages/bots/catan_bots/` (archived copies live in `checkpoints/`) | S | - | 1 | Nothing references the old path |
| ✅ T0.9 | **Preventive turn-owner terminal check.** Win checks use the turn owner, distinct from the chooser (e.g. a discarder) | S | T0.2 | R9 | Discard and own-turn VP-draw fixtures pass |

## Phase 1: Measurable play and first watching

| ID | Task | Size | Depends on | Refs | Done when |
| --- | --- | --- | --- | --- | --- |
| ✅ T1.1 | **Agent registry.** `create_agent(spec)` for `random`, `greedy`, `legacy`, `heuristic:…`, and later `nn:…`. Keep the `mcts` / `optimal` aliases. Each match pins agent config and model identity | S–M | T0.3 | 7, 8 #1 | Simulator builds agents only through the registry, and in-memory model overrides exist for the trainers. (Orchestrator ruling 2026-12-06: trainer and API migration moved to T1.5) |
| ✅ T1.2 | **Chance interface and RNG split.** One transition interface resolves dice, steals (incl. Knight) and dev draws from an explicit chance source or a validated resolved outcome. Use separate streams for initial state, dice (by roll ordinal), steals, draws, and each agent's search. Remove the no-RNG fallback and the eager dice default | M | T0.2 | 3.2, 8 #2 | Varying agent RNG consumption leaves the environment chance schedule unchanged (test) |
| ✅ T1.3 | **Versioned replay format.** Initial board/rules snapshot plus resolved events (roll totals, stolen resources, private draws), as a private archival replay with player-specific views. A legacy reader marks old logs summary-only | M | T1.2 | 3.2 | Replays written by the runner validate against the schema |
| ✅ T1.4 | **Replay reconstruction test.** Rebuild full games with agents disabled and check state equality at every step: setup, a 7 with two discards, both steal kinds, a dev purchase, a win | S–M | T1.3 | 3.2 | Test passes on several seeds |
| ✅ T1.5 | **Shared strict game runner.** One loop for simulator, trainer self-play and evaluation, and the arena. It records crashes, illegal moves and empty legal sets as failures, caps as truncation (never VP-leader wins), stop reason, and per-decision latency by phase | M | T1.1, T1.2 | 8 #1 | `simulator.py`, both trainer loops and the API use it, and construct agents through the T1.1 registry. Duplicate loops deleted |
| ✅ T1.6 | **Minimal arena CLI.** Seat-swapped seed pairs on dev and held-out suites, process pool, JSONL per game plus a summary: score, W/D/L, truncations, errors, latency by phase, VP margin, paired analysis. Records engine/rules/observation versions, agent digests, seeds and replay IDs | M | T1.5, T1.3 | 8 | One command produces a reproducible report. Same config gives the same outcomes at fixed simulations |
| ✅ T1.7 | **Replay viewer (local web).** API endpoint reconstructs states from a replay, and the web page steps through it (slider, play/pause, speed) using `Board` / `PlayerPanel` with both hands visible | M | T1.3 | 7 | Any arena replay can be opened and watched to the end |
| ✅ T1.8 | **Pilot baseline report.** Run `random`, `legacy`, current heuristic and `greedy` at fixed simulations and equal time. Measure per-pair variance to size later benchmarks | S + compute | T1.6 | 2.1, 8 #4 | Report committed under `docs/` with variance estimates |

## Phase 2: Stable variant and fast baseline

| ID | Task | Size | Depends on | Refs | Done when |
| --- | --- | --- | --- | --- | --- |
| ✅ T2.1 | **19-card bank.** Bank supply derived from conservation. Aggregate demand per resource across the whole roll. A shortage shared by several players pays nobody, and a sole recipient gets what's left. Trades and Year of Plenty are limited by stock. Decide and document the one-card Year of Plenty rule. Rules version bump | M | T1.2 | R1, 11.1 | All R1 regression cases pass. Conservation holds across setup, costs, discards and transfers |
| ✅ T2.2 | **Canonical Year of Plenty.** Unordered multiset actions. Legacy ordered pairs are accepted at the boundary or decoded by the replay reader | S | T2.1 | R4 | Swapped orders resolve identically. Stable legal set under empty supply |
| ✅ T2.3 | **Fair observation contract.** Observation includes topology, buildings, phase, turn owner and chooser, pending actions, awards, opponent resources by type, bank counts, dev counts with acquisition timing, and played cards. It excludes opponent dev identities, hidden VP, deck order and the environment seed. Versioned | M | T2.1 | 5.1, 11.2 | Schema test plus a leak test: no hidden field is reachable from the observation |
| ✅ T2.4 | **UI parity.** The local web shows the opponent's resource counts (or a public ledger) and bank counts from the observation | S | T2.3 | 5.1 | The human sees the same resource info the bot gets |
| ✅ T2.5 | **Observation-only bots + determinizer.** Remove the `_state` backdoor everywhere. Build hypothetical states by sampling opponent dev slots and the remaining deck without replacement from the unseen pool | M–L | T2.3 | S3, 5.1 | Two true states with the same observation give identical decisions and search stats for a fixed seed and budget |
| ✅ T2.6 | **Performance pass 1.** Occupancy maps once per generation/analysis pass. Precomputed geometry, adjacency and static production (dynamic robber and occupancy kept out of shared caches). Checked public transition vs internal fast path. History-free search clone | M | T0.2, T1.2 | 6 rows 1–2 | Differential tests (checked == fast) pass. Named benchmark fixtures (setup, MAIN, robber, discard) show measured speedups |
| ✅ T2.7 | **Performance pass 2.** Cheap scores before successor evaluation. Reuse deterministic successors (keyed by resolved outcome). Award caching with invalidation | M | T2.6, T0.5 | 6 row 3 | Benchmarks improve. No change in fixed-simulation decisions vs pass 1 |
| ✅ T2.8 | **Improved heuristic.** Discard by retained-hand value (S6). Opening resource coverage and number diversity. Roads toward viable sites. Trades valued by the builds they enable | M | T1.6, T2.5 | S6, 3.3 | Each change shows a paired-arena gain over its predecessor or is reverted |
| ✅ T2.9 | **Per-move deadline.** Compute a legal fallback first, check the deadline inside long loops, track overshoot by phase. Fixed-simulation mode stays for regression runs | S–M | T0.3 (mechanism). Tune budgets after T2.6 | 7 | Full games at a 1.5 s budget with p95 within budget and overshoot reported |
| ✅ T2.10 | **Rebaseline under final rules.** Re-run the pilot panel under bank + observation rules, kept separate from the historical baseline | S + compute | T2.1–T2.9 | 2.1 | Report committed |

## Phase 3: Stronger search and live watching

| ID | Task | Size | Depends on | Refs | Done when |
| --- | --- | --- | --- | --- | --- |
| ✅ T3.1 | **Chooser-correct search.** Candidates and priors come from the actual chooser, derived from the decision (including snake setup and out-of-turn discards). Root-relative Q, selected as Q for the root and 1−Q for the opponent | M | T0.6. Rebase onto T2.5 when it lands (same lane) | S1 | Opponent-block and consecutive-same-seat fixtures pass |
| ✅ T3.2 | **Chance-correct search.** Chance outcomes as distinct children: 2d6 weights (or the balanced-dice law), steal multiplicity, unseen-pool draws. Exact expectation when the branch is small | M | T1.2, T2.5 | S2 | Expected-value and repeatable-sampling tests pass. No frozen outcomes |
| ✅ T3.3 | **Expansion and selection.** Revisits compete with expansion, first-play urgency, widening by merit. Telemetry for visits, root coverage and depth | M | T3.1, T3.2 | S5/S7 | Telemetry shows depth > 1 at the local budget. Arena result recorded. Evidence: depth > 1 is with `widen=1`, opt-in and off by default pending T3.5 (no gain measured); see docs/EVALUATION.md, T3.3 |
| ✅ T3.4 | **Greedy and shallow chance-aware lookahead agents** | S–M | T3.2 | 3.3 | Both registered and arena-tested |
| ✅ T3.5 | **Equal-time search comparison.** Greedy vs shallow vs corrected MCTS vs improved heuristic on held-out paired seeds. Promote the winner as default | S + compute | T3.3, T3.4, T2.9 | 10 Phase 3 | Default chosen from the report. Latency and cap criteria met |
| ✅ T3.6 | **Per-decision telemetry API.** Canonical actions, visits, priors, Q (labelled "search estimate"), depth. No shared mutable `last_policy_distribution`, and no model reload mid-match | S | T3.3 | 7 | `/games/bot-step` returns analysis for the pinned agent |
| ✅ T3.7 | **Live watch mode (local web).** Per-seat agent picker, both hands, play/pause/step/speed, analysis side panel | M | T3.6, T1.1 | 7 | Watch any two registered agents play a full game with analysis |

## Phase 4: Neural pilot and training

| ID | Task | Size | Depends on | Refs | Done when |
| --- | --- | --- | --- | --- | --- |
| ✅ T4.1 | **Training data schema.** Canonical legal action IDs, legal mask, actual visit counts, target provenance, outcome with truncation mask. Per-record validation with rejected-row counts. Game-indexed recent window with atomic writes. Train/val/eval split by game and board suite | M | T1.5, T2.3 | 4 | Writer and reader round-trip. Corrupt rows are quarantined, not silently dropped |
| ✅ T4.2 | **Checkpoint compatibility.** Ordered feature and action schemas, rules/observation/format versions, digest, inference backend, shape and finite checks. Same-length legacy models are rejected | S | T4.1 | 4 | Loading a legacy 87-input or mismatched checkpoint fails loudly |
| ✅ T4.3 | **Observation-only value baseline.** BCE-with-logits on real outcomes (caps masked), optional margin auxiliary. Brier score and calibration vs a visible-VP + production logistic baseline on held-out games | M | T4.1 | 4, 5.2 #1 | Report shows calibration. Beats the simple baseline or the reason is documented |
| ✅ T4.4 | **Legal-action scorer policy.** Action type + touched node/edge/hex features + global context, legal-masked soft cross-entropy on visit counts, conditional scoring for compound actions. Flat spatial MLP as comparison | L | T4.1 | 5.2 #1–2 | Top-1 agreement and loss on held-out games reported for both |
| ✅ T4.5 | **Symmetry transforms.** 12 board symmetries with tests covering ports, robber, pending positions, legal moves and targets | M | T4.1 | 5.2 #2 | Transform tests pass. Augmentation is optional in training |
| ✅ T4.6 | **Pilot dataset and comparison.** Small versioned dataset (heuristic-imitation teacher targets). Compare policy-only, value-only, heuristic search, blends and neural search at equal time | M–L + compute | T4.3, T4.4, T3.5 | 5.2 #3 | Learning curves and equal-time arena results decide whether to scale |
| ✅ T4.7 | **Self-play loop rework.** Neural leaf evaluation, playout-cap randomization, promotion via the PLAN.md section 8 paired protocol (including the first model), incumbent retained on inconclusive results | L | T4.6, T4.2 | 4, 5.2 #3 | One full cycle runs unattended and produces a promotion decision with a report |
| ✅ T4.8 | **Local compute profiling.** GPU learner (GTX 1660 Super) plus CPU actors. Compare CPU vs batched GPU inference, and pick worker counts and batch sizes by end-to-end games/hour and latency | S–M | T4.7 | 11.5 | Chosen settings documented with measurements |
| ✅ T4.9 | **Scale training.** Run the loop until promotions stall. Track strength against fixed challengers (earlier champions, frozen heuristic) | ongoing | T4.8 | 5.2 #4 | NN-MCTS shows repeatable improvement on a fresh paired suite |

## Phase 5: Local play and watch

| ID | Task | Size | Depends on | Refs | Done when |
| --- | --- | --- | --- | --- | --- |
| 🚧 T5.1 | **Play the strongest agent locally.** The web default is the strongest verified agent, with a difficulty picker (time per move). `/bots/version` reports the pinned agent and model. Heuristic stays as the fallback | S–M | T3.7, T4.9 | 10 Phase 5 | You can play NN-MCTS locally at chosen difficulty |
| T5.2 | **Representative-game QA.** Play and replay complete games covering setup, discards, robber, dev cards and endgame. File and fix issues | S | T5.1 | 10 Phase 5 | Checklist complete |

## Phase 6: Heuristic sunset

| ID | Task | Size | Depends on | Refs | Done when |
| --- | --- | --- | --- | --- | --- |
| T6.1 | **Sunset gate run.** Fresh held-out paired suite at the local budget: NN-MCTS vs strongest heuristic (target about 70% score), pure-NN leaf vs blends, last two promotions vs earlier champions | S + compute | T4.9 | 10 Phase 6 | All three criteria met (report committed) |
| T6.2 | **Remove the heuristic from play.** Delete the heuristic evaluator, priors, blending, `train_mcts.py` and weights handling from the play path. Per the 11.4 decision, either move a frozen copy to an eval-only baseline module or delete it | S–M | T6.1 | 11.4 | Play path is NN-MCTS only. Tests and arena still run |
| T6.3 | **Docs refresh.** Update README, ARCHITECTURE, TRAINING and EVALUATION to the final design | S | T6.2 | - | Docs match the code |

---

## Deferred (deployment track, unscheduled)

| ID | Task | Note |
| --- | --- | --- |
| D1 | Package a verified model for Vercel (artifact in bundle, numpy inference, cold start) | Revisit with hosting (11.3) |
| D2 | API hardening: ignore client chance payloads, cap `bot-match`, drop `user_id` from public history | The chance-payload part is covered by T1.2 locally |
| D3 | Server-authoritative game sessions with secret RNG | Needed only for public play |
| D4 | Request budgets / always-on bot server | Hosting decision |
