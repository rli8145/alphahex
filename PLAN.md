# AlphaHex engine audit and improvement plan

Independent review on 2026-12-05, based on `19d41d3` on `docs/engine-audit-plan`. The engine and bot source match the original audit baseline at `6c3145a`. This review changes only this plan. The existing [architecture](docs/ARCHITECTURE.md), [rules](docs/RULES.md), [training](docs/TRAINING.md), [evaluation](docs/EVALUATION.md), and [API](docs/API.md) documents describe the current implementation and earlier proposals. Use this plan for implementation priorities where they differ.

**Execution:** milestones in [ROADMAP.md](ROADMAP.md). Implementable tasks with sizes, dependencies and acceptance criteria in [TASKS.md](TASKS.md).

## 0. TL;DR

**Goal (owner decision): a reliable 1v1 engine and a strong, fair NN-MCTS bot that we can play and watch locally at a responsive move budget.** The heuristic bot is a stepping stone. It's the default and fallback until the NN-MCTS bot clearly beats it, then it leaves the play path (Phase 6). Until then, the strongest *verified* agent is the default.

**Where things stand:** no NN-MCTS agent exists yet. No checkpoint compatible with the current 95-feature encoder has been trained, so the website, simulator and every baseline run heuristic-only MCTS. Historical training gates accepted candidates on results as thin as 1–1 over 2 games. The current 20-game gate accepts an equal-strength candidate about half the time.

1. **Fix two demonstrated gameplay failures first.** The bot can prune a guaranteed winning road even with its near-win budget. Longest Road can count a route through an opponent's settlement and retain an award below five segments.
2. **Make strength measurable.** Use one game runner, independent environment and bot randomness, exact replays, and seat-swapped seed pairs. Track unfinished games as truncations. Preserve a playable legacy agent and build a cheap, fair heuristic challenger.
3. **Make search earn its cost.** Compare greedy play, shallow chance-aware lookahead, and corrected MCTS at the same local wall-clock budget. Current search freezes chance outcomes and scores internal moves from the wrong player's perspective.
4. **Freeze rules and observations before collecting training data.** Enforce the decided 19-card bank and define the 1v1 resource-visibility rule. Keep unplayed development cards private. Pilot neural models after the baseline is reproducible.
5. **Make local play responsive early.** Start with replay playback and a per-move deadline. Live spectator analysis and neural training can follow independently. Production deployment remains deferred.

## 1. What exists today

| Layer | Current behavior |
| --- | --- |
| Engine | Pure-Python two-player variant with snake setup, 15 VP, a discard threshold of more than nine, friendly robber, bundled discard and Road Building choices, and an unlimited bank. Six smoke checks cover basic flows. |
| Bot | The factory exposes `mcts` and accepts `optimal` as an alias. Default 4 iterations / rollout depth 6 / branch limit 6 are phase-adjusted. The default bot is heuristic in this checkout. |
| Neural artifacts | The configured live file is absent. The 26 NN JSON files inspected across the archive, legacy package path and local training history all have 87 inputs and include duplicate copies. The current encoder has 95 inputs and 522 policy labels. |
| Trainer | Self-play and candidate evaluation have separate game loops. Local data contains 12 games tagged with the current 95-feature/rule version. No compatible, serving-ready checkpoint was found. |
| Web | Human is seat 0. A bot-step call already advances the acting seat. No replay viewer or bot selection exists. The UI relies on compound legal actions and uses both serialized hands to display bank counts. |
| Deployment | Current bundle excludes checkpoint paths. Local play should identify the actual model or heuristic that made each decision. |

## 2. Baseline evaluation

### 2.1 Strength and latency from the original audit

These figures came from the earlier scratch-script audit. The 12-game results are exploratory, and the performance figures still need a reproducible workload.

| Measurement | Historical result | Interpretation |
| --- | --- | --- |
| Default heuristic vs random | 12–0 across 6 seat-swapped pairs | Clear separation within this small sample. Random is a floor. |
| Heuristic 12/5/8 vs 4/6/6 | 4–8 across 6 seat-swapped pairs, about 2× the move time | Iterations, rollout depth, branch limit, and time all varied. This leaves the effect of more iterations unresolved. |
| Default decision latency | Mean 1.64 s, p95 6.3 s, max 9.5 s | The existing bot needs an explicit deadline, especially during setup and robber decisions. |
| NN decision latency | Mean 3.39 s, p95 9.1 s, max 29.4 s at 4/6/6 | Timing used a random-initialized network. NN strength remains unmeasured. |
| Throughput | ~35 self-play games/hour on 11 workers, 3 of 12 games capped | Measure true outcomes and label truncation before increasing volume. |
| Engine timing | ~0.3 ms per transition, ~30 microseconds per clone, ~0.78 s per seeded board | Recheck on named fixtures before assigning speedup targets. |
| Hot paths | Occupancy-related legality 56% cumulative, feature extraction 53% cumulative | These profiles overlap. A speedup in legality can also reduce feature cost. |

### 2.2 Independently checked in this review

| Check | Result |
| --- | --- |
| `python -m catan_engine.validation` | Six smoke checks passed under Python 3.12.3. |
| Random legal games, seeds 0–7, 300-half-turn cap | 5,930 actions without a duplicate action key, empty legal set, negative hand, or piece-count failure. Three games reached the target and five hit the cap. Distinct keys can still represent equivalent choices. |
| MAIN candidate retention | A trade-only fixture dropped legal `END_TURN` and kept six trades. In a target-4 fixture, a fifth road on edge 15 immediately won, but all 11 retained candidates were Year of Plenty actions. |
| Setup tree depth | A seeded first settlement with the default configuration expanded 16 nodes to depth 2. At four actual iterations and at least four root candidates, each simulation can still be spent expanding a different root child. |
| Longest Road | Seed 0, hex 0 loop plus edge 27 as a spur, with an opponent settlement at node 18, scored 7 instead of 6. The incumbent also retained the award after its route shrank to three segments with nobody else qualifying. |
| Training entry points and artifacts | Confirmed 95 inputs / 522 labels, the absent live checkpoint, CUDA detection, and `--eval-report` passing a keyword absent from the callee's signature. Long training and new head-to-head strength tests remain unverified. |

## 3. Correctness audit

### 3.1 Rules and transition regressions

| ID | Finding and recommendation | Regression cases |
| --- | --- | --- |
| R1 | Enforce the decided 19-card bank. In this variant, every resource card is in one of the two hands or in the bank. Derive bank supply from conservation first, with a field in the observation for clients. Aggregate demand per resource across the full roll before paying either player. A shortage shared by several players pays nobody for that resource. A sole recipient gets up to the available supply. | Same resource on multiple matching hexes, cities, mixed shortages, sole-recipient partial payout, robber protection, empty trade receive pile, and Year of Plenty with zero, one, or two cards available. Choose and document the one-card Year of Plenty rule before implementation. Test setup payouts, costs, discards, and direct transfers for conservation. |
| R4 | Canonicalize Year of Plenty as an unordered multiset. The current UI already matches picks by multiset. Accept legacy pair order at the transition boundary or decode it in the versioned replay reader. | Same-resource pair needs two cards in stock. Swapped different-resource order resolves identically. Empty supply produces a stable legal-action set. |
| R5 | Fix road traversal and awards separately. A blocked node can be an endpoint. A DFS started there currently travels through it again after returning around a loop. Stop on every arrival at a blocker, including a return to the start. Clear the award when nobody qualifies, transfer to a qualifying longer challenger, and preserve a qualifying incumbent on a tie. | Branch, loop, loop plus spur at a blocker, split road, below-five incumbent, no-incumbent tie, qualifying incumbent tie and transfer. Compare to an independent small-graph trail oracle before caching. |
| R6 | Keep pre-roll development cards and friendly robber as separate variant decisions. The official FAQ allows eligible development cards before the roll. Adding that choice affects phases, legal actions, timing, policy masks and UI. The current friendly rule protects any adjacent low-VP player, including the mover. | Protected beside unprotected player, own low-VP hex, and a robber remaining on a hex as a player's protection changes. |
| R8 | The dormant `pending_road_building` branch can force the remaining roads or end the entire turn when no road is legal. Preserve today's one-road option, then return to MAIN. Start with internal search factorization. | Zero, one and two remaining pieces, second edge made legal by the first, optional stop without ending the turn, awards during the action, and winning before or after the final road. |
| R9 | Make terminal checks respect the turn owner. `current_player` temporarily points to the discarder, while `apply_action` checks the action's player after every transition. This is preventive: no current path lets a non-turn-owner gain VP, because discards only remove cards. It matters once rules expand (e.g. pre-roll dev cards). | A non-turn-owner's discard, terminal transition on an own-turn VP draw or award, and same-seat continuations. Distinguish turn owner from chooser when needed. |

The official rules are used here for the bank shortage and award cases. Variant rules remain versioned alongside the engine. [CATAN rulebook](https://www.catan.com/sites/default/files/2025-03/CN3081%20CATAN%E2%80%93The%20Game%20Rulebook%20secure%20%281%29.pdf#page=6), [CATAN FAQ](https://www.catan.com/faq/catan).

### 3.2 Actions, randomness and exact replay

- Separate a legal **decision** from its **resolved outcome**. Resolve dice, steals (including Knight) and development-card draws in one engine transition interface used by the runner and search. Require an explicit randomness source for unresolved chance, or a validated outcome for replay and fixtures. The current no-RNG fallback starts a fresh generator from the same seed per call. The dice override path also evaluates its random default eagerly.
- A replay needs a versioned initial board and rules snapshot and resolved events. Record roll totals, stolen resources and private dev draws, or retain the initial private deck in the archive. Both steal handlers currently sample a resource even though the resulting log records it. Dice logging alone is insufficient. Store a private archival replay and generate player-specific views for normal play.
- Reconstruct a game with search disabled. Check equality at each step through setup, a seven with two discards, both kinds of steal, a development-card purchase and a win. Preserve a legacy reader or identify old logs as summary-only. Keep game truncation in result metadata.

### 3.3 Search correctness and tactical quality

| ID | Code finding | Better first step |
| --- | --- | --- |
| S1 | In [`mcts_bot.py`](packages/catan_bots/mcts_bot.py#L211), expansion passes the root player into child candidate ordering, and PUCT maximizes the root reward everywhere. Changing backup alone leaves the wrong mover's candidate scores. | Rank actions and build priors for the actual chooser. Keep root-relative Q and select with `Q` for the root and `1-Q` for the opponent, or use a consistent actor-relative convention. Derive the chooser from the decision, including snake setup and out-of-turn discards. Test opponent blocks and consecutive actions by one seat. |
| S2 | Retained snapshots freeze chance. Dice, resource steals, Knight steals and dev draws all need handling. | Use the engine's chance distribution, sampled on traversals with distinct observed outcomes as children. Use exact expectation for small chance branches when cheap. Use 2d6 weights by default, the optional balanced-dice law when enabled, resource multiplicity for steals, and remaining card counts for draws. Test expected values and repeatable sampling. |
| S3 | API, simulator and trainer pass true state. The current features include opponent total VP and hand composition. The deck feature is size only, while deck order leaks through previews and full state access. | Use observation-only features and search. Construct hypothetical states from information available to each chooser. See section 5.1. |
| S4 | Fixed type ordering can fill the cap with trades or dev variants and drop wins or `END_TURN`. Appending `END_TURN` at the bottom still leaves it unvisited in a tiny search. | Detect guaranteed wins first. Explicitly score legal `END_TURN` before deepening, reserve tactical coverage, and widen remaining moves by merit. A favorable random draw is a chance branch. |
| S5 / S7 | The expand-all-first loop gives many actions one rollout each. MAIN heuristic priors are uniform after pruning, so expansion inherits the candidate order. The unvisited Q of 0.5 is effectively dormant because selection happens after children have been expanded. | Measure a strong greedy or shallow baseline, then allow expansion and revisits to compete. Tune first-play urgency and widening after inspecting visits, root coverage and strength. |
| S6 | Discard always sacrifices lumber and brick first. This can ruin a near-term road or settlement plan. | Score retained hands against feasible builds, ports, production scarcity and discard risk. Search a small diverse set of good bundles before trying a learned discard policy. |

The fast baseline should also value an opening pair's resource coverage and number diversity, prioritize roads toward viable settlement sites, and value trades by the follow-up builds they enable. Compare each change to a frozen agent.

## 4. Training pipeline audit

- **Policy data.** The trainer saves normalized label-level distributions, sometimes derived from priors, and trains on one label. Road Building collapses choices sharing a first edge. Discard has a generic label and is excluded from current self-play position recording. Rebuild targets from canonical legal action IDs and actual visits, with the legal mask and target provenance. Store explicit teacher targets for heuristic imitation. Older label aggregates cannot recover individual visits after a collision.
- **Value data.** Distant positions are dominated by VP-margin shaping and the current runner turns caps into VP-leader wins. Train on actual outcomes first with BCE-with-logits. Keep margin as an optional auxiliary target. Mask the value loss on cap-truncated games and report the missing-outcome rate. Measure Brier score and calibration against a simple visible-VP-and-production baseline on whole held-out games and boards.
- **Replay ingestion.** A malformed JSONL line can discard the replay set. Schema checks rely on feature length and an optional rule tag. Validate records individually, count rejected rows and quarantine mismatched artifacts. Begin with a bounded, game-indexed recent window and atomic writes. Use binary shards if measured ingestion cost or memory warrants them. Split train, validation and evaluation by game and board suite.
- **Promotion.** The existing gate accepts ties using VP margin, checks crashes but omits illegal actions, and skips incumbent comparison when bootstrapping. Fix `--eval-report` and have every promotion use section 8, including the first serving model. Retain the incumbent on an inconclusive result.
- **Compatibility.** Validate encoder, action encoding, rules, information policy, and model format independently. Save ordered feature and action schemas, validate tensor shapes and finite values, and record the checkpoint digest and inference backend. Same-length legacy models need an explicit migration or rejection.

## 5. Model and information design

### 5.1 Information policy (decided)

The agent may use facts the human can obtain under the same variant. Exact tracking requires a public per-type ledger including discard composition, or public exact bank counts plus conservation and one's own hand. The current UI displays discard composition in its action log and computes bank counts from both hands. The official FAQ specifies face-down resource hands and restricts when players can count supply, so always-exact tracking is an AlphaHex variant choice. [CATAN FAQ](https://www.catan.com/faq/catan).

**AlphaHex contract (decided by the owner: the bot may count the opponent's resources but never sees their dev cards):** explicitly make resource counts by type public to both seats. Show those counts or a public ledger in the local UI. If hidden composition is preferred later, hide exact bank counts too and model plausible hands consistent with public events. Give that mode its own rules and observation version.

The observation needs topology and buildings, rules, phase, turn owner and chooser, setup and pending actions, awards, relevant dice history, own old/new dev cards, opponent dev counts and acquisition timing, and public played cards by type. Exclude opponent dev identities, hidden VP, deck order and the environment seed. Derive the unseen pool from the original deck composition minus own old/new and both players' played cards. Sample opponent old/new slots and remaining cards **without replacement**. Uniform sampling is a baseline belief and can be refined using observed play.

Start with one consistent hidden world per simulation and aggregate root estimates. Keep private outcomes visible only to the seats that learned them, and query opponent policies on the opponent's observation. Separate perfect-information searches can exploit future draws or give a chooser different moves on worlds it cannot distinguish. If that materially changes decisions, compare information-set tree search with shared statistics for indistinguishable observations and legal-action availability. Test two states with the same observation and different true dev identities and decks. With the same agent seed and fixed budget, the decisions and search statistics should match. [Cowling, Powley and Whitehouse](https://eprints.whiterose.ac.uk/id/eprint/75048/1/CowlingPowleyWhitehouse2012.pdf#page=2).

### 5.2 Neural experiments after the heuristic baseline

1. **Separate value and policy experiments.** Start with an observation-only value baseline and a small shared scorer over legal actions. Feed it action type, features of the touched nodes, edges or hexes, and global context. A flat spatial MLP is another baseline. Try a graph encoder after an equal-time comparison. Position IDs are consistent across layouts, but aggregate inputs offer little evidence about which site is best on the current board.
2. **Mask legal actions during inference and training.** Use soft cross-entropy on actual visit counts from a verified teacher. Use full legal action IDs or conditional scores for compound choices. Keep phase and pending context. Apply symmetry after verifying transformations of ports, robber, pending positions, legal moves and targets. Twelve transforms give correlated views of one position.
3. **Pilot before scaling.** Generate a small versioned dataset, then compare policy-only, value-only, heuristic search, blends and neural search. Let learning curves and equal-time arena results determine volume. In KataGo's playout-cap randomization, cheap moves increase completed games, and full-search positions are recorded for training. The deep searches yield the strongest policy targets. [Wu, Accelerating Self-Play Learning in Go](https://arxiv.org/pdf/1902.10565#page=4).
4. **Keep fixed challengers.** Evaluate against earlier champions and a frozen fair heuristic under the same rules to catch narrow self-play gains. Retain a playable baseline independent of model availability.

## 6. Performance bottlenecks and architectural weaknesses

| Order | Change to try | Regression and measurement |
| --- | --- | --- |
| 1 | Build occupancy maps once per move-generation or analysis pass. Precompute immutable geometry, adjacency and static production. Consider reachable-edge and settlement-frontier generation after profiling. | The board has a mutable robber location and shares topology dictionaries across clones. Keep dynamic robber and occupancy out of shared board caches. Measure across setup, MAIN, robber and discard. |
| 2 | Share the transition logic across checked public inputs and an internal path for actions generated from that same state. Add a search clone without copied history. Freeze data before sharing it. | Player sets and configuration are mutable. Test clone isolation, serialized loading, and checked/fast transition equality with fixed outcomes. Measure replay logging separately. |
| 3 | Use cheap scores before successor evaluation. Reuse evaluated deterministic successors. Invalidate Longest Road for roads and blockers, and Largest Army for knight changes. | Caching a sampled successor by action would recreate S2. Cache distributions or key by resolved outcome. Correct award behavior before caching. |
| 4 | Factor compound moves internally. Validate discards by count and hand bounds and generate promising bundles directly. Score Road Building as first edge and conditional continuation, then emit the legal compound action. | Preserve the web's atomic discard and road-pair contracts. Merge different road orders only if legal and state and events agree. Any public sub-actions require versioned legal actions, policy, replay and UI. |
| 5 | Precompute neighboring hex pairs in the generator and cache initial boards per suite or worker. Try constructive generation if initialization still dominates. | The generator selects layouts by a balance score and consumes the same RNG for ports. Changing it alters seeded layouts and may change strategy. Version it and compare production, ports and openings on frozen boards. |
| 6 | Profile CPU inference and worker scaling after simplifying features. Compare single-worker, multi-worker and batched inference with controlled thread counts. | Measure p95/p99, simulations and games/hour. GPU batching can trade throughput for queue delay. Treat 10× engine speed and 5,000 games/hour as unvalidated projections. Consider a native core only if updated profiles justify it. |

Use differential tests for behavior intended to agree and golden fixtures for bank, award and replay changes. Exercise the simulator, trainer and API with historical serialized states. Legacy unlimited-bank states can exceed 19 of a resource, so read them under their original rules or migrate them explicitly by version.

## 7. Watching and playing locally

- **First deliverable:** a step-through viewer for versioned arena replays using the existing board and player panels. Local spectator mode can see both hands. Human play uses the normal player view. Replay playback can verify setup, robber, trades and award bookkeeping early.
- **Then add live local play and watch mode.** Select per-seat agents through a local registry and pin the model/config for each match. The reusable `MCTSBot` stores mutable `last_policy_distribution` and can reload mid-game. Use per-decision telemetry for canonical actions, visits, priors and Q. The current label histogram cannot supply these details. Describe Q as a search estimate until it is calibrated.
- Start with an approximately 1.5 s local budget, measured end-to-end including legal generation and initial ranking. Compute a legal fallback before expensive work, check deadlines inside long loops and track overshoot by phase. Keep fixed-simulation runs for deterministic regression. Offer difficulty settings once the arena shows what each budget buys.

## 8. Evaluation framework

The [evaluation companion](docs/EVALUATION.md) contains the original proposal. Apply these protocol corrections before promoting agents.

1. **One runner and registry.** Share transitions, observations, logging, caps and outcomes across simulator, trainer, arena and local web. In strict evaluation, record agent crashes, illegal moves and empty nonterminal legal sets as failures. Report legal deadline fallback separately. Preserve existing bot aliases.
2. **Pair boards and chance inputs deliberately.** Swap agents on the same board and starting seat. Split initial-state randomness, dice, steals and each agent's search RNG. Couple dice by roll ordinal or turn identity because total action index shifts with trades or builds. Use a separate common variate for weighted steals. Mirrored games can share the initial deck while diverging on who buys and when. Test that search draws leave environment streams untouched. Measure variance before claiming common random numbers reduce sample size.
3. **Use the seed pair as the statistical unit.** Report score (wins plus half draws), win/draw/loss, truncations, errors, latency by phase and VP margin. Predeclare cap-as-draw scoring, show genuinely finished games separately, and flag candidates that increase caps. Start with a fixed-sample paired analysis. Validate any sequential test's error rates under the actual protocol. Plain game-level Wilson intervals and independent-game SPRT do not handle correlated, draw-heavy pairs.
4. **Set benchmark sizes from measured variance.** Start with a pilot panel of random, current heuristic, improved greedy and corrected search. Compare at equal wall time on the same hardware, and vary only simulations when estimating their effect. Use development seeds to iterate and fresh held-out seeds to confirm. Prespecify a practical strength margin and sample size for promotion. A confidence interval that straddles the predeclared pass threshold stays inconclusive.
5. **Record enough to reproduce results.** Save engine/rules/observation versions, agent settings and digests, seed/seat assignment, stop reason, latency, reached depth, coverage and replay IDs. Compare against the strongest fair baseline before relying on Elo or head-to-head wins against older agents.

## 9. Ranked improvement backlog

Impact is measured against the goal of a strong, fair NN-MCTS bot you can play and watch. Difficulty: S (≤1 day), M (days), L (1–2+ weeks). Risk: chance of breaking behavior or wasting effort. IDs refer to sections 3–7.

| Rank | Work | Impact | Difficulty | Risk | Phase | Why now |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Correctness fixes with focused tests: keep guaranteed wins and legal `END_TURN` in candidates (S4), fix Longest Road traversal and award clearing (R5), fix `--eval-report`, run the suite in CI | H | S | L | 0 | Reproduced failures directly affect play and measurement |
| 2 | Shared game runner + minimal arena, split environment and agent RNG, exact versioned replays (3.2, 8) | H | M | L | 1 | Makes strength claims and regressions reproducible |
| 3 | Step-through replay viewer showing both hands (7) | H | S–M | L | 1 | First way to actually watch bots play. Also checks rules visually |
| 4 | 19-card bank (R1) and the fair observation contract (S3, 5.1): bots receive observations only | H | M | M | 2 | Defines the game every contender and all training data use |
| 5 | Better fast heuristic (S6, opening/road/trade valuation), proven-bottleneck speedups (section 6, rows 1–3), per-move deadline (7) | H | M | M | 2 | A responsive playable agent and a credible baseline to beat |
| 6 | Chooser-correct and chance-correct search (S1, S2, S5/S7). Compare greedy, shallow lookahead and MCTS at equal time | H | M | M | 3 | Establishes what search buys at the same latency |
| 7 | Live watch mode with per-seat agents and search telemetry (7). Further profile-driven speedups (section 6, rows 4–6) | M | M | L–M | 3–5 | Better diagnosis and local play |
| 8 | Neural pilot: observation-only value baseline, legal-action scorer, clean visit targets, versioned promotion (4, 5.2) | H | L | M | 4 | The route to the NN-MCTS goal, once baselines are trustworthy |
| 9 | Scale self-play and training on the local PC (GPU learner, CPU actors) once the pilot shows gains | H | M–L | M | 4 | Volume only after demonstrated benefit |
| 10 | Remove the heuristic from the play path (11.4) | M | S | M | 6 | Your end state, gated on measured strength |

## 10. Phased implementation plan

| Phase | Ship | Exit evidence |
| --- | --- | --- |
| 0. Correctness | Add targeted tests, fix rank-1 issues, and run the suite in CI. | The bot takes the guaranteed road win and considers legal END_TURN. Award and loop fixtures pass. `--eval-report` reaches checkpoint validation and reports successfully using a test checkpoint. |
| 1. Measurable play | Add the strict runner, registry, RNG split, replay version, pilot arena and simple playback. Capture the historical baseline separately from final rules. | Fixed-simulation runs reproduce outcome records, varying agent RNG consumption preserves the environment chance schedule, and replay reconstructs a full game without invoking an agent. |
| 2. Stable variant and fast baseline | Implement the 19-card bank and fair observation contract, then optimize and ship a deadline-aware heuristic. Rebaseline contenders under the same rules. | Invariants, hidden-information fixtures and compatibility cases pass. The default plays complete games with zero illegal moves or crashes and measured latency and overshoot within the local budget. |
| 3. Stronger search | Compare greedy, shallow lookahead and MCTS with chooser-correct and chance-correct decisions. Add local analysis as needed. | Tactical tests pass. Promote a challenger when held-out paired results improve at equal time and meet latency and cap criteria. Keep the strongest measured baseline otherwise. |
| 4. Neural pilot | Train and compare observation-only policy/value models with the strongest fair baseline and prior champions. | A compatible model shows repeatable improvement on a fresh paired suite at the same budget and across phases. Confirm calibration before labeling estimates as win probabilities. |
| 5. Local play and watch | Make the strongest verified agent easy to play and watch. Pin model identity when used. Keep the heuristic as the tested fallback until Phase 6. | Play and replay complete representative games with setup, discards, robber, development cards and endgame. The default meets the strength and responsiveness criteria above. |
| 6. Heuristic sunset | Make NN-MCTS the only playing bot. Remove the heuristic evaluator, heuristic priors and blending from the play path, along with `train_mcts.py` and the heuristic weights handling. | All of these: NN-MCTS beats the strongest heuristic by a predeclared margin (target about 70% score, roughly +150 Elo) on a fresh held-out paired suite at the local budget. The pure-NN leaf evaluation is at least as strong as any heuristic blend. Two consecutive promotions show no regression against earlier champions. |

## 11. Decisions

### 11.1 Bank limit: decided, yes

Use 19 cards of each resource with the aggregate shortage rules in R1. Land it before final baselines and training-data generation. Decide on pre-roll dev cards separately.

### 11.2 Information: decided, fair bot with human parity

The bot only uses information a player can know. It may count the opponent's resources but never sees their dev cards. Implement this as the explicit open-resource variant in section 5.1: publish the same resource information to both players, and keep unplayed development cards, hidden VP and future draws private.

### 11.3 Hosting: deferred

Local play, reproducible evaluation and CPU serving cost take priority. Revisit model packaging, server-authoritative state, public responses and request budgets together if public deployment returns to scope. Keep replay/test chance inputs separate from normal play as part of engine correctness.

### 11.4 Heuristic after sunset: open

Your stated end state is that the heuristic version dies and only NN-MCTS remains. Until Phase 6 the heuristic is the baseline, the default if it's the strongest verified agent, and the fallback. After Phase 6 it leaves the play path. Still to decide: (a) keep a frozen copy outside the play path as an evaluation yardstick (recommended, so future NN changes can still be checked against a fixed reference), or (b) delete it entirely and measure only against random, greedy and earlier NN champions.

### 11.5 Compute: your PC with a GTX 1660 Super

The planned networks are small, so the 1660 Super (6 GB, CUDA detected in this review) is ample for the learner. CPU self-play is the expected bottleneck. Profile the learner and actors on the local PC before setting worker count or batch size. Report end-to-end throughput and latency for CPU inference and any GPU batching pilot. Hardware availability alone cannot establish how much training is feasible or how quickly strength improves.

## Appendix: reproducing the review checks

- Run the existing smoke checks from the repo root with packages on the Python import path. For the random probe, initialize seeds 0 through 7, choose uniformly from the legal moves, and use a single `Random(seed)` per game for choices and engine outcomes to reproduce the current behavior. Inspect the true engine winner before the 300-half-turn cutoff, without simulator VP adjudication.
- For the winning-road fixture, use seed 0, a target of 4, and a simple five-edge path. Player 0 has a settlement at the first node, the first four roads, a hidden VP, a playable Year of Plenty, and one lumber plus one brick. Compare the legal fifth road's terminal result with the candidates retained by the default near-win budget.
- For the depth probe, instrument `_Node.add_child` for the first setup decision, with board seed 0, starting seat 0, bot RNG seed 0 and the default heuristic-only configuration. Count expansions and parent links. For Longest Road, test the seed-0 loop and spur in section 2.2, then independently assert that an incumbent below five with no qualifier loses the award.
