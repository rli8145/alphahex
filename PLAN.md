# AlphaHex engine audit and improvement plan

Audit date: 2026-12-05. Audited commit: `6c3145a` (main). Branch: `docs/engine-audit-plan`.
No code was changed for this audit. Every number below was measured on this
machine (12 logical CPUs, Python 3.12, PyTorch 2.10) with throwaway scripts kept
outside the repo.

Companion docs: [Architecture](docs/ARCHITECTURE.md) · [Rules](docs/RULES.md) ·
[Training](docs/TRAINING.md) · [Evaluation framework](docs/EVALUATION.md) · [API](docs/API.md)

---

## 0. TL;DR

1. **No NN-MCTS agent exists yet.** No checkpoint compatible with the current
   95-feature encoder was ever produced. The last run stopped mid-way through
   cycle 1. Even a serving-ready checkpoint would never reach production: the
   live NN file is gitignored and listed in `.vercelignore`. **The website, the
   simulator and every "baseline" run heuristic-only MCTS.** You haven't seen
   the NN play because there's nothing to watch yet.
2. **The "MCTS" is mostly a 1-ply heuristic.** At the production budget (4
   iterations, branch limit 6) the tree never grows past the root. The bot
   scores its top-4 heuristic candidates with one noisy rollout each. Tripling
   the budget (12 iterations) **didn't help: 4 wins / 8 losses** against the 4-iteration
   bot. Search isn't buying strength.
3. **Search correctness bugs:** opponent nodes are maximized for the root player
   (no perspective flip), dice and steal outcomes become fixed once a node is expanded,
   the bot reads hidden information (the opponent's hand, dev cards and the *order of the dev deck*),
   and MAIN-phase pruning drops `END_TURN` in ~31% of sampled positions. That forces
   builds or 4:1 trades. 26% of all self-play policy targets are `MARITIME_TRADE`.
4. **The network design can't learn what it's asked to.** The policy head
   predicts board-position labels (`BUILD_ROAD:edge:17`) from 95 aggregate
   features that contain no positions, on boards randomized every game. It trains
   on one argmax label even though full visit distributions are already
   saved. The value net learns from hidden information.
5. **It's slow.** Production decisions average 1.6 s (p95 6.3 s, max 9.5 s), and
   with an NN up to 29 s. 56% of search time is `occupied_nodes()` being rebuilt
   8.7 M times. Self-play produces ~35 games/hour. AlphaZero-style training needs
   10^4-10^5 games.
6. **The gate accepts noise.** Candidates were accepted on 1-1 over 2 games
   historically. The current 20-game rule accepts an equal-strength candidate
   about half the time.
7. **The server trusts the client.** Clients can post any state (50 ore), choose
   their own dice roll, and predict the RNG.

**Priority (decided 2026-12-05): build a strong, working bot first. Vercel deployment
and production hardening are deferred.** Everything in Phases 0-5 runs locally: the
API on `uvicorn`, the web client on Vite, and training on your PC.

**Recommended order:** (Phase 0) quick fixes → (1) arena + spectator mode so you can
*watch and measure* → (2) 10x engine speed → (3) correct search with hidden info →
(4) board-aware network and a real training loop → (5) play against it locally and
delete the heuristic. Deployment is a separate, deferred track (section 10, "Deferred").

"Serving budget" in this plan means the **local play budget**: the time per move the
bot gets when you play or watch it, initially about 1.5 s. Gating and evaluation use
this budget.

---

## 1. What exists today

| Layer | Reality |
| --- | --- |
| Engine | Clean, readable, mostly rules-correct (section 3). Pure Python, no caching, every compound choice enumerated as one action |
| Heuristic bot | `MCTSBot(use_value_network=False)`: hand-tuned `EvaluationWeights` + ~400 lines of tactical scoring. **This is what the website plays** |
| NN bot | Same `MCTSBot` with an NN. Leaf = 0.7 NN + 0.3 heuristic. Candidates are still pruned and ordered by the heuristic, and rollouts are still heuristic-greedy. **No usable checkpoint** |
| Trainer | Full loop (self-play, replay, SGD, two gates, history pool, CSV), but run for a total of 1 partial cycle on the current encoder |
| Archive | 13 legacy NN checkpoints (87 features) that can't load. One heuristic weight file accepted after 2 games and not deployed |
| Web | React client renders `legal_actions` from the API. Human is always seat 0. No bot-vs-bot or replay viewer |
| Deploy | Vercel serverless. NN and heuristic weight files are explicitly excluded from the bundle |

So **today the heuristics are the whole product.** The NN path is
scaffolding that has never produced a model.

---

## 2. Baseline evaluation

### 2.1 Strength (heuristic-only, 6 mirrored seed pairs = 12 games each)

| Match | Result | Wilson 95% CI | Avg VP (A-B) | Avg half-turns |
| --- | --- | --- | --- | --- |
| heuristic MCTS 4/6/6 (prod) vs random | **12-0** | 76%-100% | 15.1 - 2.6 | 109 |
| heuristic MCTS 12/5/8 (training budget) vs 4/6/6 | **4-8** (while using ~2x the time per move) | 14%-61% | 11.8 - 13.0 | 135 |
| NN-MCTS vs anything | **not measurable**: no compatible checkpoint | - | - | - |

Reading: the heuristic bot is clearly better than random, which is a low bar. More
search doesn't help (the point estimate is *worse*, within noise). That's what you'd
expect from a depth-1 tree with noisy rollouts and a fixed heuristic evaluator.
A real strength ladder needs the arena in Phase 1 and hundreds of games.

### 2.2 Speed and resources

| Measurement | Value |
| --- | --- |
| Engine throughput, random agents | ~4,800 actions/s |
| `apply_action` | ~0.3 ms (about half is `is_legal_action` regenerating all legal moves) |
| `GameState.clone` | ~30 us |
| Board generation (seeded) | **0.78 s average** (rejection sampling, up to 10k attempts) |
| Production decision (heuristic 4/6/6) | mean 1.64 s, p50 1.05 s, p95 6.3 s, max 9.5 s |
| With NN (H = 128) at 4/6/6 | mean 3.39 s, p95 9.1 s, **max 29.4 s** |
| With NN at 12/5/8 (training) | mean 4.05 s, p95 9.3 s, max 19.2 s |
| Slowest phases | setup settlement (5-16 s), robber (3.7-8.7 s): budget raised to 10-24 iterations |
| Peak traced memory per decision | 3-5 MB (memory isn't an issue. CPU time is) |
| Self-play throughput (offline profile, 11 workers) | 12 games / 1,236 s ≈ **35 games/hour** |
| SGD on 7,950 examples | ~2 s (training compute is negligible) |
| Self-play games hitting the 260 half-turn cap | 3/12 |

### 2.3 Where search time goes (cProfile, NN 12/5/8)

| Function | Share | Why |
| --- | --- | --- |
| `can_place_settlement` + `can_build_road` | 56% cumulative | Each call rebuilds `occupied_nodes()` (8.7 M calls) / `occupied_edges()`, inside 54-node and 72-edge loops |
| `extract_state_features` | 53% cumulative, 4.3 ms/call | Re-sweeps all nodes and edges for both players. No per-board precomputation |
| `calculate_longest_road` | ~8% | Exponential DFS from every node, run on every road, settlement and knight, and again in features and heuristics |
| `_candidate_actions` / `_action_values` | (driver) | Every rollout step applies *every* candidate action and evaluates heuristic + NN on each result |

---

## 3. Correctness audit

### 3.1 Rule compliance

The engine follows its 1v1 variant faithfully (15 VP, discard above 9, friendly
robber at 2 VP or less, snake setup, dev-card timing, ports, awards). The smoke
checks pass, and 40 random games ran with no negative resources, no negative pieces,
no deadlocks and no duplicate legal actions. Deviations, with full detail in
[docs/RULES.md](docs/RULES.md):

| ID | Finding | Severity |
| --- | --- | --- |
| R1 | Bank is unlimited. Hands reached 31 of one resource in random games. The web Bank panel shows `19 - held` clamped at 0, which disagrees with the engine. **Decided: enforce the 19-card limit** | Medium |
| R2 | Dev cards can't be played before rolling | Low |
| R4 | Year of Plenty enumerates ordered pairs (25 actions for 15 choices) | Low (search waste) |
| R5 | Longest road isn't set aside when the owner drops below 5 or ties | Low |
| R6 | Friendly-robber protection also restricts the *thief's* own hexes | Low (document or change) |
| R8 | `pending_road_building` is dead code | Low (reusable, see T2) |

### 3.2 Legal move generation

- Correct, but **branching is pathological**: up to **1,012** `DISCARD` actions
  and **216** `PLAY_ROAD_BUILDING` actions in one state. The road-building
  enumerator clones the state once per first edge.
- `is_legal_action` has a payload-ignoring special case for `ROLL_DICE`, so a
  forged `{"roll": 8}` is accepted and used. Verified.
- `apply_action(state, a)` without `rng` uses `Random(state.rng_seed)`. Every roll
  from the same state comes out the same (verified: always 7). It's a footgun for any
  caller that forgets the rng.
- The action log doesn't record dice values (only steals), so **games can't be
  replayed** from `action_log` + seed. The bot's search consumes the same rng
  stream, so you can't recover the rolls afterwards either.

### 3.3 Search / agent correctness

| ID | Finding | Evidence | Severity |
| --- | --- | --- | --- |
| S1 | **No perspective flip**: `_Node.player_id` is always the root player and PUCT maximizes the root's Q at opponent-to-move nodes, so the search assumes a cooperative opponent | `mcts_bot.py` `add_child` / `select_child` | High (latent at 4 iterations, live at higher budgets) |
| S2 | **Frozen chance outcomes**: a child's `state` snapshot (with its dice roll or stolen card) is reused on every later visit | `search_state = node.state.clone()` | High |
| S3 | **Hidden-information cheating**: the bot searches the true state, including the opponent's unplayed dev cards and the ordered dev deck (it knows what it'll draw). Features include `opp_total_vp`, which counts hidden VP cards. (The exact opponent *resource* hand is fine: in 1v1 it equals perfect card counting, see 5.1) | `observation["_state"]`, `extract_state_features` | High (fairness and transfer) |
| S4 | **END_TURN pruned** from MAIN candidates in **31%** of sampled states. In 86 of those 304 states the only candidates were maritime trades | priority-type walk in `_candidate_actions` | High |
| S5 | Depth-1 tree at production budget: iterations (4) are fewer than root candidates (6), so no node below the root is ever expanded | code path | High |
| S6 | Static discard policy: always dumps lumber/brick first, whatever you need | `_least_valuable_discard` | Medium |
| S7 | Unvisited children use Q = 0.5 (no first-play-urgency tuning). The final move is the most-visited child, with ties broken by one rollout's value | `select_child` | Medium |

### 3.4 Web vs training consistency

| Aspect | Web | Training / eval | Consistent? |
| --- | --- | --- | --- |
| Engine & legal moves | same Python engine; web only renders `legal_actions` | same | Yes (good: no JS rules) |
| Search budget | `MCTSBot()` = 4 / 6 / 6 | 12 / 5 / 8 | **No.** Checkpoints are gated at a budget they never serve at |
| NN availability | live file excluded from deploy | live file local | **No** |
| Heuristic weights | defaults (file excluded) | defaults (file absent locally too) | Yes, by accident |
| Information | bot gets full `_state` | full `_state` | Yes, but both cheat |
| Checkpoint compatibility | `input_size == 95` only | same | Weak: a reordered or redefined feature set with the same length would load silently. `feature_names` is saved but never compared |
| RNG | `Random(seed + len(log))`, predictable to the client | per-game `Random(seed)` shared by dice and search | Different, and neither separates environment and agent randomness |
| UI constants | discard warning hard-coded at 10 cards; bank capped at 19 | config `discard_limit = 9`; bank unlimited | Partially |

### 3.5 Server trust (details in [docs/API.md](docs/API.md#trust-model))

Tampered state accepted (verified: 50 ore). Client-chosen dice (verified).
Predictable RNG (verified). Hidden info in the payload. `bot-match` unbounded and
writing to disk. `/games/history` returns every user's `user_id`.

---

## 4. Training pipeline audit

### 4.1 Self-play

- Volume: 12 games/cycle at ~35 games/hour. Each cycle trains on ~5k fresh plus
  3k replayed positions. That's far too little data for a 522-way policy head,
  and the replay buffer reparses the whole 51 MB JSONL every cycle.
- Search quality: targets come from 12-iteration depth-1 searches (support 4.5
  actions, max visit share 0.57). That's a weak teacher, and it's mostly heuristic
  priors re-labelled.
- The first cycle bootstraps from a *random-init* network that gets 70% weight
  in leaf values. Early data is guided by noise.
- Exploration: temperature 1 for 60 half-turns and Dirichlet(0.3, eps 0.25) over
  only 6-8 heuristic-pruned candidates. Moves outside the pruned set are never
  explored, so the policy can never learn them.

### 4.2 Network architecture

- `95 -> tanh(128) -> {value 1, policy 522}`. Every input is a hand-crafted
  aggregate. Several are duplicates (`own_expansion` and `own_settlement_potential`
  both count the same spots). There's **no spatial input**, so the exact-position
  policy head can only learn board-independent label frequencies. On randomized
  boards that's close to useless as a prior.
- Policy labels collide: `PLAY_ROAD_BUILDING` is labeled by its first edge only.
  Year of Plenty uses ordered pairs. Discard has no labels and isn't trained.
- The value net mostly re-learns the heuristic. It can blend features, but it
  can't see anything the heuristic doesn't already compute.

### 4.3 Losses and targets

| Item | Current | Problem | Recommendation |
| --- | --- | --- | --- |
| Value loss | MSE on sigmoid output | weak gradients near 0/1 | BCE with logits (or tanh + MSE on [-1, 1]) |
| Value target | outcome blended with VP margin; far positions are about 90% margin | rewards VP racing, not winning; biased | game outcome z (draw = 0.5); optional auxiliary margin head |
| Policy target | one argmax label | throws away the stored visit distribution | soft cross-entropy on full visit counts (already in JSONL) |
| Policy weight | 0.15 | policy barely trained | ~1.0 (AlphaZero uses equal weights) |
| Replay sampling | priority by closeness, late game and "accepted" flags, no importance correction | biased toward late and close positions | uniform over a sliding window of recent games |

### 4.4 Hyperparameters

lr 0.015 (AdamW) for 4 epochs, decayed 0.995/cycle. c_puct 1.35 with Q in [0, 1].
Unvisited Q = 0.5. Eval at most 20 games. History eval 2 games (informational only).
Since no run got past cycle 1, there's no evidence to tune any of these.
Reset them with the new design (section 5).

### 4.5 Convergence evidence

- Current encoder (v2): 1 cycle, never evaluated.
- Legacy runs (87 features): 29 + 11 logged cycles. **18 of 40 were "accepted"**, many
  on 1-1 or 2-0 over 2 games, or 3-3 / 4-2 over 6. Post-training total loss stayed flat
  across cycles (0.18-0.33 in one run, 0.46-0.53 in the other). Neither run shows evidence of
  improving playing strength.

### 4.6 Bugs

- `--eval-report` crashes: `main()` passes `mirrored=True` to `build_eval_report()`,
  which doesn't accept it. Verified with `inspect.signature`.
- `_load_replay_examples` swallows all exceptions and returns `[]`, so a corrupt
  line silently disables replay.

---

## 5. Should we change the model and how it's trained? Yes

Recommended target design, in priority order:

1. **Fix the search before training anything** (S1-S5). A network trained against a
   cooperative-opponent, cheating, END_TURN-pruned teacher learns the wrong game.
2. **Observation-only inputs plus determinized search**, following the information
   policy in [section 5.1](#51-information-policy-decided). The bot sees the opponent's
   exact resource hand, since in 1v1 that's perfect card counting. It never sees their
   dev-card identities or the deck order. Search samples only those hidden parts
   (4-8 determinizations, then aggregate visits).
3. **Board-aware encoder.** Per-node (owner, building, pips per resource, port
   type), per-edge (road owner), per-hex (resource, number, robber), plus
   global scalars (keep the current 95 features as extra inputs for a warm start).
   About 1-1.2k inputs → MLP 256-256 with residuals, or a small GNN over the hex graph.
   Small enough for CPU serving (~0.3-0.5 M parameters).
4. **Policy over legal actions only** (masked softmax). Fix the label space
   (unordered YoP, road building and discard as sequential sub-decisions, see T2).
5. **AlphaZero-style leaf evaluation.** Replace heuristic rollouts and the 0.7/0.3
   blend with the NN value once it's calibrated. Use explicit chance nodes for dice
   (11 outcomes, probability-weighted). Use NN-prior progressive widening instead of
   heuristic pruning, plus FPU reduction.
6. **Symmetry augmentation.** The hex board has 12 symmetries (6 rotations × mirror).
   Permuting node, edge and hex indices gives about 12x data for free.
7. **Warm start, then RL.** Distill heuristic-MCTS games into the new network
   (supervised, a few thousand games, cheap once the engine is fast). Then switch
   to self-play with playout-cap randomization (KataGo): many fast searches for
   policy targets, a few deep ones for value targets.
8. **A real loop.** Actors write games to a binary (npz/parquet) sliding-window buffer.
   The learner trains continuously. Snapshot every N steps. Gate by SPRT through the
   arena *at the serving budget*. Track Elo vs frozen baselines.

### 5.1 Information policy (decided)

**Rule:** the bot may use anything a careful human player at the table could know,
including perfect memory and card counting. It may not use anything it would have
to peek at.

In 1v1 Catan every resource movement is visible to both players. Production comes from
public dice and buildings. Building costs, maritime trades, year of plenty, monopoly and
discards are announced. On a steal, both players know the card, because it either comes
out of your hand or goes into it. So **perfect counting of the opponent's resource hand
is exact.** The only real secrets are the opponent's unplayed dev cards and the deck order.

| Information | Bot may use? | How |
| --- | --- | --- |
| Board, buildings, roads, robber, ports, dice history | Yes | public |
| Own resources and dev cards (incl. bought-this-turn) | Yes | own hand |
| **Opponent resources, by type** | **Yes** | equals perfect card counting in 1v1. The observation exposes it directly, documented as derived info |
| Opponent dev-card **count**, and how many were bought this turn | Yes | public (you see them buy) |
| Opponent **played** dev cards (knights, monopoly, YoP, road building) | Yes | public |
| Opponent **unplayed** dev-card identities, including VP cards | **No** | sampled in search from the unseen pool |
| Opponent total VP | **No** | use visible VP. Hidden VP cards are inferred only from the unseen pool |
| Dev deck order / next draw | **No** | in search, the deck is reshuffled from the unseen pool on each determinization |
| RNG seed / future dice | **No** | the environment RNG is hidden from agents (A6) |

Unseen pool = the 25-card composition minus own cards (held and played), minus the
opponent's played cards. The opponent's hidden hand and the remaining deck are both
drawn from it.

Implementation consequences:
- `create_observation` becomes the only thing bots receive. The `_state` backdoor is
  removed, and search builds determinized `GameState`s from an observation.
- Features drop `opp_total_vp`, `opp_dev_cards` by type and `dev_card_deck` order.
  They keep the opponent's resources by type, and add an expected hidden-VP term
  (opp hidden cards × VP share of the unseen pool).
- **UI parity (recommended):** show the human the bot's exact resource hand, or a card
  tracker. The bot has that information, so the human should too. Only the bot's dev-card
  identities stay hidden.
- Determinization is needed only for dev cards, so it's cheap. Most positions have
  0-2 hidden cards.

Target throughput after Phase 2 + 5 (estimate, to be confirmed):
~0.5 ms per simulation (fast engine, vectorized features, batched NN) × 100
simulations ≈ 50 ms/move, ~8 s/game/core, **~5,000 games/hour on 11 cores** vs 35
today.

---

## 6. Performance bottlenecks and architectural weaknesses

### 6.1 Bottlenecks and wasted work

| ID | Problem | Fix | Expected gain |
| --- | --- | --- | --- |
| P1a | `occupied_nodes()` / `occupied_edges()` rebuilt per call (8.7 M calls) | maintain `node_owner[54]` / `edge_owner[72]` arrays (or bitmasks) in `GameState`, updated on placement | 3-5x on legal-move gen and features |
| P1b | `apply_action` re-validates by regenerating every legal move | `apply_action(..., validate=False)` for trusted internal callers. Keep validation at the API | ~2x per step |
| P1c | `clone()` copies `action_log`, round-trips `GameConfig` through dicts, re-normalizes `PlayerState` in `__post_init__` | share immutable config. Fast-path clone. No log in search (or a persistent linked log) | 2-3x clone |
| P1d | Longest road: exponential DFS from every node for both players on every build | recompute only for affected players, and only on a road/settlement/knight that can change it. Cache per state | 5-10% |
| P1e | Feature extraction 4.3 ms: repeated sweeps, `_matrix_to_list` per call in the non-torch path | per-board static tables (node pips, ports, adjacency arrays) cached by board. numpy-vectorized features. numpy inference (numpy is already a dependency but unused) | 10x+ on features |
| P1f | Rollout steps apply *every* candidate and evaluate it | goes away with NN leaf evaluation. Until then, cache child states between candidate scoring and expansion | large |
| P1g | Board generation 0.78 s (rejection sampling) | constructive generation: place numbers with backtracking under the adjacency constraints | 50-100x. Faster `/games/new` and self-play startup |
| P1h | Compound actions enumerated (1,012 discards, 216 road-building pairs) | sequential sub-decisions (T2) | branching ÷100 in those states |
| P1i | Replay buffer reparses a 51 MB JSONL each cycle | binary shards with fixed-size arrays | seconds → ms |
| P1j | (later) Python ceiling | if still CPU-bound after P1a-P1h: engine core in Rust (PyO3) or numba bitboards | 10-50x more |

### 6.2 Architectural weaknesses

| ID | Weakness | Recommendation |
| --- | --- | --- |
| A1 | Stateless server trusts client state, RNG and roll | Server-side sessions (Postgres row per game: state + secret RNG seed). Client receives observation + legal actions only. Strip client payloads for `ROLL_DICE` / `STEAL` |
| A2 | Decision cost unbounded inside a serverless request | iteration *and* wall-clock budget (e.g. 1.5 s). NN in numpy. Warm instance or a small always-on worker if needed |
| A3 | Model artifact never deployed | versioned checkpoint artifact (small npz/JSON committed under `models/`, or fetched from object storage by digest at cold start), with an encoder hash check |
| A4 | Heuristic logic duplicated (`_settlement_spots`, `_node_score`, pip tables in 4 places across `mcts_bot.py` / `value_network.py`) | one `catan_engine.analysis` module shared by features and baselines |
| A5 | No tests, no CI tests. `validation.py` smoke only. Deploy workflow runs on every push to main | pytest (unit, property-based random-game invariants, differential old-vs-new engine, golden replays). CI must pass before deploy |
| A6 | One RNG shared by environment and agents | separate streams: needed for common-random-number evaluation and exact replays |
| A7 | Stale tracked `packages/bots/catan_bots/*.json` (old layout) | delete (archived copies already live in `checkpoints/`) |
| A8 | `replay.py` writes to a CWD-relative path (read-only on Vercel). `/games/bot-match` unbounded | cap or disable in production. Configurable data dir |
| A9 | Encoder compatibility checked by length only | store and compare `encoder_version` + feature/label name hashes |

---

## 7. Watching the NN-MCTS play

There's no way to watch a bot-vs-bot game today. The simulator writes JSON
replays nobody can view, and the replays can't be faithfully reconstructed
(no dice values). There's also no NN to watch yet (section 0). The plan delivers
**watching first**, so every later phase can be checked by eye as well as by numbers.

### 7.1 Live spectator mode (Phase 1, small)

- API: `POST /games/bot-step` gains an optional `bot` spec (`heuristic`,
  `nn:ckpt=live,sims=200`, `random`, ...). It already moves for whichever seat is
  to play, so bot-vs-bot needs no other server change. Add `analysis` to the
  response: top-k candidates with visits, priors, Q, and the NN value of the root.
  `MCTSBot` already records `last_policy_distribution`.
- Web: a **"Watch" mode** next to "New game". Pick a bot per seat, reveal both
  hands, play / pause / step / speed slider, and show a side panel with the bot's
  candidate moves and win-probability estimate after each move. That last part is how
  you judge "how good" by eye: you see *why* it played the move.
- Local first: train → `uvicorn` locally → Watch "NN vs heuristic". Production
  deployment is deferred.

### 7.2 Replay viewer (Phase 1, small to medium)

- Engine: write the rolled value into the `ROLL_DICE` log payload (server-side only,
  never trusted from clients). With the seed (board + deck) and the steal results
  already logged, a game becomes exactly replayable.
- `GET /replays/{id}/states?from=k&to=m` reconstructs states server-side. The web
  replay page reuses `Board` / `PlayerPanel` with a step slider.
- The arena saves every game as a replay, so you can sort a 400-game run by
  "biggest upset" or "longest game" and watch those.

### 7.3 Play against it

Once a checkpoint passes the gates: a difficulty picker in the normal game
(heuristic / NN @ 100 sims / NN @ 400 sims) and `/bots/version` showing the active model.

---

## 8. Evaluation framework

Full spec: [docs/EVALUATION.md](docs/EVALUATION.md). In short: a shared agent
registry (`random`, `greedy`, `heuristic:…`, `nn:…`, `policy:…`, `value:…`), a fixed
seed suite, mirrored pairs with common random numbers, round-robin / gauntlet /
SPRT modes, Elo with bootstrap CIs, latency and health metrics, JSONL + replay output.
The trainer's gate calls the same SPRT code. Sample sizes: ~200 games to detect
60% vs 50%, ~780 for 55%.

---

## 9. Ranked improvement backlog

Impact: H/M/L on the end goal (a strong NN-only bot that you can watch and play).
Difficulty: S (≤1 day), M (days), L (1-2+ weeks). Risk: chance of breaking behavior
or wasted effort. Priority = impact first, then lower difficulty and risk.

Ranked for the current priority: **bot strength first, deployment deferred.**

| Rank | ID | Improvement | Impact | Difficulty | Risk | Phase |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | E1 | Arena + agent registry + CRN + replays with dice (docs/EVALUATION.md) | H | M | L | 1 |
| 2 | W1 | Spectator mode (local): per-seat bot choice, reveal hands, step controls, search-analysis panel | H | S-M | L | 1 |
| 3 | S4 | Always keep `END_TURN` (and never prune to trades-only). Dedupe YoP | H | S | L | 0 |
| 4 | T0 | pytest suite + CI that runs it (rules, invariants, differential engine tests) | H | M | L | 0-2 |
| 5 | P1a-c | Incremental occupancy, `validate=False` in search, fast clone, no log in search | H | M | M | 2 |
| 6 | S1/S2 | Perspective-correct backup. Chance nodes for dice. Re-sampled steals | H | M | M | 3 |
| 7 | N1 | Board-aware encoder + legal-action masked policy + soft visit targets + BCE value | H | M-L | M | 4 |
| 8 | T1 | Training loop rework: binary buffer, uniform window, SPRT gate at the local play budget, Elo tracking, warm start from heuristic distillation | H | M | M | 4 |
| 9 | S3 | Observation-only features + dev-card determinization (policy in 5.1). Smaller than first estimated, since resources are countable | H | M | M | 3 |
| 10 | N2 | NN leaf eval (drop rollouts and the 0.7/0.3 blend), NN-prior progressive widening, FPU | H | M | M | 4 |
| 11 | P1e | Vectorized features with per-board static tables | M-H | M | L | 2 |
| 12 | T2 | Sequential sub-decisions for road building (reuse `pending_road_building`) and discard. Web UI flows updated | M-H | M | M | 2-3 |
| 13 | R1 | **Decided: enforce the 19-card bank.** Standard shortage rule: if the bank can't pay every player owed a resource, nobody gets it, unless only one player is owed. YoP and maritime trades are limited to what the bank holds. Bank counts go in state, observation and the web Bank panel. **Must land before any Phase 4 training data is generated** | M | S | L | 2 |
| 14 | B1 | Fix `--eval-report` crash | M | S | L | 0 |
| 15 | L1 | Local model loading: time-budgeted search, encoder-hash check (A9), a local-only bot selector (`/bots/version` reports which model is loaded) | M | S | L | 3-5 |
| 16 | P1g | Constructive board generator (0.78 s → ms). Speeds self-play startup | M | S | L | 2 |
| 17 | N3 | 12-fold symmetry augmentation | M | M | L | 4 |
| 18 | S6 | Learned/searched discard (falls out of T2 + NN) | M | S | L | 4 |
| 19 | A4/A7 | Dedupe heuristic helpers. Delete stale `packages/bots/` | L-M | S | L | 0-4 |
| 20 | P1d | Incremental longest road | L-M | S-M | L | 2 |
| 21 | P1j | Rust/numba engine core | H (throughput) | L | M | later, only if needed |
| 22 | H1 | Remove heuristic evaluator, `train_mcts.py`, heuristic priors | M (simplicity) | S | M | 5 |

**Deferred (deployment track, not scheduled):**

| ID | Improvement | Why deferred |
| --- | --- | --- |
| D1 | Ship the model to Vercel: versioned artifact in the bundle, numpy inference, cold-start loading | Not needed to build or play the bot locally |
| A0 | API hardening: ignore client `roll` payload, cap `bot-match`, drop `user_id` from public history | Only matters for public play. (The `roll` fix is free once the RNG split (A6) lands in Phase 1) |
| A1 | Server-side game sessions with secret RNG | Same |
| A2 | Serverless time limits / always-on bot server | Hosting decision (11.3) deferred |
| A8 | Read-only-FS-safe replay paths | Same |

---

## 10. Phased implementation plan

Each phase ends with a measurable exit criterion. Nothing merges to `main` without
tests passing. All work happens on branches.

### Phase 0: Quick fixes and safety net (1-2 days)
- B1 (`--eval-report`), S4 (keep END_TURN, unordered YoP), A7 (delete stale dir),
  A9 (store and compare encoder hash).
- `tests/` with pytest: port `validation.py` checks, add random-game invariant tests
  (no negative resources or pieces, every legal action applies, game terminates).
  Add a CI workflow that runs tests on every push and PR.
- **Exit:** CI green. The heuristic bot re-baselined (S4 changes its play).

### Phase 1: See and measure (about 1 week)
- E1 arena (`catan_eval`), agent registry, CRN RNG split (A6), dice values recorded in the log.
- W1 spectator mode + 7.2 replay viewer.
- Baseline report: round robin of `random`, `greedy`, `heuristic@4`, `heuristic@12`, 100 mirrored pairs each.
- **Exit:** one command produces a report with Elo ± CI, and any game in it can be watched in the browser.

### Phase 2: 10x engine (1-2 weeks)
- P1a-c, P1e, P1g, P1d, T2 (sequential road building / discard), R1 (bank limit).
- Differential tests: old engine vs new engine on 1,000 random games give identical
  legal-action sets and states (except where T2 and R1 intentionally change rules).
- **Exit:** ≥10x faster `get_legal_actions` + `apply_action` + features on the profiling
  workload. Heuristic bot decision p95 < 1 s locally at the current budget.

### Phase 3: Correct search (1-2 weeks)
- S1 perspective, S2 chance nodes, S7 FPU, time-budgeted search.
- S3 per the information policy in 5.1: bots receive only `create_observation` (which
  now includes the opponent's resources by type and bank counts). Remove the `_state`
  backdoor. Search determinizes opponent dev cards and deck order from the unseen pool.
  Add a test that asserts no agent code path can reach the true opponent dev cards or
  the deck order.
- **Exit:** the arena shows the new search at equal wall time ≥ the old one (or the
  reason it isn't is understood). More iterations now help monotonically
  (heuristic@12 > heuristic@4 with significance).

### Phase 4: The real NN (2-4 weeks, mostly compute)
- N1 encoder and network, policy over legal actions, soft targets, BCE value. N3 augmentation.
- Warm start: distill ~5-10k heuristic-search games. Then T1 self-play loop with
  N2 leaf evaluation and SPRT gating at the serving budget.
- Hardware: your PC with a **GTX 1660 Super** (6 GB VRAM, CUDA works: PyTorch already
  detects it) as the learner. Self-play actors run on the 11 spare CPU threads. To make
  the GPU useful for self-play as well, run many games per actor process (e.g. 32-64)
  and batch their NN leaf evaluations into one GPU call. Otherwise do actor inference
  on CPU with numpy. See 11.5.
- **Exit:** NN-MCTS beats heuristic-MCTS at equal wall time with **≥65% over ≥200
  mirrored games** (SPRT accept), with no illegal actions or crashes. Value head
  Brier score beats a VP-difference logistic baseline on held-out games.

### Phase 5: Play it locally, then sunset the heuristics
- L1: the local web app plays the NN by default, with a difficulty picker (sims or
  time per move). Watch mode supports NN vs NN, NN vs heuristic, and NN vs older champions.
- **Exit:** you've played and watched it and are happy with it, and the criteria below hold.

Turn the heuristic off only when **all** of these hold:
1. NN-MCTS ≥ +150 Elo over heuristic-MCTS at the local play budget (≈70% score), confirmed on a fresh seed suite.
2. The pure-NN leaf (no heuristic blend, no heuristic pruning, no heuristic rollouts) is at least as strong as any blend.
3. Two consecutive accepted generations show no regression vs the champion.

Then delete `EvaluationWeights`, the tactical scorers, `_heuristic_priors`,
`train_mcts.py`, `mcts_weights.json` handling and the `heuristic` fallback in
the bot factory. Two options for the arena baseline:
- **(a, recommended)** freeze a tiny copy of today's heuristic bot under `catan_eval/baselines/` as a fixed yardstick, never used as the playing bot.
- **(b)** delete it entirely and measure only against `random`, `greedy` and past NN champions.

---

## 11. Decisions

### 11.1 Bank limit: decided, yes
Enforce the 19-card bank (R1, backlog rank 20). It lands in Phase 2, before any
Phase 4 training data exists. Pre-roll dev cards (R2) stay optional and undecided.

### 11.2 Information: decided, fair bot with card counting
The bot only uses information a player could know. It can count the opponent's
resources (exact in 1v1). It can't see their unplayed dev cards, hidden VP or the deck
order. Full policy in [5.1](#51-information-policy-decided). Recommended follow-on: show
the human the bot's resource hand too, so both sides have the same information.

### 11.3 Hosting: deferred
**Decision (2026-12-05):** not now. Getting a good bot working locally comes first.
The explanation below is kept for when deployment comes back.

**Today (Vercel serverless):** each bot move is a separate HTTP request. Vercel starts
(or reuses) a short-lived Python instance, runs the search, returns, and may shut the
instance down. Consequences:
- **Time limit per request.** The function is killed if a move takes too long
  (seconds to about a minute, depending on plan and config). The search has to stop
  at a fixed budget.
- **Cold starts.** A fresh instance must import Python and load the model before thinking.
- **Nothing persists between moves.** The search tree is thrown away after every move,
  so it can't keep thinking during your turn or reuse last move's analysis. Game state
  has to live in the client (today) or a database (A1).
- **Modest, shared CPU, no GPU.**
- Free or cheap, and zero maintenance.

**Alternative (small always-on server):** one process that stays running, such as a
$5-20/month VM or container host, or your own PC for local play. The model stays loaded.
The bot can think longer per move, *ponder* during your turn, reuse its search tree
between moves, and keep games in memory. Costs: money, plus keeping a server up
(deploys, restarts, monitoring).

**Middle ground:** keep the website on Vercel and point only the bot endpoint at the
always-on server when it exists.

**Recommendation (when revisited):** stay on Vercel with a ~1.5 s budget and numpy
inference, and measure strength at that budget with the arena. Add an always-on bot
server only if a "hard" difficulty needs more thinking time than serverless allows.
Local watching and training run on your PC regardless.

### 11.4 Heuristic after sunset: open
(a) a frozen evaluation-only baseline (recommended), or (b) full deletion. See Phase 5.

### 11.5 Compute: decided, GTX 1660 Super
That's enough for this project. The planned network has ~0.3-0.5 M parameters. A
1660 Super (6 GB, ~5 TFLOPS FP32, no tensor cores) trains it in seconds to minutes per
cycle, and a training epoch over 100k+ positions is trivial. The real bottleneck is
**CPU self-play**, which is why Phase 2 (10x engine) comes before Phase 4.
Plan for:
- Learner on the GPU (PyTorch with CUDA, already installed and detected).
- 11 CPU actor processes. GPU-batched leaf evaluation across many concurrent games per
  actor if NN inference becomes the actor bottleneck.
- Use FP32 (FP16 gains on Turing without tensor cores are small and not worth the risk).
- Local play can use either GPU or CPU inference. A future Vercel deployment would need CPU/numpy.

---

## Appendix: how the numbers were produced

- Engine micro-benchmarks: 20 random-agent games plus cProfile over 5 games.
- Decision latency: `MCTSBot` vs a random opponent for 120 half-turns per config.
  NN runs used a random-init 95→128 network (timing only).
- Strength: process pool (11 workers), 6 board seeds × 2 seat assignments per match, max 300/260 half-turns.
- Correctness: `catan_engine.validation`, 40 random games with invariant checks, forged-roll and
  no-rng roll checks, API tampering through `fastapi.testclient`, and the pruning check over 976 sampled MAIN states.
- Training history: `data/training/logs/train.out.log`, `leaderboard.json`, `selfplay.jsonl` (217 games, 6 encoder/rule versions; 12 games on the current one).
