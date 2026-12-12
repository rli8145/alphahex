# Architecture

How the pieces of AlphaHex fit together, as implemented on `main` at commit
`6c3145a`. For the rule variant itself see [RULES.md](RULES.md); for the
training loop see [TRAINING.md](TRAINING.md). For the audit findings and the
improvement roadmap see [../PLAN.md](../PLAN.md).

## Repository map

```text
packages/
  catan_engine/      Pure-Python rules engine (no third-party deps)
    actions.py         Phase / ActionType enums, Action dataclass, action_key()
    board.py           Hex/Node/Edge/Port model, randomized board generator + validator
    state.py           GameConfig, PlayerState, GameState (+ clone / to_dict / from_dict)
    rules.py           get_legal_actions(), is_legal_action(), apply_action()  <- the core
    robber.py          friendly-robber protection, steal targets
    scoring.py         VP, longest road (DFS), largest army, award updates
    dice.py            normal dice + optional "balanced" anti-streak dice
    dev_cards.py       25-card deck, helpers
    observation.py     seat observations and sampling consistent hidden worlds
    simulator.py       run_game / run_many_games CLI (agent vs agent)
    replay.py          JSON replay files under data/replays/
    validation.py      deterministic rule smoke checks (python -m catan_engine.validation)
  catan_bots/        Agents and trainers
    base.py            Bot ABC, create_bot("mcts")
    mcts_bot.py        MCTSBot: PUCT search + heuristic evaluator + optional NN
    value_network.py   95-feature encoder, 1-hidden-layer value/policy net, JSON (de)serialization
    train_mcts_nn.py   self-play -> replay buffer -> SGD -> gated acceptance
    train_mcts.py      evolutionary tuning of the heuristic EvaluationWeights
  catan_api/         FastAPI backend (stateless; client round-trips full GameState)
    routes_games.py    /games/new, /games/action, /games/bot-step, /games/bot-match, /games/history
    routes_bots.py     /bots, /bots/version
    routes_replays.py  /replays, /replays/{file}
    auth.py, db.py     optional Supabase JWT auth + Postgres game history
api/index.py         Vercel serverless entrypoint (strips the /api prefix)
web/                 React 18 + Vite client (board rendering, human controls, bot driver loop)
checkpoints/         archived (legacy, incompatible) NN snapshots + SHA-256 manifest
data/training/       gitignored: selfplay.jsonl, checkpoint history, leaderboard, logs
```

## Runtime data flow (web game)

```text
Browser (App.jsx)                       FastAPI (local game sessions)               Engine / Bot
-----------------                       -------------------                         ------------
POST /games/new          ------------>  initialize_game(private seed)  ---------->  board gen (~0.1-0.8 s)
                         <------------  {game_id, ply, observation, legal_actions, winner}
human clicks a legal action
POST /games/action ------------------>  look up game_id and check ply
                                        rng = Random(rng_seed + len(action_log))
                                        apply_action(state, action, rng) -------->  is_legal_action() + mutate clone
                         <------------  updated human view and public action
while bot to move:
POST /games/bot-step ---------------->  _BOT.choose_action(seat observation, legal, rng) -> MCTS search (0.1-30 s)
                                        apply_action(...)
                         <------------  updated human view and public action
```

Key properties:

- The API keeps the full `GameState` in memory for local play. The browser
  receives the seat 0 observation and the public part of the latest action.
  See [API.md](API.md#trust-model).
- The registered bot uses the acting seat's observation and samples a search
  world with the RNG supplied by its caller. The eval runner supplies separate
  RNG streams for each agent and the game. It gives a private state snapshot
  only to the frozen `legacy` adapter for historical comparisons.
- **Each live game pins its own agent** (`create_agent("mcts")`, one per bot seat)
  when `/games/new` creates it (T3.6). It uses `MCTSBot()` defaults: 4
  iterations, rollout depth 6 and branch limit 6. It loads the NN once, at
  creation, and only if `packages/catan_bots/mcts_value_network.json` exists
  *and* is marked `training.serving_ready`. It never reloads mid-match, and games
  share no agent or decision state. An unusable checkpoint makes `/games/new`
  return 503. Bot-step analysis goes only to spectator (bot-vs-bot) sessions; see
  [API.md](API.md#bot-decision-analysis). That file is gitignored and listed in
  `.vercelignore`, so production always runs the heuristic-only search. The
  heuristic weights file `mcts_weights.json` is also excluded, so production uses
  the hard-coded `EvaluationWeights()` defaults.

## Engine design

- `GameState` is a mutable dataclass. `apply_action` validates the action
  (`is_legal_action` regenerates the full legal-action list), clones the state,
  mutates the clone and appends the action to `action_log`.
- The board topology (hexes/nodes/edges dicts) is shared by reference between
  clones; only `robber_hex_id` is per-state.
- Occupancy is derived, not stored: `occupied_nodes()` / `occupied_edges()`
  rebuild dicts from the players' sets on every call. Legal-move generation
  calls them inside per-node/per-edge loops (the main performance problem, see
  PLAN.md section 6).
- Every decision point is one `Action`. Compound choices are enumerated as
  single actions: `DISCARD` enumerates every multiset of the required size (up to
  ~1,000 actions), `PLAY_ROAD_BUILDING` enumerates every legal edge pair (up to
  ~220), `PLAY_YEAR_OF_PLENTY` enumerates 25 ordered pairs, and `PLAY_KNIGHT`
  folds the robber hex and the steal target into one action.
- Randomness (dice, steals) comes from the `rng` argument. If `rng` is omitted,
  `apply_action` falls back to `Random(state.rng_seed)`, so every roll from the
  same state gives the same value.

### Player-view replay observations

The engine's `player_view(replay, seat)` projects `header.initial_state` as an
observation for that seat. In observation v3, the top-level
`initial_state.observation_version` identifies the schema of this projection.
The separate `header.observation_version` retains the version recorded when
the archive was created and may be null.

The v3 projection omits `chance_counters`. Its `pending_discards` contains
objects with a `seat` and the number of resources that seat must discard in
`count`. Earlier player views listed only the seat integers.

## Bot design (MCTSBot)

```text
choose_action(seat_observation, legal_actions, agent_rng, *, deadline=None)
 |-- rejects any true-state input (_state/state); only the frozen legacy bot takes a snapshot
 |-- forced: 1 legal action / ROLL / STEAL -> first action
 |-- DISCARD: rank legal bundles by retained-hand value when discard scoring is enabled
 |-- search RNG derived from the agent RNG (not consumed); root world = determinize(observation)
 |-- proven immediate win (in the determinized world; may include a winning Knight's steal) -> play it
 |-- opt-in (spec flag chance=1, off by default until T3.3/T3.5 show a gain at a real budget):
 |       chance actions (dice, steals, dev-card draws) are chance nodes: each visit samples an
 |       outcome by its exact law (2d6 / balanced dice, victim's hand, the seat's unseen pool
 |       under public VP bounds) and descends into that outcome's child; previews and root
 |       values of chance actions are exact expectations over small branches
 |-- root candidates (MAIN): END_TURN + best action of every type always kept; extra variants
 |       up to branch_limit by score (cheap pre-score, previews for the top few per type)
 |-- MAIN root children are pre-evaluated (static value = one pseudo-visit of Q)
 |-- for i in iterations (or until the deadline):
 |       select by PUCT with Q for the root seat's nodes and 1 - Q for the opponent's
 |       candidates/priors ranked for the actual chooser (snake setup, out-of-turn discards)
 |       widen=0 (default): expand every candidate of a node, then revisit
 |       opt-in widen=1 (T3.3; off until T3.5 shows a gain): MAIN priors = softmax of
 |         candidate scores; the cap ceil(k * sqrt(n + 1)) after n visits (k = 2 at a lazy
 |         setup/robber root, 1 below) applies only to lazily expanded decision children;
 |         the next candidate by merit competes with revisits at a first-play urgency
 |         (parent mean - 0.1 * sqrt(visited prior mass)). The MAIN root is still expanded
 |         eagerly (all candidates after one visit), and chance outcomes follow their
 |         sampling law, not the cap
 |       rollout: each step picks the chooser's best-scored action
 |       reward = 0.7 * NN value + 0.3 * sigmoid(heuristic delta / 25)   (heuristic only if no NN)
 |-- MAIN: child with the best Q (visits break ties); otherwise most visited
 |-- telemetry: root_child_visits (canonical action, visits, prior, search_estimate), root_coverage,
 |     max_depth, mean_depth (decision telemetry v3), one copied snapshot per decision (T3.6)
```

Simulated opponents score their own candidates from their own information: dev-card
purchases use the buyer's unseen pool (weighted by what public VP rules out), and
evaluations/NN features mask the searching seat's hidden VP cards.

**Known limitation (opponent omniscience / strategy fusion).** The search is
perfect-information MCTS on one determinized world. Opponent nodes choose by 1 - Q, and Q
is the searching seat's reward in that world, which depends on the searcher's exact hidden
cards. An opponent's simulated choice can therefore depend on cards it could not see. The
root's decision still depends only on the root's observation (T2.5), so this limits search
quality, not fairness. Follow-up: information-set MCTS (per-player determinizations with
statistics keyed by each chooser's information set).

With chance nodes on, an in-tree draw child stores one hidden re-deal conditioned on the
drawn card. Children are keyed by the card and its immediate public result (the winner), so
the purchase transition is exact, but later public outcomes that depend on those hidden
cards (a VP-card win on a later move, say) are frozen per child. Re-determinizing the hidden
part on every traversal belongs to the same ISMCTS follow-up.

Evaluator components (`mcts_bot.py`): `_evaluate_state` (weighted VP,
resources, production, ports, expansion spots, road length, knights, dev cards),
`_action_tactical_value` (per-action-type hand-written bonuses), setup
placement scores, and robber scores.

Retained-hand discard scoring accounts for feasible builds. When no open site
is connected, it can plan a road and settlement if one road reaches a site. It uses public bank
supply to value possible maritime exchanges. The root makes one greedy discard
pick from the legal bundles. Searching a diverse shortlist remains a follow-up.
The road-site bonus requires an available settlement piece. A city upgrade must
free a piece before the bonus applies. Normal road length and Longest Road scoring
still apply while settlement pieces are exhausted.

Registry version 3 pins both scoring flags in the canonical `heuristic` and
`mcts` specs and includes their resolved values in the model digest. Version 4 adds the
`chance` flag (T3.2 chance nodes, opt-in, default 0) the same way. Reproduce
older reports with the recorded code revision and configuration.

## Neural network (value_network.py)

- Input: 95 hand-engineered scalar features computed from the full state
  (VP, resources by type for both players, production by resource, expansion
  counts, longest-road threat, robber exposure, phase one-hot...). There are no
  per-node, per-edge or per-hex inputs.
- Body: `Linear(95, H) -> tanh` (H = 128 in the `offline` profile, 32 in `quick`).
- Heads: value `Linear(H, 1) -> sigmoid` (MSE loss) and policy `Linear(H, 522)`
  over fixed labels such as `BUILD_ROAD:edge:17` (cross-entropy on a single
  argmax label, weight 0.15).
- Serving can run without PyTorch through a pure-Python list path. numpy is a
  declared dependency but nothing imports it.
- Checkpoints are JSON (~650 KB at H = 128) with a `training` metadata block. The
  `serving_ready` flag gates loading.

## Training (train_mcts_nn.py), one cycle

1. Self-play `games` games in a process pool. Both seats use the same NN, or
   with 25% probability one seat uses a historical checkpoint. Sampling uses
   temperature 1 for the first 60 half-turns plus Dirichlet noise at the root.
2. Record (features, value target, argmax policy label) for SETUP / ROBBER /
   MAIN decisions. Value target = final outcome blended with a VP-margin
   pseudo-label, more margin-weighted the further a position is from the end.
3. Append the games to `data/training/selfplay.jsonl` (compacted to 4,000
   games). Sample 3,000 prioritized examples from it as replay.
4. Train a copy of the incumbent for 4 epochs (AdamW, lr 0.015 with 0.995 decay
   per cycle).
5. Gate: up to 20 mirrored games vs the incumbent and 20 vs heuristic-only
   MCTS, with early stopping. Accept if the candidate wins more than it loses
   in both. Accepted checkpoints are marked `serving_ready` and copied to the
   history pool (last 12 kept).

## Known structural weaknesses (summary)

Details, evidence and fixes are in [../PLAN.md](../PLAN.md):

1. No current-architecture NN has ever been trained to completion, so "NN-MCTS"
   has never been played or measured.
2. The search sees hidden information (opponent hand, dev cards, deck order).
   The value net is trained on it too.
3. The search treats opponent nodes as cooperative (no min/max or perspective
   flip), and a stochastic outcome becomes fixed once a tree node is expanded.
4. The policy head predicts board-position labels from inputs that contain no
   board positions.
5. The engine recomputes occupancy maps millions of times per game. Decisions
   take 1-30 s at 4-12 iterations.
6. The server trusts client-supplied state, including a client-chosen dice roll.
