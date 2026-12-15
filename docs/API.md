# HTTP API

Live play requires a single local API process and is unavailable on Vercel.
Run it with `python -m uvicorn catan_api.app:app`. The process holds each game's
private state, and the browser uses a game ID and ply number to advance it.
If deployment returns to scope, the planned fix is a database-backed session
store keyed by `game_id` with a compare-and-swap on `ply` for each move.

## Endpoints

| Method & path | Body / query | Returns | Notes |
| --- | --- | --- | --- |
| `GET /health` | - | `{status}` | |
| `GET /games/agents` | - | `{watch_version, registry_version, agents}` | Local watch picker. Each entry lists a playable name and its spec options |
| `POST /games/new` | `{opponent?, difficulty?}` or `{spectator: true, agents?, deadline_s?}` | `{game_id, ply, observation, legal_actions, winner}` plus `bot` for human games or watch fields for spectators | The server chooses a private seed, generates the board and pins each bot seat's agent and budget |
| `POST /games/action` | `{game_id, ply, action}` | Same live fields plus `action` | Applies a human action. Records the game in Postgres when it ends |
| `POST /games/bot-step` | `{game_id, ply}` | Same live fields plus `action` and `analysis` | Advances the current bot seat with its pinned agent. `analysis` is filled only in spectator sessions. Returns HTTP 409 on a human move, and `action: null, analysis: null` for a completed game |
| `POST /games/bot-match` | `{bot_a, bot_b, games, seed}` | simulator summary + per-game results | **No upper bound on `games`**. Writes replay files (fails on read-only FS) |
| `GET /games/history` | `limit` (1-100) | `{games[]}` | All users' recent games, **including `user_id`** |
| `GET /games/history/me` | bearer token | `{games[]}` | Signed-in user's games |
| `GET /bots` | - | `{bots: ["mcts"]}` | |
| `GET /bots/version` | optional `game_id` or `opponent` and `difficulty` | Human opponent identity, budget, digests and fallback status | Without parameters, resolves the next game's default |
| `GET /replays` | - | `{replays[]}` with file ID, agents, winner, stop reason, ply count and playability | Reads `data/replays/` relative to the CWD |
| `GET /replays/{file}` | - | Versioned archive with header, events and result, or a legacy summary | The file ID includes the `.json` extension |
| `GET /replays/{file}/states` | `from`, `to` | `{from, to, states[]}` with game states without `action_log` | Inclusive range with `to - from <= 64`. Either bound on its own selects one ply. Omit both for ply 0 |

`Action` JSON: `{"action_type": "BUILD_ROAD", "player_id": 0, "payload": {"edge_id": 17}}`.
Always pick one of the `legal_actions` the server returned. Live responses carry
the v3 observation for seat 0 and provide legal actions when seat 0 is the
chooser. Move responses also carry the applied action's public log entry.
Completed games also return `final_reveal` with each seat's held development
cards and total VP. A missing session returns HTTP 404. A mismatched ply returns
HTTP 409. Live endpoints return HTTP 503 on Vercel and reject unknown body
fields with HTTP 422 in local play. Cross-origin requests to `/games/*` are
allowed from `http://localhost:5173` and `http://127.0.0.1:5173`.

## Local human games

Choose an opponent and difficulty, then click **New game**. The bot's panel
shows the active time limit and any fallback. Changing the controls leaves
the current match alone. For example, request a 1.5-second NN-MCTS opponent with

```json
{"opponent": "tempered-blend", "difficulty": "quick"}
```

Human games accept `default`, `tempered-blend` (cycle 6 NN-MCTS) or `heuristic`
(model-free MCTS). The provisional default is `tempered-blend`, configured by
`DEFAULT_OPPONENT` in `catan_api/local_play.py` pending the post-training panels.
The four presets are `quick` (1.5 s), `standard` (5 s, the default),
`deep` (10 s) and `expert` (15 s) per decision. Only watch
sessions accept raw `agents` and `deadline_s`.

To enable NN-MCTS, install the training extra and set `ALPHAHEX_MANIFEST` on
the API process to the local cycle 6 `manifest.json` file. It defaults to
`data/training/t49/phase2/cycle6/manifest.json` relative to the working directory.
Keep `policy.json` and `value.json` beside it. The server verifies the
[published manifest hash](ml/T4.9-cycle6.md) and the registry verifies both
heads. A missing, incompatible or corrupt model, or missing Torch, selects
model-free heuristic MCTS for the whole game. No client input can set a path.
Local NN inference uses one Torch CPU thread per worker, matching the timed
panels. A missing Torch runtime or Windows DLL reports `inference_unavailable`.
A model file the server can't read (permission denied) reports `checkpoint_unreadable`.

Previously, a game without a model used four fixed iterations of `mcts`.
It now uses the `heuristic` agent with the selected time budget. The strength
impact of this fallback change is unmeasured.

The creation response's `bot` equals `GET /bots/version?game_id=GAME_ID`
for the lifetime of the game, even if the files change. The identity format
is `local_play_version: 1`. `spec` omits the local
path. `model_digest` identifies the registry configuration and weights,
`manifest_sha256` is the verified manifest digest or null, and `fallback` and
`fallback_reason` distinguish an explicit heuristic from recovery.
Use `?opponent=tempered-blend&difficulty=deep` to preview a 10 s game.
The API caches the preview by local path and file metadata for the manifest
and both heads. Every new game independently loads and verifies its own agent.
`?opponent=mcts` preserves single-file checkpoint diagnostics for watch mode.

In a human game, `/games/bot-step` keeps the agent's chosen action even if
it runs late. `overshoot_s` records seconds beyond the original deadline,
or zero. If the agent throws, a fresh heuristic plays only that move using
the remaining time or 1.5 seconds, whichever is longer. That step reports
`heuristic_fallback: true`. If the heuristic also fails, the first legal
action is played and the step still reports `heuristic_fallback: true`.
The next step uses the original pinned agent. Both events appear in the client log. Exception details stay on the server.

## Local live watch (watch_version 1)

Start the local API as above and run `npm ci` and `npm run dev` in `web/`.
Choose **Watch live** at `http://localhost:5173`. Pick two agents and click
**Start match**. The match opens paused at ply 0. **Step** advances one action.
**Play** requests one action at a time. Speed changes the delay between requests
and **Max** removes the delay. Pausing lets a pending move finish. Hover over
or focus a candidate to locate it on the board. No replay flag is needed.

Example `POST /games/new` body (omit `deadline_s` for fixed work):

```json
{"spectator": true, "agents": ["heuristic:it=2,d=1,b=3", "greedy"], "deadline_s": 1.5}
```

Watch sessions are bounded so one bot step can't tie up the local server: `deadline_s` must be finite and between 0 and 60, and a spec whose `iterations`, `rollout_depth` or `branch_limit` exceeds 2000, 50 or 64 is rejected with HTTP 422.

- `agents` takes two registry specs in seat order. Omit it to use the watch
  default `mcts` for both seats. `GET /games/agents` returns entries like
  `{"name":"lookahead2","options":{"b":"positive_integer"}}`. A `flag` accepts
  0 or 1. Omitted options use registry defaults. `optimal` resolves to `mcts`.
  The reserved `nn` spec is unavailable. Invalid specs return HTTP 400 and
  malformed arrays return HTTP 422. Human games reject watch settings.
- Watch responses carry `watch_version: 1` and `hands`, a seat-ordered array
  with the same fields as `final_reveal`. The observation stays at v3 and
  `legal_actions` is empty. The seed and deck order stay on the server.
  Only the frozen `legacy` agent receives a detached private snapshot, as in
  the evaluation runner. Other agents receive their own seat observations.
- The creation response also includes `agents` (two pinned identities with
  `spec`, `registry_version`, `model_digest` as in analysis) and `deadline_s`.
  A finite nonnegative deadline applies to each decision in both seats, after
  legal actions and the observation are ready. This is cooperative. Agents
  such as legacy may run past it. As in the runner, a late decision falls back
  to the first legal action unless it is a verified, chance-free immediate win.
  Zero skips the agent. Each applied bot step reports `deadline_fallback`.
  On fallback the analysis describes the applied action without stale candidates.

## Bot decision analysis

Each live game pins one agent per bot seat when `/games/new` creates it: the
registry spec, weights and serving model at that moment. The game keeps
those agents to the end. A model published mid-match is never loaded into them;
games created after the publish pin the new model. Games never share an agent or
its decision state.

**Spectator sessions only.** `POST /games/new` with `{"spectator": true}`
creates a bot-vs-bot watch session. Both seats are bots, `/games/action` returns
HTTP 400 and finished sessions aren't recorded in the game history. Its
`/games/bot-step` responses carry the move's `analysis`. A game with a human seat
always gets `analysis: null`, because the analysis shows what the bot considered,
including development cards in its hidden hand that it didn't play.

`analysis` is `DecisionAnalysis` (`analysis_version` 1,
`packages/catan_bots/search/analysis.py`). Every key is always present, and a
value the agent didn't report is `null`. This is a recorded response, from the
first move of a spectator session with heuristic-only search
(`tests/web/bot_step_analysis_example.json`):

<!-- bot-step-analysis-example -->
```json
{
  "analysis_version": 1,
  "telemetry_version": 3,
  "agent": {"spec": "mcts:chance=0,discard=1,roads=1,widen=0", "registry_version": 6, "model_digest": "e9f5148784c57ddfee020fde8876b853b3e7acd8b3065d050600b89031ca5a97"},
  "ply": 0,
  "seat": 1,
  "phase": "SETUP_SETTLEMENT",
  "action": {"action_type": "PLACE_SETTLEMENT", "player_id": 1, "payload": {"node_id": 21}},
  "search_detail": "searched",
  "searched": true,
  "candidates": [
    {"action": {"action_type": "PLACE_SETTLEMENT", "player_id": 1, "payload": {"node_id": 21}}, "visits": 4, "prior": 0.17160793088445517, "search_estimate": 0.6737121751171499},
    {"action": {"action_type": "PLACE_SETTLEMENT", "player_id": 1, "payload": {"node_id": 22}}, "visits": 2, "prior": 0.140655105973025, "search_estimate": 0.4760880495166322},
    {"action": {"action_type": "PLACE_SETTLEMENT", "player_id": 1, "payload": {"node_id": 32}}, "visits": 1, "prior": 0.13189135434147553, "search_estimate": 0.4755195893532669},
    {"action": {"action_type": "PLACE_SETTLEMENT", "player_id": 1, "payload": {"node_id": 38}}, "visits": 1, "prior": 0.13189135434147553, "search_estimate": 0.4755195893532669},
    {"action": {"action_type": "PLACE_SETTLEMENT", "player_id": 1, "payload": {"node_id": 27}}, "visits": 1, "prior": 0.09316924606874259, "search_estimate": 0.46804361920235926},
    {"action": {"action_type": "PLACE_SETTLEMENT", "player_id": 1, "payload": {"node_id": 33}}, "visits": 1, "prior": 0.077319908011685, "search_estimate": 0.4506610850117809},
    {"action": {"action_type": "PLACE_SETTLEMENT", "player_id": 1, "payload": {"node_id": 40}}, "visits": 1, "prior": 0.059481633414133955, "search_estimate": 0.4700359482354282},
    {"action": {"action_type": "PLACE_SETTLEMENT", "player_id": 1, "payload": {"node_id": 39}}, "visits": 1, "prior": 0.0546957548635714, "search_estimate": 0.4630673897267242},
    {"action": {"action_type": "PLACE_SETTLEMENT", "player_id": 1, "payload": {"node_id": 28}}, "visits": 1, "prior": 0.0468643172353782, "search_estimate": 0.4905011430016175},
    {"action": {"action_type": "PLACE_SETTLEMENT", "player_id": 1, "payload": {"node_id": 45}}, "visits": 1, "prior": 0.046740008701597474, "search_estimate": 0.4541293434458062},
    {"action": {"action_type": "PLACE_SETTLEMENT", "player_id": 1, "payload": {"node_id": 20}}, "visits": 1, "prior": 0.04444030082665174, "search_estimate": 0.44324564710705944},
    {"action": {"action_type": "PLACE_SETTLEMENT", "player_id": 1, "payload": {"node_id": 44}}, "visits": 1, "prior": 0.0012430853378084398, "search_estimate": 0.44077927799765193}
  ],
  "root_coverage": 1.0,
  "max_depth": 2,
  "mean_depth": 1.25,
  "iterations": 16,
  "mode": "fixed",
  "budget_s": null,
  "stopped_by_deadline": false,
  "elapsed_s": 0.206
}
```

- `agent` is the identity pinned at game creation, not looked up per move.
- `action` and each candidate's `action` are canonical `Action` JSON.
- `candidates` lists the root candidates in the search's order (best static merit
  first). Each has its search `visits` (static pseudo-visits excluded; they sum to
  `iterations` here) and its root `prior`.
- `search_estimate` is the search's mean value of a candidate for the acting seat,
  in [0, 1]. It is an uncalibrated **search estimate, not a win probability**, so
  label it that way in a UI. It is `null` for a candidate the search never
  expanded.
- `search_detail` says why the search fields are or aren't filled:
  - `searched`: a tree search ran.
  - `shortcut`: a search agent decided without one (a single legal action,
    rolls, steals, discards, proven wins).
  - `unavailable`: a search agent didn't report detail. This covers the frozen
    `legacy` agent, a failed telemetry read and a deadline fallback.
  - `not_search`: `random`, `greedy` and `lookahead1`/`2`. These agents also
    report `iterations`, `mode`, `budget_s` and `stopped_by_deadline` as `null`.
- `searched` is `search_detail == "searched"`. Otherwise `candidates`,
  `root_coverage`, `max_depth` and `mean_depth` are `null`.
- All numbers are finite. Counts are non-negative, and `prior`, `search_estimate`
  and `root_coverage` are in [0, 1].
- `elapsed_s` is measured by the server around the decision, end-to-end.
- A telemetry failure never costs the move. The step still applies the move. If
  the analysis itself can't be built, it is `null` and the error is logged.

The process keeps up to 128 sessions. Adding one beyond the cap evicts the
least recently used session. Restarting the API, including a dev auto-reload,
drops all sessions.

## Local replay viewer

Run these commands from the repository root:

```sh
python -m pip install -e ".[dev]"
python -m catan_api.dev_record_replay --a heuristic --b legacy --seed 3 --target-vp 4
CATAN_LOCAL_REPLAYS=1 python -m uvicorn catan_api.app:app --host 127.0.0.1 --port 8000
```

In PowerShell, run `$env:CATAN_LOCAL_REPLAYS = "1"` before the
`python -m uvicorn` command.

In a second terminal, run `npm ci` and `npm run dev` from `web/`. Open
`http://localhost:5173` and choose **Watch replays** next to **New game**.
Keep Vite bound to loopback by omitting `--host` while replays are enabled.
Drop additional versioned arena replay JSON files into `data/replays/` and
refresh the list. Ply 0 is the initial position and each subsequent ply is
one recorded action. Legacy files appear as summary only.

Replay routes expose both hands, the deck, the match seed and agent telemetry.
They require `CATAN_LOCAL_REPLAYS=1` and a loopback request to a local host.
Cross-origin browser access is limited to `http://localhost:5173` and
`http://127.0.0.1:5173`. Vercel deployments keep replay routes disabled.
Use the API directly or through the bundled local Vite proxy only. Keep
Uvicorn's trusted proxy IPs at the default `127.0.0.1`. Setting
`FORWARDED_ALLOW_IPS=*` lets untrusted clients claim a loopback address
using `X-Forwarded-For`.
Missing files and denied requests return HTTP 404. Invalid files, unsupported
versions and invalid ply ranges return HTTP 422.

## Trust model

The live game ID grants access to that session. The live observation, legal
actions and public log entry follow seat 0's view. Completed-game history omits
the seed. Local replay routes and the separate bot-match endpoint are for
spectating and evaluation. The latter accepts an unbounded positive match count
and can write replay files.

## Latency

`/games/bot-step` runs one decision inside the request. The human game's
deadline starts after observation and legal action preparation. A forced move
can finish early. Only watch sessions substitute a move for lateness. A full turn
can include several decisions, and request overhead is outside the budget.
