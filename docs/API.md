# HTTP API

FastAPI app in `packages/catan_api`, served locally by `uvicorn app:app` and
on Vercel through `api/index.py`, which strips the `/api` prefix. All game
endpoints are **stateless**: the client posts the full serialized `GameState`
and gets the next one back.

## Endpoints

| Method & path | Body / query | Returns | Notes |
| --- | --- | --- | --- |
| `GET /health` | - | `{status}` | |
| `POST /games/new` | `{seed}` | `{state, observation, legal_actions, winner}` | Board generation is rejection-sampled: 0.1-0.8 s CPU |
| `POST /games/action` | `{state, action}` | `{state, observation, observations[2], legal_actions, winner}` | Applies a human action. Records the game in Postgres when it ends |
| `POST /games/bot-step` | `{state}` | `{state, observation, action, legal_actions, winner}` | The bot moves for **whoever is to move**, so it already supports bot-vs-bot |
| `POST /games/bot-match` | `{bot_a, bot_b, games, seed}` | simulator summary + per-game results | **No upper bound on `games`**. Writes replay files (fails on read-only FS) |
| `GET /games/history` | `limit` (1-100) | `{games[]}` | All users' recent games, **including `user_id`** |
| `GET /games/history/me` | bearer token | `{games[]}` | Signed-in user's games |
| `GET /bots` | - | `{bots: ["mcts"]}` | |
| `GET /bots/version` | - | active model (`heuristic` / `neural`), checkpoint digest, training metadata | Production currently reports `heuristic` |
| `GET /replays` | - | `{replays[]}` with file ID, agents, winner, stop reason, ply count and playability | Reads `data/replays/` relative to the CWD |
| `GET /replays/{file}` | - | Versioned archive with header, events and result, or a legacy summary | The file ID includes the `.json` extension |
| `GET /replays/{file}/states` | `from`, `to` | `{from, to, states[]}` with game states without `action_log` | Inclusive range with `to - from <= 64`. Either bound on its own selects one ply. Omit both for ply 0 |

`Action` JSON: `{"action_type": "BUILD_ROAD", "player_id": 0, "payload": {"edge_id": 17}}`.
Always pick one of the `legal_actions` the server returned.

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

The server trusts the client today. Verified with `fastapi.testclient` and
direct engine calls:

| Issue | Evidence | Consequence |
| --- | --- | --- |
| Client-supplied state is accepted as-is | Posting a state with `players[0].resources.ORE = 50` returns 200 with 50 ore | Any resource count, VP or board is possible. Game history can be forged |
| Client can choose the dice | `ROLL_DICE` with `{"roll": 8}` passes `is_legal_action`, a special case that ignores the payload, and `_apply_roll_dice` uses it | Pick every roll |
| RNG is predictable | `rng = Random(rng_seed + len(action_log))`, and the seed and log are in the client's state | Next roll and steal outcome can be computed in advance. Inserting no-op-ish actions (e.g. trades) shifts the roll |
| Hidden information is in the payload | `state` contains the bot's hand, dev cards, and the ordered `dev_card_deck` | A curious player sees everything in devtools. The UI hides it, but the data is there |
| `bot-match` is unbounded | `games` has `ge=1` but no `le` | One request can burn a whole serverless timeout. Replay writes hit a read-only FS |

These are fine for a hobby project but break any notion of a fair or
recorded game. PLAN.md's server-side session item fixes all of them together.

## Latency

`/games/bot-step` runs a full MCTS decision inside the request. Measured on a
desktop CPU with heuristic-only defaults (4 iterations): mean 1.6 s, p95 6.3 s,
max 9.5 s per decision. With a 128-unit NN loaded, the mean is 3.4 s and the max
29 s. Serverless timeouts and cold starts make this the main production risk
once the NN ships. See PLAN.md section 6.
