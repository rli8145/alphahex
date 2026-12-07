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
| `POST /games/new` | `{}` | `{game_id, ply, observation, legal_actions, winner}` | The server chooses a private seed and generates the board |
| `POST /games/action` | `{game_id, ply, action}` | Same live fields plus `action` | Applies a human action. Records the game in Postgres when it ends |
| `POST /games/bot-step` | `{game_id, ply}` | Same live fields plus `action` | Advances the bot's seat. Returns HTTP 409 on a human move and `action: null` for a completed game |
| `POST /games/bot-match` | `{bot_a, bot_b, games, seed}` | simulator summary + per-game results | **No upper bound on `games`**. Writes replay files (fails on read-only FS) |
| `GET /games/history` | `limit` (1-100) | `{games[]}` | All users' recent games, **including `user_id`** |
| `GET /games/history/me` | bearer token | `{games[]}` | Signed-in user's games |
| `GET /bots` | - | `{bots: ["mcts"]}` | |
| `GET /bots/version` | - | active model (`heuristic` / `neural`), checkpoint digest, training metadata | Production currently reports `heuristic` |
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

`/games/bot-step` runs a full MCTS decision inside the request. Measured on a
desktop CPU with heuristic-only defaults (4 iterations): mean 1.6 s, p95 6.3 s,
max 9.5 s per decision. With a 128-unit NN loaded, the mean is 3.4 s and the max
29 s. Serverless timeouts and cold starts make this the main production risk
once the NN ships. See PLAN.md section 6.
