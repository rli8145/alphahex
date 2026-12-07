from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from starlette.types import ASGIApp, Receive, Scope, Send

from catan_api.routes_bots import router as bots_router
from catan_api.routes_games import router as games_router
from catan_api.routes_replays import REPLAY_ORIGINS, router as replays_router


class _ApiCors:
    def __init__(self, app: ASGIApp) -> None:
        self._replay = CORSMiddleware(
            app, allow_origins=REPLAY_ORIGINS, allow_methods=["GET"], allow_headers=["*"]
        )
        self._games = CORSMiddleware(
            app, allow_origins=REPLAY_ORIGINS, allow_methods=["GET", "POST"], allow_headers=["*"]
        )
        self._public = CORSMiddleware(
            app, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
        )

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            path = scope["path"]
            root = scope.get("root_path", "")
            if root and path.startswith(root + "/"):
                path = path[len(root):]
            if path == "/replays" or path.startswith("/replays/"):
                await self._replay(scope, receive, send)
                return
            if path == "/games" or path.startswith("/games/"):
                await self._games(scope, receive, send)
                return
        await self._public(scope, receive, send)


app = FastAPI(title="Catan 1v1 Bot API")

# The static game client is served separately. Replay archives stay local.
app.add_middleware(_ApiCors)

app.include_router(games_router)
app.include_router(bots_router)
app.include_router(replays_router)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
