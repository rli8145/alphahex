from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from ipaddress import ip_address
from pathlib import Path
from threading import Lock
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request

from catan_api.state_payload import state_payload
from catan_engine.replay import (
    DEFAULT_REPLAY_DIR,
    LegacyReplay,
    Replay,
    ReplayFormatError,
    decode_replay,
    encode_replay,
    reconstruct,
)
from catan_engine.state import GameState


REPLAY_ORIGINS = ("http://localhost:5173", "http://127.0.0.1:5173")
MAX_PLY_SPAN = 64
_LOCAL_HOST = re.compile(r"(?:localhost|127\.0\.0\.1|\[::1\])(?::[0-9]{1,5})?", re.IGNORECASE | re.ASCII)


def _is_loopback(host: str | None) -> bool:
    if host is None:
        return False
    try:
        address = ip_address(host)
    except ValueError:
        return False
    return (getattr(address, "ipv4_mapped", None) or address).is_loopback


def _local_replays_only(request: Request) -> None:
    # Archives include the seed, private deck, and agent telemetry. Serve them
    # for local spectating only. Player-facing views need player_view instead.
    if os.getenv("CATAN_LOCAL_REPLAYS") != "1" or os.getenv("VERCEL") == "1":
        raise HTTPException(status_code=404, detail="replay not found")
    if request.client is None or not _is_loopback(request.client.host):
        raise HTTPException(status_code=404, detail="replay not found")

    # Validate the raw header. URL parsing can substitute the server address.
    host = request.headers.get("host", "")
    origin = request.headers.get("origin")
    if not _LOCAL_HOST.fullmatch(host) or (
        origin is not None and origin not in REPLAY_ORIGINS
    ):
        raise HTTPException(status_code=404, detail="replay not found")


router = APIRouter(dependencies=[Depends(_local_replays_only)])


def _replay_path(replay_id: str) -> Path:
    name = Path(replay_id)
    if name.suffix.lower() != ".json" or name.is_reserved() or any(c in replay_id for c in "/\\:\0"):
        raise HTTPException(status_code=404, detail="replay not found")
    root = DEFAULT_REPLAY_DIR.resolve()
    try:
        path = (root / name).resolve(strict=True)
        if path.parent == root and path.suffix.lower() == ".json" and path.is_file():
            return path
    except (OSError, RuntimeError, ValueError):
        pass
    raise HTTPException(status_code=404, detail="replay not found")


@lru_cache(maxsize=8)
def _read_replay(path: Path, mtime_ns: int, ctime_ns: int, size: int) -> Replay | LegacyReplay:
    # The file metadata is part of both cache keys so edits invalidate them.
    try:
        return decode_replay(json.loads(path.read_text(encoding="utf-8")))
    except ValueError as exc:
        raise ReplayFormatError(str(exc)) from exc


@lru_cache(maxsize=2)
def _read_playback(
    path: Path, mtime_ns: int, ctime_ns: int, size: int
) -> tuple[Replay | LegacyReplay, _Playback | None]:
    archive = _read_replay(path, mtime_ns, ctime_ns, size)
    return archive, _Playback(archive) if isinstance(archive, Replay) else None


def _load_replay(
    replay_id: str, *, with_playback: bool = False
) -> tuple[Replay | LegacyReplay, _Playback | None]:
    path = _replay_path(replay_id)
    try:
        stat = path.stat()
        file_key = (path, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size)
        if with_playback:
            return _read_playback(*file_key)
        return _read_replay(*file_key), None
    except OSError as exc:
        raise HTTPException(status_code=404, detail="replay not found") from exc
    except ReplayFormatError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


class _Playback:
    def __init__(self, replay: Replay) -> None:
        self._remaining = reconstruct(replay)
        self._frames: list[GameState] = []
        self._error: str | None = None
        self._lock = Lock()

    def states(self, first: int, last: int) -> list[dict]:
        with self._lock:
            if self._error is not None and last >= len(self._frames):
                raise ReplayFormatError(self._error)
            try:
                while len(self._frames) <= last:
                    frame = next(self._remaining)
                    # The viewer builds its log from the archive events.
                    frame.action_log = []
                    self._frames.append(frame)
            except ReplayFormatError as exc:
                self._error = str(exc)
                raise
            states = [state_payload(frame) for frame in self._frames[first:last + 1]]
            for state in states:
                del state["action_log"]
            return states


def _summary(replay_id: str, replay: Replay | LegacyReplay) -> dict:
    if isinstance(replay, LegacyReplay):
        data = replay.summary
        log = data.get("action_log")
        created_at = data.get("created_at")
        return {
            "id": replay_id,
            "kind": "legacy_summary",
            "playable": False,
            "agents": data.get("agents", [data.get("bot_a"), data.get("bot_b")]),
            "seed": data.get("seed"),
            "created_at": created_at if isinstance(created_at, str) else None,
            "winner": data.get("winner"),
            "stop_reason": data.get("stop_reason"),
            "plies": len(log) if isinstance(log, list) else None,
        }
    return {
        "id": replay_id,
        "kind": "archive",
        "playable": True,
        "agents": replay.header.agents,
        "seed": replay.header.seed,
        "created_at": replay.header.created_at,
        "winner": replay.result.winner,
        "stop_reason": replay.result.stop_reason.value,
        "plies": len(replay.events),
    }


@router.get("/replays")
def replays() -> dict:
    summaries = []
    for path in DEFAULT_REPLAY_DIR.glob("*.json"):
        try:
            archive, _ = _load_replay(path.name)
            summaries.append(_summary(path.name, archive))
        except HTTPException:
            # A partially written or incompatible archive should not hide the
            # other replays. A direct request still reports the file error.
            continue
    summaries.sort(key=lambda item: (item["created_at"] or "", item["id"]), reverse=True)
    return {"replays": summaries}


@router.get("/replays/{replay_id}")
def replay(replay_id: str) -> dict:
    archive, _ = _load_replay(replay_id)
    return encode_replay(archive)


@router.get("/replays/{replay_id}/states")
def replay_states(
    replay_id: str,
    from_ply: Annotated[int | None, Query(alias="from", ge=0)] = None,
    to_ply: Annotated[int | None, Query(alias="to", ge=0)] = None,
) -> dict:
    archive, playback = _load_replay(replay_id, with_playback=True)
    if isinstance(archive, LegacyReplay) or playback is None:
        raise HTTPException(status_code=422, detail="legacy replay contains only a summary")

    first = from_ply if from_ply is not None else (to_ply or 0)
    last = to_ply if to_ply is not None else first
    if first > last or last > len(archive.events):
        raise HTTPException(status_code=422, detail=f"expected 0 <= from <= to <= {len(archive.events)}")
    if last - first > MAX_PLY_SPAN:
        raise HTTPException(status_code=422, detail=f"expected to - from <= {MAX_PLY_SPAN}")

    try:
        states = playback.states(first, last)
    except ReplayFormatError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"from": first, "to": last, "states": states}
