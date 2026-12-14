from __future__ import annotations

import hashlib
import os
from datetime import datetime, timezone
from typing import Literal

from fastapi import APIRouter, HTTPException

from catan_api.local_play import opponent_version
from catan_api.routes_games import _local_game
from catan_api.schemas import Difficulty
from catan_bots import available_bots
from catan_bots.value_network import DEFAULT_VALUE_NETWORK_PATH, checkpoint_action_schema, checkpoint_feature_schema
from catan_ml.checkpoint import CheckpointError, decode_checkpoint

router = APIRouter()


@router.get("/bots")
def bots() -> dict:
    return {"bots": available_bots()}


@router.get("/bots/version")
def local_version(
    game_id: str | None = None, opponent: Literal["default", "tempered-blend", "heuristic", "mcts"] = "default",
    difficulty: Difficulty | None = None,
) -> dict:
    """The next human opponent, or the exact pin of an existing human game."""
    if game_id is not None:
        if opponent != "default" or difficulty is not None:
            raise HTTPException(status_code=400, detail="game_id already pins the opponent and difficulty")
        version = _local_game(game_id).bot_version
        if version is None:
            raise HTTPException(status_code=400, detail="watch sessions report both agents at creation")
        return version
    if opponent == "mcts":
        if difficulty is not None:
            raise HTTPException(status_code=400, detail="difficulty requires a human opponent")
        # Retain diagnostics for the separate, single-file watch checkpoint.
        return bot_version()
    return opponent_version(opponent, difficulty or "standard")


def bot_version() -> dict:
    """Single-file mcts checkpoint metadata for watch and simulator callers."""
    checkpoint = DEFAULT_VALUE_NETWORK_PATH
    try:
        with checkpoint.open("rb") as stream:
            raw = stream.read()
            mtime = os.fstat(stream.fileno()).st_mtime
    except FileNotFoundError:
        return {
            "bot": "mcts",
            "active_model": "heuristic",
            "version": "heuristic-baseline",
            "serving_ready": False,
            "checkpoint": None,
            "checkpoint_error": None,
            "updated_at": None,
            "training": {},
        }

    digest = hashlib.sha256(raw).hexdigest()[:12]
    try:
        metadata, _ = decode_checkpoint(
            raw, source=checkpoint.name, features=checkpoint_feature_schema(), actions=checkpoint_action_schema()
        )
        training, error = metadata["training"], None
    except CheckpointError as exc:
        training, error = {}, str(exc)

    serving_ready = training.get("serving_ready") is True
    updated_at = datetime.fromtimestamp(mtime, timezone.utc).isoformat()
    return {
        "bot": "mcts",
        "active_model": "neural" if serving_ready else "heuristic",
        "version": f"nn-{digest}" if serving_ready else "heuristic-baseline",
        "checkpoint_version": digest,
        "serving_ready": serving_ready,
        "checkpoint": checkpoint.name,
        "checkpoint_error": error,
        "updated_at": updated_at,
        "training": {
            "accepted": training.get("accepted"),
            "baseline_gate_passed": training.get("baseline_gate_passed"),
            "saved_network": training.get("saved_network"),
            "hidden_size": training.get("hidden_size"),
            "ml_framework": training.get("ml_framework"),
            "torch_device": training.get("torch_device"),
            "seed": training.get("seed"),
            "games": training.get("games"),
            "board_rule_version": training.get("board_rule_version"),
        },
    }
