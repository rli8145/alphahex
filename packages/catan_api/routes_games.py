from __future__ import annotations

import logging
import os
import random
from collections import OrderedDict
from dataclasses import dataclass, field
from secrets import randbits, token_urlsafe
from threading import Lock

from fastapi import APIRouter, Depends, HTTPException, Query

from catan_api.auth import current_user
from catan_api.db import fetch_recent_games, record_finished_game
from catan_api.schemas import BotMatchRequest, BotStepRequest, GameActionRequest, NewGameRequest
from catan_engine.actions import Action, IllegalActionError, Phase
from catan_engine.chance import derive_seed
from catan_engine.dev_cards import dev_cards_to_json
from catan_engine.observation import create_observation
from catan_engine.rules import apply_action, get_legal_actions
from catan_engine.scoring import total_vp
from catan_engine.simulator import run_many_games
from catan_engine.state import GameState, initialize_game
from catan_eval import create_agent
from catan_ml.checkpoint import CheckpointError

router = APIRouter()
_LOGGER = logging.getLogger(__name__)

_BOT = create_agent("mcts", reload=True)
_HUMAN_SEAT = 0
_MAX_LOCAL_GAMES = 128


@dataclass
class _LocalGame:
    state: GameState
    lock: Lock = field(default_factory=Lock)
    # The bot's own randomness, independent of the environment seed (state.rng_seed), so
    # hidden environment randomness can't steer its choice (search review, T2.5).
    agent_seed: int = field(default_factory=lambda: randbits(63))


_games: OrderedDict[str, _LocalGame] = OrderedDict()
_games_lock = Lock()


def _require_local_play() -> None:
    if os.getenv("VERCEL") == "1":
        raise HTTPException(status_code=503, detail="Live play is local-only for now.")


_live_routes = [Depends(_require_local_play)]


@router.post("/games/new", dependencies=_live_routes)
def new_game(request: NewGameRequest) -> dict:
    state = initialize_game(seed=randbits(63))
    game_id = token_urlsafe(24)
    with _games_lock:
        _games[game_id] = _LocalGame(state)
        if len(_games) > _MAX_LOCAL_GAMES:
            _games.popitem(last=False)
    return _game_payload(game_id, state)


@router.post("/games/action", dependencies=_live_routes)
def game_action(request: GameActionRequest, user_id: str | None = Depends(current_user)) -> dict:
    game = _local_game(request.game_id)
    with game.lock:
        state = _state_at_ply(game, request.ply)
        if state.current_player != _HUMAN_SEAT:
            raise HTTPException(status_code=400, detail="it is not the human's move")
        try:
            action = Action.from_dict(request.action)
        except (KeyError, TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail="invalid action") from exc
        rng = random.Random(state.rng_seed + len(state.action_log))
        return _advance_game(request.game_id, game, action, rng, user_id)


@router.post("/games/bot-step", dependencies=_live_routes)
def bot_step(request: BotStepRequest, user_id: str | None = Depends(current_user)) -> dict:
    """Let the bot choose and apply a single action for its seat."""
    game = _local_game(request.game_id)
    with game.lock:
        state = _state_at_ply(game, request.ply)
        if state.phase == Phase.GAME_OVER or state.winner is not None:
            return {**_game_payload(request.game_id, state), "action": None}
        if state.current_player == _HUMAN_SEAT:
            raise HTTPException(status_code=409, detail="it is the human's move")

        # The bot decides from the seat observation only; the live state never leaves here.
        observation = create_observation(state, state.current_player)
        agent_rng = random.Random(derive_seed(game.agent_seed, f"agent/{state.current_player}", str(len(state.action_log))))
        action = _BOT.choose_action(observation, get_legal_actions(state), agent_rng)
        rng = random.Random(state.rng_seed + len(state.action_log))
        return _advance_game(request.game_id, game, action, rng, user_id)


@router.post("/games/bot-match")
def bot_match(request: BotMatchRequest) -> dict:
    try:
        bot_a, bot_b = create_agent(request.bot_a), create_agent(request.bot_b)
    except CheckpointError as exc:
        # A server fault, and the message names server paths: keep it in the log.
        _LOGGER.error("Bot match unavailable: %s", exc)
        raise HTTPException(status_code=503, detail="bot checkpoint unavailable; see server log") from exc
    except (ValueError, NotImplementedError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return run_many_games(bot_a, bot_b, request.games, seed=request.seed)


@router.get("/games/history")
def game_history(limit: int = Query(default=20, ge=1, le=100)) -> dict:
    """Recently completed games (all players), if Postgres is configured (see catan_api.db); [] otherwise."""
    return {"games": fetch_recent_games(limit)}


@router.get("/games/history/me")
def my_game_history(
    limit: int = Query(default=20, ge=1, le=100), user_id: str | None = Depends(current_user)
) -> dict:
    """Recently completed games for the signed-in caller; [] if not signed in or Postgres isn't configured."""
    if user_id is None:
        return {"games": []}
    return {"games": fetch_recent_games(limit, user_id=user_id)}


def _local_game(game_id: str) -> _LocalGame:
    with _games_lock:
        game = _games.get(game_id)
        if game is None:
            raise HTTPException(status_code=404, detail="game session unavailable; start a new game")
        _games.move_to_end(game_id)
        return game


def _state_at_ply(game: _LocalGame, ply: int) -> GameState:
    if ply != len(game.state.action_log):
        raise HTTPException(status_code=409, detail="game has advanced past this position")
    return game.state


def _advance_game(
    game_id: str, game: _LocalGame, action: Action, rng: random.Random, user_id: str | None,
) -> dict:
    state = game.state
    try:
        new_state = apply_action(state, action, rng)
    except IllegalActionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    game.state = new_state
    _record_if_finished(state, new_state, user_id)
    # The log entry's _private field can include a newly bought card's identity.
    entry = new_state.action_log[-1]
    public_action = {key: entry[key] for key in ("action_type", "player_id", "payload", "chance") if key in entry}
    return {**_game_payload(game_id, new_state), "action": public_action}


def _record_if_finished(state: GameState, new_state: GameState, user_id: str | None) -> None:
    """Persist a game exactly once, on the move that transitions it into game-over."""
    if state.winner is None and new_state.winner is not None:
        record_finished_game(
            seed=new_state.rng_seed,
            winner=new_state.winner,
            turn_count=new_state.turn_number,
            move_count=len(new_state.action_log),
            user_id=user_id,
        )


def _game_payload(game_id: str, state: GameState) -> dict:
    payload = {
        "game_id": game_id,
        "ply": len(state.action_log),
        "observation": create_observation(state, _HUMAN_SEAT),
        "legal_actions": (
            [action.to_dict() for action in get_legal_actions(state)] if state.current_player == _HUMAN_SEAT else []
        ),
        "winner": state.winner,
    }
    if state.phase == Phase.GAME_OVER:
        payload["final_reveal"] = [
            {
                "player_id": seat,
                "dev_cards": dev_cards_to_json(player.dev_cards),
                "new_dev_cards": dev_cards_to_json(player.new_dev_cards),
                "total_vp": total_vp(state, seat),
            }
            for seat, player in enumerate(state.players)
        ]
    return payload
