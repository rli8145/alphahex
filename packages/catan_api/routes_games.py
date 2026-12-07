from __future__ import annotations

import random

from fastapi import APIRouter, Depends, HTTPException, Query

from catan_api.auth import current_user
from catan_api.db import fetch_recent_games, record_finished_game
from catan_api.schemas import BotMatchRequest, BotStepRequest, GameActionRequest, NewGameRequest
from catan_api.state_payload import state_payload
from catan_engine.actions import Action, IllegalActionError, Phase
from catan_engine.observation import create_observation
from catan_engine.rules import apply_action, get_legal_actions
from catan_engine.simulator import run_many_games
from catan_engine.state import GameState, UnsupportedStateVersion, initialize_game
from catan_eval import create_agent

router = APIRouter()

_BOT = create_agent("mcts", reload=True)


@router.post("/games/new")
def new_game(request: NewGameRequest) -> dict:
    state = initialize_game(seed=request.seed)
    return _game_payload(state, player_id=0)


@router.post("/games/action")
def game_action(request: GameActionRequest, user_id: str | None = Depends(current_user)) -> dict:
    state = _load_game_state(request.state)
    action = Action.from_dict(request.action)
    rng = random.Random(state.rng_seed + len(state.action_log))
    new_state = _apply_game_action(state, action, rng)
    _record_if_finished(state, new_state, user_id)
    payload = _game_payload(new_state, player_id=new_state.current_player)
    payload["observations"] = [create_observation(new_state, 0), create_observation(new_state, 1)]
    payload["winner"] = new_state.winner
    return payload


@router.post("/games/bot-step")
def bot_step(request: BotStepRequest, user_id: str | None = Depends(current_user)) -> dict:
    """Let the bot choose and apply a single action for whoever is to move."""
    state = _load_game_state(request.state)
    if state.phase == Phase.GAME_OVER or state.winner is not None:
        payload = _game_payload(state, player_id=state.current_player)
        payload["action"] = None
        return payload

    player_id = state.current_player
    legal_actions = get_legal_actions(state)
    observation = create_observation(state, player_id)
    observation["_state"] = state
    rng = random.Random(state.rng_seed + len(state.action_log))
    action = _BOT.choose_action(observation, legal_actions, rng)
    new_state = _apply_game_action(state, action, rng)
    _record_if_finished(state, new_state, user_id)
    payload = _game_payload(new_state, player_id=new_state.current_player)
    payload["action"] = new_state.action_log[-1] if new_state.action_log else action.to_dict()
    return payload


@router.post("/games/bot-match")
def bot_match(request: BotMatchRequest) -> dict:
    try:
        bot_a, bot_b = create_agent(request.bot_a), create_agent(request.bot_b)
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


def _load_game_state(data: dict) -> GameState:
    try:
        return GameState.from_dict(data)
    except UnsupportedStateVersion as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _apply_game_action(state: GameState, action: Action, rng: random.Random) -> GameState:
    try:
        return apply_action(state, action, rng)
    except IllegalActionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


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


def _game_payload(state: GameState, player_id: int) -> dict:
    return {
        "state": state_payload(state),
        "observation": create_observation(state, player_id),
        "legal_actions": [action.to_dict() for action in get_legal_actions(state)],
        "winner": state.winner,
    }
