from __future__ import annotations

import logging
import math
import os
import random
from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass, field
from secrets import randbits, token_urlsafe
from threading import Lock
from time import perf_counter

from fastapi import APIRouter, Depends, HTTPException, Query

from catan_api.auth import current_user
from catan_api.db import fetch_recent_games, record_finished_game
from catan_api.local_play import DIFFICULTIES, pin_opponent, set_inference_threads
from catan_api.schemas import (
    WATCH_VERSION, BotMatchRequest, BotStepRequest, DecisionAnalysisModel, GameActionRequest, NewGameRequest,
)
from catan_bots.search.analysis import decision_analysis
from catan_engine.actions import Action, IllegalActionError, Phase
from catan_engine.chance import derive_seed
from catan_engine.dev_cards import dev_cards_to_json
from catan_engine.observation import create_observation
from catan_engine.rules import apply_action, get_legal_actions
from catan_engine.scoring import total_vp
from catan_engine.simulator import run_many_games
from catan_engine.state import GameState, initialize_game
from catan_eval import AGENT_REGISTRY_VERSION, agents as registry, create_agent
from catan_eval.agents import DECISION_TELEMETRY_VERSION, Agent, AgentIdentity
from catan_eval.runner import _is_verified_proven_win
from catan_ml.checkpoint import CheckpointError

router = APIRouter()
_LOGGER = logging.getLogger(__name__)

# Watch v1 keeps its original default when neither seat is specified.
_GAME_AGENT_SPEC = "mcts"
_HUMAN_SEAT = 0
_MAX_LOCAL_GAMES = 128


def _new_agent() -> Agent:
    """A fresh agent for one game. Loads the serving checkpoint, if any, once."""
    return create_agent(_GAME_AGENT_SPEC)


@dataclass
class _LocalGame:
    state: GameState
    # One pinned agent per bot seat, and its identity read once at creation.
    agents: dict[int, Agent]
    identities: dict[int, AgentIdentity]
    # Bot-vs-bot watch session: no human seat, and bot steps carry the full analysis.
    spectator: bool = False
    deadline_s: float | None = None
    bot_version: dict | None = None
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


@router.get("/games/agents", dependencies=_live_routes)
def watch_agents() -> dict:
    """List playable specs without loading a serving checkpoint. nn is reserved."""
    flags = dict.fromkeys(registry._HEURISTIC_FLAGS, "flag")
    options = {
        "heuristic": {**dict.fromkeys(registry._HEURISTIC_OPTIONS, "positive_integer"), **flags},
        "mcts": flags,
        "optimal": flags,
        "lookahead2": {"b": "positive_integer"},
    }
    return {
        "watch_version": WATCH_VERSION,
        "registry_version": AGENT_REGISTRY_VERSION,
        "agents": [
            {"name": name, "options": options.get(name, {})}
            for name in registry._AGENT_NAMES if name != "nn"
        ],
    }


# Watch sessions run on the local server: bound what one request can ask a bot to do, so a
# single bot step can't hold the session lock and a worker thread for hours.
MAX_WATCH_DEADLINE_S = 60.0
_MAX_WATCH_CONFIG = {"iterations": 2000, "rollout_depth": 50, "branch_limit": 64}


def _check_watch_budget(agent: Agent, spec: str) -> None:
    config = agent.describe().get("config") or {}
    for key, limit in _MAX_WATCH_CONFIG.items():
        value = config.get(key)
        if isinstance(value, int) and value > limit:
            raise HTTPException(status_code=422, detail=f"{spec}: {key} {value} exceeds the watch limit {limit}")


@router.post("/games/new", dependencies=_live_routes)
def new_game(request: NewGameRequest) -> dict:
    if request.spectator and (request.opponent is not None or request.difficulty is not None):
        raise HTTPException(status_code=400, detail="opponent and difficulty require a human seat")
    if not request.spectator and (request.agents is not None or request.deadline_s is not None):
        raise HTTPException(status_code=400, detail="agents and deadline_s require a spectator session")
    if request.deadline_s is not None and not (
        math.isfinite(request.deadline_s) and 0 <= request.deadline_s <= MAX_WATCH_DEADLINE_S
    ):
        raise HTTPException(status_code=422, detail=f"deadline_s must be between 0 and {MAX_WATCH_DEADLINE_S:g} seconds")
    bot_version = None
    deadline_s = request.deadline_s
    try:
        if request.spectator:
            agents = {
                seat: create_agent(request.agents[seat]) if request.agents is not None else _new_agent()
                for seat in (0, 1)
            }
        else:
            opponent, bot_version = pin_opponent(request.opponent or "default", request.difficulty or "standard")
            agents = {1 - _HUMAN_SEAT: opponent}
            deadline_s = bot_version["deadline_s"]
    except CheckpointError as exc:
        # A server fault, and the message names server paths: keep it in the log.
        _LOGGER.error("Live game unavailable: %s", exc)
        raise HTTPException(status_code=503, detail="bot checkpoint unavailable; see server log") from exc
    except (ValueError, NotImplementedError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if request.agents is not None:
        for seat, agent in agents.items():
            _check_watch_budget(agent, request.agents[seat])
    state = initialize_game(seed=randbits(63))
    game_id = token_urlsafe(24)
    identities = {seat: agent.describe() for seat, agent in agents.items()}
    with _games_lock:
        _games[game_id] = _LocalGame(
            state, agents, identities, spectator=request.spectator, deadline_s=deadline_s, bot_version=bot_version,
        )
        if len(_games) > _MAX_LOCAL_GAMES:
            _games.popitem(last=False)
    payload = _game_payload(game_id, state, human=not request.spectator)
    if request.spectator:
        payload["agents"] = [
            {key: identities[seat][key] for key in ("spec", "registry_version", "model_digest")}
            for seat in (0, 1)
        ]
        payload["deadline_s"] = request.deadline_s
    else:
        payload["bot"] = bot_version
    return payload


@router.post("/games/action", dependencies=_live_routes)
def game_action(request: GameActionRequest, user_id: str | None = Depends(current_user)) -> dict:
    game = _local_game(request.game_id)
    with game.lock:
        state = _state_at_ply(game, request.ply)
        if game.spectator:
            raise HTTPException(status_code=400, detail="spectator sessions have no human seat")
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
    """Let the seat's pinned bot choose and apply a single action. Spectator sessions also
    get its analysis of that decision; a game with a human seat gets ``analysis: null``,
    since the analysis reveals the bot's hidden hand."""
    game = _local_game(request.game_id)
    with game.lock:
        state = _state_at_ply(game, request.ply)
        if state.phase == Phase.GAME_OVER or state.winner is not None:
            result = {"action": None, "analysis": None}
            if not game.spectator:
                result.update(overshoot_s=0.0, heuristic_fallback=False)
            return {**_game_payload(request.game_id, state, human=not game.spectator), **result}
        agent = game.agents.get(state.current_player)
        if agent is None:
            raise HTTPException(status_code=409, detail="it is the human's move")

        seat, ply = state.current_player, len(state.action_log)
        observation = create_observation(state, seat)
        # As in play_game, only frozen legacy needs a detached private snapshot.
        if game.spectator and game.identities[seat]["name"] == "legacy":
            observation["_state"] = deepcopy(state)
        agent_rng = random.Random(derive_seed(game.agent_seed, f"agent/{seat}", str(ply)))
        legal = get_legal_actions(state)
        if game.spectator:
            started = perf_counter()
            deadline = started + game.deadline_s if game.deadline_s is not None else None
            asked = deadline is None or perf_counter() < deadline
            if deadline is None:
                action = agent.choose_action(observation, legal, agent_rng)
            elif not asked:
                action = legal[0]
            else:
                action = agent.choose_action(observation, legal.copy(), agent_rng, deadline=deadline)
            ended = perf_counter()
            fallback = deadline is not None and ended >= deadline
            if fallback and asked and _is_verified_proven_win(agent, state, action, seat):
                fallback = False
            if fallback:
                action = legal[0]
            analysis = _analysis(
                game, action, seat=seat, ply=ply, phase=state.phase.name, elapsed_s=ended - started,
                fallback=fallback,
            )
            result = {"analysis": analysis, "deadline_fallback": fallback}
        else:
            # A local player's budget is a search target. Keep a late move.
            deadline = perf_counter() + game.deadline_s
            recovered = False
            try:
                if game.identities[seat]["name"] == "tempered-blend":
                    set_inference_threads()
                action = agent.choose_action(observation, legal, agent_rng, deadline=deadline)
            except Exception:
                _LOGGER.exception("Bot failed at ply %d, using heuristic for this move", ply)
                # Rebuild inputs in case the failed agent mutated or consumed them.
                # Allow a quick search even if the original budget has expired.
                fresh_legal = get_legal_actions(state)
                try:
                    backup = create_agent("heuristic")
                    action = backup.choose_action(
                        create_observation(state, seat), list(fresh_legal),
                        random.Random(derive_seed(game.agent_seed, f"fallback/{seat}", str(ply))),
                        deadline=max(deadline, perf_counter() + DIFFICULTIES["quick"]),
                    )
                    if action not in fresh_legal:
                        raise ValueError("heuristic returned an illegal action")
                except Exception:
                    # Never strand a human game: the first legal action keeps it moving.
                    _LOGGER.exception("Heuristic recovery failed at ply %d, playing the first legal action", ply)
                    action = fresh_legal[0]
                recovered = True
            overshoot = max(0.0, perf_counter() - deadline)
            if overshoot:
                _LOGGER.warning("Bot exceeded its budget at ply %d by %.3f s", ply, overshoot)
            result = {"analysis": None, "overshoot_s": overshoot, "heuristic_fallback": recovered}
        rng = random.Random(state.rng_seed + ply)
        return {**_advance_game(request.game_id, game, action, rng, user_id), **result}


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


def _analysis(
    game: _LocalGame, action: Action, *, seat: int, ply: int, phase: str, elapsed_s: float, fallback: bool,
) -> dict | None:
    """The seat's pinned agent's analysis of the decision it just made (DecisionAnalysis),
    read on this thread right after the decision. None, logged, if it can't be built: the
    analysis never fails a move."""
    try:
        try:
            read_info = getattr(game.agents[seat], "last_decision_info", None)
            # A missed deadline can leave telemetry for a different action or an earlier ply.
            info = read_info() if not fallback and read_info is not None else None
        except Exception as exc:
            _LOGGER.warning("Bot decision telemetry unavailable: %s", exc)
            info = None  # reported as search_detail "unavailable"
        analysis = decision_analysis(
            game.identities[seat], action, info, telemetry_version=DECISION_TELEMETRY_VERSION,
            ply=ply, seat=seat, phase=phase, elapsed_s=elapsed_s,
        )
        return DecisionAnalysisModel.model_validate(analysis).model_dump(mode="json")
    except Exception:
        _LOGGER.exception("Could not build the bot's decision analysis")
        return None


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
    if not game.spectator:  # a bot-vs-bot watch session isn't a played game
        _record_if_finished(state, new_state, user_id)
    # The log entry's _private field can include a newly bought card's identity.
    entry = new_state.action_log[-1]
    public_action = {key: entry[key] for key in ("action_type", "player_id", "payload", "chance") if key in entry}
    return {**_game_payload(game_id, new_state, human=not game.spectator), "action": public_action}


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


def _game_payload(game_id: str, state: GameState, *, human: bool = True) -> dict:
    """Keep the seat observation unchanged. Only spectators see both hands mid-game."""
    payload = {
        "game_id": game_id,
        "ply": len(state.action_log),
        "observation": create_observation(state, _HUMAN_SEAT),
        "legal_actions": (
            [action.to_dict() for action in get_legal_actions(state)]
            if human and state.current_player == _HUMAN_SEAT
            else []
        ),
        "winner": state.winner,
    }
    if not human or state.phase == Phase.GAME_OVER:
        hands = [
            {
                "player_id": seat,
                "dev_cards": dev_cards_to_json(player.dev_cards),
                "new_dev_cards": dev_cards_to_json(player.new_dev_cards),
                "total_vp": total_vp(state, seat),
            }
            for seat, player in enumerate(state.players)
        ]
        if not human:
            payload.update(watch_version=WATCH_VERSION, hands=hands)
        if state.phase == Phase.GAME_OVER:
            payload["final_reveal"] = hands
    return payload
