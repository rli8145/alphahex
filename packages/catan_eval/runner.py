"""Strict two-seat matches with independent environment and agent randomness."""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from time import monotonic
from typing import Literal

from catan_engine.actions import Action, IllegalActionError, Phase
from catan_engine.chance import SeededChance, derive_seed
from catan_engine.observation import create_observation
from catan_engine.replay import Replay, ReplayRecorder, StopReason
from catan_engine.rules import apply_action, get_legal_actions
from catan_engine.scoring import total_vp
from catan_engine.state import GameConfig, GameState, initialize_game
from catan_eval.agents import Agent, AgentIdentity, create_agent

# The engine observation is currently unversioned, pending T2.3.
OBSERVATION_VERSION: int | None = None
RUNNER_TELEMETRY_VERSION = 1


@dataclass(frozen=True)
class Decision:
    seat: int
    phase: Phase
    latency_s: float
    deadline_fallback: bool = False


@dataclass(frozen=True)
class GameFailure:
    kind: Literal["agent_crash", "illegal_action", "empty_legal_set", "transition_error"]
    seat: int
    phase: Phase
    message: str


@dataclass(frozen=True)
class GameResult:
    seed: int
    state: GameState
    stop_reason: StopReason
    final_score: tuple[int, int]
    agents: tuple[AgentIdentity | None, AgentIdentity | None]
    decisions: tuple[Decision, ...] = ()
    failure: GameFailure | None = None
    replay: Replay | None = None

    @property
    def winner(self) -> int | None:
        return self.state.winner if self.stop_reason == StopReason.FINISHED else None

    @property
    def truncated(self) -> bool:
        return self.stop_reason in (StopReason.TURN_CAP, StopReason.ACTION_CAP)

    def errors(self, kind: str) -> int:
        return int(self.failure is not None and self.failure.kind == kind)


ActionObserver = Callable[[GameState, Action, dict | None], None]


def play_game(
    seats: Sequence[str | Agent],
    *,
    seed: int,
    config: GameConfig | None = None,
    max_turns: int = 1000,
    max_actions: int | None = None,
    record_replay: bool = False,
    deadline_s: float | None = None,
    on_action: ActionObserver | None = None,
) -> GameResult:
    """Play a match. deadline_s is a per-decision budget in seconds.

    Stop at the first failure and preserve the last valid engine state. A
    cap is a draw. on_action receives the read-only pre-move state, accepted
    action and optional agent telemetry after each successful transition.

    initialize_game currently takes one seed for the board, shuffled deck and
    default starting seat. All three use the derived board seed. SeededChance
    takes the root seed and derives independent streams by event kind and ordinal.
    """
    if len(seats) != 2:
        raise ValueError("exactly two seats are required")
    if max_turns < 0 or (max_actions is not None and max_actions < 0):
        raise ValueError("game caps must be nonnegative")
    if deadline_s is not None and (not math.isfinite(deadline_s) or deadline_s < 0):
        raise ValueError("deadline_s must be finite and nonnegative")
    action_cap = max_actions if max_actions is not None else max_turns * 200
    state = initialize_game(
        config=replace(config) if config is not None else None, seed=derive_seed(seed, "board")
    )
    bots = tuple(create_agent(seat) if isinstance(seat, str) else seat for seat in seats)
    chance = SeededChance(seed)
    rngs = [random.Random(derive_seed(seed, f"agent/{seat}")) for seat in range(2)]
    identities: list[AgentIdentity | None] = [None, None]
    decisions: list[Decision] = []
    failure = None

    for seat, bot in enumerate(bots):
        try:
            if (describe := getattr(bot, "describe", None)) is not None:
                identities[seat] = describe()
            if (reset := getattr(bot, "reset", None)) is not None:
                reset(seat)
        except Exception as exc:
            failure = GameFailure("agent_crash", seat, state.phase, f"{type(exc).__name__}: {exc}")
            break

    agent_identities = (identities[0], identities[1])
    recorder = (
        ReplayRecorder(state, seed=seed, agents=agent_identities, observation_version=OBSERVATION_VERSION)
        if record_replay else None
    )
    action_count = 0
    while failure is None:
        if state.phase == Phase.GAME_OVER:
            stop_reason = StopReason.FINISHED
            break
        if state.turn_number > max_turns:
            stop_reason = StopReason.TURN_CAP
            break
        if action_count >= action_cap:
            stop_reason = StopReason.ACTION_CAP
            break

        started = monotonic()
        seat, phase = state.current_player, state.phase
        legal = get_legal_actions(state)
        if not legal:
            failure = GameFailure("empty_legal_set", seat, phase, "nonterminal state has no legal actions")
            break
        observation = create_observation(state, seat)
        observation["_state"] = state
        bot = bots[seat]
        deadline = started + deadline_s if deadline_s is not None else None
        try:
            if deadline is None:
                action = bot.choose_action(observation, legal.copy(), rngs[seat])
            elif monotonic() >= deadline:
                action = legal[0]
            else:
                action = bot.choose_action(observation, legal.copy(), rngs[seat], deadline=deadline)
        except Exception as exc:
            decisions.append(Decision(seat, phase, monotonic() - started))
            failure = GameFailure("agent_crash", seat, phase, f"{type(exc).__name__}: {exc}")
            break

        ended = monotonic()
        if not isinstance(action, Action) or action not in legal:
            decisions.append(Decision(seat, phase, ended - started))
            failure = GameFailure("illegal_action", seat, phase, f"agent returned {action!r}")
            break
        expired = deadline is not None and ended >= deadline
        decisions.append(Decision(seat, phase, ended - started, deadline_fallback=expired))
        if expired:
            action = legal[0]

        info = None
        if not expired and (recorder is not None or on_action is not None):
            try:
                if (read_info := getattr(bot, "last_decision_info", None)) is not None:
                    info = read_info()
            except Exception as exc:
                failure = GameFailure("agent_crash", seat, phase, f"{type(exc).__name__}: {exc}")
                break

        try:
            successor = apply_action(state, action, chance=chance)
        except IllegalActionError as exc:
            failure = GameFailure("illegal_action", seat, phase, str(exc))
            break
        except Exception as exc:
            failure = GameFailure("transition_error", seat, phase, f"{type(exc).__name__}: {exc}")
            break
        if recorder is not None:
            recorder.record(successor, telemetry={
                "version": RUNNER_TELEMETRY_VERSION,
                "phase": phase.name,
                "latency_ms": decisions[-1].latency_s * 1000.0,
                "fallback": expired,
                "agent": info,
            })
        if on_action is not None:
            on_action(state, action, info)
        state = successor
        action_count += 1

    if failure is not None:
        stop_reason = StopReason.ERROR
    return GameResult(
        seed, state, stop_reason, (total_vp(state, 0), total_vp(state, 1)), agent_identities,
        tuple(decisions), failure, recorder.finish(stop_reason) if recorder is not None else None,
    )
