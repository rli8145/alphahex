"""Shared contract for strict two-seat matches."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

from catan_engine.actions import Action, Phase
from catan_engine.replay import Replay, StopReason
from catan_engine.state import GameConfig, GameState
from catan_eval.agents import Agent, AgentIdentity

# The engine observation is currently unversioned, pending T2.3.
OBSERVATION_VERSION: int | None = None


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
    """
    raise NotImplementedError("strict runner implementation pending")
