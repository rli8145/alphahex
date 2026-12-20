"""Strict two-seat matches with independent environment and agent randomness."""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import dataclass, replace
from time import perf_counter
from typing import Literal, Protocol

from catan_engine.actions import Action, IllegalActionError, Phase
from catan_engine.chance import SeededChance, derive_seed
from catan_engine.observation import OBSERVATION_VERSION, Observation, create_observation, determinize
from catan_engine.replay import FailureKind, Replay, ReplayFailure, ReplayRecorder, StopReason, _normalized_json
from catan_engine.rules import apply_action, get_legal_actions, pending_chance
from catan_engine.scoring import total_vp
from catan_engine.state import GameConfig, GameState, initialize_game
from catan_eval.agents import Agent, AgentIdentity, _RegisteredAgent, create_agent

RUNNER_TELEMETRY_VERSION = 1


@dataclass(frozen=True)
class Decision:
    seat: int
    phase: Phase
    latency_s: float
    deadline_fallback: bool = False
    telemetry_error: str | None = None
    # A late action the agent reported as a proven immediate win: kept, latency records
    # the overshoot (search lane T2.9 guarantee).
    late_proven_win: bool = False


@dataclass(frozen=True)
class GameFailure:
    kind: Literal["agent_crash", "illegal_action", "empty_legal_set", "transition_error", "recorder_error"]
    seat: int
    phase: Phase
    message: str
    ply: int | None = None
    exception_type: str | None = None


@dataclass(frozen=True)
class GameResult:
    """Match outcome and runner metadata.

    ``agent_observation_only`` identifies each registered seat's information
    access. True means seat observation only, False means private state
    access, and None means the runner cannot attest to the agent's access.
    """

    seed: int
    state: GameState
    stop_reason: StopReason
    final_score: tuple[int, int]
    agents: tuple[AgentIdentity | None, AgentIdentity | None]
    decisions: tuple[Decision, ...] = ()
    failure: GameFailure | None = None
    replay: Replay | None = None
    recorder_failure: GameFailure | None = None
    agent_observation_only: tuple[bool | None, bool | None] = (None, None)

    @property
    def winner(self) -> int | None:
        return self.state.winner if self.stop_reason == StopReason.FINISHED else None

    @property
    def truncated(self) -> bool:
        return self.stop_reason in (StopReason.TURN_CAP, StopReason.ACTION_CAP)

    @property
    def replay_complete(self) -> bool:
        return self.replay is not None and (self.failure is None or self.failure.kind != "recorder_error")

    def errors(self, kind: str) -> int:
        return sum(error is not None and error.kind == kind for error in (self.failure, self.recorder_failure))


# V1 delivers the runner's perf_counter interval after a decision returns.
DECISION_WINDOW_VERSION = 1


class DecisionWindowObserver(Protocol):
    """Receive a completed decision interval in perf_counter seconds, outside the clock."""

    def __call__(self, started: float, ended: float, /) -> None: ...


ActionObserver = Callable[[GameState, Action, dict | None], None]


def _is_verified_proven_win(bot, state: GameState, action: Action, seat: int) -> bool:
    """Whether a late action may be kept: the agent claims a proven win
    (DecisionTelemetry.proven_win) and the action involves no chance at all and wins for
    ``seat`` on the true state.

    Chance-free is the fair rule: the verdict then can't depend on hidden information
    (the deck order or composition, or the other player's hidden cards). Dev-card
    purchases and knights that steal are never kept late.
    """
    read_info = getattr(bot, "last_decision_info", None)
    if read_info is None:
        return False
    try:
        info = read_info()
    except Exception:
        return False
    if not (isinstance(info, dict) and info.get("proven_win") is True):
        return False
    try:
        return pending_chance(state, action) is None and apply_action(state, action).winner == seat
    except Exception:
        return False


def play_game(
    seats: Sequence[str | Agent],
    *,
    seed: int,
    config: GameConfig | None = None,
    starting_player: int | None = None,
    max_turns: int = 1000,
    max_actions: int | None = None,
    record_replay: bool = False,
    deadline_s: float | None = None,
    on_action: ActionObserver | None = None,
    on_decision_window: DecisionWindowObserver | None = None,
    describe_agents: bool = True,
    from_observation: Observation | None = None,
) -> GameResult:
    """Play a match. deadline_s is a per-decision budget in seconds.

    Stop at the first failure and preserve the last committed engine state. A
    cap is a draw. on_action receives the read-only pre-move state, accepted
    action and optional agent telemetry after each successful transition.
    Recording failures retain a decided winner and may return a replay prefix.
    Their ply identifies the attempted move, or the count of committed moves
    when opening or finalizing the recorder. When a game already has a failure,
    an additional recording failure is reported separately. Telemetry reads
    that raise are logged on the decision. The action proceeds and the observer
    receives None for its telemetry.

    initialize_game currently takes one seed for the board, shuffled deck and
    default starting seat. All three use the derived board seed unless the
    caller explicitly supplies starting_player. The board seed is a 256-bit
    integer. JavaScript consumers should preserve its decimal representation
    losslessly rather than round-tripping it through Number. SeededChance takes
    the root seed and derives independent streams by event kind and ordinal.
    Trainers may omit identity generation when they do not record a replay.
    Offline leaf probes may start in a sampled world from a seat observation.
    These continuations cannot be recorded as fresh-board replays.
    """
    if len(seats) != 2:
        raise ValueError("exactly two seats are required")
    if max_turns < 0 or (max_actions is not None and max_actions < 0):
        raise ValueError("game caps must be nonnegative")
    if deadline_s is not None and (not math.isfinite(deadline_s) or deadline_s < 0):
        raise ValueError("deadline_s must be finite and nonnegative")
    action_cap = max_actions if max_actions is not None else max_turns * 200
    if from_observation is not None:
        if record_replay or config is not None or starting_player is not None:
            raise ValueError("observation continuations cannot override setup or produce replays")
        state = determinize(from_observation, random.Random(derive_seed(seed, "continuation")))
    else:
        board_seed = derive_seed(seed, "board")
        state = initialize_game(seed=board_seed)
        if starting_player is None:
            starting_player = state.config.starting_player
        if starting_player not in (0, 1):
            raise ValueError("starting_player must be 0 or 1")
        state.config = replace(config or state.config, starting_player=starting_player)
        state.current_player = starting_player
    bots = tuple(create_agent(seat) if isinstance(seat, str) else seat for seat in seats)
    observation_only = tuple(bot.name != "legacy" if isinstance(bot, _RegisteredAgent) else None for bot in bots)
    chance = SeededChance(seed)
    rngs = [random.Random(derive_seed(seed, f"agent/{seat}")) for seat in range(2)]
    identities: list[AgentIdentity | None] = [None, None]
    decisions: list[Decision] = []
    failure = recorder_failure = None

    for seat, bot in enumerate(bots):
        try:
            if (describe_agents or record_replay) and (describe := getattr(bot, "describe", None)) is not None:
                identities[seat] = describe()
            if (reset := getattr(bot, "reset", None)) is not None:
                reset(seat)
        except Exception as exc:
            failure = GameFailure("agent_crash", seat, state.phase, f"{type(exc).__name__}: {exc}")
            break

    agent_identities = (identities[0], identities[1])
    recorder = None
    if record_replay:
        try:
            recorder = ReplayRecorder(state, seed=seed, agents=agent_identities, observation_version=OBSERVATION_VERSION)
        except Exception as exc:
            error = _recorder_failure(exc, state.current_player, state.phase, ply=0)
            if failure is None:
                failure = error
            else:
                recorder_failure = error
    action_count = 0
    stop_reason = StopReason.ERROR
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

        seat, phase = state.current_player, state.phase
        bot = bots[seat]
        # Only the frozen legacy adapter gets a detached private snapshot.
        legacy_state = deepcopy(state) if observation_only[seat] is False else None
        legal = get_legal_actions(state)
        if not legal:
            failure = GameFailure("empty_legal_set", seat, phase, "nonterminal state has no legal actions")
            break
        observation = create_observation(state, seat)
        if legacy_state is not None:
            observation["_state"] = legacy_state
        # The agent's clock starts once the referee has listed the legal actions and built
        # the observation: a huge discard list (~96k bundles) is the runner's cost, not
        # the agent's budget.
        started = perf_counter()
        deadline = started + deadline_s if deadline_s is not None else None
        asked = deadline is None or perf_counter() < deadline
        try:
            if not asked:
                action = legal[0]
            elif deadline is None:
                action = bot.choose_action(observation, legal.copy(), rngs[seat])
            else:
                action = bot.choose_action(observation, legal.copy(), rngs[seat], deadline=deadline)
        except Exception as exc:
            ended = perf_counter()
            # Report the crashed window too, so per-decision observers stay aligned
            # with the recorded decisions and the crash is journaled, not lost.
            if on_decision_window is not None:
                on_decision_window(started, ended)
            decisions.append(Decision(seat, phase, ended - started))
            failure = GameFailure("agent_crash", seat, phase, f"{type(exc).__name__}: {exc}")
            break

        ended = perf_counter()
        if on_decision_window is not None:
            on_decision_window(started, ended)
        if legacy_state is not None and legacy_state != state:
            decisions.append(Decision(seat, phase, ended - started))
            failure = GameFailure("agent_crash", seat, phase, "agent mutated its observation state")
            break
        if not isinstance(action, Action) or action not in legal:
            decisions.append(Decision(seat, phase, ended - started))
            failure = GameFailure("illegal_action", seat, phase, f"agent returned {action!r}")
            break
        expired = deadline is not None and ended >= deadline
        late_proven_win = asked and expired and _is_verified_proven_win(bot, state, action, seat)
        if late_proven_win:
            expired = False
        decisions.append(
            Decision(seat, phase, ended - started, deadline_fallback=expired, late_proven_win=late_proven_win)
        )
        if expired:
            action = legal[0]

        info = replay_info = None
        if asked and (recorder is not None or (on_action is not None and not expired)):
            try:
                if (read_info := getattr(bot, "last_decision_info", None)) is not None:
                    info = read_info()
                if recorder is not None and info is not None:
                    if not isinstance(info, dict):
                        raise ValueError("agent telemetry must be a JSON object")
                    replay_info = _normalized_json(info, "agent telemetry")
            except Exception as exc:
                decisions[-1] = replace(decisions[-1], telemetry_error=f"{type(exc).__name__}: {exc}")

        try:
            successor = apply_action(state, action, chance=chance)
        except IllegalActionError as exc:
            failure = GameFailure("illegal_action", seat, phase, str(exc))
            break
        except Exception as exc:
            failure = GameFailure("transition_error", seat, phase, f"{type(exc).__name__}: {exc}")
            break
        if recorder is not None:
            try:
                recorder.record(successor, telemetry={
                    "version": RUNNER_TELEMETRY_VERSION,
                    "phase": phase.name,
                    "latency_ms": decisions[-1].latency_s * 1000.0,
                    "fallback": expired,
                    "agent": replay_info,
                })
            except Exception as exc:
                failure = _recorder_failure(exc, seat, phase, ply=action_count + 1)
                if successor.phase != Phase.GAME_OVER:
                    break
                stop_reason = StopReason.FINISHED
        if on_action is not None:
            on_action(state, action, None if expired else info)
        state = successor
        action_count += 1

    replay = None
    if recorder is not None:
        try:
            if failure is None:
                replay = recorder.finish(stop_reason)
            else:
                replay = recorder.finish(StopReason.ERROR, failure=_replay_failure(failure))
        except Exception as exc:
            error = _recorder_failure(exc, state.current_player, state.phase, ply=action_count)
            if failure is None:
                failure = error
            else:
                recorder_failure = error
            if stop_reason != StopReason.FINISHED:
                stop_reason = StopReason.ERROR
    return GameResult(
        seed, state, stop_reason, (total_vp(state, 0), total_vp(state, 1)), agent_identities,
        tuple(decisions), failure, replay, recorder_failure,
        agent_observation_only=(observation_only[0], observation_only[1]),
    )


def _recorder_failure(exc: Exception, seat: int, phase: Phase, *, ply: int) -> GameFailure:
    return GameFailure("recorder_error", seat, phase, str(exc), ply=ply, exception_type=type(exc).__name__)


_REPLAY_FAILURE_KINDS = {
    "agent_crash": FailureKind.CRASH,
    "illegal_action": FailureKind.ILLEGAL_MOVE,
    "empty_legal_set": FailureKind.EMPTY_LEGAL,
    "transition_error": FailureKind.CRASH,
    "recorder_error": FailureKind.CRASH,
}


def _replay_failure(failure: GameFailure) -> ReplayFailure:
    """Map a runner failure onto the replay contract's failure record."""
    kind = _REPLAY_FAILURE_KINDS.get(failure.kind, FailureKind.CRASH)
    detail = f"{failure.kind}: {failure.message}"
    if failure.kind == "recorder_error":
        detail = f"{failure.kind} at {failure.phase.name} ply {failure.ply}: {failure.exception_type}: {failure.message}"
    return ReplayFailure(failure.seat, kind, detail)
