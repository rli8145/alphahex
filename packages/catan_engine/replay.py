"""Versioned AlphaHex replay archive and player projections.

The archive stores a full private ``GameState.to_dict()`` under
``header.initial_state``, including the config, board, starting chance counters
and deck. ``header.seed`` is the match seed and can differ from the snapshot's
``rng_seed``. Ply 0 is the snapshot, and event N produces ply N.

For example, encode a game that stops at its action cap before the first move::

    from catan_engine.state import initialize_game

    initial = initialize_game(seed=42)
    replay = ReplayRecorder(initial, seed=42).finish(StopReason.ACTION_CAP)
    archive = encode_replay(replay)
    restored = decode_replay(json.loads(json.dumps(archive)))
    seat_zero = player_view(replay, 0)

``kind`` distinguishes ``archive``, ``player_view`` and ``legacy_summary``.
Serve archives only to trusted local spectators. A player view omits the seed,
deck, opponent dev identities and hidden VP. It also omits opaque agent metadata,
telemetry, failure detail and the final-state digest. An opponent's draw has
``{"kind": "draw"}`` with no card field. The opponent's final VP is null.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from collections.abc import Iterator
from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from enum import Enum
from functools import lru_cache
from itertools import islice
from pathlib import Path
from time import time

from catan_engine.actions import Action, ActionType, Phase, canonicalize_action
from catan_engine.chance import (
    CHANCE_VERSION,
    ChanceKind,
    ChanceOutcome,
    DrawOutcome,
    RollOutcome,
    ScriptedChance,
    StealOutcome,
    outcome_from_dict,
    outcome_to_dict,
)
from catan_engine.observation import OBSERVATION_VERSION, create_observation
from catan_engine.resources import resource_dict_to_json
from catan_engine.rules import apply_action
from catan_engine.scoring import total_vp
from catan_engine.state import RULES_VERSION, GameState

# Replay archive format versions:
#   1: telemetry and agent descriptors were stored as supplied (non-string keys and tuples
#      could survive in memory but not in JSON); reserved telemetry keys were unchecked.
#   2: telemetry and agents are stored as normalized JSON; non-string keys are rejected and
#      the reserved telemetry keys (latency_ms, phase, fallback) are type-checked.
REPLAY_VERSION = 2
DEFAULT_REPLAY_DIR = Path("data/replays")


class ReplayFormatError(ValueError):
    """A replay is invalid or uses an unsupported format."""


class StopReason(str, Enum):
    FINISHED = "finished"
    TURN_CAP = "turn_cap"
    ACTION_CAP = "action_cap"
    ERROR = "error"


class FailureKind(str, Enum):
    CRASH = "crash"
    ILLEGAL_MOVE = "illegal_move"
    EMPTY_LEGAL = "empty_legal"
    DEADLINE = "deadline"


@dataclass(frozen=True)
class ReplayFailure:
    seat: int
    kind: FailureKind
    detail: str


@dataclass(frozen=True)
class ReplayHeader:
    seed: int
    initial_state: GameState
    agents: tuple[dict | None, dict | None] = (None, None)
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    engine_git_sha: str | None = None
    observation_version: int | None = None
    replay_version: int = REPLAY_VERSION
    rules_version: int = RULES_VERSION
    chance_version: int = CHANCE_VERSION
    engine_git_dirty: bool | None = None


@dataclass(frozen=True)
class ReplayEvent:
    """Telemetry reserves latency_ms (non-negative number), phase (string), and fallback (bool).

    Telemetry is a JSON object with string keys; the decoder checks the reserved keys'
    types. The search lane's telemetry contract owns the remaining keys.
    """

    ply: int
    action: Action
    actor: int
    outcomes: tuple[ChanceOutcome, ...] = ()
    telemetry: dict | None = None


@dataclass(frozen=True)
class ReplayResult:
    winner: int | None
    final_vp: tuple[int, int]
    stop_reason: StopReason
    truncated: bool
    final_state_digest: str
    failure: ReplayFailure | None = None


@dataclass(frozen=True)
class Replay:
    header: ReplayHeader
    events: tuple[ReplayEvent, ...]
    result: ReplayResult


@dataclass(frozen=True)
class LegacyReplay:
    """An old simulator result, with its original fields for summary consumers."""

    summary: dict


def _public_header(header: ReplayHeader) -> dict:
    return {
        "replay_version": header.replay_version,
        "rules_version": header.rules_version,
        "chance_version": header.chance_version,
        "observation_version": header.observation_version,
        "engine_git_sha": header.engine_git_sha,
        "engine_git_dirty": header.engine_git_dirty,
        "created_at": header.created_at,
    }


def _encode_header(header: ReplayHeader) -> dict:
    return {
        **_public_header(header),
        "seed": header.seed,
        "agents": deepcopy(list(header.agents)),
        "initial_state": deepcopy(header.initial_state.to_dict()),
    }


def _encode_event(event: ReplayEvent) -> dict:
    return {
        "ply": event.ply,
        "action": event.action.to_dict(),
        "actor": event.actor,
        "outcomes": [outcome_to_dict(outcome) for outcome in event.outcomes],
    }


def _encode_result(result: ReplayResult) -> dict:
    return {
        "winner": result.winner,
        "final_vp": list(result.final_vp),
        "stop_reason": result.stop_reason.value,
        "truncated": result.truncated,
        "final_state_digest": result.final_state_digest,
        "failure": None if result.failure is None else {
            "seat": result.failure.seat, "kind": result.failure.kind.value, "detail": result.failure.detail,
        },
    }


def encode_replay(replay: Replay | LegacyReplay) -> dict:
    """Encode a typed archive or legacy summary as a JSON object."""
    if isinstance(replay, LegacyReplay):
        return {**deepcopy(replay.summary), "kind": "legacy_summary"}
    header = replay.header
    events = []
    for event in replay.events:
        encoded = _encode_event(event)
        if event.telemetry is not None:
            encoded["telemetry"] = deepcopy(event.telemetry)
        events.append(encoded)
    return {
        "kind": "archive",
        "header": _encode_header(header),
        "events": events,
        "result": _encode_result(replay.result),
    }


def _integer(value: object, name: str, *, minimum: int | None = None) -> int:
    if type(value) is not int or (minimum is not None and value < minimum):
        raise ReplayFormatError(f"invalid {name}: {value!r}")
    return value


def _seat(value: object) -> int:
    if type(value) is not int or value not in (0, 1):
        raise ReplayFormatError(f"invalid seat: {value!r}")
    return value


def _object(value: object, name: str) -> dict:
    if not isinstance(value, dict):
        raise ReplayFormatError(f"{name} must be a JSON object")
    return value


def _check_string_keys(value: object, name: str) -> None:
    """``json.dumps`` silently turns int/bool/None keys into strings, so reject them first."""
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ReplayFormatError(f"{name} must use string keys: {key!r}")
            _check_string_keys(item, name)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _check_string_keys(item, name)


def _normalized_json(value: object, name: str) -> object:
    """Return the JSON round trip of ``value``, so memory matches what a file would hold."""
    try:
        _check_string_keys(value, name)
        return json.loads(json.dumps(value, allow_nan=False))
    except ReplayFormatError:
        raise
    except (TypeError, ValueError, RecursionError) as exc:
        raise ReplayFormatError(f"{name} must be JSON-serializable: {exc}") from exc


def _check_telemetry(telemetry: dict) -> None:
    latency = telemetry.get("latency_ms")
    if "latency_ms" in telemetry and (type(latency) not in (int, float) or latency < 0):
        raise ReplayFormatError(f"telemetry latency_ms must be a non-negative number: {latency!r}")
    if "phase" in telemetry and not isinstance(telemetry["phase"], str):
        raise ReplayFormatError(f"telemetry phase must be a string: {telemetry['phase']!r}")
    if "fallback" in telemetry and type(telemetry["fallback"]) is not bool:
        raise ReplayFormatError(f"telemetry fallback must be a boolean: {telemetry['fallback']!r}")


def _decode_header(data: dict) -> ReplayHeader:
    replay_version = _integer(data["replay_version"], "replay_version")
    if replay_version == 1:
        raise ReplayFormatError(
            f"replay_version 1 archives are no longer supported (current is {REPLAY_VERSION}); re-record the game"
        )
    if replay_version != REPLAY_VERSION:
        raise ReplayFormatError(f"unsupported replay_version: {replay_version}")
    for field_name, version in (("rules_version", RULES_VERSION), ("chance_version", CHANCE_VERSION)):
        if _integer(data[field_name], field_name) != version:
            raise ReplayFormatError(f"unsupported {field_name}: {data[field_name]}")
    agents = data["agents"]
    if not isinstance(agents, list) or len(agents) != 2 or any(
        agent is not None and not isinstance(agent, dict) for agent in agents
    ):
        raise ReplayFormatError("agents must contain two seat descriptors or nulls")
    agents = _normalized_json(agents, "agents")
    created_at = data["created_at"]
    if not isinstance(created_at, str) or datetime.fromisoformat(created_at).utcoffset() is None:
        raise ReplayFormatError("created_at must be an ISO 8601 timestamp with a UTC offset")
    sha = data["engine_git_sha"]
    if sha is not None and not isinstance(sha, str):
        raise ReplayFormatError("engine_git_sha must be a string or null")
    dirty = data["engine_git_dirty"]
    if dirty is not None and type(dirty) is not bool:
        raise ReplayFormatError("engine_git_dirty must be a boolean or null")
    observation_version = data["observation_version"]
    if observation_version is not None:
        _integer(observation_version, "observation_version", minimum=1)
    snapshot = _object(data["initial_state"], "initial_state")
    if _integer(snapshot["rules_version"], "initial_state.rules_version") != RULES_VERSION:
        raise ReplayFormatError("initial state rules_version differs from the replay header")
    counters = _object(snapshot["chance_counters"], "initial_state.chance_counters")
    for kind in ("roll", "steal", "draw"):
        _integer(counters[kind], f"{kind} counter", minimum=0)
    state = GameState.from_dict(deepcopy(snapshot))
    if snapshot != state.to_dict() or len(state.players) != 2:
        raise ReplayFormatError("initial_state must contain a full two-player GameState snapshot")
    return ReplayHeader(
        seed=_integer(data["seed"], "seed"),
        initial_state=state,
        agents=(agents[0], agents[1]),
        created_at=created_at,
        engine_git_sha=sha,
        engine_git_dirty=dirty,
        observation_version=observation_version,
    )


def _decode_event(data: dict, ply: int) -> ReplayEvent:
    decision = _object(data["action"], "action")
    _seat(decision["player_id"])
    _object(decision["payload"], "action payload")
    action = Action.from_dict(deepcopy(decision))
    if action.to_dict() != decision:
        raise ReplayFormatError(f"noncanonical action at ply {ply}")
    outcomes = data["outcomes"]
    if not isinstance(outcomes, list):
        raise ReplayFormatError(f"outcomes must be an array at ply {ply}")
    resolved = tuple(outcome_from_dict(_object(item, "chance outcome")) for item in outcomes)
    telemetry = data.get("telemetry")
    if telemetry is not None:
        _object(telemetry, "telemetry")
        telemetry = _normalized_json(telemetry, "telemetry")
        _check_telemetry(telemetry)
    event = ReplayEvent(data["ply"], action, data["actor"], resolved, telemetry)
    _validate_event(event, ply)
    return event


def _validate_event(event: ReplayEvent, ply: int) -> None:
    if _integer(event.ply, "ply") != ply:
        raise ReplayFormatError(f"expected event ply {ply}, got {event.ply}")
    if _seat(event.actor) != _seat(event.action.player_id):
        raise ReplayFormatError(f"event actor differs from action player at ply {ply}")
    action = event.action
    expected = {
        ActionType.ROLL_DICE: RollOutcome,
        ActionType.STEAL_RESOURCE: StealOutcome,
        ActionType.BUY_DEV_CARD: DrawOutcome,
    }.get(action.type)
    if action.type == ActionType.PLAY_KNIGHT and action.payload.get("target_player") is not None:
        expected = StealOutcome
    resolved = event.outcomes
    if len(resolved) != (0 if expected is None else 1) or (resolved and not isinstance(resolved[0], expected)):
        raise ReplayFormatError(f"unexpected chance outcomes at ply {ply} for {action.type.name}")


def _decode_result(data: dict) -> ReplayResult:
    reason = StopReason(data["stop_reason"])
    winner = data["winner"]
    if winner is not None:
        _seat(winner)
    if (winner is not None) != (reason == StopReason.FINISHED):
        raise ReplayFormatError("winner is required exactly when stop_reason is finished")
    scores = data["final_vp"]
    if not isinstance(scores, list) or len(scores) != 2:
        raise ReplayFormatError("final_vp must contain one score per seat")
    final_vp = (_integer(scores[0], "final VP", minimum=0), _integer(scores[1], "final VP", minimum=0))
    truncated = data["truncated"]
    if type(truncated) is not bool or truncated != (reason in (StopReason.TURN_CAP, StopReason.ACTION_CAP)):
        raise ReplayFormatError("truncated must be true exactly for turn_cap and action_cap")
    digest = data["final_state_digest"]
    if not isinstance(digest, str) or len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
        raise ReplayFormatError("final_state_digest must be a lowercase SHA-256 hex digest")
    failure_data = data["failure"]
    if (failure_data is not None) != (reason == StopReason.ERROR):
        raise ReplayFormatError("failure is required exactly when stop_reason is error")
    failure = None
    if failure_data is not None:
        failure_data = _object(failure_data, "failure")
        if failure_data.keys() != {"seat", "kind", "detail"} or not isinstance(failure_data["detail"], str):
            raise ReplayFormatError("failure must contain seat, kind, and a detail string")
        failure = ReplayFailure(_seat(failure_data["seat"]), FailureKind(failure_data["kind"]), failure_data["detail"])
    return ReplayResult(winner, final_vp, reason, truncated, digest, failure)


def decode_replay(data: dict) -> Replay | LegacyReplay:
    """Validate an archive JSON object or recognize a summary-only legacy file."""
    try:
        _object(data, "replay")
        kind = data.get("kind")
        legacy_fields = {"seed", "winner", "final_score", "final_state_summary", "action_log", "turn_count"}
        archive_fields = {"header", "events", "replay_version"}
        if kind == "legacy_summary" or (
            kind is None and legacy_fields.intersection(data) and not archive_fields.intersection(data)
        ):
            return LegacyReplay(deepcopy({key: value for key, value in data.items() if key != "kind"}))
        if kind != "archive":
            raise ReplayFormatError(f"expected archive or legacy_summary, got {kind!r}")
        header = _decode_header(_object(data["header"], "header"))
        events = data["events"]
        if not isinstance(events, list):
            raise ReplayFormatError("events must be an array")
        return Replay(
            header,
            tuple(_decode_event(_object(event, "event"), ply) for ply, event in enumerate(events, 1)),
            _decode_result(_object(data["result"], "result")),
        )
    except ReplayFormatError:
        raise
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise ReplayFormatError(f"invalid replay: {exc}") from exc


def player_view(replay: Replay, seat: int) -> dict:
    """Project an archive for one seat under AlphaHex's public-resource policy."""
    if not isinstance(replay, Replay):
        raise ReplayFormatError("player views require an archival replay")
    _seat(seat)
    initial = replay.header.initial_state
    observation = create_observation(initial, seat)
    for public_player, player in zip(observation["public_players"], initial.players, strict=True):
        public_player["resources"] = resource_dict_to_json(player.resources)
        public_player["new_dev_card_count"] = sum(player.new_dev_cards.values())
    events = []
    for event in replay.events:
        encoded = _encode_event(event)
        if event.actor != seat:
            encoded["outcomes"] = [
                {"kind": "draw"} if isinstance(outcome, DrawOutcome) else outcome_to_dict(outcome)
                for outcome in event.outcomes
            ]
        events.append(encoded)
    result = _encode_result(replay.result)
    result["final_vp"][1 - seat] = None
    del result["final_state_digest"]
    if result["failure"] is not None:
        del result["failure"]["detail"]
    return {
        "kind": "player_view",
        "seat": seat,
        "header": {
            **_public_header(replay.header),
            "initial_state": {
                **observation,
                "config": initial.config.to_dict(),
                "dev_cards_remaining": len(initial.dev_card_deck),
                "turn_owner": initial.turn_owner(),
                "chance_counters": asdict(initial.chance_counters),
                "setup_step": initial.setup_step,
                "pending_setup_node": initial.pending_setup_node,
                "pending_discards": sorted(initial.pending_discards),
                "pending_robber_player": initial.pending_robber_player,
                "legal_steal_targets": list(initial.legal_steal_targets),
                "pending_road_building": initial.pending_road_building,
                "seven_roll_history": list(initial.seven_roll_history),
            },
        },
        "events": events,
        "result": result,
    }


@lru_cache(maxsize=1)
def _engine_git_info() -> tuple[str | None, bool | None]:
    root = Path(__file__).resolve().parents[2]
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            stderr=subprocess.DEVNULL,
            encoding="ascii",
            timeout=2,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None, None
    try:
        status = subprocess.check_output(["git", "status", "--porcelain"], cwd=root, stderr=subprocess.DEVNULL, timeout=2)
    except (OSError, subprocess.SubprocessError):
        return sha, None
    return sha, bool(status.strip())


def _logged_outcomes(entry: dict) -> list[dict]:
    return [event for event in (entry.get("chance"), entry.get("_private", {}).get("chance")) if event is not None]


def _outcome_kind(outcome: ChanceOutcome) -> ChanceKind:
    return ChanceKind(outcome_to_dict(outcome)["kind"])


def _scores(state: GameState) -> tuple[int, int]:
    return total_vp(state, 0), total_vp(state, 1)


def state_digest(state: GameState) -> str:
    """SHA-256 of state.to_dict() encoded as sorted compact UTF-8 JSON."""
    payload = json.dumps(state.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _verify_result(state: GameState, result: ReplayResult) -> None:
    if (
        (state.phase == Phase.GAME_OVER) != (result.stop_reason == StopReason.FINISHED)
        or state.winner != result.winner
        or _scores(state) != result.final_vp
    ):
        raise ReplayFormatError("replay result differs from the final state")
    if state_digest(state) != result.final_state_digest:
        raise ReplayFormatError("final_state_digest differs from the reconstructed state")


class ReplayRecorder:
    """Capture a private snapshot and the engine log entry from each successful move.

    Pass the chance root seed explicitly. Call ``record`` once after each
    ``apply_action``, then ``finish`` with the runner's stop reason. A rejected
    decision does not produce an event.
    """

    def __init__(
        self,
        initial_state: GameState,
        *,
        seed: int,
        agents: tuple[dict | None, dict | None] = (None, None),
        engine_git_sha: str | None = None,
        observation_version: int | None = OBSERVATION_VERSION,
        engine_git_dirty: bool | None = None,
    ) -> None:
        local_sha, local_dirty = _engine_git_info()
        revision = local_sha if engine_git_sha is None else engine_git_sha
        if engine_git_dirty is None and revision == local_sha:
            engine_git_dirty = local_dirty
        header = ReplayHeader(
            seed=seed,
            initial_state=initial_state,
            agents=agents,
            engine_git_sha=revision,
            engine_git_dirty=engine_git_dirty,
            observation_version=observation_version,
        )
        self._header = _decode_header(_encode_header(header))
        self._state = self._header.initial_state
        self._events: list[ReplayEvent] = []

    def record(self, state: GameState, *, telemetry: dict | None = None) -> None:
        """Append the resolved event for the latest successful transition."""
        initial = self._header.initial_state
        if (
            state.rng_seed != initial.rng_seed
            or state.config != initial.config
            or state.board.hexes != initial.board.hexes
            or state.board.nodes != initial.board.nodes
            or state.board.edges != initial.board.edges
        ):
            raise ReplayFormatError("record expects a state from the same game (board, config, and seed)")
        prior_log = self._state.action_log
        log = state.action_log
        if len(log) != len(prior_log) + 1 or log[:-1] != prior_log:
            raise ReplayFormatError("record expects the next state after one successful action")
        entry = log[-1]
        ply = len(self._events) + 1
        decision = Action.from_dict(entry)
        event = _decode_event({
            "ply": ply,
            "actor": decision.player_id,
            "action": decision.to_dict(),
            "outcomes": _logged_outcomes(entry),
            "telemetry": telemetry,
        }, ply)
        counters = replace(self._state.chance_counters)
        for outcome in event.outcomes:
            counter = _outcome_kind(outcome).value
            setattr(counters, counter, getattr(counters, counter) + 1)
        if counters != state.chance_counters:
            raise ReplayFormatError(f"chance counters differ from the recorded outcomes at ply {ply}")
        self._events.append(event)
        self._state = state

    def finish(self, stop_reason: StopReason, *, failure: ReplayFailure | None = None) -> Replay:
        """Produce an archive with the runner's result and the final engine scores."""
        truncated = stop_reason in (StopReason.TURN_CAP, StopReason.ACTION_CAP)
        result = ReplayResult(self._state.winner, _scores(self._state), stop_reason, truncated, state_digest(self._state), failure)
        _decode_result(_encode_result(result))
        _verify_result(self._state, result)
        return Replay(self._header, tuple(self._events), result)


def reconstruct(replay: Replay) -> Iterator[GameState]:
    """Yield the initial state and each subsequent state from resolved outcomes.

    Viewers can call ``list(reconstruct(replay))`` once and index the snapshots.
    ``state_at`` replays from ply 0 for each call.
    """
    if not isinstance(replay, Replay):
        raise ReplayFormatError("reconstruction requires an archival replay")
    state = _decode_header(_encode_header(replay.header)).initial_state
    result = _decode_result(_encode_result(replay.result))
    if not replay.events:
        _verify_result(state, result)
    yield state.clone()
    for ply, event in enumerate(replay.events, 1):
        _validate_event(event, ply)
        decision = canonicalize_action(event.action)
        outcomes = {}
        for outcome in event.outcomes:
            kind = _outcome_kind(outcome)
            outcomes[kind, getattr(state.chance_counters, kind.value)] = outcome
        try:
            state = apply_action(state, decision, chance=ScriptedChance(outcomes))
        except (LookupError, ValueError) as exc:
            raise ReplayFormatError(f"invalid transition at ply {ply}: {exc}") from exc
        entry = state.action_log[-1]
        if Action.from_dict(entry).to_dict() != decision.to_dict():
            raise ReplayFormatError(f"noncanonical action at ply {ply}")
        if decision is not event.action:
            # Year of Plenty used to log the requested pair order. Rules v4 canonicalizes it,
            # and replay v2 archives are recorded under v4 (the recorder reads the canonical
            # log entry), so only a hand-built v4 archive can carry a noncanonical pair.
            # Preserve its order for the exact historical state and digest.
            entry["payload"] = event.action.to_dict()["payload"]
        if ply == len(replay.events):
            _verify_result(state, result)
        yield state.clone()


def state_at(replay: Replay, ply: int) -> GameState:
    """Replay from ply zero to the requested snapshot.

    For multiple frames, consume ``reconstruct`` once and index the resulting list.
    """
    if not isinstance(replay, Replay):
        raise ReplayFormatError("reconstruction requires an archival replay")
    if type(ply) is not int or not 0 <= ply <= len(replay.events):
        raise IndexError(f"replay ply out of range: {ply!r}")
    return next(islice(reconstruct(replay), ply, None))


def save_replay(result: Replay | LegacyReplay | dict, path: str | None = None) -> str:
    """Save a typed archive or a legacy simulator result without changing old call sites."""
    payload = result if isinstance(result, dict) else encode_replay(result)
    if payload.get("kind") == "archive":
        decode_replay(payload)
        seed = payload["header"]["seed"]
    else:
        seed = payload.get("seed", 0)
    replay_dir = DEFAULT_REPLAY_DIR
    if path is None:
        stamp = int(time() * 1000)
        target = replay_dir / f"replay_seed_{seed}_{stamp}.json"
    else:
        target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    return str(target)


def list_replays() -> list[str]:
    DEFAULT_REPLAY_DIR.mkdir(parents=True, exist_ok=True)
    return sorted(path.name for path in DEFAULT_REPLAY_DIR.glob("*.json"))


def load_replay(filename: str) -> dict:
    """Read a validated JSON object for existing API and spectator consumers."""
    safe_name = Path(filename).name
    path = DEFAULT_REPLAY_DIR / safe_name
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, UnicodeError) as exc:
        raise ReplayFormatError(f"invalid replay JSON: {exc}") from exc
    return encode_replay(decode_replay(payload))
