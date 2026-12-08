"""Shared validation for training data at the read and write boundaries."""

from __future__ import annotations

import json
import math
from typing import cast

from catan_engine.actions import Action, ActionType
from catan_engine.observation import observation_from_dict

from .schema import (
    TRAINING_DATA_VERSION,
    GameMetadata,
    GameSeeds,
    GameShard,
    TargetProvenance,
    TeacherBudget,
    TrainingRecord,
    canonical_action_id,
)


def _unique_keys(pairs: list[tuple[str, object]]) -> dict:
    result: dict = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _finite_float(text: str) -> float:
    number = float(text)
    if not math.isfinite(number):
        raise ValueError(f"non-finite JSON number {text}")
    return number


def load_json(data: str | bytes) -> object:
    if isinstance(data, bytes):
        data = data.decode("utf-8")
    return json.loads(data, object_pairs_hook=_unique_keys, parse_float=_finite_float, parse_constant=_finite_float)


def _object(value: object, keys: frozenset[str], label: str) -> dict:
    if type(value) is not dict or value.keys() != keys:
        raise ValueError(f"{label} has missing or unexpected fields")
    return value


def _version(value: object) -> None:
    if type(value) is not int or value != TRAINING_DATA_VERSION:
        raise ValueError(f"unsupported training data version: {value!r}")


def _versioned_object(value: object, keys: frozenset[str], label: str) -> dict:
    if type(value) is dict and "version" in value:
        _version(value["version"])
    return _object(value, keys, label)


def _nonempty_string(value: object, label: str) -> None:
    if type(value) is not str or not value.strip():
        raise ValueError(f"{label} must be a nonempty string")
    value.encode("utf-8")


def _nonnegative_int(value: object, label: str) -> None:
    if type(value) is not int or value < 0:
        raise ValueError(f"{label} must be a nonnegative integer")


def validate_game(value: object) -> GameMetadata:
    keys = GameMetadata.__required_keys__
    if type(value) is dict:
        keys = keys | (value.keys() & GameMetadata.__optional_keys__)
    game = _object(value, keys, "game metadata")
    _nonempty_string(game["game_id"], "game_id")
    _nonempty_string(game["board_suite"], "board_suite")
    if "pair_id" in game:
        _nonempty_string(game["pair_id"], "pair_id")
    seeds = _object(game["seeds"], GameSeeds.__required_keys__, "seeds")
    if type(seeds["runner_seed"]) is not int:
        raise ValueError("runner_seed must be an integer")
    _nonnegative_int(seeds["board_seed"], "board_seed")
    return cast(GameMetadata, game)


def validate_shard(value: object) -> GameShard:
    shard = _versioned_object(value, GameShard.__required_keys__, "shard header")
    validate_game(shard["game"])
    _nonnegative_int(shard["written_at_ns"], "written_at_ns")
    _nonnegative_int(shard["record_count"], "record_count")
    winner, truncated = shard["winner"], shard["truncated"]
    if type(truncated) is not bool:
        raise ValueError("shard truncated must be a boolean")
    if truncated:
        if winner is not None:
            raise ValueError("a truncated game has no winner")
    elif type(winner) is not int or winner not in (0, 1):
        raise ValueError("a finished game needs winner 0 or 1")
    return cast(GameShard, shard)


def _validate_action_id(value: object, seat: int) -> None:
    if type(value) is not str:
        raise ValueError("legal_mask must contain canonical action ID strings")
    key = load_json(value)
    if type(key) is not list or len(key) != 3:
        raise ValueError("action ID must encode a three-part engine action key")
    name, player, payload = key
    if type(name) is not str or name not in ActionType.__members__:
        raise ValueError("action ID has an unknown action type")
    if type(player) is not int or player != seat or type(payload) is not list:
        raise ValueError("action ID has an invalid seat or payload")
    if any(type(pair) is not list or len(pair) != 2 or type(pair[0]) is not str for pair in payload):
        raise ValueError("action ID payload must contain key/value pairs")
    action = Action(ActionType[name], seat, dict(payload))
    if canonical_action_id(action) != value:
        raise ValueError("action ID is not in canonical form")


def _validate_provenance(value: object) -> TargetProvenance:
    provenance = _object(value, TargetProvenance.__required_keys__, "target provenance")
    if provenance["teacher_type"] not in ("search_visits", "heuristic_imitation", "value_only"):
        raise ValueError("unknown teacher_type")
    if provenance["teacher_observation"] not in ("fair", "privileged"):
        raise ValueError("unknown teacher_observation")
    if provenance["teacher_type"] != "value_only" and provenance["teacher_observation"] != "fair":
        raise ValueError("policy targets require teacher_observation 'fair'")
    if provenance["agent_spec"] is None and provenance["agent_digest"] is None:
        raise ValueError("target provenance needs an agent spec or digest")
    for field in ("agent_spec", "agent_digest"):
        if provenance[field] is not None:
            _nonempty_string(provenance[field], field)

    budget = provenance["budget"]
    if type(budget) is not dict or not budget.keys() <= TeacherBudget.__annotations__.keys():
        raise ValueError("invalid teacher budget fields")
    for field, limit in budget.items():
        if field == "deadline_ms":
            if type(limit) not in (int, float) or limit < 0 or (type(limit) is float and not math.isfinite(limit)):
                raise ValueError("deadline_ms must be finite and nonnegative")
        else:
            _nonnegative_int(limit, field)
    return cast(TargetProvenance, provenance)


def validate_record(value: object, shard: GameShard, *, after_ply: int) -> TrainingRecord:
    """Validate one row on its own and against its shard's game and outcome."""
    if type(value) is dict and "symmetry" in value:
        raise ValueError("symmetry-augmented records are for in-memory training only")
    record = _versioned_object(value, TrainingRecord.__required_keys__, "training record")
    if validate_game(record["game"]) != shard["game"]:
        raise ValueError("record game metadata does not match shard")
    ply, seat = record["ply"], record["seat"]
    _nonnegative_int(ply, "ply")
    if ply <= after_ply:
        raise ValueError("ply is out of order or duplicated")
    if type(seat) is not int or seat not in (0, 1):
        raise ValueError("seat must be 0 or 1")
    observation = observation_from_dict(record["observation"])
    if any(observation[field] != seat for field in ("player_id", "chooser", "current_player")):
        raise ValueError("observation must be from the choosing seat")

    mask = record["legal_mask"]
    if type(mask) is not list or not mask:
        raise ValueError("legal_mask must be a nonempty list")
    for action_id in mask:
        _validate_action_id(action_id, seat)
    legal = set(mask)
    if mask != sorted(legal):
        raise ValueError("legal_mask must be sorted and unique")
    played = record["action_id"]
    if type(played) is not str or played not in legal:
        raise ValueError("played action_id must be in legal_mask")

    visits = record["visit_counts"]
    if type(visits) is not dict or not visits.keys() <= legal:
        raise ValueError("visit counts contain actions outside legal_mask")
    if any(type(count) is not int or count <= 0 for count in visits.values()):
        raise ValueError("visit counts must be positive integers")
    teacher_action = record["teacher_action_id"]
    if teacher_action is not None and (type(teacher_action) is not str or teacher_action not in legal):
        raise ValueError("teacher_action_id must be in legal_mask")
    teacher = _validate_provenance(record["provenance"])["teacher_type"]
    if bool(visits) != (teacher == "search_visits") or (teacher_action is not None) != (teacher == "heuristic_imitation"):
        raise ValueError("policy targets do not match teacher_type")

    outcome, value_mask, truncated = record["outcome"], record["value_mask"], record["truncated"]
    if type(value_mask) is not bool or type(truncated) is not bool or value_mask == truncated:
        raise ValueError("value_mask must be true exactly when the game is not truncated")
    if value_mask and (type(outcome) is not int or outcome not in (0, 1)):
        raise ValueError("unmasked outcome must be 0 or 1")
    if truncated and outcome is not None:
        raise ValueError("truncated games must have a null outcome")
    if truncated != shard["truncated"]:
        raise ValueError("row truncated flag does not match shard")
    if not truncated and outcome != int(shard["winner"] == seat):
        raise ValueError("row outcome does not match shard winner")
    return cast(TrainingRecord, record)
