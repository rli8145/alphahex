"""Compatibility contract for persisted AlphaHex model checkpoints.

A checkpoint is one JSON object holding every ``CheckpointMetadata`` field plus
``weights``, a map of tensor name to nested lists (a scalar is a bare number).
Loaders reject anything that differs from what the running code expects.
Version 1 is the earlier ``schema_version: 1`` layout without compatibility
metadata. It has no migration.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
from collections.abc import Mapping, Sequence
from typing import Any, Literal, TypedDict

from catan_engine.actions import Action, ActionType

from .schema import canonical_action_id

CHECKPOINT_FORMAT_VERSION = 2
CHECKPOINT_KIND = "mcts_value_network"
MODEL_TYPE = "mlp_value_policy"
DTYPE = "float32"

# "full_state" encoders read the simulator state, including hidden information.
FeatureSource = Literal["full_state", "observation"]
# "policy_label" heads output one logit per coarse label. "canonical_action_id"
# heads score the T4.1 IDs of the legal set and have no fixed output names.
ActionEncoding = Literal["policy_label", "canonical_action_id"]


class CheckpointError(ValueError):
    """A checkpoint is unreadable or incompatible with the running code."""


class FeatureSchema(TypedDict):
    """Ordered model inputs. ``version`` changes when a feature's meaning does."""

    version: int
    source: FeatureSource
    names: list[str]
    digest: str


class ActionSchema(TypedDict):
    """Ordered policy outputs and the T4.1 action ID encoding they assume."""

    encoding: ActionEncoding
    names: list[str]
    canonical_action_id_digest: str
    digest: str


class Architecture(TypedDict):
    model_type: str
    input_size: int
    hidden_size: int
    policy_size: int
    tensors: dict[str, list[int]]


class InferenceBackend(TypedDict):
    """``torch_version`` records the writer and is null when torch was absent."""

    torch_version: str | None
    dtype: str
    device: Literal["any"]


class CheckpointMetadata(TypedDict):
    """``actions`` is null for a model without a policy head.

    ``training`` is free-form JSON provenance. The weights digest does not
    cover it.
    """

    format_version: int
    kind: str
    features: FeatureSchema
    actions: ActionSchema | None
    rules_version: int
    observation_version: int
    training_data_version: int
    architecture: Architecture
    inference: InferenceBackend
    weights_digest: str
    training: dict[str, Any]


def _json_digest(value: object) -> str:
    payload = json.dumps(value, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return hashlib.sha256(payload.encode("ascii")).hexdigest()


def canonical_action_id_digest() -> str:
    """Fingerprint ``canonical_action_id`` on fixed probes, one per payload shape."""
    probes = (
        (ActionType.BUILD_ROAD, {"edge_id": 1}),
        (ActionType.PLAY_ROAD_BUILDING, {"edge_ids": [2, 1]}),
        (ActionType.PLAY_KNIGHT, {"robber_hex_id": 3, "target_player": 1}),
        (ActionType.PLAY_YEAR_OF_PLENTY, {"resources": ["ORE", "LUMBER"]}),
        (ActionType.MARITIME_TRADE, {"give": "WOOL", "receive": "GRAIN"}),
        (ActionType.DISCARD, {"resources": {"BRICK": 2, "ORE": 1}}),
    )
    return _json_digest([canonical_action_id(Action(kind, 0, payload)) for kind, payload in probes])


def feature_schema(names: Sequence[str], *, version: int, source: FeatureSource) -> FeatureSchema:
    return {
        "version": version,
        "source": source,
        "names": list(names),
        "digest": _json_digest([version, source, list(names)]),
    }


def action_schema(encoding: ActionEncoding, names: Sequence[str] = ()) -> ActionSchema:
    probe = canonical_action_id_digest()
    return {
        "encoding": encoding,
        "names": list(names),
        "canonical_action_id_digest": probe,
        "digest": _json_digest([encoding, list(names), probe]),
    }


def mlp_tensor_shapes(input_size: int, hidden_size: int, policy_size: int) -> dict[str, list[int]]:
    """Tensor shapes of the one-hidden-layer model. ``policy_size`` 0 has no policy head."""
    shapes = {
        "hidden_weights": [hidden_size, input_size],
        "hidden_bias": [hidden_size],
        "output_weights": [hidden_size],
        "output_bias": [],
    }
    if policy_size:
        shapes["policy_weights"] = [policy_size, hidden_size]
        shapes["policy_bias"] = [policy_size]
    return shapes


def _flatten(value: object, shape: Sequence[int], name: str) -> list[float]:
    if not shape:
        if type(value) not in (int, float):
            raise CheckpointError(f"shape mismatch in tensor {name!r}: expected a number, got {type(value).__name__}")
        return [value]
    if not isinstance(value, (list, tuple)) or len(value) != shape[0]:
        found = len(value) if isinstance(value, (list, tuple)) else type(value).__name__
        raise CheckpointError(f"shape mismatch in tensor {name!r}: expected length {shape[0]}, got {found}")
    if len(shape) == 1 and all(type(item) in (int, float) for item in value):
        return list(value)
    return [number for item in value for number in _flatten(item, shape[1:], name)]


def tensor_bytes(value: object, shape: Sequence[int], name: str) -> bytes:
    """Check shape and finiteness, then pack row-major little-endian float32."""
    numbers = _flatten(value, shape, name)
    try:
        if not all(map(math.isfinite, numbers)):
            raise CheckpointError(f"non-finite weight in tensor {name!r}")
        return struct.pack(f"<{len(numbers)}f", *numbers)
    except OverflowError as exc:
        raise CheckpointError(f"non-finite weight in tensor {name!r}: value exceeds float32") from exc


def weights_digest(weights: Mapping[str, object], shapes: Mapping[str, Sequence[int]]) -> str:
    """SHA-256 over tensors in name order: a JSON header line, then the float32 bytes."""
    digest = hashlib.sha256()
    for name in sorted(shapes):
        header = json.dumps([name, DTYPE, list(shapes[name])], separators=(",", ":"))
        digest.update(header.encode("ascii") + b"\n")
        digest.update(tensor_bytes(weights[name], shapes[name], name))
    return digest.hexdigest()
