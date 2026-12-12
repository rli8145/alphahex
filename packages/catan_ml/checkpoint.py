"""Compatibility contract for persisted AlphaHex model checkpoints.

A checkpoint is one JSON object holding every ``CheckpointMetadata`` field plus
``weights``, a map of tensor name to nested lists (a scalar is a bare number).
Loaders reject anything that differs from what the running code expects.
Version 1 is the earlier ``schema_version: 1`` layout without compatibility
metadata. It has no migration.

The same envelope holds other model kinds. A kind supplies its own name and
``ArchitectureLayout``, and a loader accepts only the kind it asks for. The
defaults describe the MCTS value network.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import struct
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from time import sleep
from typing import Any, Literal, TypedDict, cast

from catan_engine.actions import Action, ActionType
from catan_engine.observation import OBSERVATION_VERSION
from catan_engine.state import RULES_VERSION

from ._validation import _unique_keys
from .schema import TRAINING_DATA_VERSION, canonical_action_id

CHECKPOINT_FORMAT_VERSION = 2
CHECKPOINT_KIND = "mcts_value_network"
MODEL_TYPE = "mlp_value_policy"
DTYPE = "float32"
RETRAIN_HINT = "Legacy --fresh training is retired. Run `python -m catan_ml.cycle` for a new offline model."
# Windows can refuse to replace a file while a reader holds it.
_REPLACE_DELAYS_S = (0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64)
_MAX_SHOWN = 200

# "full_state" encoders read the simulator state, including hidden information.
FeatureSource = Literal["full_state", "observation"]
# "policy_label" heads output one logit per coarse label. "canonical_action_id"
# heads score the T4.1 IDs of the legal set and have no fixed output names.
ActionEncoding = Literal["policy_label", "canonical_action_id"]


class CheckpointError(ValueError):
    """A checkpoint is unreadable or incompatible with the running code."""


class RetryableCheckpointError(CheckpointError):
    """The snapshot could not be read or may reflect an incomplete publish."""


class FeatureSchema(TypedDict):
    """Ordered model inputs. ``version`` changes when a feature's meaning does."""

    version: int
    source: FeatureSource
    names: list[str]
    digest: str


class ActionSchema(TypedDict):
    """Ordered policy outputs and the T4.1 action ID encoding they assume.

    ``version`` changes when the mapping from an action to an output does.
    """

    version: int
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


def action_schema(encoding: ActionEncoding, names: Sequence[str] = (), *, version: int) -> ActionSchema:
    probe = canonical_action_id_digest()
    return {
        "version": version,
        "encoding": encoding,
        "names": list(names),
        "canonical_action_id_digest": probe,
        "digest": _json_digest([version, encoding, list(names), probe]),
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


def _torch_version() -> str | None:
    try:
        import torch
    except ImportError:
        return None
    return str(torch.__version__)


def _nest(numbers: Sequence[float], shape: Sequence[int]) -> Any:
    if not shape:
        return numbers[0]
    if len(shape) == 1:
        return list(numbers)
    step = len(numbers) // shape[0]
    return [_nest(numbers[start : start + step], shape[1:]) for start in range(0, len(numbers), step)]


def _float32_values(value: object, shape: Sequence[int], name: str) -> Any:
    """The nested values exactly as float32 holds them, the form the digest covers."""
    packed = tensor_bytes(value, shape, name)
    return _nest(struct.unpack(f"<{len(packed) // 4}f", packed), shape)


def _clip(text: str) -> str:
    """Bound text taken from a file before it goes into an error message."""
    return text if len(text) <= _MAX_SHOWN else text[: _MAX_SHOWN - 3] + "..."


def _shown(value: object) -> str:
    return _clip(repr(value))


def _check_tensor_names(found: object, shapes: Mapping[str, object]) -> None:
    if not isinstance(found, Mapping) or set(found) != set(shapes):
        names = sorted(found) if isinstance(found, Mapping) else found
        raise CheckpointError(f"shape mismatch: expected tensors {sorted(shapes)}, got {_shown(names)}")


# Builds one model kind's architecture from its schemas and a checked hidden size.
ArchitectureLayout = Callable[[FeatureSchema, ActionSchema | None, int], Architecture]


def _architecture(
    features: FeatureSchema, actions: ActionSchema | None, hidden_size: object, layout: ArchitectureLayout
) -> Architecture:
    if type(hidden_size) is not int or hidden_size < 1:
        raise CheckpointError(f"shape mismatch: hidden_size must be a positive integer, got {_shown(hidden_size)}")
    return layout(features, actions, hidden_size)


def _value_layout(features: FeatureSchema, actions: ActionSchema | None, hidden_size: int) -> Architecture:
    input_size = len(features["names"])
    policy_size = len(actions["names"]) if actions is not None else 0
    return {
        "model_type": MODEL_TYPE,
        "input_size": input_size,
        "hidden_size": hidden_size,
        "policy_size": policy_size,
        "tensors": mlp_tensor_shapes(input_size, hidden_size, policy_size),
    }


def save_checkpoint(
    path: str | Path,
    weights: Mapping[str, Any],
    *,
    features: FeatureSchema,
    actions: ActionSchema | None,
    hidden_size: int,
    training: Mapping[str, Any] | None = None,
    kind: str = CHECKPOINT_KIND,
    layout: ArchitectureLayout = _value_layout,
) -> Path:
    """Validate and atomically publish a checkpoint. Weights may be lists or tensors."""
    architecture = _architecture(features, actions, hidden_size, layout)
    shapes = architecture["tensors"]
    _check_tensor_names(weights, shapes)
    stored = {}
    for name, shape in shapes.items():
        value = weights[name]
        if hasattr(value, "detach"):
            value = value.detach().cpu().tolist()
        stored[name] = _float32_values(value, shape, name)
    metadata: CheckpointMetadata = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "kind": kind,
        "features": features,
        "actions": actions,
        "rules_version": RULES_VERSION,
        "observation_version": OBSERVATION_VERSION,
        "training_data_version": TRAINING_DATA_VERSION,
        "architecture": architecture,
        "inference": {"torch_version": _torch_version(), "dtype": DTYPE, "device": "any"},
        "weights_digest": weights_digest(stored, shapes),
        "training": dict(training or {}),
    }
    payload = json.dumps({**metadata, "weights": stored}, indent=2, sort_keys=True) + "\n"

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temp_name = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
    temp = Path(temp_name)
    try:
        with open(descriptor, "w", encoding="utf-8") as handle:
            # mkstemp is owner-only, but the server may run as another user than the trainer.
            os.chmod(temp, 0o644)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        for delay in _REPLACE_DELAYS_S:
            try:
                os.replace(temp, target)
                break
            except PermissionError:
                sleep(delay)
        else:
            os.replace(temp, target)
    finally:
        temp.unlink(missing_ok=True)
    return target


def _check_version(data: Mapping[str, object], field: str, expected: int) -> None:
    found = data.get(field)
    if type(found) is not int or found != expected:
        raise CheckpointError(f"{field} mismatch: checkpoint has {_shown(found)}, this code requires {expected}")


def _check_schema(found: object, expected: Mapping[str, object] | None, label: str) -> None:
    if found == expected:
        return
    if not isinstance(found, dict) or expected is None:
        presence = "has none" if found is None else "has one"
        raise CheckpointError(f"{label} schema mismatch: checkpoint {presence}, which this code does not expect")
    for field, value in expected.items():
        actual = found.get(field)
        if actual == value:
            continue
        if field == "names" and isinstance(actual, list):
            if len(actual) != len(value):
                detail = f"checkpoint has {len(actual)}, this code has {len(value)}"
            else:
                index = next(i for i, pair in enumerate(zip(actual, value)) if pair[0] != pair[1])
                detail = f"index {index} is {_shown(actual[index])} in the checkpoint and {value[index]!r} in this code"
        else:
            detail = f"checkpoint has {_shown(actual)}, this code requires {_shown(value)}"
        raise CheckpointError(f"{label} schema mismatch in {field}: {detail}")
    raise CheckpointError(f"{label} schema mismatch: unexpected fields {_shown(sorted(set(found) - set(expected)))}")


def _verify(
    data: object, features: FeatureSchema, actions: ActionSchema | None, kind: str, layout: ArchitectureLayout
) -> tuple[CheckpointMetadata, dict[str, Any]]:
    if not isinstance(data, dict) or "format_version" not in data:
        network = data.get("network") if isinstance(data, dict) else None
        size = f" ({_shown(network.get('input_size'))} inputs)" if isinstance(network, dict) else ""
        raise CheckpointError(
            f"legacy checkpoint without compatibility metadata{size}. It cannot be converted because it "
            f"does not record the features or rules it was trained with. {RETRAIN_HINT}"
        )
    _check_version(data, "format_version", CHECKPOINT_FORMAT_VERSION)
    keys = CheckpointMetadata.__required_keys__ | {"weights"}
    if set(data) != keys:
        raise CheckpointError(
            f"malformed checkpoint: missing fields {sorted(keys - set(data))}, "
            f"unexpected fields {_shown(sorted(set(data) - keys))}"
        )
    if data["kind"] != kind:
        raise CheckpointError(f"kind mismatch: checkpoint has {_shown(data['kind'])}, expected {kind!r}")
    _check_version(data, "rules_version", RULES_VERSION)
    _check_version(data, "observation_version", OBSERVATION_VERSION)
    _check_version(data, "training_data_version", TRAINING_DATA_VERSION)
    _check_schema(data["features"], features, "feature")
    _check_schema(data["actions"], actions, "action")

    inference = data["inference"]
    if not isinstance(inference, dict) or (inference.get("dtype"), inference.get("device")) != (DTYPE, "any"):
        raise CheckpointError(f"inference backend mismatch: need {DTYPE} on any device, got {_shown(inference)}")
    declared = data["architecture"]
    if not isinstance(declared, dict):
        raise CheckpointError("shape mismatch: architecture is not an object")
    architecture = _architecture(features, actions, declared.get("hidden_size"), layout)
    if declared != architecture:
        differing = sorted(
            key for key in declared.keys() | architecture.keys() if declared.get(key) != architecture.get(key)
        )
        raise CheckpointError(
            f"shape mismatch: declared architecture differs in {_shown(differing)}: "
            f"checkpoint has {_shown(declared.get(differing[0]))}, expected {_shown(architecture.get(differing[0]))}"
        )

    shapes = architecture["tensors"]
    _check_tensor_names(data["weights"], shapes)
    weights = {name: _float32_values(data["weights"][name], shape, name) for name, shape in shapes.items()}
    digest = weights_digest(weights, shapes)
    if data["weights_digest"] != digest:
        raise RetryableCheckpointError(
            f"weights digest mismatch: metadata has {_shown(data['weights_digest'])}, tensors hash to {digest!r}"
        )
    if not isinstance(data["training"], dict):
        raise CheckpointError("malformed checkpoint: training provenance is not an object")
    metadata = {key: value for key, value in data.items() if key != "weights"}
    return cast(CheckpointMetadata, metadata), weights


def decode_checkpoint(
    raw: bytes,
    *,
    source: str | Path,
    features: FeatureSchema,
    actions: ActionSchema | None,
    kind: str = CHECKPOINT_KIND,
    layout: ArchitectureLayout = _value_layout,
) -> tuple[CheckpointMetadata, dict[str, Any]]:
    """Return verified metadata and float32 weights from one byte snapshot.

    ``source`` labels errors with the checkpoint's origin. An incompatible
    schema raises ``CheckpointError``. Invalid JSON, UTF-8, or a weight digest
    mismatch raises ``RetryableCheckpointError`` so callers can try a later read.
    """
    try:
        data = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_keys)
        return _verify(data, features, actions, kind, layout)
    except CheckpointError as exc:
        raise type(exc)(f"{source}: {exc}") from exc
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RetryableCheckpointError(f"{source}: unreadable checkpoint: {_clip(str(exc))}") from exc
    except (ValueError, RecursionError) as exc:
        raise CheckpointError(f"{source}: unreadable checkpoint: {_clip(str(exc))}") from exc


def load_checkpoint(
    path: str | Path,
    *,
    features: FeatureSchema,
    actions: ActionSchema | None,
    kind: str = CHECKPOINT_KIND,
    layout: ArchitectureLayout = _value_layout,
) -> tuple[CheckpointMetadata, dict[str, Any]]:
    """Read and verify a checkpoint. A failed read raises ``RetryableCheckpointError``."""
    try:
        raw = Path(path).read_bytes()
    except OSError as exc:
        raise RetryableCheckpointError(f"{path}: unreadable checkpoint: {_clip(str(exc))}") from exc
    return decode_checkpoint(raw, source=path, features=features, actions=actions, kind=kind, layout=layout)
