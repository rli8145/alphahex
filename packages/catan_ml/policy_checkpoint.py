"""Checkpoint contract of the offline policy models (T4.4).

Policy checkpoints use the format-2 envelope of ``catan_ml.checkpoint`` with
their own ``kind``, so the MCTS value loader rejects them and these loaders
reject MCTS and observation-value files. They are offline artifacts: saving
forces ``training.serving_ready`` to false. T4.6 can opt into a scorer by path.

Every model here is a two-hidden-layer ReLU MLP. ``features.names`` lists its
inputs and ``features.source`` is ``"observation"``. The action schema says
what the outputs mean:

- ``canonical_action_id``: one output that scores one component of a legal
  action. ``actions.version`` is ``ACTION_ENCODING_VERSION``, the rule for
  splitting an action into components and combining their scores.
- ``policy_label``: one logit per label of ``POLICY_NAMES``.
  ``actions.version`` is ``ACTION_LABEL_VERSION``.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .checkpoint import (
    ActionSchema,
    Architecture,
    CheckpointMetadata,
    FeatureSchema,
    load_checkpoint,
    save_checkpoint,
)

POLICY_CHECKPOINT_KIND = "offline_policy_network"
POLICY_MODEL_TYPE = "mlp2_policy"
# Version of the per-component action inputs. Bump when a feature keeps its name
# but changes meaning or scaling.
ACTION_FEATURE_VERSION = 1
# Version of the action factorization used by the legal-action scorer.
ACTION_ENCODING_VERSION = 1
# Version of the flat spatial inputs of the fixed-label comparison model.
FLAT_FEATURE_VERSION = 1


def policy_tensor_shapes(input_size: int, hidden_size: int, output_size: int) -> dict[str, list[int]]:
    return {
        "first_weights": [hidden_size, input_size],
        "first_bias": [hidden_size],
        "second_weights": [hidden_size, hidden_size],
        "second_bias": [hidden_size],
        "output_weights": [output_size, hidden_size],
        "output_bias": [output_size],
    }


def policy_layout(features: FeatureSchema, actions: ActionSchema | None, hidden_size: int) -> Architecture:
    if actions is None:
        raise ValueError("a policy checkpoint needs an action schema")
    input_size = len(features["names"])
    output_size = len(actions["names"]) if actions["encoding"] == "policy_label" else 1
    return {
        "model_type": POLICY_MODEL_TYPE,
        "input_size": input_size,
        "hidden_size": hidden_size,
        "policy_size": output_size,
        "tensors": policy_tensor_shapes(input_size, hidden_size, output_size),
    }


def save_policy_checkpoint(
    path: str | Path,
    weights: Mapping[str, Any],
    *,
    features: FeatureSchema,
    actions: ActionSchema,
    hidden_size: int,
    training: Mapping[str, Any] | None = None,
) -> Path:
    return save_checkpoint(
        path,
        weights,
        features=features,
        actions=actions,
        hidden_size=hidden_size,
        training={**(training or {}), "serving_ready": False},
        kind=POLICY_CHECKPOINT_KIND,
        layout=policy_layout,
    )


def load_policy_checkpoint(
    path: str | Path, *, features: FeatureSchema, actions: ActionSchema
) -> tuple[CheckpointMetadata, dict[str, Any]]:
    """Read and verify a policy checkpoint against the running code's schemas."""
    return load_checkpoint(
        path, features=features, actions=actions, kind=POLICY_CHECKPOINT_KIND, layout=policy_layout
    )
