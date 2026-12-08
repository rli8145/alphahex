import json

import pytest

from catan_ml.checkpoint import CheckpointError, action_schema, feature_schema, load_checkpoint
from catan_ml.policy_checkpoint import (
    ACTION_ENCODING_VERSION,
    ACTION_FEATURE_VERSION,
    load_policy_checkpoint,
    policy_tensor_shapes,
    save_policy_checkpoint,
)

FEATURES = feature_schema(("a", "b", "c"), version=ACTION_FEATURE_VERSION, source="observation")
ACTIONS = action_schema("canonical_action_id", version=ACTION_ENCODING_VERSION)


def _filled(shape):
    return [_filled(shape[1:]) for _ in range(shape[0])] if shape else 0.25


def _save(path, **training):
    weights = {name: _filled(shape) for name, shape in policy_tensor_shapes(3, 2, 1).items()}
    return save_policy_checkpoint(
        path, weights, features=FEATURES, actions=ACTIONS, hidden_size=2, training=training
    )


def test_round_trip_records_observation_source_and_never_serves(tmp_path):
    path = _save(tmp_path / "policy.json", serving_ready=True, seed=3)
    metadata, weights = load_policy_checkpoint(path, features=FEATURES, actions=ACTIONS)
    assert metadata["features"]["source"] == "observation"
    assert metadata["features"]["version"] == ACTION_FEATURE_VERSION
    assert metadata["actions"]["encoding"] == "canonical_action_id"
    assert metadata["actions"]["version"] == ACTION_ENCODING_VERSION
    assert metadata["training"] == {"serving_ready": False, "seed": 3}
    assert weights["second_weights"] == [[0.25, 0.25], [0.25, 0.25]]


@pytest.mark.parametrize(
    ("features", "actions", "message"),
    [
        (feature_schema(("a", "b", "c"), version=2, source="observation"), ACTIONS, "feature schema"),
        (feature_schema(("a", "b", "x"), version=1, source="observation"), ACTIONS, "feature schema"),
        (FEATURES, action_schema("canonical_action_id", version=2), "action schema"),
    ],
)
def test_incompatible_versions_are_rejected_loudly(tmp_path, features, actions, message):
    path = _save(tmp_path / "policy.json")
    with pytest.raises(CheckpointError, match=message):
        load_policy_checkpoint(path, features=features, actions=actions)


def test_value_and_policy_loaders_reject_each_other(tmp_path):
    path = _save(tmp_path / "policy.json")
    with pytest.raises(CheckpointError, match="kind mismatch"):
        load_checkpoint(path, features=FEATURES, actions=ACTIONS)
    data = json.loads(path.read_text(encoding="utf-8"))
    data["kind"] = "mcts_value_network"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(CheckpointError, match="kind mismatch"):
        load_policy_checkpoint(path, features=FEATURES, actions=ACTIONS)


def test_changed_weights_fail_the_digest(tmp_path):
    path = _save(tmp_path / "policy.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    data["weights"]["output_bias"] = [1.0]
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(CheckpointError, match="digest"):
        load_policy_checkpoint(path, features=FEATURES, actions=ACTIONS)
