import json

from catan_engine.observation import OBSERVATION_VERSION
from catan_engine.state import RULES_VERSION
from catan_ml import checkpoint
from catan_ml.schema import TRAINING_DATA_VERSION


def test_metadata_and_weights_digest_survive_a_json_round_trip():
    shapes = checkpoint.mlp_tensor_shapes(2, 1, 1)
    weights = {
        "hidden_weights": [[0.1, -2.5]],
        "hidden_bias": [0.0],
        "output_weights": [1.0],
        "output_bias": 0.5,
        "policy_weights": [[3.0]],
        "policy_bias": [-1.0],
    }
    metadata: checkpoint.CheckpointMetadata = {
        "format_version": checkpoint.CHECKPOINT_FORMAT_VERSION,
        "kind": checkpoint.CHECKPOINT_KIND,
        "features": checkpoint.feature_schema(["a", "b"], version=1, source="full_state"),
        "actions": checkpoint.action_schema("policy_label", ["END_TURN"], version=1),
        "rules_version": RULES_VERSION,
        "observation_version": OBSERVATION_VERSION,
        "training_data_version": TRAINING_DATA_VERSION,
        "architecture": {
            "model_type": checkpoint.MODEL_TYPE,
            "input_size": 2,
            "hidden_size": 1,
            "policy_size": 1,
            "tensors": shapes,
        },
        "inference": {"torch_version": None, "dtype": checkpoint.DTYPE, "device": "any"},
        "weights_digest": checkpoint.weights_digest(weights, shapes),
        "training": {"seed": 0},
    }

    restored = json.loads(json.dumps({**metadata, "weights": weights}))
    restored_weights = restored.pop("weights")

    assert restored == metadata
    assert set(restored) == checkpoint.CheckpointMetadata.__required_keys__
    assert checkpoint.weights_digest(restored_weights, shapes) == metadata["weights_digest"]
    assert (
        checkpoint.feature_schema(["b", "a"], version=1, source="full_state")["digest"]
        != metadata["features"]["digest"]
    )
