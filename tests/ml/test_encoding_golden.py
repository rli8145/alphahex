import json

import pytest
from encoding_golden import (
    BUMP_HINT,
    GOLDEN_PATH,
    OBSERVATION_BUMP_HINT,
    feature_outputs,
    label_outputs,
    observation_feature_outputs,
)

from catan_bots.value_network import ACTION_LABEL_VERSION, FEATURE_NAMES, FEATURE_SCHEMA_VERSION
from catan_ml import observation_features

REGENERATE = "{constant} is now {version}: run `python tests/ml/encoding_golden.py` to record its outputs."


@pytest.fixture(scope="module")
def golden():
    return json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))


def test_features_keep_their_meaning_within_a_schema_version(golden):
    assert golden["feature_schema_version"] == FEATURE_SCHEMA_VERSION, REGENERATE.format(
        constant="FEATURE_SCHEMA_VERSION", version=FEATURE_SCHEMA_VERSION
    )
    hint = BUMP_HINT.format(
        what="extract_state_features", constant="FEATURE_SCHEMA_VERSION", version=FEATURE_SCHEMA_VERSION
    )
    assert golden["feature_names"] == FEATURE_NAMES, hint
    for index, (found, pinned) in enumerate(zip(feature_outputs(golden["states"]), golden["features"], strict=True)):
        changed = [name for name, a, b in zip(FEATURE_NAMES, found, pinned, strict=True) if a != pytest.approx(b)]
        assert not changed, f"state {index // 2}, seat {index % 2}, features {changed}: {hint}"


def test_policy_labels_keep_their_meaning_within_a_label_version(golden):
    assert golden["action_label_version"] == ACTION_LABEL_VERSION, REGENERATE.format(
        constant="ACTION_LABEL_VERSION", version=ACTION_LABEL_VERSION
    )
    hint = BUMP_HINT.format(what="action_policy_label", constant="ACTION_LABEL_VERSION", version=ACTION_LABEL_VERSION)
    assert label_outputs(golden["states"], golden["actions"]) == golden["labels"], hint


def test_observation_features_keep_their_meaning_within_a_schema_version(golden):
    version = observation_features.FEATURE_SCHEMA_VERSION
    assert golden["observation_feature_schema_version"] == version, REGENERATE.format(
        constant="observation_features.FEATURE_SCHEMA_VERSION", version=version
    )
    hint = OBSERVATION_BUMP_HINT.format(version=version)
    assert golden["observation_feature_names"] == list(observation_features.FEATURE_NAMES), hint
    outputs = observation_feature_outputs(golden["states"])
    constant = [
        name for name, column in zip(observation_features.FEATURE_NAMES, zip(*outputs), strict=True)
        if len(set(column)) == 1 and not name.startswith("phase_")
    ]
    assert constant == [], f"observation golden positions do not exercise {constant}"
    for index, (found, pinned) in enumerate(zip(outputs, golden["observation_features"], strict=True)):
        changed = [
            name for name, actual, expected in zip(observation_features.FEATURE_NAMES, found, pinned, strict=True)
            if actual != pytest.approx(expected)
        ]
        assert not changed, f"state {index // 2}, seat {index % 2}, features {changed}: {hint}"


def test_golden_states_exercise_the_encoder(golden):
    """A feature that never varies in the states would drift unnoticed."""
    constant = [
        name
        for name, column in zip(FEATURE_NAMES, zip(*golden["features"]), strict=True)
        if len(set(column)) == 1 and not name.startswith("phase_")
    ]
    assert constant == []
