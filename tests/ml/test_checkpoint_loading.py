import json
import logging
import os
import random
from pathlib import Path

import pytest

from catan_bots import train_mcts_nn, value_network
from catan_bots.value_network import (
    FEATURE_NAMES,
    FEATURE_SCHEMA_VERSION,
    POLICY_NAMES,
    ValueNetwork,
    checkpoint_action_schema,
    checkpoint_feature_schema,
    checkpoint_serving_ready,
    load_value_checkpoint,
    load_value_network,
    save_value_network,
)
from catan_engine.observation import OBSERVATION_VERSION
from catan_engine.state import RULES_VERSION
from catan_ml.checkpoint import (
    CheckpointError,
    RetryableCheckpointError,
    decode_checkpoint,
    feature_schema,
    save_checkpoint,
)


def _network(hidden_size=2):
    rng = random.Random(0)

    def vector(size):
        return [rng.uniform(-1.0, 1.0) for _ in range(size)]

    return ValueNetwork.from_dict({
        "input_size": len(FEATURE_NAMES),
        "hidden_size": hidden_size,
        "hidden_weights": [vector(len(FEATURE_NAMES)) for _ in range(hidden_size)],
        "hidden_bias": vector(hidden_size),
        "output_weights": vector(hidden_size),
        "output_bias": 0.25,
        "policy_weights": [vector(hidden_size) for _ in POLICY_NAMES],
        "policy_bias": vector(len(POLICY_NAMES)),
    })


@pytest.fixture
def saved(tmp_path):
    return save_value_network(_network(), tmp_path / "model.json", metadata={"serving_ready": True})


def _rewrite(path, change):
    data = json.loads(path.read_text(encoding="utf-8"))
    change(data)
    path.write_text(json.dumps(data), encoding="utf-8")


def _legacy_checkpoint(path, input_size=87):
    path.write_text(json.dumps({
        "schema_version": 1,
        "kind": "mcts_value_network",
        "network": {
            "input_size": input_size,
            "hidden_size": 1,
            "hidden_weights": [[0.0] * input_size],
            "hidden_bias": [0.0],
            "output_weights": [0.0],
            "output_bias": 0.0,
        },
        "training": {"serving_ready": True},
    }), encoding="utf-8")
    return path


def test_round_trip_keeps_predictions_and_records_compatibility(saved):
    original = _network()
    network, metadata = load_value_checkpoint(saved)
    features = [0.5] * len(FEATURE_NAMES)

    assert network.predict(features) == pytest.approx(original.predict(features))
    assert network.predict_policy(features) == pytest.approx(original.predict_policy(features))
    assert metadata["features"]["names"] == FEATURE_NAMES
    assert metadata["features"]["source"] == "full_state"
    assert metadata["actions"]["names"] == POLICY_NAMES
    assert (metadata["rules_version"], metadata["observation_version"]) == (RULES_VERSION, OBSERVATION_VERSION)
    assert metadata["training"] == {"serving_ready": True}
    assert checkpoint_serving_ready(saved)
    assert list(saved.parent.iterdir()) == [saved]

    # Saving what was loaded reproduces the digest.
    again = save_value_network(network, saved.parent / "again.json")
    assert load_value_checkpoint(again)[1]["weights_digest"] == metadata["weights_digest"]


def test_unready_checkpoint_loads_but_is_not_served(tmp_path):
    path = save_value_network(_network(), tmp_path / "model.json")
    assert load_value_network(path) is not None
    assert load_value_network(path, require_serving_ready=True) is None
    assert load_value_network(tmp_path / "absent.json") is None


def test_missing_checkpoint_can_raise_a_retryable_error(tmp_path):
    with pytest.raises(RetryableCheckpointError, match="absent.json"):
        load_value_network(tmp_path / "absent.json", missing_ok=False)


def test_decode_checkpoint_uses_the_supplied_snapshot(saved):
    raw = saved.read_bytes()
    saved.unlink()
    metadata, weights = decode_checkpoint(
        raw, source=saved, features=checkpoint_feature_schema(), actions=checkpoint_action_schema()
    )
    assert metadata["training"] == {"serving_ready": True}
    assert weights["output_bias"] == 0.25


def test_checkpoint_read_failure_is_retryable(saved, monkeypatch):
    def inaccessible(path):
        raise PermissionError("file is busy")

    monkeypatch.setattr(Path, "read_bytes", inaccessible)
    with pytest.raises(RetryableCheckpointError, match="file is busy"):
        load_value_checkpoint(saved)


@pytest.mark.parametrize("input_size", [87, len(FEATURE_NAMES)])
def test_legacy_checkpoint_is_rejected_loudly(tmp_path, caplog, input_size):
    path = _legacy_checkpoint(tmp_path / "legacy.json", input_size)

    for require_serving_ready in (False, True):
        with pytest.raises(CheckpointError, match=rf"legacy checkpoint .*\({input_size} inputs\).*--fresh"):
            load_value_network(path, require_serving_ready=require_serving_ready)
    assert not checkpoint_serving_ready(path)
    with caplog.at_level(logging.ERROR):
        assert load_value_network(path, fallback_on_error=True) is None
    assert "legacy checkpoint" in caplog.text


@pytest.mark.parametrize("change", ["renamed", "reordered", "version", "source"])
def test_same_length_feature_schema_change_is_rejected(tmp_path, change):
    names = list(FEATURE_NAMES)
    version, source = FEATURE_SCHEMA_VERSION, "full_state"
    if change == "renamed":
        names[3] = "something_else"
    elif change == "reordered":
        names[0], names[1] = names[1], names[0]
    elif change == "version":
        version += 1
    else:
        source = "observation"
    network = _network()
    # A well-formed checkpoint with a correct digest, written for another encoder.
    path = save_checkpoint(
        tmp_path / "model.json",
        {name: getattr(network, name) for name in value_network._TENSOR_NAMES},
        features=feature_schema(names, version=version, source=source),
        actions=checkpoint_action_schema(),
        hidden_size=network.hidden_size,
    )

    expected = {"renamed": "names: index 3", "reordered": "names: index 0"}.get(change, change)
    with pytest.raises(CheckpointError, match=f"feature schema mismatch in {expected}"):
        load_value_network(path)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda d: d.update(format_version=3), "format_version mismatch"),
        (lambda d: d.update(kind="other"), "kind mismatch"),
        (lambda d: d.update(rules_version=RULES_VERSION - 1), "rules_version mismatch"),
        (lambda d: d.update(observation_version=OBSERVATION_VERSION - 1), "observation_version mismatch"),
        (lambda d: d.update(training_data_version=0), "training_data_version mismatch"),
        (lambda d: d["features"].update(digest="0" * 64), "feature schema mismatch in digest"),
        (lambda d: d["actions"].update(version=2), "action schema mismatch in version"),
        (lambda d: d["actions"]["names"].reverse(), "action schema mismatch in names"),
        (lambda d: d["actions"].update(canonical_action_id_digest="0"), "action schema mismatch in canonical"),
        (lambda d: d.update(actions=None), "action schema mismatch"),
        (lambda d: d["inference"].update(dtype="float64"), "inference backend mismatch"),
        (lambda d: d.pop("weights_digest"), r"missing fields \['weights_digest'\]"),
        (lambda d: d["weights"]["hidden_bias"].__setitem__(0, 0.125), "weights digest mismatch"),
        (lambda d: d.update(weights_digest="0" * 64), "weights digest mismatch"),
        (lambda d: d["weights"]["hidden_bias"].__setitem__(0, float("nan")), "non-finite weight .*hidden_bias"),
        (lambda d: d["weights"].update(output_bias=float("inf")), "non-finite weight .*output_bias"),
        (lambda d: d["weights"]["hidden_bias"].__setitem__(0, 1e39), "non-finite weight .*hidden_bias"),
        (lambda d: d["weights"]["hidden_weights"][1].pop(), "shape mismatch in tensor 'hidden_weights'"),
        (lambda d: d["weights"]["policy_bias"].append(0.0), "shape mismatch in tensor 'policy_bias'"),
        (lambda d: d["weights"].pop("policy_weights"), "shape mismatch: expected tensors"),
        (lambda d: d["architecture"].update(hidden_size=3), "shape mismatch: declared architecture"),
        (lambda d: d["architecture"]["tensors"].update(hidden_bias=[3]), "shape mismatch: declared architecture"),
    ],
)
def test_mismatched_checkpoint_fails_naming_the_problem(saved, change, message):
    _rewrite(saved, change)
    with pytest.raises(CheckpointError, match=message):
        load_value_network(saved)
    assert not checkpoint_serving_ready(saved)


@pytest.mark.parametrize("value", ["false", "true", 1, None])
def test_only_the_boolean_true_is_serving_ready(tmp_path, value):
    path = save_value_network(_network(), tmp_path / "model.json", metadata={"serving_ready": value})
    assert not checkpoint_serving_ready(path)
    assert load_value_network(path, require_serving_ready=True) is None


@pytest.mark.parametrize("key", ["rules_version", "hidden_bias"])
def test_duplicate_json_keys_are_rejected(saved, key):
    text = saved.read_text(encoding="utf-8")
    saved.write_text(text.replace(f'"{key}":', f'"{key}": 0, "{key}":', 1), encoding="utf-8")
    with pytest.raises(CheckpointError, match=f"duplicate JSON key '{key}'"):
        load_value_network(saved)


@pytest.mark.parametrize(
    "change",
    [
        lambda d, long: d.update(kind=long),
        lambda d, long: d.update(rules_version=long),
        lambda d, long: d.update({long: 0}),
        lambda d, long: d["features"]["names"].__setitem__(0, long),
        lambda d, long: d["features"].update(digest=long),
        lambda d, long: d["inference"].update(dtype=long),
        lambda d, long: d["architecture"].update(model_type=long),
        lambda d, long: d["weights"].update({long: 0}),
        lambda d, long: d.update(weights_digest=long),
    ],
)
def test_error_messages_truncate_values_from_the_file(saved, change):
    _rewrite(saved, lambda data: change(data, "x" * 10_000))
    with pytest.raises(CheckpointError) as error:
        load_value_network(saved)
    assert "..." in str(error.value)
    assert len(str(error.value)) < len(str(saved)) + 700


def test_unreadable_checkpoint_is_rejected(tmp_path):
    path = tmp_path / "model.json"
    path.write_text('{"format_version": 2', encoding="utf-8")
    with pytest.raises(CheckpointError, match="unreadable checkpoint"):
        load_value_network(path)


def test_save_refuses_bad_weights_and_keeps_the_previous_file(saved):
    before = saved.read_bytes()
    network = _network()
    network.output_bias = float("nan")
    with pytest.raises(CheckpointError, match="non-finite"):
        save_value_network(network, saved)
    short = _network()
    short.input_size -= 1
    with pytest.raises(CheckpointError, match="shape mismatch"):
        save_value_network(short, saved)
    assert saved.read_bytes() == before
    assert list(saved.parent.iterdir()) == [saved]


def test_torch_tensors_save_the_same_digest(saved):
    torch = pytest.importorskip("torch")
    network = _network()
    assert isinstance(network.hidden_weights, torch.Tensor)
    from_tensors = load_value_checkpoint(saved)[1]["weights_digest"]
    lists = {name: getattr(network, name).tolist() for name in value_network._TENSOR_NAMES}
    path = save_checkpoint(
        saved.parent / "lists.json",
        lists,
        features=checkpoint_feature_schema(),
        actions=checkpoint_action_schema(),
        hidden_size=network.hidden_size,
    )
    assert load_value_checkpoint(path)[1]["weights_digest"] == from_tensors


def test_trainer_refuses_to_resume_over_an_incompatible_incumbent(tmp_path):
    path = _legacy_checkpoint(tmp_path / "live.json")
    before = path.read_bytes()
    with pytest.raises(CheckpointError, match="legacy checkpoint"):
        train_mcts_nn.main(["--profile", "quick", "--output", str(path), "--no-dataset", "--workers", "1"])
    assert path.read_bytes() == before


def test_history_pool_skips_incompatible_checkpoints(tmp_path, caplog):
    metadata = {"board_rule_version": train_mcts_nn.BOARD_RULE_VERSION}
    save_value_network(_network(), tmp_path / "a.json", metadata=metadata)
    _legacy_checkpoint(tmp_path / "b.json")
    _rewrite(tmp_path / "b.json", lambda d: d["training"].update(metadata))

    with caplog.at_level(logging.ERROR):
        assert len(train_mcts_nn._load_history_networks(tmp_path, limit=2)) == 1
    assert "b.json" in caplog.text


def test_history_skips_bad_snapshots_and_checks_board_rules_after_verifying(tmp_path, caplog, monkeypatch):
    network = _network()
    metadata = {"board_rule_version": train_mcts_nn.BOARD_RULE_VERSION}
    valid = save_value_network(network, tmp_path / "valid.json", metadata=metadata)
    old_rules = save_value_network(network, tmp_path / "old-rules.json", metadata={"board_rule_version": "old"})
    wrong_version = save_value_network(network, tmp_path / "wrong-version.json", metadata=metadata)
    _rewrite(wrong_version, lambda data: data.update(format_version=0))
    non_object = tmp_path / "non-object.json"
    non_object.write_bytes(b"[]")
    truncated = tmp_path / "truncated.json"
    truncated.write_bytes(valid.read_bytes()[:20])

    read_bytes = Path.read_bytes
    reads = []

    def track_read(path):
        reads.append(path)
        return read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", track_read)
    assert len(train_mcts_nn._load_history_networks(tmp_path, limit=2)) == 1
    assert sorted(reads) == sorted([valid, old_rules, wrong_version, non_object, truncated])
    for bad_path in (wrong_version, non_object, truncated):
        assert str(bad_path) in caplog.text


@pytest.mark.parametrize("expected", ["matching.json", "older-rules.json", "heuristic_baseline"])
def test_eval_report_skips_corrupt_history_and_uses_the_verified_opponent(tmp_path, caplog, monkeypatch, expected):
    network = _network()
    metadata = {"board_rule_version": train_mcts_nn.BOARD_RULE_VERSION}
    candidate = save_value_network(network, tmp_path / "candidate.json", metadata=metadata)
    paths = [candidate]
    if expected == "matching.json":
        paths.append(save_value_network(network, tmp_path / "matching.json", metadata=metadata))
    if expected != "heuristic_baseline":
        paths.append(save_value_network(network, tmp_path / "older-rules.json", metadata={"board_rule_version": "old"}))
    corrupt = [tmp_path / "non-object.json", tmp_path / "invalid-utf8.json", tmp_path / "wrong-version.json"]
    corrupt[0].write_bytes(b"[]")
    corrupt[1].write_bytes(b"\xff")
    save_value_network(network, corrupt[2], metadata=metadata)
    _rewrite(corrupt[2], lambda data: data.update(format_version=0))
    for mtime, path in enumerate(paths + corrupt, start=1):
        os.utime(path, (mtime, mtime))

    read_bytes = Path.read_bytes
    reads = []

    def track_read(path):
        reads.append(path)
        return read_bytes(path)

    def evaluate(**kwargs):
        assert (kwargs["current"] is None) == (expected == "heuristic_baseline")
        return {"games": kwargs["games"]}

    monkeypatch.setattr(Path, "read_bytes", track_read)
    monkeypatch.setattr(train_mcts_nn, "evaluate_candidate", evaluate)
    report = train_mcts_nn.build_eval_report(
        candidate_path=candidate, opponent_checkpoint=None, history_dir=tmp_path,
        seed=0, games=2, iterations=1, rollout_depth=1, branch_limit=2, max_turns=2,
    )

    assert report["opponent"] == (expected if expected == "heuristic_baseline" else str(tmp_path / expected))
    assert sorted(reads) == sorted(paths + corrupt)
    for path in corrupt:
        assert str(path) in caplog.text
