import json
import os
import random
from pathlib import Path

import pytest

pytest.importorskip("torch")  # publishing a test checkpoint needs PyTorch

from catan_bots import mcts_bot, value_network
from catan_engine.actions import Action, ActionType
from catan_eval import create_agent


@pytest.fixture
def live_checkpoint(tmp_path, monkeypatch):
    path = tmp_path / "live.json"
    for module in (mcts_bot, value_network):
        monkeypatch.setattr(module, "DEFAULT_VALUE_NETWORK_PATH", path)
    return path


def _publish(path, *, bias, mtime):
    network = value_network.ValueNetwork.create(len(value_network.FEATURE_NAMES), 1, random.Random(0))
    weights = {**network.to_dict(), "output_bias": bias}
    value_network.save_value_network(
        value_network.ValueNetwork.from_dict(weights), path, metadata={"serving_ready": True}
    )
    os.utime(path, ns=(mtime, mtime))


def _move(agent):
    action = Action(ActionType.ROLL_DICE, 0)
    assert agent.choose_action({}, [action], random.Random(0)) == action
    return agent.config["value_network_digest"]


@pytest.mark.parametrize("failure", ["permission", "missing", "partial", "digest"])
def test_hot_reload_retries_the_same_publish_after_a_transient_failure(live_checkpoint, monkeypatch, failure):
    _publish(live_checkpoint, bias=0.0, mtime=10**9)
    agent = create_agent("mcts", reload=True)
    previous_digest = agent.config["value_network_digest"]
    assert previous_digest is not None
    _publish(live_checkpoint, bias=1.0, mtime=2 * 10**9)
    read_bytes = Path.read_bytes
    reads = 0
    now = 0.0
    monkeypatch.setattr(mcts_bot, "monotonic", lambda: now)

    def read_checkpoint(path):
        nonlocal reads
        if path != live_checkpoint:
            return read_bytes(path)
        reads += 1
        if reads == 1:
            if failure == "permission":
                raise PermissionError("file is busy")
            if failure == "missing":
                raise FileNotFoundError("file temporarily missing")
            if failure == "partial":
                return b'{"format_version": 2,'
            data = json.loads(read_bytes(path))
            data["weights"]["output_bias"] = 0.5
            return json.dumps(data).encode("utf-8")
        return read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", read_checkpoint)
    assert _move(agent) == previous_digest
    if failure in {"partial", "digest"}:
        assert _move(agent) == previous_digest
        assert reads == 1
        now += mcts_bot._CHECKPOINT_RETRY_SECONDS
    recovered = _move(agent)
    assert recovered is not None and recovered != previous_digest
    assert _move(agent) == recovered
    assert reads == 2


def test_corrupt_checkpoint_retries_and_logs_at_a_bounded_rate(live_checkpoint, monkeypatch, caplog):
    _publish(live_checkpoint, bias=0.0, mtime=10**9)
    agent = create_agent("mcts", reload=True)
    previous_digest = agent.config["value_network_digest"]
    mtime = 2 * 10**9
    _publish(live_checkpoint, bias=1.0, mtime=mtime)
    read_bytes = Path.read_bytes
    reads = 0
    corrupt = True
    now = 0.0

    def read_checkpoint(path):
        nonlocal reads
        raw = read_bytes(path)
        if path != live_checkpoint:
            return raw
        reads += 1
        if corrupt:
            data = json.loads(raw)
            data["weights"]["output_bias"] = 0.5
            return json.dumps(data).encode("utf-8")
        return raw

    monkeypatch.setattr(Path, "read_bytes", read_checkpoint)
    monkeypatch.setattr(mcts_bot, "monotonic", lambda: now)
    for _ in range(4):
        assert _move(agent) == previous_digest
    assert reads == 1
    now += mcts_bot._CHECKPOINT_RETRY_SECONDS
    assert _move(agent) == previous_digest
    assert _move(agent) == previous_digest
    assert reads == 2
    assert caplog.text.count("weights digest mismatch") == 1

    # A changed size bypasses the cooldown even if the mtime is identical.
    with live_checkpoint.open("ab") as stream:
        stream.write(b"\n")
    os.utime(live_checkpoint, ns=(mtime, mtime))
    corrupt = False
    recovered = _move(agent)
    assert recovered is not None and recovered != previous_digest
    assert reads == 3


def test_hot_reload_rejects_an_incompatible_publish_once(live_checkpoint, monkeypatch, caplog):
    _publish(live_checkpoint, bias=0.0, mtime=10**9)
    agent = create_agent("mcts", reload=True)
    previous_digest = agent.config["value_network_digest"]
    assert previous_digest is not None
    _publish(live_checkpoint, bias=1.0, mtime=2 * 10**9)
    data = json.loads(live_checkpoint.read_bytes())
    data["observation_version"] += 1
    live_checkpoint.write_text(json.dumps(data), encoding="utf-8")

    assert _move(agent) == previous_digest
    assert "observation_version mismatch" in caplog.text

    def unexpected_read(path):
        raise AssertionError(f"unexpected retry for {path}")

    monkeypatch.setattr(Path, "read_bytes", unexpected_read)
    assert _move(agent) == previous_digest


def test_a_new_rejection_reason_after_a_transient_failure_is_logged(live_checkpoint, monkeypatch, caplog):
    _publish(live_checkpoint, bias=0.0, mtime=10**9)
    agent = create_agent("mcts", reload=True)
    previous_digest = agent.config["value_network_digest"]
    _publish(live_checkpoint, bias=1.0, mtime=2 * 10**9)
    data = json.loads(live_checkpoint.read_bytes())
    data["observation_version"] += 1
    live_checkpoint.write_text(json.dumps(data), encoding="utf-8")
    os.utime(live_checkpoint, ns=(2 * 10**9, 2 * 10**9))
    read_bytes = Path.read_bytes
    reads = 0

    def read_checkpoint(path):
        nonlocal reads
        if path == live_checkpoint:
            reads += 1
            if reads == 1:
                raise PermissionError("file is busy")
        return read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", read_checkpoint)
    monkeypatch.setattr(mcts_bot, "monotonic", lambda: 0.0)
    assert _move(agent) == previous_digest
    assert "file is busy" in caplog.text
    assert "observation_version mismatch" not in caplog.text
    assert _move(agent) == previous_digest
    assert "observation_version mismatch" in caplog.text
    assert reads == 2
    assert _move(agent) == previous_digest
    assert reads == 2


def test_a_persistent_lock_switches_to_the_retry_delay(live_checkpoint, monkeypatch, caplog):
    _publish(live_checkpoint, bias=0.0, mtime=10**9)
    agent = create_agent("mcts", reload=True)
    previous_digest = agent.config["value_network_digest"]
    _publish(live_checkpoint, bias=1.0, mtime=2 * 10**9)
    read_bytes = Path.read_bytes
    reads = 0
    locked = True
    now = 0.0

    def read_checkpoint(path):
        nonlocal reads
        if path == live_checkpoint:
            reads += 1
            if locked:
                raise PermissionError("file is busy")
        return read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", read_checkpoint)
    monkeypatch.setattr(mcts_bot, "monotonic", lambda: now)
    assert _move(agent) == previous_digest
    assert _move(agent) == previous_digest
    assert reads == 2
    assert _move(agent) == previous_digest
    assert reads == 2
    assert caplog.text.count("file is busy") == 1
    locked = False
    now += mcts_bot._CHECKPOINT_RETRY_SECONDS
    recovered = _move(agent)
    assert recovered is not None and recovered != previous_digest
    assert reads == 3
