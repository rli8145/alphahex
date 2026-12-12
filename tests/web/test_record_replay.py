import json
from types import SimpleNamespace

import pytest

from catan_api import dev_record_replay
from catan_engine.chance import RollOutcome, SeededChance
from catan_engine.replay import REPLAY_VERSION, StopReason, decode_replay, reconstruct
from catan_engine.rules import apply_action


def test_recording_cli_writes_reconstructable_match(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    args = ["--a", "greedy", "--b", "random", "--seed", "3", "--target-vp", "8", "--max-turns", "1"]
    assert dev_record_replay.main(args) == 0
    (path,) = (tmp_path / "data" / "replays").glob("*.json")

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["header"]["replay_version"] == REPLAY_VERSION
    replay = decode_replay(payload)
    assert replay.header.seed == 3
    assert [agent["name"] for agent in replay.header.agents] == ["greedy", "random"]
    assert replay.header.initial_state.config.target_vp == 8
    assert replay.result.stop_reason == StopReason.TURN_CAP
    assert replay.result.winner is None
    assert any(isinstance(outcome, RollOutcome) for event in replay.events for outcome in event.outcomes)

    states = list(reconstruct(replay))
    state = replay.header.initial_state
    chance = SeededChance(3)
    assert len(states) == len(replay.events) + 1
    for event, frame in zip(replay.events, states[1:], strict=True):
        state = apply_action(state, event.action, chance=chance)
        assert state.to_dict() == frame.to_dict()


def test_recording_stops_on_agent_failure(monkeypatch):
    def fail(*args):
        raise RuntimeError("agent failed")

    agent = dev_record_replay.create_agent("random")
    failing_agent = SimpleNamespace(reset=agent.reset, describe=agent.describe, choose_action=fail)
    monkeypatch.setattr(dev_record_replay, "create_agent", lambda spec: failing_agent)
    replay, error = dev_record_replay.record_game("random", "random", seed=3)

    assert replay.result.stop_reason == StopReason.ERROR
    assert replay.events == ()
    assert "agent failed" in error
    assert len(list(reconstruct(replay))) == 1
    assert replay.result.failure.seat == replay.header.initial_state.current_player
    assert replay.result.failure.kind.value == "crash"
    assert replay.result.failure.detail == error


def test_recording_requires_a_replay_from_the_runner(monkeypatch):
    monkeypatch.setattr(dev_record_replay, "play_game", lambda *args, **kwargs: SimpleNamespace(replay=None))
    with pytest.raises(RuntimeError, match="game runner returned no replay"):
        dev_record_replay.record_game("random", "random", seed=3)
