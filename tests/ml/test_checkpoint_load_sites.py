import json
import logging
import os
import random

import pytest

from catan_api import routes_bots
from catan_bots import mcts_bot, value_network
from catan_engine.actions import Action, ActionType
from catan_eval import create_agent
from catan_ml.checkpoint import CheckpointError


@pytest.fixture
def legacy_live_checkpoint(tmp_path, monkeypatch):
    path = tmp_path / "live.json"
    path.write_text(
        json.dumps({"schema_version": 1, "network": {"input_size": 87}, "training": {"serving_ready": True}}),
        encoding="utf-8",
    )
    for module in (value_network, mcts_bot, routes_bots):
        monkeypatch.setattr(module, "DEFAULT_VALUE_NETWORK_PATH", path)
    return path


def test_registry_agent_raises_on_an_incompatible_checkpoint(legacy_live_checkpoint):
    with pytest.raises(CheckpointError, match="87 inputs"):
        create_agent("mcts")


def test_serving_agent_logs_and_plays_without_the_network(legacy_live_checkpoint, caplog):
    with caplog.at_level(logging.ERROR):
        agent = create_agent("mcts", reload=True)
    assert agent.config["use_value_network"] is False
    assert "legacy checkpoint" in caplog.text


def test_hot_reload_keeps_the_good_network_when_a_publish_is_rejected(legacy_live_checkpoint, caplog):
    path = legacy_live_checkpoint
    legacy = path.read_bytes()
    path.unlink()
    agent = create_agent("mcts", reload=True)
    only_action = Action(ActionType.ROLL_DICE, 0)

    def publish_and_move(write, step):
        write()
        os.utime(path, ns=(step * 10**9, step * 10**9))
        agent.choose_action({}, [only_action], random.Random(0))
        return agent.config["value_network_digest"]

    good = publish_and_move(lambda: _save_compatible(path, serving_ready=True), 1)
    assert good is not None

    with caplog.at_level(logging.ERROR):
        assert publish_and_move(lambda: path.write_bytes(legacy), 2) == good
    assert "keeping the current network" in caplog.text

    # A compatible file that is not serving-ready still withdraws the network.
    assert publish_and_move(lambda: _save_compatible(path, serving_ready=False), 3) is None


def test_bot_version_reports_the_rejection(legacy_live_checkpoint):
    version = routes_bots.bot_version()
    assert version["serving_ready"] is False
    assert version["active_model"] == "heuristic"
    assert "legacy checkpoint" in version["checkpoint_error"]


def _save_compatible(path, **training):
    size = len(value_network.FEATURE_NAMES)
    network = value_network.ValueNetwork.from_dict({
        "input_size": size,
        "hidden_size": 1,
        "hidden_weights": [[0.0] * size],
        "hidden_bias": [0.0],
        "output_weights": [0.0],
        "output_bias": 0.0,
    })
    value_network.save_value_network(network, path, metadata=training)


def test_bot_version_reads_a_compatible_checkpoint(legacy_live_checkpoint):
    _save_compatible(legacy_live_checkpoint, serving_ready=True, seed=7)

    version = routes_bots.bot_version()
    assert version["serving_ready"] is True and version["checkpoint_error"] is None
    assert version["training"]["seed"] == 7
