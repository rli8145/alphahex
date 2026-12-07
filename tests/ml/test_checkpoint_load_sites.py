import json
import logging

import pytest

from catan_api import routes_bots
from catan_bots import mcts_bot, value_network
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


def test_bot_version_reports_the_rejection(legacy_live_checkpoint):
    version = routes_bots.bot_version()
    assert version["serving_ready"] is False
    assert version["active_model"] == "heuristic"
    assert "legacy checkpoint" in version["checkpoint_error"]


def test_bot_version_reads_a_compatible_checkpoint(legacy_live_checkpoint):
    size = len(value_network.FEATURE_NAMES)
    network = value_network.ValueNetwork.from_dict({
        "input_size": size,
        "hidden_size": 1,
        "hidden_weights": [[0.0] * size],
        "hidden_bias": [0.0],
        "output_weights": [0.0],
        "output_bias": 0.0,
    })
    value_network.save_value_network(network, legacy_live_checkpoint, metadata={"serving_ready": True, "seed": 7})

    version = routes_bots.bot_version()
    assert version["serving_ready"] is True and version["checkpoint_error"] is None
    assert version["training"]["seed"] == 7
