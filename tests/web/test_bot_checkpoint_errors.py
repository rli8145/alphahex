import json
import logging

import pytest
from fastapi.testclient import TestClient

from catan_api import routes_bots
from catan_api.app import app
from catan_bots import value_network


@pytest.fixture
def live_checkpoint(tmp_path, monkeypatch):
    path = tmp_path / "live.json"
    for module in (value_network, routes_bots):
        monkeypatch.setattr(module, "DEFAULT_VALUE_NETWORK_PATH", path)
    return path


def test_bot_match_hides_a_bad_checkpoint_behind_503_and_logs_it(live_checkpoint, caplog):
    live_checkpoint.write_text(json.dumps({"schema_version": 1, "network": {"input_size": 87}}), encoding="utf-8")

    with caplog.at_level(logging.ERROR):
        response = TestClient(app).post("/games/bot-match", json={})

    assert response.status_code == 503
    assert response.json() == {"detail": "bot checkpoint unavailable; see server log"}
    assert str(live_checkpoint) in caplog.text and "legacy checkpoint" in caplog.text


def test_bot_match_still_rejects_a_bad_spec_with_400(live_checkpoint):
    response = TestClient(app).post("/games/bot-match", json={"bot_a": "nope"})
    assert response.status_code == 400
    assert "unknown agent" in response.json()["detail"]


def test_bot_version_does_not_serve_a_string_serving_ready(live_checkpoint):
    size = len(value_network.FEATURE_NAMES)
    network = value_network.ValueNetwork.from_dict({
        "input_size": size,
        "hidden_size": 1,
        "hidden_weights": [[0.0] * size],
        "hidden_bias": [0.0],
        "output_weights": [0.0],
        "output_bias": 0.0,
    })
    value_network.save_value_network(network, live_checkpoint, metadata={"serving_ready": "false"})

    version = TestClient(app).get("/bots/version").json()

    assert version["serving_ready"] is False and version["active_model"] == "heuristic"
