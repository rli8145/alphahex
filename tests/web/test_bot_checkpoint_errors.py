import hashlib
import json
import logging
import os
from datetime import datetime, timezone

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


def _save_checkpoint(path, **training):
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


def test_bot_version_does_not_serve_a_string_serving_ready(live_checkpoint):
    _save_checkpoint(live_checkpoint, serving_ready="false")

    version = TestClient(app).get("/bots/version?opponent=mcts").json()

    assert version["serving_ready"] is False and version["active_model"] == "heuristic"


def test_bot_version_uses_one_publish_for_digest_metadata_and_timestamp(live_checkpoint, monkeypatch):
    replacement = live_checkpoint.with_name("next.json")
    _save_checkpoint(live_checkpoint, serving_ready=True, seed=1)
    _save_checkpoint(replacement, serving_ready=True, seed=2)
    os.utime(live_checkpoint, (1, 1))
    os.utime(replacement, (2, 2))
    old_digest = hashlib.sha256(live_checkpoint.read_bytes()).hexdigest()[:12]
    new_digest = hashlib.sha256(replacement.read_bytes()).hexdigest()[:12]
    decode = routes_bots.decode_checkpoint

    def publish_then_decode(raw, **kwargs):
        replacement.replace(live_checkpoint)
        return decode(raw, **kwargs)

    client = TestClient(app)
    with monkeypatch.context() as patch:
        patch.setattr(routes_bots, "decode_checkpoint", publish_then_decode)
        old = client.get("/bots/version?opponent=mcts").json()

    new = client.get("/bots/version?opponent=mcts").json()
    for response, digest, seed in ((old, old_digest, 1), (new, new_digest, 2)):
        assert response["checkpoint_error"] is None
        assert response["checkpoint_version"] == digest
        assert response["version"] == f"nn-{digest}"
        assert response["training"]["seed"] == seed
        assert response["updated_at"] == datetime.fromtimestamp(seed, timezone.utc).isoformat()
