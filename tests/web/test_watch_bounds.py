"""Watch sessions bound per-move work and the per-move deadline (T3.7 review)."""

import pytest
from fastapi.testclient import TestClient

from catan_api import routes_games
from catan_api.app import app
from catan_bots import value_network


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.delenv("VERCEL", raising=False)
    monkeypatch.setattr(value_network, "DEFAULT_VALUE_NETWORK_PATH", tmp_path / "missing.json")
    monkeypatch.setattr(routes_games, "record_finished_game", lambda **kw: pytest.fail("watch game recorded"))
    with TestClient(app) as client:
        yield client


@pytest.mark.parametrize("spec", ["heuristic:it=999999999", "heuristic:d=999", "lookahead2:b=1000"])
def test_watch_rejects_specs_over_the_work_limits(client, spec):
    response = client.post("/games/new", json={"spectator": True, "agents": [spec, "greedy"]})
    assert response.status_code == 422
    assert "watch limit" in response.json()["detail"]


@pytest.mark.parametrize("deadline", ["1e999", "61", "-1"])
def test_watch_rejects_out_of_range_deadlines_with_a_422(client, deadline):
    body = '{"spectator": true, "deadline_s": %s}' % deadline
    response = client.post("/games/new", content=body, headers={"content-type": "application/json"})
    assert response.status_code == 422


def test_watch_accepts_specs_and_deadlines_within_the_limits(client):
    response = client.post(
        "/games/new", json={"spectator": True, "agents": ["heuristic:it=8", "greedy"], "deadline_s": 1.5}
    )
    assert response.status_code == 200, response.text
