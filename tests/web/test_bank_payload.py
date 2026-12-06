import pytest

pytest.importorskip("httpx")

from fastapi.testclient import TestClient

from catan_api.app import app
from catan_api.state_payload import state_payload
from catan_engine.resources import Resource
from catan_engine.state import initialize_game


def test_state_payload_bank_counts_match_engine():
    state = initialize_game(seed=1)
    state.players[0].resources[Resource.ORE] = 4
    state.players[1].resources[Resource.ORE] = 2
    payload = state_payload(state)
    assert payload["bank_counts"] == {r.name: n for r, n in state.bank_counts().items()}
    assert payload["bank_counts"]["ORE"] == 13
    assert payload["bank_counts"]["LUMBER"] == 19
    assert state_payload(state)["board"] == state.to_dict()["board"]


def test_new_game_payload_round_trips_with_bank_counts():
    with TestClient(app) as client:
        created = client.post("/games/new", json={"seed": 5}).json()
        assert created["state"]["bank_counts"] == {r: 19 for r in ("LUMBER", "BRICK", "WOOL", "GRAIN", "ORE")}
        assert created["state"]["bank_counts"] == created["observation"]["bank_counts"]
        step = client.post("/games/action", json={"state": created["state"], "action": created["legal_actions"][0]})
        assert step.status_code == 200, step.text
        assert "bank_counts" in step.json()["state"]
