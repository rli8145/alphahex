import pytest
from fastapi.testclient import TestClient

from catan_api import routes_games
from catan_api.app import app
from catan_engine.actions import Action, ActionType, Phase
from catan_engine.dev_cards import DevCard
from catan_engine.observation import OBSERVATION_SCHEMA, observation_from_dict
from catan_engine.resources import Resource
from catan_engine.rules import DEV_CARD_COST
from catan_engine.state import GameConfig, initialize_game


def _live_view(response, *, after_action=False):
    assert response.status_code == 200, response.text
    body = response.json()
    keys = {"game_id", "ply", "observation", "legal_actions", "winner"}
    assert body.keys() == keys | ({"action"} if after_action else set())
    assert body["observation"].keys() == set(OBSERVATION_SCHEMA["required"])
    # The engine codec validates OBSERVATION_SCHEMA recursively, including nested private fields.
    view = observation_from_dict(body["observation"])
    assert view["player_id"] == 0
    for player in view["public_players"]:
        assert {"dev_cards", "new_dev_cards", "total_vp"}.isdisjoint(player)
    return body, view


def _position(body):
    return {"game_id": body["game_id"], "ply": body["ply"]}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("POSTGRES_URL", raising=False)
    with TestClient(app) as client:
        yield client


def test_live_game_returns_only_human_view_through_setup(client, monkeypatch):
    monkeypatch.setattr(routes_games, "randbits", lambda _: 2)  # Seat 0 starts.
    created, view = _live_view(client.post("/games/new"))
    assert view["own_resources"] == view["opponent_resources"] == dict.fromkeys(Resource.__members__, 0)
    assert view["bank_counts"] == dict.fromkeys(Resource.__members__, 19)

    settlement = {**_position(created), "action": created["legal_actions"][0]}
    placed, view = _live_view(client.post("/games/action", json=settlement), after_action=True)
    assert view["pending_setup_node"] == settlement["action"]["payload"]["node_id"]
    assert client.post("/games/action", json=settlement).status_code == 409

    road = {**_position(placed), "action": placed["legal_actions"][0]}
    passed, view = _live_view(client.post("/games/action", json=road), after_action=True)
    assert view["chooser"] == 1
    assert passed["legal_actions"] == []
    assert passed["game_id"] == created["game_id"] and passed["ply"] == 2


def test_bot_step_reports_public_dev_history_and_counts_without_revealing_draw(client, monkeypatch):
    state = initialize_game(GameConfig(starting_player=1), seed=19)
    state.phase = Phase.MAIN
    state.largest_army_owner = 0
    state.longest_road_owner = 1
    state.players[0].played_knights = 3
    state.players[0].resources[Resource.ORE] = 2
    state.players[1].add_resources(DEV_CARD_COST)
    state.players[1].resources[Resource.LUMBER] = 4
    for seat, card, is_new in ((0, DevCard.KNIGHT, True), (1, DevCard.VICTORY_POINT, False)):
        state.dev_card_deck.remove(card)
        state.players[seat].add_dev_card(card, new=is_new)
    state.action_log.append(Action(ActionType.PLAY_MONOPOLY, 1, {"resource": "LUMBER"}).to_dict())
    state.dev_card_deck.remove(DevCard.MONOPOLY)
    for _ in range(state.players[0].played_knights):
        state.dev_card_deck.remove(DevCard.KNIGHT)

    def choose_purchase(observation, actions, rng):
        assert observation["player_id"] == 1
        assert observation["own_dev_cards"]["VICTORY_POINT"] == 1
        return next(action for action in actions if action.type == ActionType.BUY_DEV_CARD)

    monkeypatch.setattr(routes_games, "initialize_game", lambda *, seed: state)
    monkeypatch.setattr(routes_games._BOT, "choose_action", choose_purchase)
    created, view = _live_view(client.post("/games/new"))
    assert view["opponent_new_dev_card_count"] == 0
    assert created["legal_actions"] == []

    step, view = _live_view(client.post("/games/bot-step", json=_position(created)), after_action=True)
    assert step["action"] == Action(ActionType.BUY_DEV_CARD, 1).to_dict()
    assert view["chooser"] == 1 and step["legal_actions"] == []
    assert view["opponent_resources"] == {**dict.fromkeys(Resource.__members__, 0), "LUMBER": 4}
    assert view["bank_counts"] == {**dict.fromkeys(Resource.__members__, 19), "LUMBER": 15, "ORE": 17}
    assert view["opponent_dev_card_count"] == 2
    assert view["opponent_old_dev_card_count"] == view["opponent_new_dev_card_count"] == 1
    assert view["dev_cards_remaining"] == len(state.dev_card_deck) - 1
    assert view["own_new_dev_cards"]["KNIGHT"] == 1
    assert view["public_players"][0]["played_dev_cards"]["KNIGHT"] == 3
    assert view["public_players"][1]["played_dev_cards"]["MONOPOLY"] == 1
    assert view["opponent_visible_vp"] == 2
    assert view["largest_army_owner"] == 0 and view["longest_road_owner"] == 1


def test_game_action_rejects_a_forged_roll(client, monkeypatch):
    state = initialize_game(GameConfig(starting_player=0), seed=2)
    state.phase = Phase.ROLL
    monkeypatch.setattr(routes_games, "initialize_game", lambda *, seed: state)
    created, _ = _live_view(client.post("/games/new"))
    roll = created["legal_actions"][0]
    forged = {**roll, "payload": {"roll": 8}}
    response = client.post("/games/action", json={**_position(created), "action": forged})
    assert response.status_code == 400
    assert response.json()["detail"].startswith("illegal action:")
    _live_view(client.post("/games/action", json={**_position(created), "action": roll}), after_action=True)


@pytest.mark.parametrize("endpoint", ["action", "bot-step"])
def test_game_routes_reject_client_owned_state(client, endpoint):
    response = client.post(f"/games/{endpoint}", json={"state": {"phase": "MAIN"}, "action": {}})
    assert response.status_code == 422
    assert {tuple(error["loc"]) for error in response.json()["detail"]} == {
        ("body", "game_id"), ("body", "ply"),
    }
