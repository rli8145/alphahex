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


def _live_view(response, *, after_action=False, finished=False, bot_step=False):
    assert response.status_code == 200, response.text
    body = response.json()
    keys = {"game_id", "ply", "observation", "legal_actions", "winner"}
    if after_action:
        keys.add("action")
    else:
        keys.add("bot")
    if bot_step:
        keys.update(("analysis", "overshoot_s", "heuristic_fallback"))
    if finished:
        keys.add("final_reveal")
    assert body.keys() == keys
    assert body["observation"].keys() == set(OBSERVATION_SCHEMA["required"])
    # The engine codec validates OBSERVATION_SCHEMA recursively, including nested private fields.
    view = observation_from_dict(body["observation"])
    assert view["player_id"] == 0
    for player in view["public_players"]:
        assert {"dev_cards", "new_dev_cards", "total_vp"}.isdisjoint(player)
    return body, view


def _position(body):
    return {"game_id": body["game_id"], "ply": body["ply"]}


def _pin_bot_choice(monkeypatch, choose):
    """New games pin the real agent, with its choice replaced by ``choose``."""
    pin = routes_games.pin_opponent

    def pinned(*args):
        agent, version = pin(*args)
        agent.choose_action = lambda obs, actions, rng, *, deadline: choose(obs, actions, rng)
        return agent, version

    monkeypatch.setattr(routes_games, "pin_opponent", pinned)


@pytest.fixture
def client(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("POSTGRES_URL", raising=False)
    monkeypatch.delenv("VERCEL", raising=False)
    with TestClient(app) as client:
        yield client


def test_live_game_returns_only_human_view_through_setup(client, monkeypatch):
    monkeypatch.setattr(routes_games, "randbits", lambda _: 2)  # Seat 0 starts.
    created, view = _live_view(client.post("/games/new", json={}))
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
    _pin_bot_choice(monkeypatch, choose_purchase)
    created, view = _live_view(client.post("/games/new", json={}))
    assert view["opponent_new_dev_card_count"] == 0
    assert created["legal_actions"] == []

    step, view = _live_view(client.post("/games/bot-step", json=_position(created)), after_action=True, bot_step=True)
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
    created, _ = _live_view(client.post("/games/new", json={}))
    roll = created["legal_actions"][0]
    forged = {**roll, "payload": {"roll": 8}}
    response = client.post("/games/action", json={**_position(created), "action": forged})
    assert response.status_code == 400
    assert response.json()["detail"].startswith("illegal action:")
    _live_view(client.post("/games/action", json={**_position(created), "action": roll}), after_action=True)


@pytest.mark.parametrize("endpoint", ["action", "bot-step"])
def test_game_routes_reject_client_owned_state(client, endpoint):
    body = {"state": {"phase": "MAIN"}}
    if endpoint == "action":
        body["action"] = {}
    response = client.post(f"/games/{endpoint}", json=body)
    assert response.status_code == 422
    assert {tuple(error["loc"]) for error in response.json()["detail"]} == {
        ("body", "game_id"), ("body", "ply"), ("body", "state"),
    }


def test_bot_step_rejects_the_human_turn(client, monkeypatch):
    monkeypatch.setattr(routes_games, "randbits", lambda _: 2)
    created, _ = _live_view(client.post("/games/new", json={}))
    response = client.post("/games/bot-step", json=_position(created))
    assert response.status_code == 409
    assert response.json() == {"detail": "it is the human's move"}

    move = {**_position(created), "action": created["legal_actions"][0]}
    _live_view(client.post("/games/action", json=move), after_action=True)


@pytest.mark.parametrize(("endpoint", "body"), [
    ("new", {"seed": 5}),
    ("action", {"game_id": "game", "ply": 0, "action": {}, "seed": 5}),
    ("bot-step", {"game_id": "game", "ply": 0, "seed": 5}),
])
def test_live_routes_reject_unknown_request_fields(client, endpoint, body):
    response = client.post(f"/games/{endpoint}", json=body)
    assert response.status_code == 422
    assert [error["loc"] for error in response.json()["detail"]] == [["body", "seed"]]


def test_live_routes_unavailable_on_vercel(client, monkeypatch):
    monkeypatch.setenv("VERCEL", "1")
    for endpoint, body in (
        ("new", {}),
        ("action", {"game_id": "game", "ply": 0, "action": {}}),
        ("bot-step", {"game_id": "game", "ply": 0}),
    ):
        response = client.post(f"/games/{endpoint}", json=body)
        assert response.status_code == 503
        assert response.json() == {"detail": "Live play is local-only for now."}
    assert client.get("/health").status_code == 200


def test_games_cors_only_allows_local_origins(client, monkeypatch):
    monkeypatch.setattr(routes_games, "randbits", lambda _: 2)
    foreign = "https://foreign.example"
    denied = client.post("/games/new", json={}, headers={"Origin": foreign})
    assert "Access-Control-Allow-Origin" not in denied.headers
    preflight = client.options("/games/new", headers={
        "Origin": foreign, "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "Content-Type",
    })
    assert preflight.status_code == 400
    assert "Access-Control-Allow-Origin" not in preflight.headers

    local = "http://localhost:5173"
    allowed = client.post("/games/new", json={}, headers={"Origin": local})
    assert allowed.headers["Access-Control-Allow-Origin"] == local
    health = client.get("/health", headers={"Origin": foreign})
    assert health.headers["Access-Control-Allow-Origin"] == "*"


def test_final_reveal_shows_hands_and_true_scores_after_a_hidden_vp_win(client, monkeypatch):
    state = initialize_game(GameConfig(starting_player=1, target_vp=1), seed=19)
    state.phase = Phase.MAIN
    state.players[1].add_resources(DEV_CARD_COST)
    state.dev_card_deck.remove(DevCard.VICTORY_POINT)
    state.dev_card_deck.insert(0, DevCard.VICTORY_POINT)
    state.dev_card_deck.remove(DevCard.KNIGHT)
    state.players[0].add_dev_card(DevCard.KNIGHT, new=False)
    monkeypatch.setattr(routes_games, "initialize_game", lambda *, seed: state)
    buy_card = Action(ActionType.BUY_DEV_CARD, 1)
    _pin_bot_choice(monkeypatch, lambda *_: buy_card)

    created, _ = _live_view(client.post("/games/new", json={}))
    response = client.post("/games/bot-step", json=_position(created))
    ended, view = _live_view(response, after_action=True, finished=True, bot_step=True)
    assert ended["winner"] == 1 and view["phase"] == "GAME_OVER"
    assert view["opponent_visible_vp"] == 0
    assert ended["action"] == buy_card.to_dict()
    no_cards = dict.fromkeys(DevCard.__members__, 0)
    assert ended["final_reveal"] == [
        {"player_id": 0, "dev_cards": {**no_cards, "KNIGHT": 1}, "new_dev_cards": no_cards, "total_vp": 0},
        {"player_id": 1, "dev_cards": no_cards, "new_dev_cards": {**no_cards, "VICTORY_POINT": 1}, "total_vp": 1},
    ]

    response = client.post("/games/bot-step", json=_position(ended))
    completed, _ = _live_view(response, after_action=True, finished=True, bot_step=True)
    assert ended["analysis"] is None  # a human game never gets the bot's analysis
    assert completed == {**ended, "action": None, "analysis": None}
