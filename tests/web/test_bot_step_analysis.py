"""Cross-lane (search T3.6): /games/bot-step returns the pinned agent's decision analysis
in spectator sessions, and nothing that reveals the bot's hand in a game with a human."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from catan_api import routes_games
from catan_api.app import app
from catan_api.schemas import DecisionAnalysisModel
from catan_bots import mcts_bot, value_network
from catan_bots.search.analysis import DECISION_ANALYSIS_VERSION, SEARCH_KEYS
from catan_engine.actions import Phase
from catan_engine.dev_cards import DevCard
from catan_engine.resources import Resource
from catan_engine.state import GameConfig, initialize_game
from catan_eval import create_agent
from catan_eval.agents import DECISION_TELEMETRY_VERSION

EXAMPLE_PATH = Path(__file__).with_name("bot_step_analysis_example.json")
API_DOC = Path(__file__).resolve().parents[2] / "docs" / "API.md"


@pytest.fixture
def live_checkpoint(tmp_path, monkeypatch):
    """The serving checkpoint path, initially missing (heuristic-only search)."""
    path = tmp_path / "live.json"
    for module in (value_network, mcts_bot):
        monkeypatch.setattr(module, "DEFAULT_VALUE_NETWORK_PATH", path)
    return path


@pytest.fixture
def client(monkeypatch, live_checkpoint):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("POSTGRES_URL", raising=False)
    monkeypatch.delenv("VERCEL", raising=False)
    # Seat 1 places first, so the bot makes the first two moves of a human game.
    monkeypatch.setattr(routes_games, "initialize_game", lambda *, seed: initialize_game(GameConfig(starting_player=1), seed=0))
    with TestClient(app) as client:
        yield client


def _save_serving_checkpoint(path):
    size = len(value_network.FEATURE_NAMES)
    network = value_network.ValueNetwork.from_dict({
        "input_size": size,
        "hidden_size": 1,
        "hidden_weights": [[0.0] * size],
        "hidden_bias": [0.0],
        "output_weights": [0.0],
        "output_bias": 0.0,
    })
    value_network.save_value_network(network, path, metadata={"serving_ready": True})


def _new_game(client, *, spectator=True):
    response = client.post("/games/new", json={"spectator": spectator})
    assert response.status_code == 200, response.text
    return response.json()


def _bot_step(client, body):
    response = client.post("/games/bot-step", json={"game_id": body["game_id"], "ply": body["ply"]})
    assert response.status_code == 200, response.text
    return response.json()


def _hidden_dev_cards_state():
    """Seat 1 to move in MAIN, holding Monopoly and Year of Plenty (both playable)."""
    state = initialize_game(GameConfig(starting_player=1), seed=19)
    state.phase = Phase.MAIN
    for card in (DevCard.MONOPOLY, DevCard.YEAR_OF_PLENTY):
        state.dev_card_deck.remove(card)
        state.players[1].add_dev_card(card, new=False)
    state.players[0].resources[Resource.ORE] = 3
    return state


def test_spectator_bot_step_returns_analysis_for_the_pinned_agent(client):
    created = _new_game(client)
    assert created["legal_actions"] == []  # no human seat
    step = _bot_step(client, created)
    analysis = step["analysis"]
    DecisionAnalysisModel.model_validate(analysis)
    pinned = create_agent("mcts").describe()
    assert analysis["agent"] == {key: pinned[key] for key in ("spec", "registry_version", "model_digest")}
    assert analysis["analysis_version"] == DECISION_ANALYSIS_VERSION
    assert analysis["telemetry_version"] == DECISION_TELEMETRY_VERSION
    assert analysis["ply"] == 0 and analysis["seat"] == 1 and analysis["phase"] == "SETUP_SETTLEMENT"
    assert analysis["action"] == step["action"] == {key: step["action"][key] for key in ("action_type", "player_id", "payload")}
    assert analysis["search_detail"] == "searched" and analysis["searched"] is True
    candidates = analysis["candidates"]
    assert candidates and all(set(item) == {"action", "visits", "prior", "search_estimate"} for item in candidates)
    assert analysis["action"] in [item["action"] for item in candidates]
    assert sum(item["visits"] for item in candidates) == analysis["iterations"] > 0
    assert all(item["search_estimate"] is None or 0.0 <= item["search_estimate"] <= 1.0 for item in candidates)
    assert 0.0 < analysis["root_coverage"] <= 1.0 and analysis["max_depth"] >= 1
    assert analysis["mode"] == "fixed" and analysis["budget_s"] is None and analysis["stopped_by_deadline"] is False
    assert analysis["elapsed_s"] > 0.0
    # Both seats are bots, each with its own pinned agent.
    second = _bot_step(client, step)
    assert second["analysis"]["seat"] == 1 and second["analysis"]["phase"] == "SETUP_ROAD"
    agents = routes_games._games[created["game_id"]].agents
    assert set(agents) == {0, 1} and agents[0] is not agents[1]


def test_spectator_sessions_reject_human_moves(client):
    created = _new_game(client)
    response = client.post("/games/action", json={"game_id": created["game_id"], "ply": 0, "action": {}})
    assert response.status_code == 400
    assert response.json() == {"detail": "spectator sessions have no human seat"}


def test_human_game_never_reveals_unplayed_dev_cards(client, monkeypatch):
    monkeypatch.setattr(routes_games, "initialize_game", lambda *, seed: _hidden_dev_cards_state())
    monkeypatch.setattr(routes_games, "randbits", lambda _: 2)
    # Spectators see that the bot weighed its Monopoly (the leak this guards against) ...
    watched = _bot_step(client, _new_game(client))
    assert watched["action"]["action_type"] == "PLAY_YEAR_OF_PLENTY"
    assert "PLAY_MONOPOLY" in {item["action"]["action_type"] for item in watched["analysis"]["candidates"]}
    # ... but the human's opponent's bot-step says nothing about its unplayed cards.
    step = _bot_step(client, _new_game(client, spectator=False))
    assert step["analysis"] is None
    # Human games search against a clock. Either card can be played, but the
    # other must remain hidden regardless of how many iterations fit.
    unplayed = {"PLAY_MONOPOLY", "PLAY_YEAR_OF_PLENTY"} - {step["action"]["action_type"]}
    for card in unplayed:
        assert card not in json.dumps(step)


def test_game_keeps_its_pinned_model_across_bot_steps(client, live_checkpoint, monkeypatch):
    created_agents = []
    new_agent = routes_games._new_agent

    def counting():
        created_agents.append(new_agent())
        return created_agents[-1]

    monkeypatch.setattr(routes_games, "_new_agent", counting)
    created = _new_game(client)
    first = _bot_step(client, created)
    heuristic_identity = first["analysis"]["agent"]
    # A serving model is published mid-match: this game must not pick it up.
    _save_serving_checkpoint(live_checkpoint)
    second = _bot_step(client, first)
    assert second["analysis"]["agent"] == heuristic_identity
    assert second["analysis"]["ply"] == 1
    assert len(created_agents) == 2  # one per bot seat, at creation only
    for agent in created_agents:
        assert agent._search_bot.value_network is None and agent.config["reload"] is False
    # A game created after the publish pins the new model.
    later = _new_game(client)
    assert _bot_step(client, later)["analysis"]["agent"]["model_digest"] != heuristic_identity["model_digest"]
    assert created_agents[2]._search_bot.value_network is not None


def test_concurrent_games_do_not_share_decision_state(client):
    games = [_new_game(client) for _ in range(2)]
    agents = [routes_games._games[game["game_id"]].agents[1] for game in games]
    assert agents[0] is not agents[1] and agents[0]._search_bot is not agents[1]._search_bot
    first = _bot_step(client, games[0])["analysis"]
    second = _bot_step(client, games[1])["analysis"]
    assert first["agent"] == second["agent"]
    assert agents[0]._search_bot._decision_slot is not agents[1]._search_bot._decision_slot


def test_non_search_agent_reports_identity_and_timing_only(client, monkeypatch):
    monkeypatch.setattr(routes_games, "_GAME_AGENT_SPEC", "greedy")
    step = _bot_step(client, _new_game(client))
    analysis = step["analysis"]
    assert analysis["agent"]["spec"] == "greedy" and analysis["agent"]["model_digest"]
    assert analysis["search_detail"] == "not_search" and analysis["searched"] is False
    assert all(analysis[key] is None for key in (*SEARCH_KEYS, "iterations", "mode", "budget_s", "stopped_by_deadline"))
    assert analysis["action"] == step["action"] and analysis["elapsed_s"] >= 0.0


@pytest.mark.parametrize("spectator", [True, False])
def test_a_telemetry_failure_keeps_the_move(client, monkeypatch, spectator):
    def broken(self):
        raise ValueError("telemetry exploded")

    monkeypatch.setattr(mcts_bot.MCTSBot, "last_decision_info", broken)
    created = _new_game(client, spectator=spectator)
    step = _bot_step(client, created)
    assert step["ply"] == 1 and step["action"]["action_type"] == "PLACE_SETTLEMENT"
    if spectator:
        assert step["analysis"]["search_detail"] == "unavailable"
        assert all(step["analysis"][key] is None for key in SEARCH_KEYS)
    else:
        assert step["analysis"] is None


def test_watch_hides_a_bad_mcts_checkpoint_behind_503(client, live_checkpoint):
    live_checkpoint.write_text('{"schema_version": 1, "network": {"input_size": 87}}', encoding="utf-8")
    response = client.post("/games/new", json={"spectator": True})
    assert response.status_code == 503
    assert response.json() == {"detail": "bot checkpoint unavailable; see server log"}


def test_documented_example_is_a_valid_recorded_response():
    """docs/API.md shows tests/web/bot_step_analysis_example.json, recorded from a real
    spectator bot-step; both must stay valid against the response model."""
    example = json.loads(EXAMPLE_PATH.read_text(encoding="utf-8"))
    DecisionAnalysisModel.model_validate(example)
    assert sum(item["visits"] for item in example["candidates"]) == example["iterations"]
    assert example["action"] in [item["action"] for item in example["candidates"]]
    doc = API_DOC.read_text(encoding="utf-8")
    block = doc.split("<!-- bot-step-analysis-example -->")[1].split("```json")[1].split("```")[0]
    assert json.loads(block) == example
