"""Live watch v1 uses the same pinned identities and decision analysis throughout a game."""

import pytest
from fastapi.testclient import TestClient

from catan_api import routes_games
from catan_api.app import app
from catan_api.schemas import DecisionAnalysisModel
from catan_bots import value_network
from catan_engine.dev_cards import DevCard
from catan_engine.observation import observation_from_dict
from catan_engine.state import GameConfig, initialize_game
from catan_eval import AGENT_REGISTRY_VERSION, create_agent


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.delenv("VERCEL", raising=False)
    monkeypatch.setattr(value_network, "DEFAULT_VALUE_NETWORK_PATH", tmp_path / "missing.json")
    monkeypatch.setattr(routes_games, "randbits", lambda _: 2)
    monkeypatch.setattr(routes_games, "record_finished_game", lambda **kw: pytest.fail("watch game recorded"))
    with TestClient(app) as client:
        yield client


def watch(client, agents, **options):
    response = client.post("/games/new", json={"spectator": True, "agents": agents, **options})
    assert response.status_code == 200, response.text
    return response.json()


def step(client, position):
    response = client.post("/games/bot-step", json={key: position[key] for key in ("game_id", "ply")})
    assert response.status_code == 200, response.text
    return response.json()


def test_agent_catalog(client, monkeypatch):
    catalog = client.get("/games/agents").json()
    assert catalog["watch_version"] == 1
    assert catalog["registry_version"] == AGENT_REGISTRY_VERSION
    options = {item["name"]: item["options"] for item in catalog["agents"]}
    flags = dict.fromkeys(("discard", "roads", "chance", "widen"), "flag")
    assert options == {
        "heuristic": {**dict.fromkeys(("it", "d", "b"), "positive_integer"), **flags},
        "mcts": flags, "optimal": flags, "lookahead2": {"b": "positive_integer"},
        "greedy": {}, "legacy": {}, "lookahead1": {}, "random": {},
    }
    for name, keys in options.items():
        spec = name + (":" + ",".join(f"{key}=1" for key in keys) if keys else "")
        assert create_agent(spec)
    monkeypatch.setenv("VERCEL", "1")
    assert client.get("/games/agents").status_code == 503


@pytest.mark.parametrize("options", [
    {"agents": ["greedy"]}, {"agents": ["greedy", "random", "legacy"]},
    {"agents": ["missing", "random"]}, {"agents": ["random", "nn"]},
    {"agents": ["mcts:it=1", "random"]}, {"agents": ["greedy", "heuristic:widen=3"]},
    {"agents": ["greedy", "lookahead2:b=0"]}, {"deadline_s": -1}, {"deadline_s": True},
])
def test_rejects_invalid_options(client, options):
    assert client.post("/games/new", json={"spectator": True, **options}).status_code in (400, 422)


def test_human_sessions_never_accept_watch_options_or_reveal_hands(client, monkeypatch):
    for options in ({"agents": ["random", "legacy"]}, {"deadline_s": 1.5}):
        assert client.post("/games/new", json=options).status_code == 400
    state = initialize_game(GameConfig(starting_player=1), seed=2)
    state.dev_card_deck.remove(DevCard.VICTORY_POINT)
    state.players[1].add_dev_card(DevCard.VICTORY_POINT, new=False)
    monkeypatch.setattr(routes_games, "initialize_game", lambda *, seed: state)
    watched = watch(client, ["greedy", "random"])
    assert watched["hands"][1]["dev_cards"]["VICTORY_POINT"] == 1
    assert watched["hands"][1]["total_vp"] == 1
    human = client.post("/games/new", json={}).json()
    moved = step(client, human)
    assert moved["analysis"] is None
    for body in (human, moved):
        assert {"hands", "final_reveal", "watch_version", "agents", "deadline_s", "deadline_fallback"}.isdisjoint(body)
        observation_from_dict(body["observation"])


@pytest.mark.parametrize("spec, detail", [
    ("legacy", "unavailable"), ("lookahead1", "not_search"), ("lookahead2:b=2", "not_search"),
    ("random", "not_search"), ("optimal:widen=1", "searched"),
])
def test_agent_can_move_from_setup(client, spec, detail):
    created = watch(client, [spec, "random"])
    identity = create_agent(spec).describe()
    assert created["agents"][0] == {key: identity[key] for key in ("spec", "registry_version", "model_digest")}
    moved = step(client, created)
    assert moved["analysis"]["agent"] == created["agents"][0]
    assert moved["analysis"]["search_detail"] == detail
    assert "_state" not in moved["observation"]
    assert "dev_card_deck" not in moved and "rng_seed" not in moved


def test_watch_full_game_with_analysis(client):
    specs = ["heuristic:it=2,d=1,b=3", "greedy"]
    position = watch(client, specs)
    pinned = position["agents"]
    assert position["watch_version"] == 1 and position["deadline_s"] is None
    assert position["ply"] == 0 and len(position["hands"]) == 2
    for seat, spec in enumerate(specs):
        identity = create_agent(spec).describe()
        assert pinned[seat] == {key: identity[key] for key in ("spec", "registry_version", "model_digest")}
    details = set()
    for ply in range(1000):
        chooser = position["observation"]["chooser"]
        position = step(client, position)
        assert position["watch_version"] == 1 and position["ply"] == ply + 1
        assert not position["deadline_fallback"] and position["legal_actions"] == []
        assert len(position["hands"]) == 2
        analysis = DecisionAnalysisModel.model_validate(position["analysis"])
        assert analysis.ply == ply and analysis.seat == chooser
        assert analysis.agent.model_dump() == pinned[chooser]
        assert analysis.action["action_type"] == position["action"]["action_type"]
        details.add(analysis.search_detail)
        if position["winner"] is not None:
            break
    assert position["winner"] in (0, 1)
    assert position["final_reveal"] == position["hands"]
    assert {"searched", "shortcut", "not_search"} <= details
    finished = step(client, position)
    assert finished["ply"] == position["ply"] and finished["analysis"] is None


def test_deadline_is_passed_and_late_choices_do_not_supply_candidates(client, monkeypatch):
    created = watch(client, ["heuristic:it=1", "random"], deadline_s=1.5)
    assert created["deadline_s"] == 1.5
    agent = routes_games._games[created["game_id"]].agents[0]
    clock = iter([10.0, 10.1, 12.0])
    monkeypatch.setattr(routes_games, "perf_counter", lambda: next(clock))

    def choose(observation, actions, rng, *, deadline):
        assert deadline == 11.5
        return actions[-1]

    monkeypatch.setattr(agent, "choose_action", choose)
    monkeypatch.setattr(agent, "last_decision_info", lambda: {"iterations": 15})
    moved = step(client, created)
    assert moved["deadline_fallback"]
    assert moved["action"]["payload"] == {"node_id": 0}
    assert moved["analysis"]["action"] == moved["action"]
    assert moved["analysis"]["iterations"] is None and moved["analysis"]["candidates"] is None


def test_zero_deadline_skips_agent_and_never_reads_stale_telemetry(client, monkeypatch):
    created = watch(client, ["heuristic", "random"], deadline_s=0)
    agent = routes_games._games[created["game_id"]].agents[0]
    monkeypatch.setattr(agent, "choose_action", lambda *a, **kw: pytest.fail("expired deadline"))
    monkeypatch.setattr(agent, "last_decision_info", lambda: pytest.fail("stale telemetry"))
    moved = step(client, created)
    assert moved["deadline_fallback"] is True
    assert moved["analysis"]["search_detail"] == "unavailable"
    assert moved["analysis"]["action"] == moved["action"]
