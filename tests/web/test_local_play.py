"""Live human opponents use trusted server pins and finite per-move budgets."""

import hashlib
import json

import pytest
from fastapi.testclient import TestClient

from catan_api import local_play, routes_games
from catan_api.app import app
from catan_engine.state import GameConfig, initialize_game


@pytest.fixture
def manifest(tmp_path, monkeypatch):
    path = tmp_path / "manifest.json"
    monkeypatch.setenv("ALPHAHEX_MANIFEST", str(path))
    return path


@pytest.fixture
def client(manifest, monkeypatch):
    monkeypatch.delenv("VERCEL", raising=False)
    monkeypatch.setattr(
        routes_games, "initialize_game", lambda *, seed: initialize_game(GameConfig(starting_player=1), seed=2),
    )
    with TestClient(app) as client:
        yield client


@pytest.fixture
def model(manifest, monkeypatch):
    pytest.importorskip("torch")
    from catan_ml.leaf import save_models, schema
    from catan_ml.observation_value import ObservationValueNetwork
    from catan_ml.policy_model import PolicyNetwork

    save_models(manifest.parent, PolicyNetwork("scorer", 8), ObservationValueNetwork(8, len(schema()["names"])), {})
    monkeypatch.setattr(local_play, "MANIFEST_SHA256", hashlib.sha256(manifest.read_bytes()).hexdigest())
    return manifest


def test_default_matches_version_and_is_pinned_at_creation(client, monkeypatch):
    version = client.get("/bots/version").json()
    created = client.post("/games/new", json={}).json()
    assert created["bot"] == version
    assert version["difficulty"] == "standard" and version["deadline_s"] == 5
    assert version["default_opponent"] == local_play.DEFAULT_OPPONENT
    if version["default_opponent"] == "tempered-blend":
        assert version["bot"] == "heuristic" and version["fallback_reason"] == "checkpoint_missing"
    monkeypatch.setattr(local_play, "DEFAULT_OPPONENT", "lookahead1")
    later = client.post("/games/new", json={}).json()["bot"]
    assert later["bot"] == "lookahead1" and not later["fallback"]
    assert client.get("/bots/version").json() == later
    assert client.get("/bots/version", params={"game_id": created["game_id"]}).json() == version
    assert client.get("/bots/version?game_id=unknown").status_code == 404


@pytest.mark.parametrize(("difficulty", "seconds"), [("quick", 1.5), ("standard", 5), ("deep", 10), ("expert", 15)])
def test_deadline_reaches_the_pinned_bot(client, monkeypatch, difficulty, seconds):
    created = client.post("/games/new", json={"opponent": "heuristic", "difficulty": difficulty}).json()
    game = routes_games._games[created["game_id"]]
    assert created["bot"]["deadline_s"] == game.deadline_s == seconds
    assert not created["bot"]["fallback"]
    monkeypatch.setattr(routes_games, "perf_counter", lambda: 10.0)
    deadlines = []

    def choose(obs, actions, rng, *, deadline):
        deadlines.append(deadline)
        return actions[0]

    monkeypatch.setattr(game.agents[1], "choose_action", choose)
    step = client.post("/games/bot-step", json={"game_id": created["game_id"], "ply": 0}).json()
    assert deadlines == [10.0 + seconds] and step["analysis"] is None


@pytest.mark.parametrize("options", [
    {"difficulty": 3}, {"difficulty": "unlimited"}, {"opponent": "legacy"},
    {"opponent": "tempered-blend:ckpt=caller.json"}, {"spectator": True, "difficulty": "deep"},
    {"spectator": True, "opponent": "tempered-blend"}, {"spectator": True, "agents": ["tempered-blend", "mcts"]},
])
def test_live_settings_are_not_a_registry_or_path_input(client, options):
    assert client.post("/games/new", json=options).status_code in (400, 422)


@pytest.mark.parametrize("failure", ["checkpoint_missing", "checkpoint_invalid", "inference_unavailable"])
def test_unavailable_model_uses_a_real_heuristic_and_hides_paths(client, manifest, monkeypatch, failure):
    if failure == "checkpoint_invalid":
        manifest.write_text('{"version": 1}', encoding="utf-8")
    elif failure == "inference_unavailable":
        def unavailable():
            raise ImportError("torch")
        monkeypatch.setattr(local_play, "_neural_agent", unavailable)
    version = client.get("/bots/version?opponent=tempered-blend").json()
    created = client.post("/games/new", json={"opponent": "tempered-blend"}).json()
    assert created["bot"] == version
    assert version["bot"] == "heuristic" and version["fallback"] and version["fallback_reason"] == failure
    assert version["manifest_sha256"] is None and not version["serving_ready"]
    assert routes_games._games[created["game_id"]].agents[1].describe()["name"] == "heuristic"
    assert str(manifest.parent.name) not in json.dumps(version)


@pytest.mark.parametrize("head", ["policy.json", "value.json"])
def test_pins_verified_heads_and_rejects_later_corruption(client, model, head):
    options = {"opponent": "tempered-blend", "difficulty": "quick"}
    created = client.post("/games/new", json=options).json()
    version = created["bot"]
    assert version["spec"] == "tempered-blend" and not version["fallback"]
    assert version["active_model"] == "neural" and version["serving_ready"]
    assert version["manifest_sha256"] == local_play.MANIFEST_SHA256
    assert model.parent.name not in json.dumps(version)
    game_id = created["game_id"]
    agent = routes_games._games[game_id].agents[1]
    assert version["model_digest"] == agent.describe()["model_digest"]
    # Whitespace leaves a decodable file but breaks the manifest's hash.
    path = model.with_name(head)
    path.write_bytes(path.read_bytes() + b" ")
    later = client.post("/games/new", json=options).json()["bot"]
    assert later["bot"] == "heuristic" and later["fallback_reason"] == "checkpoint_invalid"
    assert client.get("/bots/version", params={"game_id": game_id}).json() == version
    step = client.post("/games/bot-step", json={"game_id": game_id, "ply": 0}).json()
    assert step["ply"] == 1 and step["analysis"] is None
