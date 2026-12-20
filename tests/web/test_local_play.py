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
    assert version["local_play_version"] == 1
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
    preview = client.get("/bots/version", params={"opponent": "heuristic", "difficulty": difficulty})
    assert preview.json() == created["bot"]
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


def test_human_keeps_late_choice_and_reports_overshoot(client, monkeypatch, caplog):
    created = client.post("/games/new", json={"opponent": "heuristic"}).json()
    game = routes_games._games[created["game_id"]]
    clock = iter([10.0, 15.25])
    monkeypatch.setattr(routes_games, "perf_counter", lambda: next(clock))
    chosen = []

    def late(obs, actions, rng, *, deadline):
        assert deadline == 15.0 and actions[0] != actions[-1]
        chosen.append(actions[-1].to_dict())
        return actions[-1]

    monkeypatch.setattr(game.agents[1], "choose_action", late)
    step = client.post("/games/bot-step", json={"game_id": created["game_id"], "ply": 0}).json()
    assert step["action"] == chosen[0] and step["overshoot_s"] == .25
    assert not step["heuristic_fallback"] and step["analysis"] is None
    assert "exceeded its budget at ply 0" in caplog.text


def test_one_ply_recovery_keeps_the_original_agent(client, monkeypatch, caplog):
    created = client.post("/games/new", json={"opponent": "heuristic"}).json()
    game_id = created["game_id"]
    agent = routes_games._games[game_id].agents[1]
    clock = iter([10.0, 15.25, 15.5, 20.0, 21.0])
    monkeypatch.setattr(routes_games, "perf_counter", lambda: next(clock))
    calls = []

    def fail_once(obs, actions, rng, *, deadline):
        calls.append("original")
        if len(calls) == 1:
            obs.clear()
            actions.clear()
            raise RuntimeError("private failure detail")
        return actions[0]

    def recover(obs, actions, rng, *, deadline):
        assert deadline == 16.75 and obs["player_id"] == 1
        calls.append(actions[-1].to_dict())
        return actions[-1]

    def backup(spec):
        assert spec == "heuristic"
        fresh = local_play.create_agent(spec)
        fresh.choose_action = recover
        return fresh

    monkeypatch.setattr(agent, "choose_action", fail_once)
    monkeypatch.setattr(routes_games, "create_agent", backup)
    step = client.post("/games/bot-step", json={"game_id": game_id, "ply": 0}).json()
    assert step["action"] == calls[1] and step["ply"] == 1 and step["heuristic_fallback"]
    assert step["overshoot_s"] == .5 and step["analysis"] is None
    assert "private failure detail" in caplog.text and "private failure detail" not in json.dumps(step)
    second = client.post("/games/bot-step", json={"game_id": game_id, "ply": 1}).json()
    assert second["ply"] == 2 and not second["heuristic_fallback"]
    assert second["overshoot_s"] == 0 and calls[2:] == ["original"]
    assert client.get("/bots/version", params={"game_id": game_id}).json() == created["bot"]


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


def test_torch_dll_error_is_an_inference_failure(client, monkeypatch):
    def unavailable():
        raise OSError("missing DLL")

    monkeypatch.setattr(local_play, "_neural_agent", unavailable)
    version = client.get("/bots/version?opponent=tempered-blend").json()
    assert version["fallback_reason"] == "inference_unavailable"


def test_preview_caches_metadata_only_and_rechecks_heads(client, model, monkeypatch):
    import torch

    load = local_play._neural_agent
    loads = []
    threads = []
    monkeypatch.setattr(torch, "get_num_threads", lambda: 4)
    monkeypatch.setattr(torch, "set_num_threads", threads.append)

    def counted():
        loads.append(1)
        return load()

    monkeypatch.setattr(local_play, "_neural_agent", counted)
    url = "/bots/version?opponent=tempered-blend"
    first = client.get(url).json()
    deep = client.get(url + "&difficulty=deep").json()
    assert deep == {**first, "difficulty": "deep", "deadline_s": 10}
    assert len(loads) == 1 and threads == [1]
    created = client.post("/games/new", json={"opponent": "tempered-blend"}).json()
    assert created["bot"] == first and len(loads) == 2
    model.with_name("value.json").write_bytes(b"{}")
    assert client.get(url).json()["fallback_reason"] == "checkpoint_invalid"
    assert len(loads) == 3
    assert client.get("/bots/version", params={"game_id": created["game_id"]}).json() == first
    assert client.get(url + "&difficulty=nope").status_code == 422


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


def test_failed_heuristic_recovery_still_plays_a_legal_move(client, monkeypatch, caplog):
    game_id = client.post("/games/new", json={"opponent": "heuristic"}).json()["game_id"]
    game = routes_games._games[game_id]

    def broken(obs, actions, rng, *, deadline):
        raise RuntimeError("private failure detail")

    def backup(spec):
        fresh = local_play.create_agent(spec)
        fresh.choose_action = broken
        return fresh

    monkeypatch.setattr(game.agents[1], "choose_action", broken)
    monkeypatch.setattr(routes_games, "create_agent", backup)
    legal = routes_games.get_legal_actions(game.state)
    step = client.post("/games/bot-step", json={"game_id": game_id, "ply": 0}).json()
    assert step["ply"] == 1 and step["heuristic_fallback"] and step["action"] == legal[0].to_dict()
    assert "Heuristic recovery failed" in caplog.text and "private failure detail" not in json.dumps(step)


def test_unreadable_model_is_not_reported_as_missing_torch(client, monkeypatch):
    def unreadable():
        raise PermissionError("access denied")

    monkeypatch.setattr(local_play, "_neural_agent", unreadable)
    version = client.get("/bots/version?opponent=tempered-blend").json()
    assert version["bot"] == "heuristic" and version["fallback_reason"] == "checkpoint_unreadable"


@pytest.mark.parametrize("params", [{"opponent": "heuristic"}, {"difficulty": "quick"}])
def test_game_version_rejects_extra_selectors(client, params):
    game_id = client.post("/games/new", json={"opponent": "heuristic"}).json()["game_id"]
    response = client.get("/bots/version", params={"game_id": game_id, **params})
    assert response.status_code == 400 and "already pins" in response.json()["detail"]


def test_watch_session_and_mcts_difficulty_are_rejected(client):
    watch = client.post("/games/new", json={"spectator": True}).json()["game_id"]
    response = client.get("/bots/version", params={"game_id": watch})
    assert response.status_code == 400 and "watch sessions" in response.json()["detail"]
    response = client.get("/bots/version", params={"opponent": "mcts", "difficulty": "quick"})
    assert response.status_code == 400 and "requires a human opponent" in response.json()["detail"]
