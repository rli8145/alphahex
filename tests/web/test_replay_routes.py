import json

import pytest

pytest.importorskip("httpx")

from fastapi.testclient import TestClient

from catan_api.app import app
from catan_api.dev_record_replay import record_game
from catan_api.state_payload import state_payload
from catan_engine.replay import encode_replay, reconstruct, save_replay


@pytest.fixture(scope="module")
def archive():
    replay, error = record_game("greedy", "random", seed=3, max_turns=1)
    assert error is None
    return replay


@pytest.fixture
def replay_dir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return tmp_path / "data" / "replays"


@pytest.fixture
def client(replay_dir):
    with TestClient(app) as test_client:
        yield test_client


def test_list_and_get_archive(client, replay_dir, archive):
    assert client.get("/replays").json() == {"replays": []}
    save_replay(archive, str(replay_dir / "test match.json"))
    response = client.get("/replays")
    assert response.status_code == 200
    assert response.json()["replays"] == [{
        "id": "test match.json",
        "kind": "archive",
        "playable": True,
        "agents": list(archive.header.agents),
        "seed": archive.header.seed,
        "created_at": archive.header.created_at,
        "winner": archive.result.winner,
        "stop_reason": archive.result.stop_reason.value,
        "plies": len(archive.events),
    }]
    detail = client.get("/replays/test%20match.json")
    assert detail.status_code == 200
    assert detail.json() == encode_replay(archive)


def test_states_range_and_seek_backwards(client, replay_dir, archive):
    save_replay(archive, str(replay_dir / "match.json"))
    path = "/replays/match.json/states"
    last = len(archive.events)
    expected = [state_payload(state) for state in reconstruct(archive)]
    assert client.get(path).json() == {"from": 0, "to": 0, "states": expected[:1]}
    assert client.get(path, params={"from": 1, "to": last}).json() == {
        "from": 1, "to": last, "states": expected[1:]
    }
    assert client.get(path, params={"from": 2}).json() == {"from": 2, "to": 2, "states": [expected[2]]}
    assert client.get(path, params={"to": last}).json() == {"from": last, "to": last, "states": [expected[-1]]}
    for params in ({"from": -1}, {"from": 2, "to": 1}, {"to": last + 1}):
        assert client.get(path, params=params).status_code == 422


def test_bad_ids_and_traversal(client, replay_dir, archive):
    save_replay(archive, str(replay_dir / "inside.json"))
    save_replay(archive, str(replay_dir.parent / "outside.json"))
    bad_ids = (
        "absent.json", "inside", "..%2Finside.json", "..%5Cinside.json",
        "..%2Foutside.json", "..%5Coutside.json", "C%3Ainside.json",
    )
    for replay_id in bad_ids:
        for suffix in ("", "/states"):
            assert client.get(f"/replays/{replay_id}{suffix}").status_code == 404


def test_legacy_summary(client, replay_dir):
    legacy = {"seed": 7, "winner": 1, "final_score": [3, 6], "action_log": [{}]}
    save_replay(legacy, str(replay_dir / "legacy.json"))
    (summary,) = client.get("/replays").json()["replays"]
    assert summary["kind"] == "legacy_summary"
    assert summary["playable"] is False
    assert summary["winner"] == 1
    assert summary["plies"] == 1
    assert client.get("/replays/legacy.json").json() == {**legacy, "kind": "legacy_summary"}
    assert client.get("/replays/legacy.json/states").status_code == 422


def test_corrupt_and_unsupported_files(client, replay_dir, archive):
    replay_dir.mkdir(parents=True)
    (replay_dir / "corrupt.json").write_text("{", encoding="utf-8")
    unsupported = encode_replay(archive)
    unsupported["header"]["replay_version"] += 1
    (replay_dir / "unsupported.json").write_text(json.dumps(unsupported), encoding="utf-8")
    assert client.get("/replays").json() == {"replays": []}
    for filename in ("corrupt.json", "unsupported.json"):
        assert client.get(f"/replays/{filename}").status_code == 422
        assert client.get(f"/replays/{filename}/states").status_code == 422


def test_unreconstructable_transition(client, replay_dir, archive):
    payload = encode_replay(archive)
    payload["events"][0]["action"]["payload"]["node_id"] = -1
    save_replay(payload, str(replay_dir / "invalid.json"))
    path = "/replays/invalid.json/states"
    assert client.get(path).status_code == 200
    for _ in range(2):
        response = client.get(path, params={"from": 1})
        assert response.status_code == 422
        assert "ply 1" in response.json()["detail"]


def test_deployed_api_does_not_serve_private_archives(client, replay_dir, archive, monkeypatch):
    save_replay(archive, str(replay_dir / "match.json"))
    monkeypatch.setenv("VERCEL", "1")
    for path in ("/replays", "/replays/match.json", "/replays/match.json/states"):
        assert client.get(path).status_code == 404
