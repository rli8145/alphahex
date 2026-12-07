import json

import pytest
from fastapi.testclient import TestClient
from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

from catan_api import routes_replays
from catan_api.app import app
from catan_api.dev_record_replay import record_game
from catan_api.state_payload import state_payload
from catan_engine.replay import encode_replay, reconstruct, save_replay


REPLAY_PATHS = ("/replays", "/replays/match.json", "/replays/match.json/states")


@pytest.fixture(scope="module")
def archive():
    replay, error = record_game("greedy", "random", seed=3, max_turns=1)
    assert error is None
    return replay


@pytest.fixture
def replay_dir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return tmp_path / "data" / "replays"


def replay_client(peer, *, include_host=True):
    proxied_app = ProxyHeadersMiddleware(app, trusted_hosts="127.0.0.1")

    async def app_with_peer(scope, receive, send):
        if scope["type"] == "http":
            scope = {**scope, "client": (peer, 50000)}
            if not include_host:
                # TestClient automatically inserts a Host header.
                scope["headers"] = [(key, value) for key, value in scope["headers"] if key != b"host"]
        await proxied_app(scope, receive, send)

    return TestClient(app_with_peer, base_url="http://127.0.0.1:8000")


@pytest.fixture
def client(replay_dir, monkeypatch):
    monkeypatch.setenv("CATAN_LOCAL_REPLAYS", "1")
    monkeypatch.delenv("VERCEL", raising=False)
    with replay_client("127.0.0.1") as test_client:
        yield test_client


def test_replays_denied_by_default(client, replay_dir, archive, monkeypatch):
    save_replay(archive, str(replay_dir / "match.json"))
    monkeypatch.delenv("CATAN_LOCAL_REPLAYS")
    for path in REPLAY_PATHS:
        assert client.get(path).status_code == 404


def test_replays_denied_to_non_loopback_peer(client, replay_dir, archive):
    save_replay(archive, str(replay_dir / "match.json"))
    with replay_client("192.0.2.1") as remote:
        for path in REPLAY_PATHS:
            assert remote.get(path, headers={"X-Forwarded-For": "127.0.0.1"}).status_code == 404


def test_replays_denied_with_non_local_host(client, replay_dir, archive):
    save_replay(archive, str(replay_dir / "match.json"))
    with replay_client("127.0.0.1", include_host=False) as no_host:
        for path in REPLAY_PATHS:
            for host in ("example.com:8000", "a_b.example.com:8000", "x~y.example:8000"):
                assert client.get(path, headers={"Host": host}).status_code == 404
            assert no_host.get(path).status_code == 404


def test_loopback_proxy_preserves_the_remote_client(client, replay_dir, archive):
    save_replay(archive, str(replay_dir / "match.json"))
    for path in REPLAY_PATHS:
        local = {"X-Forwarded-For": "127.0.0.1"}
        remote = {"X-Forwarded-For": "192.0.2.1"}
        remote_with_claimed_loopback = {"X-Forwarded-For": "127.0.0.1, 192.0.2.1"}
        assert client.get(path, headers=local).status_code == 200
        assert client.get(path, headers=remote).status_code == 404
        assert client.get(path, headers=remote_with_claimed_loopback).status_code == 404


def test_replay_cors(client, replay_dir, archive):
    save_replay(archive, str(replay_dir / "match.json"))
    untrusted = {"Origin": "https://example.com"}
    preflight = {"Access-Control-Request-Method": "GET", "Access-Control-Request-Headers": "Authorization"}
    for path in REPLAY_PATHS:
        response = client.get(path, headers=untrusted)
        assert response.status_code == 404
        assert "access-control-allow-origin" not in response.headers
        response = client.options(path, headers={**untrusted, **preflight})
        assert response.status_code == 400
        assert "access-control-allow-origin" not in response.headers
        for origin in ("http://localhost:5173", "http://127.0.0.1:5173"):
            local = {"Origin": origin}
            response = client.get(path, headers=local)
            assert response.status_code == 200
            assert response.headers["access-control-allow-origin"] == origin
            response = client.options(path, headers={**local, **preflight})
            assert response.status_code == 200
            assert response.headers["access-control-allow-origin"] == origin

    assert client.get("/health", headers=untrusted).headers["access-control-allow-origin"] == "*"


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
    for state in expected:
        del state["action_log"]
    assert client.get(path).json() == {"from": 0, "to": 0, "states": expected[:1]}
    assert client.get(path, params={"from": 1, "to": last}).json() == {
        "from": 1, "to": last, "states": expected[1:]
    }
    assert client.get(path, params={"from": 2}).json() == {"from": 2, "to": 2, "states": [expected[2]]}
    assert client.get(path, params={"to": last}).json() == {"from": last, "to": last, "states": [expected[-1]]}
    for params in ({"from": -1}, {"from": 2, "to": 1}, {"to": last + 1}):
        assert client.get(path, params=params).status_code == 422


def test_states_span_limit(client, replay_dir):
    replay, error = record_game("random", "random", seed=3, max_turns=40)
    assert error is None
    assert len(replay.events) >= 66
    save_replay(replay, str(replay_dir / "long.json"))
    path = "/replays/long.json/states"
    response = client.get(path, params={"from": 1, "to": 65})
    assert response.status_code == 200
    assert len(response.json()["states"]) == 65
    response = client.get(path, params={"from": 1, "to": 66})
    assert response.status_code == 422
    assert response.json()["detail"] == "expected to - from <= 64"


def test_listing_does_not_evict_playback(client, replay_dir, archive, monkeypatch):
    calls = []

    def track_reconstruction(replay):
        calls.append(replay)
        return reconstruct(replay)

    monkeypatch.setattr(routes_replays, "reconstruct", track_reconstruction)
    save_replay(archive, str(replay_dir / "match.json"))
    for index in range(12):
        save_replay({"seed": index, "winner": 0}, str(replay_dir / f"summary-{index}.json"))

    path = "/replays/match.json/states"
    assert client.get(path).status_code == 200
    assert len(client.get("/replays").json()["replays"]) == 13
    assert client.get(path, params={"from": 1}).status_code == 200
    assert len(calls) == 1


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
    for path in REPLAY_PATHS:
        assert client.get(path).status_code == 404
