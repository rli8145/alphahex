"""The adapter test deliberately runs outside every arena and diagnostic seed block."""

import copy
from pathlib import Path

import pytest

from catan_bots.search import p41_screen as screen
from catan_engine import replay
from catan_ml._validation import load_json
from catan_ml.self_play import encode


@pytest.fixture(scope="module")
def actual_pair(tmp_path_factory):
    """A real timed runner, archive and JSON-plan round trip, limited to two plies."""
    pytest.importorskip("torch")
    from catan_bots.mcts_bot import DEFAULT_WEIGHTS, MCTSBot
    from catan_ml import leaf

    seed = 3_041_003
    folder = tmp_path_factory.mktemp("pair")
    (folder / f"{seed}.lock").write_bytes(b"1")
    play_game = screen.arena.play_game

    def short_game(*args, **kwargs):
        kwargs["max_actions"] = 2
        return play_game(*args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        # Keep the real registry, cycle_arena._play, arena identity check,
        # swapped play, GC observer, journal serialization and replay writer.
        patch.setattr(leaf, "load_search", lambda *args: (
            MCTSBot(weights=DEFAULT_WEIGHTS, use_value_network=False), {}))
        patch.setattr(screen.arena, "play_game", short_game)
        patch.setattr(screen, "_engine_git_info", lambda: ("fixture", False))
        patch.setattr(replay, "_engine_git_info", lambda: ("fixture", False))
        settings = screen.settings(Path("fixture.json"), [seed, 1], .25, 125)
        plan = load_json(encode(dict(sha="fixture", screen=settings)))
        assert isinstance(plan["screen"]["agents"], list)
        assert screen.worker(folder, seed, plan) == seed
    games = load_json((folder / f"{seed}.json").read_bytes())
    return folder, games, plan


def test_real_adapter_accepts_persisted_agent_identity_and_replays(actual_pair):
    folder, games, plan = actual_pair
    assert [g["a_seat"] for g in games] == [0, 1]
    for game in games:
        assert len(game["decisions"]) == 2 and game["truncated"]
        assert screen.audit_game(folder, game, plan) == screen.digest((folder / game["replay_path"]).read_bytes())


@pytest.mark.parametrize("field", [
    "identity", "board_seed", "config", "mode", "phase", "latency_ms", "determinize_fallback",
])
def test_real_archive_tampering_is_unsafe(actual_pair, tmp_path, field):
    folder, games, plan = actual_pair
    game = copy.deepcopy(games[0])
    path = tmp_path / game["replay_path"]
    path.parent.mkdir()
    archive = load_json((folder / game["replay_path"]).read_bytes())
    header = archive["header"]
    info = archive["events"][0]["telemetry"]
    if field == "identity":
        header["agents"][0]["model_digest"] = "different"
    elif field == "board_seed":
        header["initial_state"]["rng_seed"] += 1
    elif field == "config":
        header["initial_state"]["config"]["target_vp"] += 1
    elif field == "mode":
        info["agent"]["mode"] = "fixed"
    elif field == "phase":
        info["phase"] = "MAIN"
    elif field == "latency_ms":
        info["latency_ms"] += 1
    else:
        info["agent"]["determinize_fallback"] = True
    path.write_bytes(encode(archive))
    with pytest.raises(screen.Unsafe) as caught:
        screen.audit_game(tmp_path, game, plan)
    key = "determinize_fallback" if field == "determinize_fallback" else "replay_audit_failure"
    assert any(row[2] == key for row in caught.value.report["counts"])


@pytest.mark.parametrize("stage,n", [("screen", 6), ("confirmation", 123)])
@pytest.mark.parametrize("field", ["determinize_fallback", "replay_audit_failure", "deadline_fallback"])
def test_both_stages_pause_by_agent_and_phase_before_scoring(
        actual_pair, tmp_path, monkeypatch, stage, n, field):
    folder, games, original = actual_pair
    plan = dict(original, stage=stage, confirmation=dict(original["screen"], block=[21115, 123]))
    # Use a synthetic complete sample for the gate. Its first replay is
    # the real fixture, with one targeted bad telemetry field.
    pairs = [copy.deepcopy(games) for _ in range(n)]
    for pair in pairs:
        for game in pair:
            game.update(truncated=False, stop_reason="finished", winner=0)
    first = pairs[0][0]
    decision = first["decisions"][0]
    role = "A" if decision["seat"] == first["a_seat"] else "B"
    path = tmp_path / first["replay_path"]
    path.parent.mkdir()
    archive = load_json((folder / first["replay_path"]).read_bytes())
    if field == "deadline_fallback":
        decision["deadline_fallback"] = True
    elif field == "determinize_fallback":
        archive["events"][0]["telemetry"]["agent"]["determinize_fallback"] = True
    else:
        archive["events"][0]["telemetry"]["latency_ms"] += 1
    path.write_bytes(encode(archive))
    real = screen.audit_game
    monkeypatch.setattr(screen, "audit_game", lambda p, game, plan: real(p, game, plan) if game is first else "ok")
    monkeypatch.setattr(screen.arena, "_game_score", lambda *args: pytest.fail("unsafe result was scored"))
    with pytest.raises(screen.Unsafe), screen.pause_on_unsafe(tmp_path, stage):
        screen.audited_scores(tmp_path, pairs, plan, screen.Safety())
    pause = load_json((tmp_path / "pause.json").read_bytes())
    assert pause["stage"] == stage
    assert pause["safety"]["phases"][role][decision["phase"]][field] == 1
