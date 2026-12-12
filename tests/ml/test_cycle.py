import gzip

import pytest

from catan_engine.actions import Action, ActionType
from catan_ml import self_play
from catan_ml.cycle_arena import gate, select
from catan_ml.schema import canonical_action_id


def test_distinct_compound_visit_counts():
    actions = [Action(ActionType.PLAY_ROAD_BUILDING, 0, {"edge_ids": [1, i]}) for i in (2, 3, 4)]
    info = {"iterations": 12, "root_child_visits": [
        {"action": a.to_dict(), "visits": n} for a, n in zip(actions, (8, 4, 0))
    ]}
    assert self_play.root_visits(info) == {canonical_action_id(actions[0]): 8, canonical_action_id(actions[1]): 4}
    with pytest.raises(ValueError, match="missing search visits"):
        self_play.root_visits({**info, "iterations": 13})


def test_two_seat_caps_and_resume(tmp_path, monkeypatch):
    seed = 60000
    sample = self_play.collect("train", seed, max_turns=1)
    path = tmp_path / "games" / f"{seed}.json.gz"
    self_play.atomic(path, gzip.compress(self_play.encode(sample)))
    monkeypatch.setattr(self_play, "collect", lambda *_: pytest.fail("already complete"))
    assert self_play._generate((tmp_path, "train", seed)) == seed
    seen = set()
    for pos in sample["positions"]:
        row = pos["chooser"]
        assert row["seat"] + pos["other"]["player_id"] == 1
        assert row["truncated"] and row["outcome"] is None and not row["value_mask"]
        assert row["provenance"]["teacher_observation"] == "fair"
        assert bool(row["visit_counts"]) == (pos["search"] == "full")
        seen.add(pos["search"])
    assert {"full", "cheap", "shortcut"} <= seen
    sample["positions"][0]["other"]["player_id"] = sample["positions"][0]["chooser"]["seat"]
    with pytest.raises(ValueError, match="1 rejected"):
        self_play.validate(sample, "train", seed)
    with pytest.raises(ValueError, match="unsupported"):
        self_play.validate({**sample, "version": 0}, "train", seed)


def passing():
    phase = dict(deadline_fallback=0, late_proven_win=0, determinize_fallback=0, max_s=1.49, p95_s=1.4)
    return dict(agents=[dict(name="cycle-pure"), dict(name="mcts", config=dict(use_value_network=False))],
                paired=dict(score=.6, score_ci95=[.53, .67], complete_pairs=123, excluded_pairs=0),
                suite="heldout2", seeds=list(range(20869, 20992)), deadline_s=1.5,
                verified=246, games=246, truncated_games=0, errors={}, telemetry_errors_by_agent={"a": 0, "b": 0},
                latency_by_agent_and_phase={"a": {"MAIN": phase}})


def test_first_model_must_clear_every_gate():
    run = passing()
    assert gate(run) == []
    for key, bad in (("deadline_s", .1), ("verified", 245), ("truncated_games", 1), ("seeds", []),
                     ("errors", {"illegal_action": 1}), ("telemetry_errors_by_agent", {"a": 1})):
        assert gate({**run, key: bad})
    for lower in (.5, .525, .51):
        assert gate({**run, "paired": {**run["paired"], "score_ci95": [lower, .65]}})
    for key, value in (("max_s", 1.5), ("deadline_fallback", 1), ("determinize_fallback", 1)):
        run = passing()
        run["latency_by_agent_and_phase"]["a"]["MAIN"][key] = value
        assert gate(run)
    assert select([passing(), {**passing(), "errors": {"agent_crash": 1}}]) is None


def test_support_fails_closed():
    pytest.importorskip("torch")
    from catan_ml.cycle_fit import supported

    counts = dict.fromkeys(("ROLL/0/0", "STEAL/1/1", "DISCARD/0/0", "DISCARD/1/1", "MAIN/0/0"), 8)
    result = dict(dataset={"train": {"support": counts}},
                  offline=dict(leaf_support={"MAIN/0/0": 4}, leaves={"positions": 4}, setup_pips=22,
                               rankings={"ROLL": {"choices": 4}, "STEAL": {"choices": 2}}))
    assert supported(result)
    for key in list(counts):
        count = counts.pop(key)
        assert not supported(result)
        counts[key] = count


def test_local_inputs_and_schema_rejection(tmp_path):
    pytest.importorskip("torch")
    from catan_engine import initialize_game
    from catan_engine.observation import create_observation
    from catan_ml.checkpoint import CheckpointError
    from catan_ml.leaf import features, schema
    from catan_ml.observation_value import ObservationValueNetwork, load_observation_value, save_observation_value

    obs = create_observation(initialize_game(seed=3), 0)
    assert len(features(obs)) == len(schema()["names"])
    assert features(obs)[-8:] == [0] * 8
    obs["public_players"][0]["roads"].append(0)
    assert features(obs)[-7] > 0 and features(obs)[-3] == 0
    save_observation_value(tmp_path / "v2.json", ObservationValueNetwork(4))
    with pytest.raises(CheckpointError):
        load_observation_value(tmp_path / "v2.json", schema=schema())


def test_resume_skips_complete_fit_and_checks_model_pin(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from catan_ml import cycle

    fit = dict(version=1, dataset={}, curves={}, offline={}, models={"pin": "original"})
    self_play.atomic(tmp_path / "fit.json", self_play.encode(fit))
    monkeypatch.setattr(cycle, "generate", lambda *_: pytest.fail("must not generate"))
    monkeypatch.setattr(cycle, "fit", lambda *_: pytest.fail("must not train"))
    monkeypatch.setattr(cycle, "panel", lambda *_: pytest.fail("must not play without support"))
    monkeypatch.setattr(cycle, "load_models", lambda *_: (None, None, fit["models"]))
    monkeypatch.setattr(cycle, "supported", lambda _: False)
    report = cycle.run(tmp_path, 1)
    assert report["decision"] == "retain" and report["matches"] == []
    monkeypatch.setattr(cycle, "load_models", lambda *_: (None, None, {"pin": "other"}))
    with pytest.raises(ValueError, match="changed checkpoints"):
        cycle.run(tmp_path, 1)


def test_resume_only_plays_missing_pairs(tmp_path, monkeypatch):
    from catan_ml import cycle_arena

    directory = tmp_path / "arena" / "cycle-prior-greedy"
    self_play.atomic(directory / "25538.json", b"[]")
    self_play.atomic(directory / "replays" / "25539-a0.json", b"orphan")
    calls = []

    class Agent:
        def describe(self):
            return {"config": {}}

    class InlinePool:
        def __init__(self, workers):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def submit(self, fn, seed, *args):
            calls.append(seed)
            raise RuntimeError("stop before play")

    monkeypatch.setattr(cycle_arena, "create_agent", lambda *_args, **_kwargs: Agent())
    monkeypatch.setattr(cycle_arena, "_engine_git_info", lambda: ("pinned", False))
    monkeypatch.setattr(cycle_arena, "ProcessPoolExecutor", InlinePool)
    args = tmp_path, 1, "cycle-prior", "greedy", 25538, 2, {}
    with pytest.raises(RuntimeError, match="stop before play"):
        cycle_arena.match(*args)
    assert calls == [25539]
    monkeypatch.setattr(cycle_arena, "_engine_git_info", lambda: ("different", False))
    with pytest.raises(ValueError, match="different experiment"):
        cycle_arena.match(*args)
    assert calls == [25539]
