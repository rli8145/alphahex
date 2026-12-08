import json
from pathlib import Path

import pytest

from catan_engine.actions import ActionType
from catan_engine.chance import CHANCE_VERSION, RollContext, SeededChance
from catan_engine.observation import OBSERVATION_VERSION
from catan_engine.replay import REPLAY_VERSION, decode_replay, reconstruct
from catan_engine.state import RULES_VERSION, GameConfig
from catan_eval import arena, runner


def _games(directory):
    return [json.loads(line) for line in (directory / "games.jsonl").read_text(encoding="utf-8").splitlines()]


def test_fixed_simulations_reproduce_across_serial_and_process_pool(tmp_path):
    config = GameConfig(target_vp=2)
    serial, parallel = tmp_path / "serial", tmp_path / "parallel"
    summaries = [
        arena.run_arena(
            "random", "heuristic:it=1,d=1,b=2", suite="dev", pairs=2,
            workers=workers, config=config, max_turns=3, output_dir=directory,
        )
        for directory, workers in ((serial, 1), (parallel, 2))
    ]
    records = [_games(directory) for directory in (serial, parallel)]
    for summary in summaries:
        assert summary["report_version"] == arena.ARENA_REPORT_VERSION
        assert summary["suite_version"] == arena.SUITE_VERSION
        assert summary["seed_start"] == arena.SUITES["dev"][0]
        assert summary["scored_games"] == summary["finished_games"] == 4
        assert summary["paired"]["complete_pairs"] == 2
        assert summary["versions"]["rules"] == RULES_VERSION
        assert summary["versions"]["chance"] == CHANCE_VERSION
        assert summary["versions"]["replay"] == REPLAY_VERSION
        assert summary["versions"]["observation"] == OBSERVATION_VERSION
        assert not Path(summary["run_dir"]).is_absolute()
        assert Path(summary["run_dir"], "report.md").is_file()
        assert Path(summary["run_dir"], "config.json").is_file()

    assert summaries[0]["paired"] == summaries[1]["paired"]
    assert set(arena.SUITES["dev"]).isdisjoint(arena.SUITES["heldout"])
    assert [(game["seed"], game["a_seat"]) for game in records[0]] == [
        (seed, seat) for seed in arena.SUITES["dev"][:2] for seat in (0, 1)
    ]
    for left, right in zip(*records, strict=True):
        for game in (left, right):
            for decision in game["decisions"]:
                decision.pop("latency_s")
        assert left == right
        replays = [
            decode_replay(json.loads((directory / left["replay_path"]).read_text(encoding="utf-8")))
            for directory in (serial, parallel)
        ]
        states = [list(reconstruct(replay))[-1].to_dict() for replay in replays]
        assert states[0] == states[1]
    first, second = records[0][:2]
    assert first["starting_seat"] == second["starting_seat"]
    assert first["agents_by_seat"] == second["agents_by_seat"][::-1]
    initial_states = [
        json.loads((serial / game["replay_path"]).read_text(encoding="utf-8"))["header"]["initial_state"]
        for game in (first, second)
    ]
    assert initial_states[0] == initial_states[1]


def test_summary_scores_caps_as_draws_and_excludes_failed_pairs():
    def game(a_seat, winner=None, *, truncated=False, failure=None):
        return {
            "a_seat": a_seat,
            "starting_seat": 0,
            "winner": winner,
            "failure": failure,
            "truncated": truncated,
            "stop_reason": "error" if failure else "turn_cap" if truncated else "finished",
            "final_vp": (4, 2),
            "decisions": [],
        }

    summary = arena._summarize([
        (game(0, 0), game(1, 1)),
        (game(0, truncated=True), game(1, failure={"kind": "illegal_action", "seat": 1})),
    ])
    assert (summary["wins"], summary["draws"], summary["losses"]) == (2, 1, 1)
    assert summary["score"] == pytest.approx(0.625)
    assert summary["finished_games"] == 2 and summary["truncated_games"] == 1
    assert summary["errors"] == {"illegal_action": 1}
    assert summary["paired"]["complete_pairs"] == summary["paired"]["excluded_pairs"] == 1
    assert summary["errors_by_agent"] == {"a": {"illegal_action": 1}, "b": {}}
    assert summary["paired"]["score"] == 1
    assert summary["paired"]["score_ci95"] is None


def test_arena_failure_is_attributed_to_the_same_agent_in_both_seats(tmp_path, monkeypatch):
    real_factory = arena.create_agent

    class BrokenAgent:
        name = requested_spec = "broken"

        def describe(self):
            return {"name": "broken", "spec": "broken", "registry_version": 1, "config": {}, "model_digest": None}

        def choose_action(self, observation, actions, rng):
            raise RuntimeError("fault for attribution test")

    monkeypatch.setattr(arena, "create_agent", lambda spec: BrokenAgent() if spec == "broken" else real_factory(spec))
    output = tmp_path / "failed"
    summary = arena.run_arena("random", "broken", pairs=1, max_turns=3, output_dir=output)
    games = _games(output)
    assert [game["failure"]["seat"] for game in games] == [1, 0]
    assert [game["failure"]["agent"] for game in games] == ["b", "b"]
    assert summary["errors_by_agent"] == {"a": {}, "b": {"agent_crash": 2}}
    assert summary["score"] == 1 and summary["paired"]["score"] is None
    report = (output / "report.md").read_text(encoding="utf-8")
    assert "score not valid for gating: 2 failures" in report
    assert report.index("Paired A score") < report.index("Game-level A score")


def test_arena_continues_after_recorder_failure(tmp_path, monkeypatch):
    record = runner.ReplayRecorder.record
    failed = False

    def fail_once(self, state, *, telemetry):
        nonlocal failed
        if not failed:
            failed = True
            raise ValueError("invalid recording")
        record(self, state, telemetry=telemetry)

    monkeypatch.setattr(runner.ReplayRecorder, "record", fail_once)
    output = tmp_path / "recorder-failure"
    summary = arena.run_arena("random", "greedy", pairs=2, max_actions=1, output_dir=output)
    games = _games(output)
    assert len(games) == summary["games"] == 4
    assert games[0]["failure"] == {
        "kind": "recorder_error", "seat": games[0]["starting_seat"], "phase": "SETUP_SETTLEMENT",
        "message": "invalid recording", "ply": 1, "exception_type": "ValueError", "agent": None,
    }
    assert all(game["failure"] is None for game in games[1:])
    assert summary["errors"] == {"recorder_error": 1}
    assert summary["errors_by_agent"] == {"a": {}, "b": {}}
    assert summary["scored_games"] == summary["draws"] == 3
    assert summary["paired"]["complete_pairs"] == summary["paired"]["excluded_pairs"] == 1
    assert "Recorder failures (1)." in (output / "report.md").read_text(encoding="utf-8")


def test_balanced_dice_couple_the_variate_within_a_mirrored_pair(tmp_path):
    output = tmp_path / "balanced"
    arena.run_arena(
        "random", "greedy", pairs=1, config=GameConfig(balanced_dice=True, target_vp=50),
        max_turns=24, output_dir=output,
    )
    traces = []
    for game in _games(output):
        replay = decode_replay(json.loads((output / game["replay_path"]).read_text(encoding="utf-8")))
        traces.append([event.outcomes[0].total for event in replay.events if event.action.type == ActionType.ROLL_DICE])
    assert len(traces[0]) == 24 and traces[0] == traces[1]

    # The common variate is conditioned on the roller's seven history. It
    # can map to a different outcome under the balanced law in another game.
    normal = RollContext(0, True, ())
    nudged = RollContext(0, True, (0, 0))
    assert any(SeededChance(seed).roll(0, normal) != SeededChance(seed).roll(0, nudged) for seed in range(50))


def test_arena_cli_writes_reports(tmp_path, capsys):
    output = tmp_path / "cli"
    assert arena.main([
        "--agent-a", "random", "--agent-b", "greedy", "--suite", "heldout",
        "--seed-start", "20039", "--pairs", "2", "--max-actions", "1", "--output-dir", str(output),
    ]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["seed_start"] == 20039
    assert summary["seeds"] == [20039, 20040]
    assert [(game["seed"], game["a_seat"]) for game in _games(output)] == [
        (20039, 0), (20039, 1), (20040, 0), (20040, 1),
    ]
    assert summary["draws"] == summary["truncated_games"] == 4
    assert summary == json.loads((output / "summary.json").read_text(encoding="utf-8"))
    config = json.loads((output / "config.json").read_text(encoding="utf-8"))
    assert config["seed_start"] == summary["seed_start"] and config["seeds"] == summary["seeds"]
    assert "Seeds 20039 through 20040 (inclusive)" in (output / "report.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("seed_start,pairs,message", [
    (10000, 1, "seed_start must be a seed in suite 'heldout'"),
    (20500, 1, "seed_start must be a seed in suite 'heldout'"),
    (20499, 2, "pairs must be between 1 and 1"),
])
def test_arena_rejects_seed_ranges_outside_the_suite(tmp_path, seed_start, pairs, message):
    output = tmp_path / "out-of-range"
    with pytest.raises(ValueError, match=message):
        arena.run_arena("random", "greedy", suite="heldout", seed_start=seed_start, pairs=pairs, output_dir=output)
    assert not output.exists()
