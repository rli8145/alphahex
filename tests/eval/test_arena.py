import json
import stat
from pathlib import Path

import pytest

from catan_engine import replay as engine_replay
from catan_engine.actions import ActionType
from catan_engine.chance import CHANCE_VERSION, RollContext, SeededChance
from catan_engine.observation import OBSERVATION_VERSION
from catan_engine.replay import REPLAY_VERSION, decode_replay, reconstruct
from catan_engine.state import RULES_VERSION, GameConfig
from catan_eval import arena, pilot, runner


def _games(directory):
    return [json.loads(line) for line in (directory / "games.jsonl").read_text(encoding="utf-8").splitlines()]


def test_fixed_simulations_reproduce_across_serial_and_process_pool(tmp_path):
    config = GameConfig(target_vp=2)
    serial, parallel = tmp_path / "serial", tmp_path / "parallel"
    summaries = [
        arena.run_arena(
            "random", "heuristic:it=1,d=1,b=2", suite="dev", pairs=2, seed_start=10007,
            workers=workers, config=config, max_turns=3, output_dir=directory,
        )
        for directory, workers in ((serial, 1), (parallel, 2))
    ]
    records = [_games(directory) for directory in (serial, parallel)]
    for summary in summaries:
        assert summary["report_version"] == arena.ARENA_REPORT_VERSION
        assert summary["suite_version"] == arena.SUITE_VERSION
        assert summary["seed_start"] == 10007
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
    assert [(game["seed"], game["a_seat"]) for game in records[0]] == [
        (seed, seat) for seed in (10007, 10008) for seat in (0, 1)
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


@pytest.mark.parametrize("recorder_method", [None, "__init__", "finish"])
def test_arena_failure_is_attributed_to_the_same_agent_in_both_seats(tmp_path, monkeypatch, recorder_method):
    real_factory = arena._trusted_create_agent

    class BrokenAgent:
        name = requested_spec = "broken"

        def describe(self):
            return {"name": "broken", "spec": "broken", "registry_version": 1, "config": {}, "model_digest": None}

        def reset(self, seat):
            if recorder_method == "__init__":
                raise RuntimeError("fault for attribution test")

        def choose_action(self, observation, actions, rng):
            raise RuntimeError("fault for attribution test")

    if recorder_method is not None:
        original = getattr(runner.ReplayRecorder, recorder_method)
        failed = False

        def fail_once(self, *args, **kwargs):
            nonlocal failed
            if not failed:
                failed = True
                raise OSError("recorder unavailable")
            return original(self, *args, **kwargs)

        monkeypatch.setattr(runner.ReplayRecorder, recorder_method, fail_once)

    monkeypatch.setattr(arena, "_trusted_create_agent", lambda spec: BrokenAgent() if spec == "broken" else real_factory(spec))
    output = tmp_path / "failed"
    summary = arena.run_arena("random", "broken", pairs=1, max_turns=3, output_dir=output)
    games = _games(output)
    assert [game["failure"]["seat"] for game in games] == [1, 0]
    assert [game["failure"]["agent"] for game in games] == ["b", "b"]
    assert summary["errors_by_agent"] == {"a": {}, "b": {"agent_crash": 2}}
    assert summary["score"] == 1 and summary["paired"]["score"] is None
    report = (output / "report.md").read_text(encoding="utf-8")
    assert summary["games_with_errors"] == 2
    assert games[1]["recorder_failure"] is None
    if recorder_method is None:
        assert games[0]["recorder_failure"] is None
        assert summary["errors"] == {"agent_crash": 2}
        assert "2 failure entries in 2 games" in report
    else:
        assert games[0]["replay_path"] is None and not games[0]["replay_complete"]
        secondary = games[0]["recorder_failure"]
        assert secondary["kind"] == "recorder_error" and secondary["agent"] is None
        assert secondary["exception_type"] == "OSError" and secondary["message"] == "recorder unavailable"
        assert secondary["ply"] == (0 if recorder_method == "__init__" else len(games[0]["decisions"]) - 1)
        assert summary["errors"] == {"agent_crash": 2, "recorder_error": 1}
        assert "3 failure entries in 2 games" in report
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
    assert summary["seed_start"] == arena.SUITES["dev"][0]
    assert len(games) == summary["games"] == 4
    assert games[0]["failure"] == {
        "kind": "recorder_error", "seat": games[0]["starting_seat"], "phase": "SETUP_SETTLEMENT",
        "message": "invalid recording", "ply": 1, "exception_type": "ValueError", "agent": None,
    }
    assert all(game["failure"] is None for game in games[1:])
    assert games[0]["replay_path"] is not None and not games[0]["replay_complete"]
    assert summary["errors"] == {"recorder_error": 1}
    assert summary["errors_by_agent"] == {"a": {}, "b": {}}
    assert summary["scored_games"] == summary["draws"] == 3
    assert summary["paired"]["complete_pairs"] == summary["paired"]["excluded_pairs"] == 1
    assert "Recorder failures (1)." in (output / "report.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("method", ["record", "finish"])
def test_arena_scores_a_winner_after_a_recorder_error(tmp_path, monkeypatch, method):
    original = getattr(runner.ReplayRecorder, method)
    failed = False

    def fail_once(self, *args, **kwargs):
        nonlocal failed
        if not failed:
            failed = True
            raise OSError("recorder fault")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(runner.ReplayRecorder, method, fail_once)
    output = tmp_path / "winner-with-recorder-error"
    summary = arena.run_arena("random", "greedy", pairs=1, config=GameConfig(target_vp=1), output_dir=output)
    failed_game, other_game = _games(output)

    assert failed_game["winner"] == failed_game["starting_seat"]
    assert failed_game["final_vp"][failed_game["winner"]] == 1
    assert failed_game["stop_reason"] == "finished"
    assert failed_game["failure"]["kind"] == "recorder_error"
    assert failed_game["failure"]["agent"] is None
    assert not failed_game["replay_complete"] and other_game["replay_complete"]
    if method == "record":
        replay = decode_replay(json.loads((output / failed_game["replay_path"]).read_text(encoding="utf-8")))
        assert replay.result.stop_reason.value == "error"
        assert replay.result.winner is None and not replay.events
    else:
        assert failed_game["replay_path"] is None
        assert failed_game["versions"] == other_game["versions"]
    assert summary["errors"] == {"recorder_error": 1}
    assert summary["scored_games"] == summary["finished_games"] == 2
    assert summary["paired"]["complete_pairs"] == 1 and summary["paired"]["score"] == 0.5
    assert "score not valid for gating" in (output / "report.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("bad_info,message", [
    ({"value": float("nan")}, "Out of range float"),
    ({"visits": {3: 1}}, "must use string keys"),
])
def test_arena_omits_invalid_telemetry_and_still_scores_games(tmp_path, monkeypatch, bad_info, message):
    real_factory = arena._trusted_create_agent

    def create_agent(spec):
        agent = real_factory(spec)
        if spec == "random":
            agent.last_decision_info = lambda: bad_info
        return agent

    monkeypatch.setattr(arena, "_trusted_create_agent", create_agent)
    output = tmp_path / "bad-telemetry"
    summary = arena.run_arena("random", "greedy", pairs=1, config=GameConfig(target_vp=1), output_dir=output)
    games = _games(output)

    assert summary["errors"] == {}
    assert summary["telemetry_errors_by_agent"] == {"a": 1, "b": 0}
    assert summary["scored_games"] == summary["finished_games"] == 2
    assert summary["paired"]["score"] == 0.5
    for game in games:
        assert game["failure"] is None and game["replay_complete"]
        error = game["decisions"][0]["telemetry_error"]
        if game["winner"] == game["a_seat"]:
            assert message in error
            replay = decode_replay(json.loads((output / game["replay_path"]).read_text(encoding="utf-8")))
            assert replay.events[0].telemetry["agent"] is None
        else:
            assert error is None
    report = (output / "report.md").read_text(encoding="utf-8")
    assert "Agent A decisions with omitted telemetry (1)." in report
    assert "not valid for gating" not in report


def test_arena_reports_save_failure_and_keeps_every_game(tmp_path, monkeypatch, capsys):
    save_replay = arena.save_replay
    attempts = 0

    def fail_fourth_save(replay, path):
        nonlocal attempts
        attempts += 1
        if attempts == 4:
            raise OSError("replay destination unavailable")
        return save_replay(replay, path)

    monkeypatch.setattr(arena, "save_replay", fail_fourth_save)
    output = tmp_path / "save-error"
    assert arena.main([
        "--agent-a", "random", "--agent-b", "greedy", "--pairs", "3",
        "--target-vp", "1", "--output-dir", str(output),
    ]) == 1
    summary = json.loads(capsys.readouterr().out)
    games = _games(output)

    assert len(games) == attempts == summary["scored_games"] == summary["finished_games"] == 6
    assert games[3]["winner"] == games[3]["starting_seat"]
    assert games[3]["replay_path"] is None and not games[3]["replay_complete"]
    assert games[3]["replay_save_error"] == {"exception_type": "OSError", "message": "replay destination unavailable"}
    assert games[3]["failure"] is None and all(game["replay_path"] for game in games[:3] + games[4:])
    assert summary["errors"] == {"replay_save_error": 1}
    assert summary["paired"]["complete_pairs"] == 3 and summary["paired"]["score"] == 0.5
    assert (output / "summary.json").is_file() and (output / "config.json").is_file()
    report = (output / "report.md").read_text(encoding="utf-8")
    assert "Replay save failures (1)." in report and "score not valid for gating" in report


def test_replay_atomic_write_preserves_existing_file_on_replace_error(tmp_path, monkeypatch):
    target = tmp_path / "replay.json"
    engine_replay.save_replay({"seed": 0}, str(target))

    def fail_replace(source, destination):
        assert Path(source).parent == destination.parent
        assert json.loads(Path(source).read_text(encoding="utf-8")) == {"seed": 1}
        raise OSError("replace failed")

    monkeypatch.setattr(engine_replay.os, "replace", fail_replace)
    with pytest.raises(OSError, match="replace failed"):
        engine_replay.save_replay({"seed": 1}, str(target))
    assert json.loads(target.read_text(encoding="utf-8")) == {"seed": 0}
    assert list(tmp_path.iterdir()) == [target]


def test_replay_atomic_write_uses_normal_file_permissions(tmp_path):
    reference = tmp_path / "reference.json"
    reference.write_text("{}", encoding="utf-8")
    replay = tmp_path / "replay.json"
    engine_replay.save_replay({"seed": 0}, str(replay))
    assert stat.S_IMODE(replay.stat().st_mode) == stat.S_IMODE(reference.stat().st_mode)


def test_arena_cli_reports_run_level_io_error_without_traceback(monkeypatch, capsys):
    def fail_run(*args, **kwargs):
        raise OSError("arena destination unavailable")

    monkeypatch.setattr(arena, "run_arena", fail_run)
    with pytest.raises(SystemExit) as exc:
        arena.main(["--agent-a", "random", "--agent-b", "greedy"])
    assert exc.value.code == 2
    error = capsys.readouterr().err
    assert "arena destination unavailable" in error and "Traceback" not in error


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
    assert config["deadline_s"] is None and summary["deadline_s"] is None
    assert "Seeds 20039 through 20040 (inclusive)" in (output / "report.md").read_text(encoding="utf-8")


def test_arena_cli_forwards_and_records_equal_deadline(tmp_path):
    output = tmp_path / "timed"
    assert arena.main([
        "--agent-a", "random", "--agent-b", "greedy", "--pairs", "1", "--max-actions", "2",
        "--deadline-s", "0", "--output-dir", str(output),
    ]) == 0
    for filename in ("config.json", "summary.json"):
        assert json.loads((output / filename).read_text(encoding="utf-8"))["deadline_s"] == 0
    games = _games(output)
    assert len(games) == 2
    assert {game["a_seat"] for game in games} == {0, 1}
    assert all(len(game["decisions"]) == 2 for game in games)
    assert all(decision["deadline_fallback"] for game in games for decision in game["decisions"])
    assert "0 s per move for each agent" in (output / "report.md").read_text(encoding="utf-8")
    matchup, = pilot.build_summary([output])["pass1"]["matchups"]
    assert matchup["deadline_s"] == 0


@pytest.mark.parametrize("deadline_s", [float("nan"), float("inf"), -0.1])
def test_arena_rejects_invalid_deadline_before_creating_output(tmp_path, deadline_s):
    output = tmp_path / "invalid"
    with pytest.raises(ValueError, match="deadline_s must be finite and nonnegative"):
        arena.run_arena("random", "greedy", deadline_s=deadline_s, output_dir=output)
    assert not output.exists()


def test_arena_suites_are_pairwise_disjoint_and_clear_of_pilot_training_seeds():
    assert arena.SUITES["heldout2"] == tuple(range(20_500, 25_000))
    suites = list(arena.SUITES.values())
    for index, seeds in enumerate(suites):
        for other in suites[index + 1:]:
            assert set(seeds).isdisjoint(other)
    # ML pilots train from these blocks (value 30000+, policy train 40000+ and validation 41000+).
    assert all(seed < 30_000 for seeds in suites for seed in seeds)
    # Reserve the entire T4.6 train, validation and offline test block.
    assert all(set(seeds).isdisjoint(range(50_000, 70_000)) for seeds in suites)


def test_scale_training_block_excluded_from_every_suite():
    assert arena.ML_SCALE_SEEDS_VERSION == 2
    assert arena.ML_SCALE_SEEDS == range(1_000_000, 3_000_000)
    assert all(seed not in arena.ML_SCALE_SEEDS for suite in arena.SUITES.values() for seed in suite)


def test_dev2_cli_writes_paired_games_and_versioned_summary(tmp_path):
    output = tmp_path / "dev2"
    assert arena.SUITES["dev"] == tuple(range(10_000, 10_500))
    assert arena.SUITES["heldout"] == tuple(range(20_000, 20_500))
    assert arena.SUITES["dev2"] == tuple(range(25_000, 30_000))
    assert arena.main([
        "--agent-a", "random", "--agent-b", "greedy", "--suite", "dev2",
        "--pairs", "2", "--max-actions", "1", "--output-dir", str(output),
    ]) == 0

    for filename in ("summary.json", "config.json"):
        metadata = json.loads((output / filename).read_text(encoding="utf-8"))
        assert (metadata["suite"], metadata["suite_version"]) == ("dev2", 4)
        assert metadata["seeds"] == [25_000, 25_001]
    assert [(game["seed"], game["a_seat"]) for game in _games(output)] == [
        (25_000, 0), (25_000, 1), (25_001, 0), (25_001, 1),
    ]
    matchup, = pilot.build_summary([output])["pass1"]["matchups"]
    assert (matchup["suite"], matchup["suite_version"]) == ("dev2", 4)


def test_unknown_suite_is_rejected_in_api_and_cli(capsys):
    with pytest.raises(ValueError, match="unknown suite 'other'; choose one of: dev, dev2, heldout, heldout2"):
        arena.run_arena("random", "greedy", suite="other")
    with pytest.raises(SystemExit) as error:
        arena.main(["--agent-a", "random", "--agent-b", "greedy", "--suite", "other"])
    assert error.value.code == 2
    assert "invalid choice" in capsys.readouterr().err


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


def test_arena_can_play_the_last_seed_of_a_suite(tmp_path):
    output = tmp_path / "last-seed"
    summary = arena.run_arena(
        "random", "greedy", suite="heldout", seed_start=20499, pairs=1, max_actions=1, output_dir=output,
    )
    assert summary["seeds"] == [20499]
    assert [(game["seed"], game["a_seat"]) for game in _games(output)] == [(20499, 0), (20499, 1)]
