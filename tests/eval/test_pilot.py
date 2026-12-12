import json
from pathlib import Path

import pytest

from catan_eval.arena import ARENA_REPORT_VERSION, _summarize
from catan_eval.pilot import (
    INDEPENDENT_PAIR_VARIANCE,
    LEGACY_ARENA_REPORT_VERSION,
    PILOT_SUMMARY_VERSION,
    build_summary,
    main,
    pairs_required,
    render_tables,
    sample_sizes,
)


def test_sample_sizes_match_normal_approximation():
    assert sample_sizes(INDEPENDENT_PAIR_VARIANCE) == {"0.55": 393, "0.60": 99, "0.65": 44}
    assert sample_sizes(0) is None
    assert sample_sizes(None) is None


@pytest.mark.parametrize("sigma,effect", [(0, 0.1), (-0.1, 0.1), (float("inf"), 0.1), (0.3, 0), (0.3, 0.6)])
def test_pairs_required_rejects_bad_inputs(sigma, effect):
    with pytest.raises(ValueError):
        pairs_required(sigma, effect)


def _game(seed, a_seat, winner=None, *, failure=None):
    stop_reason = "error" if failure else "finished" if winner is not None else "turn_cap"
    return {
        "seed": seed,
        "a_seat": a_seat,
        "starting_seat": 0,
        "winner": winner,
        "failure": failure,
        "truncated": stop_reason == "turn_cap",
        "stop_reason": stop_reason,
        "final_vp": [15, 10] if winner == 0 else [8, 15] if winner == 1 else [5, 3],
        "turn_count": 300,
        "decisions": [
            {"seat": 0, "phase": "MAIN", "latency_s": 0.1, "deadline_fallback": False},
            {"seat": 1, "phase": "MAIN", "latency_s": 0.3, "deadline_fallback": False},
        ],
    }


def _write_run(directory: Path, agents, pairs, *, suite="dev", report_version=ARENA_REPORT_VERSION):
    directory.mkdir()
    metadata = {
        "report_version": report_version,
        "run_dir": directory.name,
        "suite": suite,
        "suite_version": 2,
        "seeds": [pair[0]["seed"] for pair in pairs],
        "requested_specs": agents,
        "agents": [{"name": name, "spec": name} for name in agents],
        "versions": {"rules": 4},
        "config": {"target_vp": 15},
        "max_turns": 300,
        "max_actions": 60_000,
        "workers": 1,
    }
    (directory / "summary.json").write_text(json.dumps({**metadata, **_summarize(pairs)}), encoding="utf-8")
    (directory / "replays").mkdir()
    games = ""
    for pair in pairs:
        for game in pair:
            replay_path = game.get("replay_path", f"replays/{game['seed']}-a{game['a_seat']}.json")
            if replay_path is not None:
                action = game.get("trace", [directory.name, game["seed"], game["a_seat"]])
                replay = {"events": [{"action": action, "outcomes": []}], "result": {"final_state_digest": "x"}}
                (directory / replay_path).write_text(json.dumps(replay), encoding="utf-8")
            games += json.dumps({"report_version": report_version, **game, "replay_path": replay_path}) + "\n"
    (directory / "games.jsonl").write_text(games, encoding="utf-8")
    return directory


def test_summary_scores_caps_as_draws_and_excludes_failed_pairs(tmp_path):
    primary = _write_run(tmp_path / "primary", ["legacy", "greedy"], [
        (_game(1, 0, 0), _game(1, 1, 1)),
        (_game(2, 0), _game(2, 1, 0)),
        (_game(3, 0, failure={"seat": 0, "kind": "agent_crash"}), _game(3, 1, 0)),
    ])
    follow_up = _write_run(tmp_path / "follow_up", ["legacy", "greedy"], [
        (_game(4, 0, 0), _game(4, 1, 0)),
    ], suite="heldout", report_version=LEGACY_ARENA_REPORT_VERSION)

    report = build_summary([primary], [follow_up])
    row = report["pass1"]["matchups"][0]
    assert row["suite_version"] == 2
    assert row["pair_scores"] == {1: 1.0, 2: 0.25}
    assert row["score_a"] == 0.625
    assert row["pair_variance"] == 0.28125
    assert report["sizing"]["pooled_pair_variance"] == 0.28125
    assert report["sizing"]["pairs_at_pooled_variance"] == {"0.55": 883, "0.60": 221, "0.65": 99}

    legacy = report["pass1"]["agents"]["legacy"]
    greedy = report["pass1"]["agents"]["greedy"]
    assert legacy["cap_rate"] == 1 / 6
    assert legacy["first_seat_win_rate"] == 1
    assert legacy["finished_games_started"] == 1
    assert legacy["failures"] == {"agent_crash": 1}
    assert greedy["first_seat_win_rate"] == 2 / 3
    assert greedy["failures"] == {}
    assert greedy["latency_by_phase"]["MAIN"]["count"] == 6
    assert greedy["latency_by_phase"]["MAIN"]["p50_s"] == pytest.approx(0.2)
    assert report["pass2"]["matchups"][0]["suite"] == "heldout"
    assert report["pass2"]["agents"]["legacy"]["games"] == 2


def test_pilot_keeps_scored_results_and_skips_trace_comparison_when_replays_are_missing(tmp_path):
    recorder_failure = {
        **_game(1, 0, failure={"seat": 0, "kind": "recorder_error", "agent": None}),
        "replay_path": None,
    }
    save_failure = {
        **_game(2, 0, 0), "replay_path": None,
        "replay_save_error": {"exception_type": "OSError", "message": "missing replay"},
    }
    pairs = [(recorder_failure, _game(1, 1, 1)), (save_failure, _game(2, 1, 1))]
    primary = _write_run(tmp_path / "primary", ["legacy", "greedy"], pairs)
    other = _write_run(tmp_path / "other", ["heuristic", "greedy"], pairs)

    report = build_summary([primary, other])["pass1"]
    for matchup in report["matchups"]:
        assert matchup["pair_scores"] == {2: 1.0}
        assert matchup["errors"] == {"recorder_error": 1, "replay_save_error": 1}
        assert matchup["duplicate_of"] is None and not matchup["identical_seatings"]
    assert all(agent["failures"] == {} for agent in report["agents"].values())


def test_sizing_excludes_mirrored_matchup_with_one_missing_replay(tmp_path):
    reference = _write_run(tmp_path / "reference", ["heuristic", "greedy"], [
        (_game(1, 0, 0), _game(1, 1, 1)),
        (_game(2, 0, 0), _game(2, 1, 0)),
    ])
    mirror = _write_run(tmp_path / "mirror", ["legacy", "heuristic"], [
        ({**_game(1, 0, 0), "replay_path": None}, {**_game(1, 1, 0), "trace": [1]}),
        ({**_game(2, 0, 0), "trace": [2]}, {**_game(2, 1, 0), "trace": [2]}),
    ])

    report = build_summary([reference, mirror])
    matchup = report["pass1"]["matchups"][1]
    assert matchup["complete_pairs"] == 2 and matchup["pair_variance"] == 0.0
    assert not matchup["trace_comparison_available"] and matchup["pairs_required"] is None
    sizing = report["sizing"]
    assert sizing["excluded_matchups"] == [{
        "agents": ["legacy", "heuristic"], "reason": "trace comparison unavailable",
    }]
    assert sizing["pooled_matchups"] == [["heuristic", "greedy"]]
    assert sizing["pooled_pair_variance"] == 0.125
    assert sizing["pairs_at_pooled_variance"] == sample_sizes(0.125)


def test_sizing_excludes_random_and_pools_by_degrees_of_freedom(tmp_path):
    close = _write_run(tmp_path / "close", ["legacy", "greedy"], [
        (_game(1, 0, 0), _game(1, 1, 1)),
        (_game(2, 0, 1), _game(2, 1, 1)),
    ])
    flat = _write_run(tmp_path / "flat", ["greedy", "heuristic"], [
        (_game(seed, 0, 0), _game(seed, 1, 0)) for seed in (1, 2, 3)
    ])
    floor = _write_run(tmp_path / "floor", ["random", "legacy"], [
        (_game(1, 0, 0), _game(1, 1, 1)),
        (_game(2, 0, 1), _game(2, 1, 0)),
    ])

    sizing = build_summary([close, flat, floor])["sizing"]
    assert sizing["pooled_degrees_of_freedom"] == 3
    assert sizing["pooled_pair_variance"] == 0.125 / 3
    assert sizing["largest_pair_variance"] == 0.125


def test_sizing_skips_mirrored_and_repeated_games(tmp_path):
    def pairs(trace_of, winners):
        return [
            tuple({**_game(seed, a_seat, winner), "trace": trace_of(seed, a_seat)}
                  for a_seat, winner in enumerate(seats))
            for seed, seats in enumerate(winners, start=1)
        ]

    results = [(0, 1), (0, 0)]
    shared = lambda seed, a_seat: [seed, a_seat]
    original = _write_run(tmp_path / "original", ["heuristic", "greedy"], pairs(shared, results))
    repeat = _write_run(tmp_path / "repeat", ["legacy", "greedy"], pairs(shared, results))
    mirror = _write_run(tmp_path / "mirror", ["heuristic", "legacy"], pairs(lambda seed, _: [seed], [(0, 0)] * 2))

    report = build_summary([original, repeat, mirror])
    rows = report["pass1"]["matchups"]
    assert [row["duplicate_of"] for row in rows] == [None, ["heuristic", "greedy"], None]
    assert [row["identical_seatings"] for row in rows] == [False, False, True]
    assert report["sizing"]["pooled_matchups"] == [["heuristic", "greedy"]]
    assert report["sizing"]["pooled_degrees_of_freedom"] == 1
    assert [entry["reason"] for entry in report["sizing"]["excluded_matchups"]] == [
        "same games as an earlier matchup", "identical play in both seatings",
    ]


def test_cli_writes_summary_and_tables(tmp_path):
    run = _write_run(tmp_path / "run", ["heuristic:b=6,d=6,it=4", "greedy"], [
        (_game(1, 0, 0), _game(1, 1, 1)),
        (_game(2, 0, 1), _game(2, 1, 1)),
    ])
    output, tables = tmp_path / "out" / "summary.json", tmp_path / "out" / "tables.md"

    assert main([str(run), "--follow-up", str(run), "--output", str(output), "--tables", str(tables)]) == 0

    summary = json.loads(output.read_text(encoding="utf-8"))
    assert summary["pilot_summary_version"] == PILOT_SUMMARY_VERSION
    text = tables.read_text(encoding="utf-8")
    assert text == render_tables(summary)
    assert "| heuristic@4 vs greedy | 2/2 | 75.0% | n/a | 3-0-1 | 0 | 0 | 1/4 |" in text
    assert "| Pooled, 1 distinct matchups | 0.1250 | 0.3536 | 393 | 99 | 44 |" in text
    assert "| greedy | MAIN | 4 |" in text


def test_summary_rejects_duplicate_seating(tmp_path):
    run = _write_run(tmp_path / "duplicate", ["legacy", "greedy"], [
        (_game(1, 0, 0), _game(1, 0, 1)),
    ])

    with pytest.raises(ValueError, match="seat-swapped"):
        build_summary([run])


@pytest.mark.parametrize("suite_version", [1, 5, None])
def test_runs_with_unsupported_suite_versions_are_rejected(tmp_path, suite_version):
    from catan_eval.pilot import _load_run

    run = _write_run(tmp_path / "run", ["legacy", "greedy"], [(_game(1, 0, 0), _game(1, 1, 1))])
    path = run / "summary.json"
    summary = json.loads(path.read_text(encoding="utf-8"))
    if suite_version is None:
        del summary["suite_version"]
    else:
        summary["suite_version"] = suite_version
    path.write_text(json.dumps(summary), encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported arena suite version"):
        _load_run(run)


def test_pre_v4_runs_are_migrated_and_unknown_versions_rejected(tmp_path):
    from catan_eval.pilot import PRE_LATE_WIN_ARENA_REPORT_VERSION, _load_run

    old = _write_run(tmp_path / "v3", ["legacy", "greedy"], [(_game(1, 0, 0), _game(1, 1, 1))],
                     report_version=PRE_LATE_WIN_ARENA_REPORT_VERSION)
    _summary, games = _load_run(old)
    assert all(d["late_proven_win"] is False for game in games for d in game["decisions"])
    unknown = _write_run(tmp_path / "v1", ["legacy", "greedy"], [(_game(2, 0, 0), _game(2, 1, 1))], report_version=1)
    with pytest.raises(ValueError, match="unsupported arena report version"):
        _load_run(unknown)


def test_v4_runs_are_read_as_fixed_work_and_keep_late_win_flags(tmp_path):
    from catan_eval.pilot import PRE_DEADLINE_ARENA_REPORT_VERSION, _load_run

    first, second = _game(1, 0, 0), _game(1, 1, 1)
    first["decisions"][0]["late_proven_win"] = True
    run = _write_run(tmp_path / "v4", ["legacy", "greedy"], [(first, second)],
                     report_version=PRE_DEADLINE_ARENA_REPORT_VERSION)
    _, games = _load_run(run)
    assert games[0]["decisions"][0]["late_proven_win"] is True
    matchup, = build_summary([run])["pass1"]["matchups"]
    assert matchup["deadline_s"] is None


@pytest.mark.parametrize("version", [99, 3, None])
def test_game_records_with_unsupported_versions_are_rejected(tmp_path, version):
    import json as _json

    from catan_eval.pilot import _load_run

    run = _write_run(tmp_path / "v4", ["legacy", "greedy"], [(_game(1, 0, 0), _game(1, 1, 1))])
    path = run / "games.jsonl"
    rows = [_json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if version is None:
        del rows[0]["report_version"]  # A missing version is refused, not assumed.
    else:
        rows[0]["report_version"] = version
    path.write_text("".join(_json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    with pytest.raises(ValueError, match=f"game record version {version!r}"):
        _load_run(run)
