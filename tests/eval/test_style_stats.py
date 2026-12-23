import json
from types import SimpleNamespace

import pytest

from catan_engine.actions import Action, ActionType
from catan_engine.dev_cards import DevCard
from catan_engine.replay import ReplayEvent, decode_replay, encode_replay
from catan_engine.state import GameConfig, initialize_game
from catan_eval import style_stats
from catan_eval.runner import play_game


@pytest.fixture(scope="module")
def archive():
    game = play_game(("random", "random"), seed=12, config=GameConfig(target_vp=2), record_replay=True)
    return encode_replay(game.replay)


def _group(report, agent="all", seat="all"):
    return next(g for g in report["groups"] if (g["agent"], g["seat"]) == (agent, seat))


def test_cli_real_archive_filter_seat_swaps_and_empty_subsets(tmp_path, archive, capsys):
    replays = tmp_path / "replays"
    replays.mkdir()
    a, b = {"spec": "test:a", "name": "test"}, {"spec": "test:b", "name": "test"}
    for seat, agents in enumerate(([a, b], [b, a])):
        data = {**archive, "header": {**archive["header"], "agents": agents}}
        (replays / f"{seat}.json").write_text(json.dumps(data))
    (tmp_path / "plan.json").write_text("{}")
    cap = play_game(("random", "random"), seed=1, max_actions=1, record_replay=True)
    (replays / "cap.json").write_text(json.dumps(encode_replay(cap.replay)))
    out = tmp_path / "report.json"
    style_stats.main([str(tmp_path), str(replays / "0.json"), "--agent-filter", "test:a", "--json", str(out)])
    assert "seat=all" in capsys.readouterr().out
    report = json.loads(out.read_text())
    assert report["report_version"] == style_stats.STYLE_STATS_VERSION
    assert report["excluded"] == {"non_archive_json": 1, "action_cap": 1}
    assert report["agents"] == {"agent1": a}
    assert _group(report)["seat_games"] == _group(report)["games"] == 2
    assert _group(report, "agent1", 0)["games"] == _group(report, "agent1", 1)["games"] == 1
    assert _group(report, "agent1")["wins"] == 1
    metrics = _group(report)["metrics"]
    assert metrics["neither"] == {"n": 1, "estimate": 1, "ci95": [1, 1]}
    for key in ("city_first", "first_settlement_turn", "both_expand_roll"):
        assert metrics[key] == {"n": 0, "estimate": None, "ci95": None}
    assert metrics["dev_played_relative"]["estimate"] is None
    with pytest.raises(ValueError, match="no matching"):
        style_stats.analyze([replays], "absent")


def test_identity_includes_digest_and_reconstruction_rejects_corruption(tmp_path, archive):
    path = tmp_path / "archive.json"
    agents = [{"spec": "same", "model_digest": digest} for digest in ("old", "new")]
    data = {**archive, "header": {**archive["header"], "agents": agents}}
    path.write_text(json.dumps(data))
    report = style_stats.analyze([path])
    assert list(report["agents"].values()) == agents
    assert _group(report)["games"] == 1
    assert _group(report)["seat_games"] == 2
    assert _group(report, "agent1")["wins"] + _group(report, "agent2")["wins"] == 1
    with pytest.raises(SystemExit, match="2"):
        style_stats.main([str(path), "--json", str(path)])
    assert json.loads(path.read_text()) == data
    data["result"] = {**data["result"], "final_state_digest": "0" * 64}
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="archive.json.*digest"):
        style_stats.analyze([path])


def test_cli_replaces_empty_or_non_json_output(tmp_path, archive):
    source = tmp_path / "source"
    source.mkdir()
    (source / "game.json").write_text(json.dumps(archive))
    for content in ("", "not json"):
        out = tmp_path / "report.json"
        out.write_text(content)
        style_stats.main([str(source), "--json", str(out)])
        assert json.loads(out.read_text())["report_version"] == style_stats.STYLE_STATS_VERSION
    # The output may live inside a scanned input directory.
    inside = source / "report.json"
    inside.write_text("")
    style_stats.main([str(source), "--json", str(inside)])
    report = json.loads(inside.read_text())
    assert _group(report)["games"] == 1 and report["excluded"].get("non_archive_json", 0) == 0
    style_stats.main([str(source), "--json", str(inside)])
    assert json.loads(inside.read_text()) == report


@pytest.mark.parametrize("city_first", [True, False])
def test_synthetic_events_and_terminal_ownership(monkeypatch, city_first):
    # Feed a short sequence of post-action snapshots without a long legal game.
    state = initialize_game()
    events, snapshots = [], [state.clone()]

    def action(seat, kind, rate=None):
        if kind == "ROLL_DICE":
            state.chance_counters.roll += 1
            # Keep the two clocks distinct so a turn/roll swap cannot pass.
            state.turn_number = 10 * state.chance_counters.roll
        move = Action(ActionType[kind], seat, {"give_count": rate} if rate else {})
        events.append(ReplayEvent(len(events) + 1, move, seat))
        snapshots.append(state.clone())

    action(0, "PLACE_SETTLEMENT")
    action(0, "ROLL_DICE")
    action(0, "BUILD_ROAD")
    action(0, "BUY_DEV_CARD")
    for rate in (2, 2, 3):
        action(0, "MARITIME_TRADE", rate)
    if city_first:
        action(0, "BUILD_CITY")
    action(1, "ROLL_DICE")
    action(1, "MARITIME_TRADE", 4)
    action(1, "BUILD_SETTLEMENT")
    state.longest_road_owner = 1
    action(0, "ROLL_DICE")
    action(0, "PLAY_ROAD_BUILDING")
    action(0, "BUILD_SETTLEMENT")
    state.winner = state.longest_road_owner = state.largest_army_owner = 0
    player = state.players[0]
    player.settlements, player.cities = {1}, {2, 3, 4, 5}
    player.dev_cards[DevCard.VICTORY_POINT] = player.new_dev_cards[DevCard.VICTORY_POINT] = 1
    action(0, "BUY_DEV_CARD")
    monkeypatch.setattr(style_stats, "reconstruct", lambda replay: iter(snapshots))
    a, b = style_stats._measure(SimpleNamespace(events=events))
    assert (a["dev_bought"], a["dev_played"]) == (2, 1)
    assert (a["trades_2"], a["trades_3"], b["trades_4"]) == (2, 1, 1)
    assert a["any_port"] and a["port_2"] and a["port_3"] and not b["any_port"]
    assert a["city_first"] is city_first and not b["city_first"]
    assert (a["first_settlement_turn"], a["first_settlement_roll"]) == (30, 3)
    assert (b["first_settlement_turn"], b["first_settlement_roll"]) == (20, 2)
    assert a["both_expand_roll"] == (None if city_first else 3)
    assert a["opponent_both_expand_roll"] == (None if city_first else 2)
    assert (a["game_turns"], a["game_rolls"]) == (b["game_turns"], b["game_rolls"]) == (30, 3)
    assert a["army"] and a["road"] and a["both"] and not a["army_only"] and not a["road_only"]
    assert b["road"] is None and b["vp_cards"] is None
    assert a["game_both"] and b["game_neither"] and not (b["game_army"] or b["game_road"])
    assert [a["vp_" + source] for source in ("settlements", "cities", "cards", "army", "road")] == [1, 8, 2, 2, 2]


def test_bootstrap_keeps_both_seats_together(archive):
    rows = style_stats._measure(decode_replay(archive))
    games = {0: rows, 1: rows[::-1]}
    rows[0]["dev_played"], rows[1]["dev_played"] = 0, 4
    assert style_stats._summary(games)["metrics"]["dev_played"] == {"n": 4, "estimate": 2, "ci95": [2, 2]}
    single = style_stats._summary({0: rows[:1], 1: rows[1:]})
    assert single["metrics"]["dev_played"]["ci95"] == [0, 4]
