"""Site views become exact fast-engine positions: replayed over a recorded VINCO-site game."""

import gzip
import json
import random
from pathlib import Path

import numpy as np
import pytest

from catan_eval import duel_site, vinco
from catan_ml import duel

try:
    duel.library()
except (RuntimeError, OSError) as exc:
    pytest.skip(f"native engine unavailable: {exc}", allow_module_level=True)

TRACE = Path(__file__).with_name("fixtures") / "vinco_probe_trace.json.gz"


def test_recorded_site_game_has_identical_legal_moves_points_and_roads():
    frames = json.loads(gzip.decompress(TRACE.read_bytes()))
    topo = vinco.Topology.from_board(frames[0]["view"]["board"])
    tracker, history, rng = vinco.Tracker(human=frames[0]["view"]["human"]), duel_site.History(), random.Random(0)
    seen = 0
    for frame in frames:
        view, events = frame["view"], frame["events"] + frame["view"]["log"]
        history.absorb({e["revision"]: e for e in events if "revision" in e}.values())
        tracker.absorb(view, events)
        if frame["status"] != "active" or not vinco.our_turn(view):
            continue
        games = duel_site.position(view, tracker, topo, history, rng)
        assert duel_site.legal_difference(games, view, topo) == {}, view["revision"]
        for s in (0, 1):
            assert duel.info(games)[0][4 + s] == view["players"][s]["public_vp"]
            assert games[0]["road_len"][s] == view["players"][s]["road_length"]
        seen += 1
    assert seen > 80


def test_every_engine_move_maps_to_the_site_and_back():
    frames = json.loads(gzip.decompress(TRACE.read_bytes()))
    topo = vinco.Topology.from_board(frames[0]["view"]["board"])
    moves = [duel_site.site_move(a, topo) for a in range(duel.DISCARD)]
    assert len({(k, tuple(v)) for k, v in moves}) == duel.DISCARD
    assert np.array_equal(sorted(duel_site.TO_ENGINE), range(5))


def test_cards_of_one_discard_share_the_time_limit(tmp_path):
    torch = pytest.importorskip("torch")
    from catan_ml import duel_net, duel_search

    torch.manual_seed(0)
    duel_net.save(tmp_path / "net.pt", duel_net.DuelNet(16, 1), provenance="test")
    config = duel_search.SearchConfig(futures=1, rounds=1, turns=1, candidates=2, seconds=12)
    player, limits = duel_site.NetPlayer(tmp_path / "net.pt", search=config, judge=tmp_path / "net.pt"), []
    choose = player.searcher.choose
    player.searcher.choose = lambda *a: limits.append(player.searcher.config.seconds) or choose(*a)
    games = duel.new_games([0])
    for parts in (6, 1, 9):      # nine cards would not fit in 12 seconds, so the network picks them
        player.decide(games, parts)
    assert limits == [2, 12] and player.describe()["search"]["seconds"] == 12
    assert player.describe()["search"]["judge"].endswith("net.pt") and "player" not in player.describe()["search"]


def test_an_interrupted_match_continues_and_replays_the_broken_game(tmp_path, monkeypatch):
    from catan_eval import openbots

    played, fail = [], [True]

    class Site:
        def __init__(self, bot, device):
            pass

        def seat(self, seed, human):
            self.at = seed, human

        def close(self):
            pass

    class Player:
        def __init__(self, *a):
            pass

        def release(self):
            pass

    def play(site, player, record, seed):
        played.append(site.at)
        record.write_text('{"kind": "start"}\n')
        if site.at == (5, 1) and fail.pop():
            raise RuntimeError("out of memory")
        row = dict(kind="result", winner=0, players=[dict(vp=15), dict(vp=7)], stats={})
        record.write_text(json.dumps(row) + "\n")
        return row

    monkeypatch.setattr(openbots, "LocalSite", Site)
    monkeypatch.setattr(duel_site, "NetPlayer", Player)
    monkeypatch.setattr(duel_site, "play", play)
    run = ["--net", "n", "--bot", "b", "--pairs", "2", "--seed-start", "5", "--out", str(tmp_path / "m")]
    with pytest.raises(RuntimeError):
        duel_site.main(run)
    fail.append(False)
    duel_site.main(run)
    assert played == [(5, 0), (5, 1), (5, 1), (6, 0), (6, 1)]
    assert (tmp_path / "m" / "5-s1.broken0").exists()
    with pytest.raises(SystemExit, match="other settings"):
        duel_site.main([*run, "--futures", "9"])
