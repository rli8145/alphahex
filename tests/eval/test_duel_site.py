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
    for parts in (6, 1):
        player.decide(games, parts)
    assert limits == [2, 12] and player.describe()["search"]["seconds"] == 12
    assert player.describe()["search"]["judge"].endswith("net.pt") and "player" not in player.describe()["search"]
