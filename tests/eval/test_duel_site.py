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
