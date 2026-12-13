"""Longest Road recomputation leaves no cyclic garbage (search T2.9b).

Search recomputes road lengths thousands of times per decision. A self-recursive
closure is a reference cycle, so each call used to leave its graph for the cyclic
collector, and those collections landed inside timed decisions as long pauses.
"""

from __future__ import annotations

import gc

from catan_engine.scoring import _recompute_longest_road
from catan_engine.state import initialize_game


def test_recompute_longest_road_creates_no_reference_cycles() -> None:
    state = initialize_game(seed=7)
    state.players[0].roads = {26, 20, 11, 9, 10, 18, 27}  # a ring with a spur
    assert _recompute_longest_road(state.board, state, 0) == 7
    gc.collect()
    enabled = gc.isenabled()
    gc.disable()
    try:
        for _ in range(50):
            _recompute_longest_road(state.board, state, 0)
        assert gc.collect() == 0
    finally:
        if enabled:
            gc.enable()
