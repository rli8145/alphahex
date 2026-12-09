"""T2.7 (bot side): performance changes that must not change any value."""

from __future__ import annotations

from search_fixtures import trade_heavy_state

import catan_bots.mcts_bot as mcts_bot
from catan_engine.rules import can_place_settlement
from catan_engine.state import initialize_game


def test_node_pips_cache_matches_direct_computation_on_every_board() -> None:
    for seed in range(12):  # more boards than the cache keeps
        state = initialize_game(seed=seed)
        for node_id in state.board.nodes:
            assert mcts_bot._node_pips_by_resource(state, node_id) == mcts_bot._compute_node_pips(state, node_id)
        moved = state.clone()  # the robber is not part of node pips
        moved.board.robber_hex_id = next(h for h in moved.board.hexes if h != state.board.robber_hex_id)
        node = next(iter(state.board.nodes))
        assert mcts_bot._node_pips_by_resource(moved, node) == mcts_bot._compute_node_pips(state, node)
    assert len(mcts_bot._PIPS_CACHE) <= mcts_bot._PIPS_CACHE_BOARDS


def test_settlement_spots_equal_a_full_board_scan() -> None:
    for state in (trade_heavy_state(), initialize_game(seed=3)):
        for player_id in (0, 1):
            full = [n for n in state.board.nodes if can_place_settlement(state, n, setup=False, player_id=player_id)]
            assert mcts_bot._settlement_spots(state, player_id) == full


def test_node_pips_cache_stays_bounded_under_concurrent_misses() -> None:
    import sys
    import threading

    boards = [initialize_game(seed=100 + seed) for seed in range(40)]
    node = next(iter(boards[0].board.nodes))
    barrier = threading.Barrier(8)
    errors: list[BaseException] = []
    previous = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)  # interleave threads as finely as possible

    def worker(offset: int) -> None:
        try:
            barrier.wait()
            for round_ in range(20):
                for index in range(offset, len(boards), 8):
                    state = boards[(index + round_) % len(boards)]
                    assert mcts_bot._node_pips_by_resource(state, node) == mcts_bot._compute_node_pips(state, node)
                    assert len(mcts_bot._PIPS_CACHE) <= mcts_bot._PIPS_CACHE_BOARDS
        except BaseException as exc:  # noqa: BLE001 - reported below
            errors.append(exc)

    try:
        threads = [threading.Thread(target=worker, args=(offset,)) for offset in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    finally:
        sys.setswitchinterval(previous)
    assert not errors, errors[0]
    assert len(mcts_bot._PIPS_CACHE) <= mcts_bot._PIPS_CACHE_BOARDS
