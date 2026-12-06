"""Proves the test harness can import the engine and build a game."""

from __future__ import annotations

from catan_engine import GameConfig, Phase, get_legal_actions, initialize_game


def test_engine_imports_and_initializes_a_game() -> None:
    state = initialize_game(GameConfig(starting_player=0), seed=0)

    assert state.phase == Phase.SETUP_SETTLEMENT
    assert state.current_player == 0
    assert len(state.players) == 2
    assert get_legal_actions(state), "a fresh game should offer setup settlement actions"
