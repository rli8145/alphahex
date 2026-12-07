"""apply_legal_action rejects actions that were not generated for the position."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

import catan_engine
from catan_engine import rules
from catan_engine.actions import Action, ActionType, IllegalActionError, Phase
from catan_engine.state import GameConfig, initialize_game


def _new_game():
    return initialize_game(GameConfig(starting_player=0), seed=0)


def _apply_first(state):
    return rules.apply_action(state, rules.get_legal_actions(state)[0])


def _stale_settlement_in_setup_road():
    state = _new_game()
    settle = rules.get_legal_actions(state)[0]
    state = rules.apply_action(state, settle)
    assert state.phase == Phase.SETUP_ROAD
    return state, settle


def _settlement_on_opponent_node():
    state = _apply_first(_apply_first(_new_game()))
    assert (state.phase, state.current_player) == (Phase.SETUP_SETTLEMENT, 1)
    node_id, = state.players[0].settlements
    return state, Action(ActionType.PLACE_SETTLEMENT, 1, {"node_id": node_id})


def _wrong_seat_end_turn_in_setup():
    state = _new_game()
    return state, Action(ActionType.END_TURN, 1 - state.current_player)


def _road_on_opponent_edge():
    state = _new_game()
    state.phase = Phase.MAIN
    state.players[1].roads.add(0)
    return state, Action(ActionType.BUILD_ROAD, 0, {"edge_id": 0})


def _wrong_seat_in_phase():
    state = _new_game()
    settle = rules.get_legal_actions(state)[0]
    return state, Action(settle.type, 1 - settle.player_id, settle.payload)


def _wrong_phase_for_current_seat():
    state = _new_game()
    return state, Action(ActionType.END_TURN, state.current_player)


def _action_after_game_over():
    state = _new_game()
    state.phase = Phase.GAME_OVER
    state.winner = 0
    return state, Action(ActionType.END_TURN, state.current_player)


CHEAP_GUARD_CASES = [
    _stale_settlement_in_setup_road,
    _wrong_seat_end_turn_in_setup,
    _wrong_seat_in_phase,
    _wrong_phase_for_current_seat,
    _action_after_game_over,
]
# Right seat and right phase: only the full legality check can reject these.
FULL_CHECK_CASES = [_settlement_on_opponent_node, _road_on_opponent_edge]


def _assert_rejected(case, record_history):
    state, action = case()
    before = state.to_dict()
    with pytest.raises(IllegalActionError):
        rules.apply_legal_action(state, action, record_history=record_history)
    assert state.to_dict() == before


@pytest.mark.parametrize("record_history", [True, False])
@pytest.mark.parametrize("case", CHEAP_GUARD_CASES + FULL_CHECK_CASES)
def test_full_check_rejects_illegal_actions(case, record_history):
    assert rules.CHECK_FAST_PATH
    _assert_rejected(case, record_history)


@pytest.mark.parametrize("record_history", [True, False])
@pytest.mark.parametrize("case", CHEAP_GUARD_CASES)
def test_cheap_guard_rejects_without_the_full_check(case, record_history, monkeypatch):
    monkeypatch.setattr(rules, "CHECK_FAST_PATH", False)

    def forbidden(*args, **kwargs):
        pytest.fail("the cheap guard ran the full legality check")

    state, action = case()
    monkeypatch.setattr(rules, "get_legal_actions", forbidden)
    with pytest.raises(IllegalActionError):
        rules.apply_legal_action(state, action, record_history=record_history)


@pytest.mark.parametrize("value, expected", [(None, False), ("0", False), ("1", True)])
def test_environment_variable_enables_the_full_check(value, expected):
    env = dict(os.environ, PYTHONPATH=str(Path(catan_engine.__file__).parents[1]))
    env.pop("CATAN_ENGINE_CHECK_FAST", None)
    if value is not None:
        env["CATAN_ENGINE_CHECK_FAST"] = value
    code = "from catan_engine import rules; print(rules.CHECK_FAST_PATH)"
    output = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout
    assert output.strip() == str(expected)
