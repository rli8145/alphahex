"""T0.6: MAIN-phase candidates keep guaranteed wins, END_TURN, and per-type coverage."""

from __future__ import annotations

import random
import sys
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from search_fixtures import (  # noqa: E402
    trade_heavy_state,
    trade_only_state,
    winning_road_state,
    year_of_plenty_heavy_state,
)

from catan_bots.mcts_bot import (  # noqa: E402
    DEFAULT_WEIGHTS,
    MCTSBot,
    _candidate_actions,
    _effective_budget,
    _immediate_winning_actions,
    _per_type_cap,
)
from catan_engine.actions import ActionType  # noqa: E402
from catan_engine.rules import apply_action, get_legal_actions  # noqa: E402


def _bot() -> MCTSBot:
    return MCTSBot(use_value_network=False, weights=DEFAULT_WEIGHTS)


def _candidates(state, branch_limit: int | None = None):
    legal = get_legal_actions(state)
    if branch_limit is None:
        branch_limit = _effective_budget(
            state, state.current_player, legal, iterations=4, rollout_depth=6, branch_limit=6
        ).branch_limit
    return legal, _candidate_actions(state, state.current_player, legal, branch_limit, DEFAULT_WEIGHTS, None, random.Random(0))


def test_winning_road_fixture_is_a_real_win() -> None:
    state, edge_id = winning_road_state()
    legal = get_legal_actions(state)
    road = next(a for a in legal if a.action_type == ActionType.BUILD_ROAD and a.payload["edge_id"] == edge_id)
    assert apply_action(state, road).winner == 0
    # The trap: Year of Plenty variants outnumber everything else.
    assert sum(a.action_type == ActionType.PLAY_YEAR_OF_PLENTY for a in legal) > 11


def test_winning_actions_detected_and_kept_as_candidates() -> None:
    state, edge_id = winning_road_state()
    legal = get_legal_actions(state)
    wins = _immediate_winning_actions(state, legal)
    assert edge_id in {a.payload.get("edge_id") for a in wins}
    assert all(apply_action(state, a).winner == 0 for a in wins)
    _legal, candidates = _candidates(state)
    assert candidates and all(a in wins for a in candidates)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_bot_plays_the_winning_road(seed: int) -> None:
    state, _edge_id = winning_road_state()
    legal = get_legal_actions(state)
    action = _bot().choose_action({"player_id": 0, "_state": state}, legal, random.Random(seed))
    assert action.action_type == ActionType.BUILD_ROAD
    assert apply_action(state, action).winner == 0


def test_no_false_wins_without_enough_vp() -> None:
    state = year_of_plenty_heavy_state()
    assert _immediate_winning_actions(state, get_legal_actions(state)) == []


def test_random_actions_never_count_as_guaranteed_wins() -> None:
    state, _edge_id = winning_road_state()
    legal = [a for a in get_legal_actions(state) if a.action_type == ActionType.END_TURN]
    assert _immediate_winning_actions(state, legal) == []


@pytest.mark.parametrize("branch_limit", [2, 4, 6])
def test_trade_only_state_keeps_end_turn(branch_limit: int) -> None:
    state = trade_only_state()
    legal, candidates = _candidates(state, branch_limit)
    assert {a.action_type for a in legal} == {ActionType.MARITIME_TRADE, ActionType.END_TURN}
    assert len(legal) > branch_limit
    assert len(candidates) == branch_limit
    assert any(a.action_type == ActionType.END_TURN for a in candidates)


def test_trade_heavy_state_keeps_end_turn_and_every_type() -> None:
    state = trade_heavy_state()
    legal, candidates = _candidates(state)
    assert any(a.action_type == ActionType.END_TURN for a in candidates)
    legal_types = {a.action_type for a in legal}
    assert len(legal_types) <= len(candidates)
    assert {a.action_type for a in candidates} == legal_types


@pytest.mark.parametrize("branch_limit", [3, 6, 11])
def test_one_type_cannot_fill_the_cap(branch_limit: int) -> None:
    state = year_of_plenty_heavy_state()
    legal, candidates = _candidates(state, branch_limit)
    assert len(candidates) == min(branch_limit, len(legal))
    counts = Counter(a.action_type for a in candidates)
    assert counts[ActionType.END_TURN] == 1
    assert counts[ActionType.BUILD_ROAD] >= 1
    # While another type still has unselected actions, no type exceeds the per-type cap.
    leftover_types = {a.action_type for a in legal if a not in candidates}
    for action_type, count in counts.items():
        if leftover_types - {action_type}:
            assert count <= _per_type_cap(branch_limit), (action_type, count)


def test_candidates_are_unique_and_legal() -> None:
    for state in (trade_heavy_state(), trade_only_state(), year_of_plenty_heavy_state()):
        legal, candidates = _candidates(state)
        keys = [repr(a) for a in candidates]
        assert len(keys) == len(set(keys))
        assert all(a in legal for a in candidates)
