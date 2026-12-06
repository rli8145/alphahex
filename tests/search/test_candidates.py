"""T0.6: MAIN-phase candidates keep guaranteed wins, END_TURN, and per-type coverage."""

from __future__ import annotations

import random
from collections import Counter

import pytest
from search_fixtures import (
    discard_state,
    end_turn_best_state,
    hidden_vp_draw_state,
    knight_win_state,
    many_actions_state,
    road_building_one_road_win_state,
    road_building_two_road_win_state,
    trade_heavy_state,
    trade_only_state,
    two_road_near_win_state,
    winning_road_state,
    year_of_plenty_heavy_state,
)

import catan_bots.mcts_bot as mcts_bot
from catan_bots.mcts_bot import (
    DEFAULT_WEIGHTS,
    MCTSBot,
    _candidate_actions,
    _effective_budget,
    _immediate_winning_actions,
    _per_type_cap,
    _scored_main_candidates,
)
from catan_engine.actions import ActionType, action_key
from catan_engine.rules import apply_action, get_legal_actions


def _bot(**kwargs) -> MCTSBot:
    return MCTSBot(use_value_network=False, weights=DEFAULT_WEIGHTS, **kwargs)


def _choose(bot: MCTSBot, state, seed: int = 0):
    return bot.choose_action({"player_id": state.current_player, "_state": state}, get_legal_actions(state), random.Random(seed))


@pytest.fixture
def applied_actions(monkeypatch):
    """Records every successor the bot builds through ``apply_action``."""
    calls: list = []
    original = mcts_bot.apply_action

    def recording(state, action, rng=None):
        calls.append(action_key(action))
        return original(state, action, rng)

    monkeypatch.setattr(mcts_bot, "apply_action", recording)
    return calls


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


# --- Guaranteed wins: Road Building, knights, hidden VP draws ------------------------------


def test_one_road_road_building_win() -> None:
    state = road_building_one_road_win_state()
    wins = _immediate_winning_actions(state, get_legal_actions(state))
    assert any(len(a.payload["edge_ids"]) == 1 for a in wins)
    assert all(a.action_type == ActionType.PLAY_ROAD_BUILDING for a in wins)
    assert all(apply_action(state, a).winner == 0 for a in wins)
    action = _choose(_bot(), state)
    assert apply_action(state, action).winner == 0


def test_two_road_road_building_win() -> None:
    state = road_building_two_road_win_state()
    legal = get_legal_actions(state)
    wins = _immediate_winning_actions(state, legal)
    assert wins and all(len(a.payload["edge_ids"]) == 2 for a in wins)
    assert all(apply_action(state, a).winner == 0 for a in wins)
    # No single-road play wins here, and every non-detected action really doesn't win.
    assert all(apply_action(state, a).winner is None for a in legal if a not in wins)
    action = _choose(_bot(), state)
    assert apply_action(state, action).winner == 0


def test_knight_largest_army_win_across_steal_outcomes() -> None:
    state = knight_win_state()
    wins = _immediate_winning_actions(state, get_legal_actions(state))
    stealing = [a for a in wins if a.payload.get("target_player") is not None]
    assert stealing, "fixture must offer a knight that steals"
    for action in stealing:
        stolen = set()
        for seed in range(12):
            next_state = apply_action(state, action, random.Random(seed))
            assert next_state.winner == 0
            stolen.add(next_state.action_log[-1]["payload"].get("stolen_resource"))
        assert len(stolen) > 1, "steal outcome should vary while the win doesn't"
    action = _choose(_bot(), state)
    assert action.action_type == ActionType.PLAY_KNIGHT
    assert apply_action(state, action, random.Random(99)).winner == 0


def test_hidden_vp_draw_is_not_a_guaranteed_win() -> None:
    state = hidden_vp_draw_state()
    legal = get_legal_actions(state)
    buy = next(a for a in legal if a.action_type == ActionType.BUY_DEV_CARD)
    assert apply_action(state, buy).winner == 0  # it would win, but only because of the hidden deck
    assert _immediate_winning_actions(state, legal) == []
    candidates = _candidate_actions(state, 0, legal, 6, DEFAULT_WEIGHTS, None, random.Random(0))
    assert {a.action_type for a in candidates} == {ActionType.BUY_DEV_CARD, ActionType.END_TURN}


def test_wins_kept_up_to_cap_inside_the_tree() -> None:
    state = road_building_one_road_win_state()
    legal = get_legal_actions(state)
    for limit in (1, 3):
        scored = _scored_main_candidates(state, 0, legal, limit, DEFAULT_WEIGHTS, None, random.Random(0))
        assert len(scored) == limit
        assert all(apply_action(state, item.action).winner == 0 for item in scored)


# --- END_TURN competes at the root -----------------------------------------------------------


def test_root_evaluates_every_candidate_including_end_turn() -> None:
    state = trade_only_state()
    bot = _bot(iterations=1, branch_limit=6)
    action = _choose(bot, state)
    evaluations = bot.last_root_evaluations
    assert evaluations is not None and len(evaluations) == 6
    assert "END_TURN" in evaluations
    assert all(item["initial_value"] is not None for item in evaluations.values())
    # With one iteration the only rollout goes to the best-evaluated child, not list order.
    best = max(item["initial_value"] for item in evaluations.values())
    chosen = next(item for label, item in evaluations.items() if item["visits"] == 1)
    assert chosen["initial_value"] == best
    assert apply_action(state, action) is not None


@pytest.mark.parametrize("branch_limit", [1, 6])
def test_end_turn_wins_when_it_evaluates_best(branch_limit: int) -> None:
    state = end_turn_best_state()
    action = _choose(_bot(iterations=1, branch_limit=branch_limit), state)
    assert action.action_type == ActionType.END_TURN


def test_cap_of_one_picks_best_of_end_turn_and_top_build() -> None:
    # A city is available: the single slot must not go to END_TURN.
    state = trade_heavy_state()
    legal = get_legal_actions(state)
    only = _scored_main_candidates(state, 0, legal, 1, DEFAULT_WEIGHTS, None, random.Random(0))
    assert len(only) == 1 and only[0].action.action_type != ActionType.END_TURN
    wide = _scored_main_candidates(state, 0, legal, 6, DEFAULT_WEIGHTS, None, random.Random(0))
    assert only[0].action == wide[0].action
    assert _choose(_bot(iterations=1, branch_limit=1), state).action_type == ActionType.BUILD_CITY
    # And where END_TURN is best, the single slot is END_TURN.
    state = end_turn_best_state()
    only = _scored_main_candidates(state, 0, get_legal_actions(state), 1, DEFAULT_WEIGHTS, None, random.Random(0))
    assert only[0].action.action_type == ActionType.END_TURN


# --- Cost ------------------------------------------------------------------------------------


def test_discard_candidates_build_no_successors(applied_actions) -> None:
    state = discard_state()
    legal = get_legal_actions(state)
    assert len(legal) > 100
    candidates = _candidate_actions(state, 0, legal, 6, DEFAULT_WEIGHTS, None, random.Random(0))
    assert candidates == legal[:6]
    assert applied_actions == []


@pytest.mark.parametrize("branch_limit", [6, 14])
def test_main_previews_are_bounded_per_type(applied_actions, branch_limit: int) -> None:
    state = many_actions_state()
    legal = get_legal_actions(state)
    types = {a.action_type for a in legal}
    assert len(legal) > 70
    _candidate_actions(state, 0, legal, branch_limit, DEFAULT_WEIGHTS, None, random.Random(0))
    per_type = max(2, -(-branch_limit // len(types)))
    assert len(applied_actions) <= per_type * len(types)
    assert len(applied_actions) < len(legal) // 3


def test_win_scan_successors_are_reused(applied_actions) -> None:
    state = two_road_near_win_state()
    legal = get_legal_actions(state)
    _candidate_actions(state, 0, legal, 2, DEFAULT_WEIGHTS, None, random.Random(0))
    roads = [action_key(a) for a in legal if a.action_type == ActionType.BUILD_ROAD]
    assert all(applied_actions.count(key) == 1 for key in roads), applied_actions
