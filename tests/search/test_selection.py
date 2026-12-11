"""T3.3 expansion and selection: progressive widening by merit, first-play urgency, and
search-shape telemetry (decision telemetry v2)."""

from __future__ import annotations

import json
import random
import time
from dataclasses import replace

import pytest
from search_fixtures import many_actions_state, trade_heavy_state

import catan_bots.mcts_bot as mcts_bot
from catan_bots.mcts_bot import DEFAULT_HEURISTIC_OPTIONS, DEFAULT_WEIGHTS, MCTSBot, _Node
from catan_engine.actions import Action, ActionType, Phase
from catan_engine.observation import create_observation
from catan_engine.rules import get_legal_actions
from catan_engine.state import GameConfig, initialize_game

_SHAPE_KEYS = {"root_child_visits", "root_coverage", "max_depth", "mean_depth"}


def _bot(**kwargs) -> MCTSBot:
    return MCTSBot(use_value_network=False, weights=DEFAULT_WEIGHTS, **kwargs)


def _choose(bot: MCTSBot, state, seed: int = 0) -> Action:
    return bot.choose_action(create_observation(state, state.current_player), get_legal_actions(state), random.Random(seed))


def _walk(node):
    yield node
    for child in node.children:
        yield from _walk(child)


def _tree_signature(node):
    return (
        node.action.to_dict() if node.action is not None else None,
        node.visits,
        round(node.value, 12),
        [_tree_signature(child) for child in node.children],
    )


# --- Selection: FPU and widening -------------------------------------------------------------


def _parent(chooser: int, visits: int, value: float) -> _Node:
    state = initialize_game(GameConfig(starting_player=0), seed=0)
    return _Node(state=state, player_id=0, chooser=chooser, visits=visits, value=value)


def _child(parent: _Node, index: int, *, prior: float, visits: int = 0, value: float = 0.0) -> _Node:
    child = _Node(
        state=parent.state,
        player_id=0,
        action=Action(ActionType.END_TURN, parent.chooser, {"i": index}),
        prior=prior,
        parent=parent,
        visits=visits,
        value=value,
    )
    parent.children.append(child)
    return child


def test_unvisited_child_is_valued_at_first_play_urgency_not_a_flat_half() -> None:
    # Parent mean 0.9; visited child A has Q 0.7; B was never visited. Without exploration
    # the FPU (0.9 - 0.1 * sqrt(0.5) ~ 0.83) beats A, while the dormant 0.5 would not.
    parent = _parent(chooser=0, visits=10, value=9.0)
    visited = _child(parent, 0, prior=0.5, visits=10, value=7.0)
    fresh = _child(parent, 1, prior=0.5)
    assert parent._fpu(False) == pytest.approx(0.9 - mcts_bot._FPU_REDUCTION * 0.5**0.5)
    assert parent.select_child(0.0, random.Random(0)) is fresh
    assert parent.select_child(0.0, random.Random(0), fpu=False) is visited


def test_first_play_urgency_is_from_the_choosers_side() -> None:
    # Opponent node: its mean value is 1 - 0.9 = 0.1 for the opponent, so an unvisited reply
    # (FPU ~ 0.03) loses to a visited one worth 1 - 0.7 = 0.3 to the opponent.
    parent = _parent(chooser=1, visits=10, value=9.0)
    visited = _child(parent, 0, prior=0.5, visits=10, value=7.0)
    _child(parent, 1, prior=0.5)
    assert parent._fpu(True) == pytest.approx(0.1 - mcts_bot._FPU_REDUCTION * 0.5**0.5)
    assert parent.select_child(0.0, random.Random(0)) is visited


def test_widening_limit_grows_with_visits() -> None:
    limits = [mcts_bot._widening_limit(visits, 1.0) for visits in range(16)]
    assert limits[0] == 1 and limits[3] == 2 and limits[8] == 3 and limits[15] == 4
    assert limits == sorted(limits)
    assert all(mcts_bot._widening_limit(v, 2.0) >= mcts_bot._widening_limit(v, 1.0) for v in range(50))


def test_untried_candidate_competes_only_while_widening_allows() -> None:
    parent = _parent(chooser=0, visits=3, value=1.8)  # mean 0.6
    child = _child(parent, 0, prior=0.3, visits=3, value=1.5)  # Q 0.5
    parent.untried_actions = [(Action(ActionType.END_TURN, 0, {"i": 1}), 0.7)]
    # Two children allowed at 3 visits: the high-prior untried candidate wins (None = expand).
    assert mcts_bot._widening_limit(3, 1.0) == 2
    assert parent.select_child(1.35, random.Random(0), widening=1.0) is None
    # With the widening cap reached (or no widening), the existing child is revisited.
    parent.visits = 0
    assert mcts_bot._widening_limit(0, 1.0) == 1
    assert parent.select_child(1.35, random.Random(0), widening=1.0) is child
    parent.visits = 3
    assert parent.select_child(1.35, random.Random(0)) is child
    # A revisit beats expansion when the existing child is clearly better.
    child.value = 3.0  # Q 1.0
    parent.untried_actions = [(Action(ActionType.END_TURN, 0, {"i": 1}), 0.05)]
    assert parent.select_child(1.35, random.Random(0), widening=1.0) is child


# --- Widening order by merit -------------------------------------------------------------------


def test_main_priors_follow_candidate_scores() -> None:
    state = many_actions_state()
    legal = get_legal_actions(state)
    token = mcts_bot._HEURISTIC_OPTIONS.set(DEFAULT_HEURISTIC_OPTIONS)
    try:
        scored = mcts_bot._scored_main_candidates(state, state.current_player, legal, 6, DEFAULT_WEIGHTS, None, random.Random(0))
        candidates = mcts_bot._candidates_with_priors(state, state.current_player, legal, 6, DEFAULT_WEIGHTS, None, random.Random(0))
    finally:
        mcts_bot._HEURISTIC_OPTIONS.reset(token)
    assert [action for action, _prior in candidates] == [item.action for item in scored]
    priors = [prior for _action, prior in candidates]
    scores = [item.score for item in scored]
    assert sum(priors) == pytest.approx(1.0)
    assert len(set(priors)) > 1  # no longer uniform after pruning
    for (p_a, s_a), (p_b, s_b) in zip(zip(priors, scores), zip(priors[1:], scores[1:])):
        assert (p_a >= p_b) == (s_a >= s_b) or s_a == s_b
    assert min(priors) >= mcts_bot._MAIN_PRIOR_UNIFORM / len(priors) - 1e-12


def test_widen_off_keeps_uniform_main_priors() -> None:
    state = many_actions_state()
    legal = get_legal_actions(state)
    token = mcts_bot._HEURISTIC_OPTIONS.set(replace(DEFAULT_HEURISTIC_OPTIONS, widen=False))
    try:
        candidates = mcts_bot._candidates_with_priors(state, state.current_player, legal, 6, DEFAULT_WEIGHTS, None, random.Random(0))
    finally:
        mcts_bot._HEURISTIC_OPTIONS.reset(token)
    assert len({prior for _action, prior in candidates}) == 1


def test_by_merit_is_a_stable_descending_sort() -> None:
    a, b, c, d = (Action(ActionType.END_TURN, 0, {"i": i}) for i in range(4))
    assert mcts_bot._by_merit([(a, 0.1), (b, 0.4), (c, 0.1), (d, 0.4)]) == [(b, 0.4), (d, 0.4), (a, 0.1), (c, 0.1)]


def test_tree_expands_children_in_merit_order() -> None:
    state = trade_heavy_state()
    bot = _bot(iterations=40)
    _choose(bot, state)
    checked = 0
    for node in _walk(bot.last_search_root):
        if node.parent is None or node.chance_law is not None or not node.children or not node.untried_actions:
            continue
        expanded = [child.prior for child in node.children]
        assert expanded == sorted(expanded, reverse=True)
        assert min(expanded) >= max(prior for _action, prior in node.untried_actions)
        checked += 1
    assert checked > 0


def test_widen_off_expands_every_candidate_before_revisiting() -> None:
    # Pre-T3.3 behaviour: a setup root with 16 iterations and 12 candidates expands all 12.
    state = initialize_game(seed=0)
    bot = _bot(heuristic_options=replace(DEFAULT_HEURISTIC_OPTIONS, widen=False))
    _choose(bot, state)
    assert bot.last_decision_info()["root_coverage"] == 1.0
    widened = _bot()
    _choose(widened, state)
    assert widened.last_decision_info()["root_coverage"] < 1.0


# --- Telemetry and depth ------------------------------------------------------------------------


@pytest.mark.parametrize("build", [trade_heavy_state, many_actions_state, lambda: initialize_game(seed=0)])
def test_default_budget_searches_deeper_than_one_ply(build) -> None:
    state = build()
    bot = _bot()  # the local default budget (4 iterations; raised in setup)
    _choose(bot, state)
    info = bot.last_decision_info()
    assert info["mode"] == "fixed"
    assert info["max_depth"] > 1
    assert 1.0 < info["mean_depth"] <= info["max_depth"]


def test_search_shape_telemetry_keys_and_values() -> None:
    state = many_actions_state()
    bot = _bot(iterations=12)
    _choose(bot, state)
    info = bot.last_decision_info()
    assert _SHAPE_KEYS <= info.keys()
    assert json.loads(json.dumps(info)) == info
    visits = info["root_child_visits"]
    assert visits and all(set(item) == {"action", "visits"} for item in visits)
    # Every iteration passes through exactly one root child (MAIN root, no chance nodes).
    assert sum(item["visits"] for item in visits) == info["iterations"] == 12
    by_action = {json.dumps(child.action.to_dict(), sort_keys=True): child.visits for child in bot.last_search_root.children}
    for item in visits:
        assert by_action.get(json.dumps(item["action"], sort_keys=True), 0) == item["visits"]
    visited = sum(1 for item in visits if item["visits"] > 0)
    assert info["root_coverage"] == pytest.approx(visited / len(visits))
    assert info["max_depth"] == max(_depth(node) for node in _walk(bot.last_search_root))


def _depth(node) -> int:
    depth = 0
    while node.parent is not None:
        # A chance outcome hangs under its chance node: one decision ply for both.
        if node.parent.chance_law is None:
            depth += 1
        node = node.parent
    return depth


def test_shortcut_decisions_report_no_search_shape() -> None:
    state = initialize_game(GameConfig(starting_player=0), seed=0)
    state.phase = Phase.ROLL
    legal = [Action(ActionType.ROLL_DICE, state.current_player)]
    bot = _bot()
    bot.choose_action(create_observation(state, state.current_player), legal, random.Random(0))
    assert not _SHAPE_KEYS & bot.last_decision_info().keys()


def test_deadline_mode_reports_search_shape() -> None:
    state = many_actions_state()
    bot = _bot()
    bot.choose_action(
        create_observation(state, state.current_player),
        get_legal_actions(state),
        random.Random(0),
        deadline=time.perf_counter() + 0.3,
    )
    info = bot.last_decision_info()
    assert info["mode"] == "deadline"
    assert _SHAPE_KEYS <= info.keys()
    assert sum(item["visits"] for item in info["root_child_visits"]) == info["iterations"]


# --- Determinism -------------------------------------------------------------------------------


@pytest.mark.parametrize("chance", [False, True])
def test_fixed_seed_search_is_deterministic(chance: bool) -> None:
    options = replace(DEFAULT_HEURISTIC_OPTIONS, chance=chance)
    runs = []
    for _ in range(2):
        state = trade_heavy_state()
        bot = _bot(iterations=24, heuristic_options=options)
        action = _choose(bot, state, seed=7)
        info = bot.last_decision_info()
        shape = {key: info[key] for key in _SHAPE_KEYS}
        runs.append((action.to_dict(), shape, _tree_signature(bot.last_search_root)))
    assert runs[0] == runs[1]
    assert runs[0][1]["max_depth"] > 1
