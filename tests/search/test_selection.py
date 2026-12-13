"""T3.3 expansion and selection: progressive widening by merit, first-play urgency, and
search-shape telemetry (decision telemetry v2).

Widening is opt-in (``widen=1``; off by default until T3.5), so these tests pass it
explicitly. Tests of the default (``widen=0``) search say so."""

from __future__ import annotations

import json
import random
import time
from dataclasses import replace

import pytest
from search_fixtures import CONTESTED_NODE, contested_spot_state, end_turn_best_state, many_actions_state, trade_heavy_state

import catan_bots.mcts_bot as mcts_bot
from catan_bots.mcts_bot import DEFAULT_HEURISTIC_OPTIONS, DEFAULT_WEIGHTS, MCTSBot, _Node
from catan_engine.actions import Action, ActionType, Phase
from catan_engine.chance import RollOutcome
from catan_engine.observation import create_observation
from catan_engine.resources import Resource
from catan_engine.rules import apply_action, get_legal_actions
from catan_engine.state import GameConfig, initialize_game

_SHAPE_KEYS = {"root_child_visits", "root_coverage", "max_depth", "mean_depth"}
WIDEN = replace(DEFAULT_HEURISTIC_OPTIONS, widen=True)


def _bot(**kwargs) -> MCTSBot:
    """A heuristic-only bot with T3.3 widening on unless ``heuristic_options`` says otherwise."""
    kwargs.setdefault("heuristic_options", WIDEN)
    return MCTSBot(use_value_network=False, weights=DEFAULT_WEIGHTS, **kwargs)


def test_widening_is_off_by_default() -> None:
    assert MCTSBot(use_value_network=False).root_policy is None
    assert DEFAULT_HEURISTIC_OPTIONS.widen is False
    assert MCTSBot(use_value_network=False).heuristic_options.widen is False


def test_root_policy_reweights_only_the_root():
    calls = []

    def policy(observation, actions):
        assert "_state" not in observation and "state" not in observation
        calls.append(len(actions))
        return [2.0] + [1.0] * (len(actions) - 1)

    bot = _bot(root_policy=policy)
    _choose(bot, initialize_game(GameConfig(starting_player=0), seed=0))
    children = bot.last_decision_info()["root_child_visits"]
    assert calls == [len(children)]
    assert children[0]["prior"] == pytest.approx(2 / (len(children) + 1))
    assert sum(c["prior"] for c in children) == pytest.approx(1)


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
    token = mcts_bot._HEURISTIC_OPTIONS.set(WIDEN)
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
    token = mcts_bot._HEURISTIC_OPTIONS.set(DEFAULT_HEURISTIC_OPTIONS)  # widen=0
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
    # Default (widen=0) behaviour: a setup root with 16 iterations and 12 candidates
    # expands all 12.
    state = initialize_game(seed=0)
    bot = _bot(heuristic_options=DEFAULT_HEURISTIC_OPTIONS)
    _choose(bot, state)
    assert bot.last_decision_info()["root_coverage"] == 1.0
    widened = _bot()
    _choose(widened, state)
    assert widened.last_decision_info()["root_coverage"] < 1.0


# --- Telemetry and depth ------------------------------------------------------------------------


@pytest.mark.parametrize("build", [trade_heavy_state, many_actions_state, lambda: initialize_game(seed=0)])
def test_widened_search_at_the_default_budget_goes_deeper_than_one_ply(build) -> None:
    state = build()
    bot = _bot()  # widen=1 at the local default budget (4 iterations; raised in setup)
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
    # Telemetry v3 (T3.6): canonical action, visits, prior and search estimate per candidate.
    assert visits and all(set(item) == {"action", "visits", "prior", "search_estimate"} for item in visits)
    # Every iteration passes through exactly one root child (MAIN root, no chance nodes).
    assert sum(item["visits"] for item in visits) == info["iterations"] == 12
    by_action = {json.dumps(child.action.to_dict(), sort_keys=True): child for child in bot.last_search_root.children}
    for item in visits:
        child = by_action[json.dumps(item["action"], sort_keys=True)]  # MAIN roots evaluate every candidate
        assert child.visits == item["visits"]
        assert item["prior"] == pytest.approx(child.prior)
        assert item["search_estimate"] == pytest.approx(child.q())
        assert 0.0 <= item["search_estimate"] <= 1.0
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


@pytest.mark.parametrize("widen", [False, True])
@pytest.mark.parametrize("chance", [False, True])
def test_fixed_seed_search_is_deterministic(chance: bool, widen: bool) -> None:
    options = replace(DEFAULT_HEURISTIC_OPTIONS, chance=chance, widen=widen)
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


# --- Widened trees: setup/robber roots, opponent replies, consecutive builds ---------------------


def test_widened_setup_root_expands_the_top_candidates_only() -> None:
    # Setup roots stay lazy (no initial values) but widen progressively: the iterations
    # revisit the best children instead of giving every candidate one rollout, and the
    # children that exist are the top setup-score candidates.
    state = initialize_game(seed=0)
    legal = get_legal_actions(state)
    bot = _bot()
    action = _choose(bot, state)
    records = bot.last_root_evaluations
    assert all(r["initial_value"] is None for r in records.values())
    budget = mcts_bot._effective_budget(state, state.current_player, legal, iterations=4, rollout_depth=6, branch_limit=6)
    expanded = [r for r in records.values() if r["visits"] > 0]
    assert len(expanded) == len(records)
    assert 1 < len(expanded) <= mcts_bot._widening_limit(budget.iterations - 1, mcts_bot._ROOT_WIDENING)
    assert len(expanded) < min(budget.iterations, budget.branch_limit)  # not expand-all-first
    score = lambda node: mcts_bot._setup_settlement_score(state, state.current_player, node)  # noqa: E731
    ranked = sorted((score(a.payload["node_id"]) for a in legal), reverse=True)
    cutoff = ranked[len(expanded) - 1]
    assert all(score(r["action"]["payload"]["node_id"]) >= cutoff - 1e-9 for r in expanded)
    assert score(action.payload["node_id"]) >= ranked[budget.branch_limit - 1] - 1e-9


def test_widened_robber_root_expands_in_merit_order() -> None:
    state = end_turn_best_state()
    state.phase = Phase.ROLL
    state = apply_action(state, Action(ActionType.ROLL_DICE, 0), outcome=RollOutcome(7))
    assert state.phase == Phase.MOVE_ROBBER
    legal = get_legal_actions(state)
    bot = _bot()
    _choose(bot, state)
    records = bot.last_root_evaluations
    assert all(r["initial_value"] is None for r in records.values())
    budget = mcts_bot._effective_budget(state, 0, legal, iterations=4, rollout_depth=6, branch_limit=6)
    visited = sum(1 for r in records.values() if r["visits"] > 0)
    assert 1 < visited <= mcts_bot._widening_limit(budget.iterations - 1, mcts_bot._ROOT_WIDENING)
    ranked = sorted((mcts_bot._robber_score(state, 0, a.payload["hex_id"]) for a in legal), reverse=True)
    cutoff = ranked[visited - 1]
    assert all(mcts_bot._robber_score(state, 0, r["action"]["payload"]["hex_id"]) >= cutoff - 1e-9 for r in records.values())


def _give(state, player_id: int, **amounts: int) -> None:
    for name, amount in amounts.items():
        state.players[player_id].resources[Resource[name.upper()]] = amount


def _settle(action: Action, node_id: int) -> bool:
    return action.action_type == ActionType.BUILD_SETTLEMENT and action.payload["node_id"] == node_id


def test_widened_opponent_nodes_spend_their_visits_on_the_block() -> None:
    state = contested_spot_state(to_move=0)
    _give(state, 0, lumber=1, brick=1)  # player 0 can only build a road or end the turn
    _give(state, 1, lumber=1, brick=1, wool=1, grain=1)
    legal = get_legal_actions(state)
    opponent_nodes = compared = 0
    for seed in range(3):
        bot = _bot(iterations=80)
        bot.choose_action(create_observation(state, 0), legal, random.Random(seed))
        for node in _walk(bot.last_search_root):
            if node.state.phase != Phase.MAIN or node.chooser != 1 or not node.children:
                continue
            if not any(_settle(a, CONTESTED_NODE) for a in get_legal_actions(node.state)):
                continue
            opponent_nodes += 1
            # The block leads the opponent's merit order, takes most of the node's visits,
            # and is better for the opponent (lower root-relative Q) than any other reply.
            block = node.children[0]
            assert _settle(block.action, CONTESTED_NODE), block.action
            assert block.visits == max(child.visits for child in node.children)
            others = [child.q() for child in node.children[1:]]
            if not others:  # widening admitted only the block at lightly visited nodes
                continue
            compared += 1
            assert block.q() < min(others), (block.q(), others)
    assert opponent_nodes > 0 and compared > 0


def test_widened_consecutive_builds_keep_the_root_as_chooser() -> None:
    state = contested_spot_state(to_move=0)
    _give(state, 0, lumber=2, brick=2, wool=1, grain=1)
    _give(state, 1, lumber=1, brick=1, wool=1, grain=1)
    bot = _bot(iterations=30)
    bot.choose_action(create_observation(state, 0), get_legal_actions(state), random.Random(0))
    builds = {ActionType.BUILD_ROAD, ActionType.BUILD_SETTLEMENT}
    after_build = [c for c in bot.last_search_root.children if c.action.action_type in builds and c.children]
    assert after_build, "search should expand a follow-up to its own build"
    for node in after_build:
        assert node.chooser == 0 and node.state.current_player == 0
        assert any(grandchild.action.action_type in builds for grandchild in node.children)


# --- Deadline inside the descent, and reporting after the payload (controlled clock) ------------


class _Clock:
    """A fake ``perf_counter`` that only moves when a test advances it."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def _install_clock(monkeypatch, select_cost: float = 0.0) -> _Clock:
    """Patch the bot's clock; each selection optionally "takes" ``select_cost`` seconds so a
    deadline-mode search always reaches its deadline."""
    clock = _Clock()
    monkeypatch.setattr(mcts_bot.time, "perf_counter", clock)
    if select_cost:
        real_select = _Node.select_child

        def timed_select(self, *args, **kwargs):
            result = real_select(self, *args, **kwargs)
            clock.now += select_cost
            return result

        monkeypatch.setattr(_Node, "select_child", timed_select)
    return clock


@pytest.mark.parametrize("widen", [False, True])
def test_no_selection_starts_after_the_soft_deadline(monkeypatch, widen: bool) -> None:
    # Each selection "takes" 3 ms: ~300 selections grow a tree several plies deep, so the
    # soft deadline passes mid-descent. The search must stop at the next descent step
    # instead of finishing the descent (review: three more selections, 1.27 s of 1.0 s).
    clock = _install_clock(monkeypatch)
    starts: list[float] = []
    real_select = _Node.select_child

    def slow_select(self, *args, **kwargs):
        starts.append(clock.now)
        result = real_select(self, *args, **kwargs)
        clock.now += 0.003
        return result

    monkeypatch.setattr(_Node, "select_child", slow_select)
    bot = _bot(heuristic_options=replace(DEFAULT_HEURISTIC_OPTIONS, widen=widen))
    state = trade_heavy_state()
    start = clock.now
    bot.choose_action(create_observation(state, 0), get_legal_actions(state), random.Random(0), deadline=start + 1.0)
    soft = mcts_bot._soft_deadline(start, start + 1.0)
    assert starts and max(starts) < soft
    info = bot.last_decision_info()
    assert info["stopped_by_deadline"]
    assert clock.now <= soft + 0.003 + 1e-9  # at most the one selection already under way
    assert info["overshoot_s"] == 0.0


def test_no_chance_sample_after_the_soft_deadline(monkeypatch) -> None:
    # Each chance sample (tree or rollout) "takes" 5 ms and each selection 3 ms: none may
    # start at or after the soft deadline, including one a descent draws at a chance node.
    clock = _install_clock(monkeypatch, select_cost=0.003)
    samples: list[float] = []
    real_sample = mcts_bot._sample_outcome

    def slow_sample(*args, **kwargs):
        samples.append(clock.now)
        result = real_sample(*args, **kwargs)
        clock.now += 0.005
        return result

    monkeypatch.setattr(mcts_bot, "_sample_outcome", slow_sample)
    bot = _bot(heuristic_options=replace(WIDEN, chance=True))
    state = trade_heavy_state()
    start = clock.now
    bot.choose_action(create_observation(state, 0), get_legal_actions(state), random.Random(0), deadline=start + 1.0)
    soft = mcts_bot._soft_deadline(start, start + 1.0)
    assert samples, "the search should sample chance outcomes"
    assert max(samples) < soft
    assert bot.last_decision_info()["stopped_by_deadline"]


def test_chance_step_checks_the_deadline_before_sampling(monkeypatch) -> None:
    from catan_bots.mcts_bot import _chance_law

    state = trade_heavy_state()
    buy = next(a for a in get_legal_actions(state) if a.action_type == ActionType.BUY_DEV_CARD)
    node = _Node(state=state.clone(), player_id=0, action=buy, chance_law=_chance_law(state, buy))
    sampled: list[int] = []
    monkeypatch.setattr(mcts_bot, "_sample_outcome", lambda *args, **kwargs: sampled.append(1))
    token = mcts_bot._SEARCH_DEADLINE.set(time.perf_counter() - 1.0)  # already past
    try:
        with pytest.raises(mcts_bot._DeadlineReached):
            _bot()._chance_step(node, 0, random.Random(0))
    finally:
        mcts_bot._SEARCH_DEADLINE.reset(token)
    assert not sampled and not node.outcome_children


def test_overshoot_counts_time_spent_building_telemetry(monkeypatch) -> None:
    # Review: the hard deadline passed inside search_shape() while zero overshoot was
    # reported. Elapsed time and overshoot are read after the payload is built.
    clock = _install_clock(monkeypatch, select_cost=0.01)
    real_shape = mcts_bot._Decision.search_shape

    def slow_shape(self):
        shape = real_shape(self)
        clock.now += 2.0
        return shape

    monkeypatch.setattr(mcts_bot._Decision, "search_shape", slow_shape)
    bot = _bot()
    state = trade_heavy_state()
    start = clock.now
    bot.choose_action(create_observation(state, 0), get_legal_actions(state), random.Random(0), deadline=start + 1.0)
    info = bot.last_decision_info()
    # The search stopped at the soft deadline (~0.9 s); building telemetry took 2 s more.
    assert info["elapsed_s"] >= 2.0 + 0.85
    assert info["overshoot_s"] == pytest.approx(info["elapsed_s"] - 1.0)
    assert bot.deadline_stats["MAIN"]["overshoots"] == 1


# --- Telemetry snapshots are copies ---------------------------------------------------------------


def test_mutating_a_returned_snapshot_does_not_change_the_next_read() -> None:
    bot = _bot(iterations=8)
    _choose(bot, many_actions_state())
    first = bot.last_decision_info()
    expected = json.loads(json.dumps(first))
    first["root_child_visits"][0]["visits"] = 999
    first["root_child_visits"][0]["action"]["payload"]["x"] = 1
    first["policy_distribution"]["mutated"] = 1.0
    first["max_depth"] = -1
    assert bot.last_decision_info() == expected
