"""T2.9b: a timed MCTS decision leaves no cyclic garbage.

The held-out T3.5 overruns (max 1,645 ms at a 1.5 s deadline) were full (gen-2) garbage
collections landing inside a search: the deadline is only checked between Python steps,
and a collection walks the whole process heap. They were fed by about 11k cyclic objects
per decision: strong parent pointers in the search tree and a self-recursive closure in
the engine's Longest Road (tests/engine/test_longest_road_garbage.py). These tests pin
both causes: with the collector off, a decision and the release of its tree leave nothing
for it to find.
"""

from __future__ import annotations

import gc
import random
import types
import weakref
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace

import pytest
from search_fixtures import contested_spot_state, many_actions_state, trade_heavy_state

import catan_bots.mcts_bot as mcts_bot
from catan_bots.mcts_bot import DEFAULT_WEIGHTS, MCTSBot
from catan_bots.search.heuristic import DEFAULT_HEURISTIC_OPTIONS
from catan_engine.actions import Action, ActionType, Phase
from catan_engine.chance import RollOutcome
from catan_engine.observation import create_observation
from catan_engine.rules import apply_action, get_legal_actions
from catan_engine.state import GameConfig, initialize_game

# Timed decisions run on a stepping fake clock (1 ms per read): the search's length is a
# fixed number of clock reads, so a scheduling stall cannot cut it short.
_FAKE_BUDGET_S = 5.0


def _bot(**options) -> MCTSBot:
    return MCTSBot(
        use_value_network=False,
        weights=DEFAULT_WEIGHTS,
        heuristic_options=replace(DEFAULT_HEURISTIC_OPTIONS, **options),
    )


def _choose(bot: MCTSBot, state, **kwargs):
    return bot.choose_action(
        create_observation(state, state.current_player), get_legal_actions(state), random.Random(0), **kwargs
    )


def _robber_state():
    state = contested_spot_state(to_move=1)
    state.phase = Phase.ROLL
    state = apply_action(state, Action(ActionType.ROLL_DICE, 1), outcome=RollOutcome(7))
    assert state.phase == Phase.MOVE_ROBBER
    return state


def _setup_state():
    state = initialize_game(GameConfig(starting_player=0), seed=3)
    assert state.phase == Phase.SETUP_SETTLEMENT
    return state


STATES = {
    "main": trade_heavy_state,
    "main_many_actions": many_actions_state,
    "move_robber": _robber_state,
    "setup_settlement": _setup_state,
}
OPTIONS = {"default": {}, "widen": {"widen": True}, "chance": {"chance": True}}


@contextmanager
def _collector_off() -> Iterator[None]:
    """Nothing is collected behind the test's back; restores the caller's setting."""
    enabled = gc.isenabled()
    gc.collect()
    gc.disable()
    try:
        yield
    finally:
        if enabled:
            gc.enable()


class _Clock:
    """The bot's ``perf_counter``: advances ``step`` per read, plus whatever tests add."""

    def __init__(self, step: float) -> None:
        self.now, self.step = 1000.0, step

    def perf_counter(self) -> float:
        self.now += self.step
        return self.now


@pytest.fixture
def stepping_clock(monkeypatch) -> _Clock:
    clock = _Clock(step=0.001)
    monkeypatch.setattr(mcts_bot, "time", types.SimpleNamespace(perf_counter=clock.perf_counter))
    return clock


@pytest.fixture
def still_clock(monkeypatch) -> _Clock:
    clock = _Clock(step=0.0)
    monkeypatch.setattr(mcts_bot, "time", types.SimpleNamespace(perf_counter=clock.perf_counter))
    return clock


def _timed(bot: MCTSBot, state, clock: _Clock, budget: float = _FAKE_BUDGET_S):
    return _choose(bot, state, deadline=clock.now + budget)


@pytest.mark.parametrize("option_name", sorted(OPTIONS))
@pytest.mark.parametrize("state_name", sorted(STATES))
def test_a_timed_decision_and_its_tree_leave_no_cyclic_garbage(state_name: str, option_name: str, stepping_clock) -> None:
    state = STATES[state_name]()
    bot = _bot(**OPTIONS[option_name])
    with _collector_off():
        _timed(bot, state, stepping_clock)
        assert bot.last_decision_info()["iterations"] >= 1
        assert bot.last_search_root is not None and bot.last_search_root.children
        root = weakref.ref(bot.last_search_root)
        bot.last_search_root = bot.last_root_evaluations = None
        assert root() is None, "the tree is freed by refcounting alone"
        assert gc.collect() == 0


def test_a_fixed_work_decision_leaves_no_cyclic_garbage() -> None:
    state = many_actions_state()  # built outside: a new game's board is not decision garbage
    bot = _bot()
    with _collector_off():
        _choose(bot, state)
        bot.last_search_root = bot.last_root_evaluations = None
        assert gc.collect() == 0


def test_tree_parents_are_weak_but_readable(stepping_clock) -> None:
    bot = _bot()
    _timed(bot, trade_heavy_state(), stepping_clock)
    root = bot.last_search_root
    assert root.parent is None and root.children
    for child in root.children:
        assert child.parent is root
        for grandchild in child.children:
            assert grandchild.parent is child


def test_the_previous_tree_is_released_before_the_next_search(stepping_clock) -> None:
    bot = _bot()
    _timed(bot, trade_heavy_state(), stepping_clock)
    previous = weakref.ref(bot.last_search_root)
    seen_during_search: list[bool] = []
    original = MCTSBot._decide

    def decide(self, *args, **kwargs):
        seen_during_search.append(previous() is None)
        return original(self, *args, **kwargs)

    state = many_actions_state()
    MCTSBot._decide = decide
    try:
        with _collector_off():  # refcounting alone must free it
            _timed(bot, state, stepping_clock)
    finally:
        MCTSBot._decide = original
    assert seen_during_search == [True]


def _forced_state():
    state = trade_heavy_state()
    state.phase = Phase.ROLL
    assert len(get_legal_actions(state)) == 1
    return state


class _SlowToFree:
    """Stands in for a large tree: freeing it advances the bot's clock by ``cost``."""

    def __init__(self, clock: _Clock, cost: float) -> None:
        self.clock, self.cost = clock, cost

    def __del__(self) -> None:
        self.clock.now += self.cost


def test_releasing_the_previous_tree_is_timed_and_budgeted(still_clock) -> None:
    # A forced move on a clock that only the release moves: elapsed is exactly its cost.
    # (Before T2.9b the old tree was replaced after the clock was read: elapsed 0.)
    bot = _bot()
    bot.last_search_root = _SlowToFree(still_clock, 0.3)
    _timed(bot, _forced_state(), still_clock, budget=1.0)
    info = bot.last_decision_info()
    assert info["elapsed_s"] == pytest.approx(0.3, abs=1e-9)
    assert info["budget_s"] == pytest.approx(1.0, abs=1e-9)
    assert info["overshoot_s"] == 0.0


def test_a_release_past_the_budget_is_reported_as_overshoot(still_clock) -> None:
    bot = _bot()
    bot.last_search_root = _SlowToFree(still_clock, 0.003)
    _timed(bot, _forced_state(), still_clock, budget=0.002)
    info = bot.last_decision_info()
    assert info["elapsed_s"] == pytest.approx(0.003, abs=1e-9)
    assert info["overshoot_s"] == pytest.approx(0.001, abs=1e-9)


def test_a_tree_stored_by_a_concurrent_call_is_freed_inside_this_calls_time(still_clock) -> None:
    # Another call on the same bot publishes its tree while this one decides; this call's
    # publish replaces it, and that release must be in this call's elapsed time.
    original = MCTSBot._decide

    def decide(self, *args, **kwargs):
        self.last_search_root = _SlowToFree(still_clock, 0.003)  # the other call's publish
        return original(self, *args, **kwargs)

    bot = _bot()
    MCTSBot._decide = decide
    try:
        _timed(bot, _forced_state(), still_clock, budget=0.002)
    finally:
        MCTSBot._decide = original
    info = bot.last_decision_info()
    assert info["elapsed_s"] == pytest.approx(0.003, abs=1e-9)
    assert info["overshoot_s"] == pytest.approx(0.001, abs=1e-9)


class _ClearedByAnotherCall(MCTSBot):
    """Another call on the same bot replaces the published tree right after this call publishes it."""

    def __setattr__(self, name, value) -> None:
        if name == "last_search_root" and isinstance(value, _SlowToFree):
            value = None
        super().__setattr__(name, value)


def test_this_calls_tree_cleared_by_a_concurrent_call_is_freed_inside_its_time(still_clock) -> None:
    # This call publishes its own tree, another call replaces it before this one returns:
    # the tree must not survive in this call's own references past the clock read.
    original = MCTSBot._decide

    def decide(self, decision, *args, **kwargs):
        action = original(self, decision, *args, **kwargs)
        decision.search_root = _SlowToFree(still_clock, 0.003)  # this call's (large) tree
        return action

    bot = _ClearedByAnotherCall(
        use_value_network=False, weights=DEFAULT_WEIGHTS, heuristic_options=DEFAULT_HEURISTIC_OPTIONS
    )
    MCTSBot._decide = decide
    try:
        _timed(bot, _forced_state(), still_clock, budget=0.002)
    finally:
        MCTSBot._decide = original
    info = bot.last_decision_info()
    assert info["elapsed_s"] == pytest.approx(0.003, abs=1e-9)
    assert info["overshoot_s"] == pytest.approx(0.001, abs=1e-9)
