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

# Real-clock budget: generous, so a loaded machine still searches a little.
_BUDGET_S = 0.3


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


@pytest.mark.parametrize("option_name", sorted(OPTIONS))
@pytest.mark.parametrize("state_name", sorted(STATES))
def test_a_timed_decision_and_its_tree_leave_no_cyclic_garbage(state_name: str, option_name: str) -> None:
    state = STATES[state_name]()
    bot = _bot(**OPTIONS[option_name])
    with _collector_off():
        _choose(bot, state, deadline=mcts_bot.time.perf_counter() + _BUDGET_S)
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


def test_tree_parents_are_weak_but_readable() -> None:
    bot = _bot()
    _choose(bot, trade_heavy_state(), deadline=mcts_bot.time.perf_counter() + _BUDGET_S)
    root = bot.last_search_root
    assert root.parent is None and root.children
    for child in root.children:
        assert child.parent is root
        for grandchild in child.children:
            assert grandchild.parent is child


def test_the_previous_tree_is_released_before_the_next_search() -> None:
    bot = _bot()
    _choose(bot, trade_heavy_state(), deadline=mcts_bot.time.perf_counter() + _BUDGET_S)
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
            _choose(bot, state, deadline=mcts_bot.time.perf_counter() + _BUDGET_S)
    finally:
        MCTSBot._decide = original
    assert seen_during_search == [True]


def test_releasing_the_previous_tree_counts_against_the_budget(monkeypatch) -> None:
    # The release happens after the decision's clock starts: it is timed and budgeted.
    clock = types.SimpleNamespace(now=1000.0)

    def perf_counter() -> float:
        clock.now += 0.001
        return clock.now

    class SlowToFree:
        def __del__(self) -> None:
            clock.now += 0.3

    monkeypatch.setattr(mcts_bot, "time", types.SimpleNamespace(perf_counter=perf_counter))
    bot = _bot()
    bot.last_search_root = SlowToFree()
    _choose(bot, trade_heavy_state(), deadline=clock.now + 1.0)
    info = bot.last_decision_info()
    assert info["elapsed_s"] >= 0.3
    assert info["budget_s"] == pytest.approx(1.0, abs=0.01)
    assert info["overshoot_s"] == 0.0
