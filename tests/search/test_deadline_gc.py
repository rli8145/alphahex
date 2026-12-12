"""T2.9b: timed MCTS decisions keep garbage collection out of the search.

The held-out T3.5 overruns (max 1,645 ms at a 1.5 s deadline) were full (gen-2) garbage
collections landing inside a search: the deadline is only checked between Python steps,
and a collection walks the whole process heap. A timed decision now pauses automatic
collection, the search leaves no cyclic garbage for it to find (weak tree parents, no
self-recursive engine closures), and on return one young-generation collection resets the
counts so the next automatic one lands past the decision. Fixed-work mode is untouched.

The clock test replaces the bot's ``perf_counter`` with a fake that charges every
collection of an older generation 0.2 s, so it shows where a long collection *would* land
without timing noise. (A short test rarely triggers a real gen-2 collection: CPython also
waits for promotions worth a quarter of the heap. Gen-1 collections stand in for it.)
"""

from __future__ import annotations

import gc
import random
import threading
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

_GC_CHARGE_S = 0.2  # what each gen-1 or gen-2 collection costs on the fake clock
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
def _collections(generations: tuple[int, ...] = (0, 1, 2)) -> Iterator[list[tuple[int, bool]]]:
    """Record (generation, inside the search) for each collection that completes."""
    inside = {"search": False}
    seen: list[tuple[int, bool]] = []

    def callback(phase: str, info: dict) -> None:
        if phase == "stop" and info["generation"] in generations:
            seen.append((info["generation"], inside["search"]))

    original = MCTSBot._decide

    def decide(self, *args, **kwargs):
        inside["search"] = True
        try:
            return original(self, *args, **kwargs)
        finally:
            inside["search"] = False

    gc.callbacks.append(callback)
    MCTSBot._decide = decide
    try:
        yield seen
    finally:
        MCTSBot._decide = original
        gc.callbacks.remove(callback)


@contextmanager
def _eager_collector(young: int = 50) -> Iterator[None]:
    """Automatic collections every ``young`` allocations, each escalating to an older
    generation, while enabled."""
    threshold, enabled = gc.get_threshold(), gc.isenabled()
    gc.enable()
    gc.set_threshold(young, 1, 1)
    try:
        yield
    finally:
        gc.set_threshold(*threshold)
        if not enabled:
            gc.disable()


class _FakeClock:
    """1 ms per read, plus _GC_CHARGE_S for every gen-1 or gen-2 collection."""

    def __init__(self) -> None:
        self.now = 1000.0

    def perf_counter(self) -> float:
        self.now += 0.001
        return self.now

    def callback(self, phase: str, info: dict) -> None:
        if phase == "stop" and info["generation"] >= 1:
            self.now += _GC_CHARGE_S


@contextmanager
def _fake_clock(monkeypatch) -> Iterator[_FakeClock]:
    clock = _FakeClock()
    monkeypatch.setattr(mcts_bot, "time", types.SimpleNamespace(perf_counter=clock.perf_counter))
    gc.callbacks.append(clock.callback)
    try:
        yield clock
    finally:
        gc.callbacks.remove(clock.callback)


@pytest.mark.parametrize("state_name", sorted(STATES))
def test_no_collection_runs_inside_a_timed_search(state_name: str) -> None:
    state = STATES[state_name]()
    bot = _bot()
    with _eager_collector(), _collections() as seen:
        _choose(bot, state, deadline=mcts_bot.time.perf_counter() + _BUDGET_S)
    assert gc.isenabled()
    assert bot.last_decision_info()["mode"] == "deadline"
    assert not [generation for generation, inside in seen if inside]


def test_fixed_mode_leaves_the_collector_alone() -> None:
    # Fixed work keeps the interpreter's normal collection schedule: collections still run
    # inside the search, as before T2.9b.
    with _eager_collector(), _collections() as seen:
        _choose(_bot(), trade_heavy_state())
    assert gc.isenabled()
    assert any(inside for _generation, inside in seen)


def test_a_full_collection_cannot_land_inside_a_timed_decision(monkeypatch) -> None:
    # With CPython's default young threshold (700) but every collection escalating, an
    # older-generation collection is due every 700 allocations, many times per search. On
    # the fake clock each costs 0.2 s, far past the 0.1 s budget: if any ran between the
    # bot's start and its final clock read, the decision would overshoot.
    state = trade_heavy_state()
    bot = _bot()
    with _eager_collector(young=700), _fake_clock(monkeypatch) as clock:
        start = clock.now
        _choose(bot, state, deadline=start + 0.1)
        info = bot.last_decision_info()
    assert info["mode"] == "deadline" and info["stopped_by_deadline"]
    assert info["overshoot_s"] == 0.0
    assert info["elapsed_s"] < 0.1


def test_the_young_count_is_reset_when_a_timed_decision_returns() -> None:
    # The next automatic collection is then a full threshold of allocations away, so it
    # cannot escalate to a full collection while the caller's clock is still running.
    with _eager_collector():
        gc.set_threshold(700, 10, 10)
        _choose(_bot(), many_actions_state(), deadline=mcts_bot.time.perf_counter() + _BUDGET_S)
        assert gc.isenabled()
        assert gc.get_count()[0] < 100


def test_collection_resumes_when_the_search_raises(monkeypatch) -> None:
    def broken(*_args, **_kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(mcts_bot, "_immediate_winning_actions", broken)
    assert gc.isenabled()
    with pytest.raises(RuntimeError, match="boom"):
        _choose(_bot(), trade_heavy_state(), deadline=mcts_bot.time.perf_counter() + _BUDGET_S)
    assert gc.isenabled()
    assert mcts_bot._GC_PAUSES == 0


def test_a_caller_that_disabled_collection_keeps_it_disabled() -> None:
    gc.disable()
    try:
        _choose(_bot(), trade_heavy_state(), deadline=mcts_bot.time.perf_counter() + _BUDGET_S)
        assert not gc.isenabled()
    finally:
        gc.enable()


def test_overlapping_timed_decisions_resume_collection_once_both_return() -> None:
    # API workers may decide concurrently: collection stays paused until the last returns.
    states_seen: list[bool] = []
    release = threading.Event()
    entered = threading.Event()
    original = MCTSBot._decide

    def slow_decide(self, *args, **kwargs):
        if threading.current_thread().name == "first":
            entered.set()
            release.wait(5)
        return original(self, *args, **kwargs)

    MCTSBot._decide = slow_decide
    try:
        first = threading.Thread(
            name="first",
            target=lambda: _choose(_bot(), trade_heavy_state(), deadline=mcts_bot.time.perf_counter() + 10),
        )
        first.start()
        assert entered.wait(5)
        _choose(_bot(), trade_heavy_state(), deadline=mcts_bot.time.perf_counter() + _BUDGET_S)
        states_seen.append(gc.isenabled())  # the first decision is still searching
        release.set()
        first.join(30)
    finally:
        MCTSBot._decide = original
        release.set()
    assert states_seen == [False]
    assert gc.isenabled() and mcts_bot._GC_PAUSES == 0


@pytest.mark.parametrize("option_name", sorted(OPTIONS))
@pytest.mark.parametrize("state_name", sorted(STATES))
def test_a_timed_search_leaves_no_cyclic_garbage(state_name: str, option_name: str) -> None:
    # Pausing collection is only safe if refcounting frees everything the search drops.
    state = STATES[state_name]()
    bot = _bot(**OPTIONS[option_name])
    gc.collect()
    _choose(bot, state, deadline=mcts_bot.time.perf_counter() + _BUDGET_S)
    assert bot.last_search_root is not None and bot.last_search_root.children
    root = weakref.ref(bot.last_search_root)
    enabled = gc.isenabled()
    gc.disable()
    try:
        bot.last_search_root = bot.last_root_evaluations = None
        assert root() is None, "the tree is freed by refcounting alone"
        assert gc.collect() == 0
    finally:
        if enabled:
            gc.enable()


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

    enabled = gc.isenabled()
    gc.disable()  # refcounting alone must free it
    MCTSBot._decide = decide
    try:
        _choose(bot, many_actions_state(), deadline=mcts_bot.time.perf_counter() + _BUDGET_S)
    finally:
        MCTSBot._decide = original
        if enabled:
            gc.enable()
    assert seen_during_search == [True]
