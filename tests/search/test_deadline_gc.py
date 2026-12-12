"""T2.9b: timed MCTS decisions keep garbage collection out of the search.

The held-out T3.5 overruns (max 1,645 ms at a 1.5 s deadline) were full (gen-2) garbage
collections landing inside a search: the deadline is only checked between Python steps,
and a collection walks the whole process heap. A timed decision now pauses automatic
collection, the search leaves no cyclic garbage for it to find (weak tree parents, no
self-recursive engine closures), and on return one young-generation collection resets the
counts so the next automatic one lands past the decision. If the host never lets that
happen, the older generations are collected before a later search, inside its budget, so
they cannot starve. Fixed-work mode is untouched.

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


def test_a_long_collection_cannot_land_after_the_soft_deadline(monkeypatch) -> None:
    # With CPython's default young threshold (700) but every collection escalating, an
    # older-generation collection is due every 700 allocations, many times per search. On
    # the fake clock each costs 0.2 s, twice the 0.1 s margin of a 1 s budget: one landing
    # late in the search or after it would overshoot. One run before the search (the
    # starvation guard) only shortens the search.
    state = trade_heavy_state()
    bot = _bot()
    with _eager_collector(young=700), _fake_clock(monkeypatch) as clock:
        start = clock.now
        _choose(bot, state, deadline=start + 1.0)
        info = bot.last_decision_info()
    assert info["mode"] == "deadline" and info["stopped_by_deadline"]
    assert info["overshoot_s"] == 0.0
    assert info["elapsed_s"] < 1.0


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


# --- Older generations cannot starve; restoration is reentrant and interrupt-safe -----------


class _Request:
    """A weakly referenceable object in a reference cycle, like a host's request state."""

    def __init__(self) -> None:
        self.me = self


def _fast_decisions(count: int):
    """``count`` timed decisions on one position, with nothing allocated in between."""
    state = _robber_state()
    observation = create_observation(state, state.current_player)
    legal = get_legal_actions(state)
    bot = _bot()
    rng = random.Random(0)
    for _ in range(count):
        yield lambda: bot.choose_action(observation, list(legal), rng, deadline=mcts_bot.time.perf_counter() + 0.005)


def test_old_generation_cycles_are_reclaimed_over_many_timed_decisions() -> None:
    # Cycles that reached the old generation before going unreachable are only reclaimed by
    # a full collection. Between these decisions the host allocates nothing, so no
    # automatic collection ever runs: the timed decisions must schedule one themselves.
    threshold, enabled = gc.get_threshold(), gc.isenabled()
    old = [_Request() for _ in range(1000)]
    gc.collect()  # promotes them (still reachable) to the oldest generation
    alive = [weakref.ref(item) for item in old]
    del old
    forced = mcts_bot._GC_PRESEARCH[2]
    gc.enable()
    gc.set_threshold(700, 2, 2)  # a full collection is overdue after 2 * 10 gen-1 collections
    try:
        for decide in _fast_decisions(150):
            decide()
            if not any(ref() is not None for ref in alive):
                break
    finally:
        gc.set_threshold(*threshold)
        if not enabled:
            gc.disable()
    assert not any(ref() is not None for ref in alive)
    assert mcts_bot._GC_PRESEARCH[2] > forced
    assert gc.isenabled() == enabled


def test_request_cycles_that_outlive_a_decision_are_reclaimed() -> None:
    # The reviewer's case: each decision keeps one request cycle alive, so it survives the
    # young collection on resume, and is dropped afterwards.
    threshold, enabled = gc.get_threshold(), gc.isenabled()
    refs = []
    gc.enable()
    gc.set_threshold(700, 2, 2)
    try:
        for decide in _fast_decisions(120):
            request = _Request()
            refs.append(weakref.ref(request))
            decide()
            del request
    finally:
        gc.set_threshold(*threshold)
        if not enabled:
            gc.disable()
    survivors = sum(ref() is not None for ref in refs)
    # Only the most recent few can still wait for their generation's next collection.
    assert survivors <= 30, survivors


def test_a_gc_callback_may_start_a_timed_decision_while_collection_resumes() -> None:
    # The resume collection runs outside the pause lock, so a callback that decides (an
    # observer, a host hook) can neither deadlock nor leave collection disabled.
    nested: list[bool] = []
    state = trade_heavy_state()

    def callback(phase: str, info: dict) -> None:
        if phase == "start" and not nested and mcts_bot._GC_PAUSES == 0 and not gc.isenabled():
            nested.append(True)
            _choose(_bot(), state, deadline=mcts_bot.time.perf_counter() + 0.02)

    gc.callbacks.append(callback)
    errors: list[BaseException] = []

    def run() -> None:
        try:
            _choose(_bot(), state, deadline=mcts_bot.time.perf_counter() + 0.05)
        except BaseException as exc:  # pragma: no cover - reported below
            errors.append(exc)

    try:
        worker = threading.Thread(target=run, daemon=True)
        worker.start()
        worker.join(60)
        assert not worker.is_alive(), "deadlocked"
    finally:
        gc.callbacks.remove(callback)
    assert not errors
    assert nested == [True]
    assert gc.isenabled() and mcts_bot._GC_PAUSES == 0 and not mcts_bot._GC_RESTORE


class _InterruptingGC:
    """The gc module, except that one kind of collection raises KeyboardInterrupt."""

    def __init__(self, generation: int) -> None:
        self.generation = generation

    def __getattr__(self, name: str):
        return getattr(gc, name)

    def collect(self, generation: int = 2) -> int:
        if generation == self.generation:
            raise KeyboardInterrupt
        return gc.collect(generation)


def test_an_interrupted_resume_collection_still_reenables_collection(monkeypatch) -> None:
    monkeypatch.setattr(mcts_bot, "gc", _InterruptingGC(0))
    with pytest.raises(KeyboardInterrupt):
        _choose(_bot(), trade_heavy_state(), deadline=mcts_bot.time.perf_counter() + 0.05)
    assert gc.isenabled() and mcts_bot._GC_PAUSES == 0 and not mcts_bot._GC_RESTORE


def test_an_interrupted_presearch_collection_still_reenables_collection(monkeypatch) -> None:
    monkeypatch.setattr(mcts_bot, "_due_older_generation", lambda: 2)
    monkeypatch.setattr(mcts_bot, "gc", _InterruptingGC(2))
    with pytest.raises(KeyboardInterrupt):
        _choose(_bot(), trade_heavy_state(), deadline=mcts_bot.time.perf_counter() + 0.05)
    assert gc.isenabled() and mcts_bot._GC_PAUSES == 0 and not mcts_bot._GC_RESTORE


def test_releasing_the_previous_tree_counts_against_the_budget(monkeypatch) -> None:
    # The release happens after the decision's clock starts: it is timed and budgeted.
    class SlowToFree:
        def __del__(self) -> None:
            clock.now += 0.3

    with _fake_clock(monkeypatch) as clock:
        bot = _bot()
        bot.last_search_root = SlowToFree()
        start = clock.now
        _choose(bot, trade_heavy_state(), deadline=start + 1.0)
        info = bot.last_decision_info()
    assert info["elapsed_s"] >= 0.3
    assert info["budget_s"] == pytest.approx(1.0, abs=0.01)
    assert info["overshoot_s"] == 0.0
