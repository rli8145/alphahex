"""T2.9: per-move deadline mechanism for MCTSBot."""

from __future__ import annotations

import random
import time

import pytest
from search_fixtures import many_actions_state, trade_heavy_state, winning_road_state

from catan_bots.mcts_bot import DEFAULT_WEIGHTS, MCTSBot
from catan_engine.observation import create_observation
from catan_engine.rules import apply_action, get_legal_actions, is_legal_action
from catan_engine.simulator import run_game
from catan_engine.state import GameConfig


# Wall-clock tolerance for checks measured outside the bot (scheduling noise, call
# overhead). The bot's own overshoot is checked separately against a tighter bound.
_TOLERANCE_S = 0.03


def _bot(**kwargs) -> MCTSBot:
    return MCTSBot(use_value_network=False, weights=DEFAULT_WEIGHTS, **kwargs)


def _choose(bot: MCTSBot, state, **kwargs):
    return bot.choose_action(create_observation(state, state.current_player), get_legal_actions(state), random.Random(0), **kwargs)


def test_fixed_iteration_mode_is_the_default() -> None:
    state = trade_heavy_state()
    plain, explicit = _bot(), _bot()
    assert plain.time_budget_s is None
    assert _choose(plain, state) == _choose(explicit, state, deadline=None)
    info = plain.last_decision_info()
    assert info["mode"] == "fixed" and info["budget_s"] is None and info["overshoot_s"] is None
    assert info["iterations"] == 4 and not info["stopped_by_deadline"]
    assert plain.deadline_stats == {}


@pytest.mark.parametrize("budget", [0.05, 0.25])
def test_time_budget_is_respected_on_a_large_position(budget: float) -> None:
    # A busy machine can stall one try. A bot that ignores its budget overruns in all of them.
    state = many_actions_state()
    overruns = []
    for _ in range(3):
        bot = _bot(time_budget_s=budget)
        started = time.perf_counter()
        action = _choose(bot, state)
        elapsed = time.perf_counter() - started
        assert is_legal_action(state, action)
        info = bot.last_decision_info()
        assert info["mode"] == "deadline" and info["stopped_by_deadline"]
        assert bot.deadline_stats["MAIN"]["decisions"] == 1
        overruns.append((elapsed - budget, info["overshoot_s"]))
        if elapsed <= budget + _TOLERANCE_S and info["overshoot_s"] <= 0.02:
            return
    pytest.fail(f"over budget in every try (seconds outside, inside the bot): {overruns}")


def test_caller_deadline_overrides_time_budget() -> None:
    # Semantics, not wall-clock precision (that assertion flaked under machine load): the
    # caller's 0.1 s deadline replaces the 30 s budget, so the search stops on the deadline
    # and returns in a small fraction of the budget.
    state = many_actions_state()
    bot = _bot(time_budget_s=30.0)
    started = time.perf_counter()
    _choose(bot, state, deadline=started + 0.1)
    elapsed = time.perf_counter() - started
    info = bot.last_decision_info()
    assert info["mode"] == "deadline"
    assert info["budget_s"] <= 0.1
    assert info["stopped_by_deadline"]
    assert elapsed < 5.0  # far below the 30 s time budget, whatever the load


def test_expired_deadline_returns_the_legal_fallback_and_reports_overshoot() -> None:
    state = trade_heavy_state()
    legal = get_legal_actions(state)
    bot = _bot()
    action = bot.choose_action(create_observation(state, 0), legal, random.Random(0), deadline=time.perf_counter() - 0.5)
    assert action == legal[0]
    info = bot.last_decision_info()
    assert info["stopped_by_deadline"] and info["overshoot_s"] >= 0.5
    assert bot.deadline_stats["MAIN"]["overshoots"] == 1
    assert bot.deadline_stats["MAIN"]["max_overshoot_s"] >= 0.5


def test_longer_budget_runs_more_iterations() -> None:
    state = trade_heavy_state()
    short, long = _bot(time_budget_s=0.15), _bot(time_budget_s=0.6)
    _choose(short, state)
    _choose(long, state)
    assert long.last_decision_info()["iterations"] > short.last_decision_info()["iterations"]


class _TimedDecisions:
    """Wraps a bot to record per-decision wall time for multi-action decisions."""

    def __init__(self, bot: MCTSBot) -> None:
        self.bot = bot
        self.elapsed: list[float] = []

    def choose_action(self, observation, legal_actions, rng):
        started = time.perf_counter()
        action = self.bot.choose_action(observation, legal_actions, rng)
        if len(legal_actions) > 1:
            self.elapsed.append(time.perf_counter() - started)
        return action


def test_full_game_under_a_deadline_keeps_p95_within_budget() -> None:
    # CI-sized version of the T2.9 acceptance run (the 1.5 s run is in the PR evidence).
    budget = 0.1
    seats = [_TimedDecisions(_bot(time_budget_s=budget)), _TimedDecisions(_bot(time_budget_s=budget))]
    result = run_game(seats[0], seats[1], config=GameConfig(target_vp=5), seed=0, save_replay_file=False)
    assert result["winner"] in (0, 1)
    assert result["illegal_action_count"] == 0 and result["crash_count"] == 0
    elapsed = sorted(t for seat in seats for t in seat.elapsed)
    assert elapsed
    p95 = elapsed[int(0.95 * (len(elapsed) - 1))]
    assert p95 <= budget + 0.01
    for seat in seats:
        assert seat.bot.deadline_stats, "overshoot stats are reported by phase"
        for stats in seat.bot.deadline_stats.values():
            assert {"decisions", "overshoots", "max_overshoot_s", "total_overshoot_s", "max_elapsed_s"} <= set(stats)


def test_concurrent_calls_on_one_bot_keep_their_own_progress() -> None:
    # Regression: fallback/partial root lived on the bot, so an interleaved call could
    # return another call's (setup) action in MAIN.
    import threading

    from catan_engine.state import initialize_game

    bot = _bot(time_budget_s=0.15)
    states = {"setup": initialize_game(seed=0), "main": many_actions_state()}
    results: dict[str, list] = {name: [] for name in states}
    barrier = threading.Barrier(len(states))

    def play(name: str) -> None:
        state = states[name]
        legal = get_legal_actions(state)
        barrier.wait()
        for seed in range(4):
            observation = create_observation(state, state.current_player)
            results[name].append(bot.choose_action(observation, legal, random.Random(seed)))

    threads = [threading.Thread(target=play, args=(name,)) for name in states]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    for name, state in states.items():
        assert len(results[name]) == 4
        assert all(is_legal_action(state, action) for action in results[name]), name


def test_proven_root_win_is_played_under_a_tight_deadline() -> None:
    state, _edge = winning_road_state()
    bot = _bot(time_budget_s=0.03)
    action = _choose(bot, state)
    assert apply_action(state, action).winner == 0


def test_timed_calls_never_reload_the_model() -> None:
    # Review case: a 200 ms reload inside a 50 ms move took 242 ms with 0 overshoot
    # reported. Timed calls pin the model; the caller-observed time stays in budget.
    state = trade_heavy_state()
    for kwargs in ({"time_budget_s": 0.05}, {}):
        bot = _bot(**kwargs)
        reloads = []
        bot._refresh_value_network = lambda: (reloads.append(1), time.sleep(0.2))
        legal = get_legal_actions(state)
        started = time.perf_counter()
        deadline = None if kwargs else started + 0.05
        action = bot.choose_action(create_observation(state, 0), legal, random.Random(0), deadline=deadline)
        elapsed = time.perf_counter() - started
        assert action in legal
        assert reloads == []
        assert elapsed <= 0.05 + _TOLERANCE_S
    # Fixed-iteration mode still hot-reloads before deciding.
    fixed = _bot()
    reloads = []
    fixed._refresh_value_network = lambda: reloads.append(1)
    _choose(fixed, state)
    assert reloads == [1]


def test_decision_info_marks_proven_wins() -> None:
    state, _edge = winning_road_state()
    bot = _bot(time_budget_s=0.05)
    _choose(bot, state)
    assert bot.last_decision_info()["proven_win"] is True
    _choose(bot, trade_heavy_state())
    assert bot.last_decision_info()["proven_win"] is False


def test_decision_info_is_one_consistent_snapshot_under_concurrency() -> None:
    import threading

    from catan_engine.state import initialize_game

    bot = _bot(time_budget_s=0.08)
    states = {"SETUP_SETTLEMENT": initialize_game(seed=0), "MAIN": many_actions_state()}
    problems: list = []
    barrier = threading.Barrier(len(states))

    def play(state) -> None:
        legal = get_legal_actions(state)
        barrier.wait()
        for seed in range(4):
            bot.choose_action(create_observation(state, state.current_player), legal, random.Random(seed))
            info = bot.last_decision_info()
            labels = list(info["policy_distribution"] or {})
            placing = [label.startswith("PLACE_SETTLEMENT") for label in labels]
            if info["phase"] == "SETUP_SETTLEMENT" and not all(placing):
                problems.append(info)
            if info["phase"] == "MAIN" and any(placing):
                problems.append(info)
            if info["policy_target"] is not None and info["policy_target"] not in labels:
                problems.append(info)

    threads = [threading.Thread(target=play, args=(state,)) for state in states.values()]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert problems == []
    assert sum(stats["decisions"] for stats in bot.deadline_stats.values()) == 8


def test_bounded_top_k_matches_a_full_sort() -> None:
    from search_fixtures import discard_state

    from catan_bots.mcts_bot import _discard_cost, _top_by

    legal = get_legal_actions(discard_state())
    for limit in (1, 6, 40):
        assert _top_by(legal, _discard_cost, limit) == sorted(legal, key=_discard_cost)[:limit]
        assert _top_by(legal, _discard_cost, limit, reverse=True) == sorted(legal, key=_discard_cost, reverse=True)[:limit]


def _huge_discard_state():
    from search_fixtures import discard_state

    from catan_engine.resources import Resource

    state = discard_state()
    state.players[0].resources = {resource: 19 for resource in Resource}  # 95 cards, discard 47
    return state


def test_discard_nodes_stream_bundles_with_the_same_candidates() -> None:
    from search_fixtures import discard_state

    from catan_bots.mcts_bot import _candidates_with_priors

    state = discard_state()
    bot = _bot()
    streamed, chooser = bot._expansion_candidates(state, 1, random.Random(0))
    listed = _candidates_with_priors(state, 0, get_legal_actions(state), 6, DEFAULT_WEIGHTS, None, random.Random(0))
    assert chooser == 0
    assert streamed == listed


def test_huge_discard_ranking_stops_at_the_deadline() -> None:
    from catan_bots.mcts_bot import _SEARCH_DEADLINE, _DeadlineReached, _discard_cost, _top_by
    from catan_engine.rules import iter_discard_actions

    state = _huge_discard_state()
    token = _SEARCH_DEADLINE.set(time.perf_counter() + 0.02)
    started = time.perf_counter()
    try:
        with pytest.raises(_DeadlineReached):
            _top_by(iter_discard_actions(state), _discard_cost, 6)
    finally:
        _SEARCH_DEADLINE.reset(token)
    assert time.perf_counter() - started <= 0.02 + _TOLERANCE_S


@pytest.fixture(scope="module")
def huge_discard():
    state = _huge_discard_state()
    return state, get_legal_actions(state)  # ~96k discard bundles (built once)


@pytest.mark.parametrize("budget", [None, 0.05])
def test_huge_discard_returns_fast_and_reports_true_time(huge_discard, budget) -> None:
    # Review case: an expired deadline on a 95,875-action discard took 1.11 s to return
    # while telemetry said ~15 us (an O(n) action map ran after timing was recorded).
    state, legal = huge_discard
    assert len(legal) > 90_000
    bot = _bot()
    started = time.perf_counter()
    deadline = started - 0.01 if budget is None else started + budget
    action = bot.choose_action(create_observation(state, 0), legal, random.Random(0), deadline=deadline)
    measured = time.perf_counter() - started
    assert action is legal[0] or action in legal
    limit = 0.02 if budget is None else budget
    assert measured <= limit + _TOLERANCE_S
    info = bot.last_decision_info()
    assert info["stopped_by_deadline"]
    assert info["elapsed_s"] <= measured and measured - info["elapsed_s"] <= 0.005  # telemetry is real time
