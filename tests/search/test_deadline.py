"""T2.9: per-move deadline mechanism for MCTSBot."""

from __future__ import annotations

import random
import time

import pytest
from search_fixtures import many_actions_state, trade_heavy_state

from catan_bots.mcts_bot import DEFAULT_WEIGHTS, MCTSBot
from catan_engine.rules import get_legal_actions, is_legal_action
from catan_engine.simulator import run_game
from catan_engine.state import GameConfig


def _bot(**kwargs) -> MCTSBot:
    return MCTSBot(use_value_network=False, weights=DEFAULT_WEIGHTS, **kwargs)


def _choose(bot: MCTSBot, state, **kwargs):
    return bot.choose_action({"player_id": state.current_player, "_state": state}, get_legal_actions(state), random.Random(0), **kwargs)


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
    state = many_actions_state()
    bot = _bot(time_budget_s=budget)
    started = time.monotonic()
    action = _choose(bot, state)
    elapsed = time.monotonic() - started
    assert is_legal_action(state, action)
    info = bot.last_decision_info()
    assert info["mode"] == "deadline" and info["stopped_by_deadline"]
    assert elapsed <= budget
    assert info["overshoot_s"] == 0.0
    assert bot.deadline_stats["MAIN"]["decisions"] == 1


def test_caller_deadline_overrides_time_budget() -> None:
    state = many_actions_state()
    bot = _bot(time_budget_s=30.0)
    started = time.monotonic()
    _choose(bot, state, deadline=started + 0.1)
    assert time.monotonic() - started <= 0.1
    assert bot.last_decision_info()["budget_s"] <= 0.1


def test_expired_deadline_returns_the_legal_fallback_and_reports_overshoot() -> None:
    state = trade_heavy_state()
    legal = get_legal_actions(state)
    bot = _bot()
    action = bot.choose_action({"player_id": 0, "_state": state}, legal, random.Random(0), deadline=time.monotonic() - 0.5)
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
        started = time.monotonic()
        action = self.bot.choose_action(observation, legal_actions, rng)
        if len(legal_actions) > 1:
            self.elapsed.append(time.monotonic() - started)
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
    assert p95 <= budget
    for seat in seats:
        assert seat.bot.deadline_stats, "overshoot stats are reported by phase"
        for stats in seat.bot.deadline_stats.values():
            assert {"decisions", "overshoots", "max_overshoot_s", "total_overshoot_s", "max_elapsed_s"} <= set(stats)
