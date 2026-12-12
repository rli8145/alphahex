"""T3.6: the per-decision analysis payload (contract and builder)."""

import json
import math
import random
import threading
from typing import get_args, get_type_hints

import pytest
from search_fixtures import many_actions_state

from catan_bots.mcts_bot import DEFAULT_WEIGHTS, MCTSBot
from catan_bots.search import analysis
from catan_bots.search.analysis import (
    DECISION_ANALYSIS_VERSION,
    SEARCH_KEYS,
    AnalysisAgent,
    AnalysisCandidate,
    DecisionAnalysis,
    decision_analysis,
)
from catan_engine.actions import Action, ActionType, Phase, canonicalize_action
from catan_engine.observation import create_observation
from catan_engine.rules import get_legal_actions
from catan_engine.state import GameConfig, initialize_game


def test_decision_analysis_contract():
    assert DECISION_ANALYSIS_VERSION == 1
    hints = get_type_hints(DecisionAnalysis)
    assert DecisionAnalysis.__total__ is True  # every key is always present (null when unreported)
    assert hints["candidates"] == list[AnalysisCandidate] | None
    assert hints["agent"] is AnalysisAgent
    assert set(get_type_hints(AnalysisAgent)) == {"spec", "registry_version", "model_digest"}
    # Q is a search estimate, never a win probability.
    assert set(get_type_hints(AnalysisCandidate)) == {"action", "visits", "prior", "search_estimate"}
    assert not any("win" in key and "prob" in key for key in hints)
    assert set(SEARCH_KEYS) <= set(hints)
    assert "never a win probability" in (analysis.__doc__ or "")
    # Why search fields are (not) filled, and the spectator-only rule.
    assert get_args(hints["search_detail"]) == ("searched", "shortcut", "unavailable", "not_search")
    assert "Spectator-only" in (analysis.__doc__ or "")


_IDENTITY = {"spec": "mcts:x=1", "registry_version": 6, "model_digest": "abc", "name": "mcts", "config": {"iterations": 8}}


def _bot(**kwargs) -> MCTSBot:
    settings = {"iterations": 8, "rollout_depth": 1, "branch_limit": 4, "weights": DEFAULT_WEIGHTS, "use_value_network": False}
    return MCTSBot(**{**settings, **kwargs})


def _analyse(bot, state, seed=0):
    observation = create_observation(state, state.current_player)
    action = bot.choose_action(observation, get_legal_actions(state), random.Random(seed))
    info = bot.last_decision_info()
    analysis = decision_analysis(
        _IDENTITY, action, info, telemetry_version=3, ply=len(state.action_log),
        seat=state.current_player, phase=state.phase.name, elapsed_s=0.25,
    )
    return action, info, analysis


def test_searched_decision_reports_candidates_with_search_estimates():
    action, info, analysis = _analyse(_bot(), many_actions_state())
    assert set(analysis) == set(get_type_hints(DecisionAnalysis))
    assert json.loads(json.dumps(analysis)) == analysis
    assert analysis["agent"] == {"spec": "mcts:x=1", "registry_version": 6, "model_digest": "abc"}
    assert analysis["action"] == canonicalize_action(action).to_dict()
    assert analysis["search_detail"] == "searched" and analysis["searched"] is True and analysis["phase"] == "MAIN"
    candidates = analysis["candidates"]
    assert [item["action"] for item in candidates] == [item["action"] for item in info["root_child_visits"]]
    assert analysis["action"] in [item["action"] for item in candidates]
    assert sum(item["visits"] for item in candidates) == analysis["iterations"] == 8
    assert all(0.0 <= item["search_estimate"] <= 1.0 for item in candidates)  # MAIN: all evaluated
    assert sum(item["prior"] for item in candidates) == pytest.approx(1.0)
    for key in ("root_coverage", "max_depth", "mean_depth"):
        assert analysis[key] == info[key]
    assert analysis["mode"] == "fixed" and analysis["budget_s"] is None
    assert analysis["stopped_by_deadline"] is False and analysis["elapsed_s"] == 0.25


def test_lazy_root_reports_unexpanded_candidates_without_an_estimate():
    state = initialize_game(GameConfig(starting_player=0), seed=0)  # setup: lazily expanded root
    _, _, analysis = _analyse(_bot(iterations=2, branch_limit=10), state)  # setup budget: 12 iterations
    candidates = analysis["candidates"]
    assert len(candidates) > 2
    unexpanded = [item for item in candidates if item["visits"] == 0]
    assert unexpanded and all(item["search_estimate"] is None for item in unexpanded)
    assert all(item["search_estimate"] is not None for item in candidates if item["visits"] > 0)


def test_shortcut_decision_has_null_search_fields():
    state = initialize_game(GameConfig(starting_player=0), seed=0)
    state.phase = Phase.ROLL
    _, _, analysis = _analyse(_bot(), state)
    assert analysis["search_detail"] == "shortcut" and analysis["searched"] is False
    assert all(analysis[key] is None for key in SEARCH_KEYS)
    assert analysis["iterations"] == 0 and analysis["mode"] == "fixed"
    assert analysis["action"] == Action(ActionType.ROLL_DICE, 0).to_dict()


def test_non_search_agent_payload():
    """Agents without telemetry (random, greedy, lookahead): identity, action and timing only."""
    action = Action(ActionType.PLAY_YEAR_OF_PLENTY, 1, {"resources": ["ORE", "BRICK"]})
    identity = {"spec": "greedy", "registry_version": 6, "model_digest": None, "config": {"weights": {}}}
    analysis = decision_analysis(identity, action, None, telemetry_version=3, ply=7, seat=1, phase="MAIN", elapsed_s=0.1)
    assert analysis["search_detail"] == "not_search" and analysis["searched"] is False
    assert all(analysis[key] is None for key in (*SEARCH_KEYS, "iterations", "mode", "budget_s", "stopped_by_deadline"))
    assert analysis["agent"] == {"spec": "greedy", "registry_version": 6, "model_digest": None} and analysis["ply"] == 7 and analysis["seat"] == 1
    assert analysis["action"]["payload"]["resources"] == ["BRICK", "ORE"]  # canonical pair order


def test_malformed_telemetry_degrades_to_null():
    action = Action(ActionType.END_TURN, 0)
    info = {"root_child_visits": [{"action": {}, "visits": 1}], "iterations": True, "mode": 3, "root_coverage": 1.0}
    analysis = decision_analysis(_IDENTITY, action, info, telemetry_version=3, ply=0, seat=0, phase=None, elapsed_s=0.0)
    assert analysis["search_detail"] == "unavailable" and analysis["root_coverage"] is None
    assert analysis["iterations"] is None and analysis["mode"] is None


def _candidate(**overrides):
    return {"action": Action(ActionType.END_TURN, 0).to_dict(), "visits": 1, "prior": 0.5, "search_estimate": 0.5, **overrides}


@pytest.mark.parametrize(
    "bad",
    [{"visits": -1}, {"prior": -2.0}, {"prior": 1.5}, {"search_estimate": 1.2}, {"search_estimate": math.nan}, {"prior": math.inf}],
)
def test_out_of_contract_numbers_make_the_detail_unavailable(bad):
    info = {"root_child_visits": [_candidate(), _candidate(**bad)], "iterations": 2, "mean_depth": math.nan}
    action = Action(ActionType.END_TURN, 0)
    analysis = decision_analysis(_IDENTITY, action, info, telemetry_version=3, ply=0, seat=0, phase="MAIN", elapsed_s=0.0)
    assert analysis["search_detail"] == "unavailable" and analysis["candidates"] is None
    good = decision_analysis(
        _IDENTITY, action, {**info, "root_child_visits": [_candidate()]}, telemetry_version=3, ply=0, seat=0, phase="MAIN", elapsed_s=0.0
    )
    assert good["searched"] is True and good["mean_depth"] is None  # NaN is never passed on


def test_search_without_detailed_telemetry_is_unavailable_not_a_shortcut():
    """The frozen legacy agent reports only a policy; a failed read reports nothing."""
    action = Action(ActionType.END_TURN, 0)
    for info in ({"policy_distribution": {"END_TURN": 1.0}}, None):
        analysis = decision_analysis(_IDENTITY, action, info, telemetry_version=3, ply=0, seat=0, phase="MAIN", elapsed_s=0.0)
        assert analysis["search_detail"] == "unavailable" and analysis["searched"] is False


def test_a_publish_failure_keeps_the_action_and_raises_on_read(monkeypatch):
    bot = _bot()
    state = many_actions_state()
    observation, legal = create_observation(state, state.current_player), get_legal_actions(state)

    def broken(*args, **kwargs):
        raise ValueError("publish exploded")

    monkeypatch.setattr(bot, "_publish", broken)
    assert bot.choose_action(observation, legal, random.Random(0)) in legal
    with pytest.raises(RuntimeError, match="publish exploded"):
        bot.last_decision_info()
    monkeypatch.undo()
    bot.choose_action(observation, legal, random.Random(0))
    assert bot.last_decision_info()["phase"] == "MAIN"


def test_concurrent_decisions_on_one_bot_keep_their_own_snapshots():
    """A call paused right after publishing, and a call that runs meanwhile on another
    thread, each read their own decision's snapshot."""
    bot = _bot()
    original, main = bot._publish, threading.current_thread()
    published, release = threading.Event(), threading.Event()

    def pausing(*args, **kwargs):
        original(*args, **kwargs)
        if threading.current_thread() is not main:
            published.set()
            assert release.wait(30)

    bot._publish = pausing
    results = {}

    def main_phase_decision():
        state = many_actions_state()
        action = bot.choose_action(create_observation(state, state.current_player), get_legal_actions(state), random.Random(0))
        results["main"] = (action, bot.last_decision_info())

    worker = threading.Thread(target=main_phase_decision)
    worker.start()
    assert published.wait(30)
    state = initialize_game(GameConfig(starting_player=0), seed=0)
    state.phase = Phase.ROLL
    assert bot.choose_action(create_observation(state, 0), get_legal_actions(state), random.Random(0)).type == ActionType.ROLL_DICE
    assert bot.last_decision_info()["phase"] == "ROLL"
    release.set()
    worker.join(30)
    action, info = results["main"]
    assert info["phase"] == "MAIN" and info["root_child_visits"]
    assert canonicalize_action(action).to_dict() in [item["action"] for item in info["root_child_visits"]]
    assert bot.last_decision_info()["phase"] == "ROLL"


def test_bot_snapshots_are_isolated_between_bots_and_decisions():
    bots = [_bot(), _bot()]
    _analyse(bots[0], many_actions_state())
    first = bots[0].last_decision_info()
    state = initialize_game(GameConfig(starting_player=0), seed=0)
    _analyse(bots[1], state)
    assert bots[0].last_decision_info() == first  # another bot's decision changes nothing
    bots[0].last_decision_info()["root_child_visits"][0]["visits"] = -1  # nor does mutating a copy
    assert bots[0].last_decision_info() == first
    for bot in bots:
        assert not hasattr(bot, "last_policy_distribution") and not hasattr(bot, "last_policy_target")


def test_expired_deadline_reports_a_zero_budget_and_a_failed_call_clears_old_telemetry():
    import time

    state = many_actions_state()
    observation = create_observation(state, state.current_player)
    legal = get_legal_actions(state)
    bot = _bot()

    bot.choose_action(observation, legal, random.Random(0), deadline=time.perf_counter() - 1.0)
    info = bot.last_decision_info()
    assert info["mode"] == "deadline" and info["budget_s"] == 0.0

    with pytest.raises(ValueError):
        bot.choose_action({**observation, "_state": state}, legal, random.Random(0))
    assert bot.last_decision_info() is None
