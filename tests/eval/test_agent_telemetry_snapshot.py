"""Cross-lane (search T3.6): an agent's decision telemetry is its own snapshot."""

import random
import threading

import pytest

from catan_bots import mcts_bot
from catan_engine.actions import ActionType, Phase
from catan_engine.observation import create_observation
from catan_engine.rules import get_legal_actions
from catan_engine.state import initialize_game
from catan_eval import create_agent
from catan_eval.runner import play_game


def _decide(agent, seed):
    state = initialize_game(seed=seed)
    observation = create_observation(state, state.current_player)
    agent.choose_action(observation, get_legal_actions(state), random.Random(seed))
    return observation, get_legal_actions(state)


def test_snapshot_survives_later_decisions_on_the_bot():
    agent = create_agent("heuristic:it=4,d=1,b=3")
    _decide(agent, 0)
    first = agent.last_decision_info()
    assert first["root_child_visits"]
    # Another caller drives the same underlying bot: the agent's snapshot doesn't move.
    observation, legal = _decide(create_agent("heuristic:it=4,d=1,b=3"), 5)
    agent._search_bot.choose_action(observation, legal, random.Random(9))
    assert agent.last_decision_info() == first
    # Mutating a returned copy changes nothing either.
    agent.last_decision_info()["root_child_visits"].clear()
    assert agent.last_decision_info() == first


def test_two_agents_keep_separate_snapshots():
    agents = [create_agent("heuristic:it=4,d=1,b=3") for _ in range(2)]
    _decide(agents[0], 0)
    before = agents[0].last_decision_info()
    _decide(agents[1], 3)
    assert agents[0].last_decision_info() == before
    assert agents[1].last_decision_info() != before
    agents[1].reset(0)
    assert agents[1].last_decision_info() is None
    assert agents[0].last_decision_info() == before


def _roll_position():
    state = initialize_game(seed=0)
    state.phase = Phase.ROLL
    return create_observation(state, state.current_player), get_legal_actions(state)


def _setup_position():
    state = initialize_game(seed=0)
    return create_observation(state, state.current_player), get_legal_actions(state)


def _broken_telemetry(self):
    raise ValueError("telemetry exploded")


def test_a_telemetry_failure_keeps_the_action_and_surfaces_on_read(monkeypatch):
    agent = create_agent("heuristic:it=4,d=1,b=3")
    observation, legal = _setup_position()
    monkeypatch.setattr(mcts_bot.MCTSBot, "last_decision_info", _broken_telemetry)
    action = agent.choose_action(observation, legal, random.Random(0))
    assert action in legal
    with pytest.raises(RuntimeError, match="telemetry exploded"):
        agent.last_decision_info()
    monkeypatch.undo()
    agent.choose_action(observation, legal, random.Random(0))  # the next decision reports normally
    assert agent.last_decision_info()["phase"] == "SETUP_SETTLEMENT"


def test_runner_records_a_telemetry_error_instead_of_an_agent_crash(monkeypatch):
    monkeypatch.setattr(mcts_bot.MCTSBot, "last_decision_info", _broken_telemetry)
    seen = []
    result = play_game(
        ["heuristic:it=2,d=1,b=2", "random"], seed=3, max_actions=6, on_action=lambda state, action, info: seen.append(info)
    )
    assert result.failure is None and len(result.decisions) == 6
    errors = [decision.telemetry_error for decision in result.decisions if decision.seat == result.decisions[0].seat]
    assert errors and all("telemetry exploded" in error for error in errors)


def test_concurrent_calls_on_one_agent_keep_their_own_telemetry():
    """A paused call (decided, telemetry not yet read) and a call that runs meanwhile on
    another thread each get the telemetry of their own decision."""
    agent = create_agent("heuristic:it=4,d=1,b=3")
    original, main = agent._choose, threading.current_thread()
    decided, release = threading.Event(), threading.Event()

    def pausing(*args, **kwargs):
        action = original(*args, **kwargs)
        if threading.current_thread() is not main:
            decided.set()
            assert release.wait(30)
        return action

    agent._choose = pausing
    results = {}

    def setup_decision():
        observation, legal = _setup_position()
        action = agent.choose_action(observation, legal, random.Random(0))
        results["setup"] = (action, agent.last_decision_info())

    worker = threading.Thread(target=setup_decision)
    worker.start()
    assert decided.wait(30)
    observation, legal = _roll_position()
    assert agent.choose_action(observation, legal, random.Random(0)).type == ActionType.ROLL_DICE
    assert agent.last_decision_info()["phase"] == "ROLL"
    release.set()
    worker.join(30)
    action, info = results["setup"]
    assert action.type == ActionType.PLACE_SETTLEMENT and info["phase"] == "SETUP_SETTLEMENT"
    assert info["root_child_visits"]
    assert agent.last_decision_info()["phase"] == "ROLL"  # this thread's decision is untouched
