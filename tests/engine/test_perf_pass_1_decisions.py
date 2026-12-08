"""Fixed-simulation MCTS choices recorded before the T2.7 engine changes."""

import json
from pathlib import Path
from random import Random

import pytest

from bench_performance import fixed_simulation_bot, fixtures
from catan_engine.actions import action_key
from catan_engine.rules import get_legal_actions


FIXTURE = Path(__file__).with_name("perf_pass_1_decisions.json")


def record_decisions(seed):
    bot = fixed_simulation_bot()
    decisions = {}
    for name, state, _ in fixtures(seed):
        legal = get_legal_actions(state)
        observation = {"player_id": state.current_player, "_state": state}
        action = bot.choose_action(observation, legal, Random(seed))
        decisions[name] = len(legal), action_key(action)
    # Convert tuples to the fixture's JSON arrays.
    return json.loads(json.dumps(decisions))


@pytest.mark.parametrize("seed", range(4))
def test_fixed_simulation_decisions_match_pass_1(seed):
    baseline = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert record_decisions(seed) == baseline["seeds"][str(seed)]
