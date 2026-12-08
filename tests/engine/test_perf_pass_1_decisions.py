"""Fixed-simulation MCTS choices and games recorded before the T2.7 engine changes."""

import json
from hashlib import sha256
from pathlib import Path
from random import Random

import pytest

from bench_performance import fixed_seed_game, fixed_simulation_bot, fixtures
from catan_engine import rules
from catan_engine.actions import action_key
from catan_engine.rules import get_legal_actions


FIXTURE = Path(__file__).with_name("perf_pass_1_decisions.json")
GAMES_FIXTURE = Path(__file__).with_name("perf_pass_1_games.json")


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


def record_game(seed):
    """Play a whole 10 VP game and digest every chosen action in order."""
    actions = []
    winner, plies, turns = fixed_seed_game(
        seed, target_vp=10, on_action=lambda action: actions.append(action_key(action))
    )
    digest = sha256(json.dumps(actions, separators=(",", ":")).encode()).hexdigest()
    return {"winner": winner, "plies": plies, "turns": turns, "actions_sha256": digest}


# Each game takes several seconds, so all but the first two are marked slow.
@pytest.mark.parametrize("seed", [seed if seed < 2 else pytest.param(seed, marks=pytest.mark.slow) for seed in range(9)])
def test_fixed_simulation_games_match_pass_1(seed, monkeypatch):
    monkeypatch.setattr(rules, "CHECK_FAST_PATH", False)  # play the production path
    baseline = json.loads(GAMES_FIXTURE.read_text(encoding="utf-8"))
    assert record_game(seed) == baseline["seeds"][str(seed)]
