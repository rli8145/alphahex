"""Pin pass-1 engine behavior with fixtures that must never depend on mutable bots.

The decision fixtures use the frozen legacy bot at a fixed simulation budget.
The game fixtures use a seeded uniform driver over ordered legal actions.
Both were recorded on dev at 6445d85 and match its pass-1 parent, 033022d.
"""

import json
from hashlib import sha256
from pathlib import Path
from random import Random

import pytest

from bench_performance import fixed_simulation_legacy_bot, fixtures
from catan_engine.actions import Phase, action_key
from catan_engine.chance import SeededChance
from catan_engine.replay import state_digest
from catan_engine.rules import apply_action, get_legal_actions
from catan_engine.state import GameConfig, initialize_game


FIXTURE_VERSION = 2
DECISIONS_FIXTURE = Path(__file__).with_name("perf_pass_1_decisions.json")
GAMES_FIXTURE = Path(__file__).with_name("perf_pass_1_games.json")


def record_decisions(seed):
    bot = fixed_simulation_legacy_bot()
    decisions = {}
    for name, state, _ in fixtures(seed):
        legal = get_legal_actions(state)
        observation = {"player_id": state.current_player, "_state": state}
        action = bot.choose_action(observation, legal, Random(seed))
        decisions[name] = len(legal), action_key(action)
    # Convert tuples to the fixture's JSON arrays.
    return json.loads(json.dumps(decisions))


@pytest.mark.parametrize("seed", range(4))
def test_legacy_decisions_match_pass_1(seed):
    baseline = json.loads(DECISIONS_FIXTURE.read_text(encoding="utf-8"))
    assert baseline["version"] == FIXTURE_VERSION
    assert record_decisions(seed) == baseline["seeds"][str(seed)]


def record_game(seed):
    """Play to 10 VP and hash decisions, ordered legal sets, and state snapshots."""
    state = initialize_game(GameConfig(target_vp=10), seed=seed)
    chance = SeededChance(seed)
    rng = Random(seed)
    actions = []
    legal_digest = sha256()
    checkpoints = [state_digest(state)]
    for ply in range(1, 2501):
        legal = get_legal_actions(state)
        legal_keys = [action_key(action) for action in legal]
        legal_digest.update(json.dumps(legal_keys, separators=(",", ":")).encode() + b"\n")
        index = rng.randrange(len(legal))
        actions.append(legal_keys[index])
        state = apply_action(state, legal[index], chance=chance)
        if state.phase == Phase.GAME_OVER:
            return {
                "winner": state.winner,
                "plies": ply,
                "turns": state.turn_number,
                "actions_sha256": sha256(json.dumps(actions, separators=(",", ":")).encode()).hexdigest(),
                "legal_actions_sha256": legal_digest.hexdigest(),
                "checkpoints_sha256": sha256("".join(checkpoints).encode()).hexdigest(),
                "final_state_sha256": state_digest(state),
            }
        if ply % 100 == 0:
            checkpoints.append(state_digest(state))
    raise AssertionError(f"engine game {seed} hit the ply cap")


# Keep two seeds in the quick suite and run the other seven with the slow tests.
@pytest.mark.parametrize("seed", [seed if seed < 2 else pytest.param(seed, marks=pytest.mark.slow) for seed in range(9)])
def test_seeded_engine_games_match_pass_1(seed):
    baseline = json.loads(GAMES_FIXTURE.read_text(encoding="utf-8"))
    assert baseline["version"] == FIXTURE_VERSION
    assert record_game(seed) == baseline["seeds"][str(seed)]
