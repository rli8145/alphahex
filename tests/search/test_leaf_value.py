import random

import pytest

from catan_bots.mcts_bot import DEFAULT_WEIGHTS, MCTSBot, _reward
from catan_engine.observation import create_observation, observation_from_dict
from catan_engine.rules import get_legal_actions
from catan_engine.state import GameConfig, initialize_game


def test_optional_leaf_from_root_seat():
    state = initialize_game(GameConfig(starting_player=0), seed=3)
    seen = []

    def leaf(obs):
        seen.append(observation_from_dict(obs))
        return .75

    bot = MCTSBot(iterations=1, use_value_network=False, leaf_value=leaf)
    bot.choose_action(create_observation(state, 0), get_legal_actions(state), random.Random(0))
    assert len(seen) == bot.last_decision_info()["iterations"] > 0
    assert all(obs["player_id"] == 0 for obs in seen)
    base = _reward(state, 0, DEFAULT_WEIGHTS, None)
    assert _reward(state, 0, DEFAULT_WEIGHTS, None, leaf, .5) == pytest.approx((base + .75) / 2)
    with pytest.raises(ValueError, match="leaf value"):
        _reward(state, 0, DEFAULT_WEIGHTS, None, lambda _: float("nan"))
    state.winner = 1
    assert _reward(state, 0, DEFAULT_WEIGHTS, None, leaf) == 0
