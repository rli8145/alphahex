import pytest

from catan_engine import GameConfig, initialize_game
from catan_engine.observation import create_observation
from catan_eval.runner import play_game


def test_off_turn_continuation_preserves_the_chooser():
    obs = create_observation(initialize_game(GameConfig(starting_player=1), seed=17), 0)
    opts = dict(seats=["random", "random"], seed=5, max_actions=1, from_observation=obs)
    game = play_game(**opts)
    assert game.failure is None and game.decisions[0].seat == 1
    with pytest.raises(ValueError, match="replays"):
        play_game(**opts, record_replay=True)
