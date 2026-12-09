from catan_engine.replay import StopReason
from catan_engine.state import initialize_game
from catan_eval.runner import GameResult, play_game


def test_capped_result_does_not_infer_winner_from_points():
    state = initialize_game(seed=0)
    result = GameResult(0, state, StopReason.TURN_CAP, (7, 3), (None, None))
    assert result.truncated
    assert result.winner is None


def test_result_without_access_metadata_leaves_both_seats_unknown():
    state = initialize_game(seed=0)
    result = GameResult(0, state, StopReason.TURN_CAP, (7, 3), (None, None))
    assert result.agent_observation_only == (None, None)


def test_runner_attests_to_registered_access_without_describing_agents():
    result = play_game(("legacy", "greedy"), seed=14, max_actions=0, describe_agents=False)
    assert result.agents == (None, None)
    assert result.agent_observation_only == (False, True)
