import pytest

from catan_bots import train_mcts_nn
from catan_bots.mcts_bot import DEFAULT_WEIGHTS
from catan_bots.train_mcts import evaluate_candidate
from catan_bots.train_mcts_nn import collect_game_examples
from catan_bots.value_network import FEATURE_NAMES, ValueNetwork


def test_trainer_preserves_examples_and_policy_distributions(monkeypatch):
    network = ValueNetwork.from_dict({
        "input_size": len(FEATURE_NAMES),
        "hidden_size": 1,
        "hidden_weights": [[0.0] * len(FEATURE_NAMES)],
        "hidden_bias": [0.0],
        "output_weights": [0.0],
        "output_bias": 0.0,
    })
    def unexpected_serialization(self):
        pytest.fail("trainer games should borrow the in-memory network without serializing it")

    monkeypatch.setattr(ValueNetwork, "to_dict", unexpected_serialization)
    game = collect_game_examples(seed=0, network=network, iterations=1, rollout_depth=1, branch_limit=2, max_turns=1)
    assert game.winner is None and game.illegal_actions == game.crashes == 0
    assert game.examples and len(game.examples) == len(game.policy_distributions)
    for (features, value, target), distribution in zip(game.examples, game.policy_distributions, strict=True):
        assert len(features) == len(FEATURE_NAMES)
        assert 0 <= value <= 1
        if distribution:
            assert target == max(distribution, key=distribution.get)
            assert sum(distribution.values()) == pytest.approx(1.0)
    assert any(game.policy_distributions)


def test_weight_trainer_scores_caps_as_draws():
    result = evaluate_candidate(
        DEFAULT_WEIGHTS, DEFAULT_WEIGHTS,
        games=1, seed=0, iterations=1, rollout_depth=1, branch_limit=2, max_turns=0,
    )
    assert result.draws == 1 and result.wins == result.losses == result.crashes == result.illegal_actions == 0


def test_failed_self_play_discards_already_recorded_examples(monkeypatch):
    class FailingAgent:
        def choose_action(self, observation, actions, rng):
            if observation["_state"].action_log:
                raise RuntimeError("failure after one successful decision")
            return actions[0]

    network = object()
    extracted = []
    monkeypatch.setattr(train_mcts_nn, "create_agent", lambda spec, **options: FailingAgent())
    monkeypatch.setattr(train_mcts_nn, "extract_state_features", lambda state, seat: extracted.append(seat) or [])
    game = collect_game_examples(seed=0, network=network, iterations=1, rollout_depth=1, branch_limit=2, max_turns=1)
    assert len(extracted) == 1
    assert game.crashes == 1
    assert game.examples == game.policy_distributions == []
