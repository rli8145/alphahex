import pytest

from catan_bots.mcts_bot import DEFAULT_WEIGHTS
from catan_bots.train_mcts import evaluate_candidate
from catan_ml import self_play


def test_weight_trainer_scores_caps_as_draws():
    result = evaluate_candidate(
        DEFAULT_WEIGHTS, DEFAULT_WEIGHTS,
        games=1, seed=0, iterations=1, rollout_depth=1, branch_limit=2, max_turns=0,
    )
    assert result.draws == 1 and result.wins == result.losses == result.crashes == result.illegal_actions == 0


def test_failed_self_play_discards_already_recorded_examples(monkeypatch, tmp_path):
    class FailingAgent(self_play.Actor):
        def choose_action(self, observation, actions, rng):
            if seen:
                raise RuntimeError("failure after one successful decision")
            seen.append(observation)
            return super().choose_action(observation, actions, rng)

    seen = []
    monkeypatch.setattr(self_play, "Actor", FailingAgent)
    with pytest.raises(ValueError, match="failure after one"):
        self_play._generate((tmp_path, "train", 60000))
    assert len(seen) == 1
    assert not list(tmp_path.iterdir())
