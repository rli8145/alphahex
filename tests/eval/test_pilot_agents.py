import random

import pytest

from catan_engine import GameConfig, get_legal_actions, initialize_game
from catan_engine.observation import create_observation
from catan_eval import create_agent as default_factory
from catan_eval.arena import create_agent


@pytest.mark.parametrize("name", ["policy", "value", "blend", "prior-mcts"])
def test_pilot_requires_exactly_one_checkpoint(name):
    with pytest.raises(ValueError, match="unknown agent"):
        default_factory(name + ":ckpt=model.json")
    for spec in (name, name + ":path=x", name + ":ckpt=x,sims=10"):
        with pytest.raises(ValueError, match="ckpt"):
            create_agent(spec)


@pytest.mark.parametrize("name", ["policy", "value", "blend", "prior-mcts"])
def test_pilot_pins_weights_and_uses_seat_observation(tmp_path, name):
    pytest.importorskip("torch")
    from catan_ml.observation_value import ObservationValueNetwork, save_observation_value
    from catan_ml.policy_model import PolicyNetwork, save_policy_model

    path = tmp_path / "weights.json"
    spec = f"{name}:ckpt={path}"

    def save():
        if name in ("policy", "prior-mcts"):
            save_policy_model(path, PolicyNetwork("scorer", 4))
        else:
            save_observation_value(path, ObservationValueNetwork(4))

    save()
    agent = create_agent(spec)
    identity = agent.describe()
    save()
    replacement = create_agent(spec).describe()
    assert identity["config"]["weights_digest"] != replacement["config"]["weights_digest"]
    assert identity["model_digest"] != replacement["model_digest"]
    assert agent.describe() == identity
    path.unlink()
    state = initialize_game(GameConfig(starting_player=0), seed=3)
    observation = create_observation(state, 0)
    actions = get_legal_actions(state)
    choice = agent.choose_action(observation, actions, random.Random(0))
    assert choice in actions
    assert choice == agent.choose_action(dict(observation, _state=object()), actions, random.Random(0))
    if name == "prior-mcts":
        assert agent.last_decision_info()["root_child_visits"]
