import pytest

from catan_eval.agents import CYCLE_AGENTS, TEMPERED_AGENTS, create_agent


def test_pinned_cycle_agents(tmp_path):
    pytest.importorskip("torch")
    from catan_ml.leaf import save_models, schema
    from catan_ml.observation_value import ObservationValueNetwork
    from catan_ml.policy_model import PolicyNetwork

    policy = PolicyNetwork("scorer", 4)
    value = ObservationValueNetwork(4, len(schema()["names"]))
    save_models(tmp_path, policy, value, {})
    agents = []
    for name in CYCLE_AGENTS:
        spec = f"{name}:ckpt={tmp_path / 'manifest.json'}"
        with pytest.raises(ValueError, match="unknown agent"):
            create_agent(spec)
        agents.append(create_agent(spec, allow_local_checkpoints=True))
    assert len({agent.describe()["model_digest"] for agent in agents}) == 3
    assert [agent.config["leaf_weight"] for agent in agents] == [1., .5, 0.]
    for old, name in zip(agents, TEMPERED_AGENTS, strict=True):
        spec = f"{name}:ckpt={tmp_path / 'manifest.json'}"
        with pytest.raises(ValueError, match="unknown agent"):
            create_agent(spec)
        new = create_agent(spec, allow_local_checkpoints=True)
        assert new.config["uniform_mix"] == .25 and "uniform_mix" not in old.config
        assert old.describe()["model_digest"] != new.describe()["model_digest"]
    pinned = agents[-1].describe()
    with (tmp_path / "policy.json").open("a") as stream:
        stream.write(" ")
    with pytest.raises(ValueError, match="manifest digest"):
        create_agent(spec, allow_local_checkpoints=True)
    assert agents[-1].describe() == pinned
