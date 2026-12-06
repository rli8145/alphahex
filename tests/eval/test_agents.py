import json
import os
import random
from functools import partial

import pytest

from catan_bots import available_bots, create_bot, mcts_bot, value_network
from catan_engine import Action, ActionType, GameConfig, apply_action, get_legal_actions, initialize_game, simulator
from catan_eval import AGENT_REGISTRY_VERSION, create_agent
from catan_eval import agents


def _play_short_game(agent):
    result = simulator.run_game(
        agent,
        create_agent("random"),
        config=GameConfig(target_vp=3, starting_player=0),
        seed=0,
        max_turns=2,
        save_replay_file=False,
    )
    assert any(action["action_type"] == "ROLL_DICE" for action in result["action_log"])
    assert result["illegal_action_count"] == result["crash_count"] == 0


@pytest.mark.parametrize("spec", ["random", "greedy", "heuristic:it=1,d=1,b=2", "mcts", "optimal"])
def test_agents_play_a_short_game(spec):
    _play_short_game(create_agent(spec))


def test_legacy_plays_a_short_game():
    if "legacy" not in available_bots():
        pytest.skip("frozen T0.3 bot has not landed in this checkout")
    _play_short_game(create_agent("legacy"))


def test_legacy_reports_missing_frozen_bot(monkeypatch):
    def unavailable(name):
        raise ValueError(f"unknown bot: {name}")

    monkeypatch.setattr(agents, "create_bot", unavailable)
    with pytest.raises(ValueError, match="legacy agent is unavailable.*T0.3"):
        create_agent("legacy")


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        ("missing", "unknown agent"),
        ("random:it=2", "does not accept options"),
        ("heuristic:sims=2", "unknown heuristic option"),
        ("heuristic:it=0", "must be a positive integer"),
        ("heuristic:d=-1", "must be a positive integer"),
        ("heuristic:b=1.5", "must be a positive integer"),
    ],
)
def test_factory_rejects_unsupported_options(spec, message):
    with pytest.raises(ValueError, match=message):
        create_agent(spec)


def test_nn_is_reserved():
    with pytest.raises(NotImplementedError, match="T4.x"):
        create_agent("nn:ckpt=model.json,sims=4")


def test_greedy_evaluates_all_actions_from_same_rng_state(monkeypatch):
    state = initialize_game(config=GameConfig(starting_player=0), seed=0)
    legal_actions = get_legal_actions(state)
    rng = random.Random(42)
    original_rng_state = rng.getstate()
    original_state = state.to_dict()
    trials = []

    def apply_and_record(state, action, trial_rng):
        trials.append((action, trial_rng.random()))
        return apply_action(state, action, trial_rng)

    monkeypatch.setattr(agents, "apply_action", apply_and_record)
    chosen = create_agent("greedy").choose_action({"_state": state, "player_id": 0}, legal_actions, rng)

    assert len(legal_actions) > 1
    expected_draw = random.Random(42).random()
    assert trials == [(action, expected_draw) for action in legal_actions]
    assert rng.getstate() == original_rng_state
    assert state.to_dict() == original_state
    assert chosen == max(
        legal_actions, key=lambda action: mcts_bot._evaluate_state(apply_action(state, action, random.Random(42)), 0)
    )


def test_greedy_takes_first_roll_action_without_state():
    legal_actions = [Action(ActionType.ROLL_DICE, 0, {"roll": roll}) for roll in (2, 12)]
    assert create_agent("greedy").choose_action({"phase": "ROLL"}, legal_actions, random.Random(0)) == legal_actions[0]


def test_agent_identity_is_stable_and_json_serializable():
    agent = create_agent("Heuristic:it=8,b=3")
    identity = agent.describe()
    assert json.loads(json.dumps(identity)) == identity
    assert identity["registry_version"] == AGENT_REGISTRY_VERSION
    assert identity["name"] == agent.name == "heuristic"
    assert identity["spec"] == "heuristic:b=3,it=8"
    assert identity["config"] == agent.config
    assert identity["config"]["iterations"] == 8
    assert identity["config"]["rollout_depth"] == mcts_bot.MCTSBot(use_value_network=False).rollout_depth
    assert identity["config"]["branch_limit"] == 3
    assert identity["config"]["use_value_network"] is False
    assert identity["model_digest"] is None
    agent.config["weights"]["own_vp"] = 0.0
    assert agent.describe() == identity == create_agent("heuristic:b=3,it=8").describe()


def test_mcts_aliases_match_existing_fixed_seed_decision():
    state = initialize_game(config=GameConfig(starting_player=0), seed=0)
    observation = {"_state": state, "player_id": 0}
    legal_actions = get_legal_actions(state)
    expected = create_bot("mcts").choose_action(observation, legal_actions, random.Random(0))
    for spec in ("mcts", "optimal"):
        agent = create_agent(spec)
        assert agent.choose_action(observation, legal_actions, random.Random(0)) == expected
        assert agent.name == "mcts"
        assert agent.describe()["spec"] == spec


def test_mcts_pins_the_loaded_model(tmp_path, monkeypatch):
    path = tmp_path / "value_network.json"
    monkeypatch.setattr(value_network, "DEFAULT_VALUE_NETWORK_PATH", path)
    monkeypatch.setattr(mcts_bot, "DEFAULT_VALUE_NETWORK_PATH", path)
    input_size = len(value_network.FEATURE_NAMES)
    data = {
        "schema_version": 1,
        "kind": "mcts_value_network",
        "training": {"serving_ready": True},
        "network": {
            "input_size": input_size,
            "hidden_size": 1,
            "hidden_weights": [[0.0] * input_size],
            "hidden_bias": [0.0],
            "output_weights": [0.0],
            "output_bias": 0.0,
        },
    }
    path.write_text(json.dumps(data), encoding="utf-8")
    agent = create_agent("mcts")
    identity = agent.describe()
    assert identity["config"]["use_value_network"] is True
    assert len(identity["model_digest"]) == 64
    assert create_agent("optimal").describe()["model_digest"] == identity["model_digest"]

    original_mtime = path.stat().st_mtime_ns
    data["network"]["output_bias"] = 1.0
    path.write_text(json.dumps(data), encoding="utf-8")
    os.utime(path, ns=(original_mtime, original_mtime + 2_000_000_000))
    assert create_agent("mcts").describe()["model_digest"] != identity["model_digest"]

    def unexpected_reload(*args, **kwargs):
        pytest.fail("existing registry agent tried to reload its checkpoint")

    monkeypatch.setattr(mcts_bot, "load_value_network", unexpected_reload)
    action = get_legal_actions(initialize_game(seed=0))[0]
    assert agent.choose_action({}, [action], random.Random(0)) == action
    assert agent.describe() == identity


def test_simulator_cli_accepts_specs(capsys, monkeypatch):
    monkeypatch.setattr(simulator, "run_game", partial(simulator.run_game, max_turns=1))
    assert simulator.main(["--bot-a", "heuristic:it=8,d=1,b=2", "--bot-b", "random", "--no-replay"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["games_played"] == 1
    assert summary["illegal_action_count"] == summary["crash_count"] == 0
