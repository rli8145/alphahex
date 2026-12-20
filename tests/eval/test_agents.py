import json
import os
import random
from dataclasses import replace
from functools import partial
from inspect import signature
from time import perf_counter

import pytest

from catan_bots import available_bots, create_bot, mcts_bot, value_network
from catan_engine import (
    Action,
    ActionType,
    DevCard,
    GameConfig,
    Phase,
    Resource,
    apply_action,
    get_legal_actions,
    initialize_game,
    simulator,
)
from catan_engine.observation import create_observation
from catan_engine.scoring import total_vp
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


@pytest.fixture
def no_live_checkpoint(tmp_path, monkeypatch):
    """Keep a developer's local checkpoint out of tests that expect none."""
    path = tmp_path / "absent.json"
    monkeypatch.setattr(value_network, "DEFAULT_VALUE_NETWORK_PATH", path)
    monkeypatch.setattr(mcts_bot, "DEFAULT_VALUE_NETWORK_PATH", path)


@pytest.mark.usefixtures("no_live_checkpoint")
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
        ("heuristic:opening=1", "unknown heuristic option"),
        ("heuristic:trades=1", "unknown heuristic option"),
        ("mcts:roads=2", "must be 0 or 1"),
    ],
)
def test_factory_rejects_unsupported_options(spec, message):
    with pytest.raises(ValueError, match=message):
        create_agent(spec)


def test_factory_requires_a_string():
    with pytest.raises(TypeError, match="agent spec must be a string"):
        create_agent(None)


def test_unknown_agent_lists_valid_names():
    with pytest.raises(ValueError, match="valid names: random, greedy, heuristic, legacy, mcts, optimal, nn, lookahead1, lookahead2"):
        create_agent("missing")


def test_nn_is_reserved():
    with pytest.raises(NotImplementedError, match="T4.x"):
        create_agent("nn:ckpt=model.json,sims=4")


@pytest.mark.usefixtures("no_live_checkpoint")
@pytest.mark.parametrize("spec", ["random", "greedy", "heuristic:it=1,d=1,b=2", "mcts", "optimal"])
@pytest.mark.parametrize("hidden_change", ["deck order", "old dev hand", "new dev hand"])
def test_registered_agents_ignore_hidden_state(spec, hidden_change):
    state = initialize_game(config=GameConfig(starting_player=0), seed=3)
    state.phase = Phase.MAIN
    state.players[0].resources.update({Resource.ORE: 1, Resource.WOOL: 1, Resource.GRAIN: 1})
    state.dev_card_deck.remove(DevCard.KNIGHT)
    if hidden_change == "deck order":
        state.dev_card_deck.insert(0, DevCard.KNIGHT)
        alternate = state.clone()
        vp_index = alternate.dev_card_deck.index(DevCard.VICTORY_POINT)
        alternate.dev_card_deck[0], alternate.dev_card_deck[vp_index] = (
            alternate.dev_card_deck[vp_index], alternate.dev_card_deck[0]
        )
    else:
        hand = "dev_cards" if hidden_change == "old dev hand" else "new_dev_cards"
        getattr(state.players[1], hand)[DevCard.KNIGHT] = 1
        alternate = state.clone()
        alternate_hand = getattr(alternate.players[1], hand)
        alternate_hand[DevCard.KNIGHT] = 0
        alternate_hand[DevCard.VICTORY_POINT] = 1
        alternate.dev_card_deck[alternate.dev_card_deck.index(DevCard.VICTORY_POINT)] = DevCard.KNIGHT
        assert total_vp(alternate, 1) == total_vp(state, 1) + 1

    observation = create_observation(state, 0)
    legal = get_legal_actions(state)
    assert observation == create_observation(alternate, 0)
    assert legal == get_legal_actions(alternate)
    assert {action.type for action in legal} == {ActionType.BUY_DEV_CARD, ActionType.END_TURN}

    agent = create_agent(spec)
    expected = agent.choose_action(observation, legal, random.Random(0))
    expected_policy = (agent.last_decision_info() or {}).get("policy_distribution")
    for private in (state, alternate):
        # The API still attaches a snapshot. It must have no effect on play.
        agent.reset(0)
        assert agent.choose_action({**observation, "_state": private}, legal, random.Random(0)) == expected
        assert (agent.last_decision_info() or {}).get("policy_distribution") == expected_policy


@pytest.mark.parametrize("spec", ["greedy", "heuristic", "mcts", "optimal"])
def test_preview_requires_a_seat_observation(spec, no_live_checkpoint):
    state = initialize_game(seed=0)
    legal = get_legal_actions(state)
    assert len(legal) > 1
    with pytest.raises(ValueError, match=r"create_observation.*Missing fields.*board.*observation_version.*phase"):
        create_agent(spec).choose_action({"_state": state, "player_id": state.current_player}, legal, random.Random(0))


def test_greedy_evaluates_all_actions_from_same_rng_state(monkeypatch):
    state = initialize_game(config=GameConfig(starting_player=0), seed=0)
    state.action_log.append({"prior": "action"})
    legal_actions = get_legal_actions(state)
    rng = random.Random(42)
    original_rng_state = rng.getstate()
    original_state = state.to_dict()
    trials = []
    sampled_decks = []

    def apply_and_record(trial_root, action, trial_rng):
        assert trial_root is not state
        assert trial_root.action_log == []
        if action == legal_actions[0]:
            sampled_decks.append(tuple(trial_root.dev_card_deck))
        trials.append((action, trial_rng.getstate()))
        return apply_action(trial_root, action, trial_rng)

    monkeypatch.setattr(agents, "apply_action", apply_and_record)
    agent = create_agent("greedy")
    observation = create_observation(state, 0)
    chosen = agent.choose_action(observation, legal_actions, rng)

    assert len(legal_actions) > 1
    trial_state = trials[0][1]
    assert trial_state != original_rng_state
    assert trials == [(action, trial_state) for action in legal_actions]
    advanced_rng_state = rng.getstate()
    assert advanced_rng_state != original_rng_state
    agent.choose_action(observation, legal_actions, rng)
    assert rng.getstate() != advanced_rng_state
    assert len(sampled_decks) == 2 and sampled_decks[0] != sampled_decks[1]
    assert state.to_dict() == original_state

    def score(action):
        successor = apply_action(state, action, random.Random(42))
        return mcts_bot._evaluate_state(successor, 0) + mcts_bot._action_tactical_value(state, successor, 0, action)

    assert chosen == max(legal_actions, key=score)


def test_greedy_takes_first_roll_action_without_state():
    legal_actions = [Action(ActionType.ROLL_DICE, 0, {"roll": roll}) for roll in (2, 12)]
    assert create_agent("greedy").choose_action({"phase": "ROLL"}, legal_actions, random.Random(0)) == legal_actions[0]


def test_greedy_uses_discard_heuristic_without_trials(monkeypatch):
    state = initialize_game(seed=0)
    state.phase = Phase.DISCARD
    state.pending_discards = {0}
    state.players[0].resources.update({Resource.LUMBER: 5, Resource.ORE: 5})
    legal_actions = get_legal_actions(state)

    def unexpected_trial(*args):
        pytest.fail("discard should bypass greedy trials")

    monkeypatch.setattr(agents, "apply_action", unexpected_trial)
    rng = random.Random(0)
    rng_state = rng.getstate()
    action = create_agent("greedy").choose_action(create_observation(state, 0), legal_actions, rng)
    assert len(legal_actions) > 1
    assert action in legal_actions
    assert action.payload["resources"] == {"LUMBER": 5}
    assert rng.getstate() == rng_state


def test_greedy_knight_previews_use_a_private_rng(monkeypatch):
    state = initialize_game(config=GameConfig(friendly_robber=False, starting_player=0), seed=0)
    state.phase = Phase.MAIN
    state.players[0].dev_cards[DevCard.KNIGHT] = 1
    state.dev_card_deck.remove(DevCard.KNIGHT)
    hex_id = next(hex_id for hex_id in state.board.hexes if hex_id != state.board.robber_hex_id)
    state.players[1].settlements.add(state.board.hexes[hex_id].node_ids[0])
    state.players[1].resources.update({Resource.LUMBER: 1, Resource.ORE: 1})
    legal_actions = get_legal_actions(state)
    rng = random.Random(2)
    original_rng_state = rng.getstate()
    original_state = state.to_dict()
    trial_steals = set()

    def record_steal(root, action, trial_rng):
        assert trial_rng is not rng
        successor = apply_action(root, action, trial_rng)
        outcome = successor.action_log[-1].get("chance", {})
        if outcome.get("kind") == "steal" and outcome["resource"] is not None:
            trial_steals.add(action.payload["robber_hex_id"])
        return successor

    monkeypatch.setattr(agents, "apply_action", record_steal)
    action = create_agent("greedy").choose_action(create_observation(state, 0), legal_actions, rng)
    assert action in legal_actions
    assert action.action_type == ActionType.PLAY_KNIGHT
    assert rng.getstate() != original_rng_state
    assert state.to_dict() == original_state
    assert action.payload["robber_hex_id"] in trial_steals


def test_greedy_self_play_builds_early_and_scores():
    result = simulator.run_game(
        create_agent("greedy"), create_agent("greedy"), seed=3, max_turns=150, save_replay_file=False
    )
    turn = 1
    for action in result["action_log"]:
        if action["action_type"] in {"BUILD_ROAD", "BUILD_SETTLEMENT"}:
            break
        turn += action["action_type"] == "END_TURN"
    else:
        pytest.fail("greedy self-play never built a road or settlement after setup")
    assert turn <= 10
    assert sum(result["final_score"]) > 8
    assert result["illegal_action_count"] == result["crash_count"] == 0


def test_agent_identity_is_stable_and_json_serializable():
    agent = create_agent("Heuristic:it=8,b=3,discard=1,roads=0")
    identity = agent.describe()
    assert json.loads(json.dumps(identity)) == identity
    assert identity["registry_version"] == AGENT_REGISTRY_VERSION
    assert identity["name"] == agent.name == "heuristic"
    assert identity["spec"] == "heuristic:b=3,chance=0,d=6,discard=1,it=8,roads=0,widen=0"
    assert agent.requested_spec == "Heuristic:it=8,b=3,discard=1,roads=0"
    assert identity["config"] == agent.config
    assert identity["config"]["iterations"] == 8
    assert identity["config"]["rollout_depth"] == mcts_bot.MCTSBot(use_value_network=False).rollout_depth
    assert identity["config"]["branch_limit"] == 3
    assert identity["config"]["use_value_network"] is False
    assert len(identity["model_digest"]) == 64
    agent.config["weights"]["own_vp"] = 0.0
    assert agent.describe() == identity == create_agent("heuristic:b=3,it=8,roads=0,discard=1").describe()


def test_greedy_model_digest_distinguishes_registry_versions():
    identity = create_agent("greedy").describe()
    prior_digest = agents._digest({"weights": identity["config"]["weights"], "value_network": None})
    assert identity["model_digest"] != prior_digest


def test_heuristic_specs_normalize_defaults_and_leading_zeroes():
    default = create_agent("heuristic").describe()
    discard = int(mcts_bot.DEFAULT_HEURISTIC_OPTIONS.discard)
    assert default["spec"] == f"heuristic:b=6,chance=0,d=6,discard={discard},it=4,roads=1,widen=0"
    assert create_agent(" Heuristic:it=004 , d=06,b=006 ").describe() == default


@pytest.mark.usefixtures("no_live_checkpoint")
@pytest.mark.parametrize("name", ["heuristic", "mcts", "optimal"])
def test_resolved_heuristic_flags_distinguish_search_identities(name):
    default = create_agent(name).describe()
    disabled = create_agent(f"{name}:discard=0,roads=0").describe()
    discard = create_agent(f"{name}:discard=1,roads=0").describe()
    roads = create_agent(f"{name}:discard=0,roads=1").describe()
    for identity in (default, disabled, discard, roads):
        assert create_agent(identity["spec"]).describe() == identity
    assert len({identity["spec"] for identity in (disabled, discard, roads)}) == 3
    digests = {identity["model_digest"] for identity in (disabled, discard, roads)}
    assert len(digests) == 3
    assert create_agent("legacy").describe()["model_digest"] not in digests


@pytest.mark.usefixtures("no_live_checkpoint")
def test_mcts_aliases_match_search_on_the_seat_observation():
    # The search bot determinizes the seat observation itself (search T2.5); the wrapper
    # passes the observation through and leaves the agent RNG untouched.
    state = initialize_game(config=GameConfig(starting_player=0), seed=0)
    observation = create_observation(state, 0)
    legal_actions = get_legal_actions(state)
    expected = create_bot("mcts").choose_action(dict(observation), legal_actions, random.Random(0))
    canonical = create_agent("mcts").describe()
    for spec in ("mcts", " OPTIMAL "):
        agent = create_agent(spec)
        assert agent.choose_action(observation, legal_actions, random.Random(0)) == expected
        assert agent.name == "mcts"
        assert agent.requested_spec == spec
        assert agent.describe() == canonical


def test_search_decision_info_is_copied_and_cleared():
    agent = create_agent("heuristic")
    action = Action(ActionType.ROLL_DICE, 0)
    assert agent.last_decision_info() is None
    assert agent.choose_action({}, [action], random.Random(0), deadline=perf_counter() + 5) is action
    info = agent.last_decision_info()
    label = mcts_bot.action_policy_label(action)
    assert info["policy_distribution"] == {label: 1.0}
    info["policy_distribution"].clear()
    assert agent.last_decision_info()["policy_distribution"] == {label: 1.0}
    agent.reset(seat=0)
    assert agent.last_decision_info() is None
    agent.choose_action({}, [action], random.Random(0))
    assert agent.choose_action({}, [action], random.Random(0), deadline=0) is action
    assert agent.last_decision_info() is None
    assert create_agent("greedy").last_decision_info() is None


def _network_data(output_bias=0.0):
    input_size = len(value_network.FEATURE_NAMES)
    return {
        "input_size": input_size,
        "hidden_size": 1,
        "hidden_weights": [[0.0] * input_size],
        "hidden_bias": [0.0],
        "output_weights": [0.0],
        "output_bias": output_bias,
    }


def _save_serving_checkpoint(path, output_bias=0.0):
    network = value_network.ValueNetwork.from_dict(_network_data(output_bias))
    value_network.save_value_network(network, path, metadata={"serving_ready": True})


def test_search_overrides_change_identity_and_pin_snapshot(monkeypatch):
    original_choose = mcts_bot.MCTSBot.choose_action
    weights_seen = []
    models_seen = []

    def record_model(bot, observation, legal_actions, rng):
        weights_seen.append(bot.weights)
        models_seen.append(bot.value_network.to_dict())
        return original_choose(bot, observation, legal_actions, rng)

    monkeypatch.setattr(mcts_bot.MCTSBot, "choose_action", record_model)
    weights = replace(mcts_bot.DEFAULT_WEIGHTS, own_vp=30.0)
    network = value_network.ValueNetwork.from_dict(_network_data())
    expected = network.to_dict()
    agent = create_agent("heuristic", weights=weights, value_network=network)
    identity = agent.describe()
    assert identity["config"]["weights"] == weights.to_dict()
    assert identity["config"]["use_value_network"] is True
    assert len(identity["config"]["value_network_digest"]) == 64
    assert identity == create_agent("heuristic:it=04", weights=weights, value_network=network).describe()
    assert identity["model_digest"] != create_agent("heuristic", value_network=network).describe()["model_digest"]
    network.output_bias = value_network.ValueNetwork.from_dict(_network_data(1.0)).output_bias
    changed = create_agent("heuristic", weights=weights, value_network=network).describe()
    assert identity["model_digest"] != changed["model_digest"]
    assert identity["config"]["value_network_digest"] != changed["config"]["value_network_digest"]
    agent.choose_action({}, [Action(ActionType.ROLL_DICE, 0)], random.Random(0))
    assert weights_seen == [weights]
    assert models_seen == [expected]
    assert agent.describe() == identity


def test_mcts_pins_the_loaded_model(tmp_path, monkeypatch):
    path = tmp_path / "value_network.json"
    monkeypatch.setattr(value_network, "DEFAULT_VALUE_NETWORK_PATH", path)
    monkeypatch.setattr(mcts_bot, "DEFAULT_VALUE_NETWORK_PATH", path)
    _save_serving_checkpoint(path)
    agent = create_agent("mcts")
    identity = agent.describe()
    assert identity["config"]["use_value_network"] is True
    assert len(identity["model_digest"]) == 64
    assert create_agent("optimal").describe()["model_digest"] == identity["model_digest"]

    original_mtime = path.stat().st_mtime_ns
    _save_serving_checkpoint(path, output_bias=1.0)
    os.utime(path, ns=(original_mtime, original_mtime + 2_000_000_000))
    assert create_agent("mcts").describe()["model_digest"] != identity["model_digest"]

    def unexpected_reload(*args, **kwargs):
        pytest.fail("existing registry agent tried to reload its checkpoint")

    monkeypatch.setattr(mcts_bot, "load_value_network", unexpected_reload)
    action = get_legal_actions(initialize_game(seed=0))[0]
    assert agent.choose_action({}, [action], random.Random(0)) == action
    assert agent.describe() == identity


def test_serving_agent_reloads_promoted_checkpoint(tmp_path, monkeypatch):
    path = tmp_path / "value_network.json"
    monkeypatch.setattr(value_network, "DEFAULT_VALUE_NETWORK_PATH", path)
    monkeypatch.setattr(mcts_bot, "DEFAULT_VALUE_NETWORK_PATH", path)
    agent = create_agent("mcts", reload=True)
    assert agent.config["use_value_network"] is False
    _save_serving_checkpoint(path)
    action = Action(ActionType.ROLL_DICE, 0)
    assert agent.choose_action({}, [action], random.Random(0)) == action
    assert agent.config["use_value_network"] is True
    assert agent.config["value_network_digest"]


def test_registered_agent_forwards_deadline_and_timing(monkeypatch):
    timing = {"mode": "deadline", "budget_s": 0.05, "elapsed_s": 0.01, "overshoot_s": 0.0, "phase": "ROLL"}
    original = mcts_bot.MCTSBot.choose_action
    deadlines = []

    def choose(bot, observation, legal_actions, rng, *, deadline=None):
        deadlines.append(deadline)
        assert observation == {"phase": "ROLL", "player_id": 0}
        return original(bot, observation, legal_actions, rng)

    monkeypatch.setattr(mcts_bot.MCTSBot, "choose_action", choose)
    monkeypatch.setattr(mcts_bot.MCTSBot, "last_decision_info", lambda self: timing, raising=False)
    agent = create_agent("heuristic")
    action = Action(ActionType.ROLL_DICE, 0)
    deadline = perf_counter() + 0.05
    observation = {"phase": "ROLL", "player_id": 0, "_state": object(), "state": object()}
    assert agent.choose_action(observation, [action], random.Random(0), deadline=deadline) == action
    assert deadlines == [deadline]
    info = agent.last_decision_info()
    assert {key: info[key] for key in timing} == timing
    # The bot's own snapshot is the only source; no mutable policy attribute is read (T3.6).
    assert "policy_distribution" not in info


def test_registered_search_honors_short_deadline():
    if "deadline" not in signature(mcts_bot.MCTSBot.choose_action).parameters:
        pytest.skip("search lane T2.9 is required for an in-search deadline")
    state = initialize_game(seed=0)
    legal = get_legal_actions(state)
    agent = create_agent("heuristic:it=100,d=6,b=6")
    started = perf_counter()
    action = agent.choose_action(
        create_observation(state, state.current_player),
        legal, random.Random(0), deadline=started + 0.05,
    )
    assert action in legal
    assert perf_counter() - started < 1.0
    info = agent.last_decision_info()
    assert info["mode"] == "deadline" and info["phase"] == state.phase.name
    assert 0 < info["budget_s"] <= 0.05 and info["overshoot_s"] >= 0


def test_simulator_cli_accepts_specs(capsys, monkeypatch):
    monkeypatch.setattr(simulator, "run_game", partial(simulator.run_game, max_turns=1))
    assert simulator.main(["--bot-a", "heuristic:it=8,d=1,b=2", "--bot-b", "random", "--no-replay"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["games_played"] == 1
    assert summary["illegal_action_count"] == summary["crash_count"] == 0


def test_simulator_calls_optional_reset_before_play():
    resets = []

    class BotWithReset:
        def reset(self, seat):
            resets.append(seat)

        def choose_action(self, observation, legal_actions, rng):
            assert resets == [0, 1]
            return legal_actions[0]

    result = simulator.run_game(
        BotWithReset(), BotWithReset(), config=GameConfig(target_vp=1), save_replay_file=False
    )
    assert resets == [0, 1]
    assert result["illegal_action_count"] == result["crash_count"] == 0


def test_simulator_cli_rejects_bad_spec(capsys):
    with pytest.raises(SystemExit) as exc:
        simulator.main(["--bot-a", "heuristic:it=0", "--no-replay"])
    assert exc.value.code == 2
    assert "heuristic option it must be a positive integer" in capsys.readouterr().err


@pytest.mark.usefixtures("no_live_checkpoint")
@pytest.mark.parametrize("name", ["heuristic", "mcts", "optimal"])
def test_chance_flag_is_pinned_in_spec_and_digest(name):
    # Registry v4: T3.2 chance nodes are opt-in (chance=0 by default) and always listed.
    default = create_agent(name).describe()
    off = create_agent(f"{name}:chance=0").describe()
    on = create_agent(f"{name}:chance=1").describe()
    assert default == off
    assert "chance=0" in off["spec"] and "chance=1" in on["spec"]
    assert on["model_digest"] != off["model_digest"]
    for identity in (off, on):
        assert create_agent(identity["spec"]).describe() == identity  # round-trips
    assert on["config"]["heuristic_options"]["chance"] is True
    with pytest.raises(ValueError, match="must be 0 or 1"):
        create_agent(f"{name}:chance=2")


@pytest.mark.usefixtures("no_live_checkpoint")
@pytest.mark.parametrize("name", ["heuristic", "mcts", "optimal"])
def test_widen_flag_is_pinned_in_spec_and_digest(name):
    # Registry v6: T3.3 expansion and selection is opt-in (widen=0 by default, the v5
    # search) and always listed, so widened identities and digests are distinct.
    default = create_agent(name).describe()
    on = create_agent(f"{name}:widen=1").describe()
    off = create_agent(f"{name}:widen=0").describe()
    assert default == off
    assert "widen=1" in on["spec"] and "widen=0" in off["spec"]
    assert on["model_digest"] != off["model_digest"]
    for identity in (off, on):
        assert create_agent(identity["spec"]).describe() == identity  # round-trips
    assert off["config"]["heuristic_options"]["widen"] is False
    assert on["config"]["heuristic_options"]["widen"] is True
    with pytest.raises(ValueError, match="must be 0 or 1"):
        create_agent(f"{name}:widen=2")


def test_first_visit_identity_is_opt_in():
    from catan_eval.agents import _search_agent

    def config(enabled):
        bot = mcts_bot.MCTSBot(first_visit_main=enabled, use_value_network=False)
        return _search_agent("mcts", "mcts", bot).describe()["config"]

    default = config(False)
    assert "first_visit_main" not in default and "first_visit_version" not in default
    assert config(True) == dict(default, first_visit_main=True, first_visit_version=mcts_bot.FIRST_VISIT_VERSION)


def test_decision_window_contract():
    from catan_eval.runner import DECISION_WINDOW_VERSION, DecisionWindowObserver

    assert DECISION_WINDOW_VERSION == 1
    assert list(signature(DecisionWindowObserver.__call__).parameters) == ["self", "started", "ended"]


def test_margin_is_explicit_trusted_and_in_identity(no_live_checkpoint):
    base = create_agent("mcts").describe()
    timed = create_agent("mcts:margin_ms=250", allow_local_checkpoints=True)
    identity = timed.describe()
    assert identity["config"] == dict(base["config"], margin_ms=250, margin_version=1)
    assert timed._search_bot.deadline_margin.ms == 250
    assert create_agent(identity["spec"], allow_local_checkpoints=True).describe() == identity
    with pytest.raises(ValueError):
        create_agent("mcts:margin_ms=250")
    for spec in ("mcts:margin_ms=0", "mcts:margin_ms=2.5", "greedy:margin_ms=250"):
        with pytest.raises(ValueError):
            create_agent(spec, allow_local_checkpoints=True)


def test_arena_observer_matches_both_seats_exactly(tmp_path):
    from catan_eval.arena import _play_pair

    durations = []
    pair = _play_pair(42, specs=("random", "random"), config=None, max_turns=1, max_actions=3,
                      deadline_s=1.5, directory=tmp_path,
                      on_decision_window=lambda start, end: durations.append(end - start))
    assert len(durations) == 6
    assert durations == [d["latency_s"] for g in pair for d in g["decisions"]]


def test_decision_window_observer_sees_a_crashed_decision():
    from catan_eval.runner import play_game

    crashing = create_agent("random")

    def crash(*args, **kwargs):
        raise RuntimeError("boom")

    crashing.choose_action = crash
    windows = []
    result = play_game([crashing, "random"], seed=7, max_actions=4, deadline_s=1.5, starting_player=0,
                       on_decision_window=lambda start, end: windows.append(end - start))
    assert result.failure is not None and result.failure.kind == "agent_crash"
    assert windows == [d.latency_s for d in result.decisions]
