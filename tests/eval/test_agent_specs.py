import random
from dataclasses import FrozenInstanceError
from time import perf_counter

import pytest

from catan_bots.search.lookahead import LookaheadBot
from catan_engine.actions import Action, ActionType
from catan_eval import AGENT_REGISTRY_VERSION, Agent, AgentSpec, create_agent, parse_spec


@pytest.mark.parametrize(
    ("text", "name", "options", "canonical"),
    [
        ("random", "random", {}, "random"),
        ("greedy", "greedy", {}, "greedy"),
        ("legacy", "legacy", {}, "legacy"),
        (" MCTS ", "mcts", {}, "mcts"),
        ("optimal", "optimal", {}, "optimal"),
        ("Heuristic: it=4, d=6,B=6", "heuristic", {"it": "4", "d": "6", "b": "6"}, "heuristic:b=6,d=6,it=4"),
        (
            r"nn:sims=8,ckpt=C:\Models\Pilot=v2.json",
            "nn",
            {"sims": "8", "ckpt": r"C:\Models\Pilot=v2.json"},
            r"nn:ckpt=C:\Models\Pilot=v2.json,sims=8",
        ),
    ],
)
def test_agent_spec_round_trip(text, name, options, canonical):
    assert AGENT_REGISTRY_VERSION == 7
    parsed = parse_spec(text)
    assert parsed == AgentSpec(name, options)
    assert str(parsed) == canonical
    assert parse_spec(str(parsed)) == parsed


def test_v7_pilot_specs():
    from catan_eval.agents import PILOT_AGENTS

    for name in PILOT_AGENTS:
        assert parse_spec(f"{name}:ckpt=model.json") == AgentSpec(name, {"ckpt": "model.json"})


@pytest.mark.parametrize(
    "spec",
    ["", ":it=4", "bad name", "heuristic:", "heuristic:it", "heuristic:=4", "heuristic:it=", "heuristic:it=1,"],
)
def test_parse_spec_rejects_malformed_input(spec):
    with pytest.raises(ValueError, match="invalid agent"):
        parse_spec(spec)


def test_parse_spec_rejects_duplicate_options():
    with pytest.raises(ValueError, match="duplicate agent option: it"):
        parse_spec("heuristic:it=4,IT=8")


def test_agent_spec_is_immutable():
    parsed = parse_spec("heuristic:it=4")
    with pytest.raises(FrozenInstanceError):
        parsed.name = "random"
    with pytest.raises(TypeError):
        parsed.options["it"] = "8"


def test_agent_protocol_hooks_and_bare_action():
    agent: Agent = create_agent(" Random ")
    action = Action(ActionType.ROLL_DICE, 0)
    agent.reset(seat=0)
    assert agent.requested_spec == " Random "
    assert agent.choose_action({}, [action], random.Random(0), deadline=None) is action
    assert agent.last_decision_info() is None


def test_lookahead_canonical_specs_and_digests_resolve_the_branch_limit():
    greedy = create_agent("lookahead1").describe()
    shallow = create_agent("lookahead2").describe()
    assert shallow == create_agent(" Lookahead2:B=04 ").describe()
    assert greedy["spec"] == "lookahead1" and greedy["config"]["plies"] == 1
    assert shallow["spec"] == "lookahead2:b=4" and shallow["config"]["plies"] == 2
    assert create_agent("lookahead2:b=5").describe()["model_digest"] != shallow["model_digest"]
    assert greedy["model_digest"] != shallow["model_digest"]
    for spec in ("lookahead1:b=2", "lookahead2:b=0", "lookahead2:depth=3"):
        with pytest.raises(ValueError):
            create_agent(spec)


@pytest.mark.parametrize("spec", ["lookahead1", "lookahead2"])
def test_lookahead_registry_forwards_the_deadline_and_does_not_strip_state(spec, monkeypatch):
    deadlines = []
    choose_action = LookaheadBot.choose_action

    def choose(bot, observation, legal_actions, rng, *, deadline=None):
        deadlines.append(deadline)
        return choose_action(bot, observation, legal_actions, rng, deadline=deadline)

    monkeypatch.setattr(LookaheadBot, "choose_action", choose)
    agent = create_agent(spec)
    action = Action(ActionType.ROLL_DICE, 0)
    deadline = perf_counter() + 1.0
    assert agent.choose_action({}, [action], random.Random(0), deadline=deadline) is action
    with pytest.raises(ValueError, match="create_observation"):
        agent.choose_action({"_state": object()}, [action], random.Random(0), deadline=0.0)
    assert deadlines == [deadline, 0.0]
