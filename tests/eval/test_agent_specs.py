import random
from dataclasses import FrozenInstanceError

import pytest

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
    assert AGENT_REGISTRY_VERSION == 2
    parsed = parse_spec(text)
    assert parsed == AgentSpec(name, options)
    assert str(parsed) == canonical
    assert parse_spec(str(parsed)) == parsed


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
