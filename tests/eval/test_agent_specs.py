import pytest

from catan_eval import AGENT_REGISTRY_VERSION, AgentSpec, parse_spec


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
    assert AGENT_REGISTRY_VERSION == 1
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
