"""Trusted tempered-blend leaf and heuristic-weight overrides (P5.3)."""

import pytest

from catan_eval.agents import _tempered_overrides


def test_overrides_parse_only_declared_keys():
    assert _tempered_overrides({"ckpt": "x", "hidden": "ismcts-v1"}) == {}
    assert _tempered_overrides({"leaf": "1", "hw_port": "0.5", "hw_opponent_vp": "-12"}) == {
        "leaf": 1.0, "weights": {"port": .5, "opponent_vp": -12.0}}


@pytest.mark.parametrize("key,value", [("leaf", "0"), ("leaf", "1.5"), ("hw_port", "abc"),
                                       ("hw_port", "1e3"), ("hw_bogus", "1"), ("hw_port", "0.1234"),
                                       ("leaf", "0.5"), ("hw_port", "1.0"), ("hw_opponent_vp", "-13")])
def test_overrides_reject_bad_values(key, value):
    with pytest.raises(ValueError):
        _tempered_overrides({key: value})


def test_untrusted_specs_cannot_use_overrides():
    from catan_eval.agents import create_agent

    with pytest.raises(ValueError):
        create_agent("tempered-blend:ckpt=x,leaf=1")
