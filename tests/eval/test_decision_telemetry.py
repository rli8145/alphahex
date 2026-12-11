"""Contract: the decision-telemetry keys a runner may act on (Rule 4)."""

from typing import get_type_hints

from catan_eval.agents import DECISION_TELEMETRY_VERSION, DecisionTelemetry, RootChildVisits


def test_decision_telemetry_contract():
    assert DECISION_TELEMETRY_VERSION == 2
    hints = get_type_hints(DecisionTelemetry)
    assert hints["proven_win"] is bool
    assert DecisionTelemetry.__total__ is False  # every key is optional
    assert "proven_win" in (DecisionTelemetry.__doc__ or "")


def test_decision_telemetry_v2_search_shape_keys():
    hints = get_type_hints(DecisionTelemetry)
    assert hints["root_child_visits"] == list[RootChildVisits]
    assert hints["root_coverage"] is float
    assert hints["max_depth"] is int
    assert hints["mean_depth"] is float
    assert get_type_hints(RootChildVisits)["visits"] is int
