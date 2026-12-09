"""Contract: the decision-telemetry keys a runner may act on (Rule 4)."""

from typing import get_type_hints

from catan_eval.agents import DECISION_TELEMETRY_VERSION, DecisionTelemetry


def test_decision_telemetry_contract():
    assert DECISION_TELEMETRY_VERSION == 1
    hints = get_type_hints(DecisionTelemetry)
    assert hints["proven_win"] is bool
    assert DecisionTelemetry.__total__ is False  # every key is optional
    assert "proven_win" in (DecisionTelemetry.__doc__ or "")
