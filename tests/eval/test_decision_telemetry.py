"""Contract: the decision-telemetry keys a runner may act on (Rule 4)."""

from typing import get_type_hints

from catan_eval.agents import DECISION_TELEMETRY_VERSION, DecisionTelemetry, RootChildVisits


def test_decision_telemetry_contract():
    assert DECISION_TELEMETRY_VERSION == 4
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


def test_decision_telemetry_v3_root_child_estimates():
    hints = get_type_hints(RootChildVisits)
    assert hints["prior"] is float
    assert hints["search_estimate"] == float | None  # a search estimate, not a win probability
    assert get_type_hints(DecisionTelemetry)["stopped_by_deadline"] is bool
    assert "not a win probability" in (DecisionTelemetry.__doc__ or "")


def test_decision_telemetry_v4_parallel_search():
    hints = get_type_hints(DecisionTelemetry)
    assert hints["worker_iterations"] == list[int | None]
    assert hints["workers_returned"] is int
    assert hints["workers_restarted"] == list[int]
    assert hints["parallel_fallback"] is bool
    assert "deadline_fallback" not in hints
