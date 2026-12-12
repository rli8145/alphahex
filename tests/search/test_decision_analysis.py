"""T3.6: the per-decision analysis payload (contract and builder)."""

from typing import get_args, get_type_hints

from catan_bots.search import analysis
from catan_bots.search.analysis import (
    DECISION_ANALYSIS_VERSION,
    SEARCH_KEYS,
    AnalysisAgent,
    AnalysisCandidate,
    DecisionAnalysis,
)


def test_decision_analysis_contract():
    assert DECISION_ANALYSIS_VERSION == 1
    hints = get_type_hints(DecisionAnalysis)
    assert DecisionAnalysis.__total__ is True  # every key is always present (null when unreported)
    assert hints["candidates"] == list[AnalysisCandidate] | None
    assert hints["agent"] is AnalysisAgent
    assert set(get_type_hints(AnalysisAgent)) == {"spec", "registry_version", "model_digest"}
    # Q is a search estimate, never a win probability.
    assert set(get_type_hints(AnalysisCandidate)) == {"action", "visits", "prior", "search_estimate"}
    assert not any("win" in key and "prob" in key for key in hints)
    assert set(SEARCH_KEYS) <= set(hints)
    assert "never a win probability" in (analysis.__doc__ or "")
    # Why search fields are (not) filled, and the spectator-only rule.
    assert get_args(hints["search_detail"]) == ("searched", "shortcut", "unavailable", "not_search")
    assert "Spectator-only" in (analysis.__doc__ or "")
