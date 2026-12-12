"""Per-decision analysis payload (T3.6): what a spectator sees about one bot move, built
from the agent's pinned identity and its per-decision telemetry snapshot.

**Spectator-only.** The candidates reveal what the acting seat considered, including
moves that expose its hidden hand (e.g. a development card it holds but didn't play).
Serve it only where the viewer may see every hand (bot-vs-bot watch mode, replays);
never in a game with a human seat (PLAN.md 5.1 and 7).

Contract (DECISION_ANALYSIS_VERSION 1). Every key is always present; a value the agent
did not report is ``null``:

analysis_version: DECISION_ANALYSIS_VERSION.
telemetry_version: the DecisionTelemetry version the source snapshot follows
    (catan_eval.agents.DECISION_TELEMETRY_VERSION).
agent: the agent pinned for the match: canonical ``spec``, ``registry_version`` and
    ``model_digest`` (None for agents without a model), as AgentIdentity reports them.
ply: the position's ply (number of actions applied before this decision).
seat: the acting seat.
phase: the phase name the decision was made in.
action: the chosen action, canonical (``canonicalize_action(action).to_dict()``).
search_detail: why the search fields are or aren't filled:
    "searched": a tree search ran and reported its root candidates;
    "shortcut": a search agent decided without a tree search (a single legal action, dice
    rolls, steals, discards, proven wins, a deadline that expired before the search);
    "unavailable": a search agent whose telemetry doesn't say (the frozen legacy agent
    reports only a policy; a failed telemetry read; a runner-side deadline fallback);
    "not_search": an agent that never searches (random, greedy, lookahead1/2).
searched: ``search_detail == "searched"``.
candidates: the root candidates in the search's candidate order (best static merit
    first), each with its canonical ``action``, search ``visits`` (static pseudo-visits
    excluded), ``prior`` (the search's root prior, Dirichlet noise included when a trainer
    enables it) and ``search_estimate``. None when ``searched`` is False.
search_estimate: the search's mean value of the candidate for the acting seat, in
    [0, 1] (heuristic and value-network evaluations, counting the static preview of
    MAIN-phase candidates as one pseudo-visit). It is an uncalibrated search estimate,
    never a win probability; label it that way in any UI. None for a candidate that was
    neither visited nor statically evaluated.
root_coverage, max_depth, mean_depth: tree-search shape (DecisionTelemetry v2); None
    when ``searched`` is False. Numbers are finite: visits, iterations and depths are
    non-negative; prior, search_estimate and root_coverage are in [0, 1].
iterations: completed search iterations (0 for search shortcuts); None for agents that
    don't report it.
mode: "fixed" (iteration budget) or "deadline"; budget_s: the time budget in seconds
    (None in fixed mode); stopped_by_deadline: the deadline cut the search short. All
    None for agents that don't report them.
elapsed_s: wall time of the decision in seconds, measured by the caller around
    ``choose_action`` (end-to-end); always present.

Bump DECISION_ANALYSIS_VERSION on any change to these keys or their meaning.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, Literal, TypedDict

from catan_engine.actions import Action, canonicalize_action

DECISION_ANALYSIS_VERSION = 1

SearchDetail = Literal["searched", "shortcut", "unavailable", "not_search"]


class AnalysisAgent(TypedDict):
    """The pinned agent's identity (a subset of catan_eval.agents.AgentIdentity)."""

    spec: str
    registry_version: int
    model_digest: str | None


class AnalysisCandidate(TypedDict):
    """One root candidate of a searched decision."""

    action: dict[str, Any]  # canonical Action.to_dict()
    visits: int
    prior: float
    search_estimate: float | None  # uncalibrated search estimate in [0, 1], not a win probability


class DecisionAnalysis(TypedDict):
    """One bot decision's analysis (DECISION_ANALYSIS_VERSION 1); see the module docstring."""

    analysis_version: int
    telemetry_version: int
    agent: AnalysisAgent
    ply: int
    seat: int
    phase: str | None
    action: dict[str, Any]
    search_detail: SearchDetail
    searched: bool
    candidates: list[AnalysisCandidate] | None
    root_coverage: float | None
    max_depth: int | None
    mean_depth: float | None
    iterations: int | None
    mode: str | None
    budget_s: float | None
    stopped_by_deadline: bool | None
    elapsed_s: float


# Keys that are None whenever ``searched`` is False.
SEARCH_KEYS = ("candidates", "root_coverage", "max_depth", "mean_depth")
_CANDIDATE_KEYS = ("action", "visits", "prior", "search_estimate")


def decision_analysis(
    identity: Mapping[str, Any],
    action: Action,
    info: Mapping[str, Any] | None,
    *,
    telemetry_version: int,
    ply: int,
    seat: int,
    phase: str | None,
    elapsed_s: float,
) -> DecisionAnalysis:
    """Build one decision's analysis from the agent's identity (``Agent.describe()``) and its
    telemetry snapshot (``Agent.last_decision_info()`` read right after the decision).

    ``telemetry_version`` is the DecisionTelemetry version the caller's agents follow.
    Telemetry the agent did not report, or reported in another shape, becomes null. Pass
    ``info=None`` when reading the telemetry failed. Search agents are the registered ones
    whose identity config lists ``iterations`` (heuristic, mcts, legacy).
    """
    info = info if isinstance(info, Mapping) else {}
    candidates = _candidates(info.get("root_child_visits"))
    searched = candidates is not None
    if searched:
        detail: SearchDetail = "searched"
    elif not _is_search_agent(identity):
        detail = "not_search"
    elif "root_child_visits" not in info and _typed(info.get("iterations"), int) == 0:
        detail = "shortcut"
    else:
        detail = "unavailable"
    return {
        "analysis_version": DECISION_ANALYSIS_VERSION,
        "telemetry_version": int(telemetry_version),
        "agent": {
            "spec": str(identity["spec"]),
            "registry_version": int(identity["registry_version"]),
            "model_digest": identity.get("model_digest"),
        },
        "ply": int(ply),
        "seat": int(seat),
        "phase": phase,
        "action": canonicalize_action(action).to_dict(),
        "search_detail": detail,
        "searched": searched,
        "candidates": candidates,
        "root_coverage": _typed(info.get("root_coverage"), float) if searched else None,
        "max_depth": _typed(info.get("max_depth"), int) if searched else None,
        "mean_depth": _typed(info.get("mean_depth"), float) if searched else None,
        "iterations": _typed(info.get("iterations"), int),
        "mode": info.get("mode") if isinstance(info.get("mode"), str) else None,
        "budget_s": _typed(info.get("budget_s"), float),
        "stopped_by_deadline": info.get("stopped_by_deadline") if type(info.get("stopped_by_deadline")) is bool else None,
        "elapsed_s": float(elapsed_s),
    }


def _is_search_agent(identity: Mapping[str, Any]) -> bool:
    config = identity.get("config")
    return isinstance(config, Mapping) and "iterations" in config


def _candidates(entries: Any) -> list[AnalysisCandidate] | None:
    if not isinstance(entries, list) or not entries:
        return None
    candidates: list[AnalysisCandidate] = []
    for entry in entries:
        if not isinstance(entry, Mapping) or any(key not in entry for key in _CANDIDATE_KEYS):
            return None  # not telemetry v3 root candidates
        estimate = entry["search_estimate"]
        visits, prior = _typed(entry["visits"], int), _typed(entry["prior"], float)
        estimate = None if estimate is None else _typed(estimate, float)
        if (
            visits is None or visits < 0
            or prior is None or not 0.0 <= prior <= 1.0
            or (entry["search_estimate"] is not None and (estimate is None or not 0.0 <= estimate <= 1.0))
        ):
            return None  # out of contract: report the detail as unavailable
        try:
            action = canonicalize_action(Action.from_dict(entry["action"])).to_dict()
        except (KeyError, TypeError, ValueError, AttributeError):
            return None
        candidates.append({"action": action, "visits": visits, "prior": prior, "search_estimate": estimate})
    return candidates


def _typed(value: Any, kind: type) -> Any:
    """``value`` as ``kind`` when it is a finite real number (bools excluded), else None."""
    if type(value) is bool or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    if kind is int and not float(value).is_integer():
        return None
    return kind(value)
