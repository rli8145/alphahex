from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

WATCH_VERSION = 1
Difficulty = Literal["quick", "standard", "deep", "expert"]


class NewGameRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # A bot-vs-bot watch session: both seats are bots and bot steps return the full analysis.
    spectator: bool = False
    # Human games accept presets only, never registry options or paths.
    opponent: Literal["default", "tempered-blend", "heuristic"] | None = None
    difficulty: Difficulty | None = None
    # Watch seat order. Omit to pin mcts in both seats.
    agents: tuple[str, str] | None = None
    # Range and finiteness are checked in the route: a validation error that echoes an
    # infinite input can't be serialized, so it would surface as a 500 instead of a 422.
    deadline_s: float | None = Field(default=None, strict=True)


class BotStepRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    game_id: str
    ply: int = Field(ge=0)


class GameActionRequest(BotStepRequest):
    action: dict[str, Any]


class BotMatchRequest(BaseModel):
    bot_a: str = "mcts"
    bot_b: str = "mcts"
    games: int = Field(default=10, ge=1)
    seed: int = 0


# Analysis numbers are finite; counts are non-negative and priors/estimates are in [0, 1].
_STRICT = ConfigDict(extra="forbid", allow_inf_nan=False)
Count = Annotated[int, Field(ge=0)]
Unit = Annotated[float, Field(ge=0.0, le=1.0)]
NonNegative = Annotated[float, Field(ge=0.0)]


class AnalysisAgentModel(BaseModel):
    """The agent pinned to a game when it was created."""

    model_config = _STRICT

    spec: str
    registry_version: Count
    model_digest: str | None


class AnalysisCandidateModel(BaseModel):
    model_config = _STRICT

    action: dict[str, Any]
    visits: Count
    prior: Unit
    # An uncalibrated search estimate for the acting seat, not a win probability.
    search_estimate: Unit | None


class DecisionAnalysisModel(BaseModel):
    """``analysis`` on a spectator ``/games/bot-step`` response:
    catan_bots.search.analysis.DecisionAnalysis (DECISION_ANALYSIS_VERSION 1). Search
    fields are null unless ``search_detail`` is "searched". Spectator-only: it reveals what
    the acting seat considered, hidden cards included."""

    model_config = _STRICT

    analysis_version: Count
    telemetry_version: Count
    agent: AnalysisAgentModel
    ply: Count
    seat: Count
    phase: str | None
    action: dict[str, Any]
    search_detail: Literal["searched", "shortcut", "unavailable", "not_search"]
    searched: bool
    candidates: list[AnalysisCandidateModel] | None
    root_coverage: Unit | None
    max_depth: Count | None
    mean_depth: NonNegative | None
    iterations: Count | None
    mode: Literal["fixed", "deadline"] | None
    budget_s: NonNegative | None
    stopped_by_deadline: bool | None
    elapsed_s: NonNegative
