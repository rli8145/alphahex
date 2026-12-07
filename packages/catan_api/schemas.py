from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class NewGameRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")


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
