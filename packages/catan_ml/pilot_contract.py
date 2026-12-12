"""T4.6 experiment summary v1. Older summaries have no compatible pilot schema.

Only the aggregate report is new. Games, weights and arena runs use the existing
T4.1, T4.2 and arena contracts. Split membership is fixed before generation.
"""

from typing import NotRequired, TypedDict

PILOT_VERSION = 1
PILOT_SEEDS = {
    "train": range(50_000, 50_256),
    "val": range(51_000, 51_048),
    "eval": range(52_000, 52_064),
}


class PilotSummary(TypedDict):
    version: int
    dataset: dict
    fits: list[dict]
    offline: dict
    checkpoints: dict
    screen: list[dict]
    confirmation: list[dict]
    historical: NotRequired[dict]
    decision: str
