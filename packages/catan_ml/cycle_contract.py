"""Wire contracts for one local self-play and promotion cycle."""

from typing import Literal, TypedDict

from catan_engine.observation import Observation

from .schema import GameShard, TrainingRecord

SELF_PLAY_VERSION = 1
SEEDS = {"train": range(60000, 60096), "val": range(61000, 61016), "eval": range(62000, 62020)}


class Position(TypedDict):
    """T4.1 chooser row plus an independent value-only observation at the same ply.

    Both seats use the shard winner. Only full searches with real visits
    supply policy loss. Forced moves and shortcuts have no policy target.
    """

    chooser: TrainingRecord
    other: Observation
    search: Literal["full", "cheap", "shortcut"]


class SelfPlayGame(TypedDict):
    """One atomic gzip JSON document per runner seed. Reject unknown versions."""

    version: int
    header: GameShard
    positions: list[Position]


# Append to T4.3 in seat order. Pips exclude blocked production.
LEAF_FEATURE_VERSION = 3
LOCAL_NAMES = tuple(
    f"{seat}_{name}"
    for seat in ("own", "opponent")
    for name in ("best_site_pips", "open_sites", "frontier_pips", "best_upgrade_pips")
)


MANIFEST_VERSION = 1


class ModelManifest(TypedDict):
    """Sibling policy.json and value.json, T4.2 checked and pinned by file SHA-256."""

    version: int
    policy_sha256: str
    value_sha256: str


CYCLE_VERSION = 1


class CycleSummary(TypedDict):
    """Only a complete, passing confirmation may promote, including cycle one."""

    version: int
    dataset: dict
    curves: dict
    models: dict
    offline: dict
    protocol: dict
    matches: list[dict]
    decision: Literal["retain", "promote"]
    reasons: list[str]
