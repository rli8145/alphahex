"""Wire format for game-indexed AlphaHex training data.

All types here describe JSON values. Reject unsupported training, observation
and rules versions explicitly. Version 1 has no legacy migration.
"""

from __future__ import annotations

from typing import Literal, NotRequired, TypedDict

from catan_engine.actions import Action
from catan_engine.observation import Observation

TRAINING_DATA_VERSION = 1

# Compact ASCII JSON of engine action_key: [type, seat, normalized payload].
# Full ordered sequences are encoded, including both edges of Road Building.
ActionId = str
TeacherType = Literal["search_visits", "heuristic_imitation", "value_only"]
Split = Literal["train", "val", "eval"]


def canonical_action_id(action: Action) -> ActionId:
    """Encode the complete engine action key independently of legal-set order."""
    raise NotImplementedError


class SeedPair(TypedDict):
    """The shared runner's root seed and derived board seed, as exact integers."""

    runner_seed: int
    board_seed: int


class GameMetadata(TypedDict):
    """Stable identity and split metadata shared by every row in a game."""

    game_id: str
    seed_pair: SeedPair
    board_suite: str


class TeacherBudget(TypedDict):
    """Known teacher limits. Unused or unavailable limits are omitted."""

    iterations: NotRequired[int]
    rollout_depth: NotRequired[int]
    branch_limit: NotRequired[int]
    deadline_ms: NotRequired[float]


class TargetProvenance(TypedDict):
    """Source and limits of a row's targets. Provide at least one identity."""

    teacher_type: TeacherType
    agent_spec: str | None
    agent_digest: str | None
    budget: TeacherBudget


class TrainingRecord(TypedDict):
    """One decision, recorded from the choosing seat's pre-move observation.

    The legal mask is sparse: sorted unique action IDs are true, and all other
    IDs are false. A search target stores positive integer root visit counts for
    visited actions, with zero implicit for omitted IDs. An imitation target
    supplies an explicit teacher action. Value-only rows have neither target.

    ``outcome`` is 1 for a win or 0 for a loss from ``seat``. A capped game
    stores null with ``value_mask`` false and ``truncated`` true. Failed games
    do not produce records. ``ply`` is the zero-based accepted action index.
    """

    version: int
    game: GameMetadata
    ply: int
    seat: int
    observation: Observation
    action_id: ActionId
    legal_mask: list[ActionId]
    visit_counts: dict[ActionId, int]
    teacher_action_id: ActionId | None
    provenance: TargetProvenance
    outcome: Literal[0, 1] | None
    value_mask: bool
    truncated: bool


class GameShard(TypedDict):
    """Persisted first line of a game shard, followed by its training rows.

    The shard name is ``game-<SHA-256 of UTF-8 game_id>.jsonl``. The commit
    timestamp in Unix nanoseconds orders the recent window, with game ID as a
    tie breaker. Replacing a shard republishes that game as the most recent.
    """

    version: int
    game: GameMetadata
    written_at_ns: int
    record_count: int


class DatasetManifest(TypedDict):
    """Dataset index assembled from the persisted headers, oldest game first.

    A game and its index entry are published together in a single atomic shard.
    """

    version: int
    games: list[GameShard]
