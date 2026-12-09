"""Wire format for game-indexed AlphaHex training data.

All types here describe JSON values. Reject unsupported training, observation
and rules versions explicitly. Version 1 has no legacy migration.
Teacher access describes the decision that produced each row. A registry
change can affect new labels without changing the format or historical labels.
"""

import json
from typing import Literal, NotRequired, TypedDict

from catan_engine.actions import Action, action_key
from catan_engine.observation import Observation

TRAINING_DATA_VERSION = 1

# Compact ASCII JSON of engine action_key: [type, seat, normalized payload].
# Full ordered sequences are encoded, including both edges of Road Building.
ActionId = str
TeacherType = Literal["search_visits", "heuristic_imitation", "value_only"]
TeacherObservation = Literal["fair", "privileged"]
Split = Literal["train", "val", "eval"]


def canonical_action_id(action: Action) -> ActionId:
    """Encode the complete engine action key independently of legal-set order.

    To decode an ID against a seat observation, find the matching action in
    ``get_legal_actions(determinize(observation, rng))`` by comparing IDs.
    The normalized payload represents a key, so decoding uses that legal set.
    """
    return json.dumps(action_key(action), separators=(",", ":"), ensure_ascii=True, allow_nan=False)


class GameSeeds(TypedDict):
    """The shared runner's root seed and derived board seed, as exact integers."""

    runner_seed: int
    board_seed: int


class GameMetadata(TypedDict):
    """Stable identity and split metadata shared by every row in a game.

    ``pair_id`` optionally identifies related games such as two seat-swapped
    matches. The seed fields identify the RNG inputs of this single game.
    """

    game_id: str
    seeds: GameSeeds
    board_suite: str
    pair_id: NotRequired[str]


class TeacherBudget(TypedDict):
    """Known teacher limits. Unused or unavailable limits are omitted."""

    iterations: NotRequired[int]
    rollout_depth: NotRequired[int]
    branch_limit: NotRequired[int]
    deadline_ms: NotRequired[float]


class TargetProvenance(TypedDict):
    """Source, information access and limits of a row's targets.

    Provide at least one identity. ``fair`` means the teacher chose using only
    information allowed by the observation contract. ``privileged`` means it
    could read hidden state (as frozen ``legacy`` does through the runner's
    private snapshot) or that its access is unknown, which is the default for
    agents the runner can't vouch for.
    The writer rejects ``search_visits`` and ``heuristic_imitation`` rows
    unless the teacher is fair. Value-only rows can come from either.
    """

    teacher_type: TeacherType
    teacher_observation: TeacherObservation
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
    stores null with ``value_mask`` false and ``truncated`` true. Each row
    agrees with its shard's outcome. Failed games do not produce records.
    ``ply`` is the zero-based accepted action index.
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

    The shard name is ``game-<SHA-256 of UTF-8 game_id>.jsonl``. The write
    timestamp in Unix nanoseconds orders the recent window, with game ID as a
    tie breaker. Replacing a shard republishes that game as the most recent.
    A truncated game has no winner. A finished game identifies the winning
    seat, which is authoritative for every seat-relative outcome in the shard.
    """

    version: int
    game: GameMetadata
    written_at_ns: int
    record_count: int
    winner: Literal[0, 1] | None
    truncated: bool


class DatasetManifest(TypedDict):
    """Dataset index assembled from the persisted headers, oldest game first.

    A game and its index entry are published together in a single atomic shard.
    """

    version: int
    games: list[GameShard]
