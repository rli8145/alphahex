"""Wire contracts for the T4.9 series. Reject other versions on resume."""

from typing import Literal, TypedDict

PLAN_VERSION = 1


class Teacher(TypedDict):
    """Model-free heuristic or promoted local search with randomized work."""

    spec: str
    manifest_sha256: str | None
    full: int
    cheap: int
    depth: int
    breadth: int


class CyclePlan(TypedDict):
    """Immutable per-cycle inputs. Each block is [first runner seed, count]."""

    version: int
    cycle: int
    sha: str
    started_ns: int
    teacher: Teacher
    incumbent: str
    blocks: dict[str, list[int]]
    replay_cycles: list[int]
    gen_workers: int
    panel_workers: int


LINEAGE_VERSION = 1


class Promotion(TypedDict):
    """A promoted variant and the digest of its complete confirmation evidence."""

    cycle: int
    spec: str
    manifest_sha256: str
    confirmation_sha256: str


class Lineage(TypedDict):
    """Chronological promotions, starting from the implicit model-free mcts."""

    version: int
    promotions: list[Promotion]


REPORT_VERSION = 1


class ScaleReport(TypedDict):
    """One cycle. Tracking is descriptive only. Final replication is independent."""

    version: int
    plan: CyclePlan
    fit: dict
    manifest_sha256: str
    candidate: str
    screens: list[dict]
    qualifier: dict | None
    tracking: list[dict]
    confirmation: dict | None
    decision: Literal["promote", "retain"]
    reasons: list[str]
    lineage: Lineage
    consecutive_retains: int
    final: dict | None
    accepted: bool
    wall_seconds: float


RESERVATION_VERSION = 1


class Reservation(TypedDict):
    """An immutable claim outside the cycle tree, made before dispatching any held-out pair."""

    version: int
    stage: Literal["confirmation", "final"]
    cycle: int
    first: int
    count: int
    experiment_sha256: str


PHASE2_PLAN_VERSION = 2


class PhaseTeacher(Teacher):
    """CyclePlan v2 uses separate full/cheap depth and breadth. V1 readers reject it."""

    cheap_depth: int
    cheap_breadth: int


# ScaleReport v2 embeds a v2 plan, accumulating only phase 2 games.
# Its first promotion triggers final replication and three retentions stall.
PHASE2_REPORT_VERSION = 2

GENESIS_VERSION = 1


class LedgerGenesis(TypedDict):
    """Permanent ledger header. Missing or changed headers invalidate phase 2 allocation."""

    version: int
    first: int
    final: int
    pairs: int

PHASE3_PLAN_VERSION = 3


class ChampionPlan(CyclePlan):
    """V3 pins the expanded training reservation and all disjoint panel blocks."""

    seed_version: int

PHASE3_REPORT_VERSION = 3


class ChampionReport(ScaleReport):
    """V3 has no variant screens. Time scaling and tracking never select a winner."""

    time_scaling: list[dict]

PHASE3_GENESIS_VERSION = 2


class SeriesGenesis(LedgerGenesis):
    """V2 anchors the new ledger to the sealed v1 header and both phase 2 reservations."""

    previous_sha256: str

TEACHER_REPORT_VERSION = 1


class TeacherReport(TypedDict):
    """Matched champion teacher calibration, fixed before training and separate from arena gates."""

    version: int
    revision: str
    champion: str
    manifest_sha256: str
    corpora: dict
    comparisons: dict
    selected: str


GC_TRACE_VERSION = 1


class CollectionTrace(TypedDict):
    """Per-decision collection count, seconds and events [generation, start offset, seconds]."""

    version: int
    count: int
    seconds: float
    events: list[list[float]]


TIMED_PLAN_VERSION = 4


class TimedPlan(ChampionPlan):
    """From cycle 9, pin timing and any evaluation-only source. V3 remains for 7 and 8."""

    margin_version: int
    margin_ms: int
    gc_trace_version: int
    frozen_cycle: int | None
    frozen_sha256: str | None


TIMED_REPORT_VERSION = 4


class TimedReport(ChampionReport):
    """V4 includes a v4 plan, timed panel GC summaries and any selection caveat."""

    selection_note: str | None
