"""Phase 2 diagnostic artifacts. Reject unknown versions on resume."""

from typing import TypedDict

from .scale_contract import Teacher

CORPUS_VERSION = 1


class Corpus(TypedDict):
    """Pinned actor and split blocks, with SHA-256 of each compressed game in runner order."""

    version: int
    name: str
    revision: str
    workers: int
    teacher: Teacher
    blocks: dict[str, list[int]]
    seconds: float
    games: dict[str, str]


CHUNK_VERSION = 1


class EncodedChunk(TypedDict):
    """NPZ metadata with source and array hashes. No object arrays or pickle.

    Values are float32 in chooser/other order with outcomes, seeds and
    END_TURN row indices. Policy arrays use row offsets for components
    and legal candidates, preserving full-mask order and visit shares.
    """

    version: int
    source_sha256: str
    arrays_sha256: str
    games: int
    capped: int
    values: int
    policies: int


FIT_VERSION = 1


class FitRecord(TypedDict):
    """One independently resumable fit with its restored checkpoint and test diagnostics."""

    version: int
    head: str
    games: int
    settings: dict
    source_sha256: str
    file_sha256: str
    seconds: float
    curve: list[dict]
    metrics: dict


PROBE_VERSION = 2


class ProbeRecord(TypedDict):
    """One board pinned to code, shard and policy. Reject unpinned v1 on resume."""

    version: int
    revision: str
    seed: int
    source_sha256: str
    decisions: list[dict]


DIAGNOSTIC_VERSION = 1


class DiagnosticReport(TypedDict):
    """Development-only curves, paired changes and matched search results."""

    version: int
    revision: str
    corpora: dict
    fits: list[FitRecord]
    differences: dict
    probes: dict
    continuing_gain: list[str]

SHORTLIST_VERSION = 1


class ShortlistReport(TypedDict):
    """Matched teacher breadth result and provenance for the new and reference searches."""

    version: int
    revision: str
    reference_revision: str
    probe_version: int
    results: dict
