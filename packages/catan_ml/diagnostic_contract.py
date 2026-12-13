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
