"""Private P4.2 formats. Old scale plans and fits cannot enter this series."""

from pathlib import Path
from typing import TypedDict

from .scale_contract import CyclePlan

VERSION = 1
ROOT = Path.home() / "Downloads/catan/data/training/p42"
PLAN_VERSION = 5
FIT_VERSION = 5
ACTOR_VERSION = 2
PROTOCOL = "3114d4942a185af54b07860b644a63b57d0f1acf6077b793921a14daf52c2a4e"
HIDDEN = "ismcts-v1"
CYCLES = range(10, 17)
TRAINING = range(4_000_000, 4_700_000)
FIRST = 21238
TIMING = {"qualifier": (5, 500), "confirmation": (10, 750), "deployment": (15, 1000)}


class Plan(CyclePlan):
    """Immutable v5 generation and gate inputs, chained to genesis or the previous summary."""

    previous_sha256: str
    protocol_sha256: str
    environment: dict
    timing: dict[str, list[int]]


class Summary(TypedDict):
    """Cycle receipt v1. Each non-null panel hash binds its full audited journal."""

    version: int
    cycle: int
    plan_sha256: str
    fit_sha256: str
    candidate: dict
    qualifier: str
    confirmation: str | None
    deployment: str | None
    decision: str
    champion: dict
    consecutive_retains: int
    red_flag: bool
