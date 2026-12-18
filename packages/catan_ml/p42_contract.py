"""Private P4.2 formats. Old scale plans and fits cannot enter this series."""

from pathlib import Path
from typing import TypedDict

from .scale_contract import CyclePlan

VERSION = 1
ROOT = Path.home() / "Downloads/catan/data/training/p42"
PLAN_VERSION = 5
AMENDED_PLAN_VERSION = 6
PLAN_VERSIONS = (PLAN_VERSION, AMENDED_PLAN_VERSION)
QUALIFIER_VERSION = 2
AMENDMENT_START = 12
AMENDMENT = "eddf8998d565872a4c8800a25ecb43b0a5c97166c2abf9eed7dad4b4aaa7c0f8"
LOOKS = (12, 24, 36)
FIT_VERSION = 5
ACTOR_VERSION = 2
PROTOCOL = "f239568d071596b02c35161d3fb82d58b8d0d681176c71bcdf5ce440e7506e8d"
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


class AmendedPlan(Plan):
    """v6 retains the genesis protocol pin and adds the prospective amendment."""

    amendment_sha256: str


def plan_schema(cycle):
    return (AmendedPlan, AMENDED_PLAN_VERSION) if cycle >= AMENDMENT_START else (Plan, PLAN_VERSION)


class Look(TypedDict):
    """One cumulative decision bound to the newly audited 12-pair group."""

    pairs: int
    score: float
    decision: str
    group_sha256: str


class Qualifier(TypedDict):
    """v2 terminal receipt. Group receipts chain to the original panel binding."""

    version: int
    previous_sha256: str
    settings: dict
    looks: list[Look]
    paired: dict
    safety: dict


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
