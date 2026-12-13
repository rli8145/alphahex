"""Consume fixed confirmation blocks before dispatch, independently of cycle directories."""

import hashlib
import os
from uuid import uuid4

from ._validation import load_json
from .scale_contract import RESERVATION_VERSION, Reservation
from .self_play import atomic, encode

FIRST = 20992
FINAL = 24000
PAIRS = 123


def _check(doc):
    if (not isinstance(doc, dict) or doc.keys() != Reservation.__required_keys__
            or type(doc["version"]) is not int or doc["version"] != RESERVATION_VERSION
            or type(doc["first"]) is not int or doc["count"] != PAIRS
            or doc["stage"] not in ("confirmation", "final")):
        raise ValueError("unsupported reservation")
    first = doc["first"]
    if doc["stage"] == "final":
        if first != FINAL:
            raise ValueError("invalid final replication block")
    elif first < FIRST or first + PAIRS > FINAL or (first - FIRST) % PAIRS:
        raise ValueError("invalid confirmation block")
    return doc


def next_confirmation(base):
    """Never fill a gap in the ledger, even after an archived or abandoned cycle."""
    start = FIRST
    for path in (base / "heldout").glob("*.json"):
        doc = _check(load_json(path.read_bytes()))
        if path.stem != str(doc["first"]):
            raise ValueError("misplaced reservation")
        if doc["stage"] == "final":
            raise ValueError("final block already consumed, review required")
        start = max(start, doc["first"] + PAIRS)
    if start + PAIRS > FINAL:
        raise ValueError("confirmation allocation exhausted")
    return start


def claim_for(plan, stage, specs, identities):
    first, count = plan["blocks"][stage]
    proof = hashlib.sha256(encode([plan, stage, specs, identities])).hexdigest()
    return _check(Reservation(version=RESERVATION_VERSION, stage=stage, cycle=plan["cycle"],
                              first=first, count=count, experiment_sha256=proof))


def reserve(base, plan, stage, specs, identities):
    """Publish a fully written claim without overwriting a concurrent reservation.

    Keep the arena journal here too. An unchanged experiment can resume even
    if a worker died after one seat. A new plan can never reuse the claim.
    """
    claim = claim_for(plan, stage, specs, identities)
    first = claim["first"]
    ledger = base / "heldout"
    path = ledger / f"{first}.json"
    if not path.exists():
        if stage == "confirmation" and first != next_confirmation(base):
            raise ValueError("confirmation plan is not fresh")
        if (ledger / str(first)).exists():
            raise ValueError("unclaimed journal, review required")
        tmp = ledger / f".{uuid4().hex}.claim"
        atomic(tmp, encode(claim))
        try:
            try:
                os.link(tmp, path)
            except FileExistsError:
                pass
        finally:
            tmp.unlink()
    if path.read_bytes() != encode(claim):
        raise ValueError("held-out block already consumed by another experiment")
    return ledger / str(first)
