"""Phase 3 receipts. Keep the sealed phase 2 ledger and every dispatched plan intact."""

import hashlib
import os
from uuid import uuid4

from ._validation import load_json
from .heldout import FINAL as OLD_FINAL, FIRST as OLD_FIRST, PAIRS, ensure_ledger
from .scale_contract import PHASE3_GENESIS_VERSION, RESERVATION_VERSION, Reservation, SeriesGenesis
from .self_play import atomic, encode

FIRST = OLD_FIRST + PAIRS
FINAL = OLD_FINAL + PAIRS


def publish(path, record):
    """Link a fully flushed record once, or resume byte-identical inputs."""
    data = encode(record)
    if not path.exists():
        tmp = path.with_name(f".{uuid4().hex}.claim")
        atomic(tmp, data)
        try:
            try:
                os.link(tmp, path)
            except FileExistsError:
                pass
        finally:
            tmp.unlink()
    if path.read_bytes() != data:
        raise ValueError(f"different reservation at {path}")


def ledger(base):
    previous = base / "heldout"
    if not previous.is_dir():
        raise ValueError("missing phase 2 ledger")
    ensure_ledger(base)
    names = ("genesis.json", f"{OLD_FIRST}.json", f"{OLD_FINAL}.json")
    if {p.name for p in previous.glob("*.json")} != set(names):
        raise ValueError("unexpected phase 2 claims")
    pin = hashlib.sha256(b"".join((previous / name).read_bytes() for name in names)).hexdigest()
    root = previous / "phase3"
    header = SeriesGenesis(version=PHASE3_GENESIS_VERSION, first=FIRST, final=FINAL,
                           pairs=PAIRS, previous_sha256=pin)
    path = root / "genesis.json"
    if not root.exists():
        if any((base / "phase3").glob("cycle*")):
            raise ValueError("missing phase 3 ledger")
        root.mkdir()
        publish(path, header)
    if not path.is_file() or path.read_bytes() != encode(header):
        raise ValueError("invalid series genesis or changed phase 2 claims")
    return root


def next_block(root):
    """Refuse gaps and orphan journals. A code-fault forfeiture requires review."""
    first = FIRST
    for path in root.glob("*.json"):
        if path.name == "genesis.json":
            continue
        if not path.stem.isdecimal():
            raise ValueError("unexpected series reservation")
    for folder in root.iterdir():
        if folder.name.isdecimal() and not (root / f"{folder.name}.json").is_file():
            raise ValueError("orphaned journal")
    for path in sorted(p for p in root.glob("*.json") if p.stem.isdecimal()):
        if int(path.stem) == FINAL:
            raise ValueError("replication already reserved")
        record = load_json(path.read_bytes())
        if (record.keys() != Reservation.__required_keys__ or record["version"] != RESERVATION_VERSION
                or record["stage"] != "confirmation" or record["first"] != first or record["count"] != PAIRS
                or int(path.stem) != first):
            raise ValueError("confirmation ledger gap")
        first += PAIRS
    if first + PAIRS > OLD_FINAL:
        raise ValueError("confirmation allocation exhausted")
    return first


def claim(base, plan, stage, specs, agents, *, verify=False):
    if stage not in ("confirmation", "final"):
        raise ValueError("unexpected held-out stage")
    first, count = plan["blocks"][stage]
    if (count != PAIRS or (stage == "final" and first != FINAL)
            or (stage == "confirmation" and
                (first < FIRST or first + PAIRS > OLD_FINAL or (first-FIRST) % PAIRS))):
        raise ValueError("incorrect series allocation")
    root = ledger(base)
    path, folder = root / f"{first}.json", root / str(first)
    proof = hashlib.sha256(encode([plan, stage, specs, agents])).hexdigest()
    record = Reservation(version=RESERVATION_VERSION, stage=stage, cycle=plan["cycle"],
                         first=first, count=count, experiment_sha256=proof)
    if not path.exists():
        if verify or folder.exists():
            raise ValueError("missing held-out claim")
        expected = next_block(root)
        if stage == "confirmation" and first != expected:
            raise ValueError("unexpected confirmation seed")
    publish(path, record)
    return folder
