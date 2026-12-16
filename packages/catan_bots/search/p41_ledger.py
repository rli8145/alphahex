"""Durable P4.1 allocation. No write access to any ancestor ledger.

The screen never invokes the confirmation adapter. A separate, authorized
caller must verify the entire sealed screen before attempting a claim.
"""

from __future__ import annotations

import hashlib
import os
from contextlib import contextmanager
from pathlib import Path

from catan_ml import heldout, series_ledger
from catan_ml._validation import load_json
from catan_ml.self_play import encode

VERSION = 1
PROTOCOL = "af73c9f4b43eb723c331b8779c43e4ec1ee7145fac6ae8e3a90e1b6650a16455"
HEADER = "c773eb0b2b7a39eaa02aa32e2fac0f49fe2550522503f73befad683a13d5f29f"
CHAIN = "c522cc037c6fd8ba032d14b275cf327e5373d00c7ba69d36488fc0143e0a0608"
BLOCK = [21115, 123]
GENESIS = dict(version=VERSION, phase=4, previous_sha256=CHAIN, protocol_sha256=PROTOCOL,
               first=BLOCK[0], count=BLOCK[1])
BASE = Path.home() / "Downloads/catan/data/training/p41"
T49 = Path.home() / ".t3/worktrees/catan/t3-56931407-fb4186becf47cedf/data/training/t49"


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def exact(path, doc):
    check(path.is_file() and path.read_bytes() == encode(doc), f"missing or changed {path.name}")


def publish(path, doc):
    series_ledger.publish(path, doc)
    exact(path, doc)


def entries(folder):
    children = list(folder.iterdir())
    check(not any(p.is_symlink() or getattr(p, "is_junction", lambda: False)() for p in children),
          f"unexpected link in {folder}")
    return {p.name for p in children}


def verify_ancestors(t49):
    previous = t49 / "heldout"
    root = previous / "phase3"
    names = ("genesis.json", "20992.json", "24000.json")
    check(entries(previous) == {*names, "20992", "24000", "phase3"}, "phase 2 inventory changed")
    check(entries(root) == {"genesis.json", "plans"}, "phase 3 claim or orphan journal")
    plans = root / "plans"
    files = [plans / f"{cycle}.json" for cycle in (7, 8, 9)]
    check(entries(plans) == {p.name for p in files}, "unexpected phase 3 plans")
    header = (root / "genesis.json").read_bytes()
    check(digest(header) == HEADER, "changed phase 3 genesis")
    check(digest(header + b"".join(p.read_bytes() for p in files)) == CHAIN, "changed phase 3 chain")
    ancestor = digest(b"".join((previous / name).read_bytes() for name in names))
    check(ancestor == load_json(header)["previous_sha256"], "changed phase 2 chain")
    check(series_ledger.next_block(root) == BLOCK[0], "unexpected next held-out block")


@contextmanager
def exclusive(path):
    """Kernel lock. A crash releases it without requiring removal of any evidence."""
    with path.open("r+b") as file:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(file, fcntl.LOCK_NB | fcntl.LOCK_EX)
        yield


@contextmanager
def opened(base, t49, plan, *, fresh=False, confirmation=False):
    verify_ancestors(t49)
    root = base / "heldout/phase4"
    if fresh:
        # Never recreate a missing ledger on resume. The enclosing directory
        # itself is an exclusive initialization marker outside the ledger.
        base.mkdir(parents=True, exist_ok=False)
        root.mkdir(parents=True)
        publish(root / "genesis.json", GENESIS)
        publish(root / "plan.json", plan)
        (root / "screen").mkdir()
        (root / "lock").write_bytes(b"1")
    with exclusive(root / "lock"):
        exact(root / "genesis.json", GENESIS)
        exact(root / "plan.json", plan)
        required = {"genesis.json", "plan.json", "screen", "lock"}
        present = entries(root)
        allowed = required | {"closed.json", "pause.json"}
        if confirmation:
            allowed |= {"21115.json", "21115"}
        check(required <= present <= allowed, "unexpected ledger record or incomplete write")
        check("pause.json" not in present, "paused for review")
        check("21115" not in present or "21115.json" in present, "unclaimed confirmation journal")
        yield root


def claim_confirmation(base, t49, plan, *, approved_screen_sha256):
    """Explicit post-review operation, never reachable from the screen CLI.

    Bind the owner's reviewed seal, both confirmation identities and every
    completed cohort to the reservation. Refuse to reconstruct a missing seal.
    """
    from .p41_screen import verify_closed

    with opened(base, t49, plan, confirmation=True) as root:
        seal = verify_closed(root, plan)
        check(seal["decision"] == "H1" and digest(encode(seal)) == approved_screen_sha256,
              "confirmation requires a reviewed safe H1")
        panel = plan["confirmation"]
        check(panel["block"] == BLOCK and panel["deadline_s"] == 10 and panel["margin_ms"] == 750,
              "confirmation settings changed")
        binding = dict(version=VERSION, cycle=6, blocks={"confirmation": BLOCK}, plan=plan,
                       screen_sha256=approved_screen_sha256)
        claim = heldout.claim_for(binding, "confirmation", panel["specs"], panel["agents"])
        path, journal = root / "21115.json", root / "21115"
        verify_ancestors(t49)
        publish(path, claim)
        journal.mkdir(exist_ok=True)
        return journal
