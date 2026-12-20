"""Read-only P4.1 ancestry and write-once P4.2 reservations."""

from contextlib import contextmanager

from catan_bots.search import p41_ledger as prior, p41_screen as panel
from catan_bots.search.p41_ledger import check, digest, entries, exact, publish
from catan_eval import arena

from . import heldout, p42_contract as c
from ._validation import load_json
from .diagnostic_games import CHAMPION_PIN
from .self_play import encode


def pin(record):
    return digest(encode(record))


def genesis(approved, *, audit=False):
    """Recompute the binding without calling an ancestor initializer or writer."""
    prior.verify_ancestors(prior.T49)
    root = prior.BASE / "heldout/phase4"
    check(entries(root) == {"lock", "genesis.json", "plan.json", "screen", "closed.json",
                            "21115.json", "21115"}, "missing, paused or unexpected phase 4 evidence")
    exact(root / "genesis.json", prior.GENESIS)
    plan = load_json((root / "plan.json").read_bytes())
    seal = load_json((root / "closed.json").read_bytes())
    exact(root / "plan.json", plan)
    exact(root / "closed.json", seal)
    stage = plan["confirmation"]
    check(plan["version"] == prior.VERSION and plan["protocol_sha256"] == prior.PROTOCOL
          and plan["screen"]["block"] == [27300, 600] and plan["deployment"]["block"] == [27900, 24]
          and plan["manifest_sha256"] == CHAMPION_PIN and stage["block"] == prior.BLOCK
          and stage["deadline_s"] == 10 and stage["margin_ms"] == 750
          and seal["plan_sha256"] == pin(plan) and seal["decision"] == "H1", "invalid P4.1 plan or seal")
    binding = dict(version=prior.VERSION, cycle=6, blocks={"confirmation": prior.BLOCK},
                   plan=plan, screen_sha256=pin(seal))
    claim = heldout.claim_for(binding, "confirmation", stage["specs"], stage["agents"])
    exact(root / "21115.json", claim)
    folder = root / "21115"
    receipt = load_json((folder / "receipt.json").read_bytes())
    exact(folder / "receipt.json", receipt)
    seeds = list(range(prior.BLOCK[0], c.FIRST))
    check(len(seeds) == heldout.PAIRS and pin(receipt) == approved and receipt["seeds"] == seeds
          and receipt["previous_sha256"] == pin(seal) and receipt["promote"] is True
          and receipt["paired"]["complete_pairs"] == heldout.PAIRS and not receipt["paired"]["excluded_pairs"]
          and receipt["paired"]["score_ci95"][0] > .525, "unverified P4.1 confirmation")
    if audit:
        panel.verify_closed(root, plan)
        pairs, record = panel.sample(folder, seeds, dict(plan, stage="confirmation"), pin(seal),
                                     panel.Safety(), verify=True)
        exact(folder / "receipt.json", dict(**record, paired=arena._paired_analysis(pairs), promote=True))
    deployment = deployment_check(plan, approved)
    return dict(version=c.VERSION, protocol_sha256=c.PROTOCOL, first=c.FIRST, pairs=heldout.PAIRS,
                previous_sha256=pin([prior.GENESIS, plan, seal, claim, receipt, deployment]),
                confirmation_sha256=approved)


def deployment_check(plan, approved):
    """P4.1 closes with its 15 s check. Require it complete, unpaused and bound to the confirmation.

    A red flag is carried in the bound receipt for serving review. It does not block training.
    """
    folder = prior.BASE / "deployment"
    start, count = plan["deployment"]["block"]
    seeds = list(range(start, start + count))
    done = {"schedule.json", "receipt.json", "replays"} | {f"{s}.json" for s in seeds}
    names = entries(folder) if folder.is_dir() else set()
    check(done <= names <= done | {f"{s}.lock" for s in seeds},
          "missing, paused or unexpected P4.1 deployment check")
    record = load_json((folder / "receipt.json").read_bytes())
    exact(folder / "receipt.json", record)
    paired = record["paired"]
    check(record["seeds"] == seeds and record["confirmation_receipt_sha256"] == approved
          and paired["complete_pairs"] == count and not paired["excluded_pairs"]
          and type(record["red_flag"]) is bool, "unverified P4.1 deployment check")
    return record


def initialize(approved):
    header = genesis(approved, audit=True)
    c.ROOT.mkdir(parents=True, exist_ok=False)
    book = c.ROOT / "heldout"
    book.mkdir()
    for name in ("plans", "results", "claims"):
        (book / name).mkdir()
    publish(book / "genesis.json", header)
    (book / "lock").write_bytes(b"1")


def check_header(book):
    header = load_json((book / "genesis.json").read_bytes())
    exact(book / "genesis.json", genesis(header["confirmation_sha256"]))
    check(entries(book) == {"genesis.json", "lock", "plans", "results", "claims"},
          "paused or unexpected ledger record")
    return header


def inventory(book):
    """Only the last plan can be unfinished. Every claim has exactly one journal."""
    plans = entries(book / "plans")
    results = entries(book / "results")
    order = [f"{n}.json" for n in c.CYCLES]
    check(plans == set(order[:len(plans)]) and results == set(order[:len(results)])
          and len(plans) - len(results) in (0, 1), "missing or out-of-order cycle records")
    check(entries(c.ROOT) == {"heldout", *(f"cycle{n}" for n in c.CYCLES[:len(plans)])},
          "missing cycle or orphaned work")
    first = c.FIRST
    claims = book / "claims"
    names = entries(claims)
    owners = set()
    while f"{first}.json" in names:
        names.remove(f"{first}.json")
        check(str(first) in names and (claims / str(first)).is_dir(), "missing claimed journal")
        raw = (claims / f"{first}.json").read_bytes()
        cycle = load_json(raw)["cycle"]
        check(f"{cycle}.json" in plans and cycle not in owners, "unknown or duplicate claim owner")
        check((c.ROOT / f"cycle{cycle}/claim.json").read_bytes() == raw, "changed claim receipt")
        owners.add(cycle)
        names.remove(str(first))
        first += heldout.PAIRS
    check(not names, "claim gap or orphaned confirmation")
    for n in c.CYCLES[:len(plans)]:
        check((c.ROOT / f"cycle{n}/claim.json").exists() == (n in owners), "missing held-out claim")
    return len(plans), len(results), first


@contextmanager
def opened():
    book = c.ROOT / "heldout"
    with prior.exclusive(book / "lock"):
        header = check_header(book)
        yield book, header, inventory(book)


def look_decision(count, score):
    """Only cumulative, audited amendment 1 boundaries admit a decision."""
    check(count in c.LOOKS and 0 <= score <= 1, "invalid qualifier look")
    if count == c.LOOKS[-1]:
        return "qualify" if score > .525 else "retain"
    return "retain" if score <= {12: .40, 24: .45}[count] else "continue"


def qualified(plan, receipt):
    score = receipt["paired"]["score"]
    if plan["cycle"] < c.AMENDMENT_START:
        return score > .525
    looks = receipt.get("looks", [])
    check(receipt.get("version") == c.QUALIFIER_VERSION and 0 < len(looks) <= len(c.LOOKS)
          and [item["pairs"] for item in looks] == list(c.LOOKS[:len(looks)])
          and all(item["decision"] == look_decision(item["pairs"], item["score"]) for item in looks)
          and all(item["decision"] == "continue" for item in looks[:-1])
          and looks[-1]["decision"] != "continue" and looks[-1]["score"] == score
          and looks[-1]["pairs"] == receipt["paired"]["complete_pairs"] and not receipt["paired"]["excluded_pairs"],
          "invalid qualifier evidence")
    return looks[-1]["decision"] == "qualify"


def reserve(book, plan, settings, previous, *, verify):
    """Bind the exact qualified candidate, both identities and the preceding receipt."""
    check_header(book)
    exact(book / "plans" / f"{plan['cycle']}.json", plan)
    cycle_root = c.ROOT / f"cycle{plan['cycle']}"
    qualifier = (cycle_root / "qualifier/receipt.json").read_bytes()
    check(digest(qualifier) == previous and qualified(plan, load_json(qualifier)),
          "missing or changed qualifying evidence")
    stage = "confirmation"
    binding = dict(plan, qualifier_sha256=previous)
    claim = heldout.claim_for(binding, stage, settings["specs"], settings["agents"])
    first = claim["first"]
    path = book / "claims" / f"{first}.json"
    receipt = cycle_root / "claim.json"
    folder = path.with_suffix("")
    if not path.exists():
        check(not verify and inventory(book)[2] == first, "missing or out-of-sequence claim")
        publish(path, claim)
        publish(receipt, claim)
        folder.mkdir()
    exact(path, claim)
    exact(receipt, claim)
    check(folder.is_dir(), "missing claimed journal")
    return folder
