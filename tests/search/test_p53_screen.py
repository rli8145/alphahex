"""P5.3 scheduler and ledger logic, with fake pairs instead of real games."""

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from types import SimpleNamespace

import pytest

from catan_bots.search import p53_screen as p53
from catan_bots.search.p41_screen import Unsafe


def test_evidence_boundaries_match_p43():
    e = p53.Evidence()
    for n in range(1, 13):
        e = e.advance(1)
        assert e.decision() == ("H1" if n == 12 else "continue")
    e = p53.Evidence()
    for n in range(1, 33):
        e = e.advance(.5)
        assert e.decision() == ("H0" if n == 32 else "continue")
    assert e.lower == Fraction(11, 10) ** 32


def test_arm_blocks_are_disjoint_heldout2():
    seeds = [s for arm in p53.ARMS.values() for stage in ("screen", "deploy") for s in p53.block(arm[stage])]
    assert len(seeds) == len(set(seeds)) == 2 * (120 + 4)
    assert min(seeds) == 22347 and max(seeds) == 22594


def make_ledger(tmp_path, seeds):
    root = tmp_path / "ledger"
    folder = root / "S" / "screen"
    (folder / "replays").mkdir(parents=True)
    (folder / "schedule.json").write_text("{}")
    (root / "S" / "lock").write_bytes(b"1")
    plan = dict(sha="x", arms={"S": {"screen": dict(seeds=seeds, deadline_s=5)}})
    return root, folder, plan


@pytest.fixture
def fakes(monkeypatch):
    """Scores by seed. read_pair records which journals were opened."""
    state = SimpleNamespace(scores={}, read=[], delay={}, fail=set())
    monkeypatch.setattr(p53, "validate", lambda *a: None)
    monkeypatch.setattr(p53, "arena", SimpleNamespace(_game_score=lambda g: g["s"]))
    monkeypatch.setattr(p53, "receipt", lambda plan, arm, stage, evidence, pairs, scores, *rest: dict(
        decision=evidence.decision(), pairs=len(pairs), scores=scores))

    def read_pair(folder, seed, panel, plan, safety):
        state.read.append(seed)
        s = state.scores[seed]
        return [dict(s=s), dict(s=s)], f"sha-{seed}"

    monkeypatch.setattr(p53, "read_pair", read_pair)

    def play(folder, seed, panel, sha):
        time.sleep(state.delay.get(seed, 0))
        if seed in state.fail:
            raise RuntimeError("agent crashed")
        (folder / "replays" / f"{seed}-a0.json").write_text("{}")
        (folder / "replays" / f"{seed}-a1.json").write_text("{}")
        (folder / f"{seed}.json").write_text("{}")
        return seed

    state.play = play
    return state


def run(root, plan, fakes, **kw):
    return p53.run_stage(root, "S", plan, "screen", executor=lambda: ThreadPoolExecutor(p53.POOL),
                         play=fakes.play, **kw)


def quarantined(root):
    q = root / "S" / "quarantine"
    return {name for d in q.iterdir() for name in json.loads((d / "DISPOSITION.json").read_text())["files"]} \
        if q.exists() else set()


def test_scores_in_seed_order_and_stops_at_boundary_unread(tmp_path, fakes):
    seeds = list(range(100, 140))
    root, folder, plan = make_ledger(tmp_path, seeds)
    fakes.scores = {s: 1 for s in seeds}
    # The first pair finishes last, so later pairs complete before it.
    fakes.delay = {100: .3}
    result = run(root, plan, fakes)
    assert result == dict(decision="H1", pairs=12, scores=[1] * 12)
    assert fakes.read == seeds[:12]
    # Journals past the stopping pair were never opened and are out of the ledger.
    left = {p.name for p in folder.iterdir()}
    assert left == {"schedule.json", "replays", "receipt.json", *(f"{s}.json" for s in seeds[:12])}
    assert {p.name for p in (folder / "replays").iterdir()} == {f"{s}-a{a}.json" for s in seeds[:12] for a in (0, 1)}
    moved = quarantined(root)
    assert moved and all(int(name.split("/")[-1].split("-")[0].split(".")[0]) >= 112 for name in moved)
    assert not any(name.endswith(".lock") and int(name.split(".")[0]) < 112 for name in moved)


def test_resume_quarantines_orphans_and_reuses_journals(tmp_path, fakes):
    seeds = list(range(100, 140))
    root, folder, plan = make_ledger(tmp_path, seeds)
    fakes.scores = {s: .5 for s in seeds}
    for s in (100, 101):
        fakes.play(folder, s, None, None)
    (folder / "replays" / "102-a0.json").write_text("partial")
    (folder / "102.lock").write_bytes(b"1")
    result = run(root, plan, fakes)
    assert result["decision"] == "H0" and result["pairs"] == 32
    assert fakes.read == seeds[:32]
    disposition = [json.loads((d / "DISPOSITION.json").read_text()) for d in (root / "S" / "quarantine").iterdir()]
    first = next(d for d in disposition if d["reason"].startswith("interrupted"))
    assert set(first["files"]) == {"102.lock", "replays/102-a0.json"}


def test_operator_stop_keeps_complete_pairs_and_quarantines_partials(tmp_path, fakes, monkeypatch):
    seeds = list(range(100, 140))
    root, folder, plan = make_ledger(tmp_path, seeds)
    fakes.scores = {s: .5 for s in seeds}
    original = fakes.play

    def play(folder, seed, panel, sha):
        if seed == 103:
            (root / "S" / "STOP").write_text("")
        return original(folder, seed, panel, sha)

    fakes.play = play
    assert run(root, plan, fakes) is None
    kept = p53.journaled(folder, seeds)
    assert kept and set(kept) <= set(seeds[:3 + p53.POOL])
    # No unjournaled artifact remains in the ledger.
    replays = {p.name for p in (folder / "replays").iterdir()}
    assert replays == {f"{s}-a{a}.json" for s in kept for a in (0, 1)}
    assert not list(folder.glob("*.lock"))


def test_worker_failure_is_unsafe(tmp_path, fakes):
    seeds = list(range(100, 140))
    root, folder, plan = make_ledger(tmp_path, seeds)
    fakes.scores = {s: .5 for s in seeds}
    fakes.fail = {101}
    with pytest.raises(Unsafe, match="worker failure") as info:
        run(root, plan, fakes)
    assert info.value.report["seed"] == 101


def test_verify_requires_every_sealed_pair(tmp_path, fakes):
    seeds = list(range(100, 140))
    root, folder, plan = make_ledger(tmp_path, seeds)
    fakes.scores = {s: 1 for s in seeds}
    run(root, plan, fakes)
    fakes.read.clear()
    # verify reuses the sealed journals; nothing is dispatched.
    monkey_seal = (folder / "receipt.json")
    monkey_seal.write_text(json.dumps(dict(decision="H1", pairs=12, scores=[1] * 12)))
    p53_exact = p53.exact
    try:
        p53.exact = lambda path, doc: None
        assert run(root, plan, fakes, verify=True)["decision"] == "H1"
    finally:
        p53.exact = p53_exact
    assert fakes.read == seeds[:12]
    (folder / "105.json").unlink()
    with pytest.raises(ValueError, match="orphan replay"):
        run(root, plan, fakes, verify=True)
    for a in (0, 1):
        (folder / "replays" / f"105-a{a}.json").unlink()
    with pytest.raises(ValueError, match="missing sealed pair"):
        run(root, plan, fakes, verify=True)


def test_inspect_rejects_pool_telemetry_and_zero_iterations():
    info = dict(mode="deadline", phase="MAIN", determinize_fallback=False, iterations=5)
    assert p53.inspect_decision("MAIN", info, None) == 5
    with pytest.raises(Unsafe, match="unexpected pool"):
        p53.inspect_decision("MAIN", dict(info, workers_returned=6), None)
    with pytest.raises(Unsafe, match="zero"):
        p53.inspect_decision("MAIN", dict(info, iterations=0), None)
    with pytest.raises(Unsafe, match="determinize"):
        p53.inspect_decision("MAIN", dict(info, determinize_fallback=True), None)
    assert p53.inspect_decision("ROLL", dict(info, phase="ROLL"), None) is None


def test_quarantine_never_parses_files(tmp_path):
    folder = tmp_path / "S" / "screen"
    (folder / "replays").mkdir(parents=True)
    (folder / "7.json").write_bytes(b"\xff not json")
    (folder / "replays" / "7-a0.json").write_bytes(b"\xff")
    (folder / "6.json").write_text("{}")
    target = p53.quarantine(folder, {6}, "test")
    disposition = json.loads((target / "DISPOSITION.json").read_text())
    assert set(disposition["files"]) == {"7.json", "replays/7-a0.json"}
    assert (folder / "6.json").exists() and not (folder / "7.json").exists()


def test_protocol_digest_is_pinned():
    from catan_bots.search.p41_ledger import digest

    raw = (p53.REPO / "docs/search/P5.3-protocol.md").read_bytes().replace(b"\r\n", b"\n")
    assert digest(raw) == p53.PROTOCOL


def test_arm_identities_differ_only_by_declared_change():
    from catan_bots.search.p41_ledger import T49

    manifest = (T49 / "phase2/cycle6/manifest.json").resolve()
    if not manifest.exists():
        pytest.skip("cycle 6 manifest not on this host")
    for arm in p53.ARMS:
        result = p53.panel(manifest, arm, [1], 5, 500)
        assert result["agents"][1]["config"]["leaf_weight"] == .5


def test_worker_failure_after_the_stopping_pair_never_pauses(tmp_path, fakes):
    seeds = list(range(100, 140))
    root, folder, plan = make_ledger(tmp_path, seeds)
    fakes.scores = {s: 1 for s in seeds}
    fakes.delay = {100: .4}
    fakes.fail = {112}
    assert run(root, plan, fakes)["decision"] == "H1"
    assert 112 not in fakes.read


def test_host_fault_reraises_without_unsafe(tmp_path, fakes):
    from catan_bots.search.p43_screen import CheckoutError

    seeds = list(range(100, 140))
    root, folder, plan = make_ledger(tmp_path, seeds)
    fakes.scores = {s: .5 for s in seeds}
    original = fakes.play

    def play(folder, seed, panel, sha):
        if seed == 102:
            raise CheckoutError("git probe timed out")
        return original(folder, seed, panel, sha)

    fakes.play = play
    with pytest.raises(CheckoutError):
        run(root, plan, fakes)


def test_refuses_to_start_while_a_worker_holds_a_lock(tmp_path, fakes):
    seeds = list(range(100, 140))
    root, folder, plan = make_ledger(tmp_path, seeds)
    lock = folder / "105.lock"
    lock.write_bytes(b"1")
    with p53.ledger.exclusive(lock):
        with pytest.raises(ValueError, match="orphan worker"):
            run(root, plan, fakes)
    assert lock.exists() and not (root / "S" / "quarantine").exists()


def test_incomplete_quarantine_is_detected(tmp_path):
    q = tmp_path / "quarantine"
    (q / "screen-1").mkdir(parents=True)
    (q / "screen-1" / "DISPOSITION.pending.json").write_text("{}")
    assert not p53.quarantines_complete(q)
    (q / "screen-1" / "DISPOSITION.json").write_text("{}")
    assert p53.quarantines_complete(q)


def test_verify_refuses_an_unsealed_stage(tmp_path, fakes):
    seeds = list(range(100, 140))
    root, folder, plan = make_ledger(tmp_path, seeds)
    with pytest.raises(ValueError, match="missing terminal receipt"):
        run(root, plan, fakes, verify=True)
