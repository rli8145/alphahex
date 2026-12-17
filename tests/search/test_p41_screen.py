import math
from fractions import Fraction

import pytest

from catan_bots.search import p41_ledger as ledger
from catan_bots.search import p41_screen as screen
from catan_ml.self_play import encode


def test_hand_worked_two_sweeps_two_splits_two_losses():
    result = screen.Evidence().advance([1, .5, 0] * 2)
    # U multiplies by 11/10, 1, 9/10. L by 10/11, 100/99, 10/9.
    assert result.upper == Fraction(99, 100) ** 2
    assert result.lower == Fraction(100, 99) ** 4
    assert result.record()["log_U"] == pytest.approx(2 * math.log(.99))
    assert result.record()["log_L"] == pytest.approx(4 * math.log(100 / 99))
    assert result.decision() == "continue"


def test_only_complete_cohorts_and_no_mid_cohort_decision():
    for n in (0, 1, 5, 7):
        with pytest.raises(ValueError):
            screen.Evidence().advance([1] * n)
    with pytest.raises(ValueError):
        screen.Evidence(5).decision()
    with pytest.raises(ValueError):
        screen.Evidence().advance([.33] * 6)
    # 32/32 sweeps would cross U=20. The next four losses pull it back.
    prior = screen.Evidence()
    for _ in range(5):
        prior = prior.advance([1] * 6)
    assert prior.upper < 20 < prior.upper * Fraction(11, 10) ** 2
    assert prior.advance([1, 1, 0, 0, 0, 0]).decision() == "continue"
    stopped = prior.advance([1] * 6)
    assert stopped.decision() == "H1"
    with pytest.raises(ValueError):
        stopped.advance([0] * 6)


@pytest.mark.parametrize("n,u,l,decision", [
    (6, 20, 1, "H1"), (6, 1, 20, "H0"), (6, 20, 20, "inconclusive"),
    (600, 1, 1, "inconclusive"), (600, 21, 22, "inconclusive"),
    (600, 20, 19, "H1"), (600, 19, 20, "H0"),
])
def test_boundaries_before_cap(n, u, l, decision):
    assert screen.Evidence(n, u, l).decision() == decision


def pair(seed):
    def decision(seat):
        return dict(seat=seat, phase="MAIN", latency_s=4.5, deadline_fallback=False,
                    late_proven_win=False, telemetry_error=None, gc=dict(version=1, count=0,
                                                                       seconds=0, events=[]))

    return [dict(seed=seed, a_seat=a, winner=a, decisions=[decision(0), decision(1)],
                 truncated=False, stop_reason="finished", failure=None, recorder_failure=None)
            for a in (0, 1)]


def write_pair(folder, seed):
    replays = folder / "replays"
    replays.mkdir(exist_ok=True)
    for a in (0, 1):
        (replays / f"{seed}-a{a}.json").write_bytes(b"fixture")
    (folder / f"{seed}.json").write_bytes(encode(pair(seed)))


@pytest.fixture
def plan():
    return dict(sha="fixture", screen=dict(deadline_s=5),
                confirmation=dict(block=[21115, 123], deadline_s=10, margin_ms=750,
                                  specs=["a", "b"], agents=[{"name": "a"}, {"name": "b"}]),
                deployment=dict(block=[27900, 24], deadline_s=15, margin_ms=1000,
                                specs=["a", "b"], agents=[{"name": "a"}, {"name": "b"}]))


@pytest.fixture
def upstream(tmp_path, monkeypatch):
    t49 = tmp_path / "old"
    old = t49 / "heldout"
    root = old / "phase3"
    plans = root / "plans"
    plans.mkdir(parents=True)
    for s in ("20992", "24000"):
        (old / s).mkdir()
    for n in ("genesis", "20992", "24000"):
        (old / f"{n}.json").write_bytes(b"old")
    header = encode({"previous_sha256": ledger.digest(b"old" * 3)})
    (root / "genesis.json").write_bytes(header)
    for n in range(7, 10):
        (plans / f"{n}.json").write_bytes(b"plan")
    monkeypatch.setattr(ledger, "HEADER", ledger.digest(header))
    monkeypatch.setattr(ledger, "CHAIN", ledger.digest(header + b"plan" * 3))
    monkeypatch.setattr(ledger, "T49", t49)
    return t49


@pytest.fixture
def seeded(tmp_path, upstream, plan, monkeypatch):
    base = tmp_path / "p41"
    monkeypatch.setattr(screen, "_engine_git_info", lambda: ("fixture", False))
    monkeypatch.setattr(screen, "audit_game", lambda *args: "verified")
    with ledger.opened(base, upstream, plan, fresh=True) as root:
        return root


@pytest.mark.parametrize("role", ("A", "B"))
def test_substitution_pauses_before_any_score(role, monkeypatch, plan):
    pairs = [pair(i) for i in range(6)]
    pairs[5][1]["decisions"][1 if role == "A" else 0]["deadline_fallback"] = True
    monkeypatch.setattr(screen.arena, "_game_score", lambda *args: pytest.fail("unsafe result scored"))
    with pytest.raises(screen.Unsafe, match="substitution") as caught:
        screen.audited_scores(None, pairs, plan, screen.Safety())
    assert caught.value.report["deadline_fallback"][role] == 1
    assert caught.value.report["phases"][role]["MAIN"]["deadline_fallback"] == 1
    assert len(caught.value.report["gc"]["misses"]) == 1


def test_resume_missing_pairs_without_reading_unfinished_cohort(seeded, plan, monkeypatch):
    def interrupt(folder, missing, current):
        assert missing == list(range(27300, 27306))
        write_pair(folder, missing[0])
        raise InterruptedError

    with monkeypatch.context() as patch:
        patch.setattr(screen, "dispatch", interrupt)
        patch.setattr(screen, "load_json", lambda *args: pytest.fail("looked before cohort completed"))
        with pytest.raises(InterruptedError):
            screen.screen(seeded, plan)
    first = seeded / "screen/27300"
    assert not (first / "receipt.json").exists()
    calls = []

    def resume(folder, missing, current):
        if calls:
            assert (folder.parent / str(int(folder.name) - 6) / "receipt.json").is_file()
        calls.append(missing)
        for seed in missing:
            write_pair(folder, seed)

    monkeypatch.setattr(screen, "dispatch", resume)
    seal = screen.screen(seeded, plan)
    assert calls[0] == list(range(27301, 27306))
    assert len(calls) == 6 and seal["pairs"] == 36 and seal["decision"] == "H1"
    assert not (seeded / "21115.json").exists()
    assert screen.verify_closed(seeded, plan) == seal
    assert len(calls) == 6
    (first / "27300.json").write_bytes(b"[]")
    with pytest.raises(ValueError, match="misordered"):
        screen.verify_closed(seeded, plan)


def test_missing_receipt_or_orphan_pauses_before_dispatch(seeded, plan, monkeypatch):
    monkeypatch.setattr(screen, "dispatch", lambda *args: pytest.fail("unexpected dispatch"))
    folder = seeded / "screen/27300"
    folder.mkdir()
    ledger.publish(folder / "schedule.json", dict(version=1, seeds=list(range(27300, 27306)),
                                                 previous_sha256=ledger.digest(encode(plan))))
    (folder / "replays").mkdir()
    (folder / "replays/27300-a0.json").write_bytes(b"partial")
    with pytest.raises(ValueError, match="orphan"):
        screen.screen(seeded, plan)
    (seeded / "screen/27306").mkdir()
    with pytest.raises(ValueError, match="missing cohort receipt"):
        screen.screen(seeded, plan)


@pytest.mark.parametrize("path", ["genesis.json", "plan.json", "pause.json", "21115", "21116.json", ".stale.tmp"])
def test_ledger_fails_closed(seeded, plan, upstream, path):
    (seeded / path).write_bytes(b"changed")
    with pytest.raises(ValueError):
        with ledger.opened(seeded.parents[1], upstream, plan):
            pytest.fail("ledger accepted")
    with pytest.raises(FileExistsError):
        with ledger.opened(seeded.parents[1], upstream, plan, fresh=True):
            pytest.fail("reinitialized")


@pytest.mark.parametrize("name", ["20992.json", "phase3/genesis.json", "phase3/plans/8.json", "phase3/21115.json"])
def test_changed_ancestor_is_never_repaired(upstream, name):
    artifact = upstream / "heldout" / name
    artifact.write_bytes(b"changed")
    with pytest.raises(ValueError):
        ledger.verify_ancestors(upstream)
    assert artifact.read_bytes() == b"changed"


def test_confirmation_requires_audited_h1_and_matching_owner_digest(seeded, plan, upstream, monkeypatch):
    def reserve(pin):
        return ledger.claim_confirmation(seeded.parents[1], upstream, plan, approved_screen_sha256=pin)

    with pytest.raises(ValueError):
        reserve("missing")
    assert not (seeded / "21115.json").exists()

    def play(folder, missing, current):
        for seed in missing:
            write_pair(folder, seed)

    monkeypatch.setattr(screen, "dispatch", play)
    seal = screen.screen(seeded, plan)
    with pytest.raises(ValueError, match="reviewed"):
        reserve("wrong")
    assert not (seeded / "21115.json").exists()
    pin = ledger.digest(encode(seal))
    assert reserve(pin) == reserve(pin) == seeded / "21115"
    (seeded / "21115.json").unlink()
    with pytest.raises(ValueError, match="unclaimed"):
        reserve(pin)


def test_safe_h0_seals_but_cannot_reserve(seeded, plan, upstream, monkeypatch):
    def lose(folder, missing, current):
        for seed in missing:
            write_pair(folder, seed)
            games = pair(seed)
            for game in games:
                game["winner"] = 1 - game["a_seat"]
            (folder / f"{seed}.json").write_bytes(encode(games))

    monkeypatch.setattr(screen, "dispatch", lose)
    seal = screen.screen(seeded, plan)
    assert seal["decision"] == "H0" and seal["pairs"] == 30
    with pytest.raises(ValueError, match="reviewed"):
        ledger.claim_confirmation(seeded.parents[1], upstream, plan,
                                  approved_screen_sha256=ledger.digest(encode(seal)))
    assert not (seeded / "21115.json").exists()


def test_pause_before_next_dispatch_and_fail_closed_on_missing_genesis(seeded, plan, upstream, monkeypatch):
    base = seeded.parents[1]
    (base / "STOP").touch()
    monkeypatch.setattr(screen, "dispatch", lambda *args: pytest.fail("unexpected dispatch"))
    assert screen.screen(seeded, plan) is None
    (seeded / "genesis.json").unlink()
    with pytest.raises(ValueError, match="genesis"):
        with ledger.opened(base, upstream, plan):
            pytest.fail("missing genesis")
    assert not (seeded / "genesis.json").exists()


def test_worker_does_not_replace_journals(tmp_path, monkeypatch, plan):
    plan["screen"].update(specs=["a", "b"], agents=[{}, {}])
    monkeypatch.setattr(screen, "_engine_git_info", lambda: ("fixture", False))
    (tmp_path / "27300.lock").write_bytes(b"1")

    def play(seed, directory, specs, agents, deadline, trace):
        assert trace and deadline == 5
        write_pair(directory, seed)
        return seed

    monkeypatch.setattr(screen.cycle_arena, "_play", play)
    assert screen.worker(tmp_path, 27300, plan) == 27300
    with pytest.raises(ValueError, match="already started"):
        screen.worker(tmp_path, 27300, plan)


def test_post_review_confirmation_only_runs_by_explicit_call(seeded, plan, upstream, monkeypatch):
    calls = []

    def play(folder, missing, current):
        calls.append(list(missing))
        for seed in missing:
            write_pair(folder, seed)

    monkeypatch.setattr(screen, "dispatch", play)
    monkeypatch.setattr(screen, "cpu", lambda: None)
    monkeypatch.setattr(screen, "make_plan", lambda t49: plan)
    monkeypatch.setattr(ledger, "BASE", seeded.parents[1])
    seal = screen.screen(seeded, plan)
    assert len(calls) == 6 and not (seeded / "21115.json").exists()
    pin = ledger.digest(encode(seal))
    result = screen.run_confirmation(approved_screen_sha256=pin)
    assert result["paired"]["complete_pairs"] == 123 and result["promote"]
    assert calls[-1] == list(range(21115, 21238))
    assert screen.run_confirmation(approved_screen_sha256=pin) == result
    assert len(calls) == 7


def test_deployment_check_binds_completed_confirmation_and_stays_outside_ledger(seeded, plan, upstream,
                                                                                monkeypatch):
    calls = []

    def play(folder, missing, current):
        calls.append((current.get("stage", "screen"), list(missing)))
        for seed in missing:
            write_pair(folder, seed)

    monkeypatch.setattr(screen, "dispatch", play)
    monkeypatch.setattr(screen, "cpu", lambda: None)
    monkeypatch.setattr(screen, "make_plan", lambda t49: plan)
    base = seeded.parents[1]
    monkeypatch.setattr(ledger, "BASE", base)
    with pytest.raises(ValueError, match="completed confirmation"):
        screen.run_deployment(confirmation_receipt_sha256="missing")
    seal = screen.screen(seeded, plan)
    screen.run_confirmation(approved_screen_sha256=ledger.digest(encode(seal)))
    pin = ledger.digest((seeded / "21115" / "receipt.json").read_bytes())
    with pytest.raises(ValueError, match="completed confirmation"):
        screen.run_deployment(confirmation_receipt_sha256="wrong")
    assert not (base / "deployment").exists()
    ledger_files = sorted(p.relative_to(seeded) for p in seeded.rglob("*"))
    result = screen.run_deployment(confirmation_receipt_sha256=pin)
    assert result["paired"]["complete_pairs"] == 24 and result["red_flag"] is False
    assert result["confirmation_receipt_sha256"] == pin
    assert calls[-1] == ("deployment", list(range(27900, 27924)))
    assert sorted(p.relative_to(seeded) for p in seeded.rglob("*")) == ledger_files
    assert screen.run_deployment(confirmation_receipt_sha256=pin) == result
    assert len(calls) == 8


def test_deployment_check_refuses_a_paused_ledger(seeded, plan, upstream, monkeypatch):
    monkeypatch.setattr(screen, "cpu", lambda: None)
    monkeypatch.setattr(screen, "make_plan", lambda t49: plan)
    monkeypatch.setattr(ledger, "BASE", seeded.parents[1])
    (seeded / "pause.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="paused"):
        screen.run_deployment(confirmation_receipt_sha256="any")
    assert not (seeded.parents[1] / "deployment").exists()
