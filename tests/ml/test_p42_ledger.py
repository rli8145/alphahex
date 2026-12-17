"""Synthetic ledgers and panel receipts only. No game, fit or live directory access."""

import pytest

pytest.importorskip("torch")

from catan_ml import heldout, p42, p42_contract as c, p42_ledger as ledger, p42_panels as panels
from catan_ml._validation import load_json
from catan_ml.self_play import encode


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    monkeypatch.setattr(c, "ROOT", tmp_path / "p42")
    monkeypatch.setattr(ledger.prior, "BASE", tmp_path / "p41")
    monkeypatch.setattr(ledger.prior, "T49", tmp_path / "t49")
    monkeypatch.setattr(ledger.panel, "dispatch", lambda *a: pytest.fail("dispatched"))
    monkeypatch.setattr(p42.games, "collect", lambda *a: pytest.fail("generated"))
    monkeypatch.setattr(p42, "fit_cycle", lambda *a: pytest.fail("trained"))


def upstream(monkeypatch):
    prior = ledger.prior
    monkeypatch.setattr(prior, "verify_ancestors", lambda path: None)
    root = prior.BASE / "heldout/phase4"
    journal = root / "21115"
    journal.mkdir(parents=True)
    (root / "screen").mkdir()
    (root / "lock").touch()
    stage = dict(block=prior.BLOCK, deadline_s=10, margin_ms=750, specs=["a", "b"], agents=[{}, {}])
    plan = dict(version=1, protocol_sha256=prior.PROTOCOL, manifest_sha256=ledger.CHAMPION_PIN,
                screen=dict(block=[27300, 600]), deployment=dict(block=[27900, 24]), confirmation=stage)
    seal = dict(plan_sha256=ledger.pin(plan), decision="H1")
    binding = dict(version=1, cycle=6, blocks={"confirmation": prior.BLOCK}, plan=plan,
                   screen_sha256=ledger.pin(seal))
    claim = heldout.claim_for(binding, "confirmation", stage["specs"], stage["agents"])
    receipt = dict(seeds=list(range(21115, 21238)), previous_sha256=ledger.pin(seal), promote=True,
                   paired=dict(complete_pairs=123, excluded_pairs=0, score_ci95=[.54, .7]))
    for path, record in (("genesis", prior.GENESIS), ("plan", plan), ("closed", seal),
                         ("21115", claim), ("21115/receipt", receipt)):
        (root / f"{path}.json").write_bytes(encode(record))
    deployed = prior.BASE / "deployment"
    (deployed / "replays").mkdir(parents=True)
    seeds = list(range(27900, 27924))
    for name in ("schedule", *seeds):
        (deployed / f"{name}.json").write_bytes(b"{}")
    (deployed / "27900.lock").write_bytes(b"1")
    check = dict(seeds=seeds, confirmation_receipt_sha256=ledger.pin(receipt), red_flag=False,
                 paired=dict(complete_pairs=24, excluded_pairs=0, score=.6))
    (deployed / "receipt.json").write_bytes(encode(check))
    return root, ledger.pin(receipt)


@pytest.mark.parametrize("bad", ["claim", "seal", "plan", "orphan", "pin", "receipt", "pause",
                                 "deployment", "deployment-pause", "deployment-unbound", "deployment-pair"])
def test_predecessor_must_be_sealed(monkeypatch, bad):
    root, pin = upstream(monkeypatch)
    header = ledger.genesis(pin)
    assert header["first"] == 21238
    deployed = ledger.prior.BASE / "deployment"
    if bad == "pin":
        pin = "wrong"
    elif bad == "deployment":
        (deployed / "receipt.json").unlink()
    elif bad == "deployment-pause":
        (deployed / "pause.json").write_bytes(b"{}")
    elif bad == "deployment-unbound":
        record = load_json((deployed / "receipt.json").read_bytes())
        (deployed / "receipt.json").write_bytes(encode(dict(record, confirmation_receipt_sha256="other")))
    elif bad == "deployment-pair":
        (deployed / "27923.json").unlink()
    else:
        file = {"claim": "21115", "seal": "closed", "plan": "plan", "orphan": "21238",
                "receipt": "21115/receipt", "pause": "pause"}[bad]
        (root / f"{file}.json").write_bytes(b"{}")
    with pytest.raises((ValueError, KeyError)):
        ledger.genesis(pin)
    assert not c.ROOT.exists()


@pytest.fixture
def book(monkeypatch):
    monkeypatch.setattr(ledger, "genesis", lambda approved, **kw: dict(version=1, confirmation_sha256="pin"))
    ledger.initialize("pin")
    return c.ROOT / "heldout"


def test_claim_generation_and_no_reconstruction(book):
    p = p42.make_plan(10, [], {}, "a", 1)
    (c.ROOT / "cycle10/qualifier").mkdir(parents=True)
    ledger.publish(book / "plans/10.json", p)
    qualifier = dict(paired=dict(score=.6))
    ledger.publish(c.ROOT / "cycle10/qualifier/receipt.json", qualifier)
    proof = ledger.pin(qualifier)
    settings = dict(specs=["a", "b"], agents=[{"hidden": "ismcts-v1"}, {}])
    with pytest.raises(ValueError, match="qualifying evidence"):
        ledger.reserve(book, p, settings, "wrong", verify=False)
    assert not ledger.entries(book / "claims")
    folder = ledger.reserve(book, p, settings, proof, verify=False)
    assert folder == book / "claims/21238" and ledger.inventory(book)[2] == 21361
    assert ledger.reserve(book, p, settings, proof, verify=True) == folder
    for changed in (dict(settings, agents=[{}, {}]), dict(settings, specs=["b", "a"])):
        with pytest.raises(ValueError):
            ledger.reserve(book, p, changed, proof, verify=False)
    with pytest.raises(ValueError):
        ledger.reserve(book, p, settings, "changed", verify=False)
    path = folder.with_suffix(".json")
    path.unlink()
    with pytest.raises(ValueError, match="orphaned"):
        ledger.reserve(book, p, settings, proof, verify=False)
    assert not path.exists()
    folder.rmdir()
    with pytest.raises(ValueError, match="missing held-out claim"):
        ledger.reserve(book, p, settings, proof, verify=False)


@pytest.mark.parametrize("problem", ["pause", "missing", "gap", "journal", "plan", "extra", "reset"])
def test_ledger_refuses_damage(book, problem):
    if problem == "reset":
        with pytest.raises(FileExistsError):
            ledger.initialize("pin")
        return
    if problem == "missing":
        (book / "genesis.json").unlink()
    elif problem == "journal":
        (book / "claims/21238.json").touch()
    elif problem == "plan":
        (book / "plans/11.json").touch()
    elif problem == "gap":
        (book / "claims/21361.json").touch()
    else:
        (book / f"{problem}.json").touch()
    with pytest.raises((ValueError, FileNotFoundError)):
        with ledger.opened():
            pytest.fail("opened damaged ledger")


@pytest.mark.parametrize("score,lower,stages,decision", [
    (.525, .6, ["qualifier"], "retain"),
    (.6, .525, ["qualifier", "confirmation"], "retain"),
    (.6, .525001, ["qualifier", "confirmation", "deployment"], "promote"),
])
def test_gate_order_and_strict_thresholds(book, monkeypatch, score, lower, stages, decision):
    plan = p42.make_plan(10, [], {}, "a", 1)
    candidate = dict(spec="new", manifest_sha256="new-hash")
    calls = []

    def panel(_, root, p, model, stage, previous, **kw):
        assert p is plan and model is candidate
        calls.append(stage)
        return dict(paired=dict(score=score if stage == "qualifier" else .49, score_ci95=[lower, .8]))

    monkeypatch.setattr(panels, "run_panel", panel)
    summary = panels.evaluate(book, c.ROOT / "cycle10", plan, "fit", candidate, 2)
    assert calls == stages and summary["decision"] == decision
    assert summary["red_flag"] == (decision == "promote")
    assert summary["consecutive_retains"] == (0 if decision == "promote" else 3)
    assert summary["champion"]["spec"] == ("new" if decision == "promote" else plan["incumbent"])


@pytest.mark.parametrize("fault,reason", [
    ("deadline_fallback", "deadline substitution"),
    ("late_proven_win", "late proven win"),
    ("truncated", "cap or failed game"),
    ("failure", "cap or failed game"),
    ("recorder_failure", "cap or failed game"),
])
def test_unsafe_wave_pauses_before_next_wave_and_before_score(book, monkeypatch, fault, reason):
    plan = p42.make_plan(10, [], {}, "a", 1)
    root = c.ROOT / "cycle10"
    root.mkdir()
    ledger.publish(book / "plans/10.json", plan)
    monkeypatch.setattr(panels, "settings", lambda *a: {})
    monkeypatch.setattr(ledger.panel, "sample", lambda *a, **kw: pytest.fail("scored incomplete sample"))
    calls = []

    def dispatch(folder, wave, context):
        calls.append(wave)
        for seed in wave:
            d = dict(seat=1, phase="MAIN", latency_s=4.1, deadline_fallback=False, late_proven_win=False,
                     gc=dict(version=1, count=0, seconds=0., events=[]))
            game = dict(seed=seed, a_seat=0, decisions=[d], truncated=False, stop_reason="finished",
                        failure=None, recorder_failure=None)
            other = dict(game, a_seat=1, decisions=[d.copy()])
            if fault in d:
                d.update({fault: True}, latency_s=5.1)
            else:
                game[fault] = True
            (folder / f"{seed}.json").write_bytes(encode([game, other]))

    monkeypatch.setattr(ledger.panel, "dispatch", dispatch)
    with pytest.raises(ledger.panel.Unsafe, match=reason):
        panels.run_panel(book, root, plan, {}, "qualifier", "fit")
    assert calls == [list(range(27230, 27236))]
    pause = load_json((book / "pause.json").read_bytes())
    assert pause["reason"] == reason
    assert pause["safety"]["deadline_fallback"] == {"A": 0, "B": 6 if fault == "deadline_fallback" else 0}
    with pytest.raises(ValueError, match="paused"):
        ledger.check_header(book)


def test_plan_pinned_before_generation_and_no_restart_drift(book, monkeypatch):
    monkeypatch.setattr(p42, "_engine_git_info", lambda: ("a", False))
    monkeypatch.setattr(p42, "resolve", lambda *a: None)

    def interrupt(name, workers):
        plan = load_json((book / "plans/10.json").read_bytes())
        assert (c.ROOT / "cycle10/plan.json").read_bytes() == encode(plan)
        assert name == "p42-cycle10" and workers == 10
        raise InterruptedError

    monkeypatch.setattr(p42.games, "collect", interrupt)
    with pytest.raises(InterruptedError):
        p42.run(10)
    monkeypatch.setattr(p42, "_engine_git_info", lambda: ("b", False))
    with pytest.raises(ValueError, match="changed"):
        p42.run(10)
    with pytest.raises(ValueError, match="current cycle"):
        p42.run(11)


def test_staged_cycle_reverifies_and_carries_champion(book, monkeypatch):
    """Exercise coordinator and durable files with no actors or actual samples."""
    monkeypatch.setattr(p42, "_engine_git_info", lambda: ("a", False))
    monkeypatch.setattr(p42, "resolve", lambda *a: None)
    monkeypatch.setattr(p42, "verify_fit", lambda *a: None)

    def artifacts(root, plan, through):
        for name in ("fit", "manifest", "corpus"):
            ledger.publish(root / f"{name}.json", {"cycle": plan["cycle"]})

    monkeypatch.setattr(p42, "train", artifacts)
    monkeypatch.setattr(panels, "settings", lambda p, a, s: dict(specs=[a["spec"], p["incumbent"]],
                                                               agents=[{}, {}], block=p["blocks"][s]))
    monkeypatch.setattr(ledger.panel, "inventory", lambda folder, block: [])
    calls = []

    def sample(folder, block, context, binding, safety, verify):
        assert verify
        calls.append(context["stage"])
        if context["stage"] == "confirmation":
            assert folder == book / "claims/21238"
            assert (book / "claims/21238.json").read_bytes() == (c.ROOT / "cycle10/claim.json").read_bytes()
        return block, dict(version=1, previous_sha256=binding, safety={})

    monkeypatch.setattr(ledger.panel, "sample", sample)
    monkeypatch.setattr(ledger.arena, "_paired_analysis", lambda block: dict(
        complete_pairs=len(block), excluded_pairs=0, score=.625, score_ci95=[.53, .72]))
    assert p42.run(10, "fit")["stage"] == "fit" and not calls
    assert p42.run(10, "qualifier")["stage"] == "qualifier" and not ledger.entries(book / "claims")
    assert p42.run(10, "confirmation")["stage"] == "confirmation"
    assert "deployment" not in calls
    assert p42.run(10, "qualifier")["stage"] == "qualifier" and calls[-1] == "qualifier"
    result = p42.run(10)
    assert result["decision"] == "promote" and p42.run(10) == result
    assert p42.run(11, "generate")["stage"] == "generate"
    follow = load_json((book / "plans/11.json").read_bytes())
    assert follow["previous_sha256"] == ledger.pin(result)
    assert follow["incumbent"] == result["candidate"]["spec"]
    assert follow["blocks"]["confirmation"] == [21361, 123]
    (book / "claims/21238/receipt.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="changed"):
        p42.run(11, "fit")


def test_deployment_red_flag_is_bound_but_does_not_block(monkeypatch):
    root, pin = upstream(monkeypatch)
    clean = ledger.genesis(pin)
    deployed = ledger.prior.BASE / "deployment"
    record = load_json((deployed / "receipt.json").read_bytes())
    (deployed / "receipt.json").write_bytes(encode(dict(record, red_flag=True)))
    flagged = ledger.genesis(pin)
    assert flagged["previous_sha256"] != clean["previous_sha256"]
