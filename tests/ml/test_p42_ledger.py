"""Synthetic ledgers and panel receipts only. No game, fit or live directory access."""

import pytest

pytest.importorskip("torch")

from catan_ml import heldout, p42, p42_contract as c, p42_ledger as ledger, p42_panels as panels, phase2_fit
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


def test_original_genesis_and_v5_plans_chain_into_amendment(monkeypatch):
    _, pin = upstream(monkeypatch)
    book = c.ROOT / "heldout"
    for name in ("plans", "claims", "results"):
        (book / name).mkdir(parents=True)
    (book / "lock").touch()
    header = ledger.genesis(pin)
    protocol = "f239568d071596b02c35161d3fb82d58b8d0d681176c71bcdf5ce440e7506e8d"
    assert header["protocol_sha256"] == protocol and header["version"] == 1
    ledger.publish(book / "genesis.json", header)
    champion = p42.model(ledger.prior.T49 / "phase2/cycle6", ledger.CHAMPION_PIN)
    history = []
    for n, base, dev in [(10, 4000000, 27230), (11, 4100000, 27248)]:
        # Construct the pre-amendment bytes independently of the new plan builder.
        old = dict(version=5, cycle=n, sha="old", started_ns=n, protocol_sha256=protocol,
                   previous_sha256=ledger.pin(history[-1] if history else header),
                   environment=dict(python=p42.platform.python_version(), torch=str(p42.torch.__version__),
                                    numpy=p42.numpy.__version__, registry=p42.AGENT_REGISTRY_VERSION,
                                    suite=p42.arena.SUITE_VERSION, arena=p42.arena.ARENA_REPORT_VERSION,
                                    gc_trace=p42.GC_TRACE_VERSION, threads=1, device="cpu", target_vp=15,
                                    max_turns=300, max_actions=60000),
                   timing=dict(qualifier=[5, 500], confirmation=[10, 750], deployment=[15, 1000]),
                   teacher=dict(**champion, full=90, depth=6, breadth=9, cheap=1, cheap_depth=1, cheap_breadth=4),
                   incumbent=champion["spec"], gen_workers=10, panel_workers=6,
                   blocks=dict(train=[base, 3000], val=[base+20000, 240], eval=[base+30000, 240],
                               probe=[base+40000, 60], qualifier=[dev, 12], deployment=[dev+12, 6],
                               confirmation=[21238, 123]), replay_cycles=list(range(10, n+1)))
        path = book / f"plans/{n}.json"
        ledger.publish(path, old)
        root = c.ROOT / f"cycle{n}"
        root.mkdir()
        ledger.publish(root / "plan.json", old)
        saved = p42.checked(path, *c.plan_schema(n))
        plan = p42.make_plan(n, history, ledger.check_header(book), saved["sha"], saved["started_ns"])
        ledger.exact(path, plan)
        ledger.exact(root / "plan.json", plan)
        history.append(dict(champion=champion, confirmation=None, consecutive_retains=n-9, plan_sha256=ledger.pin(plan)))

    amended = p42.make_plan(12, history, ledger.check_header(book), "new", 12)
    assert amended["version"] == 6 and amended["amendment_sha256"] == c.AMENDMENT
    assert amended["protocol_sha256"] == protocol and amended["previous_sha256"] == ledger.pin(history[-1])
    assert phase2_fit.cycle_settings(amended, "policy") == phase2_fit.cycle_settings(old, "policy")
    path = c.ROOT / "cycle12/plan.json"
    path.parent.mkdir()
    ledger.publish(path, amended)
    names = [phase2_fit.corpus_name(amended, n) for n in amended["replay_cycles"]]
    assert names == ["p42-cycle11", "p42-cycle12"]
    assert [p42.games.config(name)["blocks"]["train"][0] for name in names] == [4100000, 4200000]
    path.write_bytes(encode(dict(amended, amendment_sha256="changed")))
    with pytest.raises(ValueError, match="incompatible"):
        p42.games.config(names[-1])
    monkeypatch.setattr(c, "AMENDMENT", "wrong")
    with pytest.raises(ValueError, match="amendment changed"):
        p42.make_plan(12, history, header, "new", 12)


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
    monkeypatch.setattr(panels, "settings", lambda p, a, s: dict(block=p["blocks"][s]))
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


@pytest.mark.parametrize("count,threshold,above", [(12, .40, "continue"), (24, .45, "continue"), (36, .525, "qualify")])
def test_exact_amended_thresholds(count, threshold, above):
    # The exact thresholds are not attainable on the discrete pair-score grid.
    assert ledger.look_decision(count, threshold) == "retain"
    assert ledger.look_decision(count, threshold + 1e-10) == above
    with pytest.raises(ValueError, match="invalid qualifier look"):
        ledger.look_decision(count - 1, .9)


@pytest.fixture
def qualifier(book, monkeypatch):
    """Exercise real inventory, telemetry, paired scoring and receipts with synthetic journals."""
    history = [dict(champion=dict(spec="champ", manifest_sha256="pin"), confirmation=None,
                    consecutive_retains=i) for i in (1, 2)]
    plan = p42.make_plan(12, history, {}, "new", 1)
    ledger.publish(book / "plans/12.json", plan)
    monkeypatch.setattr(panels, "settings", lambda p, a, s: dict(block=p["blocks"][s], deadline_s=5, margin_ms=500))
    monkeypatch.setattr(ledger.panel, "audit_game", lambda folder, game, context: ledger.pin(game))
    start = plan["blocks"]["qualifier"][0]
    dispatched, scored = [], []
    wins = [24, 24, 24]
    interrupt = set()

    def dispatch(folder, wave, context):
        end = int(folder.name)
        assert context["qualifier"]["block"] == [start + end - 12, 12]
        assert len(wave) <= 6 and all(start + end - 12 <= s < start + end for s in wave)
        for seed in wave:
            if seed in interrupt:
                raise InterruptedError
            dispatched.append(seed)
            group, index = divmod(seed - start, 12)
            d = dict(seat=0, phase="MAIN", latency_s=4., deadline_fallback=False, late_proven_win=False,
                     telemetry_error=None, gc=dict(version=1, count=0, seconds=0., events=[]))
            pair = [dict(seed=seed, a_seat=a, winner=a if 2*index+a < wins[group] else 1-a,
                         decisions=[d], truncated=False, stop_reason="finished", failure=None, recorder_failure=None)
                    for a in (0, 1)]
            ledger.publish(folder / f"{seed}.json", pair)

    original = ledger.arena._game_score

    def score(game):
        # Even the first individual score must wait for the entire group.
        boundary = ((game["seed"] - start) // 12 + 1) * 12
        assert set(range(start, start + boundary)) <= set(dispatched)
        scored.append(game["seed"])
        return original(game)

    monkeypatch.setattr(ledger.panel, "dispatch", dispatch)
    monkeypatch.setattr(ledger.arena, "_game_score", score)
    root = c.ROOT / "cycle12"
    root.mkdir()

    def run(*, verify=False):
        return panels.run_panel(book, root, plan, {}, "qualifier", "fit", verify=verify)

    return run, plan, root, dispatched, scored, wins, interrupt


@pytest.mark.parametrize("counts,decisions", [
    ([9, 24, 24], ["retain"]),
    ([12, 9, 24], ["continue", "retain"]),
    ([24, 0, 13], ["continue", "continue", "retain"]),
    ([10, 12, 16], ["continue", "continue", "qualify"]),
])
def test_audited_amended_looks(qualifier, counts, decisions):
    run, plan, root, dispatched, scored, wins, _ = qualifier
    wins[:] = counts
    result = run()
    assert result["version"] == 2 and [look["decision"] for look in result["looks"]] == decisions
    n = len(decisions) * 12
    assert result["paired"]["complete_pairs"] == n
    for i, look in enumerate(result["looks"], 1):
        assert look["pairs"] == i * 12 and look["score"] == sum(counts[:i]) / (i * 24)
        path = root / f"qualifier/{i*12}/receipt.json"
        assert look["group_sha256"] == ledger.digest(path.read_bytes())
    assert ledger.qualified(plan, result) == (decisions[-1] == "qualify")
    assert run(verify=True) == result
    assert dispatched == list(range(25682, 25682+n)) and set(scored) == set(dispatched)
    if n < 36:
        (root / f"qualifier/{n+12}").mkdir()
        with pytest.raises(ValueError, match="past stopping"):
            run(verify=True)
    else:
        with pytest.raises(ValueError, match="qualifier evidence"):
            ledger.qualified(plan, dict(result, looks=result["looks"][:1]))


def test_resume_amended_qualifier(qualifier, book):
    run, plan, root, dispatched, scored, wins, interrupt = qualifier
    wins[:] = [12, 12, 14]
    interrupt.add(25682 + 17)
    with pytest.raises(InterruptedError):
        run()
    assert dispatched == list(range(25682, 25682+17))
    assert set(scored) == set(dispatched[:12])
    first = (root / "qualifier/12/receipt.json").read_bytes()
    interrupt.clear()
    resumed = run()
    assert dispatched == list(range(25682, 25682+36))
    assert (root / "qualifier/12/receipt.json").read_bytes() == first
    assert run(verify=True) == resumed
    other = c.ROOT / "uninterrupted"
    other.mkdir()
    dispatched.clear()
    fresh = panels.run_panel(book, other, plan, {}, "qualifier", "fit")
    assert encode(resumed) == encode(fresh)
    (root / "qualifier/24/receipt.json").unlink()
    with pytest.raises(ValueError, match="missing sealed group"):
        run()


def test_amended_unsafe_second_group_pauses_before_score(qualifier, book):
    run, plan, root, dispatched, scored, _, interrupt = qualifier
    interrupt.add(25682 + 13)
    with pytest.raises(InterruptedError):
        run()
    path = root / "qualifier/24/25694.json"
    pair = load_json(path.read_bytes())
    pair[0]["decisions"][0]["deadline_fallback"] = True
    path.write_bytes(encode(pair))
    interrupt.clear()
    with pytest.raises(ledger.panel.Unsafe, match="deadline substitution"):
        panels.evaluate(book, root, plan, "fit", {}, 2)
    assert len(dispatched) == 13 and set(scored) == set(dispatched[:12])
    assert (book / "pause.json").is_file() and not (root / "qualifier/receipt.json").exists()
    assert not ledger.entries(book / "claims") and not ledger.entries(book / "results")


def test_futility_counts_as_one_retention_and_never_claims(qualifier, book):
    _, plan, root, dispatched, _, wins, _ = qualifier
    wins[:] = [9, 24, 24]
    summary = panels.evaluate(book, root, plan, "fit", {}, 2)
    assert summary["decision"] == "retain" and summary["consecutive_retains"] == 3
    assert summary["confirmation"] is summary["deployment"] is None
    assert len(dispatched) == 12 and not ledger.entries(book / "claims")


def test_legacy_receipt_remains_fixed_sample(book, monkeypatch):
    plan = p42.make_plan(10, [], {}, "old", 1)
    config = dict(block=[27230, 12], deadline_s=5, margin_ms=500)
    binding = ledger.pin([plan, {}, "qualifier", config, "fit"])
    root = c.ROOT / "cycle10"
    folder = root / "qualifier"
    folder.mkdir(parents=True)
    block = list(range(27230, 27242))
    schedule = dict(version=1, seeds=block, previous_sha256=binding)
    ledger.publish(folder / "schedule.json", schedule)
    for s in block:
        pair = [dict(seed=s, a_seat=a, winner=0, failure=None) for a in (0, 1)]
        ledger.publish(folder / f"{s}.json", pair)
    scores = [.5] * 12
    journals = [ledger.digest((folder / f"{s}.json").read_bytes()) for s in block]
    paired = ledger.arena._paired_analysis([load_json((folder / f"{s}.json").read_bytes()) for s in block])
    old = dict(**schedule, pair_scores=scores, safety={}, journals=journals, replays=[],
               paired=paired, settings=config)
    ledger.publish(folder / "receipt.json", old)
    monkeypatch.setattr(panels, "settings", lambda *a: config)
    monkeypatch.setattr(ledger.panel, "audited_scores", lambda *a: (scores, {}, []))
    assert panels.run_panel(book, root, plan, {}, "qualifier", "fit", verify=True) == old
