"""Exercise scale gates without playing any arena seeds."""

import gzip

import pytest

pytest.importorskip("torch")

from catan_eval.agents import create_agent
from catan_eval.arena import ML_SCALE_SEEDS, SUITES
from catan_ml import scale, scale_data
from catan_ml.leaf import digest, save_models, schema
from catan_ml.observation_value import ObservationValueNetwork
from catan_ml.policy_model import PolicyNetwork
from catan_ml.self_play import _collect, atomic, encode


def plan(n=2, history=None):
    return scale.make_plan(n, history or [], 8, 6, "abc", 1)


def test_blocks_and_window():
    history, used = [], set()
    for n in range(2, 4):
        p = plan(n, history)
        assert p["replay_cycles"] == list(range(max(n-1, 2), n+1))
        for stage in p["blocks"]:
            block = set(scale.seeds(p, stage))
            if stage == "final":
                assert block == set(range(24000, 24123))
                continue
            assert not used.intersection(block)
            used.update(block)
            if stage in ("train", "eval", "val", "probe"):
                assert all(s in ML_SCALE_SEEDS and s < 1100000 for s in block)
            elif stage == "confirmation":
                assert block <= set(SUITES["heldout2"]) and max(block) < 24000
            else:
                assert block <= set(SUITES["dev2"])
        history.append({"lineage": {"promotions": []}, "confirmation": {}})
    with pytest.raises(ValueError):
        plan(4, history)
    from catan_ml import phase2
    phase2_dev = set()
    for n in (4, 5, 6):
        p2 = phase2.make_plan(n, "abc", 1, 20992)
        phase2_dev.update(s for stage in p2["blocks"] if stage in ("screen", "qualifier", "tracking")
                          for s in scale.seeds(p2, stage))
    assert phase2_dev and not used & phase2_dev
    assert scale.make_plan(2, [], 12, 6, "abc", 1)["gen_workers"] == 12
    with pytest.raises(ValueError):
        scale.make_plan(2, [], 13, 6, "abc", 1)


def test_promoted_actor_and_resume(tmp_path, monkeypatch):
    save_models(tmp_path, PolicyNetwork("scorer", 64), ObservationValueNetwork(32, len(schema()["names"])), {})
    manifest = tmp_path / "manifest.json"
    spec = scale.spec_for(tmp_path, "cycle-blend")
    with pytest.raises(ValueError):
        create_agent(spec)
    previous = {"lineage": {"promotions": [{"spec": spec, "manifest_sha256": digest(manifest)}]},
                "confirmation": {}}
    p = plan(3, [previous])
    assert p["incumbent"] == spec and p["blocks"]["confirmation"] == [21115, 123]
    teacher = p["teacher"]
    actor = scale_data.ScaleActor(teacher)
    assert actor.bots["full"].leaf_weight == .5 and actor.bots["full"].iterations == 24
    assert actor.bots["cheap"].iterations == 1
    seed = 1999999
    p["blocks"]["train"] = [seed, 1]
    rows = scale_data.recorder(p, "train", seed)
    game, _ = _collect(rows, [actor, scale_data.ScaleActor(teacher)], 2)
    assert all(pos["chooser"]["provenance"]["teacher_observation"] == "fair" for pos in game["positions"])
    atomic(tmp_path / "games" / f"{seed}.json.gz", gzip.compress(encode(game)))
    monkeypatch.setattr(scale_data, "_collect", lambda *_: pytest.fail("regenerated shard"))
    assert scale_data._generate((tmp_path, p, "train", seed)) == seed
    with pytest.raises(ValueError, match="outside"):
        scale_data.recorder(p, "val", seed)
    with pytest.raises(ValueError, match="manifest"):
        scale_data.ScaleActor(dict(teacher, manifest_sha256="x"))


def fake_play(root, p, stage, label, a, b, pins):
    seeds = list(scale.seeds(p, stage))
    phase = dict(deadline_fallback=0, determinize_fallback=0, late_proven_win=0, p95_s=1.4, max_s=1.49)
    return dict(specs=[a, b], agents=[dict(name=s.split(":")[0], config={"use_value_network": False})
                                     for s in (a, b)], protocol=scale.PROTOCOL, sha=p["sha"], workers=6,
                suite="heldout2" if stage in ("confirmation", "final") else "dev2", seeds=seeds,
                verified=2*len(seeds), games=2*len(seeds), finished_games=2*len(seeds), errors={},
                truncated_games=0, telemetry_errors_by_agent={}, deadline_s=1.5,
                paired=dict(score=.625, score_ci95=[.53, .72], complete_pairs=len(seeds), excluded_pairs=0),
                latency_by_agent_and_phase={"a": {"MAIN": phase}})


def test_confirmation_fails_closed():
    p = plan()
    a = "cycle-pure:ckpt=a"
    row = fake_play(None, p, "confirmation", "", a, "mcts", {})
    assert not scale.gate(row, p, "confirmation", a)
    for key, value in (("seeds", []), ("deadline_s", 1.), ("specs", [a, "greedy"]), ("truncated_games", 1),
                       ("verified", 245), ("paired", dict(row["paired"], score_ci95=[.525, .78]))):
        assert scale.gate(dict(row, **{key: value}), p, "confirmation", a)
    with pytest.raises(ValueError):
        scale.gate(row, p, "tracking", a)
    row["latency_by_agent_and_phase"]["a"]["MAIN"]["max_s"] = 1.5
    assert scale.gate(row, p, "confirmation", a)


@pytest.mark.parametrize("passes", [False, True])
def test_tracking_independent_and_final_sealed(tmp_path, monkeypatch, passes):
    monkeypatch.setattr(scale, "supported", lambda _: True)
    monkeypatch.setattr(scale, "digest", lambda _: "pin")
    stages, history = [], []

    def play(root, p, stage, *args):
        stages.append(stage)
        row = fake_play(root, p, stage, *args)
        if stage == "tracking":
            row["errors"] = {"irrelevant": 1}
        if stage == "qualifier" and not passes:
            row["paired"]["score"] = .5
        return row

    monkeypatch.setattr(scale, "play", play)
    for n in (2, 3):
        result = scale.evaluate(tmp_path / str(n), plan(n, history), {}, history)
        history.append(result)
        assert len(result["tracking"]) == 8
        assert (result["decision"] == "promote") == passes
        assert len(result["lineage"]["promotions"]) == (n - 1 if passes else 0)
        assert scale.stopped(result) == (n == 3)
    assert result["accepted"] == passes
    assert stages.count("final") == int(passes)
    assert stages.count("confirmation") == 2 * int(passes)


def test_resume_rejects_changed_plan(tmp_path, monkeypatch):
    root = scale.directory(tmp_path, 2)
    monkeypatch.setattr(scale, "_engine_git_info", lambda: ("abc", False))
    atomic(root / "plan.json", encode(plan()))
    with pytest.raises(ValueError, match="different cycle"):
        scale.run(tmp_path, 2, 12, 6)
    atomic(root / "plan.json", encode(dict(plan(), version=0)))
    with pytest.raises(ValueError, match="unsupported"):
        scale.run(tmp_path, 2, 8, 6)


def test_resume_rechecks_promotion_and_replication(tmp_path, monkeypatch):
    monkeypatch.setattr(scale, "supported", lambda _: True)
    monkeypatch.setattr(scale, "play", fake_play)
    monkeypatch.setattr(scale, "resolve", lambda spec, pins: dict(
        name=spec.split(":")[0], config={"use_value_network": False}))
    history = []
    for n in (2, 3):
        root = scale.directory(tmp_path, n)
        p = plan(n, history)
        atomic(root / "manifest.json", b"{}")
        atomic(root / "plan.json", encode(p))
        atomic(root / "fit.json", b"{}")
        report = scale.evaluate(root, p, {}, history)
        atomic(root / "summary.json", encode(report))
        history.append(report)
    assert scale.read_history(tmp_path, 4) == history
    with pytest.raises(ValueError, match="series stopped"):
        scale.run(tmp_path, 4, 8, 6)
    for change, error in ((dict(accepted=False), "unverified acceptance"), (dict(final=None), "missing final")):
        atomic(root / "summary.json", encode(dict(report, **change)))
        with pytest.raises(ValueError, match=error):
            scale.read_history(tmp_path, 4)
    report["qualifier"]["agents"][0]["config"]["stale"] = True
    atomic(root / "summary.json", encode(report))
    with pytest.raises(ValueError, match="identity mismatch"):
        scale.read_history(tmp_path, 4)


def test_crash_after_reservation_forfeits_block_even_if_cycle_deleted(tmp_path):
    from catan_ml.heldout import next_confirmation, reserve

    assert next_confirmation(tmp_path) == 20992  # a fresh series creates its ledger first
    p = plan()
    root = scale.directory(tmp_path, 2)
    atomic(root / "plan.json", encode(p))
    journal = reserve(tmp_path, p, "confirmation", ["a", "b"], [{}, {}])
    atomic(journal / "arena" / "confirmation" / "20992.json", b"complete pair")
    assert reserve(tmp_path, p, "confirmation", ["a", "b"], [{}, {}]) == journal
    (root / "plan.json").unlink()
    root.rmdir()
    assert (journal / "arena" / "confirmation" / "20992.json").read_bytes() == b"complete pair"
    with pytest.raises(ValueError, match="already consumed"):
        reserve(tmp_path, dict(p, sha="fix"), "confirmation", ["a", "b"], [{}, {}])
    fresh = scale.make_plan(2, [], 8, 6, "fix", 42, first=next_confirmation(tmp_path))
    assert fresh["blocks"]["confirmation"] == [21115, 123]
    reserve(tmp_path, fresh, "confirmation", ["a", "b"], [{}, {}])
    reserve(tmp_path, fresh, "final", ["a", "mcts"], [{}, {}])
    with pytest.raises(ValueError, match="final block"):
        next_confirmation(tmp_path)


def test_resume_recomputes_retention(tmp_path, monkeypatch):
    monkeypatch.setattr(scale, "supported", lambda _: True)
    monkeypatch.setattr(scale, "digest", lambda _: "pin")
    monkeypatch.setattr(scale, "resolve", lambda spec, pins: dict(
        name=spec.split(":")[0], config={"use_value_network": False}))

    def lose(root, p, stage, *args):
        result = fake_play(root, p, stage, *args)
        if stage == "qualifier":
            result["paired"]["score"] = .5
        return result

    monkeypatch.setattr(scale, "play", lose)
    root = scale.directory(tmp_path, 2)
    p = plan()
    report = scale.evaluate(root, p, {}, [])
    atomic(root / "plan.json", encode(p))
    atomic(root / "fit.json", b"{}")
    atomic(root / "summary.json", encode(report))
    assert scale.read_history(tmp_path, 3) == [report]
    atomic(root / "summary.json", encode(dict(report, reasons=["not evidence"])))
    with pytest.raises(ValueError, match="decision reasons"):
        scale.read_history(tmp_path, 3)


def test_protocol_specific_limits():
    row = fake_play(None, plan(), "confirmation", "", "cycle-pure", "mcts", {})
    row["truncated_games"] = 1
    assert scale.performance_reasons(row, protocol=dict(scale.PROTOCOL, max_caps=1)) == []
    assert scale.performance_reasons(row, protocol=dict(scale.PROTOCOL, margin=.04)) == [
        "paired lower bound did not clear 54%", "turn or action cap"]


@pytest.mark.parametrize("passes", [False, True])
def test_phase_two_stall_or_first_promotion(tmp_path, monkeypatch, passes):
    from catan_ml import phase2

    monkeypatch.setattr(scale, "supported", lambda _: True)
    monkeypatch.setattr(scale, "digest", lambda _: "pin")
    monkeypatch.setattr(scale, "resolve", lambda spec, pins: dict(
        name=spec.split(":")[0], config={"use_value_network": False}))

    def play(root, p, stage, *args):
        row = fake_play(root, p, stage, *args)
        row["protocol"] = scale.protocol_for(p)
        row["sha"] = p["sha"]
        if stage == "qualifier" and not passes:
            row["paired"]["score"] = .5
        if stage in ("confirmation", "final"):
            scale.reserve(root.parent.parent, p, stage, row["specs"], row["agents"])
        return row

    monkeypatch.setattr(scale, "play", play)
    history = []
    for n in range(4, 7):
        p = phase2.make_plan(n, "abc", 1, 20992)
        root = tmp_path / "phase2" / f"cycle{n}"
        assert p["replay_cycles"] == list(range(4, n+1))
        assert p["blocks"]["train"] == [1500000 + (n - 4)*100000, 2004]
        bots = scale_data.ScaleActor(p["teacher"]).bots
        assert [bots[key].describe()["config"]["rollout_depth"] for key in ("full", "cheap")] == [6, 1]
        result = scale.evaluate(root, p, {}, history)
        phase2.verify_report(root, result, history)
        assert result["accepted"] == passes
        assert scale.stopped(result) == (passes or n == 6)
        history.append(result)
        if passes:
            assert n == 4 and result["final"]["seeds"] == list(range(24000, 24123))
            break
    assert len(history) == (1 if passes else 3)


def test_phase_two_infrastructure_fault_does_not_count(tmp_path, monkeypatch):
    from catan_ml.phase2 import make_plan

    monkeypatch.setattr(scale, "digest", lambda _: "pin")
    monkeypatch.setattr(scale, "supported", lambda _: False)
    p = make_plan(4, "abc", 1, 20992)
    with pytest.raises(ValueError, match="pause"):
        scale.evaluate(tmp_path, p, {}, [])
    monkeypatch.setattr(scale, "supported", lambda _: True)
    monkeypatch.setattr(scale, "play", lambda *args: dict(fake_play(*args), verified=0))
    with pytest.raises(ValueError, match="pause"):
        scale.evaluate(tmp_path, p, {}, [])


@pytest.mark.parametrize("damage", ["ledger", "header", "changed"])
def test_missing_genesis_blocks_planning_resume_and_claim(tmp_path, monkeypatch, damage):
    from catan_ml import heldout, phase2

    base = tmp_path / "phase2"
    monkeypatch.setattr(phase2, "ROOT", base)
    monkeypatch.setattr(phase2, "_engine_git_info", lambda: ("abc", False))
    assert heldout.next_confirmation(tmp_path) == 20992
    ledger = tmp_path / "heldout"
    header = ledger / "genesis.json"
    assert header.read_bytes() == encode(heldout.GENESIS)
    p = phase2.make_plan(4, "abc", 1, 20992)
    atomic(base / "cycle4" / "plan.json", encode(p))
    heldout.reserve(tmp_path, p, "confirmation", ["a", "b"], [{}, {}])
    if damage == "ledger":
        ledger.rename(tmp_path / "not-copied")
    elif damage == "header":
        header.unlink()
    else:
        atomic(header, encode(dict(heldout.GENESIS, first=123)))
    with pytest.raises(ValueError, match="held-out"):
        heldout.next_confirmation(tmp_path)
    with pytest.raises(ValueError, match="held-out"):
        phase2.run(4)
    for stage in ("confirmation", "final"):
        with pytest.raises(ValueError, match="held-out"):
            heldout.reserve(tmp_path, p, stage, ["a", "b"], [{}, {}])
    assert not (ledger / "24000.json").exists()
    if damage == "ledger":
        assert not ledger.exists()


def test_missing_ledger_with_phase1_cycles_fails_closed(tmp_path):
    from catan_ml import heldout

    (tmp_path / "cycle2").mkdir()
    with pytest.raises(ValueError, match="held-out"):
        heldout.next_confirmation(tmp_path)
    assert not (tmp_path / "heldout").exists()
