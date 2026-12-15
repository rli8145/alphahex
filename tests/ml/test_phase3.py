"""Phase 3 checks use synthetic plans and local test weights, never suite games."""

import hashlib

import pytest

pytest.importorskip("torch")

from catan_ml import diagnostic_games as games
from catan_ml.leaf import digest, save_models, schema
from catan_ml.observation_value import ObservationValueNetwork
from catan_ml.policy_model import PolicyNetwork
from catan_ml.scale_contract import ChampionPlan, PhaseTeacher
from catan_ml.scale_data import ScaleActor
from catan_ml.self_play import atomic, encode


def test_tempered_teacher_and_split_selection(tmp_path, monkeypatch):
    monkeypatch.setattr(games, "ROOT", tmp_path / "phase2")
    save_models(tmp_path, PolicyNetwork("scorer", 64), ObservationValueNetwork(32, len(schema()["names"])), {})
    manifest = tmp_path / "manifest.json"
    teacher = PhaseTeacher(spec=f"tempered-blend:ckpt={manifest.as_posix()}", manifest_sha256=digest(manifest),
                           full=32, cheap=1, depth=6, breadth=6, cheap_depth=1, cheap_breadth=4)
    actor = ScaleActor(teacher)
    assert actor.source["config"]["uniform_mix"] == .25
    assert [(b.iterations, b.rollout_depth, b.branch_limit, b.leaf_weight)
            for b in actor.bots.values()] == [(32, 6, 6, .5), (1, 1, 4, .5)]
    p = ChampionPlan(version=3, cycle=7, teacher=teacher, incumbent=teacher["spec"], seed_version=2,
                     sha="a", started_ns=1, replay_cycles=[7], gen_workers=10, panel_workers=6,
                     blocks=dict(train=[2000000, 3000], val=[2020000, 240], eval=[2030000, 240], probe=[2040000, 60]))
    atomic(tmp_path / "phase3/cycle7/plan.json", encode(p))
    config = games.config("phase3-cycle7")
    assert config["teacher"] == teacher and list(config["blocks"]) == ["train", "val", "eval"]
    with pytest.raises(ValueError, match="manifest"):
        ScaleActor(dict(teacher, manifest_sha256="0"*64))


def test_teacher_utility_and_disjoint_probe_blocks():
    from catan_ml.teacher_check import select_budget

    cards, results, used = {}, {}, set()
    for key, cost, score in zip(games.TEACHERS, (2., 4., 8.), (.4, .44, .45), strict=True):
        cfg = games.config(f"phase3-teacher-{key}")
        block = games.seeds(cfg, "eval")
        assert len(block) == 48 and used.isdisjoint(block)
        used.update(block)
        cards[key] = {"seconds_per_finish": cost}
        results[key] = {"agreement": score}
    assert select_budget(results, cards) == "128x6"
    results["128x6"]["agreement"] = .42
    assert select_budget(results, cards) == "32x6"
    cards["128x6"]["seconds_per_finish"] = 1.
    results["128x6"]["agreement"] = .4
    assert select_budget(results, cards) == "32x6"


def test_fresh_calibration_and_cycle_blocks():
    from catan_eval.arena import ML_SCALE_SEEDS, SUITES
    from catan_ml import phase3

    history = [initial()]
    used = set(range(25800, 25818))
    used.update(seed for key in games.TEACHERS for seed in games.seeds(games.config(f"phase3-teacher-{key}"), "eval"))
    for n in range(7, 17):
        plan = phase3.make_plan(n, history, "a", 1)
        for key in plan["blocks"]:
            if key.startswith("time") or key == "final":
                continue
            block = games.seeds(plan, key)
            assert used.isdisjoint(block)
            used.update(block)
            if key in ("train", "val", "eval", "probe"):
                assert all(seed in ML_SCALE_SEEDS for seed in block)
            elif key == "confirmation":
                assert min(block) >= 21115 and max(block) < 24000
            else:
                assert all(seed in SUITES["dev2"] and seed < 29000 for seed in block)
        history.append(dict(initial(), confirmation={}))
    with pytest.raises(ValueError):
        phase3.make_plan(17, history, "a", 1)


def initial():
    winner = dict(spec=games.CHAMPION, manifest_sha256=games.CHAMPION_PIN)
    return dict(lineage=dict(promotions=[winner]), consecutive_retains=0, confirmation={})


@pytest.mark.parametrize("promote", [False, True])
@pytest.mark.parametrize("earlier", [False, True])
def test_champion_series(tmp_path, monkeypatch, promote, earlier):
    from catan_ml import phase3 as run
    from catan_ml import series_ledger as book

    monkeypatch.setattr(run, "supported", lambda _: True)
    monkeypatch.setattr(run, "digest", lambda _: "f"*64)
    monkeypatch.setattr(run, "resolve", lambda spec, pins: {"name": spec.split(":")[0], "pin": pins.get(spec)})
    old_ledger(tmp_path)
    book.ledger(tmp_path)
    history = [initial()]
    if earlier:
        history[0]["lineage"]["promotions"].insert(0, dict(spec="old", manifest_sha256="0"*64))
    dispatched = set()

    def match(root, workers, stage, specs, agents, block, suite, deadline, protocol, revision):
        assert dispatched.isdisjoint(block)
        dispatched.update(block)
        if suite == "heldout2":
            assert deadline == 5 and len(block) == 123
            assert (root.parent / f"{block[0]}.json").is_file()
        phase = dict(deadline_fallback=0, late_proven_win=0, determinize_fallback=0, p95_s=1., max_s=1.1)
        incumbent_miss = not promote and stage == "qualifier" and len(history) == 1
        strength = .625 if len(history) == 1 or stage == "final" else .5
        latency = {k: {"MAIN": phase.copy()} for k in ("a", "b")}
        if incumbent_miss:
            latency["b"]["MAIN"]["deadline_fallback"] = 1
        journal = root / "arena" / stage
        journal.mkdir(parents=True)
        for seed in block:
            (journal / f"{seed}.json").write_bytes(encode(seed))
        traces = hashlib.sha256(b"".join(map(encode, block))).hexdigest()
        return dict(specs=list(specs), agents=list(agents), seeds=block, suite=suite, workers=workers,
                    records_sha256=traces,
                    sha=revision, protocol=protocol, deadline_s=deadline, finished_games=2*len(block),
                    games=2*len(block), verified=2*len(block), errors={}, telemetry_errors_by_agent={},
                    truncated_games=0, paired=dict(score=strength, score_ci95=[.53, .8],
                                                   complete_pairs=len(block), excluded_pairs=0),
                    latency_by_agent_and_phase=latency)

    monkeypatch.setattr(run, "paired_match", match)
    for n in range(7, 10 + int(promote)):
        root = tmp_path / "phase3" / f"cycle{n}"
        plan = run.make_plan(n, history, "a", 1)
        r = run.evaluate(root, plan, {}, history)
        assert run.evaluate(root, plan, {}, history, r) == r
        assert len(r["tracking"]) == 3
        assert r["tracking"][-1]["specs"][1] == games.CHAMPION
        assert not run.long_budget_warning(r)
        if not promote and n == 7:
            assert r["reasons"] == ["incumbent latency or fallback"]
            assert r["decision"] == "retain" and r["consecutive_retains"] == 1
            assert r["confirmation"] is None and book.next_block(book.ledger(tmp_path)) == 21115
        if promote and n == 7:
            assert [m["deadline_s"] for m in r["time_scaling"]] == [15., 1.5, 5., 15.]
            assert r["confirmation"]["specs"] == [r["candidate"], games.CHAMPION]
        if promote and n > 7:
            assert plan["teacher"]["spec"] == history[1]["candidate"] == plan["incumbent"]
        history.append(r)
    assert r["consecutive_retains"] == 3 and r["accepted"] == promote
    if promote:
        assert r["final"]["specs"] == [history[1]["candidate"], games.CHAMPION]
        assert r["final"]["seeds"] == list(range(24123, 24246))
    else:
        assert r["final"] is None and len(r["time_scaling"]) == 3
    with pytest.raises(ValueError):
        run.make_plan(n+1, history, "a", 1)
    (root / "arena" / "qualifier" / f"{plan['blocks']['qualifier'][0]}.json").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed qualifier journal"):
        run.evaluate(root, plan, {}, history[:-1], r)


def old_ledger(base):
    from catan_ml.heldout import ensure_ledger

    previous = ensure_ledger(base)
    for number in (20992, 24000):
        atomic(previous / f"{number}.json", b"{}")
    return previous


def test_new_series_ledger_rejects_missing_or_changed_history(tmp_path):
    from catan_ml import series_ledger as book

    old = old_ledger(tmp_path)
    folder = book.ledger(tmp_path)
    assert book.next_block(folder) == 21115
    plan = dict(cycle=7, blocks={"confirmation": [21115, 123]})
    book.claim(tmp_path, plan, "confirmation", ["a","b"], [{},{}])
    with pytest.raises(ValueError, match="different"):
        book.claim(tmp_path, plan, "confirmation", ["x","b"], [{},{}])
    assert book.next_block(folder) == 21238
    atomic(old / "20992.json", b"changed")
    with pytest.raises(ValueError, match="genesis"):
        book.ledger(tmp_path)
    (tmp_path / "phase3/cycle7").mkdir(parents=True)
    folder.rename(old / "gone")
    with pytest.raises(ValueError, match="missing"):
        book.ledger(tmp_path)


def test_policy_epoch_amendment_is_forward_only():
    from catan_ml.diagnostic_fit import SETTINGS
    from catan_ml.phase2_fit import cycle_settings

    original = SETTINGS["policy"].copy()
    assert (original["epochs"], original["patience"]) == (60, 8)
    for n in (8, 9, 16):
        plan = dict(version=3, cycle=n)
        assert cycle_settings(plan, "policy") == dict(original, epochs=150, patience=15)
        assert cycle_settings(plan, "decay") == SETTINGS["decay"]
    assert cycle_settings(dict(version=3, cycle=7), "policy") == original
    assert cycle_settings(dict(version=2, cycle=6), "policy") == original
    assert SETTINGS["policy"] == original


@pytest.mark.parametrize("scenario,expected", [
    ("receipt_only", "missing cycle"),
    ("no_plan", "missing or changed plan"),
    ("no_receipt", "cycle exists without receipt"),
    ("changed_sha", "missing or changed plan"),
    ("ledger_mismatch", "unreconciled confirmation ledger"),
    ("valid", "resumed collection"),
])
def test_run_receipts_before_generation(tmp_path, monkeypatch, scenario, expected):
    from catan_ml import phase3 as run

    old_ledger(tmp_path)
    book = run.ledger(tmp_path)
    root = tmp_path / "phase3/cycle7"
    plan = run.make_plan(7, [initial()], "a", 1)
    if scenario not in ("no_receipt", "ledger_mismatch"):
        run.publish(book / "plans/7.json", plan)
    if scenario == "no_plan":
        root.mkdir(parents=True)
    elif scenario not in ("receipt_only", "ledger_mismatch"):
        atomic(root / "plan.json", encode(plan))
    if scenario == "ledger_mismatch":
        run.claim(tmp_path, plan, "confirmation", ["a", "b"], [{}, {}])

    def stop(name, workers):
        assert scenario == "valid" and name == "phase3-cycle7" and workers == 10
        raise RuntimeError("resumed collection")

    monkeypatch.setattr(run, "ROOT", root.parent)
    monkeypatch.setattr(run, "history_before", lambda n: [initial()])
    monkeypatch.setattr(run, "_engine_git_info", lambda: ("new" if scenario == "changed_sha" else "a", False))
    monkeypatch.setattr(run, "resolve", lambda *_: None)
    monkeypatch.setattr(run, "collect", stop)
    with pytest.raises(RuntimeError if scenario == "valid" else ValueError, match=expected):
        run.run(7)
    if scenario == "ledger_mismatch":
        assert not root.exists() and not (book / "plans/7.json").exists()


def test_qualification_score_and_incumbent_latency():
    from catan_ml.phase3 import gate

    phase = dict(deadline_fallback=0, late_proven_win=0, determinize_fallback=0, p95_s=1.4, max_s=1.49)
    row = dict(protocol=dict(margin=.025, deadline_s=1.5, max_caps=0), suite="dev2",
               games=24, finished_games=24, truncated_games=0, paired=dict(score=13/24, score_ci95=[.3, .7]),
               latency_by_agent_and_phase={k: {"MAIN": phase.copy()} for k in ("a", "b")})
    assert gate(row) == []
    assert gate(dict(row, paired=dict(row["paired"], score=12.5/24))) == [
        "development score did not clear 52.5%"]
    row["latency_by_agent_and_phase"]["b"]["MAIN"]["max_s"] = 1.5
    assert gate(row) == ["incumbent latency or fallback"]
    with pytest.raises(ValueError, match="inconsistent"):
        gate(dict(row, finished_games=22, truncated_games=1))


def test_warning_only_for_loss_to_previous_champion():
    from catan_ml.phase3 import long_budget_warning

    def warning(score):
        direct = dict(deadline_s=15., specs=["new", "prior"], paired=dict(score=score))
        sweep = dict(deadline_s=15., specs=["new", "mcts"], paired=dict(score=.25))
        return long_budget_warning(dict(plan=dict(incumbent="prior"), time_scaling=[direct, sweep]))

    assert warning(5/12)
    assert not warning(.5)


@pytest.mark.parametrize("valid", [False, True])
def test_unjournaled_shard_validated_before_adoption(tmp_path, monkeypatch, valid):
    import gzip
    from concurrent.futures import ThreadPoolExecutor

    from catan_ml import scale_data
    from catan_ml.self_play import _collect

    plan = games.config("phase3-teacher-32x6")
    plan["blocks"] = {"eval": [2999998, 1]}
    plan["teacher"] = dict(spec="heuristic", manifest_sha256=None, full=1, cheap=1, depth=1, breadth=4)
    # A capped synthetic fixture exercises the real record and provenance validators.
    actor = ScaleActor(plan["teacher"])
    rec = scale_data.recorder(plan, "eval", 2999998)
    game, _ = _collect(rec, [actor, ScaleActor(plan["teacher"])], 1)
    if not valid:
        game["header"]["game"]["game_id"] = "wrong"
    path = tmp_path / "games/2999998.json.gz"
    atomic(path, gzip.compress(encode(game)))
    pin = digest(path)
    monkeypatch.setattr(games, "_engine_git_info", lambda: ("a", False))
    monkeypatch.setattr(games, "config", lambda _: plan)
    monkeypatch.setattr(games, "folder", lambda _: tmp_path)
    monkeypatch.setattr(games, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(scale_data, "_collect", lambda *_: pytest.fail("regenerated existing shard"))
    if valid:
        assert games.collect("fixture", 1)["games"] == {"2999998": pin}
    else:
        with pytest.raises(ValueError, match="mismatched game"):
            games.collect("fixture", 1)
        assert not games.read_corpus("fixture", complete=False)["games"]
    assert digest(path) == pin


def test_collection_trace_contract():
    from catan_ml.scale_contract import GC_TRACE_VERSION, CollectionTrace

    assert GC_TRACE_VERSION == 1
    assert CollectionTrace.__required_keys__ == {"version", "count", "seconds", "events"}


def test_forward_plan_contract():
    from catan_ml.scale_contract import TIMED_PLAN_VERSION, TimedPlan

    assert TIMED_PLAN_VERSION == 4
    assert TimedPlan.__required_keys__ - ChampionPlan.__required_keys__ == {
        "margin_version", "margin_ms", "gc_trace_version", "frozen_cycle", "frozen_sha256"}


def test_forward_report_contract():
    from catan_ml.scale_contract import TIMED_REPORT_VERSION, TimedReport, ChampionReport

    assert TIMED_REPORT_VERSION == 4
    assert TimedReport.__required_keys__ == ChampionReport.__required_keys__ | {"selection_note"}
