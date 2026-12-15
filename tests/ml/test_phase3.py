"""Phase 3 checks use synthetic plans and local test weights, never suite games."""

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
def test_champion_series(tmp_path, monkeypatch, promote):
    from catan_ml import phase3 as run
    from catan_ml import series_ledger as book

    monkeypatch.setattr(run, "supported", lambda _: True)
    monkeypatch.setattr(run, "digest", lambda _: "f"*64)
    monkeypatch.setattr(run, "resolve", lambda spec, pins: {"name": spec.split(":")[0], "pin": pins.get(spec)})
    old_ledger(tmp_path)
    book.ledger(tmp_path)
    history = [initial()]
    dispatched = set()

    def match(root, workers, stage, specs, agents, block, suite, deadline, protocol, revision):
        assert dispatched.isdisjoint(block)
        dispatched.update(block)
        if suite == "heldout2":
            assert deadline == 5 and len(block) == 123
            assert (root.parent / f"{block[0]}.json").is_file()
        phase = dict(deadline_fallback=0, late_proven_win=0, determinize_fallback=0, p95_s=1., max_s=1.1)
        strength = .625 if promote and len(history) == 1 or stage == "final" else .5
        return dict(specs=list(specs), agents=list(agents), seeds=block, suite=suite, workers=workers,
                    sha=revision, protocol=protocol, deadline_s=deadline, finished_games=2*len(block),
                    games=2*len(block), verified=2*len(block), errors={}, telemetry_errors_by_agent={},
                    truncated_games=0, paired=dict(score=strength, score_ci95=[.53, .8],
                                                   complete_pairs=len(block), excluded_pairs=0),
                    latency_by_agent_and_phase={k: {"MAIN": phase} for k in ("a", "b")})

    monkeypatch.setattr(run, "paired_match", match)
    for n in range(7, 10 + int(promote)):
        root = tmp_path / "phase3" / f"cycle{n}"
        plan = run.make_plan(n, history, "a", 1)
        r = run.evaluate(root, plan, {}, history)
        assert run.evaluate(root, plan, {}, history, r) == r
        assert len(r["tracking"]) == 3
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
