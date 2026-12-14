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
