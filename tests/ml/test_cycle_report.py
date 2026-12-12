"""Verify the published decision with no local games, checkpoints or Torch."""

import json
import random
from pathlib import Path
from statistics import mean, variance

import pytest

from catan_eval.arena import _percentile
from catan_ml.cycle_arena import PROTOCOL, gate, healthy, select
from catan_ml.cycle_contract import CYCLE_VERSION, SEEDS, CycleSummary

ROOT = Path(__file__).resolve().parents[2]
SUMMARY = json.loads((ROOT / "docs/ml/T4.7-cycle1.summary.json").read_bytes())


def test_promotion_decision():
    assert SUMMARY.keys() == CycleSummary.__required_keys__
    assert SUMMARY["version"] == CYCLE_VERSION and SUMMARY["protocol"] == PROTOCOL
    runs = SUMMARY["matches"]
    assert [m["agents"][0]["name"] for m in runs[:3]] == ["cycle-pure", "cycle-blend", "cycle-prior"]
    finalist = select(runs[:3])
    assert finalist == "cycle-prior"
    assert all(m["agents"][0]["name"] == finalist for m in runs[3:])
    assert [m["agents"][1]["name"] for m in runs] == ["greedy"] * 3 + ["lookahead1", "legacy", "mcts"]
    for run, first in zip(runs, (25538, 25538, 25538, 25544, 25550, 20869), strict=True):
        assert run["suite"] == ("heldout2" if first == 20869 else "dev2")
        assert run["seeds"] == list(range(first, first + (123 if first == 20869 else 6)))
        assert run["deadline_s"] == (None if first == 25550 else 1.5)
        assert run["protocol"] == PROTOCOL
        assert run["sha"] == run["versions"]["engine_git_sha"] == "1d731326cd2f78ef5db699e5fc331303defc6035"
    assert gate(runs[-1]) == SUMMARY["reasons"] and len(SUMMARY["reasons"]) == 2
    assert SUMMARY["decision"] == "retain"


def test_published_support_and_dataset_counts():
    for split, seeds in SEEDS.items():
        block = SUMMARY["dataset"][split]
        assert (block["first"], block["last"], block["games"]) == (seeds[0], seeds[-1], len(seeds))
        assert block["value_rows"] == sum(block["support"].values()) == sum(block["modes"].values()) * 2
        assert block["policy_rows"] == block["modes"]["full"]
        assert block["masked"] == block["capped"] == block["rejected_rows"] == 0
    offline = SUMMARY["offline"]
    assert sum(p["positions"] for p in offline["by_phase"].values()) == SUMMARY["dataset"]["eval"]["value_rows"]
    assert sum(offline["leaf_support"].values()) == offline["leaves"]["positions"] == 60
    support = SUMMARY["dataset"]["train"]["support"]
    assert all(support[key] for key in (*offline["leaf_support"], "STEAL/1/1", "ROLL/0/0"))


@pytest.mark.parametrize("run", SUMMARY["matches"])
def test_paired_intervals_and_pinned_models(run):
    assert healthy(run)
    assert run["games"] == run["verified"] == run["finished_games"] == 2 * len(run["seeds"])
    assert run["deadline_fallbacks"] == sum(
        p["deadline_fallback"] for phases in run["latency_by_agent_and_phase"].values() for p in phases.values()
    )
    for key, value in SUMMARY["models"].items():
        assert run["agents"][0]["config"][key] == value
    scores = run["pair_scores"]
    assert len(scores) == len(run["seeds"])
    assert variance(scores) == run["pair_variance"]
    assert mean(scores) == run["paired"]["score"] == (run["wins"] + .5 * run["draws"]) / run["games"]
    rng = random.Random(0)
    samples = sorted(mean(rng.choices(scores, k=len(scores))) for _ in range(2000))
    assert run["paired"]["score_ci95"] == pytest.approx([_percentile(samples, q) for q in (.025, .975)])
