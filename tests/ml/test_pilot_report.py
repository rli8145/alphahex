"""Independently audit the published T4.6 results without private artifacts."""

import json
import random
from pathlib import Path
from statistics import mean, variance

import pytest

from catan_eval.arena import _percentile
from catan_ml.pilot_contract import PILOT_SEEDS, PILOT_VERSION
from catan_ml.pilot_report import SCREEN, clears_gate, select

REPORT = Path(__file__).resolve().parents[2] / "docs/ml/T4.6-pilot.summary.json"
PANEL = json.loads(REPORT.read_text(encoding="utf-8"))


def test_curves_and_groups():
    assert PANEL["version"] == PILOT_VERSION
    card = PANEL["dataset"]
    assert card["teacher"]["spec"] == "ml:fair-greedy"
    for split, seeds in PILOT_SEEDS.items():
        block = card[split]
        assert (block["first"], block["last"], block["games"]) == (seeds[0], seeds[-1], len(seeds))
        assert block["rows"] == sum(block["phases"].values())
        assert block["capped"] == block["masked"] == 0
    assert [fit["games"] for fit in PANEL["fits"]] == [64, 128, 256]
    for fit in PANEL["fits"]:
        for name in ("policy", "value"):
            result = fit[name]
            assert result["best"] == min(result["curve"], key=lambda row: row["validation_loss"])
            assert len(result["curve"]) == result["best"]["epoch"] + 10
    offline = PANEL["offline"]
    for name in ("value", "vp_production_logistic"):
        assert sum(b["count"] for b in offline[name]["bins"]) == card["eval"]["rows"]
    delta = offline["value"]["brier"] - offline["vp_production_logistic"]["brier"]
    assert offline["value_minus_control"]["brier"]["difference"] == pytest.approx(delta)


def test_screen_and_preregistered_confirmation():
    screen, confirmation = PANEL["screen"], PANEL["confirmation"]
    assert tuple(row["agents"][0]["name"] for row in screen) == SCREEN
    assert select(screen) == ("blend", 123)
    for row in screen:
        assert row["seeds"] == list(range(25434, 25458))
        assert row["suite"] == "dev2" and row["requested_specs"][1] == "greedy"
    for row, opponent, start in zip(confirmation, ("lookahead1", "greedy"), (20128, 20251), strict=True):
        assert row["seeds"] == list(range(start, start + 123))
        assert row["suite"] == "heldout"
        assert row["versions"]["engine_git_sha"] == "cafccc11776436a568d9f1e0ab20296cec877a8d"
        assert [agent["name"] for agent in row["agents"]] == ["blend", opponent]
    assert PANEL["historical"]["seeds"] == list(range(25458, 25478))
    assert PANEL["historical"]["requested_specs"][1] == "legacy"
    assert PANEL["decision"] == "do not scale"
    assert not all(clears_gate(row) for row in confirmation)


@pytest.mark.parametrize("row", [*PANEL["screen"], *PANEL["confirmation"], PANEL["historical"]])
def test_whole_pair_intervals_and_identity(row):
    assert row["deadline_s"] == (None if row["requested_specs"][1] == "legacy" else 1.5)
    assert row["games"] == row["verified_replays"] == 2 * len(row["seeds"])
    assert not row["errors"] and not any(row["telemetry_errors_by_agent"].values())
    assert row["deadline_fallbacks"] == sum(
        p["fallbacks"] for phases in row["latency_by_agent_and_phase"].values() for p in phases.values()
    )
    agent = row["agents"][0]
    if agent["name"] in ("policy", "prior-mcts", "value", "blend"):
        head = "policy" if agent["name"] in ("policy", "prior-mcts") else "value"
        assert agent["config"]["weights_digest"] == PANEL["checkpoints"][head]["weights_digest"]
    scores = [row["pair_scores"][str(seed)] for seed in row["seeds"]]
    assert variance(scores) == row["pair_variance"]
    assert mean(scores) == row["paired"]["score"] == (row["wins"] + row["draws"] / 2) / row["games"]
    rng = random.Random(0)
    samples = sorted(mean(rng.choices(scores, k=len(scores))) for _ in range(2000))
    assert row["paired"]["score_ci95"] == pytest.approx([_percentile(samples, q) for q in (.025, .975)])
