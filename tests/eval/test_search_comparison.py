"""Audit the T3.5 decision from the published pilot data, without replay archives."""

import json
import random
from pathlib import Path
from statistics import mean, variance

import pytest

from catan_eval.arena import _percentile
from catan_eval.pilot import sample_sizes

REPORT = Path(__file__).resolve().parents[2] / "docs/baselines/search-comparison-T3.5.summary.json"
PANEL = json.loads(REPORT.read_text(encoding="utf-8"))
FOLLOWUP = json.loads(REPORT.with_name("search-comparison-T3.5.followup.summary.json").read_text(encoding="utf-8"))
FINALIST = "lookahead1"
CONFIRM_PAIRS = 123
CHALLENGERS = ("lookahead1", "lookahead2", "mcts:widen=1", "mcts:chance=1")


def test_t35_panel_and_predeclared_sizing():
    screen = PANEL["pass1"]["matchups"]
    confirm = PANEL["pass2"]["matchups"]
    expected = {(agent, base) for agent in CHALLENGERS for base in ("mcts", "greedy")}
    expected.add(("mcts", "greedy"))
    assert sorted(tuple(row["requested_specs"]) for row in screen) == sorted(expected)
    assert sorted(tuple(row["requested_specs"]) for row in confirm) == sorted([
        (FINALIST, "mcts"), (FINALIST, "greedy"), ("greedy", "mcts")
    ])
    scores = {tuple(row["requested_specs"]): row["score_a"] for row in screen}

    def rank(agent):
        vs_mcts = scores[agent, "mcts"]
        spec = next(row["agents"][0]["spec"] for row in screen if row["requested_specs"][0] == agent)
        p95 = PANEL["pass1"]["agents"][spec]["latency_by_phase"]["ALL"]["p95_s"]
        return (vs_mcts + scores[agent, "greedy"], vs_mcts, -p95)

    assert max(CHALLENGERS, key=rank) == FINALIST
    largest = max(variance(row["pair_scores"].values()) for row in screen)
    assert CONFIRM_PAIRS == max(123, sample_sizes(largest)["0.60"])


@pytest.mark.parametrize("panel,stage,suite,start,count", [
    (PANEL, "pass1", "dev2", 25410, 24),
    (PANEL, "pass2", "heldout2", 20500, CONFIRM_PAIRS),
    (FOLLOWUP, "pass1", "heldout2", 20623, CONFIRM_PAIRS),
    (FOLLOWUP, "pass2", "heldout2", 20746, CONFIRM_PAIRS),
])
def test_t35_equal_deadline_evidence(panel, stage, suite, start, count):
    for row in panel[stage]["matchups"]:
        assert row["suite"] == suite and row["suite_version"] == 4
        assert row["seeds"] == list(range(start, start + count))
        assert row["deadline_s"] == 1.5
        assert row["max_turns"] == 300 and row["max_actions"] == 60_000
        assert row["config"]["target_vp"] == 15
        assert row["complete_pairs"] == count
        assert row["games"] == row["finished_games"] == count * 2
        assert row["truncated_games"] == 0
        assert row["trace_comparison_available"] and not row["errors"]
        assert set(row["pair_scores"]) == set(map(str, row["seeds"]))
        scores = [row["pair_scores"][str(seed)] for seed in row["seeds"]]
        assert mean(scores) == row["score_a"] == (row["wins"] + row["draws"] / 2) / row["games"]
        assert variance(scores) == row["pair_variance"]
        for agent in row["agents"]:
            assert agent["registry_version"] == 6
            if agent["name"] == "mcts":
                assert agent["config"]["value_network_digest"] is None


def _check_interval(row):
    scores = [row["pair_scores"][str(seed)] for seed in row["seeds"]]
    rng = random.Random(0)
    samples = sorted(mean(rng.choices(scores, k=len(scores))) for _ in range(2000))
    interval = tuple(_percentile(samples, q) for q in (0.025, 0.975))
    assert row["score_ci95"] == pytest.approx(interval)
    return interval


def test_t35_confirmation_intervals_and_decision():
    """Resample whole boards. Rounding the narrow miss can change the decision."""
    lower = {}
    for row in PANEL["pass2"]["matchups"]:
        a, b = row["requested_specs"]
        lo, hi = _check_interval(row)
        lower[a, b], lower[b, a] = lo, 1 - hi

    assert lower[FINALIST, "mcts"] > 0.525
    assert 0.50 < lower[FINALIST, "greedy"] < 0.525
    assert lower["greedy", "mcts"] < 0.525
    for spec, stats in PANEL["pass2"]["agents"].items():
        phases = stats["latency_by_phase"]
        assert phases["ALL"]["count"] == sum(s["count"] for k, s in phases.items() if k != "ALL")
        assert all(s["p95_s"] < 1.5 for s in phases.values())
        if spec in (FINALIST, "greedy"):
            assert all(s["max_s"] < 1.5 for s in phases.values())
            assert stats["deadline_fallbacks"] == 0
        else:
            assert phases["ALL"]["max_s"] > 1.5
            assert stats["deadline_fallbacks"] == 24


def test_t35_followup_uses_separate_blocks_and_both_gates():
    used = {seed for row in PANEL["pass2"]["matchups"] for seed in row["seeds"]}
    lower = {}
    for stage, opponent in (("pass1", "mcts"), ("pass2", "greedy")):
        panel = FOLLOWUP[stage]
        row, = panel["matchups"]
        assert row["requested_specs"] == [FINALIST, opponent]
        assert row["versions"]["engine_git_sha"] == "693c16c3e57dad18cd092735a18d9d1a053c78e3"
        assert used.isdisjoint(row["seeds"])
        used.update(row["seeds"])
        lower[opponent], _ = _check_interval(row)
        candidate = panel["agents"][FINALIST]
        assert candidate["deadline_fallbacks"] == 0
        assert all(s["p95_s"] <= s["max_s"] < 1.5 for s in candidate["latency_by_phase"].values())

    assert lower["mcts"] > 0.525
    assert lower["greedy"] < 0.475
