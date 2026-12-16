import numpy as np
import pytest

from catan_bots.search import world_probe as probe, world_report as report


def test_locked_training_panel_and_budget():
    assert len(probe.GROUPS) == 200
    assert len(probe.jobs(["single", "ensemble", "ismcts", "reference"])) == 12800
    assert {job[2] for job in probe.jobs(["reference"])} == {15}
    assert {job[2] for job in probe.jobs(["single"])} == {5, 15}
    assert len({tuple(job) for job in probe.jobs(["single"])}) == 3200


def test_resource_hands_alone_do_not_qualify():
    obs = dict(phase="MOVE_ROBBER", public_players=[{}, {"dev_card_count": 0}],
               dev_cards_remaining=5, player_id=0, opponent_resources={"ORE": 3})
    row = dict(observation=obs, legal_mask=["one", "two"])
    assert probe.category(row) is None
    obs["public_players"][1]["dev_card_count"] = 2
    assert probe.category(row) == "robber"


def test_complete_panel_before_scoring(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "DIRECTORY", tmp_path)
    with pytest.raises(ValueError, match="incomplete"):
        report.complete(probe.jobs(probe.REPEATS))


def test_margin_probe_pairs_positions_and_balances_simultaneous_workers():
    from itertools import product
    from catan_bots.search import world_margin as margin

    schedules = [list(margin.schedule(worker)) for worker in range(margin.WORKERS)]
    assert margin.MARGINS == {5: 500, 10: 750, 15: 1000}
    expected = set(product(margin.MARGINS, (False, True), range(12), (0, 1)))
    assert {job for schedule in schedules for job in schedule} == expected
    for batch in zip(*schedules, strict=True):
        assert len({(seconds, stress) for seconds, stress, _, _ in batch}) == 1
        assert sorted(job[3] for job in batch) == [0, 0, 0, 1, 1, 1]


def test_reference_tiebreak_and_board_metrics():
    rows = [dict(action="b", q=.75), dict(action="a", q=.25)] * 4
    assert report.reference(rows) == "b"
    assert report.metrics(rows, "b", {"b": .5, "a": .25}) == [1, 1., .5, .125]
    rows[0]["q"] = .25
    assert report.reference(rows) == "a"


def test_paired_bootstrap_keeps_all_methods_and_budgets_together():
    panels = np.arange(200)[:, None, None, None] + np.arange(24).reshape(2, 3, 4)
    draws = np.random.default_rng(4101).integers(200, size=(10000, 200))
    differences = report.intervals(panels[:, :, 1:] - panels[:, :, :1], draws)
    assert np.all(differences[:, 0] == 4) and np.all(differences[:, 1] == 8)
