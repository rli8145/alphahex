import math

import pytest

from catan_ml.value_metrics import calibration_metrics, paired_loss_differences


def test_calibration_metrics_match_hand_calculated_positions_and_game_resamples():
    result = calibration_metrics([0.0, 0.1, 0.85, 1.0], [0, 1, 0, 1], ["a", "a", "b", "b"])
    assert result["positions"] == 4
    assert result["games"] == 2
    assert result["brier"] == pytest.approx((0.9**2 + 0.85**2) / 4)
    assert result["ece"] == pytest.approx((0.9 + 0.85) / 4)
    assert result["log_loss"] == pytest.approx(-(math.log(0.1) + math.log(0.15)) / 4)
    assert result["brier_ci95"] == pytest.approx([0.85**2 / 2, 0.9**2 / 2])
    bins = result["bins"]
    assert len(bins) == 10
    assert [entry["count"] for entry in bins] == [1, 1, 0, 0, 0, 0, 0, 0, 1, 1]
    assert bins[1]["mean_probability"] == 0.1 and bins[1]["win_rate"] == 1
    assert bins[2]["mean_probability"] is None and bins[2]["win_rate"] is None
    assert bins[9]["mean_probability"] == 1 and bins[9]["win_rate"] == 1


def test_paired_loss_bootstrap_preserves_same_positions_and_unequal_game_sizes():
    probabilities = [0.8, 0.4, 0.7]
    reference = [0.5, 0.5, 0.8]
    outcomes = [1, 0, 1]
    games = ["a", "a", "b"]
    brier_differences = [-0.21, -0.09, 0.05]
    log_differences = [math.log(0.5 / 0.8), math.log(0.5 / 0.6), math.log(0.8 / 0.7)]

    result = paired_loss_differences(probabilities, reference, outcomes, games)

    for loss, expected in (("brier", brier_differences), ("log_loss", log_differences)):
        assert result[loss]["difference"] == pytest.approx(sum(expected) / 3)
        # At the endpoints both sampled games are "a" or both are "b".
        assert result[loss]["ci95"] == pytest.approx([sum(expected[:2]) / 2, expected[2]])
