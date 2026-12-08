"""Position-weighted calibration metrics, with games as bootstrap clusters."""

from collections.abc import Sequence

import numpy as np


def calibration_metrics(
    probabilities: Sequence[float],
    outcomes: Sequence[float],
    game_ids: Sequence[str],
    *,
    bootstrap_seed: int = 0,
    bootstrap_samples: int = 1000,
) -> dict:
    """Return Brier, log loss, equal-width reliability bins, ECE and a 95% Brier interval.

    Each position has equal weight. Each bootstrap draw resamples whole games
    with replacement, then weights positions equally within the resample.
    """
    p = np.asarray(probabilities, dtype=np.float64)
    y = np.asarray(outcomes, dtype=np.float64)
    if p.ndim != 1 or p.shape != y.shape or len(p) != len(game_ids) or not len(p):
        raise ValueError("probabilities, outcomes and game IDs must describe the same nonempty positions")
    if not np.all((0 <= p) & (p <= 1)) or not np.all((y == 0) | (y == 1)):
        raise ValueError("probabilities must be in [0, 1] and outcomes must be binary")
    if bootstrap_samples < 1:
        raise ValueError("bootstrap_samples must be positive")

    squared_error = (p - y) ** 2
    actual_probability = np.where(y == 1, p, 1 - p)
    log_loss = -np.log(np.maximum(actual_probability, np.finfo(np.float64).tiny)).mean()
    bin_indices = np.minimum((p * 10).astype(int), 9)
    bins = []
    ece = 0.0
    for index in range(10):
        in_bin = bin_indices == index
        count = int(in_bin.sum())
        prediction = win_rate = None
        if count:
            prediction = float(p[in_bin].mean())
            win_rate = float(y[in_bin].mean())
            ece += count / len(p) * abs(prediction - win_rate)
        bins.append({
            "lower": index / 10, "upper": (index + 1) / 10, "count": count,
            "mean_probability": prediction, "win_rate": win_rate,
        })

    games, game_index = np.unique(game_ids, return_inverse=True)
    counts = np.bincount(game_index)
    totals = np.bincount(game_index, weights=squared_error)
    rng = np.random.default_rng(bootstrap_seed)
    estimates = []
    for start in range(0, bootstrap_samples, 128):
        chosen = rng.integers(len(games), size=(min(128, bootstrap_samples - start), len(games)))
        estimates.extend(totals[chosen].sum(axis=1) / counts[chosen].sum(axis=1))

    return {
        "positions": len(p), "games": len(games), "brier": float(squared_error.mean()),
        "log_loss": float(log_loss), "ece": ece,
        "brier_ci95": np.quantile(estimates, [0.025, 0.975]).tolist(), "bins": bins,
    }
