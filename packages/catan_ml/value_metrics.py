"""Position-weighted calibration metrics, with games as bootstrap clusters."""

from collections.abc import Sequence

import numpy as np

_LOSS_NAMES = ("brier", "log_loss")


def _prediction_arrays(probabilities: Sequence[float], outcomes: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    p = np.asarray(probabilities, dtype=np.float64)
    y = np.asarray(outcomes, dtype=np.float64)
    if p.ndim != 1 or p.shape != y.shape or not len(p):
        raise ValueError("probabilities and outcomes must describe the same nonempty positions")
    if not np.all((0 <= p) & (p <= 1)) or not np.all((y == 0) | (y == 1)):
        raise ValueError("probabilities must be in [0, 1] and outcomes must be binary")
    return p, y


def _position_losses(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    actual_probability = np.where(y == 1, p, 1 - p)
    log_loss = -np.log(np.maximum(actual_probability, np.finfo(np.float64).tiny))
    return np.column_stack(((p - y) ** 2, log_loss))


def _mean_losses(losses: np.ndarray) -> dict[str, float]:
    return dict(zip(_LOSS_NAMES, losses.mean(axis=0).tolist(), strict=True))


def _game_bootstrap_intervals(
    values: np.ndarray, game_ids: Sequence[str], *, seed: int, samples: int,
) -> list[list[float]]:
    if len(values) != len(game_ids):
        raise ValueError("game IDs must match the positions")
    if samples < 1:
        raise ValueError("bootstrap_samples must be positive")
    games, game_index = np.unique(game_ids, return_inverse=True)
    counts = np.bincount(game_index)
    totals = np.zeros((len(games), values.shape[1]))
    np.add.at(totals, game_index, values)

    rng = np.random.default_rng(seed)
    estimates = []
    for start in range(0, samples, 128):
        chosen = rng.integers(len(games), size=(min(128, samples - start), len(games)))
        estimates.append(totals[chosen].sum(axis=1) / counts[chosen].sum(axis=1, keepdims=True))
    return np.quantile(np.concatenate(estimates), [0.025, 0.975], axis=0).T.tolist()


def prediction_losses(probabilities: Sequence[float], outcomes: Sequence[float]) -> dict[str, float]:
    """Return position-weighted Brier score and log loss."""
    return _mean_losses(_position_losses(*_prediction_arrays(probabilities, outcomes)))


def paired_loss_differences(
    probabilities: Sequence[float],
    reference_probabilities: Sequence[float],
    outcomes: Sequence[float],
    game_ids: Sequence[str],
    *,
    bootstrap_seed: int = 0,
    bootstrap_samples: int = 1000,
) -> dict:
    """Return model-minus-reference losses and 95% intervals on the same games."""
    losses = _position_losses(*_prediction_arrays(probabilities, outcomes))
    reference = _position_losses(*_prediction_arrays(reference_probabilities, outcomes))
    differences = losses - reference
    intervals = _game_bootstrap_intervals(differences, game_ids, seed=bootstrap_seed, samples=bootstrap_samples)
    return {
        name: {"difference": mean, "ci95": interval}
        for (name, mean), interval in zip(_mean_losses(differences).items(), intervals, strict=True)
    }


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
    p, y = _prediction_arrays(probabilities, outcomes)
    losses = _position_losses(p, y)
    brier_ci, = _game_bootstrap_intervals(losses[:, :1], game_ids, seed=bootstrap_seed, samples=bootstrap_samples)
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

    return {
        "positions": len(p), "games": len(set(game_ids)), **_mean_losses(losses), "ece": ece,
        "brier_ci95": brier_ci, "bins": bins,
    }
