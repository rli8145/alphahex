"""Top-1 agreement and soft cross-entropy for policies and trivial baselines.

Every predictor is scored on the same samples over the same legal sets.

- Top-1 agreement is the chance the predictor's argmax is a target argmax.
  A tie among ``n`` predicted actions earns the tied target share ``1/n`` each,
  so a uniform predictor scores ``1/legal``.
- Cross-entropy is ``-sum q(a) log p(a)`` over canonical actions, in nats.
- The ``label`` variants first sum ``p`` and ``q`` within each of the 522
  policy labels, which is the most the flat model can resolve.

Means weight positions equally. Intervals resample whole games.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence

import numpy as np
import torch

from .policy_model import (
    PolicyNetwork,
    bundle_score,
    candidate_logits,
    centre_discard_scores,
    component_scores,
    discard_best,
    discard_log_partition,
)
from .policy_samples import PolicySample
from .value_metrics import _game_bootstrap_intervals

METRIC_NAMES = ("top1", "cross_entropy", "label_top1", "label_cross_entropy")
SIZE_BUCKETS: tuple[tuple[str, int, int | None], ...] = (
    ("2-5", 2, 5), ("6-15", 6, 15), ("16-50", 16, 50), ("51+", 51, None),
)
_TIE = 1e-5


def _credit(predicted: np.ndarray, target: np.ndarray) -> float:
    chosen = predicted >= predicted.max() - _TIE
    wanted = target >= target.max() - _TIE
    return float((chosen & wanted).sum() / chosen.sum())


def listed_row(log_probabilities: np.ndarray, target: np.ndarray, labels: np.ndarray) -> list[float]:
    """The four metrics of one row from log-probabilities over its legal actions."""
    present, inverse = np.unique(labels, return_inverse=True)
    label_p = np.zeros(len(present))
    label_q = np.zeros(len(present))
    np.add.at(label_p, inverse, np.exp(log_probabilities))
    np.add.at(label_q, inverse, target)
    used = target > 0
    label_used = label_q > 0
    return [
        _credit(log_probabilities, target),
        float(-(target[used] * log_probabilities[used]).sum()),
        _credit(label_p, label_q),
        float(-(label_q[label_used] * np.log(np.maximum(label_p[label_used], 1e-300))).sum()),
    ]


def uniform_discard_row(sample: PolicySample) -> list[float]:
    """Uniform over bundles. All discard bundles share one label."""
    size = sample.discard.bundle_count()
    best = max(probability for _, probability in sample.bundles)
    wanted = sum(probability >= best - _TIE for _, probability in sample.bundles)
    return [wanted / size, math.log(size), 1.0, 0.0]


@torch.inference_mode()
def scorer_rows(model: PolicyNetwork, samples: Sequence[PolicySample], batch_size: int = 128) -> np.ndarray:
    rows = []
    for start in range(0, len(samples), batch_size):
        batch = samples[start: start + batch_size]
        scores, offsets = component_scores(model, batch)
        for index, sample in enumerate(batch):
            local = scores[offsets[index]: offsets[index + 1]]
            if sample.discard is None:
                logits = candidate_logits(local, sample.candidates).double()
                rows.append(listed_row(
                    torch.log_softmax(logits, dim=0).numpy(), sample.target.astype(np.float64), sample.labels,
                ))
                continue
            options, size = sample.discard.options, sample.discard.size
            values = centre_discard_scores(local.double(), options, size)
            partition = discard_log_partition(values, options, size).item()
            best, ties, _ = discard_best(values.tolist(), options, size, tolerance=_TIE)
            target_best = max(probability for _, probability in sample.bundles)
            cross_entropy, hits = 0.0, 0
            for counts, probability in sample.bundles:
                score = bundle_score(values, options, counts).item()
                cross_entropy += probability * (partition - score)
                hits += probability >= target_best - _TIE and score >= best - _TIE
            rows.append([hits / ties, cross_entropy, 1.0, 0.0])
    return np.asarray(rows)


@torch.inference_mode()
def flat_rows(model: PolicyNetwork, samples: Sequence[PolicySample], batch_size: int = 256) -> np.ndarray:
    rows = []
    for start in range(0, len(samples), batch_size):
        batch = samples[start: start + batch_size]
        logits = model(torch.from_numpy(np.stack([sample.flat for sample in batch]))).double().numpy()
        for values, sample in zip(logits, batch, strict=True):
            if sample.discard is not None:
                rows.append(uniform_discard_row(sample))
                continue
            present, inverse, counts = np.unique(sample.labels, return_inverse=True, return_counts=True)
            legal = values[present]
            by_label = legal - np.logaddexp.reduce(legal)
            # Legal actions sharing a label split its probability evenly.
            rows.append(listed_row(
                by_label[inverse] - np.log(counts[inverse]), sample.target.astype(np.float64), sample.labels,
            ))
    return np.asarray(rows)


def uniform_rows(samples: Sequence[PolicySample]) -> np.ndarray:
    return np.asarray([
        uniform_discard_row(sample) if sample.discard is not None else listed_row(
            np.full(sample.size, -math.log(sample.size)), sample.target.astype(np.float64), sample.labels,
        )
        for sample in samples
    ])


def fit_type_prior(samples: Sequence[PolicySample]) -> dict[str, float]:
    """How often each action type is chosen when it is legal, with add-one smoothing."""
    offered: Counter = Counter()
    chosen: Counter = Counter()
    for sample in samples:
        if sample.discard is not None:
            continue
        offered.update(set(sample.types))
        for action_type, probability in zip(sample.types, sample.target, strict=True):
            chosen[action_type] += float(probability)
    return {name: (chosen[name] + 1) / (count + 2) for name, count in sorted(offered.items())}


def type_prior_rows(prior: Mapping[str, float], samples: Sequence[PolicySample]) -> np.ndarray:
    """Pick a legal type in proportion to its train choice rate, then an action of it uniformly."""
    rows = []
    for sample in samples:
        if sample.discard is not None:
            rows.append(uniform_discard_row(sample))
            continue
        per_type = Counter(sample.types)
        weights = np.asarray([prior.get(name, 0.5) / per_type[name] for name in sample.types])
        rows.append(listed_row(
            np.log(weights / weights.sum()), sample.target.astype(np.float64), sample.labels,
        ))
    return np.asarray(rows)


def _with_intervals(values: np.ndarray, game_ids: Sequence[str], *, seed: int, samples: int) -> dict:
    intervals = _game_bootstrap_intervals(values, game_ids, seed=seed, samples=samples)
    return {
        name: {"value": value, "ci95": interval}
        for name, value, interval in zip(METRIC_NAMES, values.mean(axis=0).tolist(), intervals, strict=True)
    }


def summarize(
    rows: np.ndarray, samples: Sequence[PolicySample], *, seed: int = 0, bootstrap_samples: int = 1000,
) -> dict:
    """Overall metrics with game-level intervals, then by legal-set size and phase."""
    if len(rows) != len(samples) or not len(rows):
        raise ValueError("metrics need one row per sample")
    game_ids = [sample.game_id for sample in samples]
    groups = {
        "by_legal_size": [
            (name, [low <= sample.size and (high is None or sample.size <= high) for sample in samples])
            for name, low, high in SIZE_BUCKETS
        ],
        "by_phase": [
            (phase, [sample.phase == phase for sample in samples])
            for phase in sorted({sample.phase for sample in samples})
        ],
    }
    result = {
        "positions": len(rows),
        "games": len(set(game_ids)),
        **_with_intervals(rows, game_ids, seed=seed, samples=bootstrap_samples),
    }
    for key, members in groups.items():
        result[key] = {}
        for name, flags in members:
            chosen = np.flatnonzero(flags)
            if not len(chosen):
                result[key][name] = {"positions": 0}
                continue
            ids = [game_ids[index] for index in chosen]
            result[key][name] = {
                "positions": len(chosen),
                "games": len(set(ids)),
                **_with_intervals(rows[chosen], ids, seed=seed, samples=bootstrap_samples),
            }
    return result


def paired_differences(
    rows: np.ndarray, reference: np.ndarray, samples: Sequence[PolicySample], *, seed: int = 0,
    bootstrap_samples: int = 1000,
) -> dict:
    """Model minus reference on the same positions, with game-level intervals."""
    game_ids = [sample.game_id for sample in samples]
    return _with_intervals(rows - reference, game_ids, seed=seed, samples=bootstrap_samples)
