"""The legal-action scorer, the flat fixed-label comparison, and their training.

Both are softmaxes over the legal set only. Illegal actions are not part of the
scorer's domain, and the flat model masks illegal labels to probability zero.

The flat model has one logit per coarse label, so legal actions that share a
label (Road Building pairs with the same first edge, all discard bundles) split
that label's probability evenly. It trains on label-level cross-entropy.
"""

from __future__ import annotations

import copy
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from torch import Tensor, nn

from catan_bots.value_network import POLICY_INDEX, POLICY_NAMES, action_policy_label
from catan_engine.actions import Action, ActionType
from catan_engine.observation import Observation

from .action_features import (
    COMPONENT_NAMES,
    CONTEXT_NAMES,
    DiscardEncoding,
    context_features,
    decode_action_id,
    encode_actions,
    encode_discard,
    scorer_action_schema,
    scorer_feature_schema,
)
from .checkpoint import CheckpointMetadata
from .policy_checkpoint import load_policy_checkpoint, save_policy_checkpoint
from .policy_samples import PolicySample, flat_action_schema, flat_feature_schema, flat_features
from .schema import ActionId, canonical_action_id

ModelKind = Literal["scorer", "flat"]


class PolicyNetwork(nn.Module):
    """Two ReLU hidden layers. The scorer has one output, the flat model one per label."""

    def __init__(self, kind: ModelKind, hidden_size: int) -> None:
        super().__init__()
        if kind not in ("scorer", "flat"):
            raise ValueError(f"unknown policy model kind: {kind!r}")
        self.kind = kind
        if kind == "scorer":
            inputs, outputs = len(CONTEXT_NAMES) + len(COMPONENT_NAMES), 1
        else:
            inputs, outputs = len(flat_feature_schema()["names"]), len(POLICY_NAMES)
        self.first = nn.Linear(inputs, hidden_size)
        self.second = nn.Linear(hidden_size, hidden_size)
        self.output = nn.Linear(hidden_size, outputs)

    @property
    def hidden_size(self) -> int:
        return self.first.out_features

    def forward(self, inputs: Tensor) -> Tensor:
        return self.output(torch.relu(self.second(torch.relu(self.first(inputs)))))


def component_scores(model: PolicyNetwork, samples: Sequence[PolicySample]) -> tuple[Tensor, list[int]]:
    """Score every component of a batch. Return the flat scores and row offsets."""
    sizes = [len(sample.components) for sample in samples]
    context = torch.from_numpy(np.stack([sample.context for sample in samples]))
    rows = torch.repeat_interleave(torch.arange(len(samples)), torch.tensor(sizes))
    components = torch.from_numpy(np.concatenate([sample.components for sample in samples]))
    scores = model(torch.cat((context[rows], components), dim=1)).squeeze(-1)
    offsets = np.concatenate(([0], np.cumsum(sizes))).tolist()
    return scores, offsets


def candidate_logits(scores: Tensor, candidates: np.ndarray) -> Tensor:
    """Sum each action's component scores. -1 entries add nothing."""
    index = torch.from_numpy(candidates)
    return torch.where(index >= 0, scores[index.clamp(min=0)], 0.0).sum(dim=1)


@dataclass(frozen=True)
class DiscardTables:
    """The scorer's distribution over every legal bundle, without listing them.

    ``shortfalls[r][c, k]`` is how far discarding ``k`` of resource ``r`` with
    ``c`` cards still to choose ends below the best way to finish. It is never
    positive, and every state has a zero. A bundle's shortfalls add up to its
    score minus ``best_score``, so no large common offset is left to swallow the
    differences between bundles.
    """

    shortfalls: tuple[Tensor, ...]
    log_normalizer: Tensor
    size: int
    best_score: float

    def relative_score(self, counts: Sequence[int]) -> Tensor:
        """The bundle's score minus the best bundle's."""
        remaining, total = self.size, self.log_normalizer.new_zeros(())
        for table, count in zip(self.shortfalls, counts, strict=True):
            total = total + table[remaining, count]
            remaining -= count
        return total

    def log_probability(self, counts: Sequence[int]) -> Tensor:
        """The sum of the bundle's component scores minus the log-partition."""
        return self.relative_score(counts) - self.log_normalizer

    @property
    def log_partition(self) -> Tensor:
        """For inspection. Subtracting it from a bundle score would round, so use log_probability."""
        return self.best_score + self.log_normalizer

    def best(self, tolerance: float = 1e-5) -> tuple[tuple[int, ...], int]:
        """The best bundle by strict comparison, and how many are within ``tolerance`` of it."""
        tables = [table.detach().tolist() for table in self.shortfalls]
        counts, remaining = [], self.size
        for table in tables:
            row = table[remaining]
            counts.append(row.index(max(row)))
            remaining -= counts[-1]
        # Shortfalls only add up downwards, so a prefix beyond the tolerance stays there.
        near: dict[int, Counter] = {self.size: Counter({0.0: 1})}
        for table in tables:
            step: dict[int, Counter] = {}
            for remaining, prefixes in near.items():
                for count, shortfall in enumerate(table[remaining]):
                    for total, number in prefixes.items():
                        if total + shortfall >= -tolerance:
                            step.setdefault(remaining - count, Counter())[total + shortfall] += number
            near = step
        return tuple(counts), sum(near[0].values())


def discard_tables(scores: Tensor, options: Sequence[Sequence[int]], size: int) -> DiscardTables:
    """A convolution over resources, indexed by the cards still to be discarded.

    A best-completion pass runs in exact integer arithmetic (every float is an
    integer over a power of two), so shortfalls are exact before their single
    rounding. The log-sum-exp pass then runs over the shortfalls. Gradients flow
    through the scores; the best completions are constants, which cancel.
    """
    ratios = [value.as_integer_ratio() for value in scores.detach().double().tolist()]
    scale = max(denominator for _, denominator in ratios)
    exact = [numerator * (scale // denominator) for numerator, denominator in ratios]

    # best[c]: the highest exact score of the later resources taking exactly c cards.
    best = [0]
    values: list[list[list[float]]] = []
    for row in reversed(options):
        step, shortfalls = [], []
        for remaining in range(min(size + 1, len(best) + len(row) - 1)):
            choices = {
                count: exact[component] + best[remaining - count]
                for count, component in enumerate(row[: remaining + 1])
                if remaining - count < len(best)
            }
            step.append(max(choices.values()))
            shortfalls.append([
                (choices[count] - step[-1]) / scale if count in choices else float("-inf")
                for count in range(len(row))
            ])
        best = step
        values.append(shortfalls)
    if size >= len(best):
        raise ValueError("no legal discard bundle")

    log_ways = scores.new_zeros(1, dtype=torch.float64)
    tables: list[Tensor] = []
    for row, shortfalls in zip(reversed(options), values, strict=True):
        table = torch.tensor(shortfalls, dtype=torch.float64)
        chosen = scores.double()[torch.tensor(row)]
        # Zero in value: it only connects each shortfall to its component's gradient.
        table = table + (chosen - chosen.detach())
        before = torch.arange(len(table))[:, None] - torch.arange(len(row))[None, :]
        possible = torch.isfinite(table)
        total = table + log_ways[before.clamp(0, len(log_ways) - 1)]
        log_ways = torch.logsumexp(total.masked_fill(~possible, float("-inf")), dim=1)
        tables.append(table)
    return DiscardTables(tuple(reversed(tables)), log_ways[size], size, best[size] / scale)


def scorer_losses(model: PolicyNetwork, samples: Sequence[PolicySample]) -> Tensor:
    """Soft cross-entropy over each sample's legal set, one value per sample."""
    scores, offsets = component_scores(model, samples)
    losses: list[Tensor | None] = [None] * len(samples)
    listed = [row for row, sample in enumerate(samples) if sample.discard is None]
    if listed:
        zero = len(scores)
        padded_scores = torch.cat((scores, scores.new_zeros(1)))
        width = max(len(samples[row].candidates) for row in listed)
        parts = max(samples[row].candidates.shape[1] for row in listed)
        index = np.full((len(listed), width, parts), zero, dtype=np.int64)
        legal = np.zeros((len(listed), width), dtype=bool)
        target = np.zeros((len(listed), width), dtype=np.float32)
        for position, row in enumerate(listed):
            candidates = samples[row].candidates
            count, columns = candidates.shape
            index[position, :count, :columns] = np.where(candidates >= 0, candidates + offsets[row], zero)
            legal[position, :count] = True
            target[position, :count] = samples[row].target
        logits = padded_scores[torch.from_numpy(index)].sum(dim=2)
        log_probabilities = _masked_log_softmax(logits, torch.from_numpy(legal))
        values = -(torch.from_numpy(target) * log_probabilities).sum(dim=1)
        for position, row in enumerate(listed):
            losses[row] = values[position]
    for row, sample in enumerate(samples):
        if sample.discard is None:
            continue
        tables = discard_tables(
            scores[offsets[row]: offsets[row + 1]], sample.discard.options, sample.discard.size,
        )
        loss = -sum(probability * tables.log_probability(counts) for counts, probability in sample.bundles)
        losses[row] = loss.to(scores.dtype)
    return torch.stack(losses)


def _masked_log_softmax(logits: Tensor, legal: Tensor) -> Tensor:
    """Log-probabilities over the legal entries. Illegal entries return 0 so targets can multiply them."""
    masked = logits.masked_fill(~legal, float("-inf"))
    return torch.where(legal, torch.log_softmax(masked, dim=-1), 0.0)


def flat_losses(model: PolicyNetwork, samples: Sequence[PolicySample]) -> Tensor:
    """Label-level soft cross-entropy with illegal labels masked out."""
    logits = model(torch.from_numpy(np.stack([sample.flat for sample in samples])))
    legal = np.zeros((len(samples), len(POLICY_NAMES)), dtype=bool)
    target = np.zeros((len(samples), len(POLICY_NAMES)), dtype=np.float32)
    for row, sample in enumerate(samples):
        if sample.discard is not None:
            legal[row, POLICY_INDEX["DISCARD"]] = True
            target[row, POLICY_INDEX["DISCARD"]] = 1.0
            continue
        legal[row, sample.labels] = True
        np.add.at(target[row], sample.labels, sample.target)
    log_probabilities = _masked_log_softmax(logits, torch.from_numpy(legal))
    return -(torch.from_numpy(target) * log_probabilities).sum(dim=1)


_LOSSES = {"scorer": scorer_losses, "flat": flat_losses}


@torch.inference_mode()
def mean_loss(model: PolicyNetwork, samples: Sequence[PolicySample], batch_size: int = 128) -> float:
    total = 0.0
    for start in range(0, len(samples), batch_size):
        total += _LOSSES[model.kind](model, samples[start: start + batch_size]).sum().item()
    return total / len(samples)


def fit_policy(
    kind: ModelKind,
    train: Sequence[PolicySample],
    validation: Sequence[PolicySample],
    *,
    seed: int = 0,
    hidden_size: int = 64,
    epochs: int = 30,
    batch_size: int = 64,
    learning_rate: float = 0.003,
    weight_decay: float = 1e-4,
    patience: int = 5,
) -> tuple[PolicyNetwork, list[dict[str, float]]]:
    """Train on CPU and keep the epoch with the lowest validation loss.

    The loss is the model's own training loss: canonical cross-entropy for the
    scorer, label cross-entropy for the flat model. The same seed and samples
    reproduce the weights bit for bit with one torch thread.
    """
    if min(hidden_size, epochs, batch_size, patience) < 1 or not isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("network size, epochs, batch size, patience and learning rate must be positive")
    if not train or not validation:
        raise ValueError("training needs nonempty train and validation samples")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = PolicyNetwork(kind, hidden_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    shuffle = torch.Generator().manual_seed(seed)
    history: list[dict[str, float]] = []
    best_loss, best_state, stale = float("inf"), None, 0
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for batch in torch.randperm(len(train), generator=shuffle).split(batch_size):
            optimizer.zero_grad()
            losses = _LOSSES[kind](model, [train[index] for index in batch.tolist()])
            losses.mean().backward()
            optimizer.step()
            total += losses.detach().sum().item()
        model.eval()
        validation_loss = mean_loss(model, validation)
        history.append({"epoch": epoch, "train_loss": total / len(train), "validation_loss": validation_loss})
        if validation_loss < best_loss:
            best_loss, best_state, stale = validation_loss, copy.deepcopy(model.state_dict()), 0
        elif (stale := stale + 1) >= patience:
            break
    if best_state is None:
        raise ValueError("training produced no finite validation loss")
    model.load_state_dict(best_state)
    return model.eval(), history


def _schemas(kind: ModelKind):
    if kind == "scorer":
        return scorer_feature_schema(), scorer_action_schema()
    return flat_feature_schema(), flat_action_schema()


_TENSORS = {
    "first_weights": "first.weight", "first_bias": "first.bias",
    "second_weights": "second.weight", "second_bias": "second.bias",
    "output_weights": "output.weight", "output_bias": "output.bias",
}


def save_policy_model(path: str | Path, model: PolicyNetwork, *, training: Mapping[str, Any] | None = None) -> Path:
    features, actions = _schemas(model.kind)
    state = model.state_dict()
    return save_policy_checkpoint(
        path, {name: state[key] for name, key in _TENSORS.items()},
        features=features, actions=actions, hidden_size=model.hidden_size, training=training,
    )


def load_policy_model(path: str | Path, kind: ModelKind) -> tuple[PolicyNetwork, CheckpointMetadata]:
    """Load a policy checkpoint of the requested kind, rejecting anything incompatible."""
    features, actions = _schemas(kind)
    metadata, weights = load_policy_checkpoint(path, features=features, actions=actions)
    with torch.random.fork_rng(devices=[]):
        model = PolicyNetwork(kind, metadata["architecture"]["hidden_size"])
    model.load_state_dict({
        key: torch.tensor(weights[name], dtype=torch.float32) for name, key in _TENSORS.items()
    })
    return model.eval(), metadata


@torch.inference_mode()
def action_probabilities(
    model: PolicyNetwork, observation: Observation, legal_ids: Sequence[ActionId],
) -> dict[ActionId, float]:
    """Probability of each legal action. IDs outside ``legal_ids`` have none.

    ``legal_ids`` is the caller's legal set. It is rejected if an ID is repeated,
    not canonical or for another seat, or if a discard is not a bundle the
    observation allows. This lists every ID. For discards, ``best_discard`` and
    ``discard_log_probability`` avoid the list.
    """
    discard = encode_discard(observation) if observation["phase"] == "DISCARD" else None
    actions = _legal_actions(observation, legal_ids, discard)
    if model.kind == "flat":
        labels = [POLICY_INDEX[action_policy_label(action)] for action in actions]
        logits = model(torch.tensor([flat_features(observation)], dtype=torch.float32))[0]
        present = sorted(set(labels))
        by_label = dict(zip(present, torch.softmax(logits[present], dim=0).tolist(), strict=True))
        return {
            action_id: by_label[label] / labels.count(label)
            for action_id, label in zip(legal_ids, labels, strict=True)
        }
    context = torch.tensor(context_features(observation), dtype=torch.float32)
    if discard is not None:
        tables = discard_tables(_score(model, context, discard.components), discard.options, discard.size)
        logits = torch.stack([tables.relative_score(discard.counts(action)) for action in actions])
    else:
        encoding = encode_actions(observation, actions)
        scores = _score(model, context, encoding.components)
        logits = torch.stack([scores[list(indices)].sum() for indices in encoding.candidates])
    return dict(zip(legal_ids, torch.softmax(logits, dim=0).tolist(), strict=True))


def _legal_actions(
    observation: Observation, legal_ids: Sequence[ActionId], discard: DiscardEncoding | None,
) -> list[Action]:
    if not legal_ids:
        raise ValueError("legal_ids must not be empty")
    if len(set(legal_ids)) != len(legal_ids):
        raise ValueError("legal_ids repeats an action")
    actions = [decode_action_id(action_id) for action_id in legal_ids]
    for action_id, action in zip(legal_ids, actions, strict=True):
        # True equals 1, so check the type as the engine does.
        seat_matches = type(action.player_id) is int and action.player_id == observation["player_id"]
        if not seat_matches or canonical_action_id(action) != action_id:
            raise ValueError("legal_ids must hold canonical IDs of the observing seat")
        if discard is not None:
            allowed = discard.counts_for_id(action_id) is not None
        else:
            allowed = action.action_type != ActionType.DISCARD
        if not allowed:
            raise ValueError("legal_ids contains an action the observation does not allow")
    return actions


def _score(model: PolicyNetwork, context: Tensor, components: Sequence[Sequence[float]]) -> Tensor:
    block = torch.tensor(components, dtype=torch.float32)
    return model(torch.cat((context.expand(len(block), -1), block), dim=1)).squeeze(-1)


def _discard_distribution(
    model: PolicyNetwork, observation: Observation, encoding: DiscardEncoding,
) -> DiscardTables:
    context = torch.tensor(context_features(observation), dtype=torch.float32)
    return discard_tables(_score(model, context, encoding.components), encoding.options, encoding.size)


@torch.inference_mode()
def discard_log_probability(model: PolicyNetwork, observation: Observation, action: Action) -> float:
    """The scorer's log-probability of one bundle, -inf if illegal, without listing bundles."""
    encoding = encode_discard(observation)
    counts = encoding.counts(action)
    if counts is None:
        return float("-inf")
    return _discard_distribution(model, observation, encoding).log_probability(counts).item()


@torch.inference_mode()
def best_discard(model: PolicyNetwork, observation: Observation) -> Action:
    """The scorer's most probable bundle, without listing bundles."""
    encoding = encode_discard(observation)
    counts, _ = _discard_distribution(model, observation, encoding).best()
    return encoding.action(counts)
