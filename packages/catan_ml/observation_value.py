"""Train and load a value-only network for the seat observation encoder."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from .checkpoint import CheckpointMetadata, FeatureSchema, load_checkpoint, save_checkpoint
from .observation_features import FEATURE_NAMES, extract_observation_features, observation_feature_schema
from .schema import TrainingRecord


@dataclass(frozen=True)
class ValueSamples:
    features: Tensor
    outcomes: Tensor
    game_ids: tuple[str, ...]
    margins: Tensor | None


def value_samples(
    records: Sequence[TrainingRecord], *, final_margins: Mapping[str, int] | None = None,
) -> ValueSamples:
    """Encode validated shard rows, filtering masked caps before constructing targets.

    If supplied, final_margins holds real final VP differences from seat 0.
    The optional auxiliary target is the chooser's margin, scaled by target VP.
    """
    features, outcomes, game_ids, margins = [], [], [], []
    for record in records:
        if not record["value_mask"]:
            continue
        game_id = record["game"]["game_id"]
        observation = record["observation"]
        features.append(extract_observation_features(observation))
        outcomes.append(record["outcome"])
        game_ids.append(game_id)
        if final_margins is not None:
            if game_id not in final_margins:
                raise ValueError(f"margin auxiliary needs the runner's final score for {game_id!r}")
            margin = final_margins[game_id] * (1 if record["seat"] == 0 else -1)
            margins.append(margin / observation["config"]["target_vp"])
    return ValueSamples(
        torch.tensor(features, dtype=torch.float32).reshape(-1, len(FEATURE_NAMES)),
        torch.tensor(outcomes, dtype=torch.float32),
        tuple(game_ids),
        torch.tensor(margins, dtype=torch.float32) if final_margins is not None else None,
    )


class ObservationValueNetwork(nn.Module):
    """One tanh hidden layer, followed by a single win logit."""

    def __init__(self, hidden_size: int, input_size: int = len(FEATURE_NAMES)) -> None:
        super().__init__()
        self.hidden = nn.Linear(input_size, hidden_size)
        self.value = nn.Linear(hidden_size, 1)

    def forward(self, features: Tensor) -> Tensor:
        return self.value(self.hidden(features).tanh()).squeeze(-1)


def fit_value_network(
    samples: ValueSamples,
    *,
    seed: int = 0,
    hidden_size: int = 32,
    epochs: int = 40,
    batch_size: int = 256,
    learning_rate: float = 0.01,
    weight_decay: float = 1e-4,
    margin_weight: float = 0.0,
    dropout: float = 0.0,
    on_epoch: Callable[[ObservationValueNetwork, float], bool] | None = None,
) -> ObservationValueNetwork:
    """Fit BCE. Optional hidden dropout applies only to training batches."""
    if not 0 <= dropout < 1:
        raise ValueError("dropout must be in [0, 1)")
    if min(hidden_size, epochs, batch_size) < 1 or not isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("network size, epochs, batch size and learning rate must be positive")
    if not isfinite(weight_decay) or weight_decay < 0 or not isfinite(margin_weight) or margin_weight < 0:
        raise ValueError("weight decay and margin weight must be finite and nonnegative")
    if not len(samples.outcomes):
        raise ValueError("training needs positions with real outcomes")
    if margin_weight and samples.margins is None:
        raise ValueError("nonzero margin weight requires real final margin targets")

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = ObservationValueNetwork(hidden_size, samples.features.shape[1])
        margin_head = nn.Linear(hidden_size, 1) if margin_weight else None
    parameters = list(model.parameters())
    if margin_head is not None:
        parameters.extend(margin_head.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=weight_decay)
    win_loss = nn.BCEWithLogitsLoss()
    margin_loss = nn.MSELoss()
    shuffle = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        total = 0.0
        for batch in torch.randperm(len(samples.outcomes), generator=shuffle).split(batch_size):
            optimizer.zero_grad()
            hidden = model.hidden(samples.features[batch]).tanh()
            if dropout:
                hidden = nn.functional.dropout(hidden, p=dropout, training=True)
            loss = win_loss(model.value(hidden).squeeze(-1), samples.outcomes[batch])
            if on_epoch is not None:
                total += loss.item() * len(batch)
            if margin_head is not None and samples.margins is not None:
                loss = loss + margin_weight * margin_loss(margin_head(hidden).squeeze(-1), samples.margins[batch])
            loss.backward()
            optimizer.step()
        if on_epoch is not None and on_epoch(model, total / len(samples.outcomes)):
            break
    return model.eval()


def save_observation_value(
    path: str | Path, model: ObservationValueNetwork, *, training: Mapping[str, Any] | None = None,
    schema: FeatureSchema | None = None,
) -> Path:
    """Save the trunk and win head using the existing format-2 value-only layout."""
    return save_checkpoint(
        path,
        {
            "hidden_weights": model.hidden.weight,
            "hidden_bias": model.hidden.bias,
            "output_weights": model.value.weight.squeeze(0),
            "output_bias": model.value.bias.squeeze(0),
        },
        features=schema or observation_feature_schema(), actions=None, hidden_size=model.hidden.out_features,
        training={**(training or {}), "serving_ready": False},
    )


def load_observation_value(path: str | Path, *, schema: FeatureSchema | None = None) -> tuple[ObservationValueNetwork, CheckpointMetadata]:
    """Load the offline observation model, rejecting full-state checkpoints."""
    metadata, weights = load_checkpoint(path, features=schema or observation_feature_schema(), actions=None)
    with torch.random.fork_rng(devices=[]):
        model = ObservationValueNetwork(metadata["architecture"]["hidden_size"], len(metadata["features"]["names"]))
    model.load_state_dict({
        "hidden.weight": torch.tensor(weights["hidden_weights"], dtype=torch.float32),
        "hidden.bias": torch.tensor(weights["hidden_bias"], dtype=torch.float32),
        "value.weight": torch.tensor([weights["output_weights"]], dtype=torch.float32),
        "value.bias": torch.tensor([weights["output_bias"]], dtype=torch.float32),
    })
    return model.eval(), metadata
