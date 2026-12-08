"""Fit the offline value network and two logistic controls on whole-game splits."""

import argparse
import json
from collections.abc import Mapping
from math import isfinite
from pathlib import Path

import torch
from torch import Tensor, nn

from catan_engine.observation import OBSERVATION_VERSION
from catan_engine.resources import ALL_RESOURCES
from catan_engine.state import RULES_VERSION
from catan_eval.arena import SUITES

from .dataset import TrainingDataset, _group_splits, _seed_key
from .observation_features import FEATURE_NAMES, FEATURE_SCHEMA_VERSION
from .observation_value import ValueSamples, fit_value_network, save_observation_value, value_samples
from .schema import TRAINING_DATA_VERSION
from .value_games import VALUE_SUITE_SPLITS, generate_value_games
from .value_metrics import calibration_metrics, paired_loss_differences, prediction_losses

SUMMARY_VERSION = 2
_BOOTSTRAP_SAMPLES = 1000
_VISIBLE_VP = ("visible_vp_delta",)
_VP_PRODUCTION = _VISIBLE_VP + tuple(
    f"{side}_production_{resource.name.lower()}"
    for side in ("own", "opponent")
    for resource in ALL_RESOURCES
)
_LOGISTIC_FEATURES = {
    "visible_vp_logistic": _VISIBLE_VP,
    "vp_production_logistic": _VP_PRODUCTION,
    "full_linear": FEATURE_NAMES,
}
_LOGISTIC_L2 = 1e-4


def read_value_splits(
    dataset: TrainingDataset, *, final_margins: Mapping[str, int] | None = None,
) -> tuple[ValueSamples, ValueSamples, dict]:
    """Read validated shards using grouped assignments and refuse cross-split seeds."""
    loaded = dataset.read()
    if loaded.rejected_headers or loaded.rejected_rows or loaded.missing_rows:
        raise ValueError(
            f"dataset has {loaded.rejected_headers} rejected headers, {loaded.rejected_rows} rejected rows "
            f"and {loaded.missing_rows} missing rows. Check {dataset.root / 'quarantine'}"
        )
    shards = dataset.manifest()["games"]
    # Share the reader's group assignment and retain zero-row shards in game counts.
    group_splits = _group_splits([shard["game"] for shard in shards], VALUE_SUITE_SPLITS)
    assignments = {
        shard["game"]["game_id"]: group_splits[_seed_key(shard["game"])]
        for shard in shards
    }
    groups = {split: [] for split in ("train", "val", "eval")}
    for shard in shards:
        groups[assignments[shard["game"]["game_id"]]].append(shard)

    arena_dev = set(SUITES["dev"])
    for shard in groups["train"]:
        seed = shard["game"]["seeds"]["runner_seed"]
        if seed in arena_dev:
            raise ValueError(f"training game runner_seed {seed} is in the arena dev seed suite")

    seen = {}
    for split, group in groups.items():
        for shard in group:
            game = shard["game"]
            for kind, value in game["seeds"].items():
                prior_split = seen.setdefault((kind, value), split)
                if prior_split != split:
                    raise ValueError(f"{kind} {value!r} appears in both {prior_split} and {split} splits")

    records = {split: [] for split in groups}
    for row in sorted(loaded.records, key=lambda row: (row["game"]["game_id"], row["ply"])):
        records[assignments[row["game"]["game_id"]]].append(row)
    stats = {}
    for split, group in groups.items():
        rows = records[split]
        stats[split] = {
            "games": len(group),
            "capped_games": sum(shard["truncated"] for shard in group),
            "positions": len(rows),
            "masked_positions": sum(not row["value_mask"] for row in rows),
            "scored_games": len({row["game"]["game_id"] for row in rows if row["value_mask"]}),
        }
    train = value_samples(records["train"], final_margins=final_margins)
    evaluation = value_samples(records["eval"])
    return train, evaluation, stats


def _fit_logistic(features: Tensor, outcomes: Tensor) -> tuple[Tensor, Tensor]:
    """Fit an intercept and L2-regularized slopes with full-batch BCE."""
    features, outcomes = features.double(), outcomes.double()
    coefficients = torch.zeros(features.shape[1], dtype=torch.float64, requires_grad=True)
    intercept = torch.zeros((), dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([coefficients, intercept], max_iter=200, line_search_fn="strong_wolfe")
    bce = nn.BCEWithLogitsLoss()

    def closure() -> Tensor:
        optimizer.zero_grad()
        loss = bce(features @ coefficients + intercept, outcomes) + _LOGISTIC_L2 / 2 * coefficients.square().sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    return coefficients.detach(), intercept.detach()


def run_value_baseline(
    dataset: TrainingDataset,
    *,
    checkpoint: Path,
    seed: int = 0,
    margin_weight: float = 0.0,
    final_margins: Mapping[str, int] | None = None,
) -> dict:
    """Fit on train and score the four fixed models on the same held-out positions."""
    train, evaluation, splits = read_value_splits(dataset, final_margins=final_margins if margin_weight else None)
    if train.outcomes.unique().numel() != 2 or not len(evaluation.outcomes):
        raise ValueError("the comparison needs both training outcomes and real heldout outcomes")
    model = fit_value_network(train, seed=seed, margin_weight=margin_weight)
    with torch.inference_mode():
        train_predictions = {"observation_mlp": model(train.features).double().sigmoid().tolist()}
        predictions = {"observation_mlp": model(evaluation.features).double().sigmoid().tolist()}
    for name, feature_names in _LOGISTIC_FEATURES.items():
        columns = tuple(FEATURE_NAMES.index(feature) for feature in feature_names)
        train_features = train.features[:, columns].double()
        coefficients, intercept = _fit_logistic(train_features, train.outcomes)
        train_predictions[name] = (train_features @ coefficients + intercept).sigmoid().tolist()
        predictions[name] = (evaluation.features[:, columns].double() @ coefficients + intercept).sigmoid().tolist()

    train_outcomes = train.outcomes.tolist()
    outcomes = evaluation.outcomes.tolist()
    train_metrics = {
        name: prediction_losses(probabilities, train_outcomes) for name, probabilities in train_predictions.items()
    }
    metrics = {
        name: calibration_metrics(
            probabilities, outcomes, evaluation.game_ids, bootstrap_seed=seed, bootstrap_samples=_BOOTSTRAP_SAMPLES,
        )
        for name, probabilities in predictions.items()
    }
    paired_differences = {
        reference: {
            name: paired_loss_differences(
                probabilities, predictions[reference], outcomes, evaluation.game_ids,
                bootstrap_seed=seed, bootstrap_samples=_BOOTSTRAP_SAMPLES,
            )
            for name, probabilities in predictions.items() if name != reference
        }
        for reference in ("vp_production_logistic", "visible_vp_logistic")
    }
    minimums, maximums = train.features.amin(dim=0), train.features.amax(dim=0)
    constant_train_features = {
        name: low for name, low, high in zip(FEATURE_NAMES, minimums.tolist(), maximums.tolist(), strict=True)
        if low == high
    }
    training = {"task": "T4.3", "seed": seed, "margin_weight": margin_weight, "train_split": splits["train"]}
    save_observation_value(checkpoint, model, training=training)
    return {
        "version": SUMMARY_VERSION,
        "rules_version": RULES_VERSION,
        "observation_version": OBSERVATION_VERSION,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "training_data_version": TRAINING_DATA_VERSION,
        "seed": seed,
        "margin_weight": margin_weight,
        "bootstrap_samples": _BOOTSTRAP_SAMPLES,
        "splits": splits,
        "logistic_features": _LOGISTIC_FEATURES,
        "constant_train_features": constant_train_features,
        "train_metrics": train_metrics,
        "metrics": metrics,
        "paired_differences": paired_differences,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="directory of T4.1 game shards")
    parser.add_argument("--generate", action="store_true", help="generate the greedy self-play pilot first")
    parser.add_argument("--checkpoint", type=Path, required=True, help="output for the offline value model")
    parser.add_argument("--summary", type=Path, required=True, help="output for the metrics JSON")
    parser.add_argument("--seed", type=int, default=0, help="network and bootstrap seed")
    parser.add_argument("--margin-weight", type=float, default=0.0, help="optional VP margin weight with --generate")
    args = parser.parse_args()
    if not isfinite(args.margin_weight) or args.margin_weight < 0:
        parser.error("--margin-weight must be finite and nonnegative")
    if args.margin_weight and not args.generate:
        parser.error("--margin-weight requires --generate to collect real final scores")
    live_path = Path(__file__).resolve().parents[1] / "catan_bots" / "mcts_value_network.json"
    paths = {args.checkpoint.resolve(), args.summary.resolve()}
    if len(paths) != 2 or live_path.resolve() in paths:
        parser.error("use distinct checkpoint and summary paths outside the live checkpoint location")
    torch.set_num_threads(1)
    dataset = TrainingDataset(args.dataset)
    margins = generate_value_games(dataset) if args.generate else None
    summary = run_value_baseline(
        dataset, checkpoint=args.checkpoint, seed=args.seed, margin_weight=args.margin_weight, final_margins=margins,
    )
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
