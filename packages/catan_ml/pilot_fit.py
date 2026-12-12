"""Train T4.6 models on nested whole-game prefixes and evaluate frozen fits."""

import argparse
import copy
import hashlib
import json
from collections import Counter
from pathlib import Path

import torch
from torch.nn.functional import binary_cross_entropy_with_logits

from .dataset import TrainingDataset, shard_set_digest
from .observation_features import FEATURE_NAMES
from .observation_value import fit_value_network, load_observation_value, save_observation_value, value_samples
from .pilot_contract import PILOT_SEEDS, PILOT_VERSION, PilotSummary
from .pilot_games import MAX_TURNS, SPLITS, STRIDE
from .policy_games import FairGreedyTeacher
from .policy_metrics import scorer_rows, summarize
from .policy_model import fit_policy, load_policy_model, save_policy_model
from .policy_samples import policy_samples
from .schema import TRAINING_DATA_VERSION
from .value_baseline import _VP_PRODUCTION, _fit_logistic
from .value_metrics import calibration_metrics, paired_loss_differences

EPOCHS = 120
PATIENCE = 10


def read_split(dataset, split, teacher, seen_boards):
    loaded = dataset.read(split=split, suite_splits=SPLITS)
    if loaded.rejected_headers or loaded.rejected_rows or loaded.missing_rows:
        raise ValueError("incomplete or quarantined pilot data")
    records = sorted(loaded.records, key=lambda r: (r["game"]["seeds"]["runner_seed"], r["ply"]))
    boards = {}
    for row in records:
        game = row["game"]
        seed = game["seeds"]["runner_seed"]
        source = row["provenance"]
        if (SPLITS.get(game["board_suite"]) != split or "pair_id" in game
                or source["teacher_type"] != "heuristic_imitation" or source["teacher_observation"] != "fair"
                or source["agent_spec"] != teacher["spec"] or source["agent_digest"] != teacher["model_digest"]
                or row["teacher_action_id"] != row["action_id"] or len(row["legal_mask"]) < 2):
            raise ValueError(f"unexpected pilot provenance or split on seed {seed}")
        boards[seed] = game["seeds"]["board_seed"]
    if (set(boards) != set(PILOT_SEEDS[split]) or len(loaded.shard_digests) != len(boards)
            or len(set(boards.values())) != len(boards) or seen_boards.intersection(boards.values())):
        raise ValueError("missing, repeated or unexpected pilot boards")
    seen_boards.update(boards.values())
    stats = {
        "games": len(boards), "first": min(boards), "last": max(boards), "rows": len(records),
        "capped": len({r["game"]["game_id"] for r in records if r["truncated"]}),
        "masked": sum(not r["value_mask"] for r in records),
        "phases": dict(Counter(r["observation"]["phase"] for r in records)),
        "shards_digest": shard_set_digest(loaded.shard_digests),
    }
    return records, stats


def fit_value(train, val):
    history, best = [], None
    best_loss = float("inf")
    best_epoch = 0

    @torch.no_grad()
    def observe(model, loss):
        nonlocal best, best_epoch, best_loss
        validation = binary_cross_entropy_with_logits(model(val.features), val.outcomes).item()
        epoch = len(history) + 1
        history.append({"epoch": epoch, "train_loss": loss, "validation_loss": validation})
        if validation < best_loss:
            best, best_epoch, best_loss = copy.deepcopy(model).eval(), epoch, validation
        return epoch - best_epoch >= PATIENCE

    fit_value_network(train, epochs=EPOCHS, on_epoch=observe)
    if best is None:
        raise ValueError("no finite validation BCE")
    return best, history


def offline_metrics(policy, value, train, test):
    samples = policy_samples(test)
    eval_data = value_samples(test)
    columns = [FEATURE_NAMES.index(name) for name in _VP_PRODUCTION]
    slopes, intercept = _fit_logistic(train.features[:, columns], train.outcomes)
    control = (eval_data.features[:, columns].double() @ slopes + intercept).sigmoid().tolist()
    with torch.inference_mode():
        predictions = value(eval_data.features).double().sigmoid().tolist()
    truth = eval_data.outcomes.tolist(), eval_data.game_ids
    return {
        "policy": summarize(scorer_rows(policy, samples), samples),
        "value": calibration_metrics(predictions, *truth),
        "vp_production_logistic": calibration_metrics(control, *truth),
        "value_minus_control": paired_loss_differences(predictions, control, *truth),
    }


def run(root: Path) -> PilotSummary:
    torch.set_num_threads(1)
    dataset = TrainingDataset(root / "games")
    teacher = FairGreedyTeacher().describe()
    card = {"version": TRAINING_DATA_VERSION, "teacher": teacher, "max_turns": MAX_TURNS, "stride": STRIDE}
    seen = set()
    train, card["train"] = read_split(dataset, "train", teacher, seen)
    val, card["val"] = read_split(dataset, "val", teacher, seen)
    train_policy, val_policy, val_value = policy_samples(train), policy_samples(val), value_samples(val)
    fits = []
    for count in (64, 128, 256):
        subset = [r for r in train if r["game"]["seeds"]["runner_seed"] < PILOT_SEEDS["train"].start + count]
        train_value = value_samples(subset)
        value, v_curve = fit_value(train_value, val_value)
        policy, p_curve = fit_policy("scorer", train_policy[:len(subset)], val_policy, epochs=EPOCHS, patience=PATIENCE)
        fit = {"games": count, "rows": len(subset), "value_rows": len(train_value.outcomes)}
        for name, curve in (("policy", p_curve), ("value", v_curve)):
            fit[name] = {"curve": curve, "best": min(curve, key=lambda e: e["validation_loss"])}
            print(count, name, fit[name]["best"], len(curve), flush=True)
        fits.append(fit)

    checkpoints = {}
    provenance = {"pilot_version": PILOT_VERSION, "train": card["train"], "val": card["val"]}
    for name, save, model in (("policy", save_policy_model, policy), ("value", save_observation_value, value)):
        path = root / f"{name}.json"
        save(path, model, training={**provenance, "epoch": fit[name]["best"]["epoch"]})
        checkpoints[name] = {"file_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    policy, p_meta = load_policy_model(root / "policy.json", "scorer")
    value, v_meta = load_observation_value(root / "value.json")
    checkpoints["policy"]["weights_digest"] = p_meta["weights_digest"]
    checkpoints["value"]["weights_digest"] = v_meta["weights_digest"]
    test, card["eval"] = read_split(dataset, "eval", teacher, seen)
    return PilotSummary(version=PILOT_VERSION, dataset=card, fits=fits, checkpoints=checkpoints,
                        offline=offline_metrics(policy, value, train_value, test),
                        screen=[], confirmation=[], decision="pending")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    summary = run(args.root)
    (args.root / "fit.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
