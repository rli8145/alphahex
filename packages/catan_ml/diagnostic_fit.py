"""Fit nested CPU baselines and value ablations, resuming at each completed head."""

import hashlib
from time import perf_counter

import numpy as np
import torch

from .diagnostic_cache import ScorerData, blocks, value_data
from .diagnostic_contract import FIT_VERSION, FitRecord
from .diagnostic_games import ROOT
from .leaf import digest, schema
from .observation_value import load_observation_value, save_observation_value
from .pilot_fit import fit_value
from .policy_metrics import scorer_rows
from .policy_model import fit_policy, load_policy_model, save_policy_model
from .scale import checked
from .self_play import atomic, encode
from .value_metrics import _game_bootstrap_intervals, calibration_metrics, paired_loss_differences

SETTINGS = {
    "value": dict(learning_rate=.01, weight_decay=.0001, dropout=0.),
    "low_lr": dict(learning_rate=.001, weight_decay=.0001, dropout=0.),
    "decay": dict(learning_rate=.01, weight_decay=.01, dropout=0.),
    "dropout": dict(learning_rate=.01, weight_decay=.0001, dropout=.20),
    "policy": dict(epochs=60, patience=8, batch_size=64, learning_rate=.003, weight_decay=.0001),
}


def paths(n, head):
    folder = ROOT / "fits" / str(n)
    return folder / f"{head}.json", folder / f"{head}.fit.json"


@torch.inference_mode()
def value_metrics(model, test, ends):
    p = model(test.features).sigmoid().numpy().astype(float)
    y = test.outcomes.numpy()
    ids = np.asarray(test.game_ids)
    after = ends + 3  # outgoing chooser at i, nonchooser at the next ply
    if not len(ends) or not np.array_equal(ids[ends], ids[after]) or not np.array_equal(y[ends], y[after]):
        raise ValueError("invalid turn boundary")
    metrics = calibration_metrics(p, y, ids)
    for key, index in (("end_turn", ends), ("opponent_roll", after)):
        metrics[key] = calibration_metrics(p[index], y[index], ids[index])
        metrics[key]["bias"] = float((p[index] - y[index]).mean())
    metrics["boundary_shift"] = float((p[after] - p[ends]).mean())
    return metrics, p


def policy_metrics(model, test):
    rows = scorer_rows(model, test)[:, :2]
    ids = [s.game_id for s in test]
    intervals = _game_bootstrap_intervals(rows, ids, seed=0, samples=1000)
    metrics = dict(positions=len(rows), games=len(set(ids)))
    for name, value, interval in zip(("top1", "cross_entropy"), rows.mean(axis=0), intervals, strict=True):
        metrics[name] = dict(value=float(value), ci95=interval)
    return metrics, rows


def source_hash(schedules):
    return hashlib.sha256(encode([[pin for _, pin in schedule] for schedule in schedules])).hexdigest()


def fit_head(n, head, *, folder=None, schedules=None, settings=None):
    torch.set_num_threads(1)
    if settings is None:
        settings = SETTINGS[head]
    if folder is None:
        path, record = paths(n, head)
        train, val, test = blocks("train", n), blocks("val", 240), blocks("eval", 240)
    else:
        path, record = folder / f"{head}.json", folder / f"{head}.fit.json"
        train, val, test = schedules
    source = source_hash((train, val, test))
    if record.exists():
        saved = checked(record, FitRecord, FIT_VERSION)
        if (saved["head"] != head or saved["games"] != n or saved["settings"] != settings
                or saved["source_sha256"] != source or saved["file_sha256"] != digest(path)):
            raise ValueError("changed fit inputs or checkpoint")
        return saved
    start = perf_counter()
    metadata = dict(diagnostic_fit=FIT_VERSION, source_sha256=source, games=n, settings=settings)
    if head == "policy":
        model, curve = fit_policy("scorer", ScorerData(train), ScorerData(val), **settings)
        save_policy_model(path, model, training=metadata)
        model, _ = load_policy_model(path, "scorer")
        metrics, _ = policy_metrics(model, ScorerData(test))
    else:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(0)
            model, curve = fit_value(value_data(train)[0], value_data(val)[0], **settings)
        save_observation_value(path, model, schema=schema(), training=metadata)
        model, _ = load_observation_value(path, schema=schema())
        metrics, _ = value_metrics(model, *value_data(test))
    result = FitRecord(version=FIT_VERSION, head=head, games=n, settings=settings, source_sha256=source,
                       file_sha256=digest(path), seconds=perf_counter() - start, curve=curve, metrics=metrics)
    atomic(record, encode(result))
    print(n, head, "epochs", len(curve), "best", min(curve, key=lambda x: x["validation_loss"]),
          "seconds", round(result["seconds"]), flush=True)
    return result


def paired_changes(sizes):
    """Adjacent-prefix differences on the very same offline games."""
    torch.set_num_threads(1)
    schedule = blocks("eval", 240)
    test, ends = value_data(schedule)
    samples = ScorerData(schedule)
    ids = [s.game_id for s in samples]
    differences = {}
    previous = None
    for n in sizes:
        value, _ = load_observation_value(paths(n, "value")[0], schema=schema())
        policy, _ = load_policy_model(paths(n, "policy")[0], "scorer")
        _, p = value_metrics(value, test, ends)
        _, rows = policy_metrics(policy, samples)
        if previous is not None:
            old_n, old_p, old_rows = previous
            delta = paired_loss_differences(p, old_p, test.outcomes.numpy(), test.game_ids)
            diff = rows - old_rows
            intervals = _game_bootstrap_intervals(diff, ids, seed=0, samples=1000)
            for key, value, ci in zip(("top1", "cross_entropy"), diff.mean(axis=0), intervals, strict=True):
                delta[key] = dict(difference=float(value), ci95=ci)
            differences[f"{n}-{old_n}"] = delta
        previous = n, p, rows
    return differences
