"""Complete-panel scoring for the P4.1 training-only diagnostic."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean, median

import numpy as np

from catan_bots import mcts_bot as m
from catan_engine.observation import determinize
from catan_engine.rules import get_legal_actions
from catan_ml.schema import canonical_action_id

from . import world_probe as probe

DIRECTORY = Path(f"data/training/p41-v{probe.VERSION}")
VALUE_WORLDS = 128
METHODS = ("single", "ensemble", "ismcts")
METRICS = ("changed", "bits", "agreement", "mae")


def path_for(job):
    i, method, seconds, repeat = job
    return DIRECTORY / f"{i}-{method}-{seconds}-{repeat}.json"


def complete(jobs):
    if any(not path_for(job).is_file() for job in jobs):
        raise ValueError("incomplete timed panel")


def read(position, i, method, seconds):
    rows = []
    for repeat in range(probe.REPEATS[method]):
        job = [i, method, seconds, repeat]
        doc = json.loads(path_for(job).read_text())
        if (doc["version"] != probe.VERSION or doc["job"] != job or
                doc["seed"] != position["seed"] or doc["ply"] != position["ply"]):
            raise ValueError(f"inconsistent result for {job}")
        row = doc["result"]
        if not 0 <= row["q"] <= 1 or row["iterations"] <= 0 or row["visits"] < 0:
            raise ValueError(f"invalid estimate for {job}")
        rows.append(row)
    return rows


def reference(rows):
    counts = Counter(r["action"] for r in rows)
    return min(counts, key=lambda a: (-counts[a], -mean(r["q"] for r in rows if r["action"] == a), a))


def metrics(rows, ref, targets):
    counts = Counter(r["action"] for r in rows)
    p = [n / len(rows) for n in counts.values()]
    return [int(len(counts) > 1), -sum(x * math.log2(x) for x in p), counts[ref] / len(rows),
            mean(abs(r["q"] - targets[r["action"]]) for r in rows)]


def targets(position, keys, bot):
    """Apply each selected action to each fresh common world, then roll out."""
    obs, seed = position["obs"], position["seed"]
    seat = obs["player_id"]
    sums = dict.fromkeys(sorted(keys), 0.)
    token = m._SEARCH_SEAT.set(seat)
    try:
        for rep in range(VALUE_WORLDS):
            world = determinize(obs, random.Random(f"value:world:{seed}:{rep}"))
            legal = get_legal_actions(world)
            actions = {canonical_action_id(a): a for a in legal}
            budget = m._effective_budget(world, seat, legal, iterations=bot.iterations,
                                         rollout_depth=bot.rollout_depth, branch_limit=bot.branch_limit)
            for key in sums:
                rng = random.Random(f"value:roll:{seed}:{rep}")
                after = m._apply(world, actions[key], rng)
                sums[key] += m._rollout(after, seat, budget.rollout_depth, budget.branch_limit,
                                        bot.weights, None, rng, bot.leaf_value, bot.leaf_weight)
    finally:
        m._SEARCH_SEAT.reset(token)
    return {key: total / VALUE_WORLDS for key, total in sums.items()}


def board_results(index):
    pos = probe.positions[index]
    ref = reference(read(pos, index, "reference", 15))
    groups = [[read(pos, index, method, seconds) for method in METHODS] for seconds in (5, 15)]
    actions = {row["action"] for group in groups for rows in group for row in rows}
    estimates = targets(pos, actions, probe.bot)
    return [[metrics(rows, ref, estimates) for rows in group] for group in groups]


def intervals(data, draws):
    # Leading dimension is the board. All six sets of eight repeats stay paired.
    estimates = np.concatenate([data[batch].mean(axis=1) for batch in np.array_split(draws, 100)])
    lo, hi = np.percentile(estimates, [2.5, 97.5], axis=0)
    return np.stack([data.mean(axis=0), lo, hi], axis=-1)


def report(panel, data):
    draws = np.random.default_rng(4101).integers(len(panel), size=(10000, len(panel)))
    absolute = intervals(data, draws)
    paired = intervals(data[:, :, 1:] - data[:, :, :1], draws)
    output = {}
    for b, seconds in enumerate((5, 15)):
        for j, method in enumerate(METHODS):
            rows = [row for i, position in enumerate(panel) for row in read(position, i, method, seconds)]
            output[f"{method}-{seconds}"] = dict(
                estimates=dict(zip(METRICS, absolute[b, j].tolist(), strict=True)),
                paired=dict(zip(METRICS, paired[b, j - 1].tolist(), strict=True)) if j else None,
                median_iterations=median(row["iterations"] for row in rows),
                max_full_ms=max(row["gc"][2] for row in rows) * 1000,
                max_pause_ms=max(max(row["gc"]) for row in rows) * 1000,
                min_headroom_ms=(seconds - max(row["elapsed"] for row in rows)) * 1000,
                overruns=sum(row["overshoot"] > 0 for row in rows),
                strata={group: data[[p["group"] == group for p in panel], b, j].mean(axis=0).tolist()
                        for group in sorted(set(probe.GROUPS))},
            )
    return dict(version=probe.VERSION, panel=probe.PANEL, manifest=probe.PIN, results=output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("t49", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 11), default=10)
    args = parser.parse_args()
    raw = (DIRECTORY / "panel.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != probe.PANEL:
        raise ValueError("wrong panel")
    panel = json.loads(raw)["positions"]
    complete(probe.jobs(probe.REPEATS))
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    init = (args.t49 / "phase2/cycle6/manifest.json", panel, DIRECTORY)
    with ProcessPoolExecutor(args.workers, initializer=probe.initialize, initargs=init) as pool:
        data = np.asarray(list(pool.map(board_results, range(len(panel)))))
    doc = report(panel, data)
    probe.store(DIRECTORY / "report.json", doc)
    print(json.dumps(doc, indent=2))


if __name__ == "__main__":
    main()
