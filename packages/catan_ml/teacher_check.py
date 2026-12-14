"""Select a phase 3 champion teaching budget from preregistered training-only probes."""

import hashlib
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor

import torch

from .diagnostic_contract import PROBE_VERSION, ProbeRecord
from .diagnostic_games import CHAMPION, CHAMPION_PIN, TEACHERS, collect, config, folder
from .diagnostic_probes import decide, positions, read_probe, revision, summarize
from .diagnostics import corpus_card
from .leaf import digest
from .phase2 import ROOT, read_history
from .scale_contract import TEACHER_REPORT_VERSION, TeacherReport
from .scale_data import ScaleActor, read_game, seeds
from .self_play import atomic, encode

BASELINE = "phase3-teacher-32x6"


def probe(job):
    seed, game_pin, sha = job
    torch.set_num_threads(1)
    root = folder(BASELINE)
    source = hashlib.sha256(encode([game_pin, CHAMPION_PIN, TEACHERS, sha])).hexdigest()
    path = root / "probes" / f"{seed}.json"
    if path.exists():
        saved = read_probe(path, seed, sha)
        if saved["source_sha256"] != source:
            raise ValueError("changed probe input")
        return saved
    plan = config(BASELINE)
    if digest(root / "games" / f"{seed}.json.gz") != game_pin:
        raise ValueError("changed probe shard")
    actor = ScaleActor(plan["teacher"])
    game = read_game(root, "eval", seed, plan=plan, identity=actor.describe())
    bot = actor.bots["full"]
    options = dict(root_policy=bot.root_policy, leaf_value=bot.leaf_value, leaf_weight=bot.leaf_weight,
                   rollout_depth=6)
    decisions = []
    for row in positions(game):
        ref = decide(row, seed, 2048, branch_limit=9, **options)
        arms = {key: decide(row, seed, it, branch_limit=width, **options)
                for key, (it, width) in TEACHERS.items()}
        decisions.append(dict(ply=row["ply"], reference=ref, arms=arms))
    result = ProbeRecord(version=PROBE_VERSION, revision=sha, seed=seed, source_sha256=source, decisions=decisions)
    atomic(path, encode(result))
    return result


def select_budget(results, cards):
    baseline = cards["32x6"]["seconds_per_finish"]
    for key in TEACHERS:
        row = results[key]
        cost = cards[key]["seconds_per_finish"]
        row.update(games_per_hour=3600 / cost, agreement_per_hour=row["agreement"] * 3600 / cost,
                   utility=row["agreement"] - .03 * math.log2(cost / baseline))
    return max((k for k in TEACHERS if k == "32x6" or results[k]["agreement"] > results["32x6"]["agreement"]),
               key=lambda k: results[k]["utility"])


def run():
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"
    torch.set_num_threads(1)
    sha = revision()
    last = read_history(ROOT, 7)[-1]
    if not last["accepted"] or last["candidate"] != CHAMPION or last["manifest_sha256"] != CHAMPION_PIN:
        raise ValueError("unverified starting champion")
    cards = {}
    jobs = []
    for key in TEACHERS:
        name = f"phase3-teacher-{key}"
        doc = collect(name, 10)
        if doc["revision"] != sha:
            raise ValueError("changed teacher calibration revision")
        cards[key] = corpus_card(name)
        print(key, cards[key]["finished"], cards[key]["seconds_per_finish"], flush=True)
        if name == BASELINE:
            jobs = [(seed, doc["games"][str(seed)], sha) for seed in seeds(config(name), "eval")]
    with ProcessPoolExecutor(10) as pool:
        records = []
        for record in pool.map(probe, jobs):
            records.append(record)
            if len(records) % 8 == 0:
                print("probe", len(records), "/", len(jobs), flush=True)
    results = summarize(records, tuple(TEACHERS))
    if results["positions"] != 96 or revision() != sha:
        raise ValueError("incomplete or changed teacher comparison")
    selected = select_budget(results, cards)
    report = TeacherReport(version=TEACHER_REPORT_VERSION, revision=sha, champion=CHAMPION,
                           manifest_sha256=CHAMPION_PIN, corpora=cards, comparisons=results, selected=selected)
    atomic(ROOT.parent / "phase3" / "teacher.json", (json.dumps(report, indent=2, allow_nan=False) + "\n").encode())
    print(selected, results, flush=True)


if __name__ == "__main__":
    run()
