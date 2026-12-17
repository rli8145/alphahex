"""P4.1 offline diagnostic. Only archived cycle 7 training observations enter search."""

from __future__ import annotations

import argparse
import gc
import gzip
import hashlib
import json
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

from catan_bots import mcts_bot as m
from catan_engine.actions import Action
from catan_engine.observation import determinize
from catan_engine.rules import get_legal_actions
from catan_ml.schema import canonical_action_id

VERSION = 1
PANEL = "470d7015a6cbf4817729e8c1f189d6d8873a6beb467b090839256fba9b1a976a"
PIN = "f8061e975af2f71a7835be9be7122550a4770ebf6d43f85f1e7fc91af6647928"
GROUPS = ("main", "dev", "robber") * 60 + ("main",) * 20
REPEATS = {"single": 8, "reference": 16, "ensemble": 8, "ismcts": 8}


def store(path, obj):
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(obj, sort_keys=True, allow_nan=False), encoding="utf8")
    temp.replace(path)


def category(row):
    obs = row["observation"]
    opp = obs["public_players"][1 - obs["player_id"]]
    if len(row["legal_mask"]) < 2 or not opp["dev_card_count"] or not obs["dev_cards_remaining"]:
        return None
    if obs["phase"] == "MOVE_ROBBER":
        return "robber" if obs["opponent_resources"] and sum(obs["opponent_resources"].values()) else None
    if obs["phase"] == "MAIN":
        kinds = [json.loads(k)[0] for k in row["legal_mask"]]
        return "dev" if any(k.startswith("PLAY_") or k == "BUY_DEV_CARD" for k in kinds) else "main"
    return None


def legal_for(obs):
    return get_legal_actions(determinize(obs, random.Random(0)))


def select_positions(t49):
    chosen, boards = [], set()
    for seed in range(2_000_000, 2_003_000):
        path = t49 / f"phase3/cycle7/games/{seed}.json.gz"
        with gzip.open(path) as f:
            game = json.load(f)
        header = game["header"]
        seeds = header["game"]["seeds"]
        if (header["game"]["board_suite"] != "scale-phase3-cycle7-train"
                or seeds["runner_seed"] != seed or game["version"] != 1):
            raise ValueError("unexpected training source")
        if header["truncated"] or seeds["board_seed"] in boards:
            continue
        group = GROUPS[len(chosen)]
        rows = [p["chooser"] for p in game["positions"] if category(p["chooser"]) == group]
        random.Random(seed).shuffle(rows)
        for row in rows:
            obs = row["observation"]
            legal = legal_for(obs)
            if sorted(set(map(canonical_action_id, legal))) != row["legal_mask"]:
                raise ValueError("changed legal set")
            if m._immediate_winning_actions(determinize(obs, random.Random(0)), legal):
                continue
            chosen.append(dict(group=group, seed=seed, board=seeds["board_seed"], ply=row["ply"], obs=obs))
            boards.add(seeds["board_seed"])
            break
        if len(chosen) == len(GROUPS):
            return dict(version=VERSION, manifest=PIN, positions=chosen)
    raise ValueError("insufficient training boards")


def initialize(manifest, panel, directory):
    global bot, positions, output
    import torch
    from catan_ml.leaf import load_search

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != PIN:
        raise ValueError("wrong champion")
    bot, _ = load_search("tempered-blend", manifest)
    bot.deadline_margin = m.DeadlineMargin(250)
    positions, output = panel, directory


def timed(position, method, seconds, repeat):
    obs = position["obs"]
    seed = position["seed"]
    legal = legal_for(obs)
    reference = method == "reference"
    search = random.Random(f"ref:{seed}:{repeat}" if reference else f"probe:{seed}")
    worlds = random.Random(f"{'ref' if reference else 'probe'}:world:{seed}:{repeat}")
    if method in ("ensemble", "ismcts"):
        from .hidden import variant

        player = variant(bot, method + "-v1", worlds=worlds)
        injection = nullcontext()
    else:
        player = bot
        injection = patch.object(m, "determinize", lambda o, rng: determinize(o, worlds))
    # Each process runs one decision at a time. Only root sampling is rerouted
    # for the champion. Neither the chooser RNG nor the simulation RNG varies.
    pauses = [0., 0., 0.]
    start_gc = 0.

    def trace(event, info):
        nonlocal start_gc
        if event == "start":
            start_gc = time.perf_counter()
        else:
            g = info["generation"]
            pauses[g] = max(pauses[g], time.perf_counter() - start_gc)

    gc.callbacks.append(trace)
    try:
        with injection:
            action = player.choose_action(obs, legal, search, deadline=time.perf_counter() + seconds)
    finally:
        gc.callbacks.remove(trace)
    info = player.last_decision_info()
    if info["determinize_fallback"] or info["iterations"] <= 0 or not info["stopped_by_deadline"]:
        raise ValueError(f"unexpected shortcut {seed}: {info}")
    key = canonical_action_id(action)
    children = {canonical_action_id(Action.from_dict(c["action"])): c for c in info["root_child_visits"]}
    chosen = children[key]
    if chosen["search_estimate"] is None:
        raise ValueError("unevaluated move")
    return dict(action=key, q=chosen["search_estimate"], visits=chosen["visits"], gc=pauses,
                elapsed=info["elapsed_s"], overshoot=info["overshoot_s"], iterations=info["iterations"])


def run(job):
    index, method, seconds, repeat = job
    position = positions[index]
    path = output / f"{index}-{method}-{seconds}-{repeat}.json"
    identity = dict(version=VERSION, job=job, seed=position["seed"], ply=position["ply"])
    if path.exists():
        saved = json.loads(path.read_text())
        if any(saved[k] != v for k, v in identity.items()):
            raise ValueError("stale probe")
    else:
        store(path, dict(**identity, result=timed(position, method, seconds, repeat)))


def jobs(methods):
    return [[i, method, seconds, rep] for i in range(len(GROUPS)) for method in methods
            for seconds in ((15,) if method == "reference" else (5, 15)) for rep in range(REPEATS[method])]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("t49", type=Path)
    parser.add_argument("methods", nargs="+", choices=["select", *REPEATS])
    parser.add_argument("--workers", type=int, choices=range(1, 11), default=10)
    args = parser.parse_args()
    directory = Path(f"data/training/p41-v{VERSION}")
    directory.mkdir(parents=True, exist_ok=True)
    panel = directory / "panel.json"
    if args.methods == ["select"]:
        selection = select_positions(args.t49)
        if panel.exists() and json.loads(panel.read_text()) != selection:
            raise ValueError("panel changed")
        store(panel, selection)
        print(hashlib.sha256(panel.read_bytes()).hexdigest())
        return
    if hashlib.sha256(panel.read_bytes()).hexdigest() != PANEL:
        raise ValueError("panel digest mismatch")
    doc = json.loads(panel.read_text())
    if doc["version"] != VERSION or doc["manifest"] != PIN or len(doc["positions"]) != len(GROUPS):
        raise ValueError("wrong panel")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    init = (args.t49 / "phase2/cycle6/manifest.json", doc["positions"], directory)
    work = jobs(args.methods)
    with ProcessPoolExecutor(args.workers, initializer=initialize, initargs=init) as pool:
        for n, _ in enumerate(pool.map(run, work), 1):
            if n % 100 == 0:
                print(n, "/", len(work), flush=True)


if __name__ == "__main__":
    main()
