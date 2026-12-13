"""Matched action agreement with a deeper fixed-work model-free search."""

import hashlib
import random
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from statistics import mean

import numpy as np
import torch

from catan_bots.mcts_bot import DEFAULT_WEIGHTS, MCTSBot
from catan_engine.actions import Action
from catan_engine.observation import determinize
from catan_engine.rules import get_legal_actions

from .diagnostic_contract import PROBE_VERSION, ProbeRecord
from .diagnostic_games import ROOT, config, read_corpus
from .leaf import digest
from .pilot_agents import _priors
from .policy_model import load_policy_model
from .scale import checked
from .scale_data import ScaleActor, read_game, seeds
from .schema import canonical_action_id
from .self_play import atomic, encode
from .value_metrics import _game_bootstrap_intervals


def mixed(policy, obs, actions):
    return [.75 * value + .25 / len(actions) for value in _priors(policy, obs, actions)]


def positions(game):
    searched = [pos["chooser"] for pos in game["positions"]
                if pos["search"] != "shortcut" and pos["chooser"]["observation"]["phase"] == "MAIN"]
    if len(searched) < 3:
        raise ValueError("insufficient searched decisions")
    return [searched[i * len(searched) // 3] for i in (1, 2)]


def decide(row, seed, iterations, **options):
    """Only the chooser's observation, public legal set and matched RNG enter search."""
    obs = row["observation"]
    rng_seed = (seed << 20) + row["ply"]
    legal = get_legal_actions(determinize(obs, random.Random(rng_seed)))
    if sorted(set(map(canonical_action_id, legal))) != row["legal_mask"]:
        raise ValueError("probe legal mask changed")
    bot = MCTSBot(weights=DEFAULT_WEIGHTS, iterations=iterations, use_value_network=False, **options)
    action = bot.choose_action(obs, legal, random.Random(rng_seed))
    info = bot.last_decision_info()
    if info["determinize_fallback"] or info["iterations"] != iterations:
        raise ValueError("unexpected search work")
    children = info["root_child_visits"]
    return dict(action=canonical_action_id(action), iterations=iterations, coverage=info["root_coverage"],
                shortlist=[canonical_action_id(Action.from_dict(c["action"])) for c in children])


def _probe(job):
    name, seed, game_pin, policy_path, policy_pin = job
    torch.set_num_threads(1)
    path = ROOT / name / "probes" / f"{seed}.json"
    source = hashlib.sha256(encode([name, seed, game_pin, policy_pin, PROBE_VERSION])).hexdigest()
    if path.exists():
        doc = checked(path, ProbeRecord, PROBE_VERSION)
        if doc["seed"] != seed or doc["source_sha256"] != source or len(doc["decisions"]) != 2:
            raise ValueError("changed probe")
        return doc
    plan = config(name)
    if digest(ROOT / name / "games" / f"{seed}.json.gz") != game_pin:
        raise ValueError("changed probe source")
    game = read_game(ROOT / name, "eval", seed, plan=plan, identity=ScaleActor(plan["teacher"]).describe())
    if name == "prior":
        if digest(policy_path) != policy_pin:
            raise ValueError("changed policy")
        policy, _ = load_policy_model(policy_path, "scorer")
        prior = partial(_priors, policy)
        arms = {"original": dict(iterations=220, root_policy=prior),
                "mixed": dict(iterations=220, root_policy=partial(mixed, policy)),
                "first_visit": dict(iterations=220, root_policy=prior, first_visit_main=True)}
    else:
        arms = {str(k): dict(iterations=k, rollout_depth=1, branch_limit=4) for k in (24, 96)}
    decisions = []
    for row in positions(game):
        reference = decide(row, seed, 2048)
        results = {key: decide(row, seed, **options) for key, options in arms.items()}
        if len({tuple(r["shortlist"]) for r in results.values()}) != 1:
            raise ValueError("different shortlists on matched probe")
        if name == "prior" and results["first_visit"]["coverage"] != 1:
            raise ValueError("first visit failed to cover all actions")
        decisions.append(dict(ply=row["ply"], reference=reference, arms=results))
    doc = ProbeRecord(version=PROBE_VERSION, seed=seed, source_sha256=source, decisions=decisions)
    atomic(path, encode(doc))
    return doc


def summarize(records, keys=None):
    samples = [d for r in records for d in r["decisions"]]
    ids = [str(r["seed"]) for r in records for _ in r["decisions"]]
    result = dict(boards=len(records), positions=len(samples), records_sha256=hashlib.sha256(encode(records)).hexdigest())
    # Canonical JSON sorts keys. Never rely on dict order after a restart.
    if keys is None:
        keys = ("original", "mixed", "first_visit") if "original" in samples[0]["arms"] else ("24", "96")
    baseline = None
    for key in keys:
        agreements = np.asarray([d["arms"][key]["action"] == d["reference"]["action"] for d in samples], float)
        if baseline is None:
            baseline = agreements
        delta = agreements - baseline
        intervals = _game_bootstrap_intervals(np.stack([agreements, delta], axis=1), ids, seed=0, samples=1000)
        result[key] = dict(matches=int(agreements.sum()), agreement=float(agreements.mean()), ci95=intervals[0],
                           change=float(delta.mean()), change_ci95=intervals[1],
                           coverage=mean(d["arms"][key]["coverage"] for d in samples),
                           incomplete=sum(d["arms"][key]["coverage"] < 1 for d in samples),
                           reference_omitted=sum(d["reference"]["action"] not in d["arms"][key]["shortlist"]
                                                 for d in samples))
    return result


def probe(name, policy_path=None):
    corpus = read_corpus(name)
    pin = digest(policy_path) if policy_path else None
    jobs = [(name, seed, corpus["games"][str(seed)], policy_path, pin) for seed in seeds(config(name), "eval")]
    records = []
    with ProcessPoolExecutor(6) as pool:
        for record in pool.map(_probe, jobs):
            records.append(record)
            if len(records) % 12 == 0:
                print(name, "probes", len(records), "/", len(jobs), flush=True)
    return summarize(records)


def _shortlist(job):
    seed, game_pin = job
    root = ROOT / "teacher24"
    old = checked(root / "probes" / f"{seed}.json", ProbeRecord, PROBE_VERSION)
    path = root / "shortlist" / f"{seed}.json"
    source = hashlib.sha256(encode([old, game_pin, "breadth6-depth1-6"])).hexdigest()
    if path.exists():
        saved = checked(path, ProbeRecord, PROBE_VERSION)
        if saved["source_sha256"] != source or saved["seed"] != seed:
            raise ValueError("changed shortlist probe")
        return saved
    plan = config("teacher24")
    if digest(root / "games" / f"{seed}.json.gz") != game_pin:
        raise ValueError("changed teacher source")
    game = read_game(root, "eval", seed, plan=plan, identity=ScaleActor(plan["teacher"]).describe())
    decisions = []
    for row, previous in zip(positions(game), old["decisions"], strict=True):
        if row["ply"] != previous["ply"]:
            raise ValueError("changed position")
        arms = {"24": previous["arms"]["24"]}
        for depth in (1, 6):
            arms[f"depth{depth}"] = decide(row, seed, 24, rollout_depth=depth, branch_limit=6)
        decisions.append(dict(ply=row["ply"], reference=previous["reference"], arms=arms))
    doc = ProbeRecord(version=PROBE_VERSION, seed=seed, source_sha256=source, decisions=decisions)
    atomic(path, encode(doc))
    return doc


if __name__ == "__main__":
    corpus = read_corpus("teacher24")
    tasks = [(seed, corpus["games"][str(seed)]) for seed in seeds(config("teacher24"), "eval")]
    with ProcessPoolExecutor(6) as pool:
        records = list(pool.map(_shortlist, tasks))
    print(summarize(records, ("24", "depth1", "depth6")))
