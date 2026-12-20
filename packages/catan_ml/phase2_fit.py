"""Bounded-memory phase 2 learner and the T4.7 offline support checks."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from statistics import mean

import numpy as np

from . import p42_contract as p42
from .cycle_fit import _probe_game, by_phase, rankings
from .diagnostic_cache import jobs, prepare, unpack
from .diagnostic_fit import SETTINGS, fit_head
from .diagnostic_games import config, read_corpus
from .diagnostics import corpus_card
from .leaf import load_models, save_models, schema
from .observation_value import load_observation_value
from .policy_model import load_policy_model
from .scale_contract import PHASE2_REPORT_VERSION, PHASE3_PLAN_VERSION, PHASE3_REPORT_VERSION, TIMED_PLAN_VERSION
from .scale_data import ScaleActor, read_game, seeds
from .value_metrics import calibration_metrics


def support_counts(schedule):
    """Recover the T4.7 support keys from their binary value feature columns."""
    names = schema()["names"]
    phase_names = [name for name in names if name.startswith("phase_")]
    phases = [names.index(name) for name in phase_names]
    counts = Counter()
    for path, source in schedule:
        _, arrays = unpack(path, source)
        x = arrays["values"]
        chooser, owner = x[:, names.index("is_chooser")], x[:, names.index("is_turn_owner")]
        if not np.all(x[:, phases].sum(axis=1) == 1):
            raise ValueError("invalid phase flags")
        groups = x[:, phases].argmax(axis=1)*4 + chooser*2 + owner
        for code, count in zip(*np.unique(groups.astype(int), return_counts=True), strict=True):
            phase = phase_names[code // 4].removeprefix("phase_").upper()
            counts[f"{phase}/{code // 2 % 2}/{code % 2}"] += int(count)
    return counts


def probe_support(root, plan, support, value):
    actor = config(corpus_name(plan, plan["cycle"]))
    reader = partial(read_game, plan=actor, identity=ScaleActor(actor["teacher"]).describe())
    probes = defaultdict(list)
    limits = {"MAIN": 240, "MOVE_ROBBER": 100}
    for seed in seeds(plan, "eval"):
        for pos in reader(root, "eval", seed)["positions"]:
            row = pos["chooser"]
            phase = row["observation"]["phase"]
            if (row["value_mask"] and len(row["legal_mask"]) > 1
                    and phase in limits and len(probes[phase]) < limits[phase]):
                probes[phase].append(row)
        if all(len(probes[k]) == v for k, v in limits.items()):
            break
    start = seeds(plan, "probe").start
    tasks = [(root, seed, reader, start + i*3) for i, seed in enumerate(seeds(plan, "eval")[:20])]
    with ProcessPoolExecutor(6) as pool:
        probe = partial(_probe_game, variant="tempered-pure")
        if plan["version"] in p42.PLAN_VERSIONS:
            probe = partial(probe, hidden=p42.HIDDEN)
        results = list(pool.map(probe, tasks))
    leaves = [row for group, _ in results for row in group]
    finished = [row for row in leaves if row[2] is not None]
    if not finished:
        raise ValueError("no finished leaf continuations")
    return dict(setup_pips=mean(p for _, pair in results for p in pair), rankings=rankings(value, probes, support),
                leaf_support=Counter(k for k, *_ in leaves), leaf_caps=len(leaves)-len(finished),
                leaves=calibration_metrics(*zip(*(row[1:] for row in finished))),
                leaves_by_phase=by_phase([(k.split("/")[0], *rest) for k, *rest in finished]))


def corpus_name(plan, cycle):
    if plan["version"] in p42.PLAN_VERSIONS:
        return f"p42-cycle{cycle}"
    return f"phase3-cycle{cycle}" if plan["version"] in (PHASE3_PLAN_VERSION, TIMED_PLAN_VERSION) else f"cycle{cycle}"


def cycle_settings(plan, head):
    """Keep cycle 8's longer policy patience for subsequent fits."""
    if (head == "policy" and plan["version"] in (PHASE3_PLAN_VERSION, TIMED_PLAN_VERSION, *p42.PLAN_VERSIONS)
            and plan["cycle"] >= 8):
        return dict(SETTINGS[head], epochs=150, patience=15)
    return SETTINGS[head]


def fit_cycle(root, plan, history):
    version = PHASE3_REPORT_VERSION if plan["version"] in (PHASE3_PLAN_VERSION, TIMED_PLAN_VERSION) else PHASE2_REPORT_VERSION
    if plan["version"] in p42.PLAN_VERSIONS:
        version = p42.FIT_VERSION
    names = [corpus_name(plan, n) for n in plan["replay_cycles"]]
    prepare([names[-1]])
    corpora = [corpus_card(name) for name in names]
    if history and corpora[:-1] != history[-1]["fit"]["dataset"]["corpora"][1-len(names):]:
        raise ValueError("earlier training blocks changed")

    def schedule(split):
        selected = names if split == "train" else names[-1:]
        return [job[:2] for name in selected for job in jobs(name, split, read_corpus(name))]

    schedules = [schedule(split) for split in ("train", "val", "eval")]
    n = sum(c["splits"]["train"]["games"] for c in corpora)
    folder = root / "heads"
    fits = {head: fit_head(n, head, folder=folder, schedules=schedules, settings=cycle_settings(plan, head))
            for head in ("decay", "policy")}
    value, _ = load_observation_value(folder / "decay.json", schema=schema())
    policy, _ = load_policy_model(folder / "policy.json", "scorer")
    support = support_counts(schedules[0])
    train = Counter()
    for card in corpora:
        train.update(card["splits"]["train"])
    dataset = dict(teacher=ScaleActor(plan["teacher"]).describe(), corpora=corpora,
                   train=dict(train, support=support), val=corpora[-1]["splits"]["val"],
                   eval=corpora[-1]["splits"]["eval"])
    training = dict(version=version, cycle=plan["cycle"], games=n,
                    source_sha256=fits["policy"]["source_sha256"],
                    settings={head: f["settings"] for head, f in fits.items()})
    save_models(root, policy, value, training)
    _, restored, models = load_models(root / "manifest.json")
    offline = probe_support(root, plan, support, restored)
    offline.update(value=fits["decay"]["metrics"], policy=fits["policy"]["metrics"])
    return dict(version=version, dataset=dataset, offline=offline, models=models,
                curves=dict(value=fits["decay"]["curve"], policy=fits["policy"]["curve"]))
