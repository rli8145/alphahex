"""Stream whole games into compact encodings, then probe the frozen models."""

import hashlib
import random
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from statistics import mean

import torch

from catan_engine.observation import create_observation, determinize
from catan_engine.rules import apply_action, get_legal_actions
from catan_eval.runner import play_game

from .cycle_contract import CYCLE_VERSION, SEEDS, SELF_PLAY_VERSION
from .leaf import features, load_models, load_search, save_models, score
from .observation_features import FEATURE_NAMES
from .observation_value import ValueSamples
from .pilot_fit import fit_value
from .policy_metrics import scorer_rows, summarize
from .policy_model import fit_policy
from .policy_samples import policy_sample
from .schema import TRAINING_DATA_VERSION, canonical_action_id
from .self_play import Actor, encode, read_game
from .value_baseline import _VP_PRODUCTION, _fit_logistic
from .value_metrics import calibration_metrics, paired_loss_differences


def support_key(obs):
    seat = obs["player_id"]
    return f'{obs["phase"]}/{int(obs["chooser"] == seat)}/{int(obs["turn_owner"] == seat)}'


def split_data(root, split, *, block=None, reader=read_game):
    seeds = SEEDS[split] if block is None else block
    digest = hashlib.sha256()
    modes, support, phases = Counter(), Counter(), []
    inputs, outcomes, ids, samples = [], [], [], []
    capped = masked = visits = 0
    probes = defaultdict(list)
    for seed in seeds:
        game = reader(root, split, seed)
        header = game["header"]
        capped += header["truncated"]
        digest.update(encode(game["positions"]))
        for pos in game["positions"]:
            row = pos["chooser"]
            modes[pos["search"]] += 1
            visits += sum(row["visit_counts"].values())
            if (sample := policy_sample(row)) is not None:
                samples.append(sample)
            if not row["value_mask"]:
                masked += 2
                continue
            for obs in (row["observation"], pos["other"]):
                inputs.append(features(obs))
                outcomes.append(int(obs["player_id"] == header["winner"]))
                ids.append(header["game"]["game_id"])
                phases.append(obs["phase"])
                support[support_key(obs)] += 1
            phase = row["observation"]["phase"]
            if split == "eval" and len(row["legal_mask"]) > 1 and phase in ("MAIN", "MOVE_ROBBER"):
                if len(probes[phase]) < (240 if phase == "MAIN" else 100):
                    probes[phase].append(row)
    card = dict(first=min(seeds), last=max(seeds), games=len(seeds), capped=capped,
                masked=masked, value_rows=len(inputs), policy_rows=len(samples), visits=visits, modes=modes,
                support=support, rejected_rows=0, positions_sha256=digest.hexdigest())
    if block is None:
        print(split, card, flush=True)
    values = ValueSamples(torch.tensor(inputs), torch.tensor(outcomes, dtype=torch.float32), tuple(ids), None)
    return card, values, samples, phases, probes


def rankings(model, probes, support):
    report = {}
    for phase, target in (("MAIN", "ROLL"), ("MOVE_ROBBER", "STEAL")):
        changes, ranks = [], []
        for seed, row in enumerate(probes[phase]):
            obs = row["observation"]
            rng = random.Random(seed)
            state = determinize(obs, rng)
            legal = get_legal_actions(state)
            if sorted(set(map(canonical_action_id, legal))) != row["legal_mask"]:
                raise ValueError("sampled legal set differs")
            common = rng.getstate()
            before = score(model, obs)
            scores, targets = [], []
            for action in legal:
                rng.setstate(common)
                after = apply_action(state, action, rng)
                if after.winner is not None:
                    continue
                successor = create_observation(after, row["seat"])
                value = score(model, successor)
                if successor["phase"] == target:
                    if not support.get(support_key(successor)):
                        raise ValueError("unsupported successor")
                    targets.append(value)
                    changes.append(value - before)
                scores.append(value)
            if targets and len(scores) > len(targets):
                ranks.append(1 + sum(v > max(targets) for v in scores))
        if not ranks:
            raise ValueError(f"no competitive {target} successors")
        report[target] = dict(successors=len(changes), mean_delta=mean(changes), positive=mean(x > 0 for x in changes),
                              choices=len(ranks), mean_best_rank=mean(ranks), top=ranks.count(1))
    return report


def _probe_game(job, *, variant="cycle-pure", hidden=None):
    """Sample rollout endpoints and play independent continuations for outcome labels."""
    root, seed, reader, trial_start = job
    torch.set_num_threads(1)
    bot, _ = load_search(variant, root / "manifest.json")
    if hidden is not None:
        from catan_bots.search.hidden import variant as hidden_search

        bot = hidden_search(bot, hidden)
    evaluate = bot.leaf_value
    endpoints = []

    def capture(obs):
        value = evaluate(obs)
        endpoints.append((obs, value))
        return value

    bot.leaf_value = capture
    game = reader(root, "eval", seed)
    positions = game["positions"]
    pips = []
    for obs in (positions[8]["chooser"]["observation"], positions[8]["other"]):
        pips.append(round(20 * sum(x for name, x in zip(FEATURE_NAMES, features(obs))
                                   if name.startswith("own_production_"))))
    candidates = [p["chooser"]["observation"] for p in positions if p["search"] != "shortcut"]
    leaves = []
    for i, index in enumerate((0, len(candidates) // 2, 3 * len(candidates) // 4)):
        root_obs = candidates[index]
        rng = random.Random(seed * 3 + i)
        legal = get_legal_actions(determinize(root_obs, rng))
        endpoints.clear()
        bot.choose_action(root_obs, legal, rng)
        if not endpoints or not bot.last_decision_info()["iterations"]:
            continue
        obs, value = endpoints[-1]
        trial = trial_start + i
        result = play_game(["greedy", "greedy"], from_observation=obs, seed=trial, max_turns=300)
        if result.failure:
            raise ValueError(str(result.failure))
        outcome = None if result.truncated else int(result.winner == obs["player_id"])
        leaves.append((support_key(obs), value, outcome, str(seed)))
    return leaves, pips


def by_phase(rows):
    groups = defaultdict(list)
    for phase, p, y, game in rows:
        groups[phase].append((p, y, game))
    return {key: calibration_metrics(*zip(*group)) for key, group in groups.items()}


def fit(root, workers, *, plans=None):
    torch.set_num_threads(1)
    if plans:
        from .scale_data import ScaleActor, read_game as read_scale, seeds, window

        plan = plans[-1]
        teacher = ScaleActor(plan["teacher"]).describe()
        reader = partial(read_scale, plan=plan, identity=teacher)
        split = partial(window, root, plans, workers)
        test_seeds, probe_start = seeds(plan, "eval"), seeds(plan, "probe").start
    else:
        teacher, reader = Actor().describe(), read_game
        split = partial(split_data, root)
        test_seeds, probe_start = SEEDS["eval"], 63000
    dataset = dict(version=TRAINING_DATA_VERSION, self_play_version=SELF_PLAY_VERSION, teacher=teacher)
    dataset["train"], train, tp, _, _ = split("train")
    dataset["val"], val, vp, _, _ = split("val")
    value, vc = fit_value(train, val)
    policy, pc = fit_policy("scorer", tp, vp, epochs=60, patience=8)
    curves = {"value": vc, "policy": pc}
    save_models(root, policy, value, {"cycle_version": CYCLE_VERSION, "train": dataset["train"],
                                      "val": dataset["val"]})
    policy, value, models = load_models(root / "manifest.json")
    dataset["eval"], test, ep, phases, probes = split("eval")
    columns = [FEATURE_NAMES.index(name) for name in _VP_PRODUCTION]
    slopes, intercept = _fit_logistic(train.features[:, columns], train.outcomes)
    control = (test.features[:, columns].double() @ slopes + intercept).sigmoid().tolist()
    with torch.inference_mode():
        estimates = value(test.features).sigmoid().tolist()
    truth = test.outcomes.tolist(), test.game_ids
    support = dataset["train"]["support"]
    offline = dict(policy=summarize(scorer_rows(policy, ep), ep),
                   value=calibration_metrics(estimates, *truth), control=calibration_metrics(control, *truth),
                   difference=paired_loss_differences(estimates, control, *truth),
                   by_phase=by_phase(zip(phases, estimates, *truth, strict=True)),
                   rankings=rankings(value, probes, support))
    with ProcessPoolExecutor(workers) as pool:
        jobs = [(root, seed, reader, probe_start + 3 * i) for i, seed in enumerate(test_seeds)]
        results = list(pool.map(_probe_game, jobs))
    leaves = [leaf for group, _ in results for leaf in group]
    finished = [row for row in leaves if row[2] is not None]
    offline.update(setup_pips=mean(p for _, pair in results for p in pair),
                   leaf_support=Counter(k for k, *_ in leaves), leaf_caps=len(leaves) - len(finished),
                   leaves=calibration_metrics(*zip(*(row[1:] for row in finished))),
                   leaves_by_phase=by_phase([(k.split("/")[0], *rest) for k, *rest in finished]))
    return dict(version=CYCLE_VERSION, dataset=dataset, curves=curves, models=models, offline=offline)


def supported(fit):
    support = fit["dataset"]["train"]["support"]
    offline = fit["offline"]
    return (all(support.get(k, 0) > 0 for k in ("ROLL/0/0", "STEAL/1/1", *offline["leaf_support"]))
            and all(any(key.startswith(f"DISCARD/{seat}/") for key in support) for seat in (0, 1))
            and all(offline["rankings"][target]["choices"] > 0 for target in ("ROLL", "STEAL"))
            and offline["leaves"]["positions"] > 0 and offline["setup_pips"] > 0)
