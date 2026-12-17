"""Fair randomized-cap self-play for the scale series, using T4.7 envelopes."""

import gzip
import hashlib
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import torch

from catan_bots.mcts_bot import DEFAULT_WEIGHTS
from catan_eval.agents import AGENT_REGISTRY_VERSION, CYCLE_AGENTS, TEMPERED_AGENTS, create_agent, parse_spec
from catan_eval.arena import ML_SCALE_SEEDS

from ._validation import load_json
from .leaf import digest, load_search
from .p42_contract import ACTOR_VERSION, HIDDEN, TRAINING
from .recording import TrainingRecorder
from .scale_contract import PLAN_VERSION, Teacher
from .self_play import FULL_RATE, Actor, _collect, _validate, atomic, encode


def seeds(plan, split):
    first, count = plan["blocks"][split]
    return range(first, first + count)


def directory(root, cycle):
    return root / f"cycle{cycle}"


class ScaleActor(Actor):
    """Only change the full and cheap search constructors, keeping real visit labels."""

    def __init__(self, teacher: Teacher):
        self.teacher = teacher
        self.bots = {}
        parsed = parse_spec(teacher["spec"])
        self.hidden = parsed.options.get("hidden")
        depth, breadth = teacher["depth"], teacher["breadth"]
        if teacher["spec"] == "heuristic" and teacher["manifest_sha256"] is None:
            for mode in ("full", "cheap"):
                d = teacher.get("cheap_depth", depth) if mode == "cheap" else depth
                b = teacher.get("cheap_breadth", breadth) if mode == "cheap" else breadth
                spec = f"heuristic:it={teacher[mode]},d={d},b={b}"
                self.bots[mode] = create_agent(spec, weights=DEFAULT_WEIGHTS)
            self.source = {mode: bot.describe() for mode, bot in self.bots.items()}
        else:
            expected = {"ckpt"}
            if parsed.name == "tempered-blend" and self.hidden == HIDDEN:
                expected.add("hidden")
            if parsed.name not in CYCLE_AGENTS + TEMPERED_AGENTS or set(parsed.options) != expected:
                raise ValueError("only a promoted cycle agent may teach")
            path = Path(parsed.options["ckpt"])
            if digest(path) != teacher["manifest_sha256"]:
                raise ValueError("teacher manifest changed")
            self.source = create_agent(teacher["spec"], allow_local_checkpoints=True).describe()
            for mode in ("full", "cheap"):
                bot, settings = load_search(parsed.name, path)
                if self.hidden:
                    from catan_bots.search.hidden import variant

                    bot = variant(bot, self.hidden)
                    settings["hidden"] = self.hidden
                if any(self.source["config"][k] != v for k, v in settings.items()):
                    raise ValueError("teacher checkpoint changed")
                bot.iterations = teacher[mode]
                bot.rollout_depth = teacher.get("cheap_depth", depth) if mode == "cheap" else depth
                bot.branch_limit = teacher.get("cheap_breadth", breadth) if mode == "cheap" else breadth
                self.bots[mode] = bot

    def describe(self):
        version = ACTOR_VERSION if self.hidden else PLAN_VERSION
        spec = f"ml:scale-v{version}" + (f",hidden={self.hidden}" if self.hidden else "")
        config = dict(version=version, rate=FULL_RATE, teacher=self.teacher, source=self.source)
        return dict(name="scale", spec=spec, config=config, registry_version=AGENT_REGISTRY_VERSION,
                    model_digest=hashlib.sha256(encode(config)).hexdigest())


def recorder(plan, split, seed):
    allocation = TRAINING if str(plan["cycle"]).startswith("p42-cycle") else ML_SCALE_SEEDS
    if split not in ("train", "val", "eval") or seed not in allocation or seed not in seeds(plan, split):
        raise ValueError("outside scale split")
    prefix = f"scale-{plan['cycle']}"
    return TrainingRecorder(game_id=f"{prefix}-{seed}", seed=seed, board_suite=f"{prefix}-{split}")


def read_game(root, split, seed, *, plan, identity):
    expected = recorder(plan, split, seed).game
    data = gzip.decompress((root / "games" / f"{seed}.json.gz").read_bytes())
    return _validate(load_json(data), expected, identity)


def _generate(job):
    root, plan, split, seed = job
    torch.set_num_threads(1)
    path = root / "games" / f"{seed}.json.gz"
    actor = ScaleActor(plan["teacher"])
    if path.exists():
        read_game(root, split, seed, plan=plan, identity=actor.describe())
    else:
        rows = recorder(plan, split, seed)
        game, _ = _collect(rows, [actor, ScaleActor(plan["teacher"])], 300)
        _validate(game, rows.game, actor.describe())
        atomic(path, gzip.compress(encode(game), compresslevel=2, mtime=0))
    return seed


def generate(root, plan):
    jobs = [(root, plan, split, seed) for split in ("train", "val", "eval") for seed in seeds(plan, split)]
    with ProcessPoolExecutor(plan["gen_workers"]) as pool:
        for i, seed in enumerate(pool.map(_generate, jobs), 1):
            if i % 8 == 0 or i == len(jobs):
                print(f"self-play {i}/{len(jobs)} through {seed}", flush=True)


def _chunk(job):
    from .cycle_fit import split_data

    root, plan, split, block, identity = job
    torch.set_num_threads(1)
    reader = partial(read_game, plan=plan, identity=identity)
    card, values, policy, phases, probes = split_data(root, split, block=block, reader=reader)
    # Avoid one shared-memory handle per tensor per chunk on Windows.
    return card, values.features.numpy(), values.outcomes.numpy(), values.game_ids, policy, phases, probes


def window(root, plans, workers, split):
    """Combine deterministic eight-game chunks in cycle and seed order, never replay validation."""
    from .observation_value import ValueSamples

    selected = plans if split == "train" else plans[-1:]
    jobs, sources = [], []
    for plan in selected:
        block = seeds(plan, split)
        identity = ScaleActor(plan["teacher"]).describe()
        sources.append(dict(cycle=plan["cycle"], first=block.start, last=block[-1], teacher=identity,
                            chunk_sha256=[]))
        source = directory(root.parent, plan["cycle"])
        for offset in range(0, len(block), 8):
            jobs.append((source, plan, split, block[offset:offset + 8], identity))
    counts, modes, support = Counter(), Counter(), Counter()
    xs, ys, ids, policies, phases = [], [], [], [], []
    probes = defaultdict(list)
    with ProcessPoolExecutor(workers) as pool:
        for job, result in zip(jobs, pool.map(_chunk, jobs), strict=True):
            card, x, y, game_ids, samples, labels, diagnostics = result
            source = next(s for s in sources if s["cycle"] == job[1]["cycle"])
            source["chunk_sha256"].append(card["positions_sha256"])
            for key in ("games", "capped", "masked", "value_rows", "policy_rows", "visits", "rejected_rows"):
                counts[key] += card[key]
            modes.update(card["modes"])
            support.update(card["support"])
            if len(y):
                xs.append(torch.from_numpy(x))
                ys.append(torch.from_numpy(y))
            ids.extend(game_ids)
            policies.extend(samples)
            phases.extend(labels)
            for phase, rows in diagnostics.items():
                limit = 240 if phase == "MAIN" else 100
                probes[phase].extend(rows[:limit - len(probes[phase])])
    # The prior fit pins the exact training positions being replayed.
    for source in sources[:-1]:
        old = directory(root.parent, source["cycle"])
        previous = load_json((old / "fit.json").read_bytes())
        if source != previous["dataset"]["train"]["sources"][-1]:
            raise ValueError("replay source changed since original fit")
    print(split, counts, flush=True)
    card = dict(counts, modes=modes, support=support, sources=sources)
    values = ValueSamples(torch.cat(xs), torch.cat(ys), tuple(ids), None)
    return card, values, policies, phases, probes
