"""Local T4.8 profiling. Only writes scratch data, never publishes a model."""

import argparse
import gzip
import hashlib
import multiprocessing as mp
import os
import platform
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
import torch

from catan_bots.mcts_bot import DEFAULT_WEIGHTS, MCTSBot
from catan_eval.agents import AGENT_REGISTRY_VERSION, DecisionTelemetry
from catan_eval.runner import play_game

from ._validation import load_json
from .compute_contract import PROFILE_SEEDS, PROFILE_VERSION, ComputeProfile
from .compute_inference import RemoteHead, serve
from .leaf import load_models, score
from .pilot_agents import _priors
from .recording import TrainingRecorder
from .self_play import FULL_RATE, Actor, _collect, _validate, atomic, encode

DEADLINE = 1.5
WARMUP = 64980
# Set once in each spawned process.
_hooks = {}
_barrier = None


def _initialize(barrier, index, clients, manifest):
    global _barrier, _hooks
    torch.set_num_threads(1)
    _barrier = barrier
    if clients:
        with index.get_lock():
            pipe = clients[index.value]
            index.value += 1
        policy, value = RemoteHead(pipe, "policy"), RemoteHead(pipe, "value")
    elif manifest:
        policy, value, _ = load_models(manifest)
    else:
        return
    _hooks = dict(root_policy=partial(_priors, policy), leaf_value=partial(score, value))


def _ready(_):
    # Force all processes to finish initialization before starting the timer.
    _barrier.wait(timeout=120)


def _bot(**options):
    return MCTSBot(weights=DEFAULT_WEIGHTS, use_value_network=False, **_hooks, **options)


class _NeuralActor(Actor):
    """Same randomized caps as Actor, with both cycle-pure callbacks."""

    def __init__(self, settings):
        self.settings = settings
        self.bots = {mode: _bot(iterations=n, rollout_depth=1, branch_limit=4)
                     for mode, n in (("cheap", 1), ("full", 12))}

    def describe(self):
        config = dict(self.settings, rate=FULL_RATE, caps=[1, 12], depth=1, branch_limit=4)
        return dict(name="compute", spec="ml:compute-pure-v1", config=config,
                    registry_version=AGENT_REGISTRY_VERSION, model_digest=hashlib.sha256(encode(config)).hexdigest())


def _recorder(seed):
    if seed not in PROFILE_SEEDS:
        raise ValueError("outside profiling block")
    return TrainingRecorder(game_id=f"profile-{seed}", seed=seed, board_suite="ml-compute")


def _game(job):
    root, seed, settings, turns = job
    recorder = _recorder(seed)
    actors = [_NeuralActor(settings) if _hooks else Actor() for _ in range(2)]
    game, result = _collect(recorder, actors, turns)
    _validate(game, _recorder(seed).game, actors[0].describe())
    atomic(root / f"{seed}.json.gz", gzip.compress(encode(game), compresslevel=2, mtime=0))
    return result.truncated, [d.latency_s for d in result.decisions]


def read_reference(root, seed):
    """Only validated, model-free profile games can seed a matched comparison."""
    expected = _recorder(seed).game
    game = load_json(gzip.decompress((root / f"{seed}.json.gz").read_bytes()))
    return _validate(game, expected, Actor().describe())


def _probes(game):
    """Sample actual searched positions across each game, including late MAIN."""
    groups = {}
    for pos in game["positions"]:
        if pos["search"] != "shortcut":
            obs = pos["chooser"]["observation"]
            groups.setdefault(obs["phase"], []).append(obs)
    for phase, n in (("SETUP_SETTLEMENT", 1), ("SETUP_ROAD", 1), ("MOVE_ROBBER", 2), ("MAIN", 8)):
        choices = groups.get(phase, [])
        for i in np.linspace(0, len(choices) - 1, min(n, len(choices)), dtype=int):
            yield choices[i]


def _move(job):
    seed, obs = job
    bot = _bot()
    result = play_game([bot, bot], from_observation=obs, seed=seed, max_actions=1, deadline_s=DEADLINE)
    if result.failure or len(result.decisions) != 1:
        raise ValueError(f"failed probe: {result.failure}")
    decision = result.decisions[0]
    # Read even on an overrun. The runner suppresses expired on_action info.
    info: DecisionTelemetry = bot.last_decision_info()
    return decision, info["iterations"], info.get("root_coverage"), info["determinize_fallback"]


def _latency(seconds):
    return dict(zip(("p95_ms", "p99_ms", "max_ms"),
                    (np.percentile(seconds, [95, 99, 100], method="higher") * 1000).tolist()))


def _timing(rows):
    decisions, iterations, coverage, failures = zip(*rows)
    trees = [c for c, n in zip(coverage, iterations) if n and c is not None]
    return dict(moves=len(rows), phases=Counter(d.phase.name for d in decisions),
                **_latency([d.latency_s for d in decisions]),
                overruns=sum(d.latency_s >= DEADLINE for d in decisions),
                substitutions=sum(d.deadline_fallback for d in decisions),
                late_wins=sum(d.late_proven_win for d in decisions),
                determinize_fallbacks=sum(failures), iterations=mean(iterations),
                trees=len(trees), root_coverage=mean(trees) if trees else None)


def _run(pool, servers, models, args, jobs, pooled=None):
    start = perf_counter()
    futures = [pool.submit(_game if args.workload == "games" else _move, job) for job in jobs]
    batches = serve(servers, futures, models, args.batch, args.gather_ms) if servers else {}
    results = [future.result() for future in futures]
    elapsed = perf_counter() - start
    if args.workload == "games":
        capped = sum(cap for cap, _ in results)
        latencies = [s for _, times in results for s in times]
        stats = dict(games=len(results), capped=capped, moves=len(latencies),
                     outcomes_h=(len(results) - capped) * 3600 / elapsed,
                     games_h=len(results) * 3600 / elapsed, **_latency(latencies))
    else:
        stats = _timing(results)
        if pooled is not None:
            pooled.extend(results)
    row = dict(seconds=elapsed, batches=batches, **stats)
    print(row, flush=True)
    return row


def _actors(args, report, start):
    ctx = mp.get_context("spawn")
    models, servers, clients = {}, [], []
    if args.manifest:
        policy, value, metadata = load_models(args.manifest)
        report["settings"]["models"] = metadata["manifest"]
        if args.batch:
            models = {"policy": policy.cuda(), "value": value.cuda()}
            servers, clients = zip(*(ctx.Pipe() for _ in range(args.workers)))
    init = (ctx.Barrier(args.workers), ctx.Value("i", 0), clients, args.manifest)
    with ProcessPoolExecutor(args.workers, mp_context=ctx, initializer=_initialize, initargs=init) as pool:
        list(pool.map(_ready, range(args.workers)))
        report["startup_s"] = perf_counter() - start
        run = partial(_run, pool, servers, models, args)
        settings = report["settings"]
        if args.workload == "games":
            warm = [(args.output, WARMUP + i, settings, 1) for i in range(args.workers)]
        else:
            warm = [(WARMUP + i, next(_probes(read_reference(args.reference, WARMUP + i))))
                    for i in range(args.workers)]
        report["warmup"] = run(warm)
        pooled = []
        for i in range(args.repeats):
            first = args.first + i * args.games
            seeds = range(first, first + args.games)
            if args.workload == "games":
                jobs = [(args.output, seed, settings, 300) for seed in seeds]
            else:
                jobs = [(seed, obs) for seed in seeds for obs in _probes(read_reference(args.reference, seed))]
            report["repeats"].append(run(jobs, pooled))
            if pooled:
                # Retain the measured tail over all decisions, never average percentiles.
                report["repeats"][-1]["pooled_through_repeat"] = _timing(pooled)


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workload", choices=["games", "moves", "fit"])
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--reference", type=Path, help="directory of model-free profile games")
    parser.add_argument("--manifest", type=Path, help="cycle manifest for both neural hooks")
    parser.add_argument("--first", type=int, default=64000)
    parser.add_argument("--games", type=int, default=12, help="boards per repeat (fixed corpus for fit)")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--batch", type=int, default=0, help="max CUDA requests per head, 0 for CPU")
    parser.add_argument("--gather-ms", type=float, default=0, help="optional CUDA coalescing delay")
    args = parser.parse_args(argv)
    count = args.games * (1 if args.workload == "fit" else args.repeats)
    if (min(args.games, args.repeats) < 1 or args.first not in PROFILE_SEEDS
            or args.first + count > WARMUP or not 1 <= args.workers <= 12):
        parser.error("invalid counts or seeds outside 64000..64979")
    if args.workload != "games" and not args.reference:
        parser.error("moves and fit require --reference")
    if not 0 <= args.batch <= args.workers or (args.batch and not args.manifest):
        parser.error("CUDA inference needs a manifest and batch <= workers")
    if not 0 <= args.gather_ms <= 5 or (args.gather_ms and args.batch < 2):
        parser.error("coalescing needs a CUDA batch of at least two and a delay of 0..5 ms")
    if args.workload == "fit" and args.manifest:
        parser.error("fit starts from scratch")
    return args


def main():
    args = parse()
    args.output.mkdir(parents=True, exist_ok=False)
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"
    torch.set_num_threads(1)
    settings = {k: v for k, v in vars(args).items() if k not in ("workload", "manifest", "output", "reference")}
    env = dict(python=platform.python_version(), torch=torch.__version__, cpus=os.cpu_count(),
               gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None)
    report = ComputeProfile(version=PROFILE_VERSION, workload=args.workload, settings=settings,
                            environment=env, startup_s=0., warmup={}, repeats=[])
    start = perf_counter()
    if args.workload == "fit":
        from .compute_fit import profile_fit

        profile_fit((read_reference(args.reference, seed) for seed in range(args.first, args.first + args.games)),
                    report, start)
    else:
        _actors(args, report, start)
    atomic(args.output / "profile.json", encode(report))


if __name__ == "__main__":
    main()
