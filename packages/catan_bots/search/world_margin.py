"""P4.1 training-only latency stress test. Never inject collections in games."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import multiprocessing
import os
import random
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from catan_bots import mcts_bot as m
from catan_eval.agents import create_agent
from catan_ml.gc_trace import DecisionCollections

from . import world_probe as probe

VERSION = 1
WORKERS = 6
MARGINS = {5: 500, 10: 750, 15: 1000}
POSITIONS = 12


def initialize(barrier, path, samples):
    global ready, manifest, panel
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    ready, manifest, panel = barrier, path, samples


def measure(agent, position, seconds, stress):
    obs = position["obs"]
    legal = probe.legal_for(obs)
    rng = random.Random(f"p41:stress:{position['seed']}")
    original = m._check_deadline
    lead_ms = None

    def inject():
        nonlocal lead_ms
        remaining = m._SEARCH_DEADLINE.get() - perf_counter()
        if lead_ms is None and remaining <= .010:
            lead_ms = 1000 * remaining
            gc.collect(2)
        original()

    hook = patch.object(m, "_check_deadline", inject) if stress else nullcontext()
    # Start all six decisions together, including for the late full-GC test.
    ready.wait(timeout=120)
    with hook, DecisionCollections() as trace:
        start = perf_counter()
        action = agent.choose_action(obs, legal, rng, deadline=start + seconds)
        end = perf_counter()
        trace.window(start, end)
    info = agent.last_decision_info()
    if (action not in legal or not info["iterations"] or not info["stopped_by_deadline"]
            or info["determinize_fallback"] or info["proven_win"]):
        raise ValueError("missing timed search")
    row = trace.rows[0]
    longest = max((d for g, _, d in row["events"] if g == 2), default=0)
    if stress and (lead_ms is None or not longest):
        raise ValueError("missing injected full collection")
    return dict(seed=position["seed"], seconds=seconds, margin_ms=MARGINS[seconds],
                agent=agent.config.get("hidden", "cycle6"), stress=stress, iterations=info["iterations"],
                headroom_ms=1000 * (seconds - (end - start)), full_ms=1000 * longest,
                lead_ms=lead_ms, gc=row, latency_s=end - start)


def schedule(worker):
    for seconds in MARGINS:
        for stress in (False, True):
            for index in range(worker, POSITIONS, WORKERS):
                for flip in (0, 1):
                    yield seconds, stress, index, (worker + flip) % 2


def run(worker):
    rows = []
    active = None
    for seconds, stress, index, side in schedule(worker):
        if seconds != active:
            active = seconds
            spec = f"tempered-blend:ckpt={manifest.as_posix()},margin_ms={MARGINS[seconds]}"
            agents = [create_agent(spec + suffix, allow_local_checkpoints=True)
                      for suffix in ("", ",hidden=ismcts-v1")]
        rows.append(measure(agents[side], panel[index], seconds, stress))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("t49", type=Path)
    args = parser.parse_args()
    directory = Path(f"data/training/p41-v{probe.VERSION}")
    raw = (directory / "panel.json").read_bytes()
    path = args.t49 / "phase2/cycle6/manifest.json"
    if hashlib.sha256(raw).hexdigest() != probe.PANEL or hashlib.sha256(path.read_bytes()).hexdigest() != probe.PIN:
        raise ValueError("wrong checkpoint or training panel")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    context = multiprocessing.get_context("spawn")
    init = (context.Barrier(WORKERS), path, json.loads(raw)["positions"][:POSITIONS])
    with ProcessPoolExecutor(WORKERS, mp_context=context, initializer=initialize, initargs=init) as executor:
        rows = [row for batch in executor.map(run, range(WORKERS)) for row in batch]
    doc = dict(version=VERSION, panel=probe.PANEL, manifest=probe.PIN, workers=WORKERS, rows=rows)
    probe.store(directory / f"margin-v{VERSION}.json", doc)
    for seconds in MARGINS:
        for stress in (False, True):
            for side in ("cycle6", "ismcts-v1"):
                sample = [r for r in rows if (r["seconds"], r["stress"], r["agent"]) == (seconds, stress, side)]
                print(seconds, stress, side, len(sample), max(r["full_ms"] for r in sample),
                      min(r["headroom_ms"] for r in sample))
    if min(r["headroom_ms"] for r in rows) < 100:
        raise SystemExit("insufficient headroom")


if __name__ == "__main__":
    main()
