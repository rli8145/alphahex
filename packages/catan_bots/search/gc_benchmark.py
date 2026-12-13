"""Per-decision garbage-collection benchmark for timed MCTS (T2.9b report).

``run`` decides arena positions once each with the registered ``mcts`` agent and records,
per decision, the iterations, latency, overrun and every collection that ran inside it
(generation, duration, objects freed). A second pass repeats the first ``--cycle-sample``
positions with the collector off, releases the tree and counts what ``gc.collect()`` finds:
the cyclic objects the decision left behind. ``compare`` summarizes one or more outputs.

Positions are every seat-``a`` decision with a real choice (outside ROLL, STEAL and
DISCARD) in a run's replays, sampled at a fixed stride. Run two code versions on the same
replays in two concurrent processes so both see the same load; the script is standalone,
so an older checkout can run it from here::

    PYTHONPATH=<checkout>/packages python packages/catan_bots/search/gc_benchmark.py \\
        run OUT.jsonl --deadline-s 0.1 --positions 400 --cycle-sample 100 \\
        --replays data/eval/<run>/replays
    python packages/catan_bots/search/gc_benchmark.py compare BEFORE.jsonl AFTER.jsonl

The analysis only; nothing here changes how the bot plays.
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import statistics
import sys
import time
from pathlib import Path


def _positions(replay_dir: Path, count: int) -> list:
    from catan_engine.replay import decode_replay, reconstruct
    from catan_engine.rules import get_legal_actions

    positions = []
    for path in sorted(replay_dir.glob("*.json")):
        replay = decode_replay(json.loads(path.read_text()))
        a_seat = int(path.stem.split("-a")[1])
        for state in reconstruct(replay):
            if state.phase.name == "GAME_OVER" or state.current_player != a_seat:
                continue
            if state.phase.name not in ("ROLL", "STEAL", "DISCARD") and len(get_legal_actions(state)) > 1:
                positions.append(state)
    stride = max(1, len(positions) // count)
    return positions[::stride][:count]


def run(out: Path, deadline_s: float, count: int, replay_dir: Path, cycle_sample: int, spec: str = "mcts") -> list[dict]:
    from catan_engine.observation import create_observation
    from catan_engine.rules import get_legal_actions
    from catan_eval.agents import create_agent

    positions = _positions(replay_dir, count)
    events: list[tuple[int, float, int]] = []
    active = {"on": False, "t": 0.0}

    def callback(phase: str, info: dict) -> None:
        if not active["on"]:
            return
        if phase == "start":
            active["t"] = time.perf_counter()
        else:
            events.append((info["generation"], time.perf_counter() - active["t"], info["collected"]))

    agent = create_agent(spec)
    rows: list[dict] = []
    gc.callbacks.append(callback)
    try:
        for index, state in enumerate(positions):
            observation, legal = create_observation(state, state.current_player), get_legal_actions(state)
            events.clear()
            active["on"] = True
            started = time.perf_counter()
            agent.choose_action(observation, legal, random.Random(index), deadline=started + deadline_s)
            elapsed = time.perf_counter() - started
            active["on"] = False
            info = agent.last_decision_info() or {}
            rows.append({
                "pass": "timed", "index": index, "phase": state.phase.name, "iterations": info.get("iterations"),
                "elapsed_s": elapsed, "overrun": elapsed >= deadline_s,
                "collections": [sum(1 for g, _, _ in events if g == k) for k in (0, 1, 2)],
                "full_ms": [d * 1e3 for g, d, _ in events if g == 2],
                "freed": sum(c for _, _, c in events),
            })
    finally:
        gc.callbacks.remove(callback)
    bot = agent._search_bot
    for index, state in enumerate(positions[:cycle_sample]):
        observation, legal = create_observation(state, state.current_player), get_legal_actions(state)
        enabled = gc.isenabled()
        # Drop the previous decision's tree first, so this sample counts only its own cycles.
        bot.last_search_root = bot.last_root_evaluations = None
        gc.collect()
        gc.disable()
        try:
            agent.choose_action(observation, legal, random.Random(index), deadline=time.perf_counter() + deadline_s)
            bot.last_search_root = bot.last_root_evaluations = None
            cyclic = gc.collect()
        finally:
            if enabled:
                gc.enable()
        rows.append({"pass": "cycles", "index": index, "phase": state.phase.name, "cyclic": cyclic})
    out.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return rows


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    index = (len(ordered) - 1) * fraction
    lo = int(index)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (index - lo)


def summarize(rows: list[dict]) -> dict:
    timed = [row for row in rows if row["pass"] == "timed"]
    cycles = [row["cyclic"] for row in rows if row["pass"] == "cycles"]
    elapsed = [row["elapsed_s"] * 1e3 for row in timed]
    full = [ms for row in timed for ms in row["full_ms"]]
    mean = statistics.fmean
    return {
        "positions": len(timed),
        "mean_iterations": mean(row["iterations"] or 0 for row in timed) if timed else None,
        "p95_ms": _percentile(elapsed, 0.95) if elapsed else None,
        "max_ms": max(elapsed, default=None),
        "overruns": sum(row["overrun"] for row in timed),
        "collections_per_decision": [mean(row["collections"][k] for row in timed) for k in range(3)] if timed else None,
        "decisions_with_full_collection": sum(1 for row in timed if row["collections"][2]),
        "full_collection_median_ms": statistics.median(full) if full else None,
        "full_collection_max_ms": max(full, default=None),
        "freed_per_decision": mean(row["freed"] for row in timed) if timed else None,
        "cycle_sample": len(cycles),
        "cyclic_left_mean": mean(cycles) if cycles else None,
        "cyclic_left_max": max(cycles, default=None),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    run_parser = commands.add_parser("run")
    run_parser.add_argument("out", type=Path)
    run_parser.add_argument("--deadline-s", type=float, required=True)
    run_parser.add_argument("--positions", type=int, required=True)
    run_parser.add_argument("--replays", type=Path, required=True)
    run_parser.add_argument("--cycle-sample", type=int, default=0)
    run_parser.add_argument("--spec", default="mcts")
    compare_parser = commands.add_parser("compare")
    compare_parser.add_argument("outputs", type=Path, nargs="+")
    args = parser.parse_args(argv)
    if args.command == "run":
        rows = run(args.out, args.deadline_s, args.positions, args.replays, args.cycle_sample, args.spec)
        print(json.dumps(summarize(rows)))
    else:
        for path in args.outputs:
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            print(path, json.dumps(summarize(rows)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
