"""Measure warm MAIN throughput on a common panel of dev self-play decisions."""

from __future__ import annotations

import argparse
import math
import random
from contextlib import closing
from statistics import median
from time import perf_counter

from catan_bots import mcts_bot as m
from catan_engine.actions import Phase
from catan_engine.observation import create_observation
from catan_engine.rules import get_legal_actions
from catan_eval.agents import create_agent
from catan_eval.arena import SUITES
from catan_eval.runner import play_game


def positions(count):
    panel = []
    for seed in SUITES["dev"]:
        turns = [8, 24]

        def record(state, action, info):
            if not turns or state.phase != Phase.MAIN or state.turn_number < turns[0]:
                return
            legal = get_legal_actions(state)
            if len(legal) < 2 or m._immediate_winning_actions(state, legal, random.Random(seed), first_only=True):
                return
            turns.pop(0)
            panel.append((seed, create_observation(state, state.current_player), legal))

        game = play_game(("greedy", "greedy"), seed=seed, max_turns=40, on_action=record)
        if game.failure:
            raise RuntimeError(game.failure)
        if len(panel) >= count:
            return panel[:count]
    raise ValueError("insufficient dev positions")


def p95(values):
    return sorted(values)[math.ceil(.95 * len(values)) - 1]


def measure(agent, workers, panel, seconds):
    # Include the ready handshake and one fixed-work call outside the timed panel.
    _, obs, legal = panel[0]
    start = perf_counter()
    agent.warm()
    agent.choose_action(obs, legal, random.Random(0))
    warmup = perf_counter() - start
    if agent.last_decision_info()["workers_returned"] != workers:
        raise RuntimeError("incomplete pool warm-up")
    iterations, elapsed, returned = [], [], []
    for seed, obs, legal in panel:
        rng = random.Random(f"parallel:{seed}:{obs['turn_number']}")
        start = perf_counter()
        action = agent.choose_action(obs, legal, rng, deadline=start + seconds)
        elapsed.append(perf_counter() - start)
        info = agent.last_decision_info()
        if action not in legal or info["phase"] != "MAIN" or info["determinize_fallback"] or info["proven_win"]:
            raise RuntimeError("invalid benchmark position")
        iterations.append(info["iterations"])
        returned.append(info["workers_returned"])
    print(f"{workers:2} {median(iterations):8.1f} {p95(iterations):8} {median(elapsed):8.4f} "
          f"{p95(elapsed):8.4f} {sum(returned):3}/{workers * len(panel)} "
          f"{sum(t > seconds for t in elapsed):4} {warmup:8.2f}", flush=True)


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--deadline", type=float, default=5.)
    parser.add_argument("--workers", default="1,2,4,6,8,12")
    parser.add_argument("--positions", type=int, default=8)
    args = parser.parse_args()
    if args.positions < 1 or not math.isfinite(args.deadline) or args.deadline <= 0:
        parser.error("positions and deadline must be positive")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    panel = positions(args.positions)
    print("Seed, turn, legal actions:", [(s, o["turn_number"], len(a)) for s, o, a in panel])
    print(" K med_iter p95_iter    med_s    p95_s replies late warmup_s", flush=True)
    for count in args.workers.split(","):
        spec = f"tempered-blend:ckpt={args.ckpt},hidden=ismcts-v1,workers={count}"
        with closing(create_agent(spec, allow_local_checkpoints=True)) as agent:
            measure(agent, agent.config["workers"], panel, args.deadline)


if __name__ == "__main__":
    main()
