"""Run with PYTHONPATH=packages python tests/engine/bench_performance.py.

Point PYTHONPATH at the baseline's packages directory and use the same script
to measure both revisions. Times are median microseconds per operation.
"""

import argparse
import cProfile
from functools import partial
from itertools import islice
from random import Random
from statistics import median
from time import process_time
from timeit import Timer, default_timer, repeat

from catan_bots.mcts_bot import DEFAULT_WEIGHTS, MCTSBot
from catan_engine import rules
from catan_engine.actions import ActionType, Phase
from catan_engine.chance import RollOutcome, SeededChance
from catan_engine.dev_cards import DevCard
from catan_engine.resources import ALL_RESOURCES
from catan_engine.scoring import update_awards
from catan_engine.state import GameConfig, initialize_game


def fixtures(seed=0):
    state = initialize_game(GameConfig(starting_player=0), seed=seed)
    for _ in range(4):
        state = rules.apply_action(state, rules.get_legal_actions(state)[0])
    yield "setup", state, ActionType.PLACE_SETTLEMENT

    while state.phase != Phase.ROLL:
        state = rules.apply_action(state, rules.get_legal_actions(state)[-1])

    main = rules.apply_action(state, rules.get_legal_actions(state)[0], outcome=RollOutcome(8))
    player = main.current_player_state()
    for resource in ALL_RESOURCES:
        player.resources[resource] = 4
    for card in (DevCard.KNIGHT, DevCard.ROAD_BUILDING, DevCard.YEAR_OF_PLENTY, DevCard.MONOPOLY):
        player.dev_cards[card] = 1
        main.dev_card_deck.remove(card)
    yield "MAIN", main, ActionType.BUILD_ROAD

    roll = rules.get_legal_actions(state)[0]
    robber = rules.apply_action(state, roll, outcome=RollOutcome(7))
    yield "robber", robber, ActionType.MOVE_ROBBER

    for resource in ALL_RESOURCES:
        state.current_player_state().resources[resource] = 4
    discard = rules.apply_action(state, roll, outcome=RollOutcome(7))
    yield "discard", discard, ActionType.DISCARD


def fixed_simulation_bot():
    return MCTSBot(iterations=2, rollout_depth=2, branch_limit=4, weights=DEFAULT_WEIGHTS, use_value_network=False)


def fixed_seed_game(seed, *, target_vp=6, on_action=None):
    state = initialize_game(GameConfig(target_vp=target_vp), seed=seed)
    chance = SeededChance(seed)
    bots = [fixed_simulation_bot(), fixed_simulation_bot()]
    rngs = [Random(seed * 2 + seat) for seat in range(2)]
    for ply in range(1, 1001):
        seat = state.current_player
        legal = rules.get_legal_actions(state)
        action = bots[seat].choose_action({"player_id": seat, "_state": state}, legal, rngs[seat])
        if on_action:
            on_action(action)
        state = rules.apply_action(state, action, chance=chance)
        if state.phase == Phase.GAME_OVER:
            return state.winner, ply, state.turn_number
    raise RuntimeError(f"benchmark game {seed} hit the ply cap")


def discard_prefix(seed, size=8):
    state = initialize_game(GameConfig(starting_player=0), seed=seed)
    state.phase = Phase.ROLL
    state.current_player_state().resources.update(dict.fromkeys(ALL_RESOURCES, 19))
    roll, = rules.get_legal_actions(state)
    state = rules.apply_action(state, roll, outcome=RollOutcome(7))
    generate = getattr(rules, "iter_discard_actions", rules.get_legal_actions)
    return lambda: list(islice(generate(state), size))


def generate_and_apply(state, action_type, transition):
    actions = rules.get_legal_actions(state)
    action = next(action for action in actions if action.type == action_type)
    return transition(state, action)


def measure(operation, runs, iterations, timer=default_timer):
    benchmark = Timer(operation, timer=timer)
    if timer is process_time:
        # Windows reports CPU time in ticks even when the clock advertises
        # finer resolution. Keep fast operations above several ticks per sample.
        while benchmark.timeit(number=iterations) < 0.125:
            iterations *= 2
    samples = benchmark.repeat(repeat=runs, number=iterations)
    with cProfile.Profile() as profile:
        operation()
    calls = {"occupied_nodes": 0, "occupied_edges": 0, "get_legal_actions": 0}
    for entry in profile.getstats():
        name = getattr(entry.code, "co_name", None)
        if name in calls:
            calls[name] += entry.callcount
    return median(samples) * 1e6 / iterations, tuple(calls.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=9)
    parser.add_argument("--iterations", type=int, default=250, help="minimum iterations per sample")
    parser.add_argument("--game-runs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cpu-time", action="store_true", help="use process CPU time for repeated timings")
    args = parser.parse_args()
    if args.runs < 1 or args.iterations < 1 or args.game_runs < 0:
        parser.error("runs and iterations must be positive, and game runs must be nonnegative")
    timer = process_time if args.cpu_time else default_timer
    clock = "CPU" if args.cpu_time else "wall"
    print(f"{clock} timing | fixture   operation             us/op    calls (nodes, edges, legal generation)")
    for name, state, action_type in fixtures(args.seed):
        action = next(action for action in rules.get_legal_actions(state) if action.type == action_type)
        if name == "MAIN":
            update_awards(state)
        operations = {
            "generate": partial(rules.get_legal_actions, state),
            "generate + checked": partial(generate_and_apply, state, action_type, rules.apply_action),
            "apply checked": partial(rules.apply_action, state, action),
            "clone": state.clone,
        }
        if hasattr(rules, "apply_legal_action"):
            operations["generate + fast"] = partial(generate_and_apply, state, action_type, rules.apply_legal_action)
            search = state.clone_for_search()
            operations["generate + search"] = partial(
                generate_and_apply, search, action_type, partial(rules.apply_legal_action, record_history=False)
            )
            operations["clone for search"] = search.clone_for_search
            operations["apply search"] = partial(rules.apply_legal_action, search, action, record_history=False)
            if name == "MAIN":
                operations["refresh awards"] = partial(update_awards, search)
                if hasattr(rules, "SearchSuccessorCache"):
                    cache = rules.SearchSuccessorCache()
                    cache.apply(search, action)
                    operations["reuse successor"] = partial(cache.apply, search, action)
        for label, operation in operations.items():
            time_us, calls = measure(operation, args.runs, args.iterations, timer)
            print(f"{name:9} {label:20} {time_us:8.2f}    {calls}")
    prefix = discard_prefix(args.seed)
    prefix_ms = median(repeat(prefix, repeat=args.runs, number=1)) * 1e3
    print(f"95-card discard, first 8 legal bundles (seed {args.seed}): {prefix_ms:.3f} ms")
    if args.game_runs:
        run_game = partial(fixed_seed_game, args.seed)
        elapsed = median(Timer(run_game, timer=timer).repeat(repeat=args.game_runs, number=1))
        winner, plies, turns = run_game()
        print(f"fixed-simulation game (seed {args.seed}): {elapsed:.3f} {clock} s, winner {winner}, {plies} plies, {turns} turns")


if __name__ == "__main__":
    main()
