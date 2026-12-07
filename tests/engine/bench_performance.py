"""Run with PYTHONPATH=packages python tests/engine/bench_performance.py.

Point PYTHONPATH at the baseline's packages directory and use the same script
to measure both revisions. Times are median microseconds per operation.
"""

import argparse
import cProfile
from functools import partial
from statistics import median
from timeit import repeat

from catan_engine import rules
from catan_engine.actions import ActionType, Phase
from catan_engine.chance import RollOutcome
from catan_engine.dev_cards import DevCard
from catan_engine.resources import ALL_RESOURCES
from catan_engine.state import GameConfig, initialize_game


def fixtures():
    state = initialize_game(GameConfig(starting_player=0), seed=0)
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


def generate_and_apply(state, action_type, transition):
    actions = rules.get_legal_actions(state)
    action = next(action for action in actions if action.type == action_type)
    return transition(state, action)


def measure(operation, runs, iterations):
    samples = repeat(operation, repeat=runs, number=iterations)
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
    parser.add_argument("--iterations", type=int, default=250)
    args = parser.parse_args()
    print("fixture   operation             us/op    calls (nodes, edges, legal generation)")
    for name, state, action_type in fixtures():
        operations = {
            "generate": partial(rules.get_legal_actions, state),
            "generate + checked": partial(generate_and_apply, state, action_type, rules.apply_action),
        }
        if hasattr(rules, "apply_legal_action"):
            operations["generate + fast"] = partial(generate_and_apply, state, action_type, rules.apply_legal_action)
            search = state.clone_for_search()
            operations["generate + search"] = partial(
                generate_and_apply, search, action_type, partial(rules.apply_legal_action, record_history=False)
            )
        for label, operation in operations.items():
            time_us, calls = measure(operation, args.runs, args.iterations)
            print(f"{name:9} {label:20} {time_us:8.2f}    {calls}")


if __name__ == "__main__":
    main()
