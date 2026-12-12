"""Optional scoring refinements for the observation-only search bot."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass

from catan_engine.actions import Action
from catan_engine.board import Board
from catan_engine.resources import Resource
from catan_engine.rules import (
    CITY_COST,
    DEV_CARD_COST,
    ROAD_COST,
    SETTLEMENT_COST,
    can_build_road,
    maritime_trade_ratio,
)
from catan_engine.state import GameState


@dataclass(frozen=True)
class HeuristicOptions:
    discard: bool = False
    roads: bool = False
    # T3.2 chance nodes (dice/steal/draw outcome children, exact-expectation previews).
    # Opt-in until T3.3/T3.5 show a gain at a real search budget.
    chance: bool = False
    # T3.3 expansion and selection: progressive widening in merit order, first-play urgency
    # for unvisited moves, and MAIN priors from candidate scores. Opt-in (spec flag widen=1)
    # until T3.5 shows a gain at equal time; off is the expand-all-first search with
    # uniform MAIN priors.
    widen: bool = False


DEFAULT_HEURISTIC_OPTIONS = HeuristicOptions(discard=True, roads=True)


def _road_endpoints(board: Board, edges: Iterable[int]) -> set[int]:
    return {node for edge in edges for node in (board.edges[edge].node_a, board.edges[edge].node_b)}


def _open_site(board: Board, occupied: Mapping[int, int], node: int) -> bool:
    return node not in occupied and all(adjacent not in occupied for adjacent in board.get_adjacent_nodes(node))


def road_target_scorer(
    state: GameState, actor: int, site_value: Callable[[int], float]
) -> Callable[[Iterable[int]], float]:
    """Value new routes by the reduction in roads needed to reach open sites."""
    player = state.players[actor]
    if not player.settlements_remaining:
        return lambda edges: 0.0

    board = state.board
    occupied_nodes = state.occupied_nodes()
    occupied_edges = state.occupied_edges()
    own_nodes = _road_endpoints(board, player.roads) | player.settlements | player.cities
    discounts = (1.0, 0.55, 0.30)

    def distances(sources: set[int], limit: int) -> dict[int, int]:
        # Opposing buildings terminate a route. An existing own-road segment
        # on either side of one already contributes its own endpoints.
        frontier = {node for node in sources if occupied_nodes.get(node, actor) == actor}
        found = dict.fromkeys(frontier, 0)
        for distance in range(1, limit + 1):
            farther = set()
            for node in frontier:
                for edge in board.get_edges_for_node(node):
                    if edge in occupied_edges:
                        continue
                    other = board.get_opposite_node(edge, node)
                    if other not in found and occupied_nodes.get(other, actor) == actor:
                        farther.add(other)
            frontier = farther
            found.update(dict.fromkeys(frontier, distance))
        return found

    before = distances(own_nodes, min(2, player.roads_remaining))
    site_values: dict[int, float] = {}

    def score(edges: Iterable[int]) -> float:
        edges = tuple(edges)
        if not edges:
            return 0.0
        new_nodes = _road_endpoints(board, edges) - own_nodes
        after = distances(new_nodes, min(2, max(0, player.roads_remaining - len(edges))))
        gains = []
        for node, distance in after.items():
            previous = before.get(node)
            if previous is not None and previous <= distance:
                continue
            if node not in site_values:
                site_values[node] = site_value(node) if _open_site(board, occupied_nodes, node) else 0.0
            previous_discount = discounts[previous] if previous is not None else 0.0
            gains.append(site_values[node] * (discounts[distance] - previous_discount))
        strongest = max(gains, default=0.0)
        return strongest + 0.15 * (sum(gains) - strongest)

    return score


def _feasible_builds(state: GameState, actor: int) -> list[tuple[dict[Resource, int], float]]:
    player = state.players[actor]
    board = state.board
    occupied = state.occupied_nodes()
    connected_nodes = _road_endpoints(board, player.roads)
    road_options = set()
    if player.roads_remaining:
        road_options = {
            edge for node in connected_nodes | player.settlements | player.cities
            for edge in board.get_edges_for_node(node)
            if can_build_road(state, actor, edge)
        }
    plans = []
    if player.cities_remaining and player.settlements:
        plans.append((CITY_COST, 9.0))
    if player.settlements_remaining:
        if any(_open_site(board, occupied, node) for node in connected_nodes):
            plans.append((SETTLEMENT_COST, 8.0))
        elif any(_open_site(board, occupied, node) for node in _road_endpoints(board, road_options)):
            # Both builds are needed to add a production source in this position.
            cost = {resource: count + ROAD_COST.get(resource, 0) for resource, count in SETTLEMENT_COST.items()}
            plans.append((cost, 10.0))
    if road_options:
        plans.append((ROAD_COST, 2.5))
    if state.dev_card_deck:
        plans.append((DEV_CARD_COST, 4.0))
    return plans


def discard_scorer(
    state: GameState, actor: int, production: dict[Resource, float]
) -> Callable[[Action], float]:
    """Rank retained hands by feasible build plans and the cost of replacing cards."""
    player = state.players[actor]
    resources = tuple(Resource)
    ratios = tuple(maritime_trade_ratio(state, actor, resource) for resource in resources)
    bank_counts = state.bank_counts()
    bank = tuple(max(0, bank_counts[resource]) for resource in resources)
    # A blocked hex produces nothing for the current robber placement, but use
    # long-run production here because the robber is about to move.
    scarcity = tuple(1.0 + 3.0 / (3.0 + production[resource]) for resource in resources)
    costs = [
        (tuple(cost.get(resource, 0) for resource in resources), value)
        for cost, value in _feasible_builds(state, actor)
    ]

    def score(action: Action) -> float:
        discarded = action.payload["resources"]
        kept = tuple(player.resources[resource] - discarded.get(resource.name, 0) for resource in resources)
        plan_scores = []
        for cost, value in costs:
            deficits = tuple(max(0, need - count) for need, count in zip(cost, kept))
            swaps = sum(max(0, count - need) // ratio for count, need, ratio in zip(kept, cost, ratios))
            # A port can fill a gap, but spending cards to do so has a cost.
            buyable = sum(min(missing, supply) for missing, supply in zip(deficits, bank))
            gaps = sum(deficits) - 0.65 * min(buyable, swaps)
            plan_scores.append(value / (1.0 + gaps))
        primary = max(plan_scores, default=0.0)
        # Securing one build matters more than holding overlapping partial builds.
        # Each legal bundle leaves the same card count. Only future spending can
        # lower discard risk, so favor feasible builds over redundant copies.
        return primary + 0.15 * (sum(plan_scores) - primary) + 0.35 * sum(
            weight * min(count, 3) + 0.15 * max(0, count - 3)
            for count, weight in zip(kept, scarcity)
        )

    return score
