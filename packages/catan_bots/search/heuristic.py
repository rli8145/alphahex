"""Optional scoring refinements for the observation-only search bot."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

from catan_engine.actions import Action
from catan_engine.resources import HEX_TO_RESOURCE, Resource
from catan_engine.rules import (
    CITY_COST,
    DEV_CARD_COST,
    ROAD_COST,
    SETTLEMENT_COST,
    can_build_road,
    can_place_settlement,
    maritime_trade_ratio,
)
from catan_engine.state import GameState


@dataclass(frozen=True)
class HeuristicOptions:
    discard: bool = False
    opening: bool = False
    roads: bool = False
    trades: bool = False


DEFAULT_HEURISTIC_OPTIONS = HeuristicOptions(discard=True, roads=True)


def opening_production_value(state: GameState, nodes: Iterable[int]) -> float:
    """Reward balanced output and turns with a chance to produce something."""
    resource_pips: dict[Resource, int] = {}
    rolls = set()
    for node in nodes:
        for hex_id in state.board.get_hexes_for_node(node):
            tile = state.board.hexes[hex_id]
            resource = HEX_TO_RESOURCE.get(tile.hex_type)
            if tile.number_token is None or resource is None:
                continue
            pips = 6 - abs(7 - tile.number_token)
            rolls.add(tile.number_token)
            resource_pips[resource] = resource_pips.get(resource, 0) + pips

    # Additional piles of the same resource help less than covering a new one.
    coverage = sum(min(pips, 4) for pips in resource_pips.values())
    roll_coverage = sum(6 - abs(7 - number) for number in rolls)
    return 0.75 * coverage + 0.65 * roll_coverage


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
    own_nodes = {
        node for edge_id in player.roads
        for node in (board.edges[edge_id].node_a, board.edges[edge_id].node_b)
    } | player.settlements | player.cities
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
        new_nodes = {
            node for edge in edges for node in (board.edges[edge].node_a, board.edges[edge].node_b)
        } - own_nodes
        after = distances(new_nodes, min(2, max(0, player.roads_remaining - len(edges))))
        gains = []
        for node, distance in after.items():
            previous = before.get(node)
            if previous is not None and previous <= distance:
                continue
            if node not in site_values:
                site_values[node] = (
                    site_value(node) if node not in occupied_nodes
                    and all(neighbor not in occupied_nodes for neighbor in board.get_adjacent_nodes(node))
                    else 0.0
                )
            previous_discount = discounts[previous] if previous is not None else 0.0
            gains.append(site_values[node] * (discounts[distance] - previous_discount))
        strongest = max(gains, default=0.0)
        return strongest + 0.15 * (sum(gains) - strongest)

    return score


def _feasible_builds(state: GameState, actor: int) -> list[tuple[dict[Resource, int], float]]:
    player = state.players[actor]
    connected_nodes = {
        node for edge_id in player.roads
        for node in (state.board.edges[edge_id].node_a, state.board.edges[edge_id].node_b)
    }
    plans = []
    if player.cities_remaining and player.settlements:
        plans.append((CITY_COST, 9.0))
    if player.settlements_remaining and any(
        can_place_settlement(state, node, setup=False, player_id=actor) for node in connected_nodes
    ):
        plans.append((SETTLEMENT_COST, 8.0))
    if player.roads_remaining and any(
        can_build_road(state, actor, edge)
        for node in connected_nodes | player.settlements | player.cities
        for edge in state.board.get_edges_for_node(node)
    ):
        plans.append((ROAD_COST, 2.5))
    if state.dev_card_deck:
        plans.append((DEV_CARD_COST, 4.0))
    return plans


def trade_scorer(state: GameState, actor: int) -> Callable[[Resource, Resource, int], float]:
    """Score the change in feasible follow-up builds caused by one maritime exchange."""
    hand = state.players[actor].resources
    builds = _feasible_builds(state, actor)

    def potential(resources: dict[Resource, int]) -> float:
        scores = [
            value * (0.35 ** sum(max(0, count - resources[resource]) for resource, count in cost.items()))
            for cost, value in builds
        ]
        strongest = max(scores, default=0.0)
        return strongest + 0.25 * (sum(scores) - strongest)

    before = potential(hand)

    def score(give: Resource, receive: Resource, give_count: int) -> float:
        after = dict(hand)
        after[give] -= give_count
        after[receive] += 1
        return potential(after) - before - 0.4 * (give_count - 1)

    return score


def discard_scorer(
    state: GameState, actor: int, production: dict[Resource, float]
) -> Callable[[Action], float]:
    """Rank retained hands by feasible build plans and the cost of replacing cards."""
    player = state.players[actor]
    resources = tuple(Resource)
    ratios = tuple(maritime_trade_ratio(state, actor, resource) for resource in resources)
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
            missing = sum(max(0, need - count) for need, count in zip(cost, kept))
            swaps = sum(max(0, count - need) // ratio for count, need, ratio in zip(kept, cost, ratios))
            # A port can fill a gap, but spending cards to do so has a cost.
            gaps = missing - 0.65 * min(missing, swaps)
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
