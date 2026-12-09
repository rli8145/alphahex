"""Optional scoring refinements for the observation-only search bot."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from catan_engine.actions import Action
from catan_engine.resources import Resource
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


DEFAULT_HEURISTIC_OPTIONS = HeuristicOptions()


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
    if player.roads_remaining and any(can_build_road(state, actor, edge) for edge in state.board.edges):
        plans.append((ROAD_COST, 2.5))
    if state.dev_card_deck:
        plans.append((DEV_CARD_COST, 4.0))
    costs = [(tuple(cost.get(resource, 0) for resource in resources), value) for cost, value in plans]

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
        return primary + 0.15 * (sum(plan_scores) - primary) + 0.35 * sum(
            weight * min(count, 3) + 0.15 * max(0, count - 3)
            for count, weight in zip(kept, scarcity)
        )

    return score
