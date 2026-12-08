from __future__ import annotations

from collections.abc import Mapping
from typing import NamedTuple

from catan_engine.board import Board, Edge
from catan_engine.dev_cards import DevCard
from catan_engine.state import GameState


class _VictoryPoints(NamedTuple):
    inputs: tuple[int, int, bool, bool, int]
    visible: int
    total: int


def _victory_points(state: GameState, player_id: int) -> _VictoryPoints:
    player = state.players[player_id]
    inputs = (
        len(player.settlements), len(player.cities),
        state.longest_road_owner == player_id, state.largest_army_owner == player_id,
        player.hidden_vp_cards(),
    )
    cached = state._victory_points[player_id]
    if cached is not None and inputs == cached.inputs:
        return cached
    settlements, cities, road, army, hidden = inputs
    visible = settlements + 2 * (cities + road + army)
    result = _VictoryPoints(inputs, visible, visible + hidden)
    first, second = state._victory_points
    state._victory_points = (result, second) if player_id == 0 else (first, result)
    return result


def visible_vp(state: GameState, player_id: int) -> int:
    return _victory_points(state, player_id).visible


def total_vp(state: GameState, player_id: int) -> int:
    return _victory_points(state, player_id).total


class _RoadLength(NamedTuple):
    edges: Mapping[int, Edge]
    roads: frozenset[int]
    opponent_settlements: frozenset[int]
    opponent_cities: frozenset[int]
    length: int


def calculate_longest_road(board: Board, state: GameState, player_id: int) -> int:
    """Return the road length, reusing a matching geometry and pieces snapshot."""
    if not isinstance(state, GameState) or not isinstance(board, Board) or board is not state.board:
        return _recompute_longest_road(board, state, player_id)
    if player_id not in (0, 1) or len(state.players) != 2:
        return _recompute_longest_road(board, state, player_id)
    player, opponent = state.players[player_id], state.players[1 - player_id]
    if not player.roads:
        return 0
    edges = board.edges
    cached = state._road_lengths[player_id]
    # GameState callers can edit pieces directly. Frozen snapshots keep those
    # edits from exposing stale lengths, including across clones.
    if (cached is not None and cached.edges is edges and cached.roads == player.roads
            and cached.opponent_settlements == opponent.settlements and cached.opponent_cities == opponent.cities):
        return cached.length
    length = _recompute_longest_road(board, state, player_id)
    result = _RoadLength(edges, frozenset(player.roads), frozenset(opponent.settlements), frozenset(opponent.cities), length)
    first, second = state._road_lengths
    state._road_lengths = (result, second) if player_id == 0 else (first, result)
    return length


def _recompute_longest_road(board: Board, state: GameState, player_id: int) -> int:
    player = state.players[player_id]
    if not player.roads:
        return 0

    graph: dict[int, list[tuple[int, int]]] = {}
    for edge_id in player.roads:
        edge = board.edges[edge_id]
        graph.setdefault(edge.node_a, []).append((edge.node_b, edge_id))
        graph.setdefault(edge.node_b, []).append((edge.node_a, edge_id))

    blocked_nodes = {
        node_id
        for opponent_id, opponent in enumerate(state.players)
        if opponent_id != player_id
        for node_id in opponent.settlements | opponent.cities
    }

    # A route is an edge-simple trail. It may *start* at a node holding an opponent
    # building, but every later arrival at such a node ends the route, including a
    # return to the start node after going around a loop.
    def extend(node_id: int, used_edges: set[int]) -> int:
        best = 0
        for next_node, edge_id in graph[node_id]:
            if edge_id in used_edges:
                continue
            if next_node in blocked_nodes:
                best = max(best, 1)
                continue
            used_edges.add(edge_id)
            best = max(best, 1 + extend(next_node, used_edges))
            used_edges.remove(edge_id)
        return best

    return max((extend(node_id, set()) for node_id in graph), default=0)


LONGEST_ROAD_MIN = 5


def update_longest_road(state: GameState) -> None:
    """Re-derive the Longest Road owner from current road lengths.

    - Nobody has at least LONGEST_ROAD_MIN segments: the award is set aside (None).
    - A qualifying incumbent keeps it unless a challenger is strictly longer.
    - With no qualifying incumbent, a unique longest qualifier takes it, and a tie
      at the top awards nobody.
    """
    left = calculate_longest_road(state.board, state, 0)
    right = calculate_longest_road(state.board, state, 1)
    incumbent = state.longest_road_owner
    if state._road_award != (left, right, incumbent):
        owner = _longest_road_owner(left, right, incumbent)
        if owner != incumbent:
            state.longest_road_owner = owner
            state._victory_points = (None, None)
        state._road_award = (left, right, owner)


def _longest_road_owner(left: int, right: int, incumbent: int | None) -> int | None:
    if max(left, right) < LONGEST_ROAD_MIN:
        return None
    if left == right:
        return incumbent
    return 0 if left > right else 1


def update_largest_army(state: GameState) -> None:
    left, right = state.players[0].played_knights, state.players[1].played_knights
    incumbent = state.largest_army_owner
    if state._army_award != (left, right, incumbent):
        owner = _largest_army_owner(left, right, incumbent)
        if owner != incumbent:
            state.largest_army_owner = owner
            state._victory_points = (None, None)
        state._army_award = (left, right, owner)


def _largest_army_owner(left: int, right: int, incumbent: int | None) -> int | None:
    if left == right or max(left, right) < 3:
        return incumbent
    return 0 if left > right else 1


def update_awards(state: GameState) -> None:
    update_longest_road(state)
    update_largest_army(state)


def _assert_scoring_cache(before: GameState, after: GameState, *, awards_updated: bool) -> None:
    """Check the result of a transition against full uncached scoring."""
    lengths = tuple(_recompute_longest_road(after.board, after, seat) for seat in (0, 1))
    road, army = before.longest_road_owner, before.largest_army_owner
    if awards_updated:
        road = _longest_road_owner(*lengths, road)
        army = _largest_army_owner(after.players[0].played_knights, after.players[1].played_knights, army)
    assert (after.longest_road_owner, after.largest_army_owner) == (road, army), "stale achievement award"
    for seat, player in enumerate(after.players):
        assert calculate_longest_road(after.board, after, seat) == lengths[seat], "stale road length"
        visible = len(player.settlements) + 2 * len(player.cities) + 2 * (road == seat) + 2 * (army == seat)
        hidden = player.dev_cards[DevCard.VICTORY_POINT] + player.new_dev_cards[DevCard.VICTORY_POINT]
        assert visible_vp(after, seat) == visible, "stale visible VP"
        assert total_vp(after, seat) == visible + hidden, "stale total VP"
