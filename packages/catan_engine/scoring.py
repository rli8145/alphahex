from __future__ import annotations

from collections.abc import Mapping
from typing import NamedTuple

from catan_engine.board import Board, Edge
from catan_engine.dev_cards import DevCard
from catan_engine.state import GameState


def visible_vp(state: GameState, player_id: int) -> int:
    player = state.players[player_id]
    score = len(player.settlements) + 2 * len(player.cities)
    if state.longest_road_owner == player_id:
        score += 2
    if state.largest_army_owner == player_id:
        score += 2
    return score


def total_vp(state: GameState, player_id: int) -> int:
    player = state.players[player_id]
    return visible_vp(state, player_id) + player.dev_cards[DevCard.VICTORY_POINT] + player.new_dev_cards[DevCard.VICTORY_POINT]


class _RoadLength(NamedTuple):
    edges: Mapping[int, Edge]
    roads: frozenset[int]
    blocked_nodes: frozenset[int]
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
    # Only where the opponent has a building matters, so a city upgrade still hits.
    blocked_nodes = opponent.settlements | opponent.cities
    cached = state._road_lengths[player_id]
    # Every read compares the actual inputs, so no caller has to invalidate and
    # direct edits to the pieces cannot expose a stale length.
    if (cached is not None and cached.edges is edges and cached.roads == player.roads
            and cached.blocked_nodes == blocked_nodes):
        return cached.length
    length = _recompute_longest_road(board, state, player_id)
    result = _RoadLength(edges, frozenset(player.roads), frozenset(blocked_nodes), length)
    # Entries are immutable and the pair is replaced, never edited, so clones share it safely.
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

    return max((_extend_trail(graph, blocked_nodes, node_id, set()) for node_id in graph), default=0)


def _extend_trail(
    graph: dict[int, list[tuple[int, int]]], blocked_nodes: set[int], node_id: int, used_edges: set[int]
) -> int:
    """Longest edge-simple trail from ``node_id`` that avoids ``used_edges``.

    A route may *start* at a node holding an opponent building, but every later arrival
    at such a node ends the route, including a return to the start node after going
    around a loop. Module level on purpose: a self-recursive closure is a reference cycle,
    so every call would leave its graph for the cyclic garbage collector (search T2.9b).
    """
    best = 0
    for next_node, edge_id in graph[node_id]:
        if edge_id in used_edges:
            continue
        if next_node in blocked_nodes:
            best = max(best, 1)
            continue
        used_edges.add(edge_id)
        best = max(best, 1 + _extend_trail(graph, blocked_nodes, next_node, used_edges))
        used_edges.remove(edge_id)
    return best


LONGEST_ROAD_MIN = 5


def update_longest_road(state: GameState) -> None:
    """Re-derive the Longest Road owner from current road lengths.

    - Nobody has at least LONGEST_ROAD_MIN segments: the award is set aside (None).
    - A qualifying incumbent keeps it unless a challenger is strictly longer.
    - With no qualifying incumbent, a unique longest qualifier takes it, and a tie
      at the top awards nobody.
    """
    lengths = {player_id: calculate_longest_road(state.board, state, player_id) for player_id in (0, 1)}
    best_length = max(lengths.values())
    if best_length < LONGEST_ROAD_MIN:
        state.longest_road_owner = None
        return

    current = state.longest_road_owner
    if current is not None and lengths[current] == best_length:
        return  # qualifying incumbent keeps it on a tie (or as sole leader)

    leaders = [player_id for player_id, length in lengths.items() if length == best_length]
    state.longest_road_owner = leaders[0] if len(leaders) == 1 else None


def update_largest_army(state: GameState) -> None:
    counts = {player_id: state.players[player_id].played_knights for player_id in (0, 1)}
    current = state.largest_army_owner
    if current is None:
        best_player, best_count = max(counts.items(), key=lambda item: item[1])
        if best_count >= 3 and list(counts.values()).count(best_count) == 1:
            state.largest_army_owner = best_player
        return

    challenger = 1 - current
    if counts[challenger] >= 3 and counts[challenger] > counts[current]:
        state.largest_army_owner = challenger


def update_awards(state: GameState) -> None:
    update_longest_road(state)
    update_largest_army(state)


def _assert_road_length_cache(state: GameState) -> None:
    """Debug check of the cached road lengths against a full traversal."""
    for seat in (0, 1):
        cached = calculate_longest_road(state.board, state, seat)
        assert cached == _recompute_longest_road(state.board, state, seat), "stale road length"
