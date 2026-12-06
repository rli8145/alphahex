"""Longest Road award rules (T0.5, PLAN.md R5).

- Nobody has at least five segments: the award is set aside.
- A strictly longer qualifying challenger takes it.
- A qualifying incumbent keeps it on a tie.
- No incumbent and a tie at the top: nobody gets it.
"""

from __future__ import annotations

import pytest

from catan_engine.actions import Action, ActionType, Phase
from catan_engine.resources import Resource, normalize_resources
from catan_engine.rules import apply_action
from catan_engine.scoring import calculate_longest_road, update_longest_road, visible_vp
from catan_engine.state import GameConfig, initialize_game


def _paths(board, length: int):
    """Yield (nodes, edges) simple paths of `length` edges on the board, deterministically."""
    adjacency: dict[int, list[tuple[int, int]]] = {}
    for eid in sorted(board.edges):
        edge = board.edges[eid]
        adjacency.setdefault(edge.node_a, []).append((edge.node_b, eid))
        adjacency.setdefault(edge.node_b, []).append((edge.node_a, eid))

    def extend(nodes, edges):
        if len(edges) == length:
            yield list(nodes), list(edges)
            return
        for nxt, eid in adjacency[nodes[-1]]:
            if nxt in nodes:
                continue
            nodes.append(nxt)
            edges.append(eid)
            yield from extend(nodes, edges)
            nodes.pop()
            edges.pop()

    for start in sorted(adjacency):
        yield from extend([start], [])


def _node_edges(board, node_id: int) -> list[int]:
    return sorted(eid for eid, edge in board.edges.items() if node_id in (edge.node_a, edge.node_b))


def _disjoint_paths(state, length0: int, length1: int):
    """Two node-disjoint, non-adjacent simple paths (so neither blocks or touches the other)."""
    board = state.board
    nodes0, edges0 = next(_paths(board, length0))
    near0 = set(nodes0) | {n for node in nodes0 for n in board.get_adjacent_nodes(node)}
    for nodes1, edges1 in _paths(board, length1):
        if not set(nodes1) & near0:
            return (nodes0, edges0), (nodes1, edges1)
    raise AssertionError("no disjoint paths found")


def _state_with_roads(length0: int, length1: int, owner):
    state = initialize_game(GameConfig(starting_player=0), seed=0)
    (_, edges0), (_, edges1) = _disjoint_paths(state, length0, length1)
    state.players[0].roads = set(edges0)
    state.players[1].roads = set(edges1)
    state.longest_road_owner = owner
    return state


def _lengths(state):
    return tuple(calculate_longest_road(state.board, state, pid) for pid in (0, 1))


# --------------------------------------------------------------------------- table


@pytest.mark.parametrize(
    "length0, length1, owner_before, owner_after",
    [
        # Below five: cleared regardless of the incumbent.
        (3, 0, 0, None),  # incumbent below five, nobody qualifies
        (4, 4, 1, None),
        (4, 0, None, None),
        # First claim.
        (5, 0, None, 0),
        (5, 4, None, 0),
        (4, 5, None, 1),
        (5, 5, None, None),  # no-incumbent tie at the top: nobody
        (6, 6, None, None),
        # Qualifying incumbent tie.
        (5, 5, 0, 0),
        (5, 5, 1, 1),
        (7, 7, 1, 1),
        # Transfer to a strictly longer qualifying challenger.
        (5, 6, 0, 1),
        (6, 5, 1, 0),
        # Incumbent drops below five, challenger qualifies.
        (4, 5, 0, 1),
        (3, 6, 0, 1),
        # Incumbent leads.
        (6, 5, 0, 0),
    ],
)
def test_award_table(length0, length1, owner_before, owner_after):
    state = _state_with_roads(length0, length1, owner_before)
    assert _lengths(state) == (length0, length1)
    update_longest_road(state)
    assert state.longest_road_owner == owner_after


# --------------------------------------------------------------------------- end to end


def _shrink_fixture():
    """Player 0 owns Longest Road on a 6-edge path. Player 1 can settle on its middle node."""
    state = initialize_game(GameConfig(starting_player=0), seed=0)
    board = state.board
    for nodes, edges in _paths(board, 6):
        middle = nodes[3]
        spare = [eid for eid in _node_edges(board, middle) if eid not in edges]
        if not spare:
            continue
        # Player 1 road: the spare edge into the middle node.
        state.players[0].roads = set(edges)
        state.players[0].roads_remaining = 15 - len(edges)
        state.players[1].roads = {spare[0]}
        state.players[1].roads_remaining = 14
        state.longest_road_owner = 0
        state.phase = Phase.MAIN
        state.current_player = 1
        state.players[1].resources = normalize_resources(
            {Resource.LUMBER: 1, Resource.BRICK: 1, Resource.WOOL: 1, Resource.GRAIN: 1}
        )
        return state, middle
    raise AssertionError("no fixture path found")


def test_shrink_to_three_clears_award():
    state, middle = _shrink_fixture()
    assert _lengths(state) == (6, 1)
    assert visible_vp(state, 0) == 2
    state = apply_action(state, Action(ActionType.BUILD_SETTLEMENT, 1, {"node_id": middle}))
    assert middle in state.players[1].settlements
    assert _lengths(state) == (3, 1)
    assert state.longest_road_owner is None  # was 0 before T0.5
    assert visible_vp(state, 0) == 0


def test_shrink_keeps_award_while_still_longest_and_qualifying():
    state = _state_with_roads(7, 5, 0)
    update_longest_road(state)
    assert state.longest_road_owner == 0


def test_cleared_award_can_be_reclaimed_by_first_qualifier():
    state = _state_with_roads(3, 4, None)
    update_longest_road(state)
    assert state.longest_road_owner is None
    state2 = _state_with_roads(3, 5, None)
    update_longest_road(state2)
    assert state2.longest_road_owner == 1
