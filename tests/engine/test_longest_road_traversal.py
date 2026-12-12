"""Longest Road traversal (T0.4, PLAN.md R5).

`calculate_longest_road` is compared against an independent brute-force trail oracle.
The oracle enumerates every edge-simple walk with no blocker pruning, then keeps the
walks whose *interior* nodes are free of opponent buildings. Endpoints may be blocked,
so a route can start or end at an opponent building but never pass through one, even
when it comes back to its own start node.
"""

from __future__ import annotations

import random
from types import SimpleNamespace

import pytest

from catan_engine.scoring import calculate_longest_road
from catan_engine.state import GameConfig, PlayerState, initialize_game

HEX0_RING_EDGES = [26, 20, 11, 9, 10, 18]  # nodes 18, 19, 13, 7, 6, 12
SPUR_EDGE_27 = 27  # nodes 18-24


# --------------------------------------------------------------------------- oracle


def oracle_longest_trail(edges: dict[int, tuple[int, int]], road_ids: set[int], blocked: set[int]) -> int:
    """Length of the longest edge-simple trail whose interior nodes are all unblocked."""
    adjacency: dict[int, list[tuple[int, int]]] = {}
    for edge_id in road_ids:
        a, b = edges[edge_id]
        adjacency.setdefault(a, []).append((b, edge_id))
        adjacency.setdefault(b, []).append((a, edge_id))

    def valid(nodes: list[int]) -> bool:
        return all(node not in blocked for node in nodes[1:-1])

    best = 0
    # Each stack entry is a complete walk: (node sequence, edge sequence).
    stack: list[tuple[list[int], list[int]]] = [([start], []) for start in adjacency]
    while stack:
        nodes, walk_edges = stack.pop()
        if valid(nodes):
            best = max(best, len(walk_edges))
        for next_node, edge_id in adjacency[nodes[-1]]:
            if edge_id not in walk_edges:
                stack.append((nodes + [next_node], walk_edges + [edge_id]))
    return best


# --------------------------------------------------------------------------- helpers


def _abstract_case(edge_list: list[tuple[int, int]], blocked: set[int]) -> tuple[object, object, dict[int, tuple[int, int]]]:
    """A minimal board/state pair on an arbitrary graph. Player 1 owns the blockers."""
    edges = dict(enumerate(edge_list))
    board = SimpleNamespace(edges={eid: SimpleNamespace(node_a=a, node_b=b) for eid, (a, b) in edges.items()})
    state = SimpleNamespace(players=[PlayerState(roads=set(edges)), PlayerState(settlements=set(blocked))])
    return board, state, edges


def _real_case(roads: set[int], opponent_settlements: set[int], opponent_cities: set[int] = frozenset()):
    state = initialize_game(GameConfig(starting_player=0), seed=0)
    state.players[0].roads = set(roads)
    state.players[1].settlements = set(opponent_settlements)
    state.players[1].cities = set(opponent_cities)
    return state


def _board_edges(state) -> dict[int, tuple[int, int]]:
    return {eid: (edge.node_a, edge.node_b) for eid, edge in state.board.edges.items()}


def _engine_and_oracle(state, player_id: int = 0) -> tuple[int, int]:
    opponent = state.players[1 - player_id]
    blocked = opponent.settlements | opponent.cities
    engine = calculate_longest_road(state.board, state, player_id)
    oracle = oracle_longest_trail(_board_edges(state), state.players[player_id].roads, blocked)
    return engine, oracle


# --------------------------------------------------------------------------- repro


def test_seed0_loop_plus_spur_through_opponent_settlement_scores_six():
    state = _real_case(set(HEX0_RING_EDGES) | {SPUR_EDGE_27}, {18})
    assert state.board.hexes[0].node_ids == (18, 19, 13, 7, 6, 12)
    engine, oracle = _engine_and_oracle(state)
    assert oracle == 6
    assert engine == 6  # was 7 before T0.4: the loop returned to node 18 and continued onto edge 27


def test_seed0_loop_plus_spur_without_blocker_scores_seven():
    state = _real_case(set(HEX0_RING_EDGES) | {SPUR_EDGE_27}, set())
    assert _engine_and_oracle(state) == (7, 7)


def test_seed0_blocker_as_city_also_stops_the_loop():
    state = _real_case(set(HEX0_RING_EDGES) | {SPUR_EDGE_27}, set(), {18})
    assert _engine_and_oracle(state) == (6, 6)


def test_own_settlement_does_not_block():
    state = _real_case(set(HEX0_RING_EDGES) | {SPUR_EDGE_27}, set())
    state.players[0].settlements = {18}
    assert _engine_and_oracle(state) == (7, 7)


# --------------------------------------------------------------------------- named graph cases

# Node labels are arbitrary integers. Each case: (edges, blocked nodes, expected length).
NAMED_CASES = {
    "empty": ([], set(), 0),
    "single": ([(0, 1)], set(), 1),
    "single_blocked_endpoints": ([(0, 1)], {0, 1}, 1),
    "path": ([(0, 1), (1, 2), (2, 3), (3, 4)], set(), 4),
    # Y branch: 0-1-2-3 with a spur 2-4-5. Best is 0-1-2-4-5 (4).
    "branch": ([(0, 1), (1, 2), (2, 3), (2, 4), (4, 5)], set(), 4),
    "branch_blocked_at_fork": ([(0, 1), (1, 2), (2, 3), (2, 4), (4, 5)], {2}, 2),
    "loop": ([(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0)], set(), 6),
    "loop_blocked_on_ring": ([(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0)], {0}, 6),
    # Hex ring plus a spur at the blocked junction: the loop may start at 0 and end at 0,
    # or start on the spur and stop at 0. It may not continue through 0.
    "loop_plus_spur_at_blocker": ([(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0), (0, 6)], {0}, 6),
    "loop_plus_long_spur_at_blocker": (
        [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0), (0, 6), (6, 7), (7, 8)],
        {0},
        6,
    ),
    "loop_plus_spur_unblocked": ([(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0), (0, 6)], set(), 7),
    # Loop plus spur, blocker at 3 on the ring: the full 7-edge trail would pass through 3.
    "loop_plus_spur_blocker_on_ring": ([(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0), (0, 6)], {3}, 6),
    # Split road: 0-1-2-3-4-5-6-7 cut at 3 gives 3 and 4.
    "split_road": ([(i, i + 1) for i in range(7)], {3}, 4),
    "split_road_twice": ([(i, i + 1) for i in range(9)], {2, 6}, 4),
    # Two loops sharing node 0 (figure eight); blocked at the shared node.
    "figure_eight": ([(0, 1), (1, 2), (2, 0), (0, 3), (3, 4), (4, 0)], set(), 6),
    "figure_eight_blocked_center": ([(0, 1), (1, 2), (2, 0), (0, 3), (3, 4), (4, 0)], {0}, 3),
    # Two disconnected segments.
    "disconnected": ([(0, 1), (1, 2), (10, 11), (11, 12), (12, 13)], set(), 3),
}


@pytest.mark.parametrize("name", sorted(NAMED_CASES))
def test_named_graph_cases_match_oracle(name):
    edge_list, blocked, expected = NAMED_CASES[name]
    board, state, edges = _abstract_case(edge_list, blocked)
    oracle = oracle_longest_trail(edges, set(edges), blocked)
    assert oracle == expected
    assert calculate_longest_road(board, state, 0) == expected


# --------------------------------------------------------------------------- real-board cases


def _edge_between(state, a: int, b: int) -> int:
    for eid, edge in state.board.edges.items():
        if {edge.node_a, edge.node_b} == {a, b}:
            return eid
    raise KeyError((a, b))


def test_real_board_split_road():
    base = initialize_game(GameConfig(starting_player=0), seed=0)
    path = [24, 18, 12, 6, 7, 13, 19]
    roads = {_edge_between(base, a, b) for a, b in zip(path, path[1:])}
    state = _real_case(roads, {6})
    assert _engine_and_oracle(state) == (3, 3)


def test_real_board_straight_path():
    # Ring path 19-13-7-6-12-18 plus edge 18-24: no loop closed, length 6.
    roads = {20, 11, 9, 10, 18, SPUR_EDGE_27}
    state = _real_case(roads, set())
    assert _engine_and_oracle(state) == (6, 6)


def test_real_board_branch_at_degree_three_junction():
    # Path 13-7-6-12-18, then node 18 forks to 19 (edge 26) and 24 (edge 27).
    roads = {11, 9, 10, 18, 26, SPUR_EDGE_27}
    state = _real_case(roads, set())
    junction_edges = [eid for eid in roads if 18 in _board_edges(state)[eid]]
    assert len(junction_edges) == 3
    assert _engine_and_oracle(state) == (5, 5)
    # Blocked at the junction: the 4-edge stem reaches 18 and stops.
    assert _engine_and_oracle(_real_case(roads, {18})) == (4, 4)


def _random_connected_roads(state, rng: random.Random, size: int) -> set[int]:
    edges = _board_edges(state)
    by_node: dict[int, list[int]] = {}
    for eid, (a, b) in edges.items():
        by_node.setdefault(a, []).append(eid)
        by_node.setdefault(b, []).append(eid)
    chosen = {rng.choice(sorted(edges))}
    while len(chosen) < size:
        frontier = sorted({e for c in chosen for node in edges[c] for e in by_node[node]} - chosen)
        chosen.add(rng.choice(frontier))
    return chosen


@pytest.mark.parametrize("seed", range(40))
def test_random_real_board_networks_match_oracle(seed):
    rng = random.Random(seed)
    base = initialize_game(GameConfig(starting_player=0), seed=seed % 4)
    roads = _random_connected_roads(base, rng, rng.randint(4, 13))
    touched = sorted({node for eid in roads for node in _board_edges(base)[eid]})
    blockers = set(rng.sample(touched, rng.randint(0, min(3, len(touched)))))
    state = base
    state.players[0].roads = roads
    state.players[1].settlements = blockers
    engine, oracle = _engine_and_oracle(state)
    assert engine == oracle, (sorted(roads), sorted(blockers))
