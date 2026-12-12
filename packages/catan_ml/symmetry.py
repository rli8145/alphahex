"""The 12 symmetries (D6) of the standard board, applied to positions and data.

A symmetry maps a position to the equivalent position on a *transformed* board.
Terrain, number tokens, ports, the robber, buildings, roads and every position
named by an action move together. It is not a symmetry of one fixed board: on a
randomized layout, moving only the pieces gives a different, unrelated position.

Node, edge and hex IDs keep their geometric meaning, so the topology of a
transformed board is the standard topology with its contents relabelled. Seats,
cards, dice, awards, counters, seeds and chance outcomes are unchanged.

The permutations are derived from ``standard_geometry`` and verified against the
engine's adjacency when this module is imported.

Augmented rows are correlated views of one decision. They keep the original
``game`` metadata, so a split by game keeps all 12 together. ``board_seed``
still names the board that was played, which differs from a transformed one.
Every augmented row, including the identity view, carries a symmetry index.
The dataset writer rejects these rows so they stay in memory at training time.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import cast

from catan_engine.actions import Action, ActionType
from catan_engine.board import Board, create_standard_board, standard_geometry
from catan_engine.observation import BoardObservation, Observation, observation_from_dict
from catan_engine.state import GameState

from ._validation import _validate_action_id, _version, load_json
from .schema import ActionId, TrainingRecord, canonical_action_id

# Covers the numbering of SYMMETRIES and the direction of its permutations.
SYMMETRY_VERSION = 1


class AugmentedTrainingRecord(TrainingRecord):
    """In-memory view with the symmetry index relative to the source row."""

    symmetry: int


@dataclass(frozen=True)
class Symmetry:
    """One element of D6: reflect first if ``reflected``, then rotate.

    The reflection negates ``y`` and each rotation step is +60 degrees, both in
    the coordinates of ``standard_geometry``. Each map sends an old ID to its new
    ID, so ``node_map[old] == new``. ``index`` is ``rotation + 6 * reflected``.
    """

    index: int
    rotation: int
    reflected: bool
    hex_map: tuple[int, ...]
    node_map: tuple[int, ...]
    edge_map: tuple[int, ...]


# Lattice coordinates (a, b), with x = a * sqrt(3) / 2 and y = b / 2. Every hex
# centre and corner has integer a and b of equal parity, so the group acts on
# them in exact integer arithmetic.
_Point = tuple[int, int]


def _lattice(position: tuple[float, float]) -> _Point:
    a, b = 2 * position[0] / math.sqrt(3), 2 * position[1]
    if abs(a - round(a)) > 1e-4 or abs(b - round(b)) > 1e-4:
        raise RuntimeError(f"board position {position} is off the hex lattice")
    return round(a), round(b)


def _move(point: _Point, rotation: int, reflected: bool) -> _Point:
    a, b = point
    if reflected:
        b = -b
    for _ in range(rotation):
        a, b = (a - b) // 2, (3 * a + b) // 2
    return a, b


_REFERENCE = create_standard_board()
_EDGE_BY_NODES = {frozenset((edge.node_a, edge.node_b)): edge_id for edge_id, edge in _REFERENCE.edges.items()}


def _point_map(points: list[_Point], rotation: int, reflected: bool) -> tuple[int, ...]:
    ids = {point: index for index, point in enumerate(points)}
    return tuple(ids[_move(point, rotation, reflected)] for point in points)


def _build_symmetries() -> tuple[Symmetry, ...]:
    centers, corners = standard_geometry()
    hex_points = [_lattice(position) for position in centers]
    node_points = [_lattice(position) for position in corners]
    symmetries = []
    for reflected in (False, True):
        for rotation in range(6):
            node_map = _point_map(node_points, rotation, reflected)
            edge_map = tuple(
                _EDGE_BY_NODES[frozenset((node_map[edge.node_a], node_map[edge.node_b]))]
                for edge in (_REFERENCE.edges[edge_id] for edge_id in range(len(_EDGE_BY_NODES)))
            )
            symmetry = Symmetry(
                index=len(symmetries),
                rotation=rotation,
                reflected=reflected,
                hex_map=_point_map(hex_points, rotation, reflected),
                node_map=node_map,
                edge_map=edge_map,
            )
            _verify_automorphism(symmetry, _REFERENCE)
            symmetries.append(symmetry)
    return tuple(symmetries)


def _verify_automorphism(symmetry: Symmetry, board: Board) -> None:
    """Raise unless the maps are bijections preserving every board adjacency."""
    hexes, nodes, edges = symmetry.hex_map, symmetry.node_map, symmetry.edge_map

    def require(condition: bool, what: str) -> None:
        if not condition:
            raise RuntimeError(f"symmetry {symmetry.index} does not preserve {what}")

    for mapping, ids in ((hexes, board.hexes), (nodes, board.nodes), (edges, board.edges)):
        require(sorted(mapping) == sorted(ids), "the set of IDs")
    for hex_id, tile in board.hexes.items():
        require({nodes[n] for n in tile.node_ids} == set(board.hexes[hexes[hex_id]].node_ids), "hex-node adjacency")
    for node_id, node in board.nodes.items():
        image = board.nodes[nodes[node_id]]
        require({hexes[h] for h in node.hex_ids} == set(image.hex_ids), "node-hex adjacency")
        require({edges[e] for e in node.edge_ids} == set(image.edge_ids), "node-edge adjacency")
        neighbors = {nodes[n] for n in board.get_adjacent_nodes(node_id)}
        require(neighbors == set(board.get_adjacent_nodes(nodes[node_id])), "node-node adjacency")
    for edge_id, edge in board.edges.items():
        image = board.edges[edges[edge_id]]
        require({nodes[edge.node_a], nodes[edge.node_b]} == {image.node_a, image.node_b}, "edge-node adjacency")
        require({hexes[h] for h in edge.hex_ids} == set(image.hex_ids), "edge-hex adjacency")


SYMMETRIES: tuple[Symmetry, ...] = _build_symmetries()
IDENTITY = SYMMETRIES[0]
_BY_NODE_MAP = {symmetry.node_map: symmetry for symmetry in SYMMETRIES}


def compose(g: Symmetry, h: Symmetry) -> Symmetry:
    """Return ``g`` after ``h``: transforming by it equals applying h, then g."""
    return _BY_NODE_MAP[tuple(g.node_map[node_id] for node_id in h.node_map)]


def inverse(symmetry: Symmetry) -> Symmetry:
    preimage = [0] * len(symmetry.node_map)
    for old, new in enumerate(symmetry.node_map):
        preimage[new] = old
    return _BY_NODE_MAP[tuple(preimage)]


def _topology(board: Board) -> tuple:
    return (
        {key: (tile.id, tile.node_ids) for key, tile in board.hexes.items()},
        {key: (node.id, node.hex_ids, node.edge_ids) for key, node in board.nodes.items()},
        {key: (edge.id, edge.node_a, edge.node_b, edge.hex_ids) for key, edge in board.edges.items()},
    )


_STANDARD_TOPOLOGY = _topology(_REFERENCE)


def transform_board(board: Board, symmetry: Symmetry) -> Board:
    """Return a new board with terrain, numbers, ports and robber moved."""
    if _topology(board) != _STANDARD_TOPOLOGY:
        raise ValueError("symmetries are defined for the standard board topology only")
    back = inverse(symmetry)
    hexes = {}
    for hex_id, tile in board.hexes.items():
        source = board.hexes[back.hex_map[hex_id]]
        hexes[hex_id] = replace(tile, hex_type=source.hex_type, number_token=source.number_token)
    nodes = {
        node_id: replace(node, port=board.nodes[back.node_map[node_id]].port)
        for node_id, node in board.nodes.items()
    }
    return Board(hexes, nodes, board.edges, symmetry.hex_map[board.robber_hex_id])


# Payload fields holding board IDs, by the permutation that applies to them.
_HEX_FIELDS = ("hex_id", "robber_hex_id")
_SEAT_AND_CARD_FIELDS = frozenset({"target_player", "resources", "resource", "give", "give_count", "receive"})


def _transform_payload(payload: dict, symmetry: Symmetry) -> dict:
    """Move every board ID. Reject unknown fields rather than leave one behind."""
    result = {}
    for name, value in payload.items():
        if name in _HEX_FIELDS:
            result[name] = symmetry.hex_map[_index(value, symmetry.hex_map)]
        elif name == "node_id":
            result[name] = symmetry.node_map[_index(value, symmetry.node_map)]
        elif name == "edge_id":
            result[name] = symmetry.edge_map[_index(value, symmetry.edge_map)]
        elif name == "edge_ids":
            # Placement order is part of the action, so keep it.
            result[name] = [symmetry.edge_map[_index(item, symmetry.edge_map)] for item in value]
        elif name in _SEAT_AND_CARD_FIELDS:
            result[name] = deepcopy(value)
        else:
            raise ValueError(f"unknown action payload field {name!r}")
    return result


def _index(value: object, mapping: tuple[int, ...]) -> int:
    # A negative ID would silently index from the end of the map.
    if type(value) is not int or not 0 <= value < len(mapping):
        raise ValueError(f"invalid board ID: {value!r}")
    return value


def transform_action(action: Action, symmetry: Symmetry) -> Action:
    return Action(action.action_type, action.player_id, _transform_payload(action.payload, symmetry))


def transform_action_id(action_id: ActionId, symmetry: Symmetry) -> ActionId:
    """Transform a canonical action ID. Non-canonical input is rejected."""
    key = load_json(action_id)
    if type(key) is not list or len(key) != 3:
        raise ValueError("action ID must encode a three-part engine action key")
    _validate_action_id(action_id, key[1])
    name, seat, payload = key
    return canonical_action_id(transform_action(Action(ActionType[name], seat, dict(payload)), symmetry))


def _transform_log_entry(entry: dict, symmetry: Symmetry) -> dict:
    result = deepcopy(entry)
    if "payload" in result:
        result["payload"] = _transform_payload(result["payload"], symmetry)
    return result


def transform_state(state: GameState, symmetry: Symmetry) -> GameState:
    """Return the equivalent full state, including its action log.

    The input is not modified. ``legal_steal_targets`` and the awards name seats
    and ``pending_road_building`` is a count, so they carry over unchanged.
    """
    result = state.clone()
    result.board = transform_board(state.board, symmetry)
    for player in result.players:
        player.settlements = {symmetry.node_map[node_id] for node_id in player.settlements}
        player.cities = {symmetry.node_map[node_id] for node_id in player.cities}
        player.roads = {symmetry.edge_map[edge_id] for edge_id in player.roads}
    if state.pending_setup_node is not None:
        result.pending_setup_node = symmetry.node_map[state.pending_setup_node]
    result.action_log = [_transform_log_entry(entry, symmetry) for entry in state.action_log]
    return result


def _copy_json(value):
    # Much faster than deepcopy for the plain JSON values of observations and rows.
    if type(value) is dict:
        return {key: _copy_json(item) for key, item in value.items()}
    if type(value) is list:
        return [_copy_json(item) for item in value]
    return value


def _board_dict_topology(board: BoardObservation) -> tuple:
    return (
        {key: (tile["id"], tile["node_ids"]) for key, tile in board["hexes"].items()},
        {key: (node["id"], node["hex_ids"], node["edge_ids"]) for key, node in board["nodes"].items()},
        {key: (edge["id"], edge["node_a"], edge["node_b"], edge["hex_ids"]) for key, edge in board["edges"].items()},
    )


_STANDARD_DICT_TOPOLOGY = _board_dict_topology(cast(BoardObservation, _REFERENCE.to_dict()))


def _transform_board_dict(board: BoardObservation, symmetry: Symmetry) -> BoardObservation:
    """``transform_board`` on the serialized form, without building a Board."""
    if _board_dict_topology(board) != _STANDARD_DICT_TOPOLOGY:
        raise ValueError("symmetries are defined for the standard board topology only")
    result = _copy_json(board)
    for old, new in enumerate(symmetry.hex_map):
        source, target = board["hexes"][str(old)], result["hexes"][str(new)]
        target["hex_type"], target["number_token"] = source["hex_type"], source["number_token"]
    for old, new in enumerate(symmetry.node_map):
        result["nodes"][str(new)]["port"] = _copy_json(board["nodes"][str(old)]["port"])
    result["robber_hex_id"] = symmetry.hex_map[_index(board["robber_hex_id"], symmetry.hex_map)]
    return result


def transform_observation(observation: Observation, symmetry: Symmetry) -> Observation:
    """Return the same seat's view of the transformed state, fully detached.

    Requires the current wire schema, which excludes private runner fields.
    """
    result = observation_from_dict(cast(dict, observation))

    def moved(ids: list[int], mapping: tuple[int, ...]) -> list[int]:
        return sorted(mapping[_index(item, mapping)] for item in ids)

    result["board"] = _transform_board_dict(result["board"], symmetry)
    result["robber_hex_id"] = result["board"]["robber_hex_id"]
    if result["pending_setup_node"] is not None:
        result["pending_setup_node"] = symmetry.node_map[_index(result["pending_setup_node"], symmetry.node_map)]
    for player in result["public_players"]:
        player["settlements"] = moved(player["settlements"], symmetry.node_map)
        player["cities"] = moved(player["cities"], symmetry.node_map)
        player["roads"] = moved(player["roads"], symmetry.edge_map)
    result["own_settlements"] = moved(result["own_settlements"], symmetry.node_map)
    result["own_cities"] = moved(result["own_cities"], symmetry.node_map)
    result["own_roads"] = moved(result["own_roads"], symmetry.edge_map)
    return result


def transform_record(record: TrainingRecord, symmetry: Symmetry) -> AugmentedTrainingRecord:
    """Return a detached, in-memory training row for the transformed position.

    The observation, played action, legal mask, visit counts and teacher action
    move together. Outcome, provenance and game metadata are unchanged.
    When transforming a previously augmented row, compose the symmetry indices.
    """
    _version(record["version"])
    keys = set(record)
    expected = set(TrainingRecord.__required_keys__)
    if keys - {"symmetry"} != expected:
        unknown = sorted(keys - expected - {"symmetry"})
        missing = sorted(expected - keys)
        raise ValueError(f"training record fields do not match the schema: unknown={unknown}, missing={missing}")
    teacher = record["teacher_action_id"]
    # Discard-heavy masks repeat across targets, so transform each ID once.
    moved = {item: transform_action_id(item, symmetry) for item in record["legal_mask"]}
    result = {
        key: _copy_json(value)
        for key, value in record.items()
        if key not in ("observation", "action_id", "legal_mask", "visit_counts", "teacher_action_id")
    }
    result["observation"] = transform_observation(record["observation"], symmetry)
    result["action_id"] = moved[record["action_id"]]
    result["legal_mask"] = sorted(moved.values())
    result["visit_counts"] = {moved[item]: count for item, count in record["visit_counts"].items()}
    result["teacher_action_id"] = None if teacher is None else moved[teacher]
    applied = symmetry
    if "symmetry" in record:
        index = cast(AugmentedTrainingRecord, record)["symmetry"]
        if type(index) is not int or not 0 <= index < len(SYMMETRIES):
            raise ValueError(f"symmetry index must be an int in [0, {len(SYMMETRIES)}), got {index!r}")
        previous = SYMMETRIES[index]
        applied = compose(symmetry, previous)
    result["symmetry"] = applied.index
    return cast(AugmentedTrainingRecord, result)


def symmetric_records(record: TrainingRecord) -> Iterator[AugmentedTrainingRecord]:
    """Yield the 12 views of a row in ``SYMMETRIES`` order, identity first.

    A symmetric position can repeat among them. They are all yielded, so every
    source row carries the same weight.
    """
    for symmetry in SYMMETRIES:
        yield transform_record(record, symmetry)


def augment_records(records: Iterable[TrainingRecord], *, symmetry: bool = False) -> Iterator[TrainingRecord]:
    """Optionally expand each row to its 12 views. Off by default.

    With ``symmetry=False`` the input rows pass through unchanged.
    """
    for record in records:
        if symmetry:
            yield from symmetric_records(record)
        else:
            yield record
