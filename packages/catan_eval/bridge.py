"""Private Catanatron JSONL v1 codec. Only sampled seat information crosses the pipe."""

from __future__ import annotations

from random import Random

from catan_engine.actions import Action, ActionType as Kind, canonicalize_action
from catan_engine.board import create_standard_board
from catan_engine.dev_cards import DevCard, dev_cards_to_json
from catan_engine.observation import Observation, determinize
from catan_engine.scoring import calculate_longest_road

BRIDGE_VERSION = 1
PROTOCOL_VERSION = 1
CORE_VERSION = "3.2.1"
PLAYER_REVISION = "87c4aec9325602049f9926d2a489709b2a2adfb2"

# Engine ids are ordered by row, then q. Nodes are sorted by physical (x, y).
# Match each tile's six corners clockwise from NE. The shim checks all 114
# incidences against its installed BASE map, including shared vertices.
TILES = tuple((q, -q-r, r) for r in range(-2, 3) for q in range(-2, 3) if abs(q+r) <= 2)
NODES = (
    42, 41, 44, 40, 39, 38, 47, 43, 18, 17, 37, 36, 45, 21, 16, 15, 14, 35,
    46, 19, 5, 4, 13, 34, 48, 20, 0, 3, 12, 33, 49, 22, 1, 2, 11, 32,
    50, 23, 6, 9, 10, 31, 51, 52, 7, 8, 29, 30, 53, 24, 27, 28, 25, 26,
)
EDGES = tuple(tuple(sorted((NODES[e.node_a], NODES[e.node_b])))
              for e in create_standard_board().edges.values())
RESOURCE = {"LUMBER": "WOOD", "BRICK": "BRICK", "WOOL": "SHEEP", "GRAIN": "WHEAT", "ORE": "ORE"}
LOCAL = {value: key for key, value in RESOURCE.items()}


def position(obs: Observation, rng: Random) -> dict:
    """Build a fresh world, never serialize a GameState or forward arbitrary caller fields."""
    if obs["chooser"] != obs["player_id"]:
        raise ValueError("expected the chooser's observation")
    world = determinize(obs, rng)
    board = world.board
    tiles = [
        (TILES[h.id], None if h.hex_type.name == "DESERT" else RESOURCE[h.hex_type.name],
         h.number_token, [NODES[n] for n in h.node_ids])
        for h in board.hexes.values()
    ]
    ports = []
    for edge in board.edges.values():
        a, b = board.nodes[edge.node_a], board.nodes[edge.node_b]
        if a.port and a.port == b.port and len(edge.hex_ids) == 1:
            ports.append((EDGES[edge.id], RESOURCE[a.port.resource.name] if a.port.resource else None))
    if len(ports) != 9:
        raise ValueError("expected nine coastal ports")

    players = []
    for seat, p in enumerate(world.players):
        public = obs["public_players"][seat]
        players.append({
            "resources": {RESOURCE[k.name]: v for k, v in p.resources.items()},
            "old": dev_cards_to_json(p.dev_cards),
            "new": dev_cards_to_json(p.new_dev_cards),
            "played": {d.name: public["played_dev_cards"][d.name] for d in DevCard},
            "played_this_turn": p.played_dev_card_this_turn,
            "vp": public["visible_vp"],
            "army": seat == world.largest_army_owner,
            "road": seat == world.longest_road_owner,
            "length": calculate_longest_road(board, world, seat),
            "available": [p.settlements_remaining, p.cities_remaining, p.roads_remaining],
            "settlements": [NODES[n] for n in sorted(p.settlements, key=lambda n: (n == world.pending_setup_node, n))],
            "cities": [NODES[n] for n in sorted(p.cities)],
            "roads": [EDGES[e] for e in sorted(p.roads)],
        })
    return {
        "tiles": tiles, "ports": ports, "robber": TILES[board.robber_hex_id],
        "players": players, "deck": [card.name for card in world.dev_card_deck],
        "bank": {RESOURCE[k]: v for k, v in obs["bank_counts"].items()},
        "target": world.config.target_vp, "limit": world.config.discard_limit,
        "seat": world.current_player, "owner": world.turn_owner(), "turn": world.turn_number,
        "phase": world.phase.name, "rolled": world.dice_roll is not None,
        "free_roads": world.pending_road_building,
        "discards": [{"seat": seat, "count": world.hand_size(seat) // 2} for seat in sorted(world.pending_discards)],
        "seed": rng.getrandbits(63) or 1,
    }


def decode(move: list, seat: int, phase: str) -> Action:
    """Decode [native action name, value] after resolving compound prompts in the shim."""
    name, value = move
    payload = {}
    if name in ("BUILD_SETTLEMENT", "BUILD_CITY"):
        if phase == "SETUP_SETTLEMENT":
            name = "PLACE_SETTLEMENT"
        payload = {"node_id": NODES.index(value)}
    elif name == "BUILD_ROAD":
        if phase == "SETUP_ROAD":
            name = "PLACE_ROAD"
        payload = {"edge_id": EDGES.index(tuple(sorted(value)))}
    elif name == "ROLL":
        name = "ROLL_DICE"
    elif name == "BUY_DEVELOPMENT_CARD":
        name = "BUY_DEV_CARD"
    elif name == "MOVE_ROBBER":
        payload = {"hex_id": TILES.index(tuple(value))}
    elif name == "PLAY_KNIGHT_CARD":
        name = "PLAY_KNIGHT"
        coord, target = value
        payload = {"robber_hex_id": TILES.index(tuple(coord))}
        if target is not None:
            payload["target_player"] = target
    elif name == "PLAY_ROAD_BUILDING":
        payload = {"edge_ids": [EDGES.index(tuple(sorted(e))) for e in value]}
    elif name == "PLAY_MONOPOLY":
        payload = {"resource": LOCAL[value]}
    elif name == "PLAY_YEAR_OF_PLENTY":
        payload = {"resources": [LOCAL[r] for r in value]}
    elif name == "MARITIME_TRADE":
        payload = {"give": LOCAL[value[0]], "give_count": 4 - value.count(None), "receive": LOCAL[value[4]]}
    elif name == "DISCARD":
        payload = {"resources": {LOCAL[k]: v for k, v in value.items()}}
    elif name != "END_TURN":
        raise ValueError(f"unknown native action {name!r}")
    return canonicalize_action(Action(Kind[name], seat, payload))


def robber_targets(legal: list[Action]) -> list | None:
    """Referee-legal robber tiles, so the shim can drop friendly-robber targets before search."""
    coords = sorted({TILES[a.payload["hex_id"] if a.type == Kind.MOVE_ROBBER else a.payload["robber_hex_id"]]
                     for a in legal if a.type in (Kind.MOVE_ROBBER, Kind.PLAY_KNIGHT)})
    return coords or None


def resolve(choice: Action, legal: list[Action]) -> tuple[Action, str | None]:
    """Enforce referee legality. Robber distance is cube distance with an id tie break."""
    if choice in legal:
        return choice, None
    same = [a for a in legal if a.type == choice.type]
    if same and choice.type in (Kind.MOVE_ROBBER, Kind.PLAY_KNIGHT):
        key = "hex_id" if choice.type == Kind.MOVE_ROBBER else "robber_hex_id"
        origin = TILES[choice.payload[key]]

        def rank(action):
            index = action.payload[key]
            return max(abs(x-y) for x, y in zip(origin, TILES[index])), index

        return min(same, key=rank), "robber_restricted"
    return (same or legal)[0], "rule_mismatch"
