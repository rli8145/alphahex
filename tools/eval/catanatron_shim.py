"""Run only with the isolated external interpreter. One JSON object per line."""

from collections import Counter
from contextlib import redirect_stdout
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

# Gym 0.21 expects pre-3.12 dict-style entry_points(). We only use the
# feature library, so disable third-party Gym plugin discovery during import.
with patch("importlib.metadata.entry_points", return_value={}):
    import gym

import networkx as nx
from catanatron.game import Game
from catanatron.models.actions import generate_playable_actions
from catanatron.models.enums import ActionPrompt, ActionType as Kind, RESOURCES
from catanatron.models.map import (
    CatanMap, LandTile, NodeRef, Port, Water, PORT_DIRECTION_TO_NODEREFS, build_map,
)
from catanatron.models.player import Color, Player
from catanatron_experimental.machine_learning.players import minimax, tree_search_utils

PROTOCOL = 1
COLORS = (Color.RED, Color.BLUE)
CORNERS = list(NodeRef)[1:] + [NodeRef.NORTH]
PROMPTS = {
    "SETUP_SETTLEMENT": ActionPrompt.BUILD_INITIAL_SETTLEMENT,
    "SETUP_ROAD": ActionPrompt.BUILD_INITIAL_ROAD,
    "DISCARD": ActionPrompt.DISCARD,
    "MOVE_ROBBER": ActionPrompt.MOVE_ROBBER,
    "MAIN": ActionPrompt.PLAY_TURN,
    "ROLL": ActionPrompt.PLAY_TURN,
}
DEV = {
    Kind.PLAY_KNIGHT_CARD: "KNIGHT",
    Kind.PLAY_ROAD_BUILDING: "ROAD_BUILDING",
    Kind.PLAY_YEAR_OF_PLENTY: "YEAR_OF_PLENTY",
    Kind.PLAY_MONOPOLY: "MONOPOLY",
}


def make_map(data):
    tiles = build_map("BASE").tiles
    for coord, resource, number, nodes in data["tiles"]:
        tile = tiles[tuple(coord)]
        if [tile.nodes[ref] for ref in CORNERS] != nodes:
            raise ValueError("incompatible BASE topology")
        tile.resource, tile.number = resource, number

    # Rebuild the water ring too. AlphaHex randomizes port locations, not just types.
    ports = {tuple(edge): (i, resource) for i, (edge, resource) in enumerate(data["ports"])}
    for coord, tile in tiles.items():
        if isinstance(tile, LandTile):
            continue
        tiles[coord] = Water(tile.nodes, tile.edges)
        for direction, refs in PORT_DIRECTION_TO_NODEREFS.items():
            edge = tuple(sorted(tile.nodes[r] for r in refs))
            if edge in ports:
                index, resource = ports.pop(edge)
                tiles[coord] = Port(index, resource, direction, tile.nodes, tile.edges)
                break
    if ports:
        raise ValueError("unmapped port")
    return CatanMap.from_tiles(tiles)


def populate(state, seat, p, data):
    color = COLORS[seat]
    board = state.board
    pieces = state.buildings_by_color[color]
    pieces["SETTLEMENT"] = p["settlements"]
    pieces["CITY"] = p["cities"]
    pieces["ROAD"] = [tuple(e) for e in p["roads"]]
    for node in p["settlements"] + p["cities"]:
        board.build_settlement(color, node, initial_build_phase=True)
    for node in p["cities"]:
        board.build_city(color, node)

    # Replaying roads in id order would illegally join networks across a blocker.
    graph = nx.Graph()
    graph.add_nodes_from(p["settlements"] + p["cities"])
    for a, b in pieces["ROAD"]:
        board.roads[a, b] = board.roads[b, a] = color
        graph.add_edge(a, b)
    enemy = data["players"][1 - seat]
    graph.remove_nodes_from(enemy["settlements"] + enemy["cities"])
    board.connected_components[color] = list(nx.connected_components(graph))
    board.road_lengths[color] = p["length"]
    if p["road"]:
        board.road_color, board.road_length = color, p["length"]

    values = {
        "VICTORY_POINTS": p["vp"],
        "ACTUAL_VICTORY_POINTS": p["vp"] + p["old"]["VICTORY_POINT"] + p["new"]["VICTORY_POINT"],
        "HAS_ARMY": p["army"], "HAS_ROAD": p["road"], "LONGEST_ROAD_LENGTH": p["length"],
        "HAS_ROLLED": data["owner"] == seat and data["rolled"],
        "HAS_PLAYED_DEVELOPMENT_CARD_IN_TURN": p["played_this_turn"],
        "SETTLEMENTS_AVAILABLE": p["available"][0], "CITIES_AVAILABLE": p["available"][1],
        "ROADS_AVAILABLE": p["available"][2],
    }
    values.update({f"{r}_IN_HAND": n for r, n in p["resources"].items()})
    values.update({f"{d}_IN_HAND": n + p["new"][d] for d, n in p["old"].items()})
    values.update({f"PLAYED_{d}": n for d, n in p["played"].items()})
    state.player_state.update({f"P{seat}_{k}": v for k, v in values.items()})


def restore(data):
    players = [Player(color) for color in COLORS]
    game = Game(players, seed=data["seed"], vps_to_win=data["target"],
                discard_limit=data["limit"], catan_map=make_map(data))
    state = game.state
    # Game shuffles seating. Restore it before indexing any player fields.
    state.players, state.colors = players, COLORS
    state.color_to_index = {color: seat for seat, color in enumerate(COLORS)}
    state.resource_freqdeck = [data["bank"][r] for r in RESOURCES]
    state.development_listdeck = data["deck"]
    state.board.robber_coordinate = tuple(data["robber"])
    for seat, p in enumerate(data["players"]):
        populate(state, seat, p, data)
    phase = data["phase"]
    state.num_turns = data["turn"] - 1
    state.current_player_index = data["seat"]
    state.current_turn_index = data["owner"]
    state.current_prompt = PROMPTS[phase]
    state.is_initial_build_phase = phase.startswith("SETUP_")
    state.is_moving_knight = phase == "MOVE_ROBBER"
    state.is_discarding = phase == "DISCARD"
    if state.is_discarding:
        pending = data["discards"]
        if pending[0]["seat"] != data["seat"] or any(
            req["count"] != sum(data["players"][req["seat"]]["resources"].values()) // 2 for req in pending
        ):
            raise ValueError("invalid discard queue")
    state.free_roads_available = data["free_roads"]
    state.is_road_building = bool(state.free_roads_available)
    old = data["players"][data["seat"]]["old"]
    state.playable_actions = [
        a for a in generate_playable_actions(state)
        if a.action_type not in DEV or (phase == "MAIN" and old[DEV[a.action_type]])
    ]
    return game


def simple(action):
    value = action.value
    if action.action_type == Kind.MOVE_ROBBER:
        value = value[0]
    return [action.action_type.name, value]


def compound(game, action, choose=None):
    """Follow native prompts. With no chooser enumerate all native continuations for tests."""
    game = game.copy()
    game.execute(action)
    actions = game.state.playable_actions
    if choose:
        actions = [choose(game)]
    for move in actions:
        if move is None:
            raise ValueError("no native follow-up move")
        if action.action_type == Kind.PLAY_KNIGHT_CARD:
            coord, victim, _ = move.value
            yield [action.action_type.name, [coord, COLORS.index(victim) if victim else None]]
        else:
            child = game.copy()
            child.execute(move)
            if child.state.is_road_building:
                seconds = [choose(child)] if choose else child.state.playable_actions
                if seconds == [None]:
                    # The first free road already won the game and no native second road remains.
                    yield [action.action_type.name, [move.value]]
                for second in filter(None, seconds):
                    yield [action.action_type.name, [move.value, second.value]]
            else:
                yield [action.action_type.name, [move.value]]


def respond(request):
    if request["protocol"] != PROTOCOL:
        raise ValueError("unsupported protocol")
    game = restore(request["position"])
    actions = game.state.playable_actions
    if request.get("inspect"):
        moves = []
        for action in actions:
            if action.action_type in (Kind.PLAY_KNIGHT_CARD, Kind.PLAY_ROAD_BUILDING):
                moves.extend(compound(game, action))
            else:
                moves.append(simple(action))
        return {"moves": moves}
    if not actions and game.state.is_road_building:
        # 3.2.1 checks the paid cost even during a pending free placement.
        return {"no_native_road": True}

    color = game.state.current_color()
    player = (minimax.AlphaBetaPlayer(color, depth=request["depth"]) if request["player"] == "alphabeta"
              else minimax.ValueFunctionPlayer(color))

    allowed = request.get("robber")
    allowed = None if allowed is None else {tuple(coord) for coord in allowed}

    def choose(current):
        moves = current.state.playable_actions
        if allowed is not None:
            # The referee's friendly robber forbids some native targets. Upstream
            # search reads state.playable_actions, not its argument, so filter there.
            moves = [m for m in moves if m.action_type != Kind.MOVE_ROBBER or tuple(m.value[0]) in allowed] or moves
            current.state.playable_actions = moves
        if current.winning_color() is not None:
            # Upstream search returns None once the game is decided, e.g. on the
            # robber prompt after a winning Knight. The follow-up cannot change the result.
            return moves[0] if moves else None
        deadline = request["deadline"]
        # Upstream checks this at recursive entry, not during expansion. Both
        # processes read the same system-wide monotonic perf_counter clock on
        # this host (checked on Windows), so the parent's deadline is comparable.
        start = perf_counter()
        budget = minimax.MAX_SEARCH_TIME_SECS = 20 if deadline is None else max(0, (deadline - start) * .75)
        selected = player.decide(current, moves)
        if selected is None and perf_counter() - start >= budget:
            # Upstream returns no move when its clock expired before the root
            # search, even for a positive budget spent during setup or copying.
            raise TimeoutError("search budget exhausted")
        if selected not in moves:
            raise ValueError("player returned no native legal move")
        return selected

    action = choose(game)
    if action.action_type in (Kind.PLAY_KNIGHT_CARD, Kind.PLAY_ROAD_BUILDING):
        move = next(compound(game, action, choose))
    elif action.action_type == Kind.DISCARD:
        move = ["DISCARD", Counter(game.execute(action).value)]
    else:
        move = simple(action)
    return {"move": move}


def send(**fields):
    print(json.dumps({"protocol": PROTOCOL, **fields}), flush=True)


if __name__ == "__main__":
    if sys.flags.hash_randomization:
        # Upstream builds some action lists from sets of str and Enum values.
        send(error="hash randomization is on; start the shim with PYTHONHASHSEED=0")
        sys.exit(2)
    sources = b"".join(Path(m.__file__).read_bytes().replace(b"\r\n", b"\n")
                       for m in (minimax, tree_search_utils))
    send(core=version("catanatron"), features=version("catanatron-gym"),
         players=hashlib.sha256(sources).hexdigest())
    for line in sys.stdin:
        try:
            with redirect_stdout(sys.stderr):
                response = respond(json.loads(line))
            send(**response)
        except Exception as exc:
            send(error=f"{type(exc).__name__}: {exc}")
