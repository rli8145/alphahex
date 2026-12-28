"""Batched access to the fast 1v1 engine in native/duel.cpp (P6.2).

The engine follows the Colonist 1v1 rules used by VINCO, including
development cards before the roll and balanced dice. Games live in one numpy
structured array, so a position can be read, edited or stored directly.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np

DUEL_VERSION = 1
SOURCE = Path(__file__).resolve().parents[2] / "native" / "duel.cpp"
ACTIONS = 249
SETTLE, CITY, ROAD, ROBBER, ROLL, END, BUY, KNIGHT, ROADS, PLENTY, MONOPOLY, TRADE, DISCARD = (
    0, 54, 108, 180, 199, 200, 201, 202, 203, 204, 219, 224, 244)
PHASES = ("setup_settlement", "setup_road", "pre_roll", "main", "discard", "robber", "free_road", "over")
RESOURCES = ("LUMBER", "BRICK", "WOOL", "GRAIN", "ORE")
CARDS = ("KNIGHT", "VICTORY_POINT", "ROAD_BUILDING", "YEAR_OF_PLENTY", "MONOPOLY")
PAIRS = [(a, b) for a in range(5) for b in range(a, 5)]

_i8 = np.int8
GAME = np.dtype([
    ("rng", np.uint64), ("tres", _i8, 19), ("tnum", _i8, 19), ("port", _i8, 54), ("robber", _i8), ("owner", _i8, 54),
    ("level", _i8, 54), ("road", _i8, 72), ("res", _i8, (2, 5)), ("held", _i8, (2, 5)), ("fresh", _i8, (2, 5)),
    ("played", _i8, (2, 5)), ("deck", _i8, 5), ("settle_left", _i8, 2), ("city_left", _i8, 2), ("road_left", _i8, 2),
    ("road_len", _i8, 2), ("lr", _i8), ("la", _i8), ("phase", _i8), ("cur", _i8), ("turn_seat", _i8), ("first", _i8),
    ("step", _i8), ("setup_node", _i8), ("free_roads", _i8), ("owe", _i8, 2), ("dev_used", _i8), ("rolled", _i8),
    ("robber_back", _i8), ("last_roll", _i8), ("winner", _i8), ("dice_left", _i8, 11), ("dice_cards", _i8),
    ("recent", _i8, 5), ("recent_n", _i8), ("streak_seat", _i8), ("streak_len", _i8), ("sevens", np.int16, 2),
    ("turn", np.int16), ("moves", np.int32)], align=True)


@lru_cache(1)
def topology():
    """Tile corners, edge ends and the ten port layouts in this repository's ids.

    The site spaces ports 3, 3, 4 coast edges apart and slides that ring to
    any of ten offsets. Layout 0 is the printed board's.
    """
    from catan_engine.board import create_standard_board, standard_geometry

    board = create_standard_board()
    tiles = np.array([board.hexes[t].node_ids for t in range(19)], np.int32)
    edges = np.array([(board.edges[e].node_a, board.edges[e].node_b) for e in range(72)], np.int32)
    corners = np.array(standard_geometry()[1])
    coast = [(e.node_a, e.node_b) for e in board.edges.values() if len(e.hex_ids) == 1]
    coast.sort(key=lambda e: np.arctan2(*(corners[e[0]] + corners[e[1]])[::-1]))
    printed = [(2, 3), (4, 5), (6, 12), (11, 17), (24, 30), (29, 35), (43, 48), (46, 51), (52, 53)]
    at = sorted(coast.index(e) for e in printed)
    ports = np.array([[coast[(i + k) % 30] for i in at] for k in range(10)], np.int32)
    return tiles, edges, ports


@lru_cache(1)
def symmetries() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The board's 12 rotations and reflections: images of every node, edge and tile, identity first."""
    from catan_engine.board import standard_geometry

    centres, corners = (np.array(x) for x in standard_geometry())
    tiles, edges, _ = topology()
    edge_id = {tuple(sorted(e)): i for i, e in enumerate(edges.tolist())}
    out = [], [], []
    for flip in (1, -1):
        for k in range(6):
            c, s = np.cos(k * np.pi / 3), np.sin(k * np.pi / 3)
            turn = np.array([[c, -s], [s, c]]) @ np.diag([flip, 1])
            node, tile = (np.argmin(((x @ turn.T)[:, None] - x[None]) ** 2 @ np.ones(2), 1) for x in (corners, centres))
            out[0].append(node)
            out[1].append([edge_id[tuple(sorted((node[a], node[b])))] for a, b in edges.tolist()])
            out[2].append(tile)
    return tuple(np.array(x, np.int64) for x in out)


def build() -> Path:
    """Compile the engine once per source revision into a per-user cache."""
    tag = hashlib.sha256(SOURCE.read_bytes()).hexdigest()[:16]
    cache = Path(os.environ.get("CATAN_NATIVE_CACHE", Path.home() / ".cache" / "catan-duel"))
    out = cache / f"duel-{tag}.{'dll' if os.name == 'nt' else 'so'}"
    if out.exists():
        return out
    compiler = os.environ.get("CATAN_CXX") or shutil.which("g++") or next(
        (p for p in ("C:/msys64/ucrt64/bin/g++.exe",) if Path(p).exists()), None)
    if compiler is None:
        raise RuntimeError("a C++17 compiler is required (set CATAN_CXX)")
    cache.mkdir(parents=True, exist_ok=True)
    temp = out.with_suffix(f".{os.getpid()}.tmp")
    env = dict(os.environ, PATH=str(Path(compiler).parent) + os.pathsep + os.environ.get("PATH", ""))
    flags = ["-static"] if os.name == "nt" else ["-fPIC", "-pthread"]
    subprocess.run([compiler, "-std=c++17", "-O3", "-march=native", "-shared", *flags, "-o", str(temp), str(SOURCE)],
                   check=True, env=env)
    os.replace(temp, out)
    return out


@lru_cache(1)
def library():
    lib = ctypes.CDLL(str(build()))
    if lib.duel_version() != DUEL_VERSION or lib.duel_size() != GAME.itemsize:
        raise RuntimeError("engine and wrapper layouts differ")
    lib.duel_random.restype = ctypes.c_longlong
    lib.duel_random.argtypes = [ctypes.c_uint64, ctypes.c_int, ctypes.c_int]
    lib.duel_topology(*[a.ctypes.data_as(ctypes.c_void_p) for a in topology()])
    return lib


def _p(a):
    return None if a is None else a.ctypes.data_as(ctypes.c_void_p)


@lru_cache(1)
def widths() -> tuple[int, ...]:
    """Features per node, edge, tile, player and position, then the number of actions."""
    out = np.zeros(6, np.int32)
    library().duel_widths(_p(out))
    return tuple(int(x) for x in out)


def new_games(seeds) -> np.ndarray:
    seeds = np.asarray(seeds, np.uint64)
    games = np.zeros(len(seeds), GAME)
    library().duel_reset(_p(games), _p(seeds), len(seeds))
    return games


def printed_ports(games) -> None:
    """Move each game's ports to layout 0, keeping their kinds in coast order."""
    layouts = topology()[2]
    for game in games:
        here = next(x for x in layouts if set(x.ravel().tolist()) == set(np.flatnonzero(game["port"]).tolist()))
        kinds = game["port"][here[:, 0]].copy()
        game["port"][:] = 0
        game["port"][layouts[0]] = kinds[:, None]


def step(games, actions, chance=None, threads=1) -> None:
    actions = np.ascontiguousarray(actions, np.int32)
    chance = None if chance is None else np.ascontiguousarray(chance, np.int32)
    library().duel_step(_p(games), _p(actions), _p(chance), len(games), threads)


def advance(games, cap=400, threads=1) -> None:
    """Play every forced move, stopping at a choice, the end of the game or the turn cap."""
    library().duel_advance(_p(games), len(games), cap, threads)


def follow(games, actions, cap=400) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`step` then `advance`, with every way each roll, card draw or theft on the way could have gone.

    Returns positions, the index of the game each belongs to, and weights. For
    any function f of a position, summing weight * f over a game's positions
    gives its luck: f after what happened, less the average over the outcomes.
    The average luck is zero whatever f is.
    """
    actions = np.ascontiguousarray(actions, np.int32)
    room = 256 + 64 * len(games)
    while True:
        after, out = games.copy(), np.empty(room, GAME)
        owner, weight = np.empty(room, np.int32), np.empty(room, np.float64)
        n = library().duel_follow(_p(after), _p(actions), len(games), cap, _p(out), _p(owner), _p(weight), room)
        if n >= 0:
            games[:] = after
            return out[:n], owner[:n], weight[:n]
        room *= 4


def legal(games, threads=1) -> np.ndarray:
    mask = np.empty((len(games), ACTIONS), np.uint8)
    library().duel_legal(_p(games), _p(mask), len(games), threads)
    return mask


class Buffers:
    """Reusable feature arrays for up to `size` positions."""

    def __init__(self, size: int):
        n, e, t, p, g, _ = widths()
        self.nodes, self.edges = np.empty((size, 54, n), np.float32), np.empty((size, 72, e), np.float32)
        self.tiles, self.players = np.empty((size, 19, t), np.float32), np.empty((size, 2, p), np.float32)
        self.glob = np.empty((size, g), np.float32)

    def encode(self, games, seats=None, threads=1) -> tuple[np.ndarray, ...]:
        n = len(games)
        seats = None if seats is None else np.ascontiguousarray(seats, np.int32)
        arrays = self.nodes, self.edges, self.tiles, self.players, self.glob
        library().duel_encode(_p(games), _p(seats), *map(_p, arrays), n, threads)
        return tuple(a[:n] for a in arrays)


def info(games) -> np.ndarray:
    """Columns: current seat, phase, winner, turn, public VP of each seat, total VP of each seat."""
    out = np.empty((len(games), 8), np.int32)
    library().duel_info(_p(games), _p(out), len(games))
    return out


def odds(game, seat: int) -> np.ndarray:
    out = np.empty(11, np.float64)
    library().duel_odds(_p(game), int(seat), _p(out))
    return out


def random_play(seed: int, games: int, cap: int = 5000) -> int:
    return int(library().duel_random(seed, games, cap))
