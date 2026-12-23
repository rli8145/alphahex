"""Play our agents against distributed cognition's VINCO on catan.dcog.com (P5.4).

Permission: distributed cognition agreed on 2026-12-21 to a benchmark of
about 50-100 games, played one at a time and never in parallel. Keep to that.

The site sends a full view on every request: board, both public player
records, our hand, the legal moves and the move log. VINCO's resource
types are hidden from us; only its total is shown. We rebuild VINCO's hand
from the per-seat resource deltas in the log and keep a belief over the
few events whose deltas are hidden (its Year of Plenty, its discards and
robber steals). At each of our decisions we build a fresh engine snapshot
from the view, ask our agent, and translate its action into site moves.
"""

from __future__ import annotations

import http.cookiejar
import itertools
import json
import math
import random
import time
import urllib.error
import urllib.request
import uuid
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter

from catan_engine.actions import Action, ActionType as K, Phase
from catan_engine.board import Board, Hex, Node, Port, create_standard_board, standard_geometry
from catan_engine.dev_cards import DevCard, default_dev_card_deck, normalize_dev_cards
from catan_engine.observation import create_observation
from catan_engine.resources import HexType, Resource
from catan_engine.rules import get_legal_actions
from catan_engine.state import ChanceCounters, GameConfig, GameState, PlayerState

VINCO_VERSION = 1
BASE = "https://catan.dcog.com"
USER_AGENT = "catan-benchmark-client/1"
# The site's index orders.
RESOURCES = (Resource.BRICK, Resource.LUMBER, Resource.WOOL, Resource.GRAIN, Resource.ORE)
DEVS = (DevCard.KNIGHT, DevCard.VICTORY_POINT, DevCard.ROAD_BUILDING, DevCard.YEAR_OF_PLENTY, DevCard.MONOPOLY)
HEX_TYPES = {0: HexType.BRICK, 1: HexType.LUMBER, 2: HexType.WOOL, 3: HexType.GRAIN, 4: HexType.ORE,
             None: HexType.DESERT}
# The full rule set seen on 2026-12-21. Any change stops the client.
RULES = {"avoid_adjacent_red": True, "bank_visible": False, "dice_profile": "colonist_public_2024",
         "discard_limit": 9, "friendly_robber": True, "friendly_robber_min_public_vp": 3,
         "name": "colonist-1v1-public-2024", "shortage_policy": "all_or_none", "victory_points": 15}
SQRT3 = math.sqrt(3)


class BridgeError(RuntimeError):
    """The site and our engine disagree in a way the bridge cannot reconcile."""


# --- Board ------------------------------------------------------------------------------


@dataclass(frozen=True)
class Topology:
    """Site index -> engine id for hexes, nodes and edges, found by geometry."""

    hexes: tuple[int, ...]
    nodes: tuple[int, ...]
    edges: tuple[int, ...]

    @classmethod
    def from_board(cls, board: dict) -> Topology:
        centers, corners = standard_geometry()

        def key(p, sx=SQRT3 / 2, sy=.5):
            return round(p[0] * sx, 3), round(p[1] * sy, 3)

        ours_h = {(round(x, 3), round(y, 3)): i for i, (x, y) in enumerate(centers)}
        ours_n = {(round(x, 3), round(y, 3)): i for i, (x, y) in enumerate(corners)}
        try:
            hexes = tuple(ours_h[key(p)] for p in board["hex_positions"])
            nodes = tuple(ours_n[key(p)] for p in board["node_positions"])
        except KeyError:
            raise BridgeError("site geometry does not match the standard board") from None
        standard = create_standard_board()
        by_nodes = {frozenset((e.node_a, e.node_b)): e.id for e in standard.edges.values()}
        try:
            edges = tuple(by_nodes[frozenset((nodes[a], nodes[b]))] for a, b in board["edge_nodes"])
        except KeyError:
            raise BridgeError("site edge is not a standard edge") from None
        if sorted(hexes) != list(range(19)) or sorted(nodes) != list(range(54)) or sorted(edges) != list(range(72)):
            raise BridgeError("site topology is not a bijection")
        for i, corner_ids in enumerate(board["hex_nodes"]):
            if {nodes[n] for n in corner_ids} != set(standard.hexes[hexes[i]].node_ids):
                raise BridgeError("hex incidence differs")
        return cls(hexes, nodes, edges)

    def inverse(self, table: str) -> dict[int, int]:
        return {ours: site for site, ours in enumerate(getattr(self, table))}


def build_board(board: dict, topo: Topology) -> Board:
    standard = create_standard_board()
    hexes = {}
    for i, resource in enumerate(board["resources"]):
        ours = topo.hexes[i]
        kind = HEX_TYPES[resource]
        number = None if kind == HexType.DESERT else int(board["numbers"][i])
        hexes[ours] = Hex(id=ours, hex_type=kind, number_token=number, node_ids=standard.hexes[ours].node_ids)
    ports = {}
    for port in board["ports"]:
        if port["resource"] is None:
            check = port["ratio"] == 3
            value = Port("generic", None, 3)
        else:
            check = port["ratio"] == 2
            value = Port("resource", RESOURCES[port["resource"]], 2)
        if not check or len(port["nodes"]) != 2:
            raise BridgeError("unexpected port")
        for n in port["nodes"]:
            ports[topo.nodes[n]] = value
    nodes = {i: Node(id=i, hex_ids=n.hex_ids, edge_ids=n.edge_ids, port=ports.get(i)) for i, n in standard.nodes.items()}
    # Not Board.validate(): it also enforces our own generator's rules (no
    # matching numbers side by side, robber on the desert), which site boards
    # and mid-game positions need not meet. Check the standard pieces instead.
    if (Counter(h.hex_type for h in hexes.values()) != Counter(h.hex_type for h in standard.hexes.values())
            or Counter(h.number_token for h in hexes.values()) != Counter(h.number_token for h in standard.hexes.values())
            or len(ports) != 18):
        raise BridgeError("site board does not use the standard tiles, numbers and ports")
    return Board(hexes=hexes, nodes=nodes, edges=standard.edges, robber_hex_id=topo.hexes[board["robber"]])


# --- VINCO's hidden hand ---------------------------------------------------------------


def _multisets(total: int, limits: tuple[int, ...]):
    """All 5-tuples with the given sum and each entry within its limit."""
    for a in range(min(total, limits[0]) + 1):
        for b in range(min(total - a, limits[1]) + 1):
            for c in range(min(total - a - b, limits[2]) + 1):
                for d in range(min(total - a - b - c, limits[3]) + 1):
                    e = total - a - b - c - d
                    if e <= limits[4]:
                        yield (a, b, c, d, e)


@dataclass
class HandBelief:
    """Weighted hypotheses over VINCO's hand, in the site's resource order.

    Every hypothesis has the same total. Weights are uniform over the ways
    each hidden event could have happened, which is a simple, explicit prior.
    """

    hands: dict[tuple[int, ...], float] = field(default_factory=lambda: {(0,) * 5: 1.})
    resets: int = 0

    @property
    def total(self) -> int:
        return sum(next(iter(self.hands)))

    def _set(self, hands):
        merged = Counter()
        for hand, weight in hands:
            merged[hand] += weight
        if not merged:
            raise BridgeError("no hand is consistent with VINCO's visible moves")
        scale = sum(merged.values())
        self.hands = {h: w / scale for h, w in merged.items()}

    def add(self, delta):
        self._set((tuple(a + b for a, b in zip(h, delta)), w) for h, w in self.hands.items()
                  if all(a + b >= 0 for a, b in zip(h, delta)))

    def gain_unknown(self, count, bank_limit=(19,) * 5):
        self._set((tuple(a + b for a, b in zip(h, extra)), w)
                  for h, w in self.hands.items() for extra in _multisets(count, bank_limit))

    def lose_unknown(self, count):
        self._set((tuple(a - b for a, b in zip(h, lost)), w)
                  for h, w in self.hands.items() for lost in _multisets(count, h))

    def take(self, resource):
        """We stole one card of `resource` from VINCO: weight each hand by how many it holds."""
        self._set((tuple(n - (i == resource) for i, n in enumerate(h)), w * h[resource])
                  for h, w in self.hands.items() if h[resource] > 0)

    def reset(self, total, limits):
        """Last resort when the site's total contradicts every hypothesis."""
        self.resets += 1
        self._set(((h, 1.) for h in _multisets(total, limits)))

    def bank(self, mine, empty, stocked):
        """Condition on which resources the bank can still pay out. Every card is in a hand or the bank."""
        def fits(h):
            return (all(h[r] + mine[r] == 19 for r in empty) and all(h[r] + mine[r] < 19 for r in stocked))
        if all(map(fits, self.hands)):
            return
        kept = [(h, w) for h, w in self.hands.items() if fits(h)]
        if not kept:
            self.resets += 1
            kept = [(h, 1.) for h in _multisets(self.total, tuple(19 - m for m in mine)) if fits(h)]
        if kept:
            self._set(kept)

    def best(self, rng=None):
        top = max(self.hands.values())
        ties = sorted(h for h, w in self.hands.items() if w >= top * (1 - 1e-9))
        return ties[0] if rng is None or len(ties) == 1 else ties[rng.randrange(len(ties))]


# --- Game history -----------------------------------------------------------------------


@dataclass
class Tracker:
    """Everything the view does not carry but a snapshot needs, from the complete event stream."""

    human: int
    starting_player: int | None = None
    revision: int = 0
    turn: int = 1
    turn_owner: int | None = None
    played: list[Counter] = field(default_factory=lambda: [Counter(), Counter()])
    played_this_turn: list[bool] = field(default_factory=lambda: [False, False])
    last_settlement: list[int | None] = field(default_factory=lambda: [None, None])
    rolls: int = 0
    steals: int = 0
    draws: int = 0
    belief: HandBelief = field(default_factory=HandBelief)
    hand: tuple[int, ...] = (0,) * 5
    free_roads: int = 0

    @property
    def vinco(self) -> int:
        return 1 - self.human

    def absorb(self, view: dict, events: list[dict]) -> None:
        """Apply new log entries in revision order, then reconcile with the view's totals."""
        unique = {e["revision"]: e for e in events if "revision" in e and e["revision"] > self.revision}
        fresh = [unique[r] for r in sorted(unique)]
        if fresh and fresh[0]["revision"] != self.revision + 1:
            raise BridgeError(f"event gap after revision {self.revision}")
        for a, b in zip(fresh, fresh[1:]):
            if b["revision"] != a["revision"] + 1:
                raise BridgeError("event gap")
        mine = self.human
        hand = tuple(view["players"][mine]["resource_hand"])
        visible = [0] * 5
        for e in fresh:
            d = (e.get("deltas") or [None, None])[mine]
            if d:
                visible = [a + b for a, b in zip(visible, d)]
        # Our only hidden changes are robber steals, by us or from us.
        residual = [now - before - seen for now, before, seen in zip(hand, self.hand, visible)]
        stolen = [r for r, n in enumerate(residual) for _ in range(-n) if n < 0]
        taken = [r for r, n in enumerate(residual) for _ in range(n) if n > 0]
        # The order of several steals in one batch is unknown. Credit all of
        # VINCO's at its first steal (an early gain never blocks a later
        # spend) and charge all of ours at our last one.
        robbers = [i for i, e in enumerate(fresh) if e["kind"] == "move_robber"]
        first_v = next((i for i in robbers if fresh[i]["seat"] == self.vinco), None)
        last_us = next((i for i in reversed(robbers) if fresh[i]["seat"] == mine), None)
        if (stolen and first_v is None) or (taken and last_us is None):
            raise BridgeError("unexplained change in our hand")
        for i, e in enumerate(fresh):
            self._event(e)
            if i == first_v and stolen:
                gain = [0] * 5
                for r in stolen:
                    gain[r] += 1
                self.belief.add(gain)
            if i == last_us:
                for r in taken:
                    self.belief.take(r)
        self.hand = hand
        total = view["players"][self.vinco]["resources"]
        if self.belief.total != total:
            limits = tuple(19 - h for h in hand)
            self.belief.reset(total, limits)

    def observe_bank(self, view: dict) -> None:
        """The legal trades reveal an empty bank pile, which the site does not show directly."""
        trades = [a["args"] for a in view.get("actions", []) if a["kind"] == "bank_trade"]
        if trades:
            stocked = {receive for _, receive in trades}
            gives = {give for give, _ in trades}
            empty = {r for r in range(5) if r not in stocked and gives - {r}}
            self.belief.bank(self.hand, empty, stocked)

    def _event(self, e):
        seat, kind = e["seat"], e["kind"]
        self.revision = e["revision"]
        if self.starting_player is None:
            self.starting_player = seat
        if self.turn_owner is None:
            self.turn_owner = seat
        deltas = e.get("deltas")
        v = self.vinco
        if deltas and deltas[v] is not None:
            self.belief.add(deltas[v])
        if kind == "build_settlement":
            self.last_settlement[seat] = e["args"][0]
        elif kind == "build_road" and seat == self.human and self.free_roads:
            self.free_roads -= 1
        elif kind == "roll":
            self.rolls += 1
        elif kind == "buy_dev":
            self.draws += 1
        elif kind in ("play_knight", "play_road_building", "play_year_of_plenty", "play_monopoly"):
            self.played_this_turn[seat] = True
            if kind != "play_knight":
                self.played[seat][kind] += 1
            if kind == "play_road_building" and seat == self.human:
                self.free_roads = 2
            if kind == "play_year_of_plenty" and seat == v and (not deltas or deltas[v] is None):
                self.belief.gain_unknown(2, tuple(19 - h for h in self.hand))
        elif kind == "discard" and seat == v and (not deltas or deltas[v] is None):
            self.belief.lose_unknown(self.belief.total // 2)
        elif kind == "move_robber":
            self.steals += 1
        elif kind == "end_turn":
            self.turn += 1
            self.played_this_turn = [False, False]
            self.turn_owner = 1 - seat
            self.free_roads = 0


# --- Snapshot ------------------------------------------------------------------------------

_START = Counter(default_dev_card_deck())


def snapshot(view: dict, tracker: Tracker, topo: Topology, rng: random.Random) -> GameState:
    """An engine state equal to the view from our seat. VINCO's hidden cards are a consistent sample."""
    me, v = tracker.human, tracker.vinco
    board = build_board(view["board"], topo)
    site = view["board"]
    players = [PlayerState(), PlayerState()]
    for node, owner in enumerate(site["buildings"]):
        if owner >= 0:
            (players[owner].cities if site["levels"][node] == 2 else players[owner].settlements).add(topo.nodes[node])
    for edge, owner in enumerate(site["roads"]):
        if owner >= 0:
            players[owner].roads.add(topo.edges[edge])
    for seat, p in enumerate(players):
        p.roads_remaining = 15 - len(p.roads)
        p.settlements_remaining = 5 - len(p.settlements)
        p.cities_remaining = 4 - len(p.cities)
        p.played_knights = int(view["players"][seat]["knights"])
        p.played_dev_card_this_turn = tracker.played_this_turn[seat]
        p.played_dev_cards_before_log = {
            DevCard.ROAD_BUILDING: tracker.played[seat]["play_road_building"],
            DevCard.YEAR_OF_PLENTY: tracker.played[seat]["play_year_of_plenty"],
            DevCard.MONOPOLY: tracker.played[seat]["play_monopoly"],
        }
    players[me].resources = {r: int(n) for r, n in zip(RESOURCES, view["players"][me]["resource_hand"])}
    players[v].resources = {r: int(n) for r, n in zip(RESOURCES, tracker.belief.best(rng))}
    players[me].dev_cards = normalize_dev_cards({d: int(n) for d, n in zip(DEVS, view["dev_old"])})
    players[me].new_dev_cards = normalize_dev_cards({d: int(n) for d, n in zip(DEVS, view["dev_new"])})
    # Unseen cards: neither ours nor publicly played. VINCO holds some, the deck the rest.
    unseen = Counter(_START)
    unseen.subtract(players[me].dev_cards)
    unseen.subtract(players[me].new_dev_cards)
    for p in players:
        unseen[DevCard.KNIGHT] -= p.played_knights
        for card, n in p.played_dev_cards_before_log.items():
            unseen[card] -= n
    if any(n < 0 for n in unseen.values()):
        raise BridgeError("more development cards seen than exist")
    pool = [card for card in DevCard for _ in range(unseen[card])]
    rng.shuffle(pool)
    # Prefer non-VP cards for VINCO's sample, so a sample never ends the game.
    pool.sort(key=lambda card: card == DevCard.VICTORY_POINT)
    held = int(view["players"][v]["dev_cards"])
    if held > len(pool):
        raise BridgeError("VINCO holds more cards than are unseen")
    players[v].dev_cards = normalize_dev_cards(dict(Counter(pool[:held])))
    deck = pool[held:]
    rng.shuffle(deck)
    phase, step, setup_node, discards, robber_player, dice = _phase(view, tracker, players)
    if tracker.starting_player is None:
        if not view["phase"].startswith("setup"):
            raise BridgeError("starting player unknown outside setup")
        tracker.starting_player = me  # nothing has been played, so we move first
    state = GameState(
        board=board, config=GameConfig(target_vp=15, starting_player=tracker.starting_player),
        players=players, current_player=me, phase=phase, turn_number=tracker.turn, setup_step=step,
        dice_roll=dice, pending_discards=discards, pending_robber_player=robber_player, legal_steal_targets=[],
        longest_road_owner=next((s for s, p in enumerate(view["players"]) if p["longest_road"]), None),
        largest_army_owner=next((s for s, p in enumerate(view["players"]) if p["largest_army"]), None),
        winner=None, dev_card_deck=deck, action_log=[], rng_seed=0, pending_setup_node=setup_node,
        chance_counters=ChanceCounters(roll=tracker.rolls, steal=tracker.steals, draw=tracker.draws),
        pending_road_building=tracker.free_roads if view["phase"] == "free_road" else 0,
    )
    return state


def _phase(view, tracker, players):
    phase = view["phase"]
    me = tracker.human
    placed = sum(len(p.settlements) + len(p.cities) for p in players)
    if phase == "setup_settlement":
        return Phase.SETUP_SETTLEMENT, 2 * placed, None, set(), None, None
    if phase == "setup_road":
        node = tracker.last_settlement[me]
        if node is None:
            raise BridgeError("setup road without our settlement")
        return Phase.SETUP_ROAD, 2 * placed - 1, None, set(), None, None
    if phase == "pre_roll":
        return Phase.ROLL, 8, None, set(), None, None
    if phase == "main":
        return Phase.MAIN, 8, None, set(), None, view["last_roll"]
    if phase == "robber":
        return Phase.MOVE_ROBBER, 8, None, set(), me, 7
    if phase == "free_road":
        if not tracker.free_roads:
            raise BridgeError("free road without our Road Building")
        return Phase.MAIN, 8, None, set(), None, view["last_roll"]
    if phase == "discard":
        # Only our own discard is ours to choose. Listing the opponent's too would offer its bundles.
        return Phase.DISCARD, 8, None, {me}, tracker.turn_owner, 7
    raise BridgeError(f"unsupported decision phase {phase}")


def fix_setup_node(state: GameState, view: dict, tracker: Tracker, topo: Topology) -> GameState:
    if state.phase == Phase.SETUP_ROAD:
        state.pending_setup_node = topo.nodes[tracker.last_settlement[tracker.human]]
    return state


# --- Actions ---------------------------------------------------------------------------------


def remote_key(kind, args):
    return kind, tuple(args or ())


def site_steps(action: Action, topo: Topology) -> list[tuple[str, list]]:
    """Our action as the site's moves. Compound plays become a play followed by its placements."""
    node, edge, hexes = topo.inverse("nodes"), topo.inverse("edges"), topo.inverse("hexes")
    p = action.payload
    t = action.type
    res = {r: i for i, r in enumerate(RESOURCES)}
    if t in (K.PLACE_SETTLEMENT, K.BUILD_SETTLEMENT):
        return [("build_settlement", [node[p["node_id"]]])]
    if t in (K.PLACE_ROAD, K.BUILD_ROAD):
        return [("build_road", [edge[p["edge_id"]]])]
    if t == K.BUILD_CITY:
        return [("build_city", [node[p["node_id"]]])]
    if t == K.ROLL_DICE:
        return [("roll", [])]
    if t == K.END_TURN:
        return [("end_turn", [])]
    if t == K.BUY_DEV_CARD:
        return [("buy_dev", [])]
    if t == K.MOVE_ROBBER:
        return [("move_robber", [hexes[p["hex_id"]]])]
    if t == K.MARITIME_TRADE:
        return [("bank_trade", [res[Resource[p["give"]]], res[Resource[p["receive"]]]])]
    if t == K.DISCARD:
        counts = [0] * 5
        for name, n in p["resources"].items():
            counts[res[Resource[name]]] += int(n)
        return [("discard", counts)]
    if t == K.PLAY_KNIGHT:
        return [("play_knight", []), ("move_robber", [hexes[p["robber_hex_id"]]])]
    if t == K.PLAY_ROAD_BUILDING:
        return [("play_road_building", [])] + [("build_road", [edge[e]]) for e in p["edge_ids"]]
    if t == K.PLAY_MONOPOLY:
        return [("play_monopoly", [res[Resource[p["resource"]]]])]
    if t == K.PLAY_YEAR_OF_PLENTY:
        return [("play_year_of_plenty", sorted(res[Resource[r]] for r in p["resources"]))]
    raise BridgeError(f"no site move for {t}")


def match_remote(kind, args, actions):
    """The site's legal move equal to ours. Year of Plenty compares as a multiset."""
    for a in actions:
        if a["kind"] != kind:
            continue
        if list(a["args"]) == list(args):
            return a
        if kind == "play_year_of_plenty" and sorted(a["args"]) == sorted(args):
            return a
    return None


def legality_diff(state: GameState, view: dict, topo: Topology) -> dict:
    """Compare the first site step of each of our legal actions with the site's legal moves."""
    if view["phase"] == "discard":
        return {}
    ours = set()
    for action in get_legal_actions(state):
        kind, args = site_steps(action, topo)[0]
        ours.add(remote_key(kind, sorted(args) if kind == "play_year_of_plenty" else args))
    theirs = {remote_key(a["kind"], sorted(a["args"]) if a["kind"] == "play_year_of_plenty" else a["args"])
              for a in view["actions"]}
    return {"ours_only": sorted(map(str, ours - theirs))[:20], "site_only": sorted(map(str, theirs - ours))[:20]} \
        if ours != theirs else {}


# --- HTTP client -----------------------------------------------------------------------------


class Client:
    """One guest session. Requests are serial; a failed move is retried with the same commandId."""

    def __init__(self, folder: Path, *, base=BASE, pause_s=0.25):
        folder.mkdir(parents=True, exist_ok=True)
        self.jar = http.cookiejar.MozillaCookieJar(str(folder / "cookies.txt"))
        if (folder / "cookies.txt").exists():
            self.jar.load(ignore_discard=True, ignore_expires=True)
        self.opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(self.jar))
        self.base, self.visit, self.pause_s = base, str(uuid.uuid4()), pause_s
        self.log = (folder / "http.jsonl").open("a", encoding="utf-8")

    def call(self, path, body=None, *, retries=6):
        headers = {"User-Agent": USER_AGENT, "X-Catan-Visit": self.visit, "Origin": self.base,
                   "Referer": self.base + "/"}
        data = None
        if body is not None:
            headers["Content-Type"] = "application/json"
            data = json.dumps(body).encode()
        for attempt in range(retries):
            time.sleep(self.pause_s)
            request = urllib.request.Request(self.base + path, data=data, headers=headers,
                                             method="POST" if body is not None else "GET")
            try:
                with self.opener.open(request, timeout=90) as response:
                    result = json.loads(response.read())
                status = 200
            except urllib.error.HTTPError as exc:
                status = exc.code
                try:
                    result = json.loads(exc.read())
                except ValueError:
                    result = None
                if not isinstance(result, dict):
                    result = {"error": "non-object error body"}
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                status, result = None, {"error": type(exc).__name__}
            self.jar.save(ignore_discard=True, ignore_expires=True)
            self.log.write(json.dumps({"t": time.time(), "path": path, "body": body, "status": status,
                                       "response": result}) + "\n")
            self.log.flush()
            if status == 200:
                return result
            if status is not None and 400 <= status < 500 and status != 429:
                raise BridgeError(f"site refused {path}: {status} {result.get('code') or result.get('error')}")
            time.sleep(min(60, 2 ** attempt))
        raise BridgeError(f"site unavailable for {path}")

    def session(self):
        return self.call("/api/session")

    def create(self):
        return self.call("/api/games", {"commandId": str(uuid.uuid4())})

    def get(self, game_id):
        return self.call(f"/api/games/{game_id}")

    def act(self, game_id, revision, kind, args):
        return self.call(f"/api/games/{game_id}/actions",
                         {"revision": revision, "commandId": str(uuid.uuid4()), "action": {"kind": kind, "args": args}})


# --- One game ---------------------------------------------------------------------------------


def our_turn(view) -> bool:
    if view.get("winner") is not None or view.get("thinking") or view.get("phase") == "terminal":
        return False
    if view.get("decision_player") != view.get("human"):
        return False
    return bool(view.get("actions")) or (view.get("phase") == "discard" and view.get("discard_required"))


def play(client: Client, agent, *, deadline_s: float, seed: int, record: Path, poll_s=1.0,
         max_decisions=2000) -> dict:
    """Play one full game. Writes one JSON line per decision and per site response to `record`."""
    out = record.open("a", encoding="utf-8")

    def note(**fields):
        out.write(json.dumps(fields, default=str) + "\n")
        out.flush()

    client.session()
    match = client.create()
    game_id = match["id"]
    view = match["view"]
    if view["rules"] != RULES:
        raise BridgeError(f"site rules changed: {view['rules']}")
    topo = Topology.from_board(view["board"])
    tracker = Tracker(human=view["human"])
    agent.reset(view["human"])
    rng = random.Random(seed)
    note(kind="start", game_id=game_id, human=view["human"], rules=view["rules"], board=view["board"],
         agent=agent.describe(), seed=seed, version=VINCO_VERSION)
    stats = Counter()
    for _ in range(max_decisions):
        tracker.absorb(view, match.get("events", []) + view.get("log", []))
        if match.get("status") != "active" or view.get("winner") is not None or view.get("phase") == "terminal":
            break
        if not our_turn(view):
            time.sleep(poll_s)
            match = client.get(game_id)
            view = match["view"]
            continue
        tracker.observe_bank(view)
        state = fix_setup_node(snapshot(view, tracker, topo, rng), view, tracker, topo)
        diff = legality_diff(state, view, topo)
        if diff:
            stats["legality_mismatch"] += 1
        legal = get_legal_actions(state)
        observation = create_observation(state, tracker.human)
        start = perf_counter()
        action = agent.choose_action(observation, legal, rng, deadline=start + deadline_s)
        latency = perf_counter() - start
        steps = site_steps(action, topo)
        note(kind="decision", revision=view["revision"], phase=view["phase"], action=action.to_dict(),
             steps=steps, latency_s=latency, diff=diff, belief=len(tracker.belief.hands),
             belief_resets=tracker.belief.resets, telemetry=agent.last_decision_info())
        for index, (kind, args) in enumerate(steps):
            if index:
                # Follow-up prompts (robber after a Knight, free roads) arrive in the next view.
                # A play that wins ends the game before its prompt.
                if not our_turn(view):
                    stats["followup_skipped_game_over" if view.get("winner") is not None else "followup_skipped"] += 1
                    break
                if kind == "build_road" and view["phase"] != "free_road":
                    stats["dropped_free_road"] += 1
                    break
            if kind == "discard":
                if sum(args) != view["discard_required"] or any(a > h for a, h in zip(args, view["players"][tracker.human]["resource_hand"])):
                    raise BridgeError("discard does not match the site's requirement")
            else:
                remote = match_remote(kind, args, view["actions"])
                if remote is None:
                    # Never send a different move silently: the game is excluded and reported.
                    note(kind="untranslatable", wanted=[kind, args], phase=view["phase"],
                         site=[[a["kind"], a["args"]] for a in view["actions"]][:40])
                    raise BridgeError(f"site does not offer {kind} {args}")
                args = remote["args"]
            match = client.act(game_id, view["revision"], kind, args)
            view = match["view"]
            tracker.absorb(view, match.get("events", []) + view.get("log", []))
        stats["decisions"] += 1
    else:
        raise BridgeError("decision limit reached")
    final = client.get(game_id) if match.get("status") == "active" else match
    result = next((e for e in final.get("events", []) if e.get("event") == "result"), None)
    summary = dict(kind="result", game_id=game_id, human=tracker.human, status=final.get("status"),
                   winner=final["view"].get("winner"), result=result,
                   players=final["view"]["players"], stats=dict(stats), belief_resets=tracker.belief.resets)
    note(**summary)
    out.close()
    return summary


# --- Match runner ------------------------------------------------------------------------------

# Agreed with distributed cognition: about 50-100 games in total, one at a time.
GAME_BUDGET = 100


def budget_used(root: Path) -> int:
    path = root / "games_started.txt"
    return int(path.read_text()) if path.exists() else 0


def claim_game(root: Path) -> int:
    """Count a game against the agreed budget before it starts. Never decremented."""
    import os

    used = budget_used(root)
    if used >= GAME_BUDGET:
        raise BridgeError(f"agreed budget of {GAME_BUDGET} games used")
    temp = root / "games_started.tmp"
    temp.write_text(str(used + 1))
    os.replace(temp, root / "games_started.txt")
    return used + 1


class RunLock:
    """At most one client per budget root, so games never overlap. A crash releases the lock."""

    def __init__(self, root: Path):
        self.path = root / "client.lock"

    def __enter__(self):
        import os

        if not self.path.exists():
            self.path.write_bytes(b"1")
        self.file = self.path.open("r+b")
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self.file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.file, fcntl.LOCK_NB | fcntl.LOCK_EX)
        except OSError:
            self.file.close()
            raise BridgeError("another VINCO client is running") from None
        return self

    def __exit__(self, *exc):
        self.file.close()


def resign_stale(client: Client, folder: Path) -> None:
    """A game left active by a crash cannot be rebuilt exactly. Resign it and record that."""
    active = client.session().get("activeMatchId")
    if active:
        revision = client.get(active)["view"]["revision"]
        client.call(f"/api/games/{active}/resign", {"revision": revision, "commandId": str(uuid.uuid4())})
        with (folder / "results.jsonl").open("a", encoding="utf-8") as out:
            out.write(json.dumps({"kind": "abandoned", "game_id": active}) + "\n")


def main(argv=None):
    import argparse

    from catan_eval.agents import create_agent

    parser = argparse.ArgumentParser(description="Play our agent against VINCO, one game at a time.")
    parser.add_argument("--agent", required=True)
    parser.add_argument("--games", type=int, required=True, help="games to finish in this run folder")
    parser.add_argument("--deadline-s", type=float, required=True)
    parser.add_argument("--out", type=Path, required=True, help="run folder (results, records, cookies)")
    parser.add_argument("--root", type=Path, required=True,
                        help="absolute folder holding the game budget counter and the run lock")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if not 0 < args.deadline_s <= 15:
        parser.error("thinking time must be in (0, 15] seconds")
    if not args.root.is_absolute():
        parser.error("--root must be absolute so every run shares one budget")
    args.root.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    lock = RunLock(args.root).__enter__()
    client = Client(args.out)
    agent = create_agent(args.agent, allow_local_checkpoints=True)
    try:
        while True:
            done = [json.loads(line) for line in (args.out / "results.jsonl").open(encoding="utf-8")] \
                if (args.out / "results.jsonl").exists() else []
            finished = [r for r in done if r.get("kind") == "result"]
            if len(finished) >= args.games or (args.out / "STOP").exists():
                break
            if sum(r.get("kind") in ("error", "abandoned") for r in done) > 10:
                raise BridgeError("more than 10 excluded games: stop and review the client")
            resign_stale(client, args.out)
            number = claim_game(args.root)
            index = len(done)
            try:
                summary = play(client, agent, deadline_s=args.deadline_s, seed=args.seed + index,
                               record=args.out / f"game-{index:03d}.jsonl")
            except BridgeError as exc:
                # Excluded game: record it so the index and seed move on.
                summary = {"kind": "error", "error": str(exc)[:300], "status": "error", "stats": {}}
            summary["budget_index"] = number
            with (args.out / "results.jsonl").open("a", encoding="utf-8") as out:
                out.write(json.dumps(summary) + "\n")
            print(f"game {index}: {summary['status']} stats={summary['stats']}", flush=True)
    finally:
        close = getattr(agent, "close", None)
        if close:
            close()
        lock.__exit__()


if __name__ == "__main__":
    main()
