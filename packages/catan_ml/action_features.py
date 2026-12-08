"""Observation-only inputs for scoring legal actions (T4.4).

Everything here reads the chooser's ``Observation`` and the action itself. There
is no simulator state, no sampling and no hidden information.

A model input is the row's *context* (``CONTEXT_NAMES``) followed by one
*component* vector (``COMPONENT_NAMES``). An action's logit is the sum of its
component scores (``ACTION_ENCODING_VERSION`` 1):

- Every action except the two below has one component.
- Road Building with two edges has two. The second is encoded with the first
  road already placed. The two engine orders of a pair are separate actions.
- A discard bundle has one component per resource: "discard k of this
  resource". Components don't see the other resources' counts, so the sum over
  all bundles factorizes and ``DiscardEncoding`` never lists the bundles.

``ACTION_FEATURE_VERSION`` covers the meaning of the inputs. The context names
carry the version of the T4.3 encoder they embed.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass

from catan_engine.actions import Action, ActionType
from catan_engine.observation import Observation
from catan_engine.resources import ALL_RESOURCES, HexType
from catan_engine.rules import CITY_COST, DEV_CARD_COST, ROAD_COST, SETTLEMENT_COST

from .checkpoint import ActionSchema, FeatureSchema, action_schema, feature_schema
from .observation_features import FEATURE_NAMES as OBSERVATION_FEATURE_NAMES
from .observation_features import FEATURE_SCHEMA_VERSION as OBSERVATION_FEATURE_VERSION
from .observation_features import extract_observation_features
from .policy_checkpoint import ACTION_ENCODING_VERSION, ACTION_FEATURE_VERSION
from .schema import ActionId, canonical_action_id

RESOURCES = tuple(resource.name for resource in ALL_RESOURCES)
_DEV_CARDS = ("KNIGHT", "VICTORY_POINT", "ROAD_BUILDING", "YEAR_OF_PLENTY", "MONOPOLY")
_HEX_TYPES = tuple(hex_type.name for hex_type in HexType)
_ACTION_TYPES = tuple(action_type.name for action_type in ActionType)
_COSTS = {
    name: {resource.name: amount for resource, amount in cost.items()}
    for name, cost in (
        ("road", ROAD_COST), ("settlement", SETTLEMENT_COST), ("city", CITY_COST), ("dev_card", DEV_CARD_COST),
    )
}
_BUILD_COSTS = {
    "BUILD_ROAD": "road", "BUILD_SETTLEMENT": "settlement", "BUILD_CITY": "city", "BUY_DEV_CARD": "dev_card",
}

NODE_NAMES = (
    "own_settlement", "own_city", "opponent_settlement", "opponent_city", "open_site",
    *(f"pips_{name.lower()}" for name in RESOURCES),
    "total_pips", "robbed_pips", "distinct_resources", "new_resources",
    "port_generic", *(f"port_{name.lower()}" for name in RESOURCES),
    "own_roads", "opponent_roads",
)
_EDGE_NAMES = (
    "own_road", "opponent_road",
    *(f"max_{name}" for name in NODE_NAMES),
    *(f"mean_{name}" for name in NODE_NAMES),
    "connected_ends", "new_site_pips", "next_site_pips", "next_site_count", "next_port",
)
HEX_NAMES = (
    *(f"type_{name.lower()}" for name in _HEX_TYPES),
    "pips", "has_robber", "own_weight", "opponent_weight", "own_pips", "opponent_pips",
)
_PAYLOAD_NAMES = (
    *(f"delta_{name.lower()}" for name in RESOURCES),
    *(f"after_{name.lower()}" for name in RESOURCES),
    *(f"can_afford_{name}" for name in _COSTS),
    "after_total",
    *(f"monopoly_{name.lower()}" for name in RESOURCES),
    "monopoly_take",
    "has_target", "target_cards",
    *(f"target_{name.lower()}" for name in RESOURCES),
    "road_count", "second_road",
)
_DISCARD_NAMES = (
    *(f"resource_{name.lower()}" for name in RESOURCES),
    "count", "kept", "held", "bundle_size", "hand_size",
    "kept_none", "kept_one", "kept_two", "kept_more", "discard_none",
)
COMPONENT_NAMES = (
    *(f"type_{name.lower()}" for name in _ACTION_TYPES),
    "has_node", *(f"node.{name}" for name in NODE_NAMES),
    "has_edge", *(f"edge.{name}" for name in _EDGE_NAMES),
    "has_hex", *(f"hex.{name}" for name in HEX_NAMES),
    *(f"payload.{name}" for name in _PAYLOAD_NAMES),
    *(f"discard.{name}" for name in _DISCARD_NAMES),
)
CONTEXT_NAMES = (
    *(f"observation_v{OBSERVATION_FEATURE_VERSION}.{name}" for name in OBSERVATION_FEATURE_NAMES),
    *(f"opponent_hand_{name.lower()}" for name in RESOURCES),
    *(f"bank_{name.lower()}" for name in RESOURCES),
    *(f"own_old_{name.lower()}" for name in _DEV_CARDS),
    *(f"own_new_{name.lower()}" for name in _DEV_CARDS),
    *(f"{seat}_{piece}_remaining" for seat in ("own", "opponent") for piece in ("roads", "settlements", "cities")),
    "pending_road_building", "pending_discard_count", "own_played_dev_card",
    "own_longest_road", "opponent_longest_road", "own_largest_army", "opponent_largest_army",
)


def scorer_feature_schema() -> FeatureSchema:
    names = (*CONTEXT_NAMES, *COMPONENT_NAMES)
    return feature_schema(names, version=ACTION_FEATURE_VERSION, source="observation")


def scorer_action_schema() -> ActionSchema:
    return action_schema("canonical_action_id", version=ACTION_ENCODING_VERSION)


def decode_action_id(action_id: ActionId) -> Action:
    """Rebuild the action named by a canonical ID (the inverse of canonical_action_id)."""
    name, seat, pairs = json.loads(action_id)
    payload = dict(pairs)
    if name == ActionType.DISCARD.name:
        payload["resources"] = dict(payload["resources"])
    return Action(ActionType[name], seat, payload)


def context_features(observation: Observation) -> list[float]:
    seat = observation["player_id"]
    own, opponent = observation["public_players"][seat], observation["public_players"][1 - seat]
    pending = next((item["count"] for item in observation["pending_discards"] if item["seat"] == seat), 0)
    road, army = observation["longest_road_owner"], observation["largest_army_owner"]
    return [
        *extract_observation_features(observation),
        *(observation["opponent_resources"][name] / 10 for name in RESOURCES),
        *(observation["bank_counts"][name] / 19 for name in RESOURCES),
        *(observation["own_dev_cards"][name] / 5 for name in _DEV_CARDS),
        *(observation["own_new_dev_cards"][name] / 5 for name in _DEV_CARDS),
        *(
            player[f"{piece}_remaining"] / limit
            for player in (own, opponent)
            for piece, limit in (("roads", 15), ("settlements", 5), ("cities", 4))
        ),
        observation["pending_road_building"] / 2,
        pending / 10,
        float(own["played_dev_card_this_turn"]),
        float(road == seat), float(road == 1 - seat), float(army == seat), float(army == 1 - seat),
    ]


def _pips(token: int | None) -> int:
    return 0 if token is None else 6 - abs(7 - token)


class BoardView:
    """Per-seat occupancy and static node values of one observation."""

    def __init__(self, observation: Observation) -> None:
        self.seat = observation["player_id"]
        board = observation["board"]
        self.nodes = {int(key): node for key, node in board["nodes"].items()}
        self.edges = {int(key): edge for key, edge in board["edges"].items()}
        self.hexes = {int(key): tile for key, tile in board["hexes"].items()}
        self.robber = observation["robber_hex_id"]
        own = observation["public_players"][self.seat]
        opponent = observation["public_players"][1 - self.seat]
        self.own_settlements, self.own_cities = set(own["settlements"]), set(own["cities"])
        self.opponent_settlements = set(opponent["settlements"])
        self.opponent_cities = set(opponent["cities"])
        self.own_roads, self.opponent_roads = set(own["roads"]), set(opponent["roads"])
        self.buildings = self.own_settlements | self.own_cities | self.opponent_settlements | self.opponent_cities
        self.neighbors = {
            node_id: tuple(
                edge["node_b"] if edge["node_a"] == node_id else edge["node_a"]
                for edge in (self.edges[edge_id] for edge_id in node["edge_ids"])
            )
            for node_id, node in self.nodes.items()
        }
        self.produced = {
            self.hexes[hex_id]["hex_type"]
            for node_id in self.own_settlements | self.own_cities
            for hex_id in self.nodes[node_id]["hex_ids"]
            if self.hexes[hex_id]["number_token"] is not None
        }
        self._node_cache: dict[int, list[float]] = {}

    def open_site(self, node_id: int) -> bool:
        return node_id not in self.buildings and not self.buildings.intersection(self.neighbors[node_id])

    def site_pips(self, node_id: int) -> int:
        return sum(_pips(self.hexes[hex_id]["number_token"]) for hex_id in self.nodes[node_id]["hex_ids"])

    def node_features(self, node_id: int) -> list[float]:
        if (cached := self._node_cache.get(node_id)) is not None:
            return cached
        node = self.nodes[node_id]
        production = dict.fromkeys(RESOURCES, 0)
        robbed = 0
        for hex_id in node["hex_ids"]:
            tile = self.hexes[hex_id]
            if tile["hex_type"] in production:
                production[tile["hex_type"]] += _pips(tile["number_token"])
                if hex_id == self.robber:
                    robbed += _pips(tile["number_token"])
        port = node["port"]
        resources = {name for name, pips in production.items() if pips}
        features = [
            float(node_id in self.own_settlements),
            float(node_id in self.own_cities),
            float(node_id in self.opponent_settlements),
            float(node_id in self.opponent_cities),
            float(self.open_site(node_id)),
            *(production[name] / 10 for name in RESOURCES),
            sum(production.values()) / 15,
            robbed / 10,
            len(resources) / 3,
            len(resources - self.produced) / 3,
            float(port is not None and port["kind"] == "generic"),
            *(float(port is not None and port["resource"] == name) for name in RESOURCES),
            len(self.own_roads.intersection(node["edge_ids"])) / 3,
            len(self.opponent_roads.intersection(node["edge_ids"])) / 3,
        ]
        self._node_cache[node_id] = features
        return features

    def edge_features(self, edge_id: int, placed: Sequence[int] = ()) -> list[float]:
        """Describe an edge, with ``placed`` counted as the seat's extra roads."""
        edge = self.edges[edge_id]
        ends = (edge["node_a"], edge["node_b"])
        roads = self.own_roads.union(placed)
        mine = self.own_settlements | self.own_cities
        connected = [
            node_id in mine or bool(roads.intersection(set(self.nodes[node_id]["edge_ids"]) - {edge_id}))
            for node_id in ends
        ]
        first, second = (self.node_features(node_id) for node_id in ends)
        new_sites = [
            self.site_pips(node_id)
            for node_id, linked in zip(ends, connected, strict=True)
            if not linked and self.open_site(node_id)
        ]
        # Sites one road beyond this edge, seen from the ends it newly reaches.
        beyond = {
            neighbor
            for node_id, linked in zip(ends, connected, strict=True) if not linked
            for neighbor in self.neighbors[node_id]
            if neighbor not in ends and self.open_site(neighbor)
        }
        return [
            float(edge_id in roads),
            float(edge_id in self.opponent_roads),
            *map(max, first, second),
            *((a + b) / 2 for a, b in zip(first, second, strict=True)),
            sum(connected) / 2,
            max(new_sites, default=0) / 15,
            max((self.site_pips(node_id) for node_id in beyond), default=0) / 15,
            len(beyond) / 4,
            float(any(self.nodes[node_id]["port"] is not None for node_id in beyond)),
        ]

    def hex_features(self, hex_id: int) -> list[float]:
        tile = self.hexes[hex_id]
        corners = tile["node_ids"]
        own = sum((node_id in self.own_settlements) + 2 * (node_id in self.own_cities) for node_id in corners)
        opponent = sum(
            (node_id in self.opponent_settlements) + 2 * (node_id in self.opponent_cities) for node_id in corners
        )
        pips = _pips(tile["number_token"])
        return [
            *(float(tile["hex_type"] == name) for name in _HEX_TYPES),
            pips / 5,
            float(hex_id == self.robber),
            own / 4,
            opponent / 4,
            own * pips / 10,
            opponent * pips / 10,
        ]


_NO_NODE = [0.0] * (1 + len(NODE_NAMES))
_NO_EDGE = [0.0] * (1 + len(_EDGE_NAMES))
_NO_HEX = [0.0] * (1 + len(HEX_NAMES))
_NO_PAYLOAD = [0.0] * len(_PAYLOAD_NAMES)
_NO_DISCARD = [0.0] * len(_DISCARD_NAMES)


def _payload_features(observation: Observation, action: Action, second_road: bool) -> list[float]:
    kind, payload = action.action_type.name, action.payload
    hand = observation["own_resources"]
    delta = dict.fromkeys(RESOURCES, 0)
    take = 0
    monopoly = payload.get("resource") if kind == "PLAY_MONOPOLY" else None
    if kind in _BUILD_COSTS and not (kind == "BUILD_ROAD" and observation["pending_road_building"]):
        # Setup placements use their own action types and are free.
        for name, amount in _COSTS[_BUILD_COSTS[kind]].items():
            delta[name] -= amount
    elif kind == "MARITIME_TRADE":
        delta[payload["give"]] -= payload["give_count"]
        delta[payload["receive"]] += 1
    elif kind == "PLAY_YEAR_OF_PLENTY":
        for name in payload["resources"]:
            delta[name] += 1
    elif monopoly is not None:
        take = observation["opponent_resources"][monopoly]
        delta[monopoly] += take
    after = {name: hand[name] + delta[name] for name in RESOURCES}
    target = payload.get("target_player")
    # In two-player games the only possible target is the opponent, whose
    # resource counts are public.
    targeted = target is not None and target != observation["player_id"]
    return [
        *(delta[name] / 4 for name in RESOURCES),
        *(after[name] / 10 for name in RESOURCES),
        *(float(all(after[name] >= amount for name, amount in cost.items())) for cost in _COSTS.values()),
        sum(after.values()) / 20,
        *(float(monopoly == name) for name in RESOURCES),
        take / 10,
        float(targeted),
        observation["opponent_resource_count"] / 10 if targeted else 0.0,
        *((observation["opponent_resources"][name] / 10 if targeted else 0.0) for name in RESOURCES),
        len(payload.get("edge_ids", ())) / 2,
        float(second_road),
    ]


def _component(
    action_type: str, *, node: list[float] | None = None, edge: list[float] | None = None,
    hex_: list[float] | None = None, payload: list[float] | None = None, discard: list[float] | None = None,
) -> list[float]:
    return [
        *(float(action_type == name) for name in _ACTION_TYPES),
        *([1.0, *node] if node is not None else _NO_NODE),
        *([1.0, *edge] if edge is not None else _NO_EDGE),
        *([1.0, *hex_] if hex_ is not None else _NO_HEX),
        *(payload if payload is not None else _NO_PAYLOAD),
        *(discard if discard is not None else _NO_DISCARD),
    ]


@dataclass(frozen=True)
class EncodedActions:
    """Unique components, and for each action the components its logit sums."""

    components: list[list[float]]
    candidates: list[tuple[int, ...]]


def encode_actions(observation: Observation, actions: Sequence[Action]) -> EncodedActions:
    """Encode non-discard actions of the observing seat, in the given order."""
    view = BoardView(observation)
    components: list[list[float]] = []
    shared: dict[object, int] = {}

    def add(key: object, build) -> int:
        if (index := shared.get(key)) is None:
            index = shared[key] = len(components)
            components.append(build())
        return index

    candidates = []
    for position, action in enumerate(actions):
        if type(action.player_id) is not int or action.player_id != view.seat:
            raise ValueError("actions must belong to the observing seat")
        kind, payload = action.action_type.name, action.payload
        if kind == "DISCARD":
            raise ValueError("discard bundles are encoded by encode_discard")
        if kind == "PLAY_ROAD_BUILDING":
            edges = payload["edge_ids"]
            candidates.append(tuple(
                add(
                    ("road", len(edges), tuple(edges[: step + 1])),
                    lambda step=step: _component(
                        kind,
                        edge=view.edge_features(edges[step], edges[:step]),
                        payload=_payload_features(observation, action, step > 0),
                    ),
                )
                for step in range(len(edges))
            ))
            continue

        def build(action=action, kind=kind, payload=payload) -> list[float]:
            hex_id = payload.get("hex_id", payload.get("robber_hex_id"))
            return _component(
                kind,
                node=view.node_features(payload["node_id"]) if "node_id" in payload else None,
                edge=view.edge_features(payload["edge_id"]) if "edge_id" in payload else None,
                hex_=view.hex_features(hex_id) if hex_id is not None else None,
                payload=_payload_features(observation, action, False),
            )

        candidates.append((add(position, build),))
    return EncodedActions(components, candidates)


@dataclass(frozen=True)
class DiscardEncoding:
    """Every legal bundle of ``size`` cards without listing them.

    ``options[r][k]`` is the component for discarding ``k`` cards of resource
    ``RESOURCES[r]``. A legal bundle belongs to ``seat``, has only a
    ``resources`` payload naming positive counts within ``held``, and sums to
    ``size``.
    """

    components: list[list[float]]
    options: tuple[tuple[int, ...], ...]
    held: tuple[int, ...]
    size: int
    seat: int

    def counts(self, action: Action) -> tuple[int, ...] | None:
        """The bundle's count per resource, or None if it is not legal."""
        if action.action_type != ActionType.DISCARD:
            return None
        # True equals 1, so check the type as the engine does.
        if type(action.player_id) is not int or action.player_id != self.seat:
            return None
        resources = action.payload.get("resources")
        if set(action.payload) != {"resources"} or not isinstance(resources, dict):
            return None
        if not set(resources) <= set(RESOURCES):
            return None
        # The engine omits resources it doesn't discard, so a zero is not legal.
        if any(type(count) is not int or count < 1 for count in resources.values()):
            return None
        counts = tuple(resources.get(name, 0) for name in RESOURCES)
        within = all(count <= held for count, held in zip(counts, self.held, strict=True))
        return counts if within and sum(counts) == self.size else None

    def counts_for_id(self, action_id: ActionId) -> tuple[int, ...] | None:
        """Like ``counts``, and also None unless the ID is the bundle's canonical one."""
        try:
            counts = self.counts(decode_action_id(action_id))
        except (KeyError, TypeError, ValueError):
            return None
        if counts is None or canonical_action_id(self.action(counts)) != action_id:
            return None
        return counts

    def action(self, counts: Sequence[int]) -> Action:
        bundle = {name: count for name, count in zip(RESOURCES, counts, strict=True) if count}
        return Action(ActionType.DISCARD, self.seat, {"resources": bundle})

    def bundle_count(self) -> int:
        ways = [1] + [0] * self.size
        for held in self.held:
            ways = [
                sum(ways[total - count] for count in range(min(held, total) + 1))
                for total in range(self.size + 1)
            ]
        return ways[self.size]


def encode_discard(observation: Observation) -> DiscardEncoding:
    seat = observation["player_id"]
    size = next((item["count"] for item in observation["pending_discards"] if item["seat"] == seat), None)
    if observation["phase"] != "DISCARD" or size is None or observation["current_player"] != seat:
        raise ValueError("the observing seat has no discard to choose")
    held = tuple(observation["own_resources"][name] for name in RESOURCES)
    total = sum(held)
    components: list[list[float]] = []
    options = []
    for index, name in enumerate(RESOURCES):
        row = []
        # Bounds keep only counts that some complete bundle can use.
        for count in range(min(held[index], size) + 1):
            kept = held[index] - count
            row.append(len(components))
            components.append(_component("DISCARD", discard=[
                *(float(name == other) for other in RESOURCES),
                count / 10, kept / 10, held[index] / 10, size / 10, total / 20,
                float(kept == 0), float(kept == 1), float(kept == 2), float(kept > 2), float(count == 0),
            ]))
        options.append(tuple(row))
    return DiscardEncoding(components, tuple(options), held, size, seat)
