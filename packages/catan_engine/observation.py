"""Versioned seat observations for AlphaHex's open-resource policy.

Both seats see exact resource holdings, bank stock, public positions and plays,
and the counts of old and newly bought development cards. A seat also knows its
own card identities and total VP. Opponent card identities and hidden VP, deck
order, environment RNG state, and private log entries are outside this contract.

The unseen pool starts with the standard deck composition. Subtract the seat's
held cards and each player's public played cards once. The pool contains the
opponent's old and new slots and the face-down deck. No hidden card is read to
compute its composition. ``dice_roll`` is the current turn's total. Balanced
dice expose only the last three seven rollers, which are enough for its law.
"""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
from math import comb
from random import Random
from types import UnionType
from typing import TypedDict, cast, get_args, get_origin, get_type_hints, is_typeddict

from catan_engine.actions import ActionType, Phase
from catan_engine.board import Board
from catan_engine.dev_cards import DevCard, default_dev_card_deck, dev_cards_to_json, normalize_dev_cards
from catan_engine.resources import resource_dict_from_json, resource_dict_to_json
from catan_engine.scoring import total_vp, visible_vp
from catan_engine.state import RULES_VERSION, GameConfig, GameState, PlayerState

OBSERVATION_VERSION = 3


class ResourceCounts(TypedDict):
    LUMBER: int
    BRICK: int
    WOOL: int
    GRAIN: int
    ORE: int


class DevCardCounts(TypedDict):
    KNIGHT: int
    VICTORY_POINT: int
    ROAD_BUILDING: int
    YEAR_OF_PLENTY: int
    MONOPOLY: int


class PortObservation(TypedDict):
    kind: str
    resource: str | None
    ratio: int


class NodeObservation(TypedDict):
    id: int
    hex_ids: list[int]
    edge_ids: list[int]
    port: PortObservation | None


class EdgeObservation(TypedDict):
    id: int
    node_a: int
    node_b: int
    hex_ids: list[int]


class HexObservation(TypedDict):
    id: int
    hex_type: str
    number_token: int | None
    node_ids: list[int]


class BoardObservation(TypedDict):
    hexes: dict[str, HexObservation]
    nodes: dict[str, NodeObservation]
    edges: dict[str, EdgeObservation]
    robber_hex_id: int


class RulesConfigObservation(TypedDict):
    target_vp: int
    discard_limit: int
    friendly_robber: bool
    balanced_dice: bool
    starting_player: int
    year_of_plenty_single_on_shortage: bool


class PublicPlayerObservation(TypedDict):
    player_id: int
    resources: ResourceCounts
    resource_count: int
    settlements: list[int]
    cities: list[int]
    roads: list[int]
    roads_remaining: int
    settlements_remaining: int
    cities_remaining: int
    played_knights: int
    played_dev_cards: DevCardCounts
    played_dev_card_this_turn: bool
    old_dev_card_count: int
    new_dev_card_count: int
    dev_card_count: int
    visible_vp: int


class DiscardRequirement(TypedDict):
    seat: int
    count: int


class Observation(TypedDict):
    observation_version: int
    rules_version: int
    config: RulesConfigObservation
    player_id: int
    board: BoardObservation
    phase: str
    current_player: int
    chooser: int | None
    turn_owner: int
    turn_number: int
    setup_step: int
    pending_setup_node: int | None
    pending_discards: list[DiscardRequirement]
    pending_robber_player: int | None
    legal_steal_targets: list[int]
    pending_road_building: int
    dice_roll: int | None
    seven_roll_history: list[int]
    robber_hex_id: int
    own_resources: ResourceCounts
    own_dev_cards: DevCardCounts
    own_new_dev_cards: DevCardCounts
    own_settlements: list[int]
    own_cities: list[int]
    own_roads: list[int]
    own_total_vp: int
    opponent_resources: ResourceCounts
    opponent_resource_count: int
    opponent_dev_card_count: int
    opponent_old_dev_card_count: int
    opponent_new_dev_card_count: int
    opponent_visible_vp: int
    public_players: list[PublicPlayerObservation]
    bank_counts: ResourceCounts
    unseen_dev_card_pool: DevCardCounts
    dev_cards_remaining: int
    longest_road_owner: int | None
    largest_army_owner: int | None
    winner: int | None


def _schema(annotation: object) -> dict:
    """Generate the JSON Schema subset used by the observation's wire types."""
    if is_typeddict(annotation):
        properties = {name: _schema(field) for name, field in get_type_hints(annotation).items()}
        return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}
    origin, args = get_origin(annotation), get_args(annotation)
    if origin is dict:
        return {"type": "object", "additionalProperties": _schema(args[1])}
    if origin is list:
        return {"type": "array", "items": _schema(args[0])}
    if origin is UnionType:
        return {"anyOf": [_schema(item) for item in args]}
    return {"type": {int: "integer", str: "string", bool: "boolean", type(None): "null"}[annotation]}


OBSERVATION_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "AlphaHex seat observation",
    **_schema(Observation),
}
OBSERVATION_SCHEMA["properties"]["observation_version"]["const"] = OBSERVATION_VERSION
OBSERVATION_SCHEMA["properties"]["rules_version"]["const"] = RULES_VERSION
OBSERVATION_SCHEMA["properties"]["phase"]["enum"] = [phase.name for phase in Phase]


_STARTING_DEV_COUNTS = Counter(default_dev_card_deck())
_PUBLIC_DEV_PLAYS = {
    ActionType.PLAY_ROAD_BUILDING: DevCard.ROAD_BUILDING,
    ActionType.PLAY_YEAR_OF_PLENTY: DevCard.YEAR_OF_PLENTY,
    ActionType.PLAY_MONOPOLY: DevCard.MONOPOLY,
}


def _played_dev_cards(state: GameState) -> list[dict[DevCard, int]]:
    played = [normalize_dev_cards(player.played_dev_cards_before_log) for player in state.players]
    for counts, player in zip(played, state.players, strict=True):
        counts[DevCard.KNIGHT] = player.played_knights
    for entry in state.action_log:
        card = _PUBLIC_DEV_PLAYS.get(entry.get("action_type", entry.get("type")))
        if card is not None:
            played[entry["player_id"]][card] += 1
    return played


def _unseen_dev_cards(
    own_old: dict[DevCard, int], own_new: dict[DevCard, int], played: list[dict[DevCard, int]],
) -> dict[DevCard, int]:
    return {
        card: _STARTING_DEV_COUNTS[card] - own_old[card] - own_new[card]
        - sum(public_plays[card] for public_plays in played)
        for card in DevCard
    }


def create_observation(state: GameState, player_id: int) -> Observation:
    """Build a detached JSON-ready observation for seat 0 or 1."""
    if type(player_id) is not int or player_id not in (0, 1):
        raise ValueError(f"invalid observation seat: {player_id!r}")
    opponent_id = state.opponent_id(player_id)
    player = state.players[player_id]
    played = _played_dev_cards(state)
    public_players: list[PublicPlayerObservation] = []
    for seat, (public_player, public_plays) in enumerate(zip(state.players, played, strict=True)):
        old_count = sum(public_player.dev_cards.values())
        new_count = sum(public_player.new_dev_cards.values())
        public_players.append({
            "player_id": seat,
            "resources": cast(ResourceCounts, resource_dict_to_json(public_player.resources)),
            "resource_count": public_player.total_resources(),
            "settlements": sorted(public_player.settlements),
            "cities": sorted(public_player.cities),
            "roads": sorted(public_player.roads),
            "roads_remaining": public_player.roads_remaining,
            "settlements_remaining": public_player.settlements_remaining,
            "cities_remaining": public_player.cities_remaining,
            "played_knights": public_player.played_knights,
            "played_dev_cards": cast(DevCardCounts, dev_cards_to_json(public_plays)),
            "played_dev_card_this_turn": public_player.played_dev_card_this_turn,
            "old_dev_card_count": old_count,
            "new_dev_card_count": new_count,
            "dev_card_count": old_count + new_count,
            "visible_vp": visible_vp(state, seat),
        })
    unseen = _unseen_dev_cards(player.dev_cards, player.new_dev_cards, played)
    own_public, opponent_public = public_players[player_id], public_players[opponent_id]
    return {
        "observation_version": OBSERVATION_VERSION,
        "rules_version": RULES_VERSION,
        "config": cast(RulesConfigObservation, state.config.to_dict()),
        "player_id": player_id,
        "board": cast(BoardObservation, state.board.to_dict()),
        "phase": state.phase.name,
        "current_player": state.current_player,
        "chooser": None if state.phase == Phase.GAME_OVER else state.current_player,
        "turn_owner": state.turn_owner(),
        "turn_number": state.turn_number,
        "setup_step": state.setup_step,
        "pending_setup_node": state.pending_setup_node,
        "pending_discards": [
            {"seat": seat, "count": state.hand_size(seat) // 2} for seat in sorted(state.pending_discards)
        ],
        "pending_robber_player": state.pending_robber_player,
        "legal_steal_targets": list(state.legal_steal_targets),
        "pending_road_building": state.pending_road_building,
        "dice_roll": state.dice_roll,
        "seven_roll_history": state.seven_roll_history[-3:] if state.config.balanced_dice else [],
        "robber_hex_id": state.board.robber_hex_id,
        "own_resources": own_public["resources"],
        "own_dev_cards": cast(DevCardCounts, dev_cards_to_json(player.dev_cards)),
        "own_new_dev_cards": cast(DevCardCounts, dev_cards_to_json(player.new_dev_cards)),
        "own_settlements": own_public["settlements"],
        "own_cities": own_public["cities"],
        "own_roads": own_public["roads"],
        "own_total_vp": total_vp(state, player_id),
        "opponent_resources": opponent_public["resources"],
        "opponent_resource_count": opponent_public["resource_count"],
        "opponent_dev_card_count": opponent_public["dev_card_count"],
        "opponent_old_dev_card_count": opponent_public["old_dev_card_count"],
        "opponent_new_dev_card_count": opponent_public["new_dev_card_count"],
        "opponent_visible_vp": opponent_public["visible_vp"],
        "public_players": public_players,
        # Finished legacy saves can hold more than 19 of a resource.
        "bank_counts": cast(ResourceCounts, {
            resource.name: max(amount, 0) for resource, amount in state.bank_counts().items()
        }),
        "unseen_dev_card_pool": cast(DevCardCounts, dev_cards_to_json(unseen)),
        "dev_cards_remaining": len(state.dev_card_deck),
        "longest_road_owner": state.longest_road_owner,
        "largest_army_owner": state.largest_army_owner,
        "winner": state.winner,
    }


_JSON_TYPES = {"object": dict, "array": list, "integer": int, "string": str, "boolean": bool}


def _validate_wire_value(value: object, schema: dict, path: str) -> None:
    # The only unions in the wire types are a value or null.
    if "anyOf" in schema:
        if value is None:
            return
        schema = next(option for option in schema["anyOf"] if option["type"] != "null")
    kind = schema["type"]
    if type(value) is not _JSON_TYPES[kind]:
        raise ValueError(f"{path} must be a JSON {kind}")
    if "const" in schema and value != schema["const"]:
        raise ValueError(f"unsupported {path}: {value!r}")
    if "enum" in schema and value not in schema["enum"]:
        raise ValueError(f"invalid {path}: {value!r}")
    if isinstance(value, dict):
        properties = schema.get("properties")
        if properties is not None and value.keys() != properties.keys():
            raise ValueError(f"{path} has missing or unexpected fields")
        for name, item in value.items():
            if type(name) is not str:
                raise ValueError(f"{path} must have string keys")
            field = properties[name] if properties is not None else schema["additionalProperties"]
            _validate_wire_value(item, field, f"{path}.{name}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _validate_wire_value(item, schema["items"], f"{path}[{index}]")


def _validate_seats(observation: Observation) -> None:
    if type(observation["player_id"]) is not int or observation["player_id"] not in (0, 1):
        raise ValueError("observation.player_id must be a valid seat")
    if [player["player_id"] for player in observation["public_players"]] != [0, 1]:
        raise ValueError("observation.public_players must list seats 0 and 1 in order")


def observation_from_dict(data: dict) -> Observation:
    """Read a detached observation using the current schema and rules version."""
    _validate_wire_value(data, OBSERVATION_SCHEMA, "observation")
    observation = cast(Observation, deepcopy(data))
    _validate_seats(observation)
    return observation


def observation_to_dict(observation: Observation) -> dict:
    """Return an independently owned JSON object containing only schema fields."""
    return cast(dict, observation_from_dict(cast(dict, observation)))


def _sample_bounded_vp(
    pool: list[DevCard], slots: int, lo: int, hi: int, rng: Random,
) -> list[DevCard]:
    """Shuffle uniformly subject to inclusive bounds on VP in the opponent's slots."""
    vp = DevCard.VICTORY_POINT
    vp_count = pool.count(vp)
    other_count = len(pool) - vp_count
    fewest_possible = max(0, slots - other_count)
    most_possible = min(vp_count, slots)
    minimum = max(lo, fewest_possible)
    maximum = min(hi, most_possible)
    if minimum > maximum:
        raise ValueError("observation has no development-card assignment consistent with its win status")
    if minimum == fewest_possible and maximum == most_possible:
        rng.shuffle(pool)
        return pool

    counts = range(minimum, maximum + 1)
    # Weight each possible VP count by the number of hands that have that count.
    weights = [comb(vp_count, count) * comb(other_count, slots - count) for count in counts]
    opponent_vp = rng.choices(counts, weights=weights, k=1)[0]
    vp_slots = set(rng.sample(range(slots), opponent_vp))
    vp_slots.update(rng.sample(range(slots, len(pool)), vp_count - opponent_vp))
    other = [card for card in pool if card != vp]
    rng.shuffle(other)
    other_cards = iter(other)
    return [vp if slot in vp_slots else next(other_cards) for slot in range(len(pool))]


def determinize(observation: Observation, rng: Random) -> GameState:
    """Sample one consistent hidden world from a current seat observation.

    Assign opponent old slots, new slots, and the deck from the unseen pool
    without replacement. A public opponent win sets a minimum on their hidden
    VP. While play continues, their total VP must be below the target.
    The simulation starts with an empty action log and fresh chance counters.
    Pass a simulation-owned chance source when applying future actions.
    """
    if observation["observation_version"] != OBSERVATION_VERSION or observation["rules_version"] != RULES_VERSION:
        raise ValueError("determinization requires the current observation and rules versions")
    _validate_seats(observation)
    seat = observation["player_id"]
    opponent_id = 1 - seat
    opponent = observation["public_players"][opponent_id]
    old_count = opponent["old_dev_card_count"]
    new_count = opponent["new_dev_card_count"]
    own_old = normalize_dev_cards(observation["own_dev_cards"])
    own_new = normalize_dev_cards(observation["own_new_dev_cards"])
    played = [normalize_dev_cards(player["played_dev_cards"]) for player in observation["public_players"]]
    unseen = _unseen_dev_cards(own_old, own_new, played)
    deck_count = observation["dev_cards_remaining"]
    if (
        any(count < 0 for count in (*own_old.values(), *own_new.values(), *unseen.values()))
        or any(count < 0 for counts in played for count in counts.values())
        or min(old_count, new_count, deck_count) < 0
        or sum(unseen.values()) != old_count + new_count + deck_count
        or dev_cards_to_json(unseen) != observation["unseen_dev_card_pool"]
    ):
        raise ValueError("observation has inconsistent development-card counts")

    opponent_slots = old_count + new_count
    pool = [card for card in DevCard for _ in range(unseen[card])]
    required_vp = observation["config"]["target_vp"] - opponent["visible_vp"]
    minimum_vp = required_vp if observation["winner"] == opponent_id else 0
    # Win checks run after actions and at turn handoff. The off-turn seat
    # cannot gain VP, so both seats are below target throughout active play.
    maximum_vp = opponent_slots if observation["phase"] == Phase.GAME_OVER.name else required_vp - 1
    pool = _sample_bounded_vp(pool, opponent_slots, minimum_vp, maximum_vp, rng)
    opponent_old = dict(Counter(pool[:old_count]))
    opponent_new = dict(Counter(pool[old_count:opponent_slots]))
    players = [
        PlayerState(
            resources=resource_dict_from_json(public["resources"]),
            dev_cards=own_old if player_id == seat else opponent_old,
            new_dev_cards=own_new if player_id == seat else opponent_new,
            played_dev_card_this_turn=public["played_dev_card_this_turn"],
            settlements=set(public["settlements"]),
            cities=set(public["cities"]),
            roads=set(public["roads"]),
            played_knights=public["played_knights"],
            roads_remaining=public["roads_remaining"],
            settlements_remaining=public["settlements_remaining"],
            cities_remaining=public["cities_remaining"],
            played_dev_cards_before_log=played[player_id],
        )
        for player_id, public in enumerate(observation["public_players"])
    ]
    return GameState(
        board=Board.from_dict(observation["board"]),
        config=GameConfig.from_dict(observation["config"]),
        players=players,
        current_player=observation["current_player"],
        phase=Phase[observation["phase"]],
        turn_number=observation["turn_number"],
        setup_step=observation["setup_step"],
        dice_roll=observation["dice_roll"],
        pending_discards={requirement["seat"] for requirement in observation["pending_discards"]},
        pending_robber_player=observation["pending_robber_player"],
        legal_steal_targets=list(observation["legal_steal_targets"]),
        longest_road_owner=observation["longest_road_owner"],
        largest_army_owner=observation["largest_army_owner"],
        winner=observation["winner"],
        dev_card_deck=pool[opponent_slots:],
        action_log=[],
        rng_seed=0,
        pending_setup_node=observation["pending_setup_node"],
        pending_road_building=observation["pending_road_building"],
        seven_roll_history=list(observation["seven_roll_history"]),
    )
