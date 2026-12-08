from __future__ import annotations

import random
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING

from catan_engine.actions import ActionType, Phase
from catan_engine.board import Board, create_standard_board
from catan_engine.chance import ChanceCounters
from catan_engine.dev_cards import DevCard, dev_cards_to_json, normalize_dev_cards, shuffled_dev_card_deck
from catan_engine.resources import (
    ALL_RESOURCES,
    BANK_CARDS_PER_RESOURCE,
    Resource,
    normalize_resources,
    resource_dict_from_json,
    resource_dict_to_json,
)

if TYPE_CHECKING:
    from catan_engine.scoring import _RoadLength, _VictoryPoints

# Version of the rules and chance schedule used by a persisted state.
#   1: pre-T0.4/T0.5/T0.9. Longest Road could pass through a blocker after a loop and was
#      never cleared below five; wins were checked for the chooser, not the turn owner.
#   2: corrected Longest Road traversal and award rules, turn-owner win checks.
#   3: independently seeded chance events with per-kind ordinals and resolved outcomes.
#   4: 19-card bank, aggregate shortages, and stock limits on trades and development cards.
# Serialized states without the key are treated as version 1. Their completed results
# can be read for summaries. Active games require the current rules version.
RULES_VERSION = 4
LEGACY_RULES_VERSION = 1
# Optional public history carried by a determinized snapshot.
_PLAYED_DEV_BASELINE_VERSION = 1
_PUBLIC_DEV_PLAYS = {
    ActionType.PLAY_ROAD_BUILDING: DevCard.ROAD_BUILDING,
    ActionType.PLAY_YEAR_OF_PLENTY: DevCard.YEAR_OF_PLENTY,
    ActionType.PLAY_MONOPOLY: DevCard.MONOPOLY,
}


class UnsupportedStateVersion(ValueError):
    """The saved state's rules version is unsupported for loading."""


class InvalidSavedState(UnsupportedStateVersion):
    """A saved state claims the current rules version but breaks a rules invariant.

    It subclasses ``UnsupportedStateVersion`` so callers that reject unsupported saves also
    reject this one, the same way as an old or newer save.
    """


def _load_played_dev_baseline(player: dict) -> dict[DevCard, int]:
    if "played_dev_cards_before_log" not in player:
        return {}
    baseline = player["played_dev_cards_before_log"]
    if (
        not isinstance(baseline, dict)
        or type(baseline.get("version")) is not int
        or baseline["version"] != _PLAYED_DEV_BASELINE_VERSION
    ):
        raise InvalidSavedState("unsupported played_dev_cards_before_log version")
    counts = baseline.get("counts")
    if (
        not isinstance(counts, dict)
        or counts.keys() != DevCard.__members__.keys()
        or any(type(count) is not int or count < 0 for count in counts.values())
        or counts["KNIGHT"] != 0
        or counts["VICTORY_POINT"] != 0
    ):
        raise InvalidSavedState("invalid played_dev_cards_before_log counts")
    return normalize_dev_cards(counts)


def _load_chance_counters(data: object, rules_version: int, action_log: list[dict]) -> ChanceCounters:
    if rules_version >= 3:
        if not isinstance(data, dict) or data.keys() != {"roll", "steal", "draw"} or any(
            type(value) is not int or value < 0 for value in data.values()
        ):
            raise ValueError("invalid chance_counters: expected non-negative integers for roll, steal, and draw")
        return ChanceCounters(**data)

    counters = ChanceCounters()
    if rules_version == 2:
        for entry in action_log:
            action_type = entry.get("action_type", entry.get("type"))
            if action_type == ActionType.ROLL_DICE:
                counters.roll += 1
            elif action_type == ActionType.STEAL_RESOURCE or (
                action_type == ActionType.PLAY_KNIGHT and entry.get("payload", {}).get("target_player") is not None
            ):
                counters.steal += 1
            elif action_type == ActionType.BUY_DEV_CARD:
                counters.draw += 1
    return counters


@dataclass
class GameConfig:
    target_vp: int = 15
    discard_limit: int = 9
    friendly_robber: bool = True
    balanced_dice: bool = False
    starting_player: int = 0
    year_of_plenty_single_on_shortage: bool = False

    def to_dict(self) -> dict:
        return {
            "target_vp": self.target_vp,
            "discard_limit": self.discard_limit,
            "friendly_robber": self.friendly_robber,
            "balanced_dice": self.balanced_dice,
            "starting_player": self.starting_player,
            "year_of_plenty_single_on_shortage": self.year_of_plenty_single_on_shortage,
        }

    @classmethod
    def from_dict(cls, data: dict | None) -> GameConfig:
        if data is None:
            return cls()
        return cls(
            target_vp=int(data.get("target_vp", 15)),
            discard_limit=int(data.get("discard_limit", 9)),
            friendly_robber=bool(data.get("friendly_robber", True)),
            balanced_dice=bool(data.get("balanced_dice", False)),
            starting_player=int(data.get("starting_player", 0)),
            year_of_plenty_single_on_shortage=bool(data.get("year_of_plenty_single_on_shortage", False)),
        )


@dataclass
class PlayerState:
    resources: dict[Resource, int] = field(default_factory=normalize_resources)
    dev_cards: dict[DevCard, int] = field(default_factory=normalize_dev_cards)
    new_dev_cards: dict[DevCard, int] = field(default_factory=normalize_dev_cards)
    played_dev_card_this_turn: bool = False
    settlements: set[int] = field(default_factory=set)
    cities: set[int] = field(default_factory=set)
    roads: set[int] = field(default_factory=set)
    played_knights: int = 0
    roads_remaining: int = 15
    settlements_remaining: int = 5
    cities_remaining: int = 4
    # Observed public plays from before a synthetic world's local action log.
    # Knights already have a lifetime counter in played_knights.
    played_dev_cards_before_log: dict[DevCard, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.resources = normalize_resources(self.resources)
        self.dev_cards = normalize_dev_cards(self.dev_cards)
        self.new_dev_cards = normalize_dev_cards(self.new_dev_cards)
        self.settlements = set(self.settlements)
        self.cities = set(self.cities)
        self.roads = set(self.roads)
        if self.played_dev_cards_before_log:
            played = normalize_dev_cards(self.played_dev_cards_before_log)
            if any(count < 0 for count in played.values()):
                raise ValueError("public dev-card play counts must be nonnegative")
            self.played_dev_cards_before_log = {
                card: count for card, count in played.items()
                if count and card not in (DevCard.KNIGHT, DevCard.VICTORY_POINT)
            }

    def has_resources(self, cost: dict[Resource, int]) -> bool:
        return all(self.resources.get(resource, 0) >= amount for resource, amount in cost.items())

    def add_resources(self, delta: dict[Resource, int]) -> None:
        for resource, amount in normalize_resources(delta).items():
            self.resources[resource] += amount

    def subtract_resources(self, cost: dict[Resource, int]) -> None:
        if not self.has_resources(cost):
            raise ValueError("insufficient resources")
        for resource, amount in normalize_resources(cost).items():
            self.resources[resource] -= amount

    def total_resources(self) -> int:
        return sum(self.resources.values())

    def clone(self) -> PlayerState:
        # Containers are passed uncopied on purpose: __post_init__ copies them
        # (normalize_* builds a new dict, set() a new set). It skips an empty
        # played_dev_cards_before_log, so `or {}` below supplies that fresh dict.
        # If __post_init__ ever stops copying, copy here instead.
        return PlayerState(
            resources=self.resources,
            dev_cards=self.dev_cards,
            new_dev_cards=self.new_dev_cards,
            played_dev_card_this_turn=self.played_dev_card_this_turn,
            settlements=self.settlements,
            cities=self.cities,
            roads=self.roads,
            played_knights=self.played_knights,
            roads_remaining=self.roads_remaining,
            settlements_remaining=self.settlements_remaining,
            cities_remaining=self.cities_remaining,
            played_dev_cards_before_log=self.played_dev_cards_before_log or {},
        )

    def add_dev_card(self, card: DevCard, *, new: bool) -> None:
        target = self.new_dev_cards if new else self.dev_cards
        target[card] += 1

    def remove_dev_card(self, card: DevCard) -> None:
        if self.dev_cards.get(card, 0) <= 0:
            raise ValueError(f"no playable {card.name} card")
        self.dev_cards[card] -= 1

    def hidden_vp_cards(self) -> int:
        return self.dev_cards[DevCard.VICTORY_POINT] + self.new_dev_cards[DevCard.VICTORY_POINT]

    def to_dict(self) -> dict:
        data = {
            "resources": resource_dict_to_json(self.resources),
            "dev_cards": dev_cards_to_json(self.dev_cards),
            "new_dev_cards": dev_cards_to_json(self.new_dev_cards),
            "played_dev_card_this_turn": self.played_dev_card_this_turn,
            "settlements": sorted(self.settlements),
            "cities": sorted(self.cities),
            "roads": sorted(self.roads),
            "played_knights": self.played_knights,
            "roads_remaining": self.roads_remaining,
            "settlements_remaining": self.settlements_remaining,
            "cities_remaining": self.cities_remaining,
        }
        if self.played_dev_cards_before_log:
            data["played_dev_cards_before_log"] = {
                "version": _PLAYED_DEV_BASELINE_VERSION,
                "counts": dev_cards_to_json(self.played_dev_cards_before_log),
            }
        return data

    @classmethod
    def from_dict(cls, data: dict) -> PlayerState:
        return cls(
            resources=resource_dict_from_json(data.get("resources")),
            dev_cards=normalize_dev_cards(data.get("dev_cards")),
            new_dev_cards=normalize_dev_cards(data.get("new_dev_cards")),
            played_dev_card_this_turn=bool(data.get("played_dev_card_this_turn", False)),
            settlements=set(int(item) for item in data.get("settlements", [])),
            cities=set(int(item) for item in data.get("cities", [])),
            roads=set(int(item) for item in data.get("roads", [])),
            played_knights=int(data.get("played_knights", 0)),
            roads_remaining=int(data.get("roads_remaining", 15)),
            settlements_remaining=int(data.get("settlements_remaining", 5)),
            cities_remaining=int(data.get("cities_remaining", 4)),
            played_dev_cards_before_log=_load_played_dev_baseline(data),
        )


@dataclass
class GameState:
    board: Board
    config: GameConfig
    players: list[PlayerState]
    current_player: int
    phase: Phase
    turn_number: int
    setup_step: int
    dice_roll: int | None
    pending_discards: set[int]
    pending_robber_player: int | None
    legal_steal_targets: list[int]
    longest_road_owner: int | None
    largest_army_owner: int | None
    winner: int | None
    dev_card_deck: list[DevCard]
    action_log: list[dict]
    rng_seed: int
    pending_setup_node: int | None = None
    pending_road_building: int = 0
    seven_roll_history: list[int] = field(default_factory=list)
    chance_counters: ChanceCounters = field(default_factory=ChanceCounters)
    _road_lengths: tuple[_RoadLength | None, _RoadLength | None] = field(
        default=(None, None), init=False, compare=False, repr=False,
    )
    _road_award: tuple[int, int, int | None] | None = field(default=None, init=False, compare=False, repr=False)
    _army_award: tuple[int, int, int | None] | None = field(default=None, init=False, compare=False, repr=False)
    _victory_points: tuple[_VictoryPoints | None, _VictoryPoints | None] = field(
        default=(None, None), init=False, compare=False, repr=False,
    )

    def __getstate__(self) -> dict:
        # Keep transient scoring entries out of pickle as well as to_dict().
        return {key: value for key, value in vars(self).items()
                if key not in {"_road_lengths", "_road_award", "_army_award", "_victory_points"}}

    def clone(self) -> GameState:
        return self._clone(list(self.action_log))

    def clone_for_search(self) -> GameState:
        """Copy the game position without the log or original game seed.

        Retains the full chance context and public development-card totals.
        Clone once at the search root and use history-free transitions to keep
        hypothetical actions out of the log.
        """
        clone = self._clone([])
        clone.rng_seed = 0
        for player_id, card in self._logged_dev_card_plays():
            baseline = clone.players[player_id].played_dev_cards_before_log
            baseline[card] = baseline.get(card, 0) + 1
        return clone

    def _record_unlogged_dev_play(self, action_type: ActionType, player_id: int) -> None:
        card = _PUBLIC_DEV_PLAYS.get(action_type)
        if card is not None:
            baseline = self.players[player_id].played_dev_cards_before_log
            baseline[card] = baseline.get(card, 0) + 1

    def public_dev_card_plays(self) -> list[dict[DevCard, int]]:
        """Return lifetime public development-card counts by seat."""
        played = [normalize_dev_cards(player.played_dev_cards_before_log) for player in self.players]
        for counts, player in zip(played, self.players, strict=True):
            counts[DevCard.KNIGHT] = player.played_knights
        for player_id, card in self._logged_dev_card_plays():
            played[player_id][card] += 1
        return played

    def _logged_dev_card_plays(self) -> Iterator[tuple[int, DevCard]]:
        for entry in self.action_log:
            card = _PUBLIC_DEV_PLAYS.get(entry.get("action_type", entry.get("type")))
            if card is not None:
                yield entry["player_id"], card

    def _clone(self, action_log: list[dict]) -> GameState:
        clone = GameState(
            board=self.board.clone(),
            config=GameConfig.from_dict(self.config.to_dict()),
            players=[player.clone() for player in self.players],
            current_player=self.current_player,
            phase=self.phase,
            turn_number=self.turn_number,
            setup_step=self.setup_step,
            dice_roll=self.dice_roll,
            pending_discards=set(self.pending_discards),
            pending_robber_player=self.pending_robber_player,
            legal_steal_targets=list(self.legal_steal_targets),
            longest_road_owner=self.longest_road_owner,
            largest_army_owner=self.largest_army_owner,
            winner=self.winner,
            dev_card_deck=list(self.dev_card_deck),
            action_log=action_log,
            rng_seed=self.rng_seed,
            pending_setup_node=self.pending_setup_node,
            pending_road_building=self.pending_road_building,
            seven_roll_history=list(self.seven_roll_history),
            chance_counters=ChanceCounters(self.chance_counters.roll, self.chance_counters.steal, self.chance_counters.draw),
        )
        # Entries contain immutable snapshots, so a branch can replace or
        # invalidate its entries without affecting the source or sibling clones.
        clone._road_lengths = self._road_lengths
        clone._road_award = self._road_award
        clone._army_award = self._army_award
        clone._victory_points = self._victory_points
        return clone

    def _invalidate_road_length(self, player_id: int) -> None:
        first, second = self._road_lengths
        self._road_lengths = (None, second) if player_id == 0 else (first, None)
        self._road_award = None

    def _invalidate_victory_points(self, player_id: int) -> None:
        first, second = self._victory_points
        self._victory_points = (None, second) if player_id == 0 else (first, None)

    def _search_key(self) -> tuple:
        """Snapshot all transition inputs for the history-free search cache."""
        players = tuple(
            (
                tuple(player.resources.items()), tuple(player.dev_cards.items()), tuple(player.new_dev_cards.items()),
                player.played_dev_card_this_turn, frozenset(player.settlements), frozenset(player.cities),
                frozenset(player.roads), player.played_knights, player.roads_remaining,
                player.settlements_remaining, player.cities_remaining, tuple(player.played_dev_cards_before_log.items()),
            )
            for player in self.players
        )
        # Search clones retain the immutable layout, so a live entry holds its
        # identity alive. Different determinizations can still share a layout.
        # Only public development-card plays survive the search history reset.
        counters = self.chance_counters
        return (
            id(self.board.hexes), self.board.robber_hex_id, tuple(self.config.to_dict().values()), players,
            self.current_player, self.phase, self.turn_number, self.setup_step, self.dice_roll,
            frozenset(self.pending_discards), self.pending_robber_player, tuple(self.legal_steal_targets),
            self.longest_road_owner, self.largest_army_owner, self.winner, tuple(self.dev_card_deck),
            self.pending_setup_node, self.pending_road_building, tuple(self.seven_roll_history),
            counters.roll, counters.steal, counters.draw, tuple(self._logged_dev_card_plays()),
        )

    def turn_owner(self) -> int:
        """The player whose turn it is, as distinct from the chooser (`current_player`).

        They differ only during DISCARD, where `current_player` is the discarder and the
        turn belongs to the player who rolled the 7 (`pending_robber_player`). In every
        other phase, including setup, robber moves and steals, the chooser owns the turn.
        In GAME_OVER it is the winner, since `current_player` may still point at a pending
        discarder when the roller's win was recorded.
        """
        if self.phase == Phase.GAME_OVER and self.winner is not None:
            return int(self.winner)
        if self.phase == Phase.DISCARD and self.pending_robber_player is not None:
            return int(self.pending_robber_player)
        return self.current_player

    def current_player_state(self) -> PlayerState:
        return self.players[self.current_player]

    def opponent_id(self, player_id: int) -> int:
        return 1 - player_id

    def hand_size(self, player_id: int) -> int:
        return self.players[player_id].total_resources()

    def bank_counts(self) -> dict[Resource, int]:
        """Derive bank stock from both hands. Historical summaries may exceed supply."""
        return {
            resource: BANK_CARDS_PER_RESOURCE - sum(player.resources[resource] for player in self.players)
            for resource in ALL_RESOURCES
        }

    def occupied_nodes(self) -> dict[int, int]:
        occupied: dict[int, int] = {}
        for player_id, player in enumerate(self.players):
            for node_id in player.settlements | player.cities:
                occupied[node_id] = player_id
        return occupied

    def occupied_edges(self) -> dict[int, int]:
        occupied: dict[int, int] = {}
        for player_id, player in enumerate(self.players):
            for edge_id in player.roads:
                occupied[edge_id] = player_id
        return occupied

    def to_dict(self) -> dict:
        """Serialize the full private state, including the deck and archival action log."""
        return {
            "rules_version": RULES_VERSION,
            "board": self.board.to_dict(),
            "config": self.config.to_dict(),
            "players": [player.to_dict() for player in self.players],
            "current_player": self.current_player,
            "phase": self.phase.name,
            "turn_number": self.turn_number,
            "setup_step": self.setup_step,
            "dice_roll": self.dice_roll,
            "pending_discards": sorted(self.pending_discards),
            "pending_robber_player": self.pending_robber_player,
            "legal_steal_targets": list(self.legal_steal_targets),
            "longest_road_owner": self.longest_road_owner,
            "largest_army_owner": self.largest_army_owner,
            "winner": self.winner,
            "dev_card_deck": [card.name for card in self.dev_card_deck],
            "action_log": list(self.action_log),
            "rng_seed": self.rng_seed,
            "pending_setup_node": self.pending_setup_node,
            "pending_road_building": self.pending_road_building,
            "seven_roll_history": list(self.seven_roll_history),
            "chance_counters": asdict(self.chance_counters),
        }

    @classmethod
    def from_dict(cls, data: dict) -> GameState:
        rules_version = int(data.get("rules_version", LEGACY_RULES_VERSION))
        if rules_version > RULES_VERSION:
            raise UnsupportedStateVersion(
                f"state rules_version {rules_version} is newer than supported version {RULES_VERSION}"
            )
        if rules_version < RULES_VERSION and data.get("phase") != Phase.GAME_OVER.name:
            minimum = 2 if rules_version < 2 else RULES_VERSION
            raise UnsupportedStateVersion(f"saved game predates rules v{minimum}; start a new game")
        action_log = list(data.get("action_log", []))
        state = cls(
            board=Board.from_dict(data["board"]),
            config=GameConfig.from_dict(data.get("config")),
            players=[PlayerState.from_dict(player) for player in data["players"]],
            current_player=int(data["current_player"]),
            phase=Phase[data["phase"]],
            turn_number=int(data["turn_number"]),
            setup_step=int(data["setup_step"]),
            dice_roll=data.get("dice_roll"),
            pending_discards=set(int(item) for item in data.get("pending_discards", [])),
            pending_robber_player=data.get("pending_robber_player"),
            legal_steal_targets=[int(item) for item in data.get("legal_steal_targets", [])],
            longest_road_owner=data.get("longest_road_owner"),
            largest_army_owner=data.get("largest_army_owner"),
            winner=data.get("winner"),
            dev_card_deck=[DevCard[item] for item in data.get("dev_card_deck", [])],
            action_log=action_log,
            rng_seed=int(data.get("rng_seed", 0)),
            pending_setup_node=data.get("pending_setup_node"),
            pending_road_building=int(data.get("pending_road_building", 0)),
            seven_roll_history=[int(item) for item in data.get("seven_roll_history", [])],
            chance_counters=_load_chance_counters(data.get("chance_counters"), rules_version, action_log),
        )
        if state.phase != Phase.GAME_OVER and (
            any(count < 0 for player in state.players for count in player.resources.values())
            or any(count < 0 for count in state.bank_counts().values())
        ):
            raise InvalidSavedState("active game resource holdings violate the 19-card bank")
        return state


def initialize_game(config: GameConfig | None = None, seed: int = 0) -> GameState:
    rng = random.Random(seed)
    config = config or GameConfig(starting_player=rng.randrange(2))
    board = create_standard_board(seed=seed)
    return GameState(
        board=board,
        config=config,
        players=[PlayerState(), PlayerState()],
        current_player=config.starting_player,
        phase=Phase.SETUP_SETTLEMENT,
        turn_number=1,
        setup_step=0,
        dice_roll=None,
        pending_discards=set(),
        pending_robber_player=None,
        legal_steal_targets=[],
        longest_road_owner=None,
        largest_army_owner=None,
        winner=None,
        dev_card_deck=shuffled_dev_card_deck(rng),
        action_log=[],
        rng_seed=seed,
    )
