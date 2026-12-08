from __future__ import annotations

import os
import random
from collections import Counter, OrderedDict
from collections.abc import Iterator, Mapping
from typing import Literal

from catan_engine.actions import Action, ActionType, IllegalActionError, Phase, action_key, canonicalize_action
from catan_engine.chance import (
    ChanceKind,
    ChanceOutcome,
    ChanceSource,
    ChanceSourceRequired,
    DrawOutcome,
    RollContext,
    RollOutcome,
    ScriptedChance,
    StealOutcome,
    outcome_to_dict,
)
from catan_engine.dev_cards import DevCard
from catan_engine.dice import roll_dice
from catan_engine.resources import ALL_RESOURCES, Resource, normalize_resources
from catan_engine.robber import can_place_robber_on_hex, eligible_steal_targets, robber_blocks_player
from catan_engine.scoring import _assert_scoring_cache, total_vp, update_awards, visible_vp
from catan_engine.state import GameState

ROAD_COST = {Resource.LUMBER: 1, Resource.BRICK: 1}
SETTLEMENT_COST = {Resource.LUMBER: 1, Resource.BRICK: 1, Resource.WOOL: 1, Resource.GRAIN: 1}
CITY_COST = {Resource.GRAIN: 2, Resource.ORE: 3}
DEV_CARD_COST = {Resource.WOOL: 1, Resource.GRAIN: 1, Resource.ORE: 1}
SETUP_PHASES = [
    Phase.SETUP_SETTLEMENT,
    Phase.SETUP_ROAD,
    Phase.SETUP_SETTLEMENT,
    Phase.SETUP_ROAD,
    Phase.SETUP_SETTLEMENT,
    Phase.SETUP_ROAD,
    Phase.SETUP_SETTLEMENT,
    Phase.SETUP_ROAD,
]
# Every action type get_legal_actions can return in each phase.
_PHASE_ACTION_TYPES = {
    Phase.SETUP_SETTLEMENT: frozenset({ActionType.PLACE_SETTLEMENT}),
    Phase.SETUP_ROAD: frozenset({ActionType.PLACE_ROAD}),
    Phase.ROLL: frozenset({ActionType.ROLL_DICE}),
    Phase.DISCARD: frozenset({ActionType.DISCARD}),
    Phase.MOVE_ROBBER: frozenset({ActionType.MOVE_ROBBER}),
    Phase.STEAL: frozenset({ActionType.STEAL_RESOURCE}),
    Phase.MAIN: frozenset({
        ActionType.BUILD_ROAD,
        ActionType.BUILD_SETTLEMENT,
        ActionType.BUILD_CITY,
        ActionType.BUY_DEV_CARD,
        ActionType.PLAY_KNIGHT,
        ActionType.PLAY_ROAD_BUILDING,
        ActionType.PLAY_YEAR_OF_PLENTY,
        ActionType.PLAY_MONOPOLY,
        ActionType.MARITIME_TRADE,
        ActionType.END_TURN,
    }),
    Phase.GAME_OVER: frozenset(),
}
_AWARD_UPDATE_ACTIONS = frozenset({
    ActionType.BUILD_ROAD, ActionType.BUILD_SETTLEMENT, ActionType.PLAY_KNIGHT, ActionType.PLAY_ROAD_BUILDING,
})
_DISCARD_RESOURCES = {resource.name: resource for resource in ALL_RESOURCES}
# Debug switch: check full legality on the fast path and compare cached scoring
# against uncached scoring. Set the environment variable before import or assign
# the flag at runtime.
CHECK_FAST_PATH = os.environ.get("CATAN_ENGINE_CHECK_FAST") == "1"


def get_legal_actions(state: GameState) -> list[Action]:
    if state.phase == Phase.GAME_OVER:
        return []
    if state.phase == Phase.SETUP_SETTLEMENT:
        occupied = state.occupied_nodes()
        return [
            Action(ActionType.PLACE_SETTLEMENT, state.current_player, {"node_id": node_id})
            for node_id in state.board.node_ids
            if _settlement_site_open(state, node_id, occupied)
        ]
    if state.phase == Phase.SETUP_ROAD:
        return _setup_road_actions(state)
    if state.phase == Phase.ROLL:
        return [Action(ActionType.ROLL_DICE, state.current_player)]
    if state.phase == Phase.DISCARD:
        return list(iter_discard_actions(state))
    if state.phase == Phase.MOVE_ROBBER:
        occupied = state.occupied_nodes() if state.config.friendly_robber else {}
        return [
            Action(ActionType.MOVE_ROBBER, state.current_player, {"hex_id": hex_id})
            for hex_id in state.board.hex_ids
            if can_place_robber_on_hex(state, hex_id, state.current_player, occupied=occupied)
        ]
    if state.phase == Phase.STEAL:
        return [
            Action(ActionType.STEAL_RESOURCE, state.current_player, {"target_player": target})
            for target in state.legal_steal_targets
        ]
    if state.phase == Phase.MAIN:
        return _main_actions(state)
    raise ValueError(f"unknown phase {state.phase}")


def is_legal_action(state: GameState, action: Action) -> bool:
    if state.phase == Phase.DISCARD:
        return _is_legal_discard(state, action)
    legal_actions = get_legal_actions(state)
    legal_keys = {action_key(legal_action) for legal_action in legal_actions}
    if action_key(action) in legal_keys:
        return True
    if action.action_type == ActionType.STEAL_RESOURCE:
        return any(
            item.action_type == ActionType.STEAL_RESOURCE
            and item.player_id == action.player_id
            and item.payload["target_player"] == action.payload.get("target_player")
            for item in legal_actions
        )
    return False


PendingChance = (
    tuple[Literal[ChanceKind.ROLL], int, RollContext]
    | tuple[Literal[ChanceKind.STEAL], int, Mapping[Resource, int]]
    | tuple[Literal[ChanceKind.DRAW], int, Mapping[DevCard, int]]
)


def roll_context(state: GameState, player_id: int) -> RollContext:
    """Return the public dice-law inputs for a given roller."""
    return RollContext(player_id, state.config.balanced_dice, tuple(state.seven_roll_history))


def pending_chance(state: GameState, action: Action) -> PendingChance | None:
    """Describe a legal decision's next chance event for the supplied game world.

    The returned draw pool reflects that world's private deck. Search should
    supply its sampled world when the remaining deck is hidden.
    """
    counters = state.chance_counters
    if action.type == ActionType.ROLL_DICE:
        return ChanceKind.ROLL, counters.roll, roll_context(state, action.player_id)
    if action.type == ActionType.BUY_DEV_CARD:
        return ChanceKind.DRAW, counters.draw, Counter(state.dev_card_deck)
    if action.type in (ActionType.STEAL_RESOURCE, ActionType.PLAY_KNIGHT):
        target = action.payload.get("target_player")
        if target is not None:
            return ChanceKind.STEAL, counters.steal, dict(state.players[int(target)].resources)
    return None


def apply_action(
    state: GameState,
    action: Action,
    rng: random.Random | None = None,
    *,
    chance: ChanceSource | None = None,
    outcome: ChanceOutcome | None = None,
) -> GameState:
    """Apply a legal decision to a clone and record any resolved chance outcome.

    Chance events require ``chance``, a legacy ``rng``, or one validated
    ``outcome``. Deterministic actions may omit all three. ``rng`` retains the
    legacy draw order and RNG consumption for existing callers.
    """
    return _apply_action(state, action, rng, chance=chance, outcome=outcome, checked=True, record_history=True)


def apply_legal_action(
    state: GameState,
    action: Action,
    rng: random.Random | None = None,
    *,
    chance: ChanceSource | None = None,
    outcome: ChanceOutcome | None = None,
    record_history: bool = True,
) -> GameState:
    """Apply an action already generated by ``get_legal_actions`` for this state.

    The caller must use an unchanged generated action and position. Chance
    resolution is the same as for ``apply_action``. With ``record_history=False``,
    the successor has an empty action log and retains the public dev-card totals.

    This path always raises ``IllegalActionError`` (a ``ValueError``) when the
    actor is not ``state.current_player`` or the action type does not belong to
    ``state.phase``. It checks nothing else: any other illegal action is undefined
    behaviour and can silently corrupt the successor. Use ``apply_action`` for
    untrusted input. To debug a caller, set ``CATAN_ENGINE_CHECK_FAST=1`` or
    ``rules.CHECK_FAST_PATH = True`` to run the full ``is_legal_action`` check here.
    """
    return _apply_action(state, action, rng, chance=chance, outcome=outcome, checked=False, record_history=record_history)


class SearchSuccessorCache:
    """Bounded LRU for history-free successors, scoped to a search decision.

    Supply an unchanged generated action, as for ``apply_legal_action``. For a
    chance action, resolve the event first and supply its outcome explicitly.
    Every call returns a mutable, detached search state. Scope each instance to
    one search worker and discard it when the decision is over.
    """

    def __init__(self, maxsize: int = 128) -> None:
        if type(maxsize) is not int or maxsize < 1:
            raise ValueError("maxsize must be a positive integer")
        self._maxsize = maxsize
        self._entries: OrderedDict[tuple, GameState] = OrderedDict()

    def apply(self, state: GameState, action: Action, *, outcome: ChanceOutcome | None = None) -> GameState:
        invalid_steal = isinstance(outcome, StealOutcome) and not isinstance(outcome.resource, (Resource, type(None)))
        invalid_draw = isinstance(outcome, DrawOutcome) and not isinstance(outcome.card, DevCard)
        if invalid_steal or invalid_draw or not isinstance(outcome, (RollOutcome, StealOutcome, DrawOutcome, type(None))):
            # Validate malformed outcomes on the same path as an uncached transition.
            return apply_legal_action(state, action, outcome=outcome, record_history=False)
        key = (state._search_key(), action_key(action), outcome)
        cached = self._entries.get(key)
        if cached is not None:
            if CHECK_FAST_PATH:
                if not is_legal_action(state, action):
                    raise IllegalActionError(f"illegal action: {action}")
                _assert_scoring_cache(state, cached, awards_updated=action.type in _AWARD_UPDATE_ACTIONS)
            self._entries.move_to_end(key)
            return cached.clone_for_search()
        successor = apply_legal_action(state, action, outcome=outcome, record_history=False)
        self._entries[key] = successor.clone_for_search()
        if len(self._entries) > self._maxsize:
            self._entries.popitem(last=False)
        return successor


def _apply_action(
    state: GameState,
    action: Action,
    rng: random.Random | None,
    *,
    chance: ChanceSource | None,
    outcome: ChanceOutcome | None,
    checked: bool,
    record_history: bool,
) -> GameState:
    if (rng is not None) + (chance is not None) + (outcome is not None) > 1:
        raise ValueError("pass only one of chance, rng, or outcome")
    if checked:
        action = canonicalize_action(action)
        if not is_legal_action(state, action):
            raise IllegalActionError(f"illegal action: {action}")
    else:
        if action.player_id != state.current_player or action.action_type not in _PHASE_ACTION_TYPES[state.phase]:
            raise IllegalActionError(
                f"illegal action for player {state.current_player} in {state.phase.name}: {action}"
            )
        if CHECK_FAST_PATH and not is_legal_action(state, action):
            raise IllegalActionError(f"illegal action: {action}")
    if rng is not None:
        top_card = state.dev_card_deck[0] if state.dev_card_deck else None
        chance = _LegacyRandomChance(rng, top_card)
    if outcome is not None:
        pending = pending_chance(state, action)
        if pending is None:
            raise ValueError("this action has no chance outcome")
        kind, ordinal, _ = pending
        chance = ScriptedChance({(kind, ordinal): outcome})
    # Win checks belong to the player whose turn the action happens in, not the chooser:
    # a discarder acting during the roller's turn can't win on that action.
    turn_owner = state.turn_owner()
    new_state = state.clone() if record_history else state.clone_for_search()
    resolved: ChanceOutcome | None = None

    if action.action_type == ActionType.PLACE_SETTLEMENT:
        _apply_place_settlement(new_state, action)
    elif action.action_type == ActionType.PLACE_ROAD:
        _apply_place_setup_road(new_state, action)
    elif action.action_type == ActionType.ROLL_DICE:
        resolved = _apply_roll_dice(new_state, action, chance)
    elif action.action_type == ActionType.DISCARD:
        _apply_discard(new_state, action)
    elif action.action_type == ActionType.MOVE_ROBBER:
        _apply_move_robber(new_state, action)
    elif action.action_type == ActionType.STEAL_RESOURCE:
        resolved = _apply_steal(new_state, action, chance)
    elif action.action_type == ActionType.BUILD_ROAD:
        _apply_build_road(new_state, action, free=new_state.pending_road_building > 0)
    elif action.action_type == ActionType.BUILD_SETTLEMENT:
        _apply_build_settlement(new_state, action)
    elif action.action_type == ActionType.BUILD_CITY:
        _apply_build_city(new_state, action)
    elif action.action_type == ActionType.BUY_DEV_CARD:
        resolved = _apply_buy_dev_card(new_state, action, chance)
    elif action.action_type == ActionType.PLAY_KNIGHT:
        resolved = _apply_play_knight(new_state, action, chance)
    elif action.action_type == ActionType.PLAY_ROAD_BUILDING:
        _apply_play_road_building(new_state, action)
    elif action.action_type == ActionType.PLAY_YEAR_OF_PLENTY:
        _apply_play_year_of_plenty(new_state, action)
    elif action.action_type == ActionType.PLAY_MONOPOLY:
        _apply_play_monopoly(new_state, action)
    elif action.action_type == ActionType.MARITIME_TRADE:
        _apply_maritime_trade(new_state, action)
    elif action.action_type == ActionType.END_TURN:
        _apply_end_turn(new_state)
    else:
        raise ValueError(f"unhandled action {action.action_type}")

    awards_updated = action.type in _AWARD_UPDATE_ACTIONS
    if awards_updated:
        update_awards(new_state)
    if record_history:
        entry = action.to_dict()
        if action.action_type == ActionType.STEAL_RESOURCE:
            # The legacy legality check accepts extra payload keys. Log only the decision.
            entry["payload"] = {"target_player": int(action.payload["target_player"])}
        if isinstance(resolved, DrawOutcome):
            entry["_private"] = {"chance": outcome_to_dict(resolved)}
        elif resolved is not None:
            entry["chance"] = outcome_to_dict(resolved)
        new_state.action_log.append(entry)
    else:
        new_state._record_unlogged_dev_play(action.type, action.player_id)
    if new_state.phase != Phase.GAME_OVER:
        _maybe_win(new_state, turn_owner)
    if action.action_type == ActionType.END_TURN and new_state.phase != Phase.GAME_OVER:
        # A player who already sits at the target wins as soon as their turn begins.
        _maybe_win(new_state, new_state.turn_owner())
    if CHECK_FAST_PATH:
        _assert_scoring_cache(state, new_state, awards_updated=awards_updated)
    return new_state


def can_place_settlement(state: GameState, node_id: int, *, setup: bool, player_id: int) -> bool:
    return _settlement_site_open(state, node_id, state.occupied_nodes()) and (
        setup or not state.players[player_id].roads.isdisjoint(state.board.get_edges_for_node(node_id))
    )


def _settlement_site_open(state: GameState, node_id: int, occupied: Mapping[int, int]) -> bool:
    return node_id not in occupied and all(neighbor not in occupied for neighbor in state.board.get_adjacent_nodes(node_id))


def can_build_road(state: GameState, player_id: int, edge_id: int) -> bool:
    if edge_id in state.occupied_edges():
        return False
    edge = state.board.edges[edge_id]
    occupied_nodes = state.occupied_nodes()
    roads = state.players[player_id].roads
    for node_id in (edge.node_a, edge.node_b):
        owner = occupied_nodes.get(node_id)
        if owner == player_id:
            return True
        if owner is not None and owner != player_id:
            continue
        if not roads.isdisjoint(state.board.get_edges_for_node(node_id)):
            return True
    return False


def maritime_trade_ratio(state: GameState, player_id: int, resource: Resource) -> int:
    ratio = 4
    player = state.players[player_id]
    for node_id in player.settlements | player.cities:
        port = state.board.nodes[node_id].port
        if port is None:
            continue
        if port.kind == "generic":
            ratio = min(ratio, port.ratio)
        elif port.resource == resource:
            ratio = min(ratio, port.ratio)
    return ratio


def _setup_road_actions(state: GameState) -> list[Action]:
    if state.pending_setup_node is None:
        return []
    occupied = state.occupied_edges()
    return [
        Action(ActionType.PLACE_ROAD, state.current_player, {"edge_id": edge_id})
        for edge_id in state.board.get_edges_for_node(state.pending_setup_node)
        if edge_id not in occupied
    ]


def _is_legal_discard(state: GameState, action: Action) -> bool:
    if action.type != ActionType.DISCARD or not state.pending_discards or action.player_id != min(state.pending_discards):
        return False
    resources = action.payload.get("resources")
    if len(action.payload) != 1 or not isinstance(resources, dict):
        return False
    player = state.players[action.player_id]
    for name, count in resources.items():
        resource = _DISCARD_RESOURCES.get(name)
        if resource is None or count not in range(1, player.resources[resource] + 1):
            return False
    return sum(resources.values()) == player.total_resources() // 2


def iter_discard_actions(state: GameState) -> Iterator[Action]:
    """Yield legal discard bundles in list order so callers can stop between bundles."""
    if state.phase != Phase.DISCARD or not state.pending_discards:
        return
    player_id = min(state.pending_discards)
    player = state.players[player_id]
    hand = player.resources
    capacity = [0] * (len(ALL_RESOURCES) + 1)
    for index in reversed(range(len(ALL_RESOURCES))):
        capacity[index] = capacity[index + 1] + hand[ALL_RESOURCES[index]]
    for bundle in _discard_bundles(hand, capacity, 0, player.total_resources() // 2, {}):
        yield Action(ActionType.DISCARD, player_id, {"resources": bundle})


def _discard_bundles(
    hand: Mapping[Resource, int], capacity: list[int], index: int, remaining: int, bundle: dict[str, int],
) -> Iterator[dict[str, int]]:
    if remaining == 0:
        yield bundle.copy()
        return
    resource = ALL_RESOURCES[index]
    # Prune prefixes that the rest of the hand cannot complete.
    lower = max(0, remaining - capacity[index + 1])
    for count in range(lower, min(hand[resource], remaining) + 1):
        if count:
            bundle[resource.name] = count
        yield from _discard_bundles(hand, capacity, index + 1, remaining - count, bundle)
    bundle.pop(resource.name, None)


def _main_actions(state: GameState) -> list[Action]:
    player_id = state.current_player
    player = state.players[player_id]
    if state.pending_road_building > 0:
        if player.roads_remaining > 0:
            frontier = _road_frontier(state, _road_nodes(state), state.occupied_nodes(), state.occupied_edges())
            if frontier:
                return [Action(ActionType.BUILD_ROAD, player_id, {"edge_id": edge_id}) for edge_id in sorted(frontier)]
        return [Action(ActionType.END_TURN, player_id)]

    settlements = player.settlements_remaining > 0 and player.has_resources(SETTLEMENT_COST)
    roads = player.roads_remaining > 0 and player.has_resources(ROAD_COST)
    playable = not player.played_dev_card_this_turn
    road_building = playable and player.dev_cards[DevCard.ROAD_BUILDING] > 0 and player.roads_remaining > 0
    knight = playable and player.dev_cards[DevCard.KNIGHT] > 0
    road_nodes = _road_nodes(state) if settlements or roads or road_building else set()
    occupied = state.occupied_nodes() if settlements or roads or road_building or knight else {}
    occupied_edges = state.occupied_edges() if roads or road_building else {}
    frontier = _road_frontier(state, road_nodes, occupied, occupied_edges) if roads or road_building else set()

    actions: list[Action] = []
    actions.extend(_build_city_actions(state))
    if settlements:
        actions.extend(
            Action(ActionType.BUILD_SETTLEMENT, player_id, {"node_id": node_id})
            for node_id in sorted(road_nodes)
            if _settlement_site_open(state, node_id, occupied)
        )
    if roads:
        actions.extend(Action(ActionType.BUILD_ROAD, player_id, {"edge_id": edge_id}) for edge_id in sorted(frontier))
    actions.extend(_buy_dev_card_actions(state))
    bank = state.bank_counts()
    if playable:
        actions.extend(_dev_card_actions(state, bank, occupied, occupied_edges, frontier))
    actions.extend(_maritime_trade_actions(state, bank))
    actions.append(Action(ActionType.END_TURN, player_id))
    return actions


def _road_nodes(state: GameState) -> set[int]:
    nodes: set[int] = set()
    edges = state.board.edges
    for edge_id in state.current_player_state().roads:
        edge = edges[edge_id]
        nodes.update((edge.node_a, edge.node_b))
    return nodes


def _road_frontier(
    state: GameState, road_nodes: set[int], occupied: Mapping[int, int], occupied_edges: Mapping[int, int],
) -> set[int]:
    player_id = state.current_player
    connected = road_nodes | {node_id for node_id, owner in occupied.items() if owner == player_id}
    available = {
        edge_id
        for node_id in connected if occupied.get(node_id, player_id) == player_id
        for edge_id in state.board.get_edges_for_node(node_id)
    }
    return available.difference(occupied_edges)


def _build_city_actions(state: GameState) -> list[Action]:
    player = state.players[state.current_player]
    if player.cities_remaining <= 0 or not player.has_resources(CITY_COST):
        return []
    return [
        Action(ActionType.BUILD_CITY, state.current_player, {"node_id": node_id})
        for node_id in sorted(player.settlements)
    ]


def _buy_dev_card_actions(state: GameState) -> list[Action]:
    player = state.players[state.current_player]
    if state.dev_card_deck and player.has_resources(DEV_CARD_COST):
        return [Action(ActionType.BUY_DEV_CARD, state.current_player)]
    return []


def _dev_card_actions(
    state: GameState, bank: Mapping[Resource, int], occupied: Mapping[int, int],
    occupied_edges: Mapping[int, int], frontier: set[int],
) -> list[Action]:
    player = state.players[state.current_player]
    actions: list[Action] = []
    if player.dev_cards[DevCard.KNIGHT] > 0:
        for hex_id in state.board.hex_ids:
            if not can_place_robber_on_hex(state, hex_id, state.current_player, occupied=occupied):
                continue
            targets = eligible_steal_targets(state, hex_id, state.current_player, occupied=occupied)
            if targets:
                for target in targets:
                    actions.append(Action(ActionType.PLAY_KNIGHT, state.current_player, {"robber_hex_id": hex_id, "target_player": target}))
            else:
                actions.append(Action(ActionType.PLAY_KNIGHT, state.current_player, {"robber_hex_id": hex_id}))
    if player.dev_cards[DevCard.ROAD_BUILDING] > 0:
        actions.extend(_road_building_dev_actions(state, frontier, occupied, occupied_edges))
    if player.dev_cards[DevCard.YEAR_OF_PLENTY] > 0:
        actions.extend(_year_of_plenty_actions(state, bank))
    if player.dev_cards[DevCard.MONOPOLY] > 0:
        for resource in ALL_RESOURCES:
            actions.append(Action(ActionType.PLAY_MONOPOLY, state.current_player, {"resource": resource.name}))
    return actions


def _year_of_plenty_actions(state: GameState, bank: Mapping[Resource, int]) -> list[Action]:
    available = [resource for resource in ALL_RESOURCES if bank[resource] > 0]
    pairs = [
        Action(ActionType.PLAY_YEAR_OF_PLENTY, state.current_player, {"resources": [first.name, second.name]})
        for index, first in enumerate(available)
        for second in available[index:]
        if first != second or bank[first] >= 2
    ]
    if len(available) == 1 and not pairs and state.config.year_of_plenty_single_on_shortage:
        return [Action(ActionType.PLAY_YEAR_OF_PLENTY, state.current_player, {"resources": [available[0].name]})]
    return pairs


def _road_building_dev_actions(
    state: GameState, frontier: set[int], occupied: Mapping[int, int], occupied_edges: Mapping[int, int],
) -> list[Action]:
    player_id = state.current_player
    first_roads = sorted(frontier)
    actions = [Action(ActionType.PLAY_ROAD_BUILDING, player_id, {"edge_ids": [edge_id]}) for edge_id in first_roads]
    if state.players[player_id].roads_remaining <= 1:
        return actions
    for first in first_roads:
        edge = state.board.edges[first]
        # Only the new road's endpoints can extend the existing frontier.
        second_roads = set(frontier)
        for node_id in (edge.node_a, edge.node_b):
            if occupied.get(node_id, player_id) == player_id:
                second_roads.update(state.board.get_edges_for_node(node_id))
        second_roads.difference_update(occupied_edges)
        second_roads.discard(first)
        actions.extend(
            Action(ActionType.PLAY_ROAD_BUILDING, player_id, {"edge_ids": [first, second]})
            for second in sorted(second_roads)
        )
    return actions


def _maritime_trade_actions(state: GameState, bank: Mapping[Resource, int]) -> list[Action]:
    player = state.players[state.current_player]
    actions: list[Action] = []
    for give in ALL_RESOURCES:
        ratio = maritime_trade_ratio(state, state.current_player, give)
        if player.resources[give] < ratio:
            continue
        for receive in ALL_RESOURCES:
            if receive == give or bank[receive] <= 0:
                continue
            actions.append(
                Action(
                    ActionType.MARITIME_TRADE,
                    state.current_player,
                    {"give": give.name, "give_count": ratio, "receive": receive.name},
                )
            )
    return actions


def _apply_place_settlement(state: GameState, action: Action) -> None:
    node_id = int(action.payload["node_id"])
    player = state.players[action.player_id]
    player.settlements.add(node_id)
    player.settlements_remaining -= 1
    state._invalidate_road_length(state.opponent_id(action.player_id))
    state._invalidate_victory_points(action.player_id)
    state.pending_setup_node = node_id
    if state.setup_step in (4, 6):
        bank = state.bank_counts()
        player.add_resources({
            resource: min(amount, bank[resource])
            for resource, amount in state.board.starting_resources(node_id)
            if bank[resource] > 0
        })
    _advance_setup(state)


def _apply_place_setup_road(state: GameState, action: Action) -> None:
    _place_road_piece(state, action.player_id, int(action.payload["edge_id"]))
    state.pending_setup_node = None
    _advance_setup(state)


def _advance_setup(state: GameState) -> None:
    state.setup_step += 1
    setup_order = _setup_order(state.config.starting_player)
    if state.setup_step >= len(setup_order):
        state.current_player = state.config.starting_player
        state.phase = Phase.ROLL
        return
    state.current_player, state.phase = setup_order[state.setup_step]


def _setup_order(starting_player: int) -> list[tuple[int, Phase]]:
    first = int(starting_player)
    second = 1 - first
    players = [first, first, second, second, second, second, first, first]
    return list(zip(players, SETUP_PHASES, strict=True))


def _require_chance(chance: ChanceSource | None) -> ChanceSource:
    if chance is None:
        raise ChanceSourceRequired("chance resolution requires an explicit chance, rng, or outcome")
    return chance


def _apply_roll_dice(state: GameState, action: Action, chance: ChanceSource | None) -> RollOutcome:
    outcome = _require_chance(chance).roll(state.chance_counters.roll, roll_context(state, action.player_id))
    value = outcome.total
    state.chance_counters.roll += 1
    state.dice_roll = value
    if value == 7:
        state.seven_roll_history.append(action.player_id)
        state.pending_discards = {player_id for player_id, player in enumerate(state.players) if player.total_resources() > state.config.discard_limit}
        state.pending_robber_player = action.player_id
        if state.pending_discards:
            state.current_player = min(state.pending_discards)
            state.phase = Phase.DISCARD
        else:
            state.current_player = action.player_id
            state.phase = Phase.MOVE_ROBBER
    else:
        _distribute_resources(state, value)
        state.phase = Phase.MAIN
        state.current_player = action.player_id
    return outcome


def _apply_discard(state: GameState, action: Action) -> None:
    resources = normalize_resources(action.payload["resources"])
    state.players[action.player_id].subtract_resources(resources)
    state.pending_discards.discard(action.player_id)
    if state.pending_discards:
        state.current_player = min(state.pending_discards)
    else:
        state.current_player = int(state.pending_robber_player)
        state.phase = Phase.MOVE_ROBBER


def _apply_move_robber(state: GameState, action: Action) -> None:
    hex_id = int(action.payload["hex_id"])
    state.board.robber_hex_id = hex_id
    state.pending_robber_player = None
    state.legal_steal_targets = eligible_steal_targets(state, hex_id, action.player_id)
    state.current_player = action.player_id
    state.phase = Phase.STEAL if state.legal_steal_targets else Phase.MAIN


def _apply_steal(state: GameState, action: Action, chance: ChanceSource | None) -> StealOutcome:
    outcome = _steal_resource(state, action.player_id, int(action.payload["target_player"]), chance)
    state.legal_steal_targets = []
    state.phase = Phase.MAIN
    return outcome


def _apply_build_road(state: GameState, action: Action, *, free: bool) -> None:
    if not free:
        state.players[action.player_id].subtract_resources(ROAD_COST)
    _place_road_piece(state, action.player_id, int(action.payload["edge_id"]))
    if state.pending_road_building:
        state.pending_road_building -= 1


def _apply_build_settlement(state: GameState, action: Action) -> None:
    player = state.players[action.player_id]
    player.subtract_resources(SETTLEMENT_COST)
    player.settlements.add(int(action.payload["node_id"]))
    player.settlements_remaining -= 1
    state._invalidate_road_length(state.opponent_id(action.player_id))
    state._invalidate_victory_points(action.player_id)


def _apply_build_city(state: GameState, action: Action) -> None:
    node_id = int(action.payload["node_id"])
    player = state.players[action.player_id]
    player.subtract_resources(CITY_COST)
    player.settlements.remove(node_id)
    player.cities.add(node_id)
    player.settlements_remaining += 1
    player.cities_remaining -= 1
    state._invalidate_road_length(state.opponent_id(action.player_id))
    state._invalidate_victory_points(action.player_id)


def _apply_buy_dev_card(state: GameState, action: Action, chance: ChanceSource | None) -> DrawOutcome:
    player = state.players[action.player_id]
    pool = Counter(state.dev_card_deck)
    outcome = _require_chance(chance).draw(state.chance_counters.draw, pool)
    outcome.validate(pool)
    player.subtract_resources(DEV_CARD_COST)
    state.dev_card_deck.remove(outcome.card)
    player.add_dev_card(outcome.card, new=True)
    if outcome.card == DevCard.VICTORY_POINT:
        state._invalidate_victory_points(action.player_id)
    state.chance_counters.draw += 1
    return outcome


def _apply_play_knight(state: GameState, action: Action, chance: ChanceSource | None) -> StealOutcome | None:
    player = state.players[action.player_id]
    player.remove_dev_card(DevCard.KNIGHT)
    player.played_dev_card_this_turn = True
    player.played_knights += 1
    state._army_award = None
    state.board.robber_hex_id = int(action.payload["robber_hex_id"])
    state.phase = Phase.MAIN
    target = action.payload.get("target_player")
    return None if target is None else _steal_resource(state, action.player_id, int(target), chance)


def _apply_play_road_building(state: GameState, action: Action) -> None:
    player = state.players[action.player_id]
    player.remove_dev_card(DevCard.ROAD_BUILDING)
    player.played_dev_card_this_turn = True
    for edge_id in action.payload.get("edge_ids", [])[:2]:
        _place_road_piece(state, action.player_id, int(edge_id))


def _apply_play_year_of_plenty(state: GameState, action: Action) -> None:
    player = state.players[action.player_id]
    player.remove_dev_card(DevCard.YEAR_OF_PLENTY)
    player.played_dev_card_this_turn = True
    for resource_name in action.payload["resources"]:
        player.resources[Resource(resource_name)] += 1


def _apply_play_monopoly(state: GameState, action: Action) -> None:
    resource = Resource[str(action.payload["resource"])]
    player = state.players[action.player_id]
    opponent = state.players[state.opponent_id(action.player_id)]
    player.remove_dev_card(DevCard.MONOPOLY)
    player.played_dev_card_this_turn = True
    amount = opponent.resources[resource]
    opponent.resources[resource] = 0
    player.resources[resource] += amount


def _apply_maritime_trade(state: GameState, action: Action) -> None:
    give = Resource[str(action.payload["give"])]
    receive = Resource[str(action.payload["receive"])]
    give_count = int(action.payload["give_count"])
    player = state.players[action.player_id]
    player.subtract_resources({give: give_count})
    player.resources[receive] += 1


def _apply_end_turn(state: GameState) -> None:
    player = state.players[state.current_player]
    for card, amount in player.new_dev_cards.items():
        player.dev_cards[card] += amount
        player.new_dev_cards[card] = 0
    player.played_dev_card_this_turn = False
    state.current_player = state.opponent_id(state.current_player)
    state.turn_number += 1
    state.phase = Phase.ROLL
    state.dice_roll = None
    state.pending_road_building = 0


def _place_road_piece(state: GameState, player_id: int, edge_id: int) -> None:
    player = state.players[player_id]
    player.roads.add(edge_id)
    player.roads_remaining -= 1
    state._invalidate_road_length(player_id)


def _distribute_resources(state: GameState, roll_value: int) -> None:
    demand = {resource: [0] * len(state.players) for resource in ALL_RESOURCES}
    for hex_tile, resource in state.board.production_for_roll(roll_value):
        for player_id, player in enumerate(state.players):
            if hex_tile.id == state.board.robber_hex_id and robber_blocks_player(state, player_id):
                continue
            amount = 0
            for node_id in hex_tile.node_ids:
                if node_id in player.settlements:
                    amount += 1
                if node_id in player.cities:
                    amount += 2
            demand[resource][player_id] += amount

    for resource, supply in state.bank_counts().items():
        owed = demand[resource]
        if supply <= 0 or (sum(owed) > supply and sum(amount > 0 for amount in owed) > 1):
            continue
        for player, amount in zip(state.players, owed, strict=True):
            player.resources[resource] += min(amount, supply)


def _steal_resource(state: GameState, thief_id: int, target_id: int, chance: ChanceSource | None) -> StealOutcome:
    target = state.players[target_id]
    outcome = _require_chance(chance).steal(state.chance_counters.steal, target.resources)
    outcome.validate(target.resources)
    resource = outcome.resource
    if resource is not None:
        target.resources[resource] -= 1
        state.players[thief_id].resources[resource] += 1
    state.chance_counters.steal += 1
    return outcome


class _LegacyRandomChance:
    """Adapt old callers without changing their shared RNG or top-card draws."""

    def __init__(self, rng: random.Random, top_card: DevCard | None) -> None:
        self._rng = rng
        self._top_card = top_card

    def roll(self, ordinal: int, ctx: RollContext) -> RollOutcome:
        return RollOutcome(roll_dice(ctx.player_id, self._rng, balanced=ctx.balanced, seven_history=ctx.seven_history))

    def steal(self, ordinal: int, hand: Mapping[Resource, int]) -> StealOutcome:
        cards = [resource for resource in ALL_RESOURCES for _ in range(hand.get(resource, 0))]
        return StealOutcome(self._rng.choice(cards) if cards else None)

    def draw(self, ordinal: int, pool: Mapping[DevCard, int]) -> DrawOutcome:
        if self._top_card is None:
            raise ValueError("cannot draw from an empty deck")
        return DrawOutcome(self._top_card)


def _maybe_win(state: GameState, player_id: int) -> None:
    if total_vp(state, player_id) >= state.config.target_vp:
        state.phase = Phase.GAME_OVER
        state.winner = player_id
