"""Hand-built MAIN-phase states for search candidate tests (T0.6)."""

from __future__ import annotations

from catan_engine.actions import Phase
from catan_engine.dev_cards import DevCard
from catan_engine.resources import Resource
from catan_engine.rules import update_awards
from catan_engine.state import GameConfig, GameState, initialize_game
from catan_engine.validation import _find_simple_path


def winning_road_state() -> tuple[GameState, int]:
    """Target-4 game where player 0's fifth road wins (Longest Road +2 VP).

    Player 0: settlement at the path start (1 VP), roads on the first 4 path edges,
    1 hidden VP card (1 VP), a playable Year of Plenty, and exactly 1 lumber + 1 brick.
    Building the fifth road reaches length 5, takes Longest Road and hits 4 VP.
    Returns ``(state, winning_edge_id)``.
    """
    state = initialize_game(GameConfig(starting_player=0, target_vp=4), seed=0)
    nodes, edges = _find_simple_path(state.board, 5)
    player = state.players[0]
    player.settlements = {nodes[0]}
    player.settlements_remaining -= 1
    player.roads = set(edges[:4])
    player.roads_remaining -= 4
    player.dev_cards[DevCard.VICTORY_POINT] = 1
    player.dev_cards[DevCard.YEAR_OF_PLENTY] = 1
    player.resources = {resource: 0 for resource in Resource}
    player.resources[Resource.LUMBER] = 1
    player.resources[Resource.BRICK] = 1
    state.current_player = 0
    state.phase = Phase.MAIN
    state.setup_step = 99
    state.turn_number = 10
    update_awards(state)
    return state, edges[4]


def year_of_plenty_heavy_state() -> GameState:
    """The winning-road position without the VP card: no win, 25 Year of Plenty variants."""
    state, _edge = winning_road_state()
    state.players[0].dev_cards[DevCard.VICTORY_POINT] = 0
    return state


def trade_only_state() -> GameState:
    """Player 0 can only make maritime trades or end the turn (no buildable cost covered)."""
    state = initialize_game(GameConfig(starting_player=0), seed=0)
    nodes, edges = _find_simple_path(state.board, 1)
    player = state.players[0]
    player.settlements = {nodes[0]}
    player.settlements_remaining -= 1
    player.roads = set(edges)
    player.roads_remaining -= 1
    player.resources = {resource: 0 for resource in Resource}
    player.resources[Resource.LUMBER] = 4
    player.resources[Resource.WOOL] = 4
    player.resources[Resource.ORE] = 4
    state.current_player = 0
    state.phase = Phase.MAIN
    state.setup_step = 99
    state.turn_number = 10
    return state


def trade_heavy_state() -> GameState:
    """Player 0 holds a large hand but no settlement spots: many maritime trades, few builds."""
    state = initialize_game(GameConfig(starting_player=0), seed=0)
    nodes, edges = _find_simple_path(state.board, 1)
    player = state.players[0]
    player.settlements = {nodes[0]}
    player.settlements_remaining -= 1
    player.roads = set(edges)
    player.roads_remaining -= 1
    player.resources = {resource: 4 for resource in Resource}
    state.current_player = 0
    state.phase = Phase.MAIN
    state.setup_step = 99
    state.turn_number = 10
    return state
