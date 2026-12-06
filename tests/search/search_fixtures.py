"""Hand-built MAIN-phase states for search candidate tests (T0.6)."""

from __future__ import annotations

from catan_engine.actions import Phase
from catan_engine.dev_cards import DevCard
from catan_engine.resources import Resource
from catan_engine.rules import update_awards
from catan_engine.state import GameConfig, GameState, initialize_game
from catan_engine.validation import _find_simple_path


def set_dev_cards(state: GameState, player_id: int, card: DevCard, count: int) -> None:
    """Set a player's playable count of ``card``, moving cards to/from the deck.

    Keeps development-card totals consistent, so the seat's observation can be
    determinized (the search builds its root world that way).
    """
    player = state.players[player_id]
    delta = count - player.dev_cards[card]
    for _ in range(delta):
        state.dev_card_deck.remove(card)
    for _ in range(-delta):
        state.dev_card_deck.append(card)
    player.dev_cards[card] = count


def set_played_knights(state: GameState, player_id: int, count: int) -> None:
    """Set a player's played knights, taking those knights out of the deck."""
    player = state.players[player_id]
    delta = count - player.played_knights
    for _ in range(delta):
        state.dev_card_deck.remove(DevCard.KNIGHT)
    for _ in range(-delta):
        state.dev_card_deck.append(DevCard.KNIGHT)
    player.played_knights = count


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
    set_dev_cards(state, 0, DevCard.VICTORY_POINT, 1)
    set_dev_cards(state, 0, DevCard.YEAR_OF_PLENTY, 1)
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
    set_dev_cards(state, 0, DevCard.VICTORY_POINT, 0)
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


def _main_turn(state: GameState) -> GameState:
    state.current_player = 0
    state.phase = Phase.MAIN
    state.setup_step = 99
    state.turn_number = 10
    update_awards(state)
    return state


def _path_player(state: GameState, path_edges: int, roads: int) -> tuple[list[int], list[int]]:
    """Give player 0 a settlement at the start of a simple path and its first ``roads`` roads."""
    nodes, edges = _find_simple_path(state.board, path_edges)
    player = state.players[0]
    player.settlements = {nodes[0]}
    player.settlements_remaining -= 1
    player.roads = set(edges[:roads])
    player.roads_remaining -= roads
    player.resources = {resource: 0 for resource in Resource}
    return nodes, edges


def end_turn_best_state() -> GameState:
    """Only 4:1 ore trades are possible; each one throws away 3 cards, so END_TURN is best."""
    state = initialize_game(GameConfig(starting_player=0), seed=0)
    _path_player(state, 1, 1)
    state.players[0].resources[Resource.ORE] = 4
    return _main_turn(state)


def road_building_one_road_win_state() -> GameState:
    """Target 4: settlement + VP card = 2 VP, 4 roads on a 5-edge path, a Road Building card.

    A single extra road reaches length 5 and Longest Road (+2), so a one-edge Road Building
    play wins (as does any two-edge play that includes a winning edge).
    """
    state = initialize_game(GameConfig(starting_player=0, target_vp=4), seed=0)
    _path_player(state, 5, 4)
    set_dev_cards(state, 0, DevCard.VICTORY_POINT, 1)
    set_dev_cards(state, 0, DevCard.ROAD_BUILDING, 1)
    return _main_turn(state)


def road_building_two_road_win_state() -> GameState:
    """Target 4: 2 VP and 3 roads, so only a two-edge Road Building play reaches length 5."""
    state = initialize_game(GameConfig(starting_player=0, target_vp=4), seed=0)
    _path_player(state, 5, 3)
    set_dev_cards(state, 0, DevCard.VICTORY_POINT, 1)
    set_dev_cards(state, 0, DevCard.ROAD_BUILDING, 1)
    return _main_turn(state)


def two_road_near_win_state() -> GameState:
    """Same as the two-road position but with lumber + brick and no card: one road can't win.

    Player 0 is within Longest Road range, so every road is win-scanned (and must not be
    re-applied when it is previewed).
    """
    state = initialize_game(GameConfig(starting_player=0, target_vp=4), seed=0)
    _path_player(state, 5, 3)
    set_dev_cards(state, 0, DevCard.VICTORY_POINT, 1)
    state.players[0].resources[Resource.LUMBER] = 1
    state.players[0].resources[Resource.BRICK] = 1
    return _main_turn(state)


def knight_win_state() -> GameState:
    """Target 4: 2 VP, 2 played knights and a playable knight; Largest Army (+2) wins.

    Player 1 has a settlement and a mixed hand, so knights can target a steal whose outcome
    is random while the win is not. Friendly robber is off so the 1-VP opponent is a target.
    """
    state = initialize_game(GameConfig(starting_player=0, target_vp=4, friendly_robber=False), seed=0)
    nodes, _edges = _path_player(state, 1, 1)
    player = state.players[0]
    set_dev_cards(state, 0, DevCard.VICTORY_POINT, 1)
    set_dev_cards(state, 0, DevCard.KNIGHT, 1)
    set_played_knights(state, 0, 2)
    opponent = state.players[1]
    far_node = max(state.board.nodes)
    opponent.settlements = {far_node}
    opponent.settlements_remaining -= 1
    opponent.resources = {resource: 0 for resource in Resource}
    opponent.resources[Resource.ORE] = 2
    opponent.resources[Resource.GRAIN] = 1
    opponent.resources[Resource.WOOL] = 1
    return _main_turn(state)


def hidden_vp_draw_state() -> GameState:
    """Target 4: 3 VP and the dev-card deck's top card is a VP card.

    Buying it would win, but the deck order is hidden, so it is not a guaranteed win.
    """
    state = initialize_game(GameConfig(starting_player=0, target_vp=4), seed=0)
    _path_player(state, 1, 1)
    player = state.players[0]
    set_dev_cards(state, 0, DevCard.VICTORY_POINT, 2)
    player.resources[Resource.WOOL] = 1
    player.resources[Resource.GRAIN] = 1
    player.resources[Resource.ORE] = 1
    state.dev_card_deck.remove(DevCard.VICTORY_POINT)  # a VP card on top of the deck
    state.dev_card_deck.insert(0, DevCard.VICTORY_POINT)
    return _main_turn(state)


def many_actions_state() -> GameState:
    """Big hand plus every dev card: ~100 legal MAIN actions across all types."""
    state = trade_heavy_state()
    for card in (DevCard.KNIGHT, DevCard.YEAR_OF_PLENTY, DevCard.MONOPOLY, DevCard.ROAD_BUILDING):
        set_dev_cards(state, 0, card, 1)
    state.players[1].settlements = {max(state.board.nodes)}
    state.players[1].resources = {resource: 2 for resource in Resource}
    return state


def discard_state() -> GameState:
    """Player 0 holds 15 cards and must discard 7 after a 7."""
    state = initialize_game(GameConfig(starting_player=0), seed=0)
    _path_player(state, 1, 1)
    state.players[0].resources = {resource: 3 for resource in Resource}
    state.current_player = 0
    state.phase = Phase.DISCARD
    state.setup_step = 99
    state.turn_number = 10
    state.pending_discards = {0}
    return state


def logged_dev_plays_state() -> GameState:
    """A real mid-game position where Year of Plenty, Monopoly and Road Building were
    played through the engine (so they live only in the action log).

    Player 0 plays Year of Plenty and ends the turn; player 1 rolls, plays Monopoly and
    ends the turn; player 0 rolls and plays Road Building. Player 0 is then in MAIN.
    """
    from catan_engine.actions import Action, ActionType
    from catan_engine.chance import RollOutcome
    from catan_engine.rules import apply_action, get_legal_actions

    state = initialize_game(GameConfig(starting_player=0), seed=0)
    _path_player(state, 3, 2)  # player 0: settlement + 2 roads, room for Road Building
    far = max(state.board.nodes)
    state.players[1].settlements = {far}
    state.players[1].settlements_remaining -= 1
    for player in state.players:
        player.resources = {resource: 1 for resource in Resource}
    set_dev_cards(state, 0, DevCard.YEAR_OF_PLENTY, 1)
    set_dev_cards(state, 0, DevCard.ROAD_BUILDING, 1)
    set_dev_cards(state, 1, DevCard.MONOPOLY, 1)
    state.current_player = 0
    state.phase = Phase.MAIN
    state.setup_step = 99
    state.turn_number = 10
    update_awards(state)

    def play(action_type: ActionType) -> None:
        nonlocal state
        action = next(a for a in get_legal_actions(state) if a.action_type == action_type)
        state = apply_action(state, action)

    def roll(player_id: int) -> None:
        nonlocal state
        state = apply_action(state, Action(ActionType.ROLL_DICE, player_id), outcome=RollOutcome(6))

    play(ActionType.PLAY_YEAR_OF_PLENTY)
    play(ActionType.END_TURN)
    roll(1)
    play(ActionType.PLAY_MONOPOLY)
    play(ActionType.END_TURN)
    roll(0)
    play(ActionType.PLAY_ROAD_BUILDING)
    assert state.phase == Phase.MAIN and state.current_player == 0
    return state


# --- T3.1 chooser-correct search ---------------------------------------------------------

CONTESTED_NODE = 21  # seed-0 board: 13 pips, reachable by both players' two-road chains


def _edge_between(state: GameState, node_a: int, node_b: int) -> int:
    for edge_id in state.board.get_edges_for_node(node_a):
        if state.board.get_opposite_node(edge_id, node_a) == node_b:
            return edge_id
    raise ValueError(f"no edge between {node_a} and {node_b}")


def _place(state: GameState, player_id: int, settlement: int, path: list[int]) -> None:
    player = state.players[player_id]
    player.settlements.add(settlement)
    player.settlements_remaining -= 1
    nodes = [settlement, *path]
    for node_a, node_b in zip(nodes, nodes[1:]):
        player.roads.add(_edge_between(state, node_a, node_b))
        player.roads_remaining -= 1


def contested_spot_state(to_move: int) -> GameState:
    """Node 21 is the only settlement spot for both players (roads 33-27-21 and 26-20-21).

    Player 1 also has a weaker spot of its own (node 45, 10 pips) via a second settlement
    and chain 53-50-45, so its settlement choice is a real ranking question. Its roads are
    two separate 2-chains, so no single road comes near Longest Road. Both hands are empty; callers add
    resources. ``to_move`` is the MAIN-phase chooser.
    """
    state = initialize_game(GameConfig(starting_player=0), seed=0)
    for player in state.players:
        player.resources = {resource: 0 for resource in Resource}
    _place(state, 0, 33, [27, CONTESTED_NODE])
    _place(state, 1, 26, [20, CONTESTED_NODE])
    _place(state, 1, 53, [50, 45])
    state.current_player = to_move
    state.phase = Phase.MAIN
    state.setup_step = 99
    state.turn_number = 10
    update_awards(state)
    return state
