"""Rules versioning of serialized GameState (follow-up to T0.4/T0.5/T0.9).

States serialized before the corrected rules carry no `rules_version` and may hold a
Longest Road award the current rules would have cleared. Loading an active legacy state
re-derives it, so stale award VP can't end the game.
"""

from __future__ import annotations

import pytest

from catan_engine.actions import Action, ActionType, Phase
from catan_engine.chance import ChanceKind, DrawOutcome, ScriptedChance
from catan_engine.dev_cards import DevCard
from catan_engine.resources import Resource, normalize_resources
from catan_engine.rules import apply_action
from catan_engine.scoring import calculate_longest_road, total_vp
from catan_engine.state import LEGACY_RULES_VERSION, RULES_VERSION, GameConfig, GameState, initialize_game

TARGET = 6
THREE_ROADS = {11, 9, 10}  # nodes 13-7-6-12, length 3


def _stale_award_state() -> GameState:
    """Player 0 holds Longest Road with a 3-road network and sits at TARGET - 1 with it."""
    state = initialize_game(GameConfig(starting_player=0, target_vp=TARGET), seed=0)
    state.phase = Phase.MAIN
    state.current_player = 0
    state.turn_number = 20
    state.players[0].roads = set(THREE_ROADS)
    state.players[0].settlements = {13}
    state.players[0].cities = {24}
    state.players[1].roads = {0}
    state.longest_road_owner = 0  # stale: the old rules never cleared it below five
    state.players[0].resources = normalize_resources({Resource.WOOL: 1, Resource.GRAIN: 1, Resource.ORE: 1})
    state.dev_card_deck = [DevCard.VICTORY_POINT] + state.dev_card_deck
    assert (calculate_longest_road(state.board, state, 0), calculate_longest_road(state.board, state, 1)) == (3, 1)
    assert total_vp(state, 0) == TARGET - 1
    return state


def _legacy_dict(state: GameState) -> dict:
    data = state.to_dict()
    del data["rules_version"]
    return data


def test_to_dict_writes_current_rules_version():
    data = initialize_game(GameConfig(starting_player=0), seed=0).to_dict()
    assert data["rules_version"] == RULES_VERSION
    assert RULES_VERSION > LEGACY_RULES_VERSION


def test_legacy_load_clears_stale_award_and_purchase_does_not_win():
    loaded = GameState.from_dict(_legacy_dict(_stale_award_state()))
    assert loaded.longest_road_owner is None
    assert total_vp(loaded, 0) == TARGET - 3
    chance = ScriptedChance({(ChanceKind.DRAW, 0): DrawOutcome(DevCard.VICTORY_POINT)})
    after = apply_action(loaded, Action(ActionType.BUY_DEV_CARD, 0), chance=chance)
    assert after.players[0].new_dev_cards[DevCard.VICTORY_POINT] == 1
    assert after.winner is None  # before the fix the stale 2 VP made this purchase win
    assert after.phase == Phase.MAIN


def test_legacy_load_of_finished_game_keeps_recorded_result():
    state = _stale_award_state()
    state.phase = Phase.GAME_OVER
    state.winner = 0
    loaded = GameState.from_dict(_legacy_dict(state))
    assert loaded.longest_road_owner == 0
    assert loaded.winner == 0


def _far_path(state: GameState, length: int, avoid: set[int]) -> set[int]:
    """Edges of a simple path of `length` edges that doesn't touch or neighbour `avoid`."""
    board = state.board
    near = set(avoid) | {n for node in avoid for n in board.get_adjacent_nodes(node)}
    adjacency: dict[int, list[tuple[int, int]]] = {}
    for eid in sorted(board.edges):
        edge = board.edges[eid]
        if edge.node_a in near or edge.node_b in near:
            continue
        adjacency.setdefault(edge.node_a, []).append((edge.node_b, eid))
        adjacency.setdefault(edge.node_b, []).append((edge.node_a, eid))

    def extend(nodes, edges):
        if len(edges) == length:
            return set(edges)
        for nxt, eid in adjacency[nodes[-1]]:
            if nxt not in nodes:
                found = extend(nodes + [nxt], edges + [eid])
                if found:
                    return found
        return None

    for start in sorted(adjacency):
        found = extend([start], [])
        if found:
            return found
    raise AssertionError("no far path")


def test_legacy_load_recomputes_blocked_loop_award():
    """Hex-0 loop + spur through an opponent settlement scored 7 under the old traversal.

    With a 7-road challenger the old engine left the incumbent the award on a 7-7 tie.
    The fixed traversal scores the incumbent 6, so loading transfers the award.
    """
    state = initialize_game(GameConfig(starting_player=0), seed=0)
    state.phase = Phase.MAIN
    ring = {26, 20, 11, 9, 10, 18, 27}
    state.players[0].roads = set(ring)
    state.players[1].settlements = {18}
    hex0_area = {18, 19, 13, 7, 6, 12, 24}
    state.players[1].roads = _far_path(state, 7, hex0_area)
    assert calculate_longest_road(state.board, state, 1) == 7
    state.longest_road_owner = 0
    loaded = GameState.from_dict(_legacy_dict(state))
    assert calculate_longest_road(loaded.board, loaded, 0) == 6
    assert loaded.longest_road_owner == 1


def test_current_version_round_trip_is_not_rederived():
    state = _stale_award_state()
    loaded = GameState.from_dict(state.to_dict())
    assert loaded.longest_road_owner == 0  # trusted: written by the current engine
    assert loaded.to_dict() == state.to_dict()


def test_newer_rules_version_is_rejected():
    data = initialize_game(GameConfig(starting_player=0), seed=0).to_dict()
    data["rules_version"] = RULES_VERSION + 1
    with pytest.raises(ValueError, match="rules_version"):
        GameState.from_dict(data)
