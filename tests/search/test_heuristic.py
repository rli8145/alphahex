import random
from dataclasses import replace

import pytest

from catan_bots.mcts_bot import MCTSBot
from catan_bots.search.heuristic import (
    HeuristicOptions,
    opening_production_value,
    road_target_scorer,
    trade_scorer,
)
from catan_engine.board import Board
from catan_engine.observation import create_observation
from catan_engine.resources import HexType, Resource
from catan_engine.rules import apply_action, get_legal_actions
from catan_engine.state import initialize_game
from catan_eval.agents import create_agent

from search_fixtures import _path_player, discard_state, trade_heavy_state


def test_discard_preserves_affordable_settlement_for_acting_seat():
    state = discard_state()
    _path_player(state, 2, 2)
    player = state.players[0]
    player.resources.update(LUMBER=2, BRICK=2, WOOL=3, GRAIN=1, ORE=2)
    state.pending_robber_player = 1
    observation = create_observation(state, 0)
    legal = get_legal_actions(state)
    for enabled in (False, True):
        bot = MCTSBot(heuristic_options=HeuristicOptions(discard=enabled), use_value_network=False)
        action = bot.choose_action(observation, legal, random.Random(1))
        assert action in legal
        retained = apply_action(state, action).players[0].resources
        assert all(retained[resource] for resource in (
            Resource.LUMBER, Resource.BRICK, Resource.WOOL, Resource.GRAIN
        )) == enabled


def test_opening_prefers_more_roll_numbers_at_equal_resource_coverage():
    state = initialize_game(seed=2)
    board = state.board
    left, right = next(
        (left, right)
        for left in state.board.nodes
        for right in state.board.nodes
        if len(state.board.get_hexes_for_node(left)) == len(state.board.get_hexes_for_node(right)) == 3
        and not set(state.board.get_hexes_for_node(left)).intersection(state.board.get_hexes_for_node(right))
    )
    hexes = dict(board.hexes)
    for node in (left, right):
        for tile_id, kind in zip(state.board.get_hexes_for_node(node), (HexType.GRAIN, HexType.ORE, HexType.BRICK)):
            hexes[tile_id] = replace(hexes[tile_id], hex_type=kind, number_token=6)
    state.board = Board(hexes, board.nodes, board.edges, board.robber_hex_id)
    repeated = opening_production_value(state, (left, right))
    tile_id = board.get_hexes_for_node(right)[0]
    hexes[tile_id] = replace(hexes[tile_id], number_token=8)
    state.board = Board(hexes, board.nodes, board.edges, board.robber_hex_id)
    more_rolls = opening_production_value(state, (left, right))
    assert more_rolls > repeated
    hexes[tile_id] = replace(hexes[tile_id], hex_type=HexType.LUMBER)
    state.board = Board(hexes, board.nodes, board.edges, board.robber_hex_id)
    assert opening_production_value(state, (left, right)) > more_rolls


def test_roads_advance_an_open_site_but_cannot_extend_through_an_opponent():
    state = initialize_game(seed=0)
    nodes, edges = _path_player(state, 4, 1)
    player = state.players[0]
    player.roads_remaining = 3
    new_site = nodes[4]
    score = road_target_scorer(state, 0, lambda node: 10.0 if node == new_site else 0.0)
    assert score(edges[1:2]) > 0.0
    assert score(edges[1:3]) > score(edges[1:2])

    state.players[1].settlements.add(nodes[2])
    score = road_target_scorer(state, 0, lambda node: 10.0 if node == new_site else 0.0)
    assert score(edges[1:2]) == 0.0


def test_trade_values_unlocked_build_and_accounts_for_cards_spent():
    state = trade_heavy_state()
    hand = state.players[0].resources
    hand.update(LUMBER=0, BRICK=1, WOOL=4, GRAIN=1, ORE=4)
    score = trade_scorer(state, 0)
    assert score(Resource.WOOL, Resource.GRAIN, 4) > 0.0
    assert score(Resource.ORE, Resource.GRAIN, 4) < 0.0
    state.players[0].cities_remaining = 0
    assert trade_scorer(state, 0)(Resource.WOOL, Resource.GRAIN, 4) < 0.0


def test_arena_flags_are_independent_and_reproducible():
    agent = create_agent("heuristic:discard=1,opening=0,roads=1,trades=0")
    identity = agent.describe()
    assert identity["config"]["heuristic_options"] == {
        "discard": True,
        "opening": False,
        "roads": True,
        "trades": False,
    }
    assert create_agent(identity["spec"]).describe() == identity
    with pytest.raises(ValueError, match="must be 0 or 1"):
        create_agent("heuristic:trades=2")
