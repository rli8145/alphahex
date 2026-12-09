import random

import pytest

from catan_bots.mcts_bot import MCTSBot
from catan_bots.search.heuristic import (
    HeuristicOptions,
    discard_scorer,
    road_target_scorer,
)
from catan_engine.actions import Action, ActionType
from catan_engine.observation import create_observation
from catan_engine.resources import BANK_CARDS_PER_RESOURCE, Resource
from catan_engine.rules import apply_action, can_place_settlement, get_legal_actions
from catan_engine.state import initialize_game

from search_fixtures import _path_player, discard_state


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


@pytest.mark.parametrize(("wool", "grain", "ore"), [(1, 1, 6), (2, 2, 4)])
def test_discard_preserves_road_and_settlement_plan(wool, grain, ore):
    state = discard_state()
    state.pending_robber_player = 1
    nodes, _edges = _path_player(state, 2, 1)
    state.players[0].resources.update(LUMBER=2, BRICK=2, WOOL=wool, GRAIN=grain, ORE=ore)
    assert can_place_settlement(state, nodes[2], setup=True, player_id=0)
    assert not can_place_settlement(state, nodes[2], setup=False, player_id=0)
    observation = create_observation(state, 0)
    legal = get_legal_actions(state)
    bot = MCTSBot(heuristic_options=HeuristicOptions(discard=True), use_value_network=False)
    discard = bot.choose_action(observation, legal, random.Random(1))
    retained = apply_action(state, discard).players[0].resources
    assert retained == {Resource.LUMBER: 2, Resource.BRICK: 2, Resource.WOOL: 1, Resource.GRAIN: 1, Resource.ORE: 0}


def test_discard_does_not_credit_swaps_for_unavailable_grain():
    state = discard_state()
    player = state.players[0]
    player.resources.update(LUMBER=11, BRICK=0, WOOL=0, GRAIN=1, ORE=3)
    production = dict.fromkeys(Resource, 4.0)
    action = Action(ActionType.DISCARD, 0, {"resources": {"LUMBER": 7}})
    assert action in get_legal_actions(state)
    score_with_grain = discard_scorer(state, 0, production)(action)
    state.players[1].resources[Resource.GRAIN] = BANK_CARDS_PER_RESOURCE - 1
    assert discard_scorer(state, 0, production)(action) < score_with_grain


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
