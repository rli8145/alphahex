from collections import Counter
from dataclasses import replace
from random import Random

import pytest

from catan_engine.actions import Action, ActionType, IllegalActionError, Phase
from catan_engine.board import Board, hex_resource
from catan_engine.chance import DrawOutcome, RollOutcome, SeededChance, StealOutcome
from catan_engine.dev_cards import DevCard
from catan_engine.observation import create_observation
from catan_engine.resources import ALL_RESOURCES, BANK_CARDS_PER_RESOURCE, HexType, Resource
from catan_engine.rules import CITY_COST, DEV_CARD_COST, ROAD_COST, apply_action, get_legal_actions
from catan_engine.state import GameConfig, GameState, initialize_game


def _actions(state: GameState, action_type: ActionType) -> list[Action]:
    return [action for action in get_legal_actions(state) if action.type == action_type]


def _assert_conservation(state: GameState) -> None:
    bank = state.bank_counts()
    for resource in ALL_RESOURCES:
        held = [player.resources[resource] for player in state.players]
        assert all(amount >= 0 for amount in held)
        assert bank[resource] >= 0
        assert bank[resource] + sum(held) == BANK_CARDS_PER_RESOURCE == 19


def _roll(state: GameState, total: int) -> GameState:
    return apply_action(state, Action(ActionType.ROLL_DICE, state.current_player), outcome=RollOutcome(total))


def _production_state(*, friendly: bool = False) -> GameState:
    state = initialize_game(GameConfig(starting_player=0, friendly_robber=friendly), seed=0)
    state.phase = Phase.ROLL
    hexes = dict(state.board.hexes)
    for hex_id, tile in hexes.items():
        if hex_id in (0, 10):
            hexes[hex_id] = replace(tile, hex_type=HexType.ORE, number_token=8)
        elif hex_id == 18:
            hexes[hex_id] = replace(tile, hex_type=HexType.WOOL, number_token=8)
        else:
            hexes[hex_id] = replace(tile, number_token=None)
    state.board = Board(hexes, state.board.nodes, state.board.edges, state.board.robber_hex_id)
    state.players[0].cities = {state.board.hexes[0].node_ids[0]}
    state.players[1].settlements = {state.board.hexes[10].node_ids[0]}
    return state


@pytest.mark.parametrize(("ore_stock", "ore_paid"), [(0, (0, 0)), (2, (0, 0)), (3, (2, 1))])
def test_roll_aggregates_matching_hexes_and_handles_mixed_shortages(ore_stock, ore_paid):
    state = _production_state()
    state.players[1].cities.add(state.board.hexes[18].node_ids[0])
    state.players[1].resources[Resource.ORE] = 19 - ore_stock
    state.players[0].resources[Resource.WOOL] = 18

    after = _roll(state, 8)

    assert tuple(
        new.resources[Resource.ORE] - old.resources[Resource.ORE]
        for old, new in zip(state.players, after.players, strict=True)
    ) == ore_paid
    assert after.players[1].resources[Resource.WOOL] == 1
    assert after.bank_counts()[Resource.WOOL] == 0
    _assert_conservation(after)


def test_sole_production_recipient_gets_partial_stock_across_matching_hexes():
    state = _production_state()
    state.players[0].settlements, state.players[1].settlements = state.players[1].settlements, set()
    state.players[1].resources[Resource.ORE] = 18

    after = _roll(state, 8)

    assert after.players[0].resources[Resource.ORE] == 1
    assert after.players[1].resources[Resource.ORE] == 18
    assert after.bank_counts()[Resource.ORE] == 0
    _assert_conservation(after)


@pytest.mark.parametrize(("friendly", "opponent_ore"), [(False, 18), (True, 17)])
def test_robber_protection_changes_who_is_owed_shared_stock(friendly, opponent_ore):
    state = _production_state(friendly=friendly)
    state.board.robber_hex_id = 0
    state.players[1].resources[Resource.ORE] = 17

    after = _roll(state, 8)

    assert after.players[0].resources[Resource.ORE] == 0
    assert after.players[1].resources[Resource.ORE] == opponent_ore
    _assert_conservation(after)


def test_maritime_trade_requires_stock_and_returns_the_trade_cost():
    state = initialize_game(GameConfig(starting_player=0))
    state.phase = Phase.MAIN
    state.players[0].resources[Resource.LUMBER] = 4
    state.players[1].resources[Resource.BRICK] = 19
    trade = Action(ActionType.MARITIME_TRADE, 0, {"give": "LUMBER", "give_count": 4, "receive": "BRICK"})

    assert trade not in _actions(state, ActionType.MARITIME_TRADE)
    with pytest.raises(IllegalActionError):
        apply_action(state, trade)

    state.players[1].resources[Resource.BRICK] -= 1
    assert trade in _actions(state, ActionType.MARITIME_TRADE)
    after = apply_action(state, trade)

    assert after.bank_counts()[Resource.BRICK] == 0
    assert after.bank_counts()[Resource.LUMBER] == 19
    assert after.players[0].resources[Resource.BRICK] == 1
    assert create_observation(after, 0)["bank_counts"] == create_observation(after, 1)["bank_counts"] == {
        resource.name: count for resource, count in after.bank_counts().items()
    }
    _assert_conservation(after)


def _plenty_state(stock: dict[Resource, int], *, single_on_shortage: bool = False) -> GameState:
    state = initialize_game(GameConfig(starting_player=0, year_of_plenty_single_on_shortage=single_on_shortage))
    state.phase = Phase.MAIN
    state.players[0].dev_cards[DevCard.YEAR_OF_PLENTY] = 1
    for resource in ALL_RESOURCES:
        state.players[1].resources[resource] = 19 - stock.get(resource, 0)
    return state


@pytest.mark.parametrize(("stock", "expected"), [
    ({}, set()),
    ({Resource.ORE: 1}, set()),
    ({Resource.ORE: 2}, {("ORE", "ORE")}),
    ({Resource.ORE: 1, Resource.WOOL: 1}, {("ORE", "WOOL")}),
])
def test_year_of_plenty_requires_two_cards_in_the_requested_piles(stock, expected):
    state = _plenty_state(stock)
    legal = _actions(state, ActionType.PLAY_YEAR_OF_PLENTY)
    assert {tuple(sorted(action.payload["resources"])) for action in legal} == expected
    for action in legal:
        after = apply_action(state, action)
        for resource, count in Counter(action.payload["resources"]).items():
            assert after.players[0].resources[Resource[resource]] == count
        assert not any(after.bank_counts().values())
        assert after.players[0].dev_cards[DevCard.YEAR_OF_PLENTY] == 0
        _assert_conservation(after)


def test_year_of_plenty_owner_override_can_take_the_last_card():
    state = _plenty_state({Resource.ORE: 1}, single_on_shortage=True)
    state = GameState.from_dict(state.to_dict())
    only, = _actions(state, ActionType.PLAY_YEAR_OF_PLENTY)
    assert only.payload["resources"] == ["ORE"]
    after = apply_action(state, only)
    assert after.players[0].resources[Resource.ORE] == 1
    assert after.bank_counts()[Resource.ORE] == 0
    assert not _actions(_plenty_state({}, single_on_shortage=True), ActionType.PLAY_YEAR_OF_PLENTY)
    _assert_conservation(after)


def test_second_setup_settlement_pays_only_from_available_stock():
    state = initialize_game(GameConfig(starting_player=1), seed=0)
    state.setup_step = 4  # seat 0's second settlement in snake order
    state.current_player = 0
    action = get_legal_actions(state)[0]
    adjacent = state.board.get_hexes_for_node(action.payload["node_id"])
    owed = Counter(hex_resource(state.board.hexes[hex_id].hex_type) for hex_id in adjacent)
    owed.pop(None, None)
    assert owed
    exhausted = next(iter(owed))
    state.players[1].resources[exhausted] = 19

    after = apply_action(state, action)

    assert after.players[0].resources[exhausted] == 0
    for resource in ALL_RESOURCES:
        if resource != exhausted:
            assert after.players[0].resources[resource] == owed[resource]
            assert after.bank_counts()[resource] == 19 - owed[resource]
    _assert_conservation(after)


@pytest.mark.parametrize(("action_type", "cost"), [
    (ActionType.BUILD_ROAD, ROAD_COST),
    (ActionType.BUILD_CITY, CITY_COST),
    (ActionType.BUY_DEV_CARD, DEV_CARD_COST),
])
def test_build_and_development_costs_return_cards_to_bank(action_type, cost):
    state = initialize_game(GameConfig(starting_player=0))
    state.phase = Phase.MAIN
    state.players[0].settlements.add(next(iter(state.board.nodes)))
    state.players[0].add_resources(cost)
    action = _actions(state, action_type)[0]
    outcome = DrawOutcome(state.dev_card_deck[0]) if action_type == ActionType.BUY_DEV_CARD else None

    after = apply_action(state, action, outcome=outcome)

    for resource, amount in cost.items():
        assert after.bank_counts()[resource] == state.bank_counts()[resource] + amount
    _assert_conservation(after)


def test_discards_return_stock_and_steal_and_monopoly_transfer_without_bank_change():
    state = initialize_game(GameConfig(starting_player=0, friendly_robber=False))
    state.phase = Phase.ROLL
    state.players[0].resources[Resource.BRICK] = 12
    state.players[0].dev_cards[DevCard.MONOPOLY] = 1
    state.players[1].resources[Resource.BRICK] = 4
    robber_hex = next(hex_id for hex_id in state.board.hexes if hex_id != state.board.robber_hex_id)
    state.players[1].settlements.add(state.board.hexes[robber_hex].node_ids[0])
    rolled = _roll(state, 7)
    discarded = apply_action(rolled, _actions(rolled, ActionType.DISCARD)[0])
    assert discarded.bank_counts()[Resource.BRICK] == state.bank_counts()[Resource.BRICK] + 6

    moved = apply_action(discarded, Action(ActionType.MOVE_ROBBER, 0, {"hex_id": robber_hex}))
    stolen = apply_action(moved, _actions(moved, ActionType.STEAL_RESOURCE)[0], outcome=StealOutcome(Resource.BRICK))
    assert stolen.players[0].resources[Resource.BRICK] == 7
    assert stolen.players[1].resources[Resource.BRICK] == 3
    assert stolen.bank_counts() == discarded.bank_counts()

    monopolized = apply_action(stolen, Action(ActionType.PLAY_MONOPOLY, 0, {"resource": "BRICK"}))
    assert monopolized.players[0].resources[Resource.BRICK] == 10
    assert monopolized.players[1].resources[Resource.BRICK] == 0
    assert monopolized.bank_counts() == discarded.bank_counts()
    for successor in (rolled, discarded, moved, stolen, monopolized):
        _assert_conservation(successor)


@pytest.mark.parametrize("seed", [0, 3, 7])
def test_random_legal_transitions_conserve_bank_stock(seed):
    chooser = Random(seed)
    chance = SeededChance(seed)
    state = initialize_game(seed=seed)
    _assert_conservation(state)
    for _ in range(350):
        if state.phase == Phase.GAME_OVER:
            break
        action = chooser.choice(get_legal_actions(state))
        state = apply_action(state, action, chance=chance)
        _assert_conservation(state)


def test_observation_bank_counts_clamp_over_supplied_finished_legacy_saves():
    state = initialize_game(GameConfig(starting_player=0), seed=1)
    state.phase = Phase.GAME_OVER
    state.winner = 0
    state.players[0].resources[Resource.WOOL] = 15
    state.players[1].resources[Resource.WOOL] = 15
    assert state.bank_counts()[Resource.WOOL] == -11
    assert create_observation(state, 0)["bank_counts"]["WOOL"] == 0
