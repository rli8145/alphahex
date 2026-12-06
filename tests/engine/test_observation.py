import json
from collections.abc import Iterator
from copy import deepcopy

import pytest

from catan_engine.actions import Action, ActionType, Phase
from catan_engine.chance import ChanceCounters
from catan_engine.dev_cards import DevCard
from catan_engine.observation import OBSERVATION_SCHEMA, OBSERVATION_VERSION, create_observation
from catan_engine.resources import Resource
from catan_engine.state import GameConfig, GameState, initialize_game


@pytest.fixture
def observed_game() -> GameState:
    state = initialize_game(GameConfig(starting_player=1, balanced_dice=True), seed=2)
    state.phase = Phase.DISCARD
    state.current_player = 0
    state.pending_robber_player = 1
    state.pending_discards = {0, 1}
    state.turn_number = 16
    state.dice_roll = 7
    state.seven_roll_history = [0, 1, 0, 1]
    state.players[0].resources[Resource.BRICK] = 11
    state.players[1].resources[Resource.ORE] = 10
    state.players[0].settlements.add(0)
    state.players[1].played_knights = 1
    state.players[1].played_dev_card_this_turn = True
    for seat, card, new in (
        (0, DevCard.KNIGHT, False), (0, DevCard.VICTORY_POINT, True),
        (1, DevCard.VICTORY_POINT, False), (1, DevCard.ROAD_BUILDING, True),
    ):
        state.dev_card_deck.remove(card)
        state.players[seat].add_dev_card(card, new=new)
    for seat, card, action_type, payload in (
        (0, DevCard.MONOPOLY, ActionType.PLAY_MONOPOLY, {"resource": "GRAIN"}),
        (1, DevCard.YEAR_OF_PLENTY, ActionType.PLAY_YEAR_OF_PLENTY, {"resources": ["WOOL", "ORE"]}),
        (1, DevCard.KNIGHT, ActionType.PLAY_KNIGHT, {"robber_hex_id": 0}),
    ):
        state.dev_card_deck.remove(card)
        state.action_log.append(Action(action_type, seat, payload).to_dict())
    state.action_log.append({
        **Action(ActionType.BUY_DEV_CARD, 1).to_dict(),
        "_private": {"chance": {"kind": "draw", "card": "VICTORY_POINT"}},
    })
    return state


def _keys(value: object) -> Iterator[str]:
    if isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from _keys(item)
    elif isinstance(value, list):
        for item in value:
            yield from _keys(item)


def test_observation_round_trips_as_json_and_reports_public_and_own_facts(observed_game):
    observation = create_observation(observed_game, 0)

    assert json.loads(json.dumps(observation, allow_nan=False)) == observation
    assert OBSERVATION_SCHEMA["additionalProperties"] is False
    assert OBSERVATION_SCHEMA["properties"]["observation_version"]["const"] == OBSERVATION_VERSION == 3
    assert set(observation) == set(OBSERVATION_SCHEMA["required"])
    assert observation["turn_owner"] == 1
    assert observation["chooser"] == observation["current_player"] == 0
    assert observation["pending_discards"] == [{"seat": 0, "count": 5}, {"seat": 1, "count": 5}]
    assert observation["dice_roll"] == 7
    assert observation["seven_roll_history"] == [1, 0, 1]
    assert observation["own_new_dev_cards"]["VICTORY_POINT"] == 1
    assert observation["own_total_vp"] == 2
    assert observation["opponent_resources"]["ORE"] == 10
    assert observation["bank_counts"]["ORE"] == 9
    assert observation["opponent_old_dev_card_count"] == observation["opponent_new_dev_card_count"] == 1
    assert observation["opponent_visible_vp"] == 0
    assert observation["public_players"][0]["played_dev_cards"]["MONOPOLY"] == 1
    assert observation["public_players"][1]["played_dev_cards"]["YEAR_OF_PLENTY"] == 1
    assert observation["public_players"][1]["played_dev_cards"]["KNIGHT"] == 1
    assert observation["unseen_dev_card_pool"] == {
        "KNIGHT": 12, "VICTORY_POINT": 4, "ROAD_BUILDING": 2, "YEAR_OF_PLENTY": 1, "MONOPOLY": 1,
    }
    assert observation["dev_cards_remaining"] == len(observed_game.dev_card_deck)
    assert any(node["port"] is not None for node in observation["board"]["nodes"].values())


@pytest.mark.parametrize("seat", [0, 1])
@pytest.mark.parametrize("hidden_field", [
    "old_slot", "new_slot", "swap_old_new", "deck_order", "rng_seed", "chance_counters", "private_draw",
])
def test_observation_is_indistinguishable_across_hidden_worlds(observed_game, seat, hidden_field):
    opponent_id = 1 - seat
    previous_draw = observed_game.action_log[-1]
    previous_draw["player_id"] = opponent_id
    other = deepcopy(observed_game)
    opponent = other.players[opponent_id]

    if hidden_field in ("old_slot", "new_slot"):
        hand = opponent.dev_cards if hidden_field == "old_slot" else opponent.new_dev_cards
        held_card = next(card for card, count in hand.items() if count)
        replacement = DevCard.MONOPOLY
        hand[held_card] -= 1
        hand[replacement] += 1
        other.dev_card_deck[other.dev_card_deck.index(replacement)] = held_card
    elif hidden_field == "swap_old_new":
        opponent.dev_cards, opponent.new_dev_cards = opponent.new_dev_cards, opponent.dev_cards
    elif hidden_field == "deck_order":
        other.dev_card_deck.reverse()
    elif hidden_field == "rng_seed":
        other.rng_seed = 987654321
    elif hidden_field == "chance_counters":
        other.chance_counters = ChanceCounters(17, 23, 19)
    else:
        other.action_log[-1]["_private"] = {"chance": {"kind": "draw", "card": "MONOPOLY"}}

    assert other.to_dict() != observed_game.to_dict()
    observation = create_observation(observed_game, seat)
    assert create_observation(other, seat) == observation
    assert {"dev_card_deck", "rng_seed", "action_log", "_private", "_state", "chance_counters",
            "opponent_total_vp", "opponent_dev_cards", "opponent_new_dev_cards"}.isdisjoint(_keys(observation))


def test_seven_history_is_omitted_when_dice_are_unbalanced_and_terminal_has_no_chooser(observed_game):
    observed_game.config.balanced_dice = False
    observed_game.phase = Phase.GAME_OVER
    observed_game.winner = 1
    observation = create_observation(observed_game, 0)
    assert observation["seven_roll_history"] == []
    assert observation["chooser"] is None
    assert observation["turn_owner"] == 1
