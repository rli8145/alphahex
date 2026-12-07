import json
from collections import Counter
from collections.abc import Iterator
from copy import deepcopy
from math import comb
from random import Random

import pytest

from catan_engine.actions import Action, ActionType, Phase
from catan_engine.chance import ChanceCounters, DrawOutcome, RollOutcome, SeededChance
from catan_engine.dev_cards import DevCard, default_dev_card_deck
from catan_engine.observation import (
    OBSERVATION_SCHEMA,
    OBSERVATION_VERSION,
    create_observation,
    determinize,
    observation_from_dict,
    observation_to_dict,
)
from catan_engine.resources import Resource
from catan_engine.rules import DEV_CARD_COST, apply_action, get_legal_actions
from catan_engine.state import GameConfig, GameState, InvalidSavedState, initialize_game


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


def test_observation_codec_round_trips_and_owns_its_data(observed_game):
    original = create_observation(observed_game, 0)
    wire = observation_to_dict(original)
    restored = observation_from_dict(json.loads(json.dumps(wire)))
    assert restored == original
    wire["public_players"][1]["resources"]["ORE"] = 0
    restored["board"]["robber_hex_id"] = -1
    assert original == create_observation(observed_game, 0)


@pytest.mark.parametrize("tamper", ["version", "private_key", "wrong_type", "seats"])
def test_observation_codec_rejects_invalid_or_private_fields(observed_game, tamper):
    data = observation_to_dict(create_observation(observed_game, 0))
    if tamper == "version":
        data["observation_version"] -= 1
    elif tamper == "private_key":
        data["public_players"][1]["dev_cards"] = {"KNIGHT": 2}
    elif tamper == "wrong_type":
        data["bank_counts"]["ORE"] = True
    else:
        data["public_players"].reverse()
    with pytest.raises(ValueError):
        observation_from_dict(data)


@pytest.mark.parametrize("seat", [0, 1])
def test_determinized_hands_and_deck_preserve_the_source_observation(observed_game, seat):
    observation = observation_from_dict(observation_to_dict(create_observation(observed_game, seat)))
    assignments = set()
    for seed in range(16):
        sampled = determinize(observation, Random(seed))
        opponent = sampled.players[1 - seat]
        assert create_observation(sampled, seat) == observation
        assert sampled.to_dict() == determinize(observation, Random(seed)).to_dict()
        assert create_observation(GameState.from_dict(sampled.to_dict()), seat) == observation
        assert sampled.rng_seed == 0 and sampled.chance_counters == ChanceCounters()
        assert sampled.action_log == []

        unseen = Counter(sampled.dev_card_deck) + Counter(opponent.dev_cards) + Counter(opponent.new_dev_cards)
        assert {card.name: unseen[card] for card in DevCard} == observation["unseen_dev_card_pool"]
        inventory = unseen + Counter(sampled.players[seat].dev_cards) + Counter(sampled.players[seat].new_dev_cards)
        for public in observation["public_players"]:
            inventory.update({DevCard[name]: count for name, count in public["played_dev_cards"].items()})
        assert inventory == Counter(default_dev_card_deck())
        assignments.add((tuple(opponent.dev_cards.values()), tuple(opponent.new_dev_cards.values())))
    assert len(assignments) > 1


def test_determinization_rejects_impossible_card_slots(observed_game):
    observation = create_observation(observed_game, 0)
    observation["public_players"][1]["new_dev_card_count"] = 25
    rng = Random(7)
    before = rng.getstate()
    with pytest.raises(ValueError, match="inconsistent development-card counts"):
        determinize(observation, rng)
    assert rng.getstate() == before


def test_simulated_public_plays_update_the_ledger_without_fake_history(observed_game):
    observed_game.phase = Phase.MAIN
    observed_game.pending_discards.clear()
    observed_game.pending_robber_player = None
    observed_game.players[0].dev_cards[DevCard.MONOPOLY] += 1
    observed_game.dev_card_deck.remove(DevCard.MONOPOLY)
    before = create_observation(observed_game, 0)
    sampled = determinize(before, Random(5))

    after = apply_action(sampled, Action(ActionType.PLAY_MONOPOLY, 0, {"resource": "ORE"}))
    successor = create_observation(after, 0)

    assert len(after.action_log) == 1
    assert successor["public_players"][0]["played_dev_cards"]["MONOPOLY"] == 2
    assert successor["public_players"][1]["played_dev_cards"]["YEAR_OF_PLENTY"] == 1
    assert successor["unseen_dev_card_pool"] == before["unseen_dev_card_pool"]


def test_determinization_matches_live_decisions_through_setup_and_regular_play():
    state = initialize_game(seed=2)
    chooser = Random(3)
    for _ in range(55):
        current = state.current_player
        observation = create_observation(state, current)
        sampled = determinize(observation, Random(5))
        assert create_observation(sampled, current) == observation
        legal = get_legal_actions(state)
        assert get_legal_actions(sampled) == legal
        if state.phase == Phase.GAME_OVER:
            break
        state = apply_action(state, chooser.choice(legal), chance=SeededChance(6))


def test_game_api_serves_the_new_schema_with_the_existing_observation_fields():
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from catan_api.app import app

    with TestClient(app) as client:
        response = client.post("/games/new", json={"seed": 2})
        assert response.status_code == 200
        payload = response.json()
        new_observation = observation_from_dict(payload["observation"])
        assert new_observation["own_resources"] == dict.fromkeys(Resource.__members__, 0)
        assert new_observation["opponent_resource_count"] == 0
        response = client.post("/games/action", json={"state": payload["state"], "action": payload["legal_actions"][0]})

    assert response.status_code == 200
    returned = response.json()
    for seat, observation in enumerate(returned["observations"]):
        assert observation_from_dict(observation)["player_id"] == seat
    assert observation_from_dict(returned["observation"])["pending_setup_node"] is not None


def test_sampling_is_uniform_across_old_new_and_deck_slots(observed_game):
    observation = create_observation(observed_game, 0)
    unseen = observation["unseen_dev_card_pool"]
    total = sum(unseen.values())
    samples = 1000
    rng = Random(851)
    old, new, deck = Counter(), Counter(), Counter()
    for _ in range(samples):
        sampled = determinize(observation, rng)
        old.update(sampled.players[1].dev_cards)
        new.update(sampled.players[1].new_dev_cards)
        deck.update([sampled.dev_card_deck[0]])

    # Each bucket has one draw per sample. There are five card types (4 degrees of freedom).
    expected = {card: samples * unseen[card.name] / total for card in DevCard}
    for counts in (old, new, deck):
        chi_squared = sum((counts[card] - mean) ** 2 / mean for card, mean in expected.items())
        assert chi_squared < 20


def test_sampling_respects_the_public_winner_with_hidden_vp():
    state = initialize_game(GameConfig(starting_player=1, target_vp=1), seed=2)
    state.phase = Phase.MAIN
    state.players[1].add_resources(DEV_CARD_COST)
    state = apply_action(state, Action(ActionType.BUY_DEV_CARD, 1), outcome=DrawOutcome(DevCard.VICTORY_POINT))
    assert state.winner == 1 and state.phase == Phase.GAME_OVER
    observation = create_observation(state, 0)

    rng = Random(17)
    for _ in range(16):
        sampled = determinize(observation, rng)
        assert sampled.players[1].new_dev_cards[DevCard.VICTORY_POINT] == 1
        assert create_observation(sampled, 0) == observation


def _game_after_setup(target_vp: int) -> GameState:
    state = initialize_game(GameConfig(starting_player=1, target_vp=target_vp), seed=2)
    while state.phase in (Phase.SETUP_SETTLEMENT, Phase.SETUP_ROAD):
        state = apply_action(state, get_legal_actions(state)[0])
    return state


@pytest.mark.parametrize("discarding", [False, True], ids=["opponent_off_turn", "opponent_rolled_seven"])
def test_active_sampling_cannot_give_opponent_enough_vp_to_win(discarding):
    state = _game_after_setup(target_vp=3)
    state = apply_action(state, Action(ActionType.ROLL_DICE, 1), outcome=RollOutcome(2))
    state.players[1].add_resources(DEV_CARD_COST)
    state = apply_action(state, Action(ActionType.BUY_DEV_CARD, 1), outcome=DrawOutcome(DevCard.KNIGHT))
    state = apply_action(state, Action(ActionType.END_TURN, 1))
    if discarding:
        state = apply_action(state, Action(ActionType.ROLL_DICE, 0), outcome=RollOutcome(2))
        state = apply_action(state, Action(ActionType.END_TURN, 0))
        state.players[0].resources[Resource.BRICK] = 10
        state = apply_action(state, Action(ActionType.ROLL_DICE, 1), outcome=RollOutcome(7))
        assert state.phase == Phase.DISCARD
        assert state.current_player == 0 and state.turn_owner() == 1
        discard = get_legal_actions(state)[0]

    observation = create_observation(state, 0)
    assert observation["opponent_visible_vp"] == 2
    assert observation["opponent_old_dev_card_count"] == 1
    assert observation["unseen_dev_card_pool"]["VICTORY_POINT"] == 5
    assert sum(observation["unseen_dev_card_pool"].values()) == 25

    rng = Random(17)
    for _ in range(100):
        sampled = determinize(observation, rng)
        assert sampled.players[1].hidden_vp_cards() == 0
        if discarding:
            assert apply_action(sampled, discard).winner is None


def test_winning_samples_match_conditional_hypergeometric():
    state = _game_after_setup(target_vp=4)
    state = apply_action(state, Action(ActionType.ROLL_DICE, 1), outcome=RollOutcome(2))
    for card in [DevCard.VICTORY_POINT] + [DevCard.KNIGHT] * 8:
        state.dev_card_deck.remove(card)
        state.players[1].add_dev_card(card, new=False)
    state.players[1].add_resources(DEV_CARD_COST)
    state = apply_action(state, Action(ActionType.BUY_DEV_CARD, 1), outcome=DrawOutcome(DevCard.VICTORY_POINT))
    assert state.winner == 1
    observation = create_observation(state, 0)
    assert observation["opponent_visible_vp"] == 2
    assert observation["opponent_old_dev_card_count"] == 9
    assert observation["opponent_new_dev_card_count"] == 1

    # Of the 25 unseen cards, five are VP. A winning ten-card hand has at least two.
    weights = {count: comb(5, count) * comb(20, 10 - count) for count in range(2, 6)}
    total_weight = sum(weights.values())
    samples = 3000
    rng = Random(397)
    observed = Counter(
        determinize(observation, rng).players[1].hidden_vp_cards() for _ in range(samples)
    )

    assert observed.keys() <= weights.keys()
    expected = {count: samples * weight / total_weight for count, weight in weights.items()}
    chi_squared = sum((observed[count] - mean) ** 2 / mean for count, mean in expected.items())
    assert chi_squared < 16


def test_saved_simulation_rejects_unsupported_dev_baseline_version(observed_game):
    sampled = determinize(create_observation(observed_game, 0), Random(1))
    saved = sampled.to_dict()
    saved["players"][0]["played_dev_cards_before_log"]["version"] += 1
    with pytest.raises(InvalidSavedState, match="unsupported played_dev_cards_before_log version"):
        GameState.from_dict(saved)
