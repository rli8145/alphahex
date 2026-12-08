from catan_engine.dev_cards import DevCard
from catan_engine.observation import create_observation, observation_from_dict, observation_to_dict
from catan_engine.resources import Resource
from catan_engine.state import initialize_game
from catan_ml.observation_features import FEATURE_NAMES, extract_observation_features, observation_feature_schema


def test_features_ignore_hidden_opponent_cards_and_deck_order():
    first = initialize_game(seed=17)
    second = first.clone()
    first.players[1].dev_cards[DevCard.KNIGHT] += 1
    first.dev_card_deck.remove(DevCard.KNIGHT)
    first.players[1].new_dev_cards[DevCard.ROAD_BUILDING] += 1
    first.dev_card_deck.remove(DevCard.ROAD_BUILDING)
    second.players[1].dev_cards[DevCard.VICTORY_POINT] += 1
    second.dev_card_deck.remove(DevCard.VICTORY_POINT)
    second.players[1].new_dev_cards[DevCard.MONOPOLY] += 1
    second.dev_card_deck.remove(DevCard.MONOPOLY)
    second.dev_card_deck.reverse()

    observation = create_observation(first, 0)
    equivalent = create_observation(second, 0)
    assert observation == equivalent
    assert create_observation(first, 1)["own_total_vp"] != create_observation(second, 1)["own_total_vp"]
    features = extract_observation_features(observation)
    assert features == extract_observation_features(observation_from_dict(observation_to_dict(equivalent)))
    assert len(features) == len(FEATURE_NAMES)
    assert observation_feature_schema()["source"] == "observation"
    assert observation_feature_schema()["version"] == 2

    # Opponent resource composition is public in v3, but this encoder omits it.
    first.players[1].resources[Resource.ORE] = 4
    second.players[1].resources[Resource.BRICK] = 4
    assert create_observation(first, 0)["opponent_resources"] != create_observation(second, 0)["opponent_resources"]
    assert features == extract_observation_features(create_observation(first, 0))
    assert features == extract_observation_features(create_observation(second, 0))
    assert extract_observation_features(create_observation(first, 1))[FEATURE_NAMES.index("own_hand_ore")] == 0.4


def test_production_doubles_for_cities_and_stops_at_robbed_hex():
    state = initialize_game(seed=17)
    tile = next(tile for tile in state.board.hexes.values() if tile.number_token in (6, 8))
    node_id = tile.node_ids[0]
    player = state.players[1]
    player.settlements.add(node_id)
    index = FEATURE_NAMES.index(f"opponent_production_{tile.hex_type.name.lower()}")

    settlement = extract_observation_features(create_observation(state, 0))[index]
    player.settlements.remove(node_id)
    player.cities.add(node_id)
    city = extract_observation_features(create_observation(state, 0))[index]
    assert city == 2 * settlement

    state.board.robber_hex_id = tile.id
    blocked = extract_observation_features(create_observation(state, 0))[index]
    assert city - blocked == 0.5  # two units of production on five outcomes of 36
