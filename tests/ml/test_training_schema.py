import json
from itertools import combinations_with_replacement
from random import Random

import pytest

from catan_engine.actions import Action, ActionType, Phase
from catan_engine.dev_cards import DevCard
from catan_engine.observation import create_observation, determinize, observation_from_dict
from catan_engine.resources import Resource
from catan_engine.rules import apply_action, get_legal_actions
from catan_engine.state import initialize_game
from catan_ml.schema import (
    TRAINING_DATA_VERSION,
    DatasetManifest,
    GameMetadata,
    GameShard,
    TargetProvenance,
    TrainingRecord,
    canonical_action_id,
)


def test_training_data_contract_json_round_trip():
    state = initialize_game(seed=12)
    seat = state.current_player
    game: GameMetadata = {
        "game_id": "sample",
        "seeds": {"runner_seed": 1, "board_seed": 12},
        "board_suite": "dev",
        "pair_id": "sample-pair",
    }
    action_id = f'["PLACE_SETTLEMENT",{seat},[["node_id",0]]]'
    record: TrainingRecord = {
        "version": TRAINING_DATA_VERSION,
        "game": game,
        "ply": 0,
        "seat": seat,
        "observation": create_observation(state, seat),
        "action_id": action_id,
        "legal_mask": [action_id],
        "visit_counts": {action_id: 9},
        "teacher_action_id": None,
        "provenance": {
            "teacher_type": "search_visits",
            "teacher_observation": "fair",
            "agent_spec": "heuristic:it=9",
            "agent_digest": None,
            "budget": {"iterations": 9},
        },
        "outcome": None,
        "value_mask": False,
        "truncated": True,
    }
    manifest: DatasetManifest = {
        "version": TRAINING_DATA_VERSION,
        "games": [{
            "version": TRAINING_DATA_VERSION,
            "game": game,
            "written_at_ns": 1,
            "record_count": 1,
            "winner": None,
            "truncated": True,
        }],
    }

    wire = json.dumps({"record": record, "manifest": manifest}, allow_nan=False)
    restored = json.loads(wire)
    assert restored == {"record": record, "manifest": manifest}
    assert observation_from_dict(restored["record"]["observation"]) == record["observation"]


def test_opening_golden_action_ids():
    state = initialize_game(seed=12)
    expected = {f'["PLACE_SETTLEMENT",1,[["node_id",{node}]]]' for node in range(54)}
    assert {canonical_action_id(action) for action in get_legal_actions(state)} == expected
    observation = create_observation(state, state.current_player)
    legal = get_legal_actions(determinize(observation, Random(5)))
    assert {canonical_action_id(action) for action in legal} == expected


def _fixture_state():
    """Seed 12 after taking the first legal action through setup, with empty hands."""
    state = initialize_game(seed=12)
    while state.phase in (Phase.SETUP_SETTLEMENT, Phase.SETUP_ROAD):
        state = apply_action(state, get_legal_actions(state)[0])
    for player in state.players:
        for resource in player.resources:
            player.resources[resource] = 0
    assert state.current_player == 1
    return state


def _legal_ids(state, action_type):
    """IDs from the true state, checked against the documented decoding route."""
    legal = get_legal_actions(state)
    observation = create_observation(state, state.current_player)
    decoded = get_legal_actions(determinize(observation, Random(5)))
    assert {canonical_action_id(action) for action in decoded} == {canonical_action_id(action) for action in legal}
    return sorted(canonical_action_id(action) for action in legal if action.type == action_type)


def test_discard_golden_action_ids():
    state = _fixture_state()
    state.phase = Phase.DISCARD
    state.pending_discards = {1}
    state.players[1].resources[Resource.LUMBER] = 6
    state.players[1].resources[Resource.ORE] = 2
    assert _legal_ids(state, ActionType.DISCARD) == [
        '["DISCARD",1,[["resources",[["LUMBER",2],["ORE",2]]]]]',
        '["DISCARD",1,[["resources",[["LUMBER",3],["ORE",1]]]]]',
        '["DISCARD",1,[["resources",[["LUMBER",4]]]]]',
    ]


def _dev_card_state(card):
    state = _fixture_state()
    state.phase = Phase.MAIN
    state.dev_card_deck.remove(card)
    state.players[1].dev_cards[card] = 1
    return state


def test_year_of_plenty_golden_action_ids():
    resources = ("LUMBER", "BRICK", "WOOL", "GRAIN", "ORE")
    expected = sorted(
        f'["PLAY_YEAR_OF_PLENTY",1,[["resources",["{first}","{second}"]]]]'
        for first, second in combinations_with_replacement(resources, 2)
    )
    assert _legal_ids(_dev_card_state(DevCard.YEAR_OF_PLENTY), ActionType.PLAY_YEAR_OF_PLENTY) == expected


def test_road_building_golden_action_ids():
    roads = [
        [1], [4], [10], [11],
        [1, 4], [1, 5], [1, 10], [1, 11],
        [4, 1], [4, 10], [4, 11],
        [10, 1], [10, 4], [10, 11], [10, 18],
        [11, 1], [11, 4], [11, 10], [11, 19], [11, 20],
    ]
    expected = sorted(f'["PLAY_ROAD_BUILDING",1,[["edge_ids",{json.dumps(pair, separators=(",", ":"))}]]]' for pair in roads)
    assert _legal_ids(_dev_card_state(DevCard.ROAD_BUILDING), ActionType.PLAY_ROAD_BUILDING) == expected


@pytest.mark.parametrize(("action", "expected"), [
    # Key order and Year of Plenty pair order do not change an ID.
    (
        Action(ActionType.DISCARD, 1, {"resources": {"WOOL": 2, "ORE": 1}}),
        '["DISCARD",1,[["resources",[["ORE",1],["WOOL",2]]]]]',
    ),
    (
        Action(ActionType.PLAY_YEAR_OF_PLENTY, 0, {"resources": ["ORE", "LUMBER"]}),
        '["PLAY_YEAR_OF_PLENTY",0,[["resources",["LUMBER","ORE"]]]]',
    ),
    # Road order is part of the action, while a set has none and is sorted.
    (
        Action(ActionType.PLAY_ROAD_BUILDING, 0, {"edge_ids": [4, 1]}),
        '["PLAY_ROAD_BUILDING",0,[["edge_ids",[4,1]]]]',
    ),
    (
        Action(ActionType.PLAY_ROAD_BUILDING, 0, {"edge_ids": {8, 1}}),
        '["PLAY_ROAD_BUILDING",0,[["edge_ids",[1,8]]]]',
    ),
])
def test_normalized_golden_action_ids(action, expected):
    assert canonical_action_id(action) == expected


def test_optional_and_required_contract_fields():
    assert GameMetadata.__required_keys__ == {"game_id", "seeds", "board_suite"}
    assert GameMetadata.__optional_keys__ == {"pair_id"}
    assert {"winner", "truncated"} <= GameShard.__required_keys__
    assert "teacher_observation" in TargetProvenance.__required_keys__
