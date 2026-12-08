import json

import pytest
from policy_encoding_golden import GOLDEN_PATH, _record_cases, outputs

from catan_engine.actions import Action, ActionType, Phase
from catan_engine.dev_cards import DevCard
from catan_engine.observation import create_observation
from catan_engine.resources import Resource
from catan_engine.rules import apply_action, get_legal_actions
from catan_engine.state import GameState
from catan_ml.action_features import (
    COMPONENT_NAMES,
    CONTEXT_NAMES,
    context_features,
    decode_action_id,
    encode_actions,
    encode_discard,
)
from catan_ml.policy_checkpoint import ACTION_ENCODING_VERSION, ACTION_FEATURE_VERSION, FLAT_FEATURE_VERSION
from catan_ml.policy_samples import flat_feature_schema, flat_features
from catan_ml.schema import canonical_action_id


@pytest.fixture(scope="module")
def golden():
    return json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))


def _case(golden, seat, phase):
    for case in golden["cases"]:
        state = GameState.from_dict(case["state"])
        if state.current_player == seat and state.phase == phase:
            return state, case["actions"]
    raise AssertionError("missing golden case")


def _component(vector):
    return dict(zip(COMPONENT_NAMES, vector, strict=True))


def test_encoding_keeps_its_meaning_within_its_versions(golden):
    hint = "run `python tests/ml/policy_encoding_golden.py` after bumping the version in policy_checkpoint.py"
    assert golden["action_feature_version"] == ACTION_FEATURE_VERSION, hint
    assert golden["action_encoding_version"] == ACTION_ENCODING_VERSION, hint
    assert golden["flat_feature_version"] == FLAT_FEATURE_VERSION, hint
    for index, (found, pinned) in enumerate(zip(outputs(golden["cases"]), golden["outputs"], strict=True)):
        assert found["layout"] == pinned["layout"], f"case {index}: {hint}"
        assert found["flat"] == pytest.approx(pinned["flat"]), f"case {index}, flat inputs: {hint}"
        for key, names in (("context", CONTEXT_NAMES), ("components", COMPONENT_NAMES)):
            rows = [(found[key], pinned[key])] if key == "context" else zip(found[key], pinned[key], strict=True)
            for now, before in rows:
                changed = [name for name, a, b in zip(names, now, before, strict=True) if a != pytest.approx(b)]
                assert not changed, f"case {index}, {key} {changed}: {hint}"


def test_golden_cases_cover_nontrivial_actions_from_both_seats(golden):
    for seat in (0, 1):
        _, ids = _case(golden, seat, Phase.MAIN)
        actions = [decode_action_id(item) for item in ids]
        assert {action.player_id for action in actions} == {seat}
        assert {
            "BUILD_ROAD", "BUILD_CITY", "BUY_DEV_CARD", "PLAY_KNIGHT", "PLAY_ROAD_BUILDING",
            "PLAY_YEAR_OF_PLENTY", "PLAY_MONOPOLY", "MARITIME_TRADE", "END_TURN",
        } <= {action.action_type.name for action in actions}
        assert any(len(action.payload.get("edge_ids", ())) == 2 for action in actions)
        _case(golden, seat, Phase.DISCARD)


def test_the_golden_bootstrap_still_records_every_case():
    # The stored states are kept across re-records, so only this runs the bootstrap.
    cases = _record_cases()
    states = [GameState.from_dict(case["state"]) for case in cases]
    assert [(state.current_player, state.phase) for state in states] == [
        (seat, phase) for seat in (0, 1) for phase in (Phase.MAIN, Phase.DISCARD)
    ]
    for case, state in zip(cases, states, strict=True):
        legal = {canonical_action_id(action) for action in get_legal_actions(state)}
        assert set(case["actions"]) <= legal
    assert len(outputs(cases)) == 4


def test_hidden_cards_and_deck_order_never_reach_the_inputs(golden):
    state, ids = _case(golden, 0, Phase.MAIN)
    state.dev_card_deck = [DevCard.KNIGHT, DevCard.VICTORY_POINT, DevCard.MONOPOLY]
    state.players[1].dev_cards = {card: 0 for card in DevCard} | {DevCard.KNIGHT: 1}
    other = state.clone()
    other.players[1].dev_cards = {card: 0 for card in DevCard} | {DevCard.VICTORY_POINT: 1}
    other.dev_card_deck = [DevCard.MONOPOLY, DevCard.KNIGHT, DevCard.KNIGHT]
    other.rng_seed = state.rng_seed + 99

    actions = [decode_action_id(item) for item in ids]
    views = [create_observation(item, 0) for item in (state, other)]
    # The opponent's own view does differ, so the two worlds are not trivially equal.
    assert create_observation(state, 1)["own_total_vp"] != create_observation(other, 1)["own_total_vp"]
    assert context_features(views[0]) == context_features(views[1])
    assert flat_features(views[0]) == flat_features(views[1])
    assert len(flat_features(views[0])) == len(flat_feature_schema()["names"])
    assert encode_actions(views[0], actions) == encode_actions(views[1], actions)

    discards = []
    for item in (state, other):
        item.phase, item.pending_discards = Phase.DISCARD, {0}
        discards.append(encode_discard(create_observation(item, 0)))
    assert discards[0] == discards[1]


def test_public_resources_do_reach_the_inputs(golden):
    state, ids = _case(golden, 0, Phase.MAIN)
    monopoly = next(item for item in ids if decode_action_id(item).action_type == ActionType.PLAY_MONOPOLY)
    action = decode_action_id(monopoly)
    resource = Resource[action.payload["resource"]]
    before = _component(encode_actions(create_observation(state, 0), [action]).components[0])
    state.players[1].resources[resource] += 3
    after = _component(encode_actions(create_observation(state, 0), [action]).components[0])
    assert after["payload.monopoly_take"] == pytest.approx(before["payload.monopoly_take"] + 0.3)


def test_road_building_pairs_chain_the_first_road_into_the_second(golden):
    state, _ = _case(golden, 0, Phase.MAIN)
    pairs = [
        action for action in get_legal_actions(state)
        if action.action_type == ActionType.PLAY_ROAD_BUILDING and len(action.payload["edge_ids"]) == 2
    ]
    observation = create_observation(state, 0)
    encoding = encode_actions(observation, pairs)
    assert all(len(indices) == 2 for indices in encoding.candidates)
    # Pairs that start with the same edge share that first component.
    firsts = {}
    for action, indices in zip(pairs, encoding.candidates, strict=True):
        firsts.setdefault(action.payload["edge_ids"][0], set()).add(indices[0])
    assert all(len(found) == 1 for found in firsts.values())
    assert len(encoding.components) == len(firsts) + len(pairs)
    # The second component counts the first road as already placed.
    action, (first, second) = pairs[0], encoding.candidates[0]
    alone = Action(
        ActionType.PLAY_ROAD_BUILDING, 0, {"edge_ids": [action.payload["edge_ids"][1]]},
    )
    unchained = _component(encode_actions(observation, [alone]).components[0])
    chained = _component(encoding.components[second])
    assert _component(encoding.components[first])["payload.second_road"] == 0
    assert chained["payload.second_road"] == 1
    assert chained["edge.connected_ends"] >= unchained["edge.connected_ends"]


def test_discard_factorization_matches_the_engine_legal_set(golden):
    state, _ = _case(golden, 1, Phase.DISCARD)
    legal = get_legal_actions(state)
    encoding = encode_discard(create_observation(state, 1))
    assert encoding.size == 6 and encoding.held == (4, 3, 0, 2, 3)
    assert encoding.bundle_count() == len(legal)
    assert len({encoding.counts(action) for action in legal} - {None}) == len(legal)
    assert len(encoding.components) < len(legal)
    for action in legal:
        rebuilt = encoding.action(encoding.counts(action))
        assert encoding.counts_for_id(canonical_action_id(action)) == encoding.counts(action)
        assert canonical_action_id(rebuilt) == canonical_action_id(action)
        apply_action(state, rebuilt)
    illegal = [{"WOOL": 6}, {"LUMBER": 5, "BRICK": 1}, {"LUMBER": 4}, {"LUMBER": 7, "BRICK": -1}]
    for resources in illegal:
        assert encoding.counts(Action(ActionType.DISCARD, 1, {"resources": resources})) is None


@pytest.mark.parametrize(
    "action",
    [
        Action(ActionType.DISCARD, 0, {"resources": {"LUMBER": 4, "BRICK": 2}}),
        Action(ActionType.DISCARD, 1, {"resources": {"LUMBER": 4, "BRICK": 2}, "note": 1}),
        Action(ActionType.DISCARD, 1, {"resources": {"LUMBER": 4, "BRICK": 2, "WOOL": 0}}),
        Action(ActionType.DISCARD, 1, {"resources": {"LUMBER": 4, "BRICK": 1, "GRAIN": True}}),
        Action(ActionType.DISCARD, 1, {"resources": [["LUMBER", 4], ["BRICK", 2]]}),
        Action(ActionType.DISCARD, 1, {}),
        Action(ActionType.END_TURN, 1, {}),
        Action(ActionType.DISCARD, True, {"resources": {"LUMBER": 4, "BRICK": 2}}),
    ],
    ids=["wrong-seat", "extra-field", "zero-count", "bool-count", "list-shape", "no-payload", "other-type",
         "bool-seat"],
)
def test_only_the_engine_shape_of_a_bundle_is_legal(golden, action):
    state, _ = _case(golden, 1, Phase.DISCARD)
    encoding = encode_discard(create_observation(state, 1))
    legal = Action(ActionType.DISCARD, 1, {"resources": {"LUMBER": 4, "BRICK": 2}})
    assert encoding.counts(legal) == (4, 2, 0, 0, 0)
    assert encoding.counts(action) is None


def test_a_bool_seat_is_not_the_observing_seat(golden):
    state, ids = _case(golden, 1, Phase.MAIN)
    action = decode_action_id(ids[0])
    with pytest.raises(ValueError, match="observing seat"):
        encode_actions(create_observation(state, 1), [Action(action.action_type, True, action.payload)])


def test_noncanonical_bundle_ids_are_not_legal(golden):
    state, _ = _case(golden, 1, Phase.DISCARD)
    encoding = encode_discard(create_observation(state, 1))
    canonical = '["DISCARD",1,[["resources",[["BRICK",2],["LUMBER",4]]]]]'
    assert encoding.counts_for_id(canonical) == (4, 2, 0, 0, 0)
    for action_id in (
        '["DISCARD",1,[["resources",[["LUMBER",4],["BRICK",2]]]]]',  # unsorted
        '["DISCARD",1,[["resources",[["BRICK",2],["BRICK",2],["LUMBER",4]]]]]',  # repeated resource
        '["DISCARD",1,[["resources",[["BRICK",9]]],["resources",[["BRICK",2],["LUMBER",4]]]]]',  # repeated field
        '["DISCARD", 1, [["resources", [["BRICK", 2], ["LUMBER", 4]]]]]',  # spacing
        '["DISCARD",1,[["resources",5]]]',
        "not json",
    ):
        assert encoding.counts_for_id(action_id) is None, action_id


def test_huge_discard_sets_stay_small(golden):
    state, _ = _case(golden, 0, Phase.DISCARD)
    state.players[0].resources = {resource: 19 for resource in Resource}
    encoding = encode_discard(create_observation(state, 0))
    assert encoding.bundle_count() > 90_000
    assert len(encoding.components) == 5 * 20
