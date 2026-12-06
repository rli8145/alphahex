from itertools import combinations_with_replacement

import pytest

from catan_engine import replay as replay_module
from catan_engine.actions import Action, ActionType, IllegalActionError, Phase, action_key
from catan_engine.dev_cards import DevCard
from catan_engine.replay import (
    Replay,
    ReplayEvent,
    ReplayHeader,
    ReplayResult,
    StopReason,
    decode_replay,
    load_replay,
    save_replay,
    state_at,
    state_digest,
)
from catan_engine.resources import ALL_RESOURCES, Resource
from catan_engine.rules import apply_action, get_legal_actions, is_legal_action
from catan_engine.state import GameConfig, GameState, initialize_game


def _main() -> GameState:
    state = initialize_game(GameConfig(starting_player=0), seed=0)
    state.phase = Phase.MAIN
    state.players[0].dev_cards[DevCard.YEAR_OF_PLENTY] = 1
    return state


def _pick(first: Resource, second: Resource) -> Action:
    return Action(ActionType.PLAY_YEAR_OF_PLENTY, 0, {"resources": [first.name, second.name]})


def test_year_of_plenty_offers_each_multiset_once_in_resource_order():
    actions = [action for action in get_legal_actions(_main()) if action.type == ActionType.PLAY_YEAR_OF_PLENTY]

    assert len(actions) == len({action_key(action) for action in actions}) == 15
    assert actions == [_pick(first, second) for first, second in combinations_with_replacement(ALL_RESOURCES, 2)]


def test_swapped_legacy_orders_are_legal_and_produce_the_same_state_and_log():
    state = _main()
    state.players[1].resources.update({Resource.WOOL: 18, Resource.ORE: 18})
    canonical = _pick(Resource.WOOL, Resource.ORE)
    swapped = _pick(Resource.ORE, Resource.WOOL)

    assert action_key(canonical) == action_key(swapped)
    assert is_legal_action(state, canonical) and is_legal_action(state, swapped)
    first = apply_action(state, canonical)
    second = apply_action(state, swapped)

    assert first.to_dict() == second.to_dict()
    assert second.action_log[-1] == canonical.to_dict()
    assert swapped.payload["resources"] == ["ORE", "WOOL"]
    assert second.bank_counts()[Resource.WOOL] == second.bank_counts()[Resource.ORE] == 0


def test_empty_supply_produces_a_stable_legal_set_and_rejects_legacy_pairs():
    state = _main()
    state.players[1].resources.update(dict.fromkeys(ALL_RESOURCES, 19))
    legal = get_legal_actions(state)

    assert legal == get_legal_actions(state.clone()) == [Action(ActionType.END_TURN, 0)]
    with pytest.raises(IllegalActionError):
        apply_action(state, _pick(Resource.ORE, Resource.WOOL))
    assert state.players[0].dev_cards[DevCard.YEAR_OF_PLENTY] == 1


def test_versioned_replay_decodes_ordered_picks_and_verifies_the_original_state(tmp_path, monkeypatch):
    initial = _main()
    ordered = _pick(Resource.ORE, Resource.WOOL)
    historical = apply_action(initial, _pick(Resource.WOOL, Resource.ORE))
    historical.action_log[-1] = ordered.to_dict()  # the wire order recorded before canonicalization
    archive = Replay(
        ReplayHeader(0, initial),
        (ReplayEvent(1, ordered, 0),),
        ReplayResult(None, (0, 0), StopReason.ACTION_CAP, True, state_digest(historical)),
    )
    monkeypatch.setattr(replay_module, "DEFAULT_REPLAY_DIR", tmp_path)
    save_replay(archive, str(tmp_path / "ordered.json"))

    loaded = decode_replay(load_replay("ordered.json"))

    assert isinstance(loaded, Replay)
    assert loaded.events[0].action == ordered
    assert state_at(loaded, 1).to_dict() == historical.to_dict()
