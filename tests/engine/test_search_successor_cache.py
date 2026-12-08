from dataclasses import replace

import pytest

from catan_engine import rules
from catan_engine.actions import ActionType, Phase
from catan_engine.chance import ChanceSourceRequired, DrawOutcome, RollOutcome, StealOutcome
from catan_engine.dev_cards import DevCard
from catan_engine.resources import ALL_RESOURCES, Resource
from catan_engine.state import GameConfig, initialize_game


def _action(state, kind):
    return next(action for action in rules.get_legal_actions(state) if action.type == kind)


def test_successor_hits_return_independent_states_and_evict_least_recent(monkeypatch):
    state = initialize_game(GameConfig(starting_player=0), seed=0)
    first, second, third, *_ = rules.get_legal_actions(state)
    transition = rules.apply_legal_action
    calls = []

    def count(source, action, **kwargs):
        calls.append(action)
        return transition(source, action, **kwargs)

    monkeypatch.setattr(rules, "apply_legal_action", count)
    cache = rules.SearchSuccessorCache(maxsize=2)
    initial = cache.apply(state, first)
    cache.apply(state, second)
    initial.players[0].settlements.clear()
    initial.players[0].resources[Resource.LUMBER] = 5
    initial.config.target_vp = 1
    initial.board.robber_hex_id = 1 - initial.board.robber_hex_id
    initial.action_log.append({"payload": {"node_id": -1}})
    hit = cache.apply(state.clone(), first)
    expected = transition(state, first, record_history=False)
    assert hit == expected
    assert hit.rng_seed == 0 and not hit.action_log
    hit.dev_card_deck.clear()
    hit.chance_counters.roll += 1
    cache.apply(state, third)
    assert cache.apply(state, first) == expected
    cache.apply(state, second)
    assert calls == [first, second, third, second]


@pytest.mark.parametrize("phase, kind, outcomes", [
    (Phase.ROLL, ActionType.ROLL_DICE, (RollOutcome(6), RollOutcome(7))),
    (Phase.STEAL, ActionType.STEAL_RESOURCE, (StealOutcome(Resource.LUMBER), StealOutcome(Resource.BRICK))),
    (Phase.MAIN, ActionType.BUY_DEV_CARD, (DrawOutcome(DevCard.KNIGHT), DrawOutcome(DevCard.VICTORY_POINT))),
])
def test_successor_cache_separates_chance_outcomes(phase, kind, outcomes):
    state = initialize_game(GameConfig(starting_player=0), seed=0)
    state.phase = phase
    state.legal_steal_targets = [1]
    for player in state.players:
        player.resources.update(dict.fromkeys(ALL_RESOURCES, 2))
    action = _action(state, kind)
    cache = rules.SearchSuccessorCache()
    left, right = outcomes
    expected_left = rules.apply_legal_action(state, action, outcome=left, record_history=False)
    expected_right = rules.apply_legal_action(state, action, outcome=right, record_history=False)
    assert expected_left != expected_right
    assert cache.apply(state, action, outcome=left) == expected_left
    assert cache.apply(state, action, outcome=right) == expected_right
    assert cache.apply(state, action, outcome=left) == expected_left
    with pytest.raises(ChanceSourceRequired):
        cache.apply(state, action)
    if isinstance(left, StealOutcome):
        with pytest.raises(ValueError, match="not in the target hand"):
            cache.apply(state, action, outcome=StealOutcome(left.resource.name))
    if isinstance(left, DrawOutcome):
        with pytest.raises(ValueError, match="not in the remaining pool"):
            cache.apply(state, action, outcome=DrawOutcome(left.card.name))


def test_successor_cache_keys_private_world_and_canonical_action(monkeypatch):
    state = initialize_game(GameConfig(starting_player=0), seed=0)
    state.phase = Phase.MAIN
    state.players[0].dev_cards[DevCard.YEAR_OF_PLENTY] = 1
    state.dev_card_deck.remove(DevCard.YEAR_OF_PLENTY)
    action = next(action for action in rules.get_legal_actions(state) if action.type == ActionType.PLAY_YEAR_OF_PLENTY
                  and action.payload["resources"][0] != action.payload["resources"][1])
    mirrored = replace(action, payload={"resources": action.payload["resources"][::-1]})
    transition = rules.apply_legal_action
    calls = []

    def count(source, action, **kwargs):
        calls.append(action)
        return transition(source, action, **kwargs)

    monkeypatch.setattr(rules, "apply_legal_action", count)
    cache = rules.SearchSuccessorCache()
    result = cache.apply(state, action)
    assert cache.apply(state, mirrored) == result
    assert calls == [action]
    assert result.public_dev_card_plays()[0][DevCard.YEAR_OF_PLENTY] == 1

    separate_layout = initialize_game(seed=1).board
    changed = state.clone()
    for edit in (
        lambda: changed.players[1].resources.update({Resource.WOOL: 1}),
        lambda: changed.dev_card_deck.reverse(),
        lambda: setattr(changed.chance_counters, "roll", 2),
        lambda: changed.action_log.append({"action_type": "PLAY_MONOPOLY", "player_id": 0}),
        lambda: setattr(changed, "board", separate_layout),
    ):
        edit()
        assert cache.apply(changed, action) == transition(changed, action, record_history=False)
    assert calls == [action] * 6
