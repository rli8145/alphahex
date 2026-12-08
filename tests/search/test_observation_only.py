"""T2.5: the bot decides from the seat's observation only (no true-state backdoor)."""

from __future__ import annotations

import random

import pytest
from search_fixtures import logged_dev_plays_state, set_dev_cards, trade_heavy_state

from catan_bots.mcts_bot import DEFAULT_WEIGHTS, STRICT_DETERMINIZE_ENV, MCTSBot
from catan_engine.actions import action_key
from catan_engine.dev_cards import DevCard
from catan_engine.observation import create_observation, observation_to_dict
from catan_engine.rules import get_legal_actions


def _bot(**kwargs) -> MCTSBot:
    return MCTSBot(use_value_network=False, weights=DEFAULT_WEIGHTS, **kwargs)


def _tree_signature(node, depth=0, out=None):
    out = [] if out is None else out
    for child in node.children:
        out.append((depth, repr(action_key(child.action)), child.visits, round(child.value, 12)))
        _tree_signature(child, depth + 1, out)
    return out


def _search_stats(state, seed: int, iterations: int = 8) -> tuple:
    bot = _bot(iterations=iterations)
    observation = create_observation(state, state.current_player)
    action = bot.choose_action(observation, get_legal_actions(state), random.Random(seed))
    info = bot.last_decision_info()
    stable = {key: info[key] for key in ("phase", "mode", "iterations", "proven_win", "determinize_fallback", "policy_distribution")}
    tree = _tree_signature(bot.last_search_root) if bot.last_search_root is not None else None
    return action_key(action), bot.last_root_evaluations, stable, tree


def _hidden_card_variants(builder):
    variants = []
    for card in (DevCard.KNIGHT, DevCard.VICTORY_POINT):
        state = builder()
        set_dev_cards(state, 1, card, 1)
        variants.append(state)
    return variants


def _deck_order_variants(builder):
    plain, shuffled = builder(), builder()
    random.Random(9).shuffle(shuffled.dev_card_deck)
    return [plain, shuffled]


@pytest.mark.parametrize(
    "make_pair",
    [
        lambda: _hidden_card_variants(logged_dev_plays_state),
        lambda: _hidden_card_variants(trade_heavy_state),
        lambda: _deck_order_variants(logged_dev_plays_state),
    ],
    ids=["opponent-card-after-logged-plays", "opponent-card-trade-heavy", "deck-order"],
)
def test_same_observation_gives_identical_decisions_and_search_stats(make_pair) -> None:
    first, second = make_pair()
    assert first.to_dict() != second.to_dict(), "the true states must differ in hidden information"
    assert observation_to_dict(create_observation(first, 0)) == observation_to_dict(create_observation(second, 0))
    for seed in (0, 1, 2):
        assert _search_stats(first, seed) == _search_stats(second, seed)


@pytest.mark.parametrize("key", ["_state", "state"])
def test_true_state_input_is_rejected(key) -> None:
    # Review: the bot must not accept the true state on any path (only the frozen legacy
    # bot takes a private snapshot).
    state = logged_dev_plays_state()
    legal = get_legal_actions(state)
    for observation in ({**create_observation(state, 0), key: state}, {"player_id": 0, key: state}):
        with pytest.raises(ValueError, match="seat observation only"):
            _bot().choose_action(observation, legal, random.Random(0))


def test_observation_input_returns_the_callers_action_object() -> None:
    state = logged_dev_plays_state()
    legal = get_legal_actions(state)
    action = _bot(iterations=6).choose_action(create_observation(state, 0), legal, random.Random(4))
    assert any(action is item for item in legal)  # the caller's own object


def test_missing_observation_is_rejected_when_there_is_a_choice() -> None:
    state = logged_dev_plays_state()
    legal = get_legal_actions(state)
    assert len(legal) > 1
    with pytest.raises(ValueError, match="needs the seat observation"):
        _bot().choose_action({"player_id": 0, "phase": "MAIN"}, legal, random.Random(0))


def test_inconsistent_observation_plays_the_fallback_without_the_true_state(monkeypatch) -> None:
    state = trade_heavy_state()
    legal = get_legal_actions(state)
    observation = create_observation(state, 0)
    observation["unseen_dev_card_pool"] = dict(observation["unseen_dev_card_pool"])
    observation["unseen_dev_card_pool"]["KNIGHT"] += 1  # no longer adds up
    with pytest.raises(ValueError):  # strict in tests (conftest)
        _bot().choose_action(dict(observation), legal, random.Random(0))
    monkeypatch.delenv(STRICT_DETERMINIZE_ENV)
    bot = _bot()
    with pytest.warns(RuntimeWarning, match="legal fallback"):
        action = bot.choose_action(dict(observation), legal, random.Random(0))
    assert action == legal[0]
    assert bot.last_decision_info()["determinize_fallback"] is True
    assert bot.determinize_fallbacks == 1


def test_full_game_from_seat_observations_only() -> None:
    # The runner passes non-legacy agents the seat observation alone; the bot would raise
    # on any true-state key, so a finished game shows it never needed one.
    from catan_engine.state import GameConfig
    from catan_eval.runner import play_game

    game = play_game((_bot(), _bot()), seed=3, config=GameConfig(target_vp=6), max_turns=200)
    assert game.failure is None, game.failure
    assert game.winner in (0, 1)


def test_nn_features_for_the_opponent_hide_the_searchers_vp_cards(monkeypatch) -> None:
    # Review: the encoder fed the searching seat's exact total VP (including hidden VP
    # cards) into the simulated opponent's policy and value features.
    import catan_bots.mcts_bot as mcts_bot
    from catan_engine.scoring import total_vp, visible_vp

    seen: list[tuple[int, int, int]] = []  # (viewer, searcher total VP, searcher visible VP)

    def record(state, viewer):
        seen.append((viewer, total_vp(state, 0), visible_vp(state, 0)))

    class FakeNet:
        def predict_policy(self, features):
            return {}

        def predict_state(self, state, player_id):
            record(state, player_id)
            return 0.5

        def predict_states(self, states, player_id):
            for state in states:
                record(state, player_id)
            return [0.5] * len(states)

    real_features = mcts_bot.extract_state_features

    def features(state, viewer):
        record(state, viewer)
        return real_features(state, viewer)

    monkeypatch.setattr(mcts_bot, "extract_state_features", features)
    state = trade_heavy_state()
    set_dev_cards(state, 0, DevCard.VICTORY_POINT, 2)  # the searching seat's hidden VP
    bot = MCTSBot(use_value_network=False, weights=DEFAULT_WEIGHTS, value_network=FakeNet(), iterations=12)
    bot.choose_action(create_observation(state, 0), get_legal_actions(state), random.Random(0))
    opponent_views = [entry for entry in seen if entry[0] == 1]
    own_views = [entry for entry in seen if entry[0] == 0]
    assert opponent_views, "the search should query the NN from the opponent's view"
    assert all(total == visible for _viewer, total, visible in opponent_views)
    assert any(total == visible + 2 for _viewer, total, visible in own_views)  # the seat sees its own
    assert mcts_bot._SEARCH_SEAT.get() is None  # reset after the decision
