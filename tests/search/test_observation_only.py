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


class _Poison:
    """Stands in for the private true state: any use of it fails the test."""

    def __getattr__(self, name):
        raise AssertionError(f"bot read the true state (.{name})")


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
    observation["_state"] = _Poison()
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


def test_observation_without_state_matches_legacy_state_input() -> None:
    state = logged_dev_plays_state()
    legal = get_legal_actions(state)
    observed, legacy = _bot(iterations=6), _bot(iterations=6)
    action_a = observed.choose_action(create_observation(state, 0), legal, random.Random(4))
    action_b = legacy.choose_action({"player_id": 0, "_state": state}, legal, random.Random(4))
    assert action_key(action_a) == action_key(action_b)
    assert observed.last_root_evaluations == legacy.last_root_evaluations
    assert action_a in legal and any(action_a is item for item in legal)  # the caller's own object


def test_inconsistent_observation_plays_the_fallback_without_the_true_state(monkeypatch) -> None:
    state = trade_heavy_state()
    legal = get_legal_actions(state)
    observation = create_observation(state, 0)
    observation["unseen_dev_card_pool"] = dict(observation["unseen_dev_card_pool"])
    observation["unseen_dev_card_pool"]["KNIGHT"] += 1  # no longer adds up
    observation["_state"] = _Poison()
    with pytest.raises(ValueError):  # strict in tests (conftest)
        _bot().choose_action(dict(observation), legal, random.Random(0))
    monkeypatch.delenv(STRICT_DETERMINIZE_ENV)
    bot = _bot()
    with pytest.warns(RuntimeWarning, match="legal fallback"):
        action = bot.choose_action(dict(observation), legal, random.Random(0))
    assert action == legal[0]
    assert bot.last_decision_info()["determinize_fallback"] is True
    assert bot.determinize_fallbacks == 1


def test_full_game_never_touches_the_true_state() -> None:
    from catan_engine.state import GameConfig
    from catan_eval.runner import play_game

    class ObservationOnly:
        def __init__(self) -> None:
            self.bot = _bot()

        def choose_action(self, observation, legal, rng, *, deadline=None):
            observation = dict(observation)
            observation["_state"] = _Poison()
            return self.bot.choose_action(observation, legal, rng, deadline=deadline)

        def last_decision_info(self):
            return self.bot.last_decision_info()

    game = play_game((ObservationOnly(), ObservationOnly()), seed=3, config=GameConfig(target_vp=6), max_turns=200)
    assert game.failure is None, game.failure
    assert game.winner in (0, 1)
