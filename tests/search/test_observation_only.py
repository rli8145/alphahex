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
    # Enough iterations for merit-ordered widening (T3.3) to reach the opponent's turn.
    bot = MCTSBot(use_value_network=False, weights=DEFAULT_WEIGHTS, value_network=FakeNet(), iterations=40)
    bot.choose_action(create_observation(state, 0), get_legal_actions(state), random.Random(0))
    opponent_views = [entry for entry in seen if entry[0] == 1]
    own_views = [entry for entry in seen if entry[0] == 0]
    assert opponent_views, "the search should query the NN from the opponent's view"
    assert all(total == visible for _viewer, total, visible in opponent_views)
    assert any(total == visible + 2 for _viewer, total, visible in own_views)  # the seat sees its own
    assert mcts_bot._SEARCH_SEAT.get() is None  # reset after the decision


def _seat_one_to_move(searcher_card: DevCard):
    """Seat 1 to move with a dev card affordable; seat 0 (the searcher) holds ``searcher_card``."""
    from catan_engine.actions import Phase
    from catan_engine.resources import Resource

    state = trade_heavy_state()
    state.players[1].settlements = {max(state.board.nodes)}
    state.players[1].settlements_remaining -= 1
    state.players[1].resources = {resource: 2 for resource in Resource}
    set_dev_cards(state, 0, searcher_card, 1)
    state.current_player = 1
    state.phase = Phase.MAIN
    return state


def test_simulated_opponent_scores_purchases_from_its_own_unseen_pool() -> None:
    # Review P2: the opponent's purchase scoring used the sampled world's deck, which
    # reflects the searcher's real hand. Swapping the searcher's hidden VP card for a
    # Knight left seat 1's observation unchanged but moved its VP-draw estimate (4/24 vs
    # 5/24) and could flip its choice. Scored from seat 1's unseen pool it can't.
    import catan_bots.mcts_bot as mcts_bot

    worlds = [_seat_one_to_move(DevCard.VICTORY_POINT), _seat_one_to_move(DevCard.KNIGHT)]
    assert observation_to_dict(create_observation(worlds[0], 1)) == observation_to_dict(create_observation(worlds[1], 1))
    token = mcts_bot._SEARCH_SEAT.set(0)  # seat 0 is the searching seat
    try:
        scored = []
        for world in worlds:
            legal = get_legal_actions(world)
            assert any(a.action_type.name == "BUY_DEV_CARD" for a in legal)
            items = mcts_bot._scored_main_candidates(world, 1, legal, len(legal), DEFAULT_WEIGHTS, None, random.Random(0))
            scored.append({action_key(item.action): round(item.score, 9) for item in items})
        assert scored[0] == scored[1]
        pools = [mcts_bot._buyer_unseen_pool(world, 1) for world in worlds]
        assert pools[0] == pools[1]  # seat 1 can't tell the searcher's card from the deck
    finally:
        mcts_bot._SEARCH_SEAT.reset(token)


def test_searchers_purchase_expectation_uses_its_unseen_pool() -> None:
    # For the searching seat the buyer pool is exactly its observation's unseen pool,
    # whatever split between deck and opponent hand the world sampled.
    import catan_bots.mcts_bot as mcts_bot

    state = trade_heavy_state()
    set_dev_cards(state, 1, DevCard.MONOPOLY, 1)
    observation = create_observation(state, 0)
    pool = mcts_bot._buyer_unseen_pool(state, 0)
    expected = {DevCard[name]: count for name, count in observation["unseen_dev_card_pool"].items() if count}
    assert pool == expected


def _constrained_purchase_state(opponent_visible_vp: int):
    """Seat 0 can buy; unseen to it: one VP and one Knight; seat 1 has one hidden slot."""
    from dataclasses import replace

    state = trade_heavy_state()
    state.config = replace(state.config, target_vp=3)
    nodes = sorted(node for node in state.board.nodes if node not in state.players[0].settlements)
    state.players[1].settlements = set(nodes[-opponent_visible_vp:]) if opponent_visible_vp else set()
    state.dev_card_deck = [DevCard.VICTORY_POINT]
    state.players[1].dev_cards[DevCard.KNIGHT] = 1
    return state


def test_purchase_law_respects_what_public_vp_rules_out() -> None:
    # Review P2: seat 1 is visibly one point below the target in a running game, so its
    # hidden slot can't be the VP card; the VP must be the next draw. Scoring used to give
    # the Knight 50% and build a successor with seat 1 at the target.
    import catan_bots.mcts_bot as mcts_bot
    from catan_engine.actions import ActionType
    from catan_engine.scoring import total_vp

    state = _constrained_purchase_state(opponent_visible_vp=2)
    assert mcts_bot._buyer_draw_law(state, 0) == [(1.0, DevCard.VICTORY_POINT)]
    buy = next(a for a in get_legal_actions(state) if a.action_type == ActionType.BUY_DEV_CARD)
    outcomes = mcts_bot._dev_card_outcomes(state, buy)
    assert [p for p, _successor in outcomes] == [1.0]
    assert all(total_vp(successor, 1) < successor.config.target_vp for _p, successor in outcomes)


def test_purchase_law_is_the_pool_when_public_vp_rules_nothing_out() -> None:
    import catan_bots.mcts_bot as mcts_bot

    state = _constrained_purchase_state(opponent_visible_vp=0)  # far from the target
    law = dict((card, p) for p, card in mcts_bot._buyer_draw_law(state, 0))
    assert law == pytest.approx({DevCard.VICTORY_POINT: 0.5, DevCard.KNIGHT: 0.5})
