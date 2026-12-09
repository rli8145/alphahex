from __future__ import annotations

import random
from collections import Counter
from dataclasses import replace
from time import perf_counter

import pytest
from search_fixtures import CONTESTED_NODE, contested_spot_state, knight_win_state, set_dev_cards, trade_heavy_state

from catan_bots.search import lookahead
from catan_bots.search.lookahead import LookaheadBot
from catan_engine.actions import Action, ActionType, Phase
from catan_engine.chance import RollOutcome, roll_distribution
from catan_engine.dev_cards import DevCard
from catan_engine.observation import create_observation, determinize
from catan_engine.resources import Resource
from catan_engine.rules import apply_action, get_legal_actions, roll_context


@pytest.mark.parametrize("branch_limit", [None, 2])
def test_agents_are_observation_only_and_repeatable(branch_limit):
    state = trade_heavy_state()
    set_dev_cards(state, 1, DevCard.KNIGHT, 1)
    hidden_variant = state.clone()
    set_dev_cards(hidden_variant, 1, DevCard.KNIGHT, 0)
    set_dev_cards(hidden_variant, 1, DevCard.VICTORY_POINT, 1)
    hidden_variant.dev_card_deck.reverse()
    observation = create_observation(state, 0)
    assert observation == create_observation(hidden_variant, 0)
    legal = get_legal_actions(state)

    agent = LookaheadBot(branch_limit=branch_limit)
    rng = random.Random(12)
    initial_rng = rng.getstate()
    selected = agent.choose_action(observation, legal, rng)
    assert rng.getstate() == initial_rng
    assert any(action is selected for action in legal)
    assert agent.choose_action(create_observation(hidden_variant, 0), legal, rng) is selected
    for key in ("_state", "state"):
        for deadline in (None, 0.0):
            with pytest.raises(ValueError, match="create_observation"):
                agent.choose_action({**observation, key: state}, legal, rng, deadline=deadline)


def test_purchase_marginalizes_the_actors_unseen_pool():
    state = trade_heavy_state()
    set_dev_cards(state, 1, DevCard.KNIGHT, 1)
    observation = create_observation(state, 0)
    world = determinize(observation, random.Random(14))
    buy = next(action for action in get_legal_actions(world) if action.action_type == ActionType.BUY_DEV_CARD)
    outcomes = lookahead._successors(world, buy, random.Random(8))
    draw_weights = Counter()
    for probability, successor in outcomes:
        card = next(card for card, count in successor.players[0].new_dev_cards.items() if count)
        draw_weights[card] += probability
    unseen = Counter(state.dev_card_deck) + Counter({DevCard.KNIGHT: 1})
    assert draw_weights == pytest.approx({card: count / unseen.total() for card, count in unseen.items()})


def test_stealing_knight_uses_resource_multiplicity_and_remains_a_win():
    state = knight_win_state()
    knight = next(action for action in get_legal_actions(state) if action.payload.get("target_player") == 1)
    outcomes = lookahead._successors(state, knight, random.Random(1))
    assert {
        resource: probability
        for probability, successor in outcomes
        for resource in Resource
        if successor.players[0].resources[resource] > state.players[0].resources[resource]
    } == pytest.approx({Resource.ORE: 0.5, Resource.GRAIN: 0.25, Resource.WOOL: 0.25})
    assert all(successor.winner == 0 for _, successor in outcomes)
    observation = create_observation(state, 0)
    legal = get_legal_actions(state)
    for branch_limit in (None, 1):
        bot = LookaheadBot(branch_limit=branch_limit)
        assert bot.choose_action(observation, legal, random.Random(1)).action_type == ActionType.PLAY_KNIGHT


@pytest.mark.parametrize("balanced", [False, True])
def test_second_ply_scores_every_forced_roll_outcome(balanced):
    state = trade_heavy_state()
    state.config = replace(state.config, balanced_dice=balanced)
    state.seven_roll_history = [True] * 5
    end = Action(ActionType.END_TURN, 0)
    reply_state = apply_action(state, end)
    roll = Action(ActionType.ROLL_DICE, 1)
    assert reply_state.phase == Phase.ROLL
    bot = LookaheadBot(branch_limit=2)
    expected = sum(
        float(probability) * bot._value(apply_action(reply_state, roll, outcome=RollOutcome(total)), 0, 0.0)
        for total, probability in roll_distribution(roll_context(reply_state, 1)).items()
    )
    assert bot._reply_value(reply_state, 0, 0.0, random.Random(2)) == pytest.approx(expected)


def test_opponent_reply_prefers_its_own_best_settlement():
    state = contested_spot_state(to_move=1)
    for resource in (Resource.LUMBER, Resource.BRICK, Resource.WOOL, Resource.GRAIN):
        state.players[1].resources[resource] = 1
    block = Action(ActionType.BUILD_SETTLEMENT, 1, {"node_id": CONTESTED_NODE})
    bot = LookaheadBot(branch_limit=2)
    outcome = apply_action(state, block)
    expected = bot._expected_score(state, block, [(1.0, outcome)], 0, None)
    assert bot._reply_value(state, 0, 0.0, random.Random(7)) == pytest.approx(expected)


def test_second_ply_can_choose_a_trade_for_the_same_seats_city():
    state = contested_spot_state(to_move=0)
    state.players[0].resources.update({Resource.WOOL: 4, Resource.GRAIN: 2, Resource.ORE: 2})
    observation = create_observation(state, 0)
    legal = get_legal_actions(state)
    greedy = LookaheadBot().choose_action(observation, legal, random.Random(2))
    shallow = LookaheadBot(branch_limit=lookahead.DEFAULT_BRANCH_LIMIT).choose_action(observation, legal, random.Random(2))
    assert greedy.action_type == ActionType.BUY_DEV_CARD
    assert shallow.action_type == ActionType.MARITIME_TRADE and shallow.payload["receive"] == "ORE"
    successor = apply_action(state, shallow)
    assert successor.current_player == 0
    assert any(action.action_type == ActionType.BUILD_CITY for action in get_legal_actions(successor))


def _out_of_turn_discard(cards_per_resource):
    state = contested_spot_state(to_move=1)
    state.phase = Phase.ROLL
    state.players[0].resources = {resource: cards_per_resource for resource in Resource}
    return apply_action(state, Action(ActionType.ROLL_DICE, 1), outcome=RollOutcome(7))


def test_out_of_turn_discard_can_continue_to_the_rollers_robber_move():
    state = _out_of_turn_discard(2)
    assert state.current_player == 0 and state.turn_owner() == 1
    observation = create_observation(state, 0)
    legal = get_legal_actions(state)
    for branch_limit in (None, 2):
        selected = LookaheadBot(branch_limit=branch_limit).choose_action(observation, legal, random.Random(4))
        successor = apply_action(state, selected)
        assert successor.phase == Phase.MOVE_ROBBER and successor.current_player == 1


def test_greedy_discard_matches_full_successor_scoring():
    state = _out_of_turn_discard(3)
    observation = create_observation(state, 0)
    legal = get_legal_actions(state)
    bot = LookaheadBot()
    token = lookahead._HEURISTIC_OPTIONS.set(lookahead._OPTIONS)
    try:
        discard_key = lookahead._discard_key(state, 0)
        expected = max(legal, key=lambda action: bot._value(apply_action(state, action), 0, -discard_key(action)))
    finally:
        lookahead._HEURISTIC_OPTIONS.reset(token)
    assert bot.choose_action(observation, legal, random.Random(4)) is expected


def test_greedy_discard_stops_between_scored_bundles_and_keeps_best(monkeypatch):
    state = _out_of_turn_discard(8)
    observation = create_observation(state, 0)
    legal = get_legal_actions(state)
    assert len(legal) > 1000
    scored = []
    transitions = []
    original_discard_key = lookahead._discard_key
    original_successors = lookahead._successors

    def discard_key(world, seat):
        original = original_discard_key(world, seat)

        def score(action):
            scored.append(action)
            return original(action)

        return score

    def successors(world, action, rng):
        transitions.append(action)
        return original_successors(world, action, rng)

    def check_deadline():
        if len(scored) == 3:
            raise lookahead._DeadlineReached

    monkeypatch.setattr(lookahead, "_discard_key", discard_key)
    monkeypatch.setattr(lookahead, "_successors", successors)
    monkeypatch.setattr(lookahead, "_check_deadline", check_deadline)
    bot = LookaheadBot()
    result = bot.choose_action(observation, legal, random.Random(4), deadline=perf_counter() + 5)
    assert scored == legal[:3]
    assert transitions == legal[:1]
    token = lookahead._HEURISTIC_OPTIONS.set(lookahead._OPTIONS)
    try:
        key = original_discard_key(state, 0)
        expected = max(scored, key=lambda action: bot._value(apply_action(state, action), 0, -key(action)))
    finally:
        lookahead._HEURISTIC_OPTIONS.reset(token)
    assert result is expected


def test_deadline_during_first_deep_reply_returns_completed_greedy_action(monkeypatch):
    state = trade_heavy_state()
    legal = get_legal_actions(state)
    observation = create_observation(state, 0)
    greedy = LookaheadBot().choose_action(observation, legal, random.Random(3))

    def expire(*args, **kwargs):
        raise lookahead._DeadlineReached

    # An oversized branch limit makes the shallow agent's first pass identical to greedy.
    monkeypatch.setattr(LookaheadBot, "_reply_value", expire)
    chosen = LookaheadBot(branch_limit=len(legal)).choose_action(
        observation, legal, random.Random(3), deadline=perf_counter() + 5
    )
    assert chosen is greedy
