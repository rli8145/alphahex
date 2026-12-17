"""T3.2: chance-correct search (outcomes as distinct children, exact expectations)."""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import replace

import pytest
from search_fixtures import knight_win_state, set_played_knights, trade_heavy_state

import catan_bots.mcts_bot as mcts_bot
from catan_bots.mcts_bot import (
    DEFAULT_WEIGHTS,
    MCTSBot,
    _chance_law,
    _chance_successors,
    _reward,
    _sample_outcome,
    _scored_main_candidates,
)
from catan_engine.actions import Action, ActionType, Phase
from catan_engine.chance import DrawOutcome, RollOutcome, StealOutcome
from catan_engine.resources import Resource
from catan_engine.observation import create_observation
from catan_engine.rules import get_legal_actions


# Chance nodes are opt-in (HeuristicOptions.chance / spec flag chance=1); these tests turn
# them on, both for whole searches and for the module-level helpers they call directly.
CHANCE_OPTIONS = replace(mcts_bot.DEFAULT_HEURISTIC_OPTIONS, chance=True)


@pytest.fixture(autouse=True)
def chance_nodes_on():
    token = mcts_bot._HEURISTIC_OPTIONS.set(CHANCE_OPTIONS)
    yield
    mcts_bot._HEURISTIC_OPTIONS.reset(token)


def _bot(**kwargs) -> MCTSBot:
    kwargs.setdefault("heuristic_options", CHANCE_OPTIONS)
    return MCTSBot(use_value_network=False, weights=DEFAULT_WEIGHTS, **kwargs)


def _walk(node):
    yield node
    for child in node.children:
        yield from _walk(child)


def _roll_state(balanced: bool = False, sevens: list[int] | None = None):
    state = trade_heavy_state()
    state.config = replace(state.config, balanced_dice=balanced)
    state.seven_roll_history = list(sevens or [])
    state.phase = Phase.ROLL
    return state


# --- Exact laws -------------------------------------------------------------------------------


def test_dice_law_is_2d6() -> None:
    law = dict((outcome.total, p) for p, outcome in _chance_law(_roll_state(), Action(ActionType.ROLL_DICE, 0)))
    assert sorted(law) == list(range(2, 13))
    assert sum(law.values()) == pytest.approx(1.0)
    assert law[7] == pytest.approx(6 / 36) and law[2] == pytest.approx(1 / 36)


def test_dice_law_follows_the_balanced_dice_nudge() -> None:
    # Balanced dice reroll a seven when the roller owns two of the last three sevens.
    plain = dict((o.total, p) for p, o in _chance_law(_roll_state(True, [1, 1, 1]), Action(ActionType.ROLL_DICE, 0)))
    nudged = dict((o.total, p) for p, o in _chance_law(_roll_state(True, [0, 1, 0]), Action(ActionType.ROLL_DICE, 0)))
    assert plain[7] == pytest.approx(6 / 36)
    assert nudged[7] < plain[7] and sum(nudged.values()) == pytest.approx(1.0)


def test_steal_law_uses_the_victims_hand_multiplicities() -> None:
    state = knight_win_state()  # player 1 holds 2 ore, 1 grain, 1 wool
    knight = next(a for a in get_legal_actions(state) if a.payload.get("target_player") == 1)
    law = {o.resource: p for p, o in _chance_law(state, knight)}
    assert law == pytest.approx({Resource.ORE: 0.5, Resource.GRAIN: 0.25, Resource.WOOL: 0.25})
    state.players[1].resources = {resource: 0 for resource in Resource}
    knight = next((a for a in get_legal_actions(state) if a.payload.get("target_player") == 1), None)
    if knight is not None:  # an empty hand may make the target ineligible
        assert _chance_law(state, knight) == [(1.0, StealOutcome(None))]


def test_draw_law_uses_the_deck_composition() -> None:
    state = trade_heavy_state()
    buy = next(a for a in get_legal_actions(state) if a.action_type == ActionType.BUY_DEV_CARD)
    law = {o.card: p for p, o in _chance_law(state, buy)}
    counts = Counter(state.dev_card_deck)
    assert law == pytest.approx({card: n / len(state.dev_card_deck) for card, n in counts.items()})
    assert all(isinstance(o, DrawOutcome) for _p, o in _chance_law(state, buy))


def test_deterministic_actions_have_no_law() -> None:
    state = trade_heavy_state()
    end_turn = next(a for a in get_legal_actions(state) if a.action_type == ActionType.END_TURN)
    assert _chance_law(state, end_turn) is None


# --- Expected values --------------------------------------------------------------------------


def test_root_chance_child_value_is_the_exact_expectation() -> None:
    state = trade_heavy_state()
    bot = _bot(iterations=1)
    bot.choose_action(create_observation(state, 0), get_legal_actions(state), random.Random(0))
    buy_node = next(c for c in bot.last_search_root.children if c.action.action_type == ActionType.BUY_DEV_CARD)
    assert buy_node.chance_law is not None
    world = bot.last_search_root.state  # the determinized world the search used
    expected = sum(
        p * _reward(successor, 0, DEFAULT_WEIGHTS, None)
        for p, successor in _chance_successors(world, buy_node.action, random.Random(0))
    )
    assert buy_node.initial_value == pytest.approx(expected, rel=1e-12)


def test_preview_score_of_a_stealing_knight_is_the_expectation() -> None:
    state = knight_win_state()
    set_played_knights(state, 0, 0)
    legal = get_legal_actions(state)
    knight = next(a for a in legal if a.payload.get("target_player") == 1)
    from catan_engine.actions import action_key

    candidates = _scored_main_candidates(state, 0, legal, len(legal), DEFAULT_WEIGHTS, None, random.Random(0))
    scored = {action_key(item.action): item.score for item in candidates}
    assert action_key(knight) in scored
    outcomes = _chance_successors(state, knight, random.Random(0))
    expected = sum(
        p * mcts_bot._score_successors(state, 0, [knight], [succ], DEFAULT_WEIGHTS, None, None)[0] for p, succ in outcomes
    )
    assert scored[action_key(knight)] == pytest.approx(expected, rel=1e-12)


# --- Sampling: repeatable, unbiased, no frozen outcomes ---------------------------------------


def test_outcome_sampling_matches_the_law_and_is_repeatable() -> None:
    law = _chance_law(_roll_state(), Action(ActionType.ROLL_DICE, 0))
    draws = [_sample_outcome(law, random.Random(7)) for _ in range(3)]
    assert draws[0] == draws[1] == draws[2]  # same RNG state, same outcome
    rng = random.Random(1)
    counts = Counter(_sample_outcome(law, rng).total for _ in range(20000))
    for p, outcome in law:
        assert counts[outcome.total] / 20000 == pytest.approx(p, abs=0.01)


def test_large_branches_are_sampled_repeatably(monkeypatch) -> None:
    monkeypatch.setattr(mcts_bot, "_EXACT_CHANCE_MAX_OUTCOMES", 1)  # force the sampling path
    state = _roll_state()
    roll = Action(ActionType.ROLL_DICE, 0)
    first = _chance_successors(state, roll, random.Random(5))
    second = _chance_successors(state, roll, random.Random(5))
    assert len(first) == mcts_bot._SAMPLED_CHANCE_OUTCOMES
    assert sum(w for w, _s in first) == pytest.approx(1.0)
    assert [s.dice_roll for _w, s in first] == [s.dice_roll for _w, s in second]


def _roll_chance_nodes(seed: int, iterations: int = 120):
    state = trade_heavy_state()
    bot = _bot(iterations=iterations)
    bot.choose_action(create_observation(state, 0), get_legal_actions(state), random.Random(seed))
    return [n for n in _walk(bot.last_search_root) if n.chance_law is not None and n.action.action_type == ActionType.ROLL_DICE]


def test_in_tree_chance_nodes_branch_into_outcomes() -> None:
    nodes = _roll_chance_nodes(0)
    assert nodes, "the tree should reach the opponent's dice roll"
    busiest = max(nodes, key=lambda n: n.visits)
    assert len(busiest.outcome_children) >= 2  # no frozen outcome
    # Children are keyed by the outcome and its public consequence (the winner).
    assert all(isinstance(outcome, RollOutcome) for outcome, _winner in busiest.outcome_children)
    assert sum(child.visits for child in busiest.outcome_children.values()) == busiest.visits
    for (outcome, winner), child in busiest.outcome_children.items():
        assert child.state.dice_roll == outcome.total and child.state.winner == winner


def test_search_with_chance_nodes_is_repeatable_for_a_fixed_seed() -> None:
    def signature(nodes):
        return sorted((n.visits, sorted((o.total, c.visits) for (o, _w), c in n.outcome_children.items())) for n in nodes)

    assert signature(_roll_chance_nodes(3)) == signature(_roll_chance_nodes(3))


def _opponent_buys(opponent_visible_vp: int):
    """Seat 1 to move and able to buy; unseen to seat 0: one VP (deck) and seat 1's Knight."""
    from catan_engine.dev_cards import DevCard

    state = trade_heavy_state()
    state.config = replace(state.config, target_vp=3)
    nodes = sorted(node for node in state.board.nodes if node not in state.players[0].settlements)
    state.players[1].settlements = set(nodes[-opponent_visible_vp:]) if opponent_visible_vp else {nodes[-1]}
    state.players[1].resources = {resource: 2 for resource in Resource}
    state.dev_card_deck = [DevCard.VICTORY_POINT]
    state.players[1].dev_cards[DevCard.KNIGHT] = 1
    state.current_player = 1
    state.phase = Phase.MAIN
    return state


def test_draw_chance_law_is_the_searchers_belief_with_public_vp_bounds() -> None:
    from catan_engine.dev_cards import DevCard

    token = mcts_bot._SEARCH_SEAT.set(0)  # seat 0 searches; seat 1 buys in the tree
    try:
        bound = _opponent_buys(opponent_visible_vp=2)  # one point below the target
        buy = next(a for a in get_legal_actions(bound) if a.action_type == ActionType.BUY_DEV_CARD)
        assert _chance_law(bound, buy) == [(1.0, DrawOutcome(DevCard.VICTORY_POINT))]
        free = _opponent_buys(opponent_visible_vp=1)
        buy = next(a for a in get_legal_actions(free) if a.action_type == ActionType.BUY_DEV_CARD)
        law = {o.card: p for p, o in _chance_law(free, buy)}
        assert law == pytest.approx({DevCard.VICTORY_POINT: 0.5, DevCard.KNIGHT: 0.5})
        # Drawing the Knight (in seat 1's hand in this world) re-deals seat 1's slot first.
        successor = mcts_bot._apply_outcome(free, buy, DrawOutcome(DevCard.KNIGHT), random.Random(0))
        player = successor.players[1]
        assert player.new_dev_cards[DevCard.KNIGHT] == 1 and player.dev_cards[DevCard.VICTORY_POINT] == 1
        cards = lambda s: sum(sum(p.dev_cards.values()) + sum(p.new_dev_cards.values()) for p in s.players) + len(s.dev_card_deck)
        assert cards(successor) == cards(free)
    finally:
        mcts_bot._SEARCH_SEAT.reset(token)


def test_chance_nodes_are_off_by_default() -> None:
    # Default play stays the pre-T3.2 search: one resolved successor per chance action.
    state = trade_heavy_state()
    legal = get_legal_actions(state)
    token = mcts_bot._HEURISTIC_OPTIONS.set(mcts_bot.DEFAULT_HEURISTIC_OPTIONS)
    try:
        default = MCTSBot(use_value_network=False, weights=DEFAULT_WEIGHTS, iterations=40)
        assert default.heuristic_options.chance is False
        default.choose_action(create_observation(state, 0), legal, random.Random(0))
        assert not any(node.chance_law is not None for node in _walk(default.last_search_root))
    finally:
        mcts_bot._HEURISTIC_OPTIONS.reset(token)
    enabled = _bot(iterations=40)
    enabled.choose_action(create_observation(state, 0), legal, random.Random(0))
    assert any(node.chance_law is not None for node in _walk(enabled.last_search_root))


def _three_card_world(opponent_card, *, opponent_visible_vp: int = 0):
    """Seat 0 can buy; unseen to it: VP, Knight, Monopoly. Seat 1 holds ``opponent_card``
    (its single hidden slot), the deck holds the other two."""
    from catan_engine.dev_cards import DevCard

    state = trade_heavy_state()
    state.config = replace(state.config, target_vp=3)
    cards = [DevCard.VICTORY_POINT, DevCard.KNIGHT, DevCard.MONOPOLY]
    state.dev_card_deck = [card for card in cards if card != opponent_card]
    state.players[1].dev_cards[opponent_card] = 1
    nodes = sorted(node for node in state.board.nodes if node not in state.players[0].settlements)
    state.players[1].settlements = set(nodes[-opponent_visible_vp:]) if opponent_visible_vp else set()
    return state


def test_draw_resamples_the_other_hand_conditioned_on_the_draw() -> None:
    # Review P2: given the buyer draws the Knight, seat 1 holds the VP with probability 1/2
    # (VP or Monopoly), from every starting determinization. The old swap gave 1/3.
    from collections import Counter as _Counter

    from catan_engine.dev_cards import DevCard

    for start in (DevCard.VICTORY_POINT, DevCard.KNIGHT, DevCard.MONOPOLY):
        world = _three_card_world(start)
        held = _Counter()
        for seed in range(4000):
            after = mcts_bot._world_after_draw(world, 0, DevCard.KNIGHT, random.Random(seed))
            assert after.dev_card_deck[0] == DevCard.KNIGHT
            (card,) = [c for c, n in after.players[1].dev_cards.items() if n]
            held[card] += 1
        assert set(held) == {DevCard.VICTORY_POINT, DevCard.MONOPOLY}
        assert held[DevCard.VICTORY_POINT] / 4000 == pytest.approx(0.5, abs=0.03)


def test_draw_resampling_respects_a_binding_vp_bound() -> None:
    # Seat 1 is visibly one below the target: its slot can't be the VP, so after the Knight
    # is drawn it holds the Monopoly in every world, whatever the starting determinization.
    from catan_engine.dev_cards import DevCard

    for start in (DevCard.KNIGHT, DevCard.MONOPOLY):  # starting worlds consistent with the bound
        world = _three_card_world(start, opponent_visible_vp=2)
        for seed in range(200):
            after = mcts_bot._world_after_draw(world, 0, DevCard.KNIGHT, random.Random(seed))
            assert after.players[1].dev_cards[DevCard.MONOPOLY] == 1
            assert after.players[1].dev_cards[DevCard.VICTORY_POINT] == 0


def test_rollout_draws_follow_the_law_not_the_deck_order() -> None:
    # Review P2: rollouts used to take the determinized deck's top card after a buy.
    from catan_engine.dev_cards import DevCard

    state = trade_heavy_state()
    state.dev_card_deck = [DevCard.VICTORY_POINT, DevCard.KNIGHT]  # VP on top
    buy = next(a for a in get_legal_actions(state) if a.action_type == ActionType.BUY_DEV_CARD)
    drawn = lambda s: next(c for c, n in s.players[0].new_dev_cards.items() if n)
    cards = [drawn(mcts_bot._rollout_step(state, buy, random.Random(seed))) for seed in range(2000)]
    assert cards.count(DevCard.VICTORY_POINT) / 2000 == pytest.approx(0.5, abs=0.04)
    again = [drawn(mcts_bot._rollout_step(state, buy, random.Random(seed))) for seed in range(50)]
    assert again == cards[:50]  # repeatable for a fixed seed
    token = mcts_bot._HEURISTIC_OPTIONS.set(mcts_bot.DEFAULT_HEURISTIC_OPTIONS)  # flag off
    try:
        assert {drawn(mcts_bot._rollout_step(state, buy, random.Random(seed))) for seed in range(20)} == {DevCard.VICTORY_POINT}
    finally:
        mcts_bot._HEURISTIC_OPTIONS.reset(token)


def test_tree_draw_children_carry_their_public_outcome() -> None:
    # Review P2: the opponent at 1 visible VP (target 3, one hidden slot, unseen {VP, VP,
    # Knight}) wins its purchase with probability 1/3 (a VP draw wins only if its slot holds
    # the other VP). Caching one successor per drawn card gave 0/3000 or 2034/3000.
    from catan_engine.dev_cards import DevCard

    state = trade_heavy_state()
    state.config = replace(state.config, target_vp=3)
    state.players[1].settlements = {max(state.board.nodes)}
    state.players[1].resources = {resource: 2 for resource in Resource}
    state.players[1].dev_cards[DevCard.VICTORY_POINT] = 1
    state.dev_card_deck = [DevCard.VICTORY_POINT, DevCard.KNIGHT]
    state.current_player, state.phase = 1, Phase.MAIN
    buy = next(a for a in get_legal_actions(state) if a.action_type == ActionType.BUY_DEV_CARD)
    token = mcts_bot._SEARCH_SEAT.set(0)
    try:
        law = _chance_law(state, buy)
        bot = _bot()
        for seed in (0, 1, 2):
            node = mcts_bot._Node(state=state.clone(), player_id=0, action=buy, chance_law=law)
            rng = random.Random(seed)
            wins = sum(bot._chance_step(node, 0, rng)[0].state.winner == 1 for _ in range(3000))
            assert wins / 3000 == pytest.approx(1 / 3, abs=0.03), (seed, wins)
            assert {winner for _outcome, winner in node.outcome_children} == {None, 1}
    finally:
        mcts_bot._SEARCH_SEAT.reset(token)


def _brute_force_purchase_value(world, buy) -> float:
    """Average reward over every equally likely placement of the three unseen cards into
    seat 1's slot and the deck order, keeping placements public VP allows."""
    from itertools import permutations

    from catan_engine.rules import apply_legal_action
    from catan_engine.scoring import visible_vp

    unseen = list(world.dev_card_deck) + [c for c, n in world.players[1].dev_cards.items() for _ in range(n)]
    allowed_vp = world.config.target_vp - visible_vp(world, 1) - 1
    values = []
    for held, top, bottom in permutations(unseen):
        if (held.name == "VICTORY_POINT") > allowed_vp:
            continue
        placed = world.clone()
        placed.players[1].dev_cards = {card: int(card == held) for card in placed.players[1].dev_cards}
        placed.dev_card_deck = [top, bottom]
        successor = apply_legal_action(placed, buy, outcome=DrawOutcome(top), record_history=False)
        values.append(mcts_bot._reward(successor, 0, DEFAULT_WEIGHTS, None))
    return sum(values) / len(values)


@pytest.mark.parametrize("opponent_visible_vp", [0, 2])  # free, then a binding VP bound
def test_purchase_value_is_the_exact_expectation_when_small(opponent_visible_vp) -> None:
    # Review P3: the root purchase value scored one sampled hidden hand per drawn card.
    from catan_engine.dev_cards import DevCard

    starts = (DevCard.KNIGHT, DevCard.MONOPOLY) if opponent_visible_vp else (DevCard.VICTORY_POINT, DevCard.KNIGHT, DevCard.MONOPOLY)
    expected = None
    for start in starts:
        world = _three_card_world(start, opponent_visible_vp=opponent_visible_vp)
        buy = next(a for a in get_legal_actions(world) if a.action_type == ActionType.BUY_DEV_CARD)
        brute = _brute_force_purchase_value(world, buy)
        expected = brute if expected is None else expected
        assert brute == pytest.approx(expected, rel=1e-12)  # independent of the starting world
        for seed in (0, 2, 3):
            outcomes = mcts_bot._draw_successors(world, buy, 0, random.Random(seed))
            value = sum(p * mcts_bot._reward(s, 0, DEFAULT_WEIGHTS, None) for p, s in outcomes)
            assert value == pytest.approx(brute, rel=1e-12)


@pytest.mark.parametrize("mode", [
    "ismcts-v1",
    pytest.param("chance", marks=pytest.mark.xfail(
        strict=True,
        reason="The unchanged chance=1 search reuses the first hidden hand behind a draw.",
    )),
])
def test_hidden_cards_behind_a_draw_child_are_redealt_per_visit(mode) -> None:
    # Fixture for the ISMCTS follow-up: seat 1 at 2 of 4 VP, one old hidden card, unseen
    # {VP, Knight, Monopoly}. After it draws the Knight its old card is the VP or the
    # Monopoly 50/50 (so a following city would win half the time). Reusing the cached
    # Knight child gives the same old card on every visit (0% or 100% by seed).
    from catan_engine.dev_cards import DevCard
    from catan_bots.search.hidden import History, redeal

    state = trade_heavy_state()
    state.config = replace(state.config, target_vp=4)
    nodes = sorted(node for node in state.board.nodes if node not in state.players[0].settlements)
    state.players[1].settlements = set(nodes[-2:])
    state.players[1].resources = {resource: 2 for resource in Resource}
    state.players[1].dev_cards[DevCard.MONOPOLY] = 1
    state.dev_card_deck = [DevCard.VICTORY_POINT, DevCard.KNIGHT]
    state.current_player, state.phase = 1, Phase.MAIN
    buy = next(a for a in get_legal_actions(state) if a.action_type == ActionType.BUY_DEV_CARD)
    token = mcts_bot._SEARCH_SEAT.set(0)
    try:
        node = mcts_bot._Node(state=state.clone(), player_id=0, action=buy, chance_law=_chance_law(state, buy))
        bot, rng = _bot(), random.Random(0)
        history = History()
        holds_vp = []
        for _ in range(2000):
            if mode == "ismcts-v1":
                after, _, _ = history.advance(redeal(state, 0, rng), buy, 0, rng)
            else:
                child, _created = bot._chance_step(node, 0, rng)
                after = child.state
            if after.players[1].new_dev_cards[DevCard.KNIGHT]:
                holds_vp.append(after.players[1].dev_cards[DevCard.VICTORY_POINT] == 1)
        if mode == "ismcts-v1":
            assert len(history.next) == 1  # the draw is private to seat 1
        assert holds_vp
        assert sum(holds_vp) / len(holds_vp) == pytest.approx(0.5, abs=0.05)
    finally:
        mcts_bot._SEARCH_SEAT.reset(token)


def _near_threshold_purchase_world():
    """Seat 0 buys; seat 1 holds 2 old + 1 new hidden cards; the deck holds 14 cards of two
    kinds, so each draw's exact space has 1,680 slot combinations and the joint space 54
    distinct successors (both just under the caps)."""
    from catan_engine.dev_cards import DevCard

    state = trade_heavy_state()
    state.dev_card_deck = [DevCard.KNIGHT] * 10 + [DevCard.VICTORY_POINT] * 4
    state.players[1].dev_cards[DevCard.KNIGHT] = 2
    state.players[1].new_dev_cards[DevCard.MONOPOLY] = 1
    return state


def test_exact_purchase_enumeration_respects_a_deadline() -> None:
    # Review: exact enumeration could run ~600 ms past a 50 ms soft deadline. The space is
    # now capped and the enumeration checks the deadline as it goes.
    import time

    world = _near_threshold_purchase_world()
    buy = next(a for a in get_legal_actions(world) if a.action_type == ActionType.BUY_DEV_CARD)
    started = time.perf_counter()
    exact = mcts_bot._draw_successors(world, buy, 0, random.Random(0))
    assert time.perf_counter() - started < 0.5  # the capped worst case stays cheap
    assert len(exact) > len(mcts_bot._buyer_draw_law(world, 0))  # really the exact path
    token = mcts_bot._SEARCH_DEADLINE.set(time.perf_counter() + 0.05)
    started = time.perf_counter()
    try:
        mcts_bot._draw_successors(world, buy, 0, random.Random(0))
    except mcts_bot._DeadlineReached:
        pass
    finally:
        mcts_bot._SEARCH_DEADLINE.reset(token)
    assert time.perf_counter() - started < 0.05 + 0.1  # generous margin, never ~600 ms late
