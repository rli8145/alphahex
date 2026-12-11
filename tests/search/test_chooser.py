"""T3.1: candidates, priors and selection follow the actual chooser at every tree node."""

from __future__ import annotations

import random

import pytest
from search_fixtures import CONTESTED_NODE, contested_spot_state

from catan_bots.mcts_bot import (
    DEFAULT_WEIGHTS,
    MCTSBot,
    _candidates_with_priors,
    _chooser,
    _Node,
    _setup_settlement_score,
)
from catan_engine.actions import Action, ActionType, Phase
from catan_engine.chance import RollOutcome
from catan_engine.resources import Resource
from catan_engine.observation import create_observation
from catan_engine.rules import apply_action, get_legal_actions
from catan_engine.state import GameConfig, initialize_game


def _bot(**kwargs) -> MCTSBot:
    return MCTSBot(use_value_network=False, weights=DEFAULT_WEIGHTS, **kwargs)


def _walk(node: _Node):
    yield node
    for child in node.children:
        yield from _walk(child)


def _give(state, player_id: int, **amounts: int) -> None:
    for name, amount in amounts.items():
        state.players[player_id].resources[Resource[name.upper()]] = amount


def _settle(action: Action, node_id: int) -> bool:
    return action.action_type == ActionType.BUILD_SETTLEMENT and action.payload["node_id"] == node_id


# --- Chooser derivation --------------------------------------------------------------------


def test_chooser_follows_snake_setup() -> None:
    state = initialize_game(GameConfig(starting_player=0), seed=0)
    choosers = []
    while state.phase in {Phase.SETUP_SETTLEMENT, Phase.SETUP_ROAD}:
        legal = get_legal_actions(state)
        choosers.append(_chooser(state, legal))
        state = apply_action(state, legal[0], random.Random(0))
    assert choosers == [0, 0, 1, 1, 1, 1, 0, 0]


def test_chooser_is_the_out_of_turn_discarder() -> None:
    state = contested_spot_state(to_move=1)
    state.phase = Phase.ROLL
    _give(state, 0, lumber=3, brick=3, wool=2, grain=2, ore=2)
    state = apply_action(state, Action(ActionType.ROLL_DICE, 1), outcome=RollOutcome(7))
    assert state.phase == Phase.DISCARD
    legal = get_legal_actions(state)
    assert state.turn_owner() == 1
    assert _chooser(state, legal) == 0


def test_chooser_for_robber_and_steal_is_the_roller() -> None:
    state = contested_spot_state(to_move=1)
    state.phase = Phase.ROLL
    state = apply_action(state, Action(ActionType.ROLL_DICE, 1), outcome=RollOutcome(7))
    assert state.phase == Phase.MOVE_ROBBER
    assert _chooser(state, get_legal_actions(state)) == 1


# --- Opponent block --------------------------------------------------------------------------


def _opponent_can_block():
    state = contested_spot_state(to_move=1)
    _give(state, 1, lumber=1, brick=1, wool=1, grain=1)
    return state


@pytest.mark.parametrize("branch_limit", [2, 6])
def test_opponent_node_ranks_the_block_first(branch_limit: int) -> None:
    # Expansion inside the root player's (0) search: the opponent chooses here, so its
    # best move (taking node 21, player 0's only spot) must lead the candidates.
    state = _opponent_can_block()
    legal = get_legal_actions(state)
    candidates = _candidates_with_priors(state, 0, legal, branch_limit, DEFAULT_WEIGHTS, None, random.Random(0))
    assert _settle(candidates[0][0], CONTESTED_NODE)


def test_search_tree_has_the_opponent_take_the_contested_spot() -> None:
    state = contested_spot_state(to_move=0)
    _give(state, 0, lumber=1, brick=1)  # player 0 can only build a road or end the turn
    _give(state, 1, lumber=1, brick=1, wool=1, grain=1)
    legal = get_legal_actions(state)
    opponent_nodes = compared = 0
    for seed in range(3):
        bot = _bot(iterations=80)
        bot.choose_action(create_observation(state, 0), legal, random.Random(seed))
        for node in _walk(bot.last_search_root):
            node_state = node.state
            if node_state.phase != Phase.MAIN or node.chooser != 1 or not node.children:
                continue
            if not any(_settle(a, CONTESTED_NODE) for a in get_legal_actions(node_state)):
                continue
            opponent_nodes += 1
            # The opponent ranks the block first, so it is the first reply expanded...
            assert _settle(node.children[0].action, CONTESTED_NODE), node.children[0].action
            # ...the search spends most of the node's visits on it (merit-ordered widening,
            # T3.3), and sees it as better for the opponent (lower root-relative Q) than
            # every other reply it tried.
            block = node.children[0]
            assert block.visits == max(child.visits for child in node.children)
            others = [child.q() for child in node.children[1:]]
            if not others:  # widening admitted only the block at lightly visited nodes
                continue
            compared += 1
            assert block.q() < min(others), (block.q(), others)
    assert opponent_nodes > 0 and compared > 0


# --- Selection convention: Q for the root's choices, 1 - Q for the opponent's ----------------


def _parent_with_children(chooser: int, values: list[float]) -> _Node:
    state = initialize_game(GameConfig(starting_player=0), seed=0)
    parent = _Node(state=state, player_id=0, chooser=chooser, visits=len(values) * 10)
    for index, value in enumerate(values):
        child = _Node(
            state=state,
            player_id=0,
            action=Action(ActionType.END_TURN, chooser, {"i": index}),
            prior=1.0 / len(values),
            parent=parent,
            visits=10,
            value=10 * value,
        )
        parent.children.append(child)
    return parent


def test_root_chooser_maximizes_root_value() -> None:
    parent = _parent_with_children(chooser=0, values=[0.2, 0.8])
    assert parent.select_child(1.35, random.Random(0)).action.payload["i"] == 1


def test_opponent_chooser_minimizes_root_value() -> None:
    parent = _parent_with_children(chooser=1, values=[0.2, 0.8])
    assert parent.select_child(1.35, random.Random(0)).action.payload["i"] == 0


# --- Consecutive same-seat decisions ----------------------------------------------------------


def test_consecutive_main_builds_keep_the_root_as_chooser() -> None:
    # Player 0 can settle node 21 and still build a road afterwards (or the reverse): the
    # node after its own build is player 0's decision again (not the opponent's), so it
    # maximizes root value.
    state = contested_spot_state(to_move=0)
    _give(state, 0, lumber=2, brick=2, wool=1, grain=1)
    _give(state, 1, lumber=1, brick=1, wool=1, grain=1)
    legal = get_legal_actions(state)
    bot = _bot(iterations=30)
    bot.choose_action(create_observation(state, 0), legal, random.Random(0))
    root = bot.last_search_root
    builds = {ActionType.BUILD_ROAD, ActionType.BUILD_SETTLEMENT}
    after_build = [child for child in root.children if child.action.action_type in builds and child.children]
    assert after_build, "search should expand a follow-up to its own build"
    for node in after_build:
        assert node.chooser == 0
        assert node.state.current_player == 0
        assert any(grandchild.action.action_type in builds for grandchild in node.children)


def test_snake_setup_candidates_are_ranked_for_each_chooser() -> None:
    # Root is player 1 at its first setup settlement: the tree continues with player 1's
    # road, player 1's second settlement and road, then player 0. Every settlement node's
    # candidates must be the top ones by *its chooser's* setup score.
    state = initialize_game(GameConfig(starting_player=0), seed=0)
    for _ in range(2):  # player 0's first settlement + road
        legal = get_legal_actions(state)
        state = apply_action(state, legal[0], random.Random(0))
    assert state.phase == Phase.SETUP_SETTLEMENT and state.current_player == 1
    bot = _bot(iterations=24)
    bot.choose_action(create_observation(state, 1), get_legal_actions(state), random.Random(0))
    checked = {0: 0, 1: 0}
    for node in _walk(bot.last_search_root):
        if node.parent is None or node.state.phase != Phase.SETUP_SETTLEMENT or node.chooser is None:
            continue
        legal = get_legal_actions(node.state)
        assert node.chooser == node.state.current_player
        offered = [a for a, _prior in node.untried_actions] + [child.action for child in node.children]
        scores = sorted((_setup_settlement_score(node.state, node.chooser, int(a.payload["node_id"])) for a in legal), reverse=True)
        cutoff = scores[len(offered) - 1]
        for action in offered:
            assert _setup_settlement_score(node.state, node.chooser, int(action.payload["node_id"])) >= cutoff - 1e-9
        checked[node.chooser] += 1
    assert checked[1] > 0, "tree should reach player 1's consecutive second settlement"


def test_out_of_turn_discard_node_keeps_the_discarders_choice() -> None:
    from catan_bots.mcts_bot import _least_valuable_discard

    # Player 1 rolls a 7 while player 0 holds 15 cards: player 0 discards out of turn.
    state = contested_spot_state(to_move=1)
    state.phase = Phase.ROLL
    _give(state, 0, lumber=3, brick=3, wool=3, grain=3, ore=3)
    state = apply_action(state, Action(ActionType.ROLL_DICE, 1), outcome=RollOutcome(7))
    assert state.phase == Phase.DISCARD and state.turn_owner() == 1
    legal = get_legal_actions(state)
    assert len(legal) > 100 and all(a.player_id == 0 for a in legal)
    choice = _least_valuable_discard(legal)
    assert choice not in legal[:6], "engine order alone would drop the discarder's choice"
    # Expansion inside player 1's search (root = 1): the discard node ranks for player 0.
    candidates = _candidates_with_priors(state, 1, legal, 6, DEFAULT_WEIGHTS, None, random.Random(0))
    assert candidates[0][0] == choice
    assert len(candidates) == 6 and all(a.player_id == 0 for a, _prior in candidates)
    priors = [prior for _action, prior in candidates]
    assert priors[0] == max(priors) and priors[0] > priors[-1]


def test_opponent_widening_ignores_its_hidden_vp_cards() -> None:
    # Review case: a hidden VP card widened the opponent's node from 6 to 11 candidates.
    # The searcher may only use the opponent's visible VP; its own true VP is fine.
    from dataclasses import replace

    from search_fixtures import set_dev_cards

    from catan_engine.dev_cards import DevCard

    def opponent_turn(hidden_vp: int):
        state = contested_spot_state(to_move=1)
        state.config = replace(state.config, target_vp=6)  # pressure line: 3 VP
        _give(state, 1, lumber=4, wool=4, ore=4)  # trades only: no settlement or city
        set_dev_cards(state, 1, DevCard.VICTORY_POINT, hidden_vp)
        return state

    bot = _bot()
    plain, hidden = opponent_turn(0), opponent_turn(1)
    assert len(get_legal_actions(hidden)) > 11
    as_opponent = [len(bot._expansion_candidates(st, 0, random.Random(0))[0]) for st in (plain, hidden)]
    assert as_opponent[0] == as_opponent[1] == 6
    # When player 1 is the searching seat, its own hidden VP does count.
    assert len(bot._expansion_candidates(hidden, 1, random.Random(0))[0]) > 6
