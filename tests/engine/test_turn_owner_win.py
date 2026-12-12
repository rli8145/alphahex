"""Turn-owner terminal checks (T0.9, PLAN.md R9).

Win checks use the player whose turn it is, not the chooser. During DISCARD the
chooser is the discarder while the turn belongs to the roller.
"""

from __future__ import annotations

from catan_engine.actions import Action, ActionType, Phase
from catan_engine.chance import ChanceKind, DrawOutcome, RollOutcome, ScriptedChance, SeededChance
from catan_engine.dev_cards import DevCard
from catan_engine.resources import Resource, normalize_resources
from catan_engine.rules import apply_action, get_legal_actions
from catan_engine.scoring import total_vp
from catan_engine.state import GameConfig, GameState, initialize_game

TARGET = 5


def _main_state(target_vp: int = TARGET) -> GameState:
    state = initialize_game(GameConfig(starting_player=0, target_vp=target_vp), seed=0)
    state.phase = Phase.MAIN
    state.current_player = 0
    state.turn_number = 10
    return state


def _discard_state() -> GameState:
    """Player 0 rolled a 7. Player 1 must discard and already has TARGET total VP."""
    state = _main_state()
    state.phase = Phase.ROLL
    state.players[0].settlements = {0}
    state.players[1].settlements = {10, 20}
    state.players[1].dev_cards[DevCard.VICTORY_POINT] = TARGET - 2
    state.players[1].resources = normalize_resources({Resource.LUMBER: 10})
    chance = ScriptedChance({(ChanceKind.ROLL, 0): RollOutcome(7)})
    state = apply_action(state, Action(ActionType.ROLL_DICE, 0), chance=chance)
    assert state.phase == Phase.DISCARD
    assert state.current_player == 1
    assert state.pending_robber_player == 0
    assert total_vp(state, 1) >= TARGET
    assert state.winner is None
    return state


def test_turn_owner_is_roller_during_discard():
    state = _discard_state()
    assert state.turn_owner() == 0
    assert state.current_player == 1


def test_turn_owner_matches_current_player_outside_discard():
    state = _main_state()
    assert state.turn_owner() == 0
    state.current_player = 1
    assert state.turn_owner() == 1
    fresh = initialize_game(GameConfig(starting_player=1), seed=0)
    assert fresh.phase == Phase.SETUP_SETTLEMENT
    assert fresh.turn_owner() == 1


def test_non_turn_owner_discard_does_not_win():
    state = _discard_state()
    discard = next(a for a in get_legal_actions(state) if a.action_type == ActionType.DISCARD and a.player_id == 1)
    after = apply_action(state, discard)
    # Before T0.9 the discarder (player 1) was checked and won here.
    assert after.winner is None
    assert after.phase == Phase.MOVE_ROBBER
    assert after.current_player == 0


def test_out_of_turn_target_wins_when_own_turn_begins():
    """The discarder who sits at the target wins as soon as the turn passes to them."""
    state = _discard_state()
    discard = next(a for a in get_legal_actions(state) if a.action_type == ActionType.DISCARD)
    state = apply_action(state, discard)
    move = next(a for a in get_legal_actions(state) if a.action_type == ActionType.MOVE_ROBBER)
    state = apply_action(state, move)
    if state.phase == Phase.STEAL:
        state = apply_action(state, get_legal_actions(state)[0], chance=SeededChance(state.rng_seed))
    assert state.winner is None
    state = apply_action(state, Action(ActionType.END_TURN, 0))
    assert state.winner == 1
    assert state.phase == Phase.GAME_OVER
    assert state.turn_owner() == 1
    assert get_legal_actions(state) == []


def test_end_turn_outgoing_player_win_takes_precedence():
    """If the outgoing turn owner is at the target, they win before the handoff check."""
    state = _main_state()
    state.players[0].settlements = {0, 10}
    state.players[0].dev_cards[DevCard.VICTORY_POINT] = TARGET - 2
    state.players[1].settlements = {20, 30}
    state.players[1].dev_cards[DevCard.VICTORY_POINT] = TARGET - 2
    # Unreachable in play (the earlier action would have won); isolates END_TURN ordering.
    after = apply_action(state, Action(ActionType.END_TURN, 0))
    assert after.winner == 0


def test_end_turn_without_target_continues():
    state = _main_state()
    after = apply_action(state, Action(ActionType.END_TURN, 0))
    assert after.winner is None
    assert after.phase == Phase.ROLL
    assert after.current_player == 1


def _hand_built_discard_state(pending: set[int]) -> GameState:
    """A DISCARD state built by hand where the roller (player 0) already sits at TARGET.

    Unreachable through normal play (the roll itself would have won), but it isolates
    which player the discard transition checks.
    """
    state = _main_state()
    state.players[0].settlements = {0, 10}
    state.players[0].dev_cards[DevCard.VICTORY_POINT] = TARGET - 2
    for pid in pending:
        state.players[pid].resources = normalize_resources({Resource.LUMBER: 10})
    state.phase = Phase.DISCARD
    state.dice_roll = 7
    state.pending_discards = set(pending)
    state.pending_robber_player = 0
    state.current_player = min(pending)
    return state


def test_same_seat_discard_checks_turn_owner():
    """The roller discarding is both chooser and turn owner, so the win is checked."""
    state = _hand_built_discard_state({0})
    discard = next(a for a in get_legal_actions(state) if a.action_type == ActionType.DISCARD)
    after = apply_action(state, discard)
    assert after.winner == 0
    assert after.phase == Phase.GAME_OVER


def test_other_seat_discard_checks_turn_owner_not_discarder():
    state = _hand_built_discard_state({1})
    assert state.current_player == 1
    discard = next(a for a in get_legal_actions(state) if a.action_type == ActionType.DISCARD)
    after = apply_action(state, discard)
    # Before T0.9 the discarder (player 1, below target) was checked and nobody won.
    assert after.winner == 0


def test_two_pending_discards_terminal_state_reports_winner_as_turn_owner():
    """The roller's discard moves current_player to the other discarder before the win lands."""
    state = _hand_built_discard_state({0, 1})
    assert state.current_player == 0
    discard = next(a for a in get_legal_actions(state) if a.action_type == ActionType.DISCARD and a.player_id == 0)
    after = apply_action(state, discard)
    assert after.phase == Phase.GAME_OVER
    assert after.winner == 0
    assert after.current_player == 1  # chooser pointer left on the next discarder
    assert after.turn_owner() == 0
    assert get_legal_actions(after) == []


def test_own_turn_vp_card_purchase_wins_immediately():
    state = _main_state()
    state.players[0].settlements = {0, 10}
    state.players[0].cities = {20}
    assert total_vp(state, 0) == TARGET - 1
    state.dev_card_deck = [DevCard.VICTORY_POINT] + state.dev_card_deck
    state.players[0].resources = normalize_resources({Resource.WOOL: 1, Resource.GRAIN: 1, Resource.ORE: 1})
    chance = ScriptedChance({(ChanceKind.DRAW, 0): DrawOutcome(DevCard.VICTORY_POINT)})
    after = apply_action(state, Action(ActionType.BUY_DEV_CARD, 0), chance=chance)
    assert after.players[0].new_dev_cards[DevCard.VICTORY_POINT] == 1
    assert after.winner == 0
    assert after.phase == Phase.GAME_OVER
    assert get_legal_actions(after) == []


def test_own_turn_non_vp_purchase_does_not_win():
    state = _main_state()
    state.players[0].settlements = {0, 10}
    state.players[0].cities = {20}
    state.dev_card_deck = [DevCard.KNIGHT] + state.dev_card_deck
    state.players[0].resources = normalize_resources({Resource.WOOL: 1, Resource.GRAIN: 1, Resource.ORE: 1})
    chance = ScriptedChance({(ChanceKind.DRAW, 0): DrawOutcome(DevCard.KNIGHT)})
    after = apply_action(state, Action(ActionType.BUY_DEV_CARD, 0), chance=chance)
    assert after.winner is None
    assert after.phase == Phase.MAIN


def test_turn_owner_is_not_persisted_and_old_states_load():
    """turn_owner is derived, so serialized states are unchanged and round-trip."""
    state = _discard_state()
    data = state.to_dict()
    assert "turn_owner" not in data
    restored = GameState.from_dict(data)
    assert restored.turn_owner() == 0
    assert restored.current_player == 1
