"""Cross-lane (search T2.9): a late action reported as a proven win is not replaced."""

import time

from catan_engine.state import GameConfig
from catan_eval import runner


class LateAgent:
    """Answers after the deadline with the last legal action."""

    def __init__(self, proven_win: bool):
        self.proven_win = proven_win

    def choose_action(self, observation, legal, rng, *, deadline=None):
        while deadline is not None and time.perf_counter() < deadline:
            pass
        self.choice = legal[-1]
        return legal[-1]

    def last_decision_info(self):
        return {"proven_win": self.proven_win}


def _first_move(proven_win: bool, target_vp: int = 15):
    # With a 1-VP target the first setup settlement really wins; with 15 it doesn't.
    agents = (LateAgent(proven_win), LateAgent(proven_win))
    game = runner.play_game(
        agents, seed=0, config=GameConfig(target_vp=target_vp), max_actions=1, deadline_s=0.01, record_replay=True
    )
    assert game.failure is None
    return game, agents[game.decisions[0].seat].choice


def test_late_proven_win_is_kept_and_reported():
    game, choice = _first_move(proven_win=True, target_vp=1)
    decision = game.decisions[0]
    assert decision.late_proven_win and not decision.deadline_fallback
    assert decision.latency_s >= 0.01  # the overshoot stays visible in the latency
    assert game.state.action_log[-1] == choice.to_dict()
    assert game.winner == game.decisions[0].seat
    assert not game.replay.events[0].telemetry["fallback"]


def test_false_proven_win_claim_is_rejected():
    # The agent claims a win for a setup move that doesn't win: treat it as a late action.
    game, choice = _first_move(proven_win=True, target_vp=15)
    decision = game.decisions[0]
    assert decision.deadline_fallback and not decision.late_proven_win
    assert game.state.action_log[-1] != choice.to_dict()


def test_late_action_without_proof_still_falls_back():
    game, choice = _first_move(proven_win=False)
    decision = game.decisions[0]
    assert decision.deadline_fallback and not decision.late_proven_win
    assert game.state.action_log[-1] != choice.to_dict()


# --- The claim is verified with the real chance source (review) ------------------------------

from catan_engine.actions import ActionType, Phase  # noqa: E402
from catan_engine.chance import SeededChance  # noqa: E402
from catan_engine.dev_cards import DevCard  # noqa: E402
from catan_engine.resources import Resource  # noqa: E402
from catan_engine.rules import get_legal_actions  # noqa: E402
from catan_engine.scoring import update_awards  # noqa: E402
from catan_engine.state import initialize_game  # noqa: E402


class _Claims:
    def last_decision_info(self):
        return {"proven_win": True}


def _take(state, player_id, card, count=1):
    for _ in range(count):
        state.dev_card_deck.remove(card)
        state.players[player_id].dev_cards[card] += 1


def _main_state(target_vp):
    state = initialize_game(GameConfig(starting_player=0, target_vp=target_vp, friendly_robber=False), seed=0)
    nodes = sorted(state.board.nodes)
    state.players[0].settlements = {nodes[0]}
    state.players[1].settlements = {nodes[-1]}
    for player in state.players:
        player.settlements_remaining -= 1
        player.resources = {resource: 0 for resource in Resource}
    state.current_player, state.phase, state.setup_step, state.turn_number = 0, Phase.MAIN, 99, 10
    update_awards(state)
    return state


def test_lucky_purchase_counts_only_if_the_real_draw_wins():
    # 1 settlement + 2 hidden VP = 3 of 4: buying wins only on a VP draw. The top card is a
    # VP card (what a throwaway-RNG clone used to draw); the real chance usually isn't.
    state = _main_state(target_vp=4)
    _take(state, 0, DevCard.VICTORY_POINT, 2)
    for resource in (Resource.WOOL, Resource.GRAIN, Resource.ORE):
        state.players[0].resources[resource] = 1
    state.dev_card_deck.remove(DevCard.VICTORY_POINT)
    state.dev_card_deck.insert(0, DevCard.VICTORY_POINT)
    buy = next(a for a in get_legal_actions(state) if a.action_type == ActionType.BUY_DEV_CARD)
    verdicts = set()
    for seed in range(12):
        chance = SeededChance(seed)
        pool = {card: state.dev_card_deck.count(card) for card in DevCard}
        real_draw_wins = chance.draw(state.chance_counters.draw, pool).card == DevCard.VICTORY_POINT
        assert runner._is_verified_proven_win(_Claims(), state, buy, 0, chance) == real_draw_wins
        verdicts.add(real_draw_wins)
    assert False in verdicts, "some seeds must draw a non-VP card (the reported repro)"


def test_winning_knight_with_an_incidental_steal_counts_on_every_draw():
    # 1 settlement + 1 hidden VP + Largest Army (third knight) = 4 of 4, whatever is stolen.
    state = _main_state(target_vp=4)
    _take(state, 0, DevCard.VICTORY_POINT)
    _take(state, 0, DevCard.KNIGHT, 3)
    state.players[0].dev_cards[DevCard.KNIGHT] -= 2  # two were played already
    state.players[0].played_knights = 2
    state.players[1].resources.update({Resource.ORE: 2, Resource.GRAIN: 1, Resource.WOOL: 1})
    knights = [a for a in get_legal_actions(state) if a.action_type == ActionType.PLAY_KNIGHT and a.payload.get("target_player") == 1]
    assert knights, "fixture needs a knight that steals"
    for seed in range(12):
        assert runner._is_verified_proven_win(_Claims(), state, knights[0], 0, SeededChance(seed))
