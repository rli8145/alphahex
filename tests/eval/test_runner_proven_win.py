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
