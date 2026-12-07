"""Cross-lane (search T2.9): a late action reported as a proven win is not replaced."""

import time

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


def _first_move(proven_win: bool):
    agents = (LateAgent(proven_win), LateAgent(proven_win))
    game = runner.play_game(agents, seed=0, max_actions=1, deadline_s=0.01, record_replay=True)
    assert game.failure is None
    return game, agents[game.decisions[0].seat].choice


def test_late_proven_win_is_kept_and_reported():
    game, choice = _first_move(proven_win=True)
    decision = game.decisions[0]
    assert decision.late_proven_win and not decision.deadline_fallback
    assert decision.latency_s >= 0.01  # the overshoot stays visible in the latency
    assert game.state.action_log[-1] == choice.to_dict()
    assert not game.replay.events[0].telemetry["fallback"]


def test_late_action_without_proof_still_falls_back():
    game, choice = _first_move(proven_win=False)
    decision = game.decisions[0]
    assert decision.deadline_fallback and not decision.late_proven_win
    assert game.state.action_log[-1] != choice.to_dict()
