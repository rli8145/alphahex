"""One- and two-ply heuristic search from the acting seat's observation."""

from __future__ import annotations

import math
import random
import time
from collections import Counter
from collections.abc import Callable, Iterable, Iterator

from catan_bots.base import Bot
from catan_bots.mcts_bot import (
    DEFAULT_WEIGHTS,
    EvaluationWeights,
    _action_tactical_value,
    _candidate_actions,
    _chance_successors,
    _check_deadline,
    _chooser,
    _DeadlineReached,
    _determinized_world,
    _discard_key,
    _evaluate_state,
    _HEURISTIC_OPTIONS,
    _immediate_winning_actions,
    _SEARCH_DEADLINE,
    _SEARCH_SEAT,
    _search_rng,
    _soft_deadline,
    _top_by,
    _viewer_state,
)
from catan_bots.search.heuristic import HeuristicOptions
from catan_engine.actions import Action, ActionType, Phase
from catan_engine.chance import DrawOutcome, draw_distribution
from catan_engine.rules import apply_legal_action, get_legal_actions, iter_discard_actions
from catan_engine.state import GameState

DEFAULT_BRANCH_LIMIT = 4
_OPTIONS = HeuristicOptions(discard=True, roads=True, chance=True)
_Outcomes = list[tuple[float, GameState]]
_DiscardKey = Callable[[Action], float]


class LookaheadBot(Bot):
    """Compare weighted successor values, optionally with one pruned second ply.

    A branch limit enables the second ply and bounds candidate variants at both plies.
    The second ply is whoever acts next: after a root END_TURN that is usually just the
    opponent's forced roll (scored over every outcome), and after any other root action
    it is the searcher's own next action. So it rarely models a real opponent choice,
    and the horizon differs by root action. Under a deadline, candidates are scored with
    END_TURN first, so a decision cut off after one candidate falls back to END_TURN.
    Fixed-work decisions use one determinization and the T3.2 bounded chance previews.
    Under an absolute deadline, keep the best completed one-ply evaluation until at
    least two completed two-ply evaluations can be compared on the same horizon.
    """

    def __init__(self, *, branch_limit: int | None = None, weights: EvaluationWeights = DEFAULT_WEIGHTS) -> None:
        if branch_limit is not None and branch_limit < 1:
            raise ValueError("branch_limit must be positive")
        self.branch_limit = branch_limit
        self.weights = weights
        self.name = "lookahead1" if branch_limit is None else "lookahead2"

    def choose_action(
        self,
        observation: dict,
        legal_actions: list[Action],
        rng: random.Random,
        *,
        deadline: float | None = None,
    ) -> Action:
        if "_state" in observation or "state" in observation:
            raise ValueError("LookaheadBot requires a seat observation from create_observation without _state/state")
        best_action = legal_actions[0]
        start = time.perf_counter()
        if len(legal_actions) == 1 or (deadline is not None and start >= deadline):
            return best_action
        seat = observation["player_id"]
        if seat != best_action.player_id:
            raise ValueError("LookaheadBot requires the acting seat's observation")
        deadline_token = _SEARCH_DEADLINE.set(None if deadline is None else _soft_deadline(start, deadline))
        seat_token = _SEARCH_SEAT.set(seat)
        heuristic_token = _HEURISTIC_OPTIONS.set(_OPTIONS)
        try:
            _check_deadline()
            rng = _search_rng(rng)
            # Discard legality depends only on the public hand and discard count. Reuse
            # the runner's bundles to avoid generating a second potentially large list.
            world = _determinized_world(
                observation, legal_actions, rng, validate_actions=observation["phase"] != Phase.DISCARD.name
            )
            if world is None:
                return best_action
            state, _ = world
            discard_key = _discard_key(state, seat) if state.phase == Phase.DISCARD else None
            if discard_key is not None and self.branch_limit is None:
                # Discard bundles leave the same resource total, board and winner.
                # Only the retained hand's diversity and tactical score vary, so
                # apply one representative bundle and score the rest without cloning.
                if _successors(state, best_action, rng)[0][1].winner is not None:
                    return best_action
                hand = [(resource.name, count) for resource, count in state.players[seat].resources.items() if count]
                best_score = -math.inf
                for action in _checked_discards(legal_actions):
                    discarded = action.payload["resources"]
                    diversity = sum(count > discarded.get(resource, 0) for resource, count in hand)
                    score = self.weights.resource_diversity * diversity - discard_key(action)
                    if score > best_score:
                        best_action, best_score = action, score
                return best_action
            candidates = legal_actions
            if self.branch_limit is not None and len(candidates) > self.branch_limit:
                if discard_key is not None:
                    candidates = _top_by(_checked_discards(candidates), discard_key, self.branch_limit)
                else:
                    wins = _immediate_winning_actions(state, candidates, rng, first_only=True)
                    if wins:
                        return wins[0]
                    candidates = _candidate_actions(state, seat, candidates, self.branch_limit, self.weights, None, rng)
            if state.phase == Phase.MAIN:
                candidates = sorted(candidates, key=lambda action: action.action_type != ActionType.END_TURN)

            first_ply: list[tuple[float, Action, _Outcomes]] = []
            best_score = -math.inf
            for action in candidates:
                outcomes = _successors(state, action, rng)
                if all(successor.winner == seat for _, successor in outcomes):
                    return action
                score = self._expected_score(state, action, outcomes, seat, discard_key)
                if score > best_score:
                    best_action, best_score = action, score
                if self.branch_limit is not None:
                    first_ply.append((score, action, outcomes))

            best_deep_score = -math.inf
            for index, (_, action, outcomes) in enumerate(sorted(first_ply, key=lambda entry: -entry[0])):
                score = 0.0
                for probability, successor in outcomes:
                    _check_deadline()
                    bonus = _tactical_value(state, action, successor, discard_key)
                    score += probability * self._reply_value(successor, seat, bonus, rng)
                if score > best_deep_score:
                    best_deep_score = score
                    if index > 0:
                        best_action = action
            return best_action
        except _DeadlineReached:
            return best_action
        finally:
            _HEURISTIC_OPTIONS.reset(heuristic_token)
            _SEARCH_SEAT.reset(seat_token)
            _SEARCH_DEADLINE.reset(deadline_token)

    def _value(self, state: GameState, seat: int, bonus: float) -> float:
        if state.winner is not None:
            return 1.0 if state.winner == seat else -1.0
        score = _evaluate_state(_viewer_state(state, seat), seat, self.weights) + bonus
        return (2 / math.pi) * math.atan(score / 50.0)

    def _expected_score(
        self,
        state: GameState,
        action: Action,
        outcomes: _Outcomes,
        seat: int,
        discard_key: _DiscardKey | None,
        *,
        prior_bonus: float = 0.0,
    ) -> float:
        sign = 1 if action.player_id == seat else -1
        score = 0.0
        for probability, successor in outcomes:
            _check_deadline()
            bonus = _tactical_value(state, action, successor, discard_key)
            score += probability * self._value(successor, seat, prior_bonus + sign * bonus)
        return score

    def _reply_value(self, state: GameState, seat: int, bonus: float, rng: random.Random) -> float:
        if state.winner is not None:
            return self._value(state, seat, bonus)
        limit = self.branch_limit
        assert limit is not None
        discard_key = None
        if state.phase == Phase.DISCARD:
            # Stream the bundles through the retained-hand scorer, as in MCTS rollouts.
            discard_key = _discard_key(state, state.current_player)
            candidates = _top_by(_checked_discards(iter_discard_actions(state)), discard_key, limit)
        else:
            candidates = get_legal_actions(state)
            if len(candidates) > limit:
                candidates = _candidate_actions(state, _chooser(state, candidates), candidates, limit, self.weights, None, rng)

        chooser = _chooser(state, candidates)
        best_score = -math.inf
        best_action, best_outcomes = candidates[0], []
        for action in candidates:
            outcomes = _successors(state, action, rng)
            # Own consecutive actions account for the first action's tactical value.
            # Opponents rank using only their projected position and their own draw law.
            score = self._expected_score(
                state, action, outcomes, chooser, discard_key, prior_bonus=bonus if chooser == seat else 0.0
            )
            if score > best_score:
                best_score, best_action, best_outcomes = score, action, outcomes

        if chooser == seat:
            return best_score
        if best_action.action_type == ActionType.BUY_DEV_CARD:
            # For reply selection, the opponent's unseen pool includes the root's hand.
            # Once selected, apply the purchase in the original hypothetical world,
            # where both hands are fixed and the remaining deck order is unknown.
            best_outcomes = []
            for card, probability in draw_distribution(Counter(state.dev_card_deck)).items():
                _check_deadline()
                successor = apply_legal_action(state, best_action, outcome=DrawOutcome(card), record_history=False)
                best_outcomes.append((float(probability), successor))
        return self._expected_score(state, best_action, best_outcomes, seat, discard_key, prior_bonus=bonus)


def _checked_discards(actions: Iterable[Action]) -> Iterator[Action]:
    for action in actions:
        _check_deadline()
        yield action


def _successors(state: GameState, action: Action, rng: random.Random) -> _Outcomes:
    _check_deadline()
    outcomes = _chance_successors(state, action, rng)
    if outcomes is not None:
        return outcomes
    return [(1.0, apply_legal_action(state, action, record_history=False))]


def _tactical_value(state: GameState, action: Action, successor: GameState, discard_key: _DiscardKey | None) -> float:
    if discard_key is not None:
        return -discard_key(action)
    return _action_tactical_value(state, successor, action.player_id, action)
