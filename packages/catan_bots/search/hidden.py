"""Experimental single-observer search for the trusted tempered-blend agent.

Each edge is a decision, followed by an observation, never a cached simulator
transition. The root player's decisions use PUCT. Opponents are stochastic
policy nodes, with no access to root-relative Q or to the root's private hand.
"""

from __future__ import annotations

import math
import random
from collections import Counter
from dataclasses import dataclass, field
from time import perf_counter

from catan_bots import mcts_bot as m
from catan_engine.actions import Action, ActionType, Phase, action_key
from catan_engine.dev_cards import DevCard, normalize_dev_cards
from catan_engine.observation import _sample_bounded_vp, create_observation
from catan_engine.state import GameState

OPTIONS = ("ensemble-v1", "ismcts-v1")
ENSEMBLE_SIZE = 8


def variant(base: m.MCTSBot, option: str, *, worlds: random.Random | None = None) -> HiddenBot:
    """Make a separate inference agent. Only offline probes inject a world stream."""
    if option not in OPTIONS:
        raise ValueError("unknown hidden search version")
    if (base.heuristic_options != m.DEFAULT_HEURISTIC_OPTIONS or base.root_temperature or base.first_visit_main
            or base.root_dirichlet_epsilon or base.value_network is not None):
        raise ValueError("hidden search requires the standard inference configuration")
    return HiddenBot(option, worlds, iterations=base.iterations, rollout_depth=base.rollout_depth,
                     branch_limit=base.branch_limit, exploration=base.exploration, weights=base.weights,
                     root_policy=base.root_policy, leaf_value=base.leaf_value, leaf_weight=base.leaf_weight,
                     use_value_network=False, deadline_margin=base.deadline_margin,
                     time_budget_s=base.time_budget_s)


def redeal(state: GameState, viewer: int, rng: random.Random) -> GameState:
    """Same law as observation.determinize without serializing the board.

    The input is already a validated simulation. Canonical pool order makes
    even a fixed-seed sample invariant to the original hidden assignment.
    Public plays and the viewer's cards are outside this pool.
    """
    sample = state.clone_for_search()
    holder = 1 - viewer
    player = sample.players[holder]
    old = sum(player.dev_cards.values())
    slots = old + sum(player.new_dev_cards.values())
    counts = m._buyer_unseen_pool(state, viewer)
    pool = [card for card in DevCard for _ in range(counts.get(card, 0))]
    lo, hi = m._hidden_vp_bounds(state, holder, slots)
    cards = _sample_bounded_vp(pool, slots, lo, hi, rng)
    player.dev_cards = normalize_dev_cards(dict(Counter(cards[:old])))
    player.new_dev_cards = normalize_dev_cards(dict(Counter(cards[old:slots])))
    sample.dev_card_deck = cards[slots:]
    return sample


def event(action: Action, after: GameState, viewer: int) -> tuple:
    """Sufficient increment to the root observation given the preceding history.

    Trades, discards and plays are public. In a two-seat game the viewer's
    hand identifies a steal. An opposing purchase reveals only a possible
    win. The owner can distinguish draws, including within the same turn.
    """
    outcome = None
    if action.type == ActionType.ROLL_DICE:
        outcome = after.dice_roll
    elif action.type in (ActionType.STEAL_RESOURCE, ActionType.PLAY_KNIGHT):
        outcome = tuple(after.players[viewer].resources.values())
    elif action.type == ActionType.BUY_DEV_CARD and action.player_id == viewer:
        outcome = tuple(after.players[viewer].new_dev_cards[c] for c in DevCard)
    return action_key(action), outcome, after.winner


@dataclass
class History:
    # Nodes reuse champion PUCT and telemetry. Their state snapshots are
    # never read for selection or transition, even on an exact history hit.
    bandit: m._Node | None = None
    next: dict[tuple, History] = field(default_factory=dict)

    def advance(self, state, action, viewer, rng):
        # The shuffled deck belongs to this traversal. Dice and steals use
        # fresh engine chance on every visit. Never re-deal mid-trajectory.
        after = m._apply(state, action, rng)
        key = event(action, after, viewer)
        child = self.next.get(key)
        fresh = child is None
        if fresh:
            self.next[key] = child = History()
        return after, child, fresh


def policy(bot, obs, candidates):
    if bot.root_policy is None or len(candidates) <= 1:
        return candidates
    actions = [a for a, _ in candidates]
    weights = bot.root_policy(obs, actions)
    total = sum(weights)
    if not math.isfinite(total) or total <= 0 or any(w < 0 for w in weights):
        raise ValueError("invalid policy weights")
    return [(a, w / total) for a, w in zip(actions, weights, strict=True)]


def opponent_move(bot, state, rng):
    """Predict a response from that seat's information, independent of tree Q."""
    actor = state.current_player
    if state.phase == Phase.DISCARD:
        return m._least_valuable_discard(m.iter_discard_actions(state), state, actor)
    view = redeal(state, actor, rng)
    legal = m.get_legal_actions(view)
    if len(legal) == 1:
        return legal[0]
    wins = m._immediate_winning_actions(view, legal, rng, first_only=True)
    if wins:
        return wins[0]
    candidates, _ = bot._expansion_candidates(view, actor, rng)
    return m._weighted_action_choice(policy(bot, create_observation(view, actor), candidates), rng)


def select(bandit, bot, rng):
    if bandit.untried_actions:
        action, prior = bandit.untried_actions.pop(0)
        edge = m._Node(bandit.state, bandit.player_id, action=action, prior=prior, parent=bandit)
        bandit.children.append(edge)
        return edge
    return bandit.select_child(bot.exploration, rng, fpu=False)


def fresh_root(template):
    """Share the shortlist and static prior, never the accumulated statistics."""
    root = m._Node(template.state, template.player_id, chooser=template.player_id,
                   untried_actions=template.untried_actions.copy())
    for child in template.children:
        root.children.append(m._Node(root.state, root.player_id, action=child.action, prior=child.prior,
                                     initial_value=child.initial_value, parent=root))
    return root


def pool_visits(roots):
    return pool_roots(roots[0].state, roots[0].player_id, roots)


def pool_roots(state, seat, roots, *, edge_key=lambda edge: action_key(edge.action)):
    # The ensemble chooses by visits. Retain one common preview for MAIN Q.
    aggregate = m._Node(state, seat, chooser=seat)
    by_action = {}
    for root in roots:
        aggregate.visits += root.visits
        aggregate.value += root.value
        for edge in root.children:
            key = edge_key(edge)
            if key not in by_action:
                child = m._Node(aggregate.state, aggregate.player_id, action=edge.action,
                                prior=edge.prior, initial_value=edge.initial_value, parent=aggregate)
                aggregate.children.append(child)
                by_action[key] = child
            child = by_action[key]
            child.visits += edge.visits
            child.value += edge.value
    return aggregate


class HiddenBot(m.MCTSBot):
    def __init__(self, option, worlds, **kwargs):
        super().__init__(**kwargs)
        self.option = option
        self._worlds = worlds
        self.parallel = None

    def close(self):
        if self.parallel is not None:
            self.parallel.close()

    def _decide(self, decision, observation, legal_actions, rng, deadline_mode):
        if len(legal_actions) == 1 or observation.get("phase") in {"DISCARD", "ROLL", "STEAL"}:
            return super()._decide(decision, observation, legal_actions, rng, deadline_mode)
        obs = m._seat_observation(observation)
        if obs is None:
            raise ValueError("hidden search requires a seat observation")
        decision.phase = obs["phase"]
        seat = obs["player_id"]
        search = m._search_rng(rng)
        world_stream = m._search_rng(search)
        worlds = self._worlds or world_stream
        # Initialize the common shortlist and static values independently
        # of the world stream used in the actual traversals.
        initial = m._determinized_world(obs, legal_actions, m._search_rng(world_stream))
        if initial is None:
            decision.determinize_fallback = True
            decision.record_policy({m.action_policy_label(decision.fallback): 1.})
            return decision.fallback
        state, legal = initial
        decision.world_actions = True
        wins = m._immediate_winning_actions(state, legal, search, first_only=True)
        if wins:
            decision.proven_win = True
            decision.record_policy({m.action_policy_label(wins[0]): 1.})
            return wins[0]
        budget = m._effective_budget(state, seat, legal, iterations=self.iterations,
                                     rollout_depth=self.rollout_depth, branch_limit=self.branch_limit)

        def shortlist():
            candidates = m._candidates_with_priors(state, seat, legal, budget.branch_limit,
                                                   self.weights, None, search)
            return policy(self, obs, candidates)

        if self.parallel is not None and self.parallel.workers > 1:
            return self.parallel.search(decision, state, seat, legal, search, shortlist)
        candidates = shortlist()
        decision.root_candidates = candidates
        decision.fallback = candidates[0][0]
        if state.phase == Phase.MAIN:
            template = self._evaluated_root(decision, state, seat, candidates, search)
        else:
            template = m._Node(state, seat, chooser=seat, untried_actions=m._by_merit(candidates))
        ensemble = self.option == "ensemble-v1"
        count = ENSEMBLE_SIZE if ensemble else 1
        limit = m._DEADLINE_MODE_MAX_ITERATIONS if deadline_mode else budget.iterations
        count = min(count, limit)
        deadline = m._SEARCH_DEADLINE.get()
        start = perf_counter()
        roots = []
        for i in range(count):
            root = fresh_root(template)
            roots.append(root)
            tree = History(root)
            fixed = redeal(state, seat, worlds) if ensemble else None
            # Split the single remaining soft budget. No per-world margin.
            stop = None if deadline is None else start + (deadline - start) * (i + 1) / count
            token = m._SEARCH_DEADLINE.set(stop)
            try:
                for _ in range(i, limit, count):
                    m._check_deadline()
                    trajectory = fixed if ensemble else redeal(state, seat, worlds)
                    self._iteration(tree, trajectory, seat, budget, search, decision)
            except m._DeadlineReached:
                decision.stopped_by_deadline = True
            finally:
                m._SEARCH_DEADLINE.reset(token)
            if deadline is not None and perf_counter() >= deadline:
                break

        root = pool_visits(roots) if ensemble else roots[0]
        if self.parallel is not None:
            decision.worker_iterations = [decision.iterations if root.children else None]
        decision.root = decision.search_root = root
        decision.record_policy(m._root_label_distribution(root.children)
                               or m._candidate_label_distribution(candidates))
        if not root.children:
            return decision.fallback
        if ensemble:
            return max(root.children, key=lambda child: (child.visits, child.q())).action
        return m._final_root_choice(root.children).action

    def _iteration(self, history, state, seat, budget, rng, decision):
        path = []
        depth = 0
        while state.phase != Phase.GAME_OVER:
            m._check_deadline()
            if state.current_player == seat:
                if history.bandit is None:
                    view = redeal(state, seat, rng)
                    candidates, _ = self._expansion_candidates(view, seat, rng)
                    history.bandit = m._Node(view, seat, chooser=seat, untried_actions=m._by_merit(candidates))
                edge = select(history.bandit, self, rng)
                path.extend((history.bandit, edge))
                action = edge.action
            else:
                action = opponent_move(self, state, rng)
            depth += 1
            state, history, fresh = history.advance(state, action, seat, rng)
            if fresh:
                break
        reward = m._rollout(state, seat, budget.rollout_depth, budget.branch_limit, self.weights,
                            None, rng, self.leaf_value, self.leaf_weight, chooser_view=redeal)
        for node in path:
            node.visits += 1
            node.value += reward
        decision.iterations += 1
        decision.depth_total += depth
        decision.depth_max = max(decision.depth_max, depth)
