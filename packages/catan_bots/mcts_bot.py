"""Heuristic MCTS bot (MCTSBot) deciding from the seat's observation only.

The root decision depends only on the acting seat's observation (T2.5): the search runs in
a world determinized from that observation. Chance nodes (T3.2) exist but are opt-in
(``HeuristicOptions.chance``, spec flag ``chance=1``) until T3.3/T3.5 show a gain at a real
search budget: with them, each visit of a dice/steal/draw action samples an outcome from the
search RNG by its exact law and descends into that outcome's child, and previews use exact
expectations over small branches. By default tree expansion stores one resolved successor
per chance action and only dev-card buys are previewed by expectation. Simulated opponents score their own candidates from their own information (buyer
pools, VP-masked evaluation and NN features).

Expansion and selection (T3.3, ``HeuristicOptions.widen``, opt-in with spec flag ``widen=1``
until T3.5 shows a gain at equal time): a node's lazily expanded decision children are
added best merit first (prior; MAIN heuristic priors become a softmax of the candidate
scores) and only while progressive widening allows (``ceil(k * sqrt(n + 1))`` children
after n visits). The next candidate competes in PUCT selection with revisits of the existing
children, valued at a first-play urgency (the parent's mean for its chooser, minus a small
reduction), so the tree deepens on good lines instead of giving every candidate one rollout
first. The MAIN root is still expanded eagerly (every candidate gets a child with a static
evaluation), and chance outcomes still follow their sampling law. By default (``widen=0``)
the search is the earlier expand-all-first search with uniform MAIN priors: identical
decisions at fixed work (the v5 decision goldens). Every searched decision reports each
root candidate's visits, prior and search estimate (Q), root coverage and tree depth
(decision telemetry v3) in its own ``last_decision_info()`` snapshot (T3.6).

Known limitation (opponent omniscience / strategy fusion): the search is perfect-
information MCTS on one determinized world. Simulated opponents choose by 1 - Q, and Q is
the searching seat's reward in that world, which includes the searcher's exact hidden
cards (e.g. its VP cards). So an opponent's simulated choice can depend on cards it could
not see (it may answer a hidden VP card differently from a Knight). This is a search-
quality issue, not a fairness leak: the root's choice still depends only on the root's
observation. The standard fix is information-set MCTS: per-player determinizations and
statistics keyed by each chooser's information set, so opponent nodes are searched from
the opponent's own belief.

Related limitation of chance nodes (opt-in): an in-tree draw child stores one conditioned
hidden re-deal. Children are keyed by the drawn card and its immediate public result (the
winner), so the purchase transition itself is exact, but later public outcomes that depend
on the re-dealt hidden cards (e.g. a VP-card win on a later move) are frozen per child.
Re-determinizing the hidden part on every traversal is part of the ISMCTS follow-up.
"""

from __future__ import annotations

import copy
import gc
import hashlib
import heapq
import itertools
import logging
import math
import os
import random
import threading
import time
import warnings
import weakref
from contextvars import ContextVar
from dataclasses import InitVar, asdict, dataclass, field
from pathlib import Path
from time import monotonic
from collections import Counter
from collections.abc import Callable, Iterable
from typing import Any

from catan_bots.base import Bot
from catan_bots.search.heuristic import (
    DEFAULT_HEURISTIC_OPTIONS,
    HeuristicOptions,
    discard_scorer,
    road_target_scorer,
)
from catan_bots.value_network import (
    DEFAULT_VALUE_NETWORK_PATH,
    ValueNetwork,
    action_policy_label,
    extract_state_features,
    load_value_network,
)
from catan_engine.actions import Action, ActionType, Phase, action_key, canonicalize_action
from catan_engine.chance import (
    ChanceKind,
    DrawOutcome,
    RollOutcome,
    StealOutcome,
    roll_distribution,
    steal_distribution,
)
from catan_engine.dev_cards import DevCard, normalize_dev_cards
from catan_engine.observation import _sample_bounded_vp, create_observation, determinize
from catan_engine.resources import Resource
from catan_engine.rules import (
    CITY_COST,
    DEV_CARD_COST,
    ROAD_COST,
    SETTLEMENT_COST,
    apply_legal_action,
    can_build_road,
    can_place_settlement,
    get_legal_actions,
    iter_discard_actions,
    maritime_trade_ratio,
    pending_chance,
)
from catan_engine.scoring import calculate_longest_road, total_vp, visible_vp
from catan_engine.state import GameState
from catan_ml.checkpoint import CheckpointError, RetryableCheckpointError

_LOGGER = logging.getLogger(__name__)
_CHECKPOINT_RETRY_SECONDS = 1.0


@dataclass(frozen=True)
class EvaluationWeights:
    own_vp: float = 18.0
    opponent_vp: float = -13.0
    own_resources: float = 0.35
    opponent_resources: float = -0.2
    resource_diversity: float = 1.2
    production: float = 1.0
    port: float = 1.0
    expansion: float = 0.7
    road_length: float = 0.9
    own_knights: float = 1.5
    opponent_knights: float = -1.1
    dev_cards: float = 0.7
    new_dev_cards: float = 0.35
    visible_vp_deficit: float = -2.5

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "EvaluationWeights":
        if not data:
            return cls()
        valid = {field.name for field in cls.__dataclass_fields__.values()}
        return cls(**{key: float(value) for key, value in data.items() if key in valid})

    def to_dict(self) -> dict[str, float]:
        return {key: float(value) for key, value in asdict(self).items()}


DEFAULT_WEIGHTS = EvaluationWeights()
DEFAULT_WEIGHTS_PATH = Path(__file__).with_name("mcts_weights.json")
_PIP_WEIGHTS = {2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 8: 5, 9: 4, 10: 3, 11: 2, 12: 1}
_RESOURCE_BASE_VALUE = {
    Resource.LUMBER: 1.05,
    Resource.BRICK: 1.05,
    Resource.WOOL: 0.9,
    Resource.GRAIN: 1.25,
    Resource.ORE: 1.35,
}
_SETUP_SECOND_SETTLEMENT_STEPS = {4, 6}


# --- Per-move deadline (T2.9) ---------------------------------------------------------------
# The soft deadline for the decision in progress (perf_counter seconds), or None in
# fixed-iteration mode. A ContextVar keeps concurrent decisions (e.g. API workers) apart.
_SEARCH_DEADLINE: ContextVar[float | None] = ContextVar("catan_search_deadline", default=None)
# Shared scoring helpers also have callers outside of MCTS (e.g. the greedy agent).
_HEURISTIC_OPTIONS = ContextVar("catan_heuristic_options", default=HeuristicOptions())
# Stop this far ahead of the hard deadline to absorb the last uninterruptible step
# (one transition + evaluation) and the final choice.
_DEADLINE_MARGIN_FRACTION = 0.1
_DEADLINE_MARGIN_MIN_S = 0.01
_DEADLINE_MARGIN_MAX_S = 0.1
# Iteration ceiling in deadline mode (the clock, not this, normally ends the search).
_DEADLINE_MODE_MAX_ITERATIONS = 100_000

# --- Expansion and selection (T3.3) ---------------------------------------------------------
# Progressive widening: a node visited n times may hold up to ceil(k * sqrt(n + 1)) children.
# The next unexpanded candidate (best merit first) competes in selection with the existing
# children, valued at the first-play urgency (FPU) below, instead of every candidate being
# expanded before any revisit. The root widens faster: its first choice matters most.
_ROOT_WIDENING = 2.0
_INNER_WIDENING = 1.0
_WIDENING_EXPONENT = 0.5
# FPU: an unvisited child is valued at its parent's mean (from the chooser's side) minus this
# reduction times sqrt(prior mass already visited), so unexplored moves look slightly worse
# than the line being played (Leela-style).
_FPU_REDUCTION = 0.1
# MAIN-phase heuristic priors (no policy network): softmax of the candidate scores at this
# temperature (score units: a VP is worth ~18), mixed with a uniform floor.
_MAIN_PRIOR_TEMPERATURE = 2.0
_MAIN_PRIOR_UNIFORM = 0.25


class _DeadlineReached(BaseException):
    """Raised inside search once the soft per-move deadline has passed.

    A BaseException so the search's ``except Exception`` guards around engine calls can't
    swallow it; ``choose_action`` always catches it.
    """


def _check_deadline() -> None:
    deadline = _SEARCH_DEADLINE.get()
    if deadline is not None and time.perf_counter() >= deadline:
        raise _DeadlineReached


# Automatic garbage collection is paused for timed searches (T2.9b). A full (gen-2)
# collection walks the whole process heap (~165k objects once torch is imported) and, when
# it landed inside a search, took 50-250 ms: the deadline is only checked between Python
# steps, so that pause was the overrun. The search leaves no cyclic garbage (weak tree
# parents, no recursive closures in the engine), so refcounting frees what it drops.
#
# On resume only the young generation is collected (cheap: it never walks the older
# ones). That resets the young count, so the next automatic collection, which may be a
# full one by CPython's own rules, runs a full threshold of allocations later: between
# decisions. A host that allocates almost nothing between timed decisions would starve
# the older generations, so a timed decision first runs, before its search and inside
# its own budget, the middle-generation collection CPython would run next if its count is
# due, or a full one once that is overdue by _GC_FULL_OVERDUE times its threshold.
_GC_LOCK = threading.Lock()
_GC_PAUSES = 0  # timed decisions in progress (API workers may overlap)
_GC_RESTORE = False  # re-enable automatic collection once no timed decision is paused
_GC_FULL_OVERDUE = 10
# Older-generation collections run by timed decisions before their search: {1: n, 2: n}.
_GC_PRESEARCH: Counter = Counter()


def _pause_gc() -> None:
    """Pause automatic collection for a timed search (callers pair it with _resume_gc)."""
    global _GC_PAUSES, _GC_RESTORE
    with _GC_LOCK:
        if _GC_PAUSES == 0 and not _GC_RESTORE:
            _GC_RESTORE = gc.isenabled()
        gc.disable()
        _GC_PAUSES += 1
        generation = _due_older_generation() if _GC_PAUSES == 1 and _GC_RESTORE else None
    if generation is None:
        return
    # Outside the lock: a gc callback may itself start a timed decision.
    try:
        gc.collect(generation)
        with _GC_LOCK:
            _GC_PRESEARCH[generation] += 1
    except BaseException:
        _resume_gc()  # e.g. KeyboardInterrupt: undo this pause before propagating
        raise


def _resume_gc() -> None:
    global _GC_PAUSES, _GC_RESTORE
    with _GC_LOCK:
        _GC_PAUSES -= 1
        if _GC_PAUSES or not _GC_RESTORE:
            return
    # Outside the lock (see _pause_gc), and re-enabling even if the collection is
    # interrupted.
    try:
        gc.collect(0)
    finally:
        with _GC_LOCK:
            # Another timed decision may have started meanwhile: the last one re-enables.
            if _GC_PAUSES == 0 and _GC_RESTORE:
                _GC_RESTORE = False
                gc.enable()


def _due_older_generation() -> int | None:
    """2 if a full collection is overdue, 1 if CPython would collect the middle generation
    next, else None."""
    threshold, count = gc.get_threshold(), gc.get_count()
    if not threshold[0]:
        return None  # automatic collection is off by threshold
    if count[2] > _GC_FULL_OVERDUE * max(1, threshold[2]):
        return 2
    if count[1] > threshold[1]:
        return 1
    return None


def _soft_deadline(start: float, deadline: float) -> float:
    budget = max(0.0, deadline - start)
    margin = min(_DEADLINE_MARGIN_MAX_S, max(_DEADLINE_MARGIN_MIN_S, _DEADLINE_MARGIN_FRACTION * budget))
    return deadline - min(margin, 0.5 * budget)


@dataclass(frozen=True)
class _SearchBudget:
    iterations: int
    rollout_depth: int
    branch_limit: int


def load_trained_weights(path: str | Path | None = None) -> EvaluationWeights:
    target = Path(path) if path is not None else DEFAULT_WEIGHTS_PATH
    if not target.exists():
        return DEFAULT_WEIGHTS
    try:
        import json

        data = json.loads(target.read_text(encoding="utf-8"))
        return EvaluationWeights.from_dict(data.get("weights", data))
    except (OSError, ValueError, TypeError):
        return DEFAULT_WEIGHTS


def save_trained_weights(
    weights: EvaluationWeights,
    path: str | Path | None = None,
    metadata: dict[str, Any] | None = None,
) -> Path:
    import json

    target = Path(path) if path is not None else DEFAULT_WEIGHTS_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {"schema_version": 1, "bot": "mcts", "weights": weights.to_dict()}
    if metadata:
        payload["training"] = metadata
    temp_target = target.with_name(f".{target.name}.tmp")
    temp_target.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temp_target.replace(target)
    return target


def _checkpoint_signature(path: Path) -> tuple[int, int] | None:
    try:
        stat = path.stat()
        return stat.st_mtime_ns, stat.st_size
    except OSError:
        return None


@dataclass
class _Decision:
    """Per-call search progress and outputs (never shared between calls)."""

    fallback: Action
    root: _Node | None = None
    iterations: int = 0
    stopped_by_deadline: bool = False
    proven_win: bool = False
    determinize_fallback: bool = False
    phase: str | None = None
    # True once the decision works on the determinized world's legal actions.
    world_actions: bool = False
    policy: dict[str, float] | None = None
    root_evaluations: dict[Any, dict[str, Any]] | None = None
    search_root: _Node | None = None
    # Tree-shape telemetry (T3.3): the root's candidates and, per completed iteration, the
    # decision depth of the node its rollout started from.
    root_candidates: list[tuple[Action, float]] | None = None
    depth_total: int = 0
    depth_max: int = 0

    def search_shape(self) -> dict[str, Any]:
        """root_child_visits (canonical action, visits, prior, search_estimate), root_coverage,
        max_depth and mean_depth (decision telemetry v3); empty when no tree search ran."""
        root = self.root
        if root is None or not self.root_candidates:
            return {}
        children = {action_key(child.action): child for child in root.children if child.action is not None}
        root_visits = []
        for action, prior in self.root_candidates:
            child = children.get(action_key(action))
            evaluated = child is not None and (child.visits > 0 or child.initial_value is not None)
            root_visits.append({
                "action": canonicalize_action(action).to_dict(),
                "visits": int(child.visits) if child is not None else 0,
                "prior": float(prior),
                # The search's mean value for the acting seat: a search estimate, not a
                # calibrated win probability.
                "search_estimate": float(child.q()) if evaluated else None,
            })
        visited = sum(1 for item in root_visits if item["visits"] > 0)
        return {
            "root_child_visits": root_visits,
            "root_coverage": visited / len(root_visits),
            "max_depth": self.depth_max,
            "mean_depth": self.depth_total / self.iterations if self.iterations else 0.0,
        }

    def record_policy(self, distribution: dict[str, float] | None) -> None:
        self.policy = distribution or None

    def best_so_far(self) -> Action:
        """The action to play when the deadline cuts the search short."""
        root = self.root
        if root is not None and root.children:
            self.search_root = root
            action = _final_root_choice(root.children).action
        else:
            action = self.fallback
        self.record_policy({action_policy_label(action): 1.0})
        return action


class MCTSBot(Bot):
    name = "mcts"

    def __init__(
        self,
        iterations: int = 4,
        rollout_depth: int = 6,
        exploration: float = 1.35,
        branch_limit: int = 6,
        weights: EvaluationWeights | None = None,
        value_network: ValueNetwork | None = None,
        use_value_network: bool = True,
        root_temperature: float = 0.0,
        temperature_turns: int | None = None,
        root_dirichlet_alpha: float = 0.3,
        root_dirichlet_epsilon: float = 0.0,
        time_budget_s: float | None = None,
        heuristic_options: HeuristicOptions = DEFAULT_HEURISTIC_OPTIONS,
        root_policy: Callable[[dict, list[Action]], list[float]] | None = None,
        leaf_value: Callable[[dict], float] | None = None,
        leaf_weight: float = 1.0,
    ) -> None:
        # Optional registry-v7 adapter. Given the seat observation and ordered
        # root candidates, return nonnegative weights in the same order.
        self.root_policy = root_policy
        # Opt-in seat-only evaluator for both eager root values and rollout leaves.
        # When set it replaces any value network at leaves: a weight below 1 blends
        # it with the formula heuristic only, never with value_network.
        if not 0 <= leaf_weight <= 1:
            raise ValueError("leaf weight outside [0, 1]")
        self.leaf_value = leaf_value
        self.leaf_weight = leaf_weight
        self.iterations = iterations
        self.heuristic_options = heuristic_options
        # Per-move time budget. None (default) keeps fixed-iteration mode for regression
        # runs; a caller's ``deadline`` always takes precedence.
        self.time_budget_s = None if time_budget_s is None else max(0.0, float(time_budget_s))
        # Per-thread slot for the last decision's snapshot (T3.6): a decision's telemetry is
        # read by the thread that made it, so concurrent calls on one bot can't swap them.
        self._decision_slot = threading.local()
        self.deadline_stats: dict[str, dict[str, float]] = {}
        self._stats_lock = threading.Lock()
        self.rollout_depth = rollout_depth
        self.exploration = exploration
        self.branch_limit = branch_limit
        self.root_temperature = max(0.0, root_temperature)
        self.temperature_turns = temperature_turns
        self.root_dirichlet_alpha = max(0.0, root_dirichlet_alpha)
        self.root_dirichlet_epsilon = max(0.0, min(1.0, root_dirichlet_epsilon))
        # Per-decision outputs (policy, timing, search shape) live only in the snapshot that
        # last_decision_info() copies out; there is no mutable last_policy_* attribute (T3.6).
        # last_root_evaluations and last_search_root are test/debug views of the latest call.
        self.last_root_evaluations: dict[str, dict[str, Any]] | None = None
        # Times the search could not determinize the seat's observation and played its
        # legal fallback instead (should stay 0; see _determinized_world).
        self.determinize_fallbacks = 0
        self.last_determinize_fallback = False
        # Root of the most recent search tree (None when no search ran); for tests/analysis.
        self.last_search_root: _Node | None = None
        self.weights = weights or load_trained_weights()
        self.value_network = value_network
        self._reload_value_network = value_network is None and use_value_network
        self._value_network_signature: tuple[int, int] | None = None
        self._retry_checkpoint_signature: tuple[int, int] | None = None
        self._checkpoint_retry_at = 0.0
        self._logged_checkpoint_error: str | None = None
        self._refresh_value_network()

    def choose_action(
        self,
        observation: dict,
        legal_actions: list[Action],
        rng: random.Random,
        *,
        deadline: float | None = None,
    ) -> Action:
        """Choose an action; ``deadline`` is an absolute ``time.perf_counter()`` time in seconds.

        With a deadline (or ``time_budget_s``) the search runs until a soft deadline just
        before it and returns the best action found so far; a legal fallback is fixed
        before any search work. Without either, the fixed iteration budget applies.

        All per-decision progress lives in a local ``_Decision``; the ``last_*`` outputs
        and ``last_decision_info()`` are published together when the call returns, so
        concurrent calls on one bot can't hand each other their actions. Callers that need a
        decision's telemetry read it right after the call (the registered-agent adapter
        snapshots it); one bot per game keeps games from seeing each other's decisions.
        """
        # A call that raises must not leave the previous decision's telemetry readable as its own.
        self._decision_slot.info, self._decision_slot.error = None, None
        if "_state" in observation or "state" in observation:
            raise ValueError(
                "MCTSBot decides from the seat observation only (create_observation); drop the "
                "'_state'/'state' keys. Only the frozen legacy bot takes a private state snapshot."
            )
        timed = deadline is not None or self.time_budget_s is not None
        if not timed:
            # Fixed-iteration mode may hot-reload the serving model before deciding. Timed
            # calls keep the model pinned, so a reload can never eat into a deadline.
            self._refresh_value_network()
        start = time.perf_counter()
        # Drop the previous decision's tree now, inside this decision's budget and timing but
        # before the search, rather than when the new one replaces it after the clock is read.
        self.last_search_root = self.last_root_evaluations = None
        decision = _Decision(fallback=legal_actions[0])  # a legal answer from the start
        if deadline is None and self.time_budget_s is not None:
            deadline = start + self.time_budget_s
        deadline_mode = deadline is not None
        if deadline_mode and start >= deadline:
            decision.record_policy({action_policy_label(legal_actions[0]): 1.0})
            decision.stopped_by_deadline = True
            action = legal_actions[0]
        else:
            token = _SEARCH_DEADLINE.set(_soft_deadline(start, deadline) if deadline_mode else None)
            seat_token = _SEARCH_SEAT.set(observation.get("player_id"))
            heuristic_token = _HEURISTIC_OPTIONS.set(self.heuristic_options)
            gc_paused = False
            try:
                # A forced move needs no pause (nor the young collection that ends one).
                if deadline_mode and len(legal_actions) > 1:
                    _pause_gc()
                    gc_paused = True
                action = self._decide(decision, observation, legal_actions, rng, deadline_mode)
            except _DeadlineReached:
                decision.stopped_by_deadline = True
                action = decision.best_so_far()
            finally:
                _HEURISTIC_OPTIONS.reset(heuristic_token)
                _SEARCH_SEAT.reset(seat_token)
                _SEARCH_DEADLINE.reset(token)
                if gc_paused:
                    _resume_gc()
        if decision.world_actions:
            # Search acted on the determinized world's equal copies; hand back the caller's
            # own object. Only searched (non-discard) decisions get here, and their legal
            # lists are small; shortcuts and fallbacks already return the caller's object.
            key = action_key(action)
            action = next((item for item in legal_actions if action_key(item) == key), action)
        # Publish last, so the reported time is the real time to return. A telemetry failure
        # never costs the move: last_decision_info() raises it instead.
        try:
            self._publish(decision, observation, legal_actions, start, deadline)
        except Exception as exc:
            self._decision_slot.info, self._decision_slot.error = None, exc
        return action

    def last_decision_info(self) -> dict[str, Any] | None:
        """JSON-serializable timing/search info for the most recent decision (T1.1 protocol).

        One snapshot published when the decision returns, per thread: it describes the last
        decision this thread made with this bot, whatever other threads do meanwhile. Raises
        RuntimeError if publishing that decision's telemetry failed. Keys: phase, mode ("fixed" or
        "deadline"), legal_actions, elapsed_s, budget_s, overshoot_s (None in fixed mode),
        iterations, stopped_by_deadline, proven_win (the action wins on the spot, so a
        runner may accept it even past the deadline), determinize_fallback (the search
        could not determinize the seat's observation; should never be true),
        policy_target and policy_distribution. Decisions that ran a tree search also report
        root_child_visits (canonical action, visits, prior and search_estimate per root
        candidate), root_coverage, max_depth and mean_depth (decision telemetry v3).
        Times are ``time.perf_counter()`` seconds.
        """
        error = getattr(self._decision_slot, "error", None)
        if error is not None:
            raise RuntimeError(f"decision telemetry unavailable: {type(error).__name__}: {error}") from error
        snapshot = getattr(self._decision_slot, "info", None)
        if snapshot is None:
            return None
        # A deep copy: callers may mutate what they get (nested root_child_visits included)
        # without changing the published snapshot.
        return copy.deepcopy(snapshot)

    def reset_deadline_stats(self) -> None:
        with self._stats_lock:
            self.deadline_stats = {}

    def _publish(
        self,
        decision: _Decision,
        observation: dict,
        legal_actions: list[Action],
        start: float,
        deadline: float | None,
    ) -> None:
        phase = decision.phase or observation.get("phase")
        if phase is None:
            seat_observation = _seat_observation(observation)
            phase = seat_observation["phase"] if seat_observation is not None else "UNKNOWN"
        phase = str(phase)
        info: dict[str, Any] = {
            "phase": phase,
            "mode": "fixed" if deadline is None else "deadline",
            "legal_actions": len(legal_actions),
            "iterations": decision.iterations,
            "stopped_by_deadline": decision.stopped_by_deadline,
            "proven_win": decision.proven_win,
            "determinize_fallback": decision.determinize_fallback,
            "policy_target": max(decision.policy.items(), key=lambda item: item[1])[0] if decision.policy else None,
            "policy_distribution": dict(decision.policy) if decision.policy else None,
            **decision.search_shape(),
        }
        # Read the clock only once the payload (including search_shape) is built, so the
        # reported elapsed time and overshoot cover all of the decision's work.
        end = time.perf_counter()
        overshoot = None if deadline is None else max(0.0, end - deadline)
        info["elapsed_s"] = end - start
        # An already-expired deadline reports a zero budget, never a negative one.
        info["budget_s"] = None if deadline is None else max(0.0, deadline - start)
        info["overshoot_s"] = overshoot
        self.last_root_evaluations = decision.root_evaluations
        self.last_search_root = decision.search_root
        # Single assignment: timing and policy together, in this thread's slot.
        self._decision_slot.info, self._decision_slot.error = info, None
        self.last_determinize_fallback = decision.determinize_fallback
        if decision.determinize_fallback:
            with self._stats_lock:
                self.determinize_fallbacks += 1
        if deadline is None:
            return
        with self._stats_lock:
            stats = self.deadline_stats.setdefault(
                phase,
                {"decisions": 0, "overshoots": 0, "max_overshoot_s": 0.0, "total_overshoot_s": 0.0, "max_elapsed_s": 0.0},
            )
            stats["decisions"] += 1
            stats["max_elapsed_s"] = max(stats["max_elapsed_s"], end - start)
            if overshoot and overshoot > 0.0:
                stats["overshoots"] += 1
                stats["total_overshoot_s"] += overshoot
                stats["max_overshoot_s"] = max(stats["max_overshoot_s"], overshoot)

    def _decide(
        self,
        decision: _Decision,
        observation: dict,
        legal_actions: list[Action],
        rng: random.Random,
        deadline_mode: bool,
    ) -> Action:
        # Decide from this seat's observation only (T2.5): the true GameState is never read.
        seat_observation = _seat_observation(observation)
        if seat_observation is not None:
            decision.phase = str(seat_observation["phase"])
        if len(legal_actions) == 1:
            decision.record_policy({action_policy_label(legal_actions[0]): 1.0})
            return legal_actions[0]
        if seat_observation is None:
            raise ValueError("MCTSBot needs the seat observation from create_observation to choose")

        player_id = int(seat_observation["player_id"])
        phase = Phase[seat_observation["phase"]]
        if phase == Phase.DISCARD:
            action = None
            if self.heuristic_options.discard:
                world = _determinized_world(seat_observation, legal_actions, _search_rng(rng), validate_actions=False)
                if world is not None:
                    action = _least_valuable_discard(legal_actions, world[0], player_id)
                else:
                    decision.determinize_fallback = True
            if action is None:
                action = _least_valuable_discard(legal_actions)
            decision.record_policy({action_policy_label(action): 1.0})
            return action
        if phase in {Phase.ROLL, Phase.STEAL}:
            decision.record_policy({action_policy_label(legal_actions[0]): 1.0})
            return legal_actions[0]
        # Search draws all chance (previews, rollouts, tie-breaks) from its own stream,
        # derived from the caller's RNG state without consuming it, so a preview can't
        # replay the real dice/steal/draw outcome. The search plays in a world sampled
        # from the observation: opponent dev slots and the deck are drawn without
        # replacement from the seat's unseen pool.
        rng = _search_rng(rng)
        world = _determinized_world(seat_observation, legal_actions, rng)
        if world is None:
            decision.determinize_fallback = True
            decision.record_policy({action_policy_label(decision.fallback): 1.0})
            return decision.fallback
        state, legal_actions = world
        decision.world_actions = True
        # Stop at the first proven win and play it, whatever the clock says afterwards.
        winning_actions = _immediate_winning_actions(state, legal_actions, rng, first_only=True)
        if winning_actions:
            decision.proven_win = True
            decision.record_policy({action_policy_label(winning_actions[0]): 1.0})
            return winning_actions[0]

        budget = _effective_budget(
            state,
            player_id,
            legal_actions,
            iterations=self.iterations,
            rollout_depth=self.rollout_depth,
            branch_limit=self.branch_limit,
        )
        root_candidates = _candidates_with_priors(
            state,
            player_id,
            legal_actions,
            budget.branch_limit,
            self.weights,
            self.value_network,
            rng,
        )
        if self.root_policy is not None and len(root_candidates) > 1:
            actions = [action for action, _ in root_candidates]
            weights = self.root_policy(seat_observation, actions)
            total = sum(weights)
            if not math.isfinite(total) or total <= 0 or any(w < 0 for w in weights):
                raise ValueError("invalid root policy weights")
            root_candidates = [(a, w / total) for a, w in zip(actions, weights, strict=True)]
        root_candidates = _with_dirichlet_noise(
            root_candidates,
            self._active_root_dirichlet_epsilon(state),
            self.root_dirichlet_alpha,
            rng,
        )
        if len(root_candidates) == 1:
            decision.record_policy({action_policy_label(root_candidates[0][0]): 1.0})
            return root_candidates[0][0]
        # Candidates come best heuristic score first: the fallback if time runs out now.
        decision.fallback = root_candidates[0][0]

        decision.root_candidates = root_candidates
        if state.phase == Phase.MAIN:
            root = self._evaluated_root(decision, state, player_id, root_candidates, rng)
        else:
            # Setup and robber roots expand lazily, best merit first (progressive widening
            # with ``widen``; otherwise every candidate is expanded before any revisit).
            root = _Node(state=state.clone(), player_id=player_id, untried_actions=_by_merit(root_candidates), chooser=player_id)
            decision.root = root
        iterations = _DEADLINE_MODE_MAX_ITERATIONS if deadline_mode else max(0, budget.iterations)
        widen = self.heuristic_options.widen
        for _ in range(iterations):
            _check_deadline()
            node = root
            search_state = state.clone_for_search()
            depth = 0  # decision plies below the root; a chance outcome is not a ply

            while True:
                # Every descent step may select, sample or expand: stop at the soft deadline
                # here too, not only between iterations.
                _check_deadline()
                if node.chance_law is not None:
                    # Chance node: draw this visit's outcome (no frozen outcomes).
                    node, created = self._chance_step(node, player_id, rng)
                    search_state = node.state.clone_for_search()
                    if created:
                        break
                    continue
                if search_state.phase == Phase.GAME_OVER or not (node.untried_actions or node.children):
                    break
                if not widen and node.untried_actions:
                    child = None  # widen=0: expand every candidate before any revisit
                else:
                    child = node.select_child(
                        self.exploration,
                        rng,
                        widening=(_ROOT_WIDENING if node is root else _INNER_WIDENING) if widen else None,
                        fpu=widen,
                    )
                depth += 1
                if child is None:
                    # Expansion won the selection: add the best-merit untried candidate and
                    # roll out from it.
                    action, prior = node.untried_actions.pop(0)
                    law = _chance_law(search_state, action) if _chance_nodes() else None
                    if law is None:
                        search_state = _apply(search_state, action, rng)
                        child_candidates, child_chooser = self._expansion_candidates(search_state, player_id, rng)
                        node = node.add_child(action, prior, search_state, child_candidates, child_chooser)
                    else:
                        chance_node = node.add_chance_child(action, prior, search_state, law)
                        node, _created = self._chance_step(chance_node, player_id, rng)
                        search_state = node.state.clone_for_search()
                    break
                node = child
                if node.chance_law is not None:
                    continue
                search_state = node.state.clone_for_search()
                if node.pending_expansion:
                    # First visit of an eagerly created root child: list its candidates
                    # now and roll out from it, like a newly expanded child.
                    node.pending_expansion = False
                    if search_state.phase != Phase.GAME_OVER:
                        candidates, node.chooser = self._expansion_candidates(search_state, player_id, rng)
                        node.untried_actions = _by_merit(candidates)
                    break

            reward = _rollout(
                search_state,
                player_id,
                budget.rollout_depth,
                budget.branch_limit,
                self.weights,
                self.value_network,
                rng,
                self.leaf_value, self.leaf_weight,
            )
            while node is not None:
                node.visits += 1
                node.value += reward
                node = node.parent
            decision.iterations += 1
            decision.depth_total += depth
            decision.depth_max = max(decision.depth_max, depth)

        decision.search_root = root
        decision.root_evaluations = {
            action_key(child.action): {
                "action": child.action.to_dict(),
                "label": action_policy_label(child.action),
                "initial_value": child.initial_value,
                "visits": child.visits,
                "q": child.q(),
            }
            for child in root.children
            if child.action is not None
        }
        policy_distribution = _root_label_distribution(root.children)
        if policy_distribution is None:
            policy_distribution = _candidate_label_distribution(root_candidates)
        decision.record_policy(policy_distribution)

        temperature = self._active_root_temperature(state)
        if temperature > 0.0:
            return _sample_root_action(root.children, root_candidates, temperature, rng)
        if root.children:
            return _final_root_choice(root.children).action
        return max(root_candidates, key=lambda item: item[1])[0]

    def _evaluated_root(
        self,
        decision: _Decision,
        state: GameState,
        player_id: int,
        root_candidates: list[tuple[Action, float]],
        rng: random.Random,
    ) -> _Node:
        """Root with every candidate's child created up front and given an initial value.

        Each child's successor is scored once with ``_reward`` (heuristic, blended with the
        NN value when one is loaded) and that value seeds its Q with a pseudo-count of one.
        Selection then visits children in order of that evaluation rather than list
        position, and a candidate the budget never rolls out (e.g. END_TURN with few
        iterations) still competes on its evaluation.
        """
        root = _Node(state=state.clone(), player_id=player_id, chooser=player_id)
        decision.root = root
        for action, prior in root_candidates:
            _check_deadline()
            law = _chance_law(state, action) if _chance_nodes() else None
            if law is not None:
                # Chance action: a chance node whose initial value is the expectation over
                # its outcomes (exact when the branch is small).
                outcomes = _chance_successors(state, action, rng)
                initial_value = sum(
                    weight * _reward(outcome, player_id, self.weights, self.value_network,
                                     self.leaf_value, self.leaf_weight)
                    for weight, outcome in outcomes
                )
                root.children.append(
                    _Node(
                        state=state.clone(),
                        player_id=player_id,
                        action=action,
                        prior=prior,
                        parent=root,
                        initial_value=initial_value,
                        chance_law=law,
                    )
                )
                continue
            child_state = _successor(state, action, rng)
            if child_state is None:
                continue
            outcomes = _dev_card_outcomes(state, action)
            if outcomes:
                initial_value = sum(
                    weight * _reward(outcome, player_id, self.weights, self.value_network,
                                     self.leaf_value, self.leaf_weight)
                    for weight, outcome in outcomes
                )
            else:
                initial_value = _reward(child_state, player_id, self.weights, self.value_network,
                                        self.leaf_value, self.leaf_weight)
            root.children.append(
                _Node(
                    state=child_state,
                    player_id=player_id,
                    action=action,
                    prior=prior,
                    parent=root,
                    initial_value=initial_value,
                    pending_expansion=True,
                )
            )
        return root

    def _chance_step(self, chance_node: _Node, root_player: int, rng: random.Random) -> tuple[_Node, bool]:
        """Sample one outcome of a chance node (weighted, from the search RNG) and return
        its child, creating it on first use. Returns ``(child, created)``.

        A draw's hidden re-deal can change the public result (a VP draw wins only if the
        re-dealt hand makes the total reach the target), so every visit applies its sampled
        outcome and children are keyed by the outcome *and* its public consequence (the
        winner). Visit frequencies then follow the joint draw x re-deal law. Hidden cards
        have no other public effect until a win reveals them.
        """
        _check_deadline()
        outcome = _sample_outcome(chance_node.chance_law, rng)
        child_state = _apply_outcome(chance_node.state, chance_node.action, outcome, rng)
        key = (outcome, child_state.winner)
        child = chance_node.outcome_children.get(key)
        if child is not None:
            return child, False
        if child_state.phase == Phase.GAME_OVER:
            candidates, chooser = [], None
        else:
            candidates, chooser = self._expansion_candidates(child_state, root_player, rng)
        return chance_node.add_outcome_child(key, child_state, candidates, chooser), True

    def _expansion_candidates(
        self, state: GameState, root_player: int, rng: random.Random
    ) -> tuple[list[tuple[Action, float]], int | None]:
        """Candidates and priors for a new tree node, ranked for the node's actual chooser."""
        if state.phase == Phase.DISCARD and state.pending_discards:
            # Rank discard bundles as they stream (T2.7); the full list is never built.
            # Same result as ranking get_legal_actions with the node's branch limit.
            chooser = min(state.pending_discards)
            cost = _discard_key(state, chooser)
            actions = _top_by(iter_discard_actions(state), cost, max(1, int(self.branch_limit)))
            if not actions:
                return [], None
            return _priors_for(state, chooser, actions, self.value_network, len(actions) > 1), chooser
        legal_actions = get_legal_actions(state)
        if not legal_actions:
            return [], None
        chooser = _chooser(state, legal_actions)
        budget = _effective_budget(
            state,
            chooser,
            legal_actions,
            iterations=self.iterations,
            rollout_depth=self.rollout_depth,
            branch_limit=self.branch_limit,
            own_vp_hidden=chooser != root_player,
        )
        candidates = _candidates_with_priors(
            state,
            chooser,
            legal_actions,
            budget.branch_limit,
            self.weights,
            self.value_network,
            rng,
        )
        return candidates, chooser

    def _refresh_value_network(self) -> None:
        if not self._reload_value_network:
            return
        signature = _checkpoint_signature(DEFAULT_VALUE_NETWORK_PATH)
        if signature is None or signature == self._value_network_signature:
            return
        retrying = signature == self._retry_checkpoint_signature
        if retrying and monotonic() < self._checkpoint_retry_at:
            return
        try:
            self.value_network = load_value_network(
                DEFAULT_VALUE_NETWORK_PATH, require_serving_ready=True, missing_ok=False
            )
        except CheckpointError as exc:
            if not retrying or str(exc) != self._logged_checkpoint_error:
                self._logged_checkpoint_error = str(exc)
                outcome = "continuing without it" if self.value_network is None else "keeping the current network"
                _LOGGER.error("Rejected value network checkpoint, %s: %s", outcome, exc)
            if isinstance(exc, RetryableCheckpointError):
                self._retry_checkpoint_signature = signature
                # Give a temporary file lock or missing file one immediate retry.
                if retrying or not isinstance(exc.__cause__, OSError):
                    self._checkpoint_retry_at = monotonic() + _CHECKPOINT_RETRY_SECONDS
                else:
                    self._checkpoint_retry_at = 0.0
                return
        self._retry_checkpoint_signature = None
        self._logged_checkpoint_error = None
        self._value_network_signature = signature

    def _active_root_temperature(self, state: GameState) -> float:
        if self.temperature_turns is not None and state.turn_number > self.temperature_turns:
            return 0.0
        return self.root_temperature

    def _active_root_dirichlet_epsilon(self, state: GameState) -> float:
        if self.temperature_turns is not None and state.turn_number > self.temperature_turns:
            return 0.0
        return self.root_dirichlet_epsilon


@dataclass
class _Node:
    state: GameState
    player_id: int
    action: Action | None = None
    prior: float = 1.0
    # Only a weak back-reference is kept (``parent`` reads it): a strong one would make every
    # tree a reference cycle that only the cyclic garbage collector can free, and those
    # collections are long pauses inside timed decisions (T2.9b). The root, held by the
    # caller, keeps the whole tree alive.
    parent: InitVar[_Node | None] = None
    untried_actions: list[tuple[Action, float]] = field(default_factory=list)
    children: list[_Node] = field(default_factory=list)
    visits: int = 0
    value: float = 0.0
    # Root children only: a static evaluation counted as one prior visit, and a flag for
    # children created before their own candidates were listed.
    initial_value: float | None = None
    pending_expansion: bool = False
    # Who picks among this node's children (the owner of its legal actions). Values stay
    # relative to the root player (``player_id``); selection flips them for the opponent.
    chooser: int | None = None
    # Chance nodes (T3.2): ``state`` is the position before ``action``; each visit samples
    # an outcome from ``chance_law`` and descends into that outcome's child.
    chance_law: list[tuple[float, Any]] | None = None
    outcome_children: dict[Any, _Node] = field(default_factory=dict)
    _parent_ref: weakref.ReferenceType[_Node] | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self, parent: _Node | None) -> None:
        if parent is not None:
            self._parent_ref = weakref.ref(parent)

    def q(self) -> float:
        if self.initial_value is not None:
            return (self.initial_value + self.value) / (1 + self.visits)
        return self.value / self.visits if self.visits else 0.5

    def add_child(
        self,
        action: Action,
        prior: float,
        state: GameState,
        candidates: list[tuple[Action, float]],
        chooser: int | None = None,
    ) -> _Node:
        child = _Node(
            state=state.clone(),
            player_id=self.player_id,
            action=action,
            prior=prior,
            parent=self,
            untried_actions=_by_merit(candidates),
            chooser=chooser,
        )
        self.children.append(child)
        return child

    def add_chance_child(self, action: Action, prior: float, state: GameState, law: list[tuple[float, Any]]) -> _Node:
        child = _Node(
            state=state.clone(), player_id=self.player_id, action=action, prior=prior, parent=self, chance_law=law
        )
        self.children.append(child)
        return child

    def add_outcome_child(
        self, outcome: Any, state: GameState, candidates: list[tuple[Action, float]], chooser: int | None
    ) -> _Node:
        child = _Node(
            state=state,
            player_id=self.player_id,
            action=self.action,
            parent=self,
            untried_actions=_by_merit(candidates),
            chooser=chooser,
        )
        self.outcome_children[outcome] = child
        self.children.append(child)
        return child

    def select_child(
        self, exploration: float, rng: random.Random, *, widening: float | None = None, fpu: bool = True
    ) -> _Node | None:
        """PUCT selection among the children and, while widening allows, the next untried
        candidate. Returns the chosen child, or None when expanding that candidate wins.

        The policy prior steers exploration instead of only ordering candidate moves. Q is
        root-relative, so a node whose chooser is the opponent selects on 1 - Q (the
        opponent maximizes its own value). A child without any visit or static evaluation,
        and the untried candidate, are valued at the first-play urgency (``_fpu``); with
        ``fpu=False`` (pre-T3.3 search) such a child keeps the dormant ``q()`` of 0.5.

        ``widening`` (None: no untried candidate is considered) caps the children at
        ``ceil(widening * sqrt(visits + 1))``: revisits and expansion compete, instead of
        every candidate being expanded once before any revisit.
        """
        sqrt_parent = math.sqrt(max(1, self.visits))
        opponent_chooses = self.chooser is not None and self.chooser != self.player_id
        urgency: float | None = None
        best_score = -float("inf")
        best_children: list[_Node | None] = []
        for child in self.children:
            if fpu and child.visits == 0 and child.initial_value is None:
                urgency = self._fpu(opponent_chooses) if urgency is None else urgency
                exploit = urgency
            else:
                exploit = 1.0 - child.q() if opponent_chooses else child.q()
            explore = exploration * child.prior * sqrt_parent / (1 + child.visits)
            score = exploit + explore
            if score > best_score:
                best_score = score
                best_children = [child]
            elif score == best_score:
                best_children.append(child)
        if (
            widening is not None
            and self.untried_actions
            and len(self.children) < _widening_limit(self.visits, widening)
        ):
            urgency = self._fpu(opponent_chooses) if urgency is None else urgency
            score = urgency + exploration * self.untried_actions[0][1] * sqrt_parent
            if score > best_score:
                return None
            if score == best_score:
                best_children.append(None)
        if not best_children:
            return None
        return rng.choice(best_children)

    def _fpu(self, opponent_chooses: bool) -> float:
        """First-play urgency: this node's mean value for its chooser, reduced by the share
        of prior already explored (unexplored moves are assumed slightly worse)."""
        mean = self.q()
        if opponent_chooses:
            mean = 1.0 - mean
        visited_prior = sum(child.prior for child in self.children if child.visits > 0)
        return mean - _FPU_REDUCTION * math.sqrt(max(0.0, visited_prior))


# Set after the dataclass is built, so the ``parent`` init argument keeps its None default.
_Node.parent = property(  # type: ignore[assignment]
    lambda self: None if self._parent_ref is None else self._parent_ref(),
    doc="The parent node, or None at the root (weakly referenced).",
)


def _widening_limit(visits: int, widening: float) -> int:
    """How many children a node visited ``visits`` times may hold (progressive widening)."""
    return max(1, math.ceil(widening * (visits + 1) ** _WIDENING_EXPONENT))


def _by_merit(candidates: list[tuple[Action, float]]) -> list[tuple[Action, float]]:
    """Candidates in expansion order: highest prior first, ties in candidate (score) order."""
    return sorted(candidates, key=lambda item: -item[1])


def _final_root_choice(children: list[_Node]) -> _Node:
    """The root child to play.

    Eagerly evaluated (MAIN) roots compare children by Q, counting the static preview as
    one pseudo-visit exactly as selection does; visits only break ties. With a handful of
    iterations a single rollout must not outrank a better-evaluated sibling just by being
    visited. Other roots keep the original most-visited rule.
    """
    if any(child.initial_value is not None for child in children):
        return max(children, key=lambda child: (child.q(), child.visits))
    return max(children, key=lambda child: (child.visits, child.q()))


def _search_rng(rng: random.Random) -> random.Random:
    """An independent search stream derived from ``rng``'s state, leaving ``rng`` untouched.

    The seed is a SHA-256 digest of the state's repr: ``hash()`` of the state is not
    stable across processes (it contains ``None``, whose hash varies per process on some
    CPython versions), and decisions must reproduce across processes.
    """
    digest = hashlib.sha256(b"catan-search-rng:" + repr(rng.getstate()).encode("ascii")).digest()
    return random.Random(int.from_bytes(digest[:16], "big"))


# Set to "1" to make a failed determinization raise instead of falling back (tests).
STRICT_DETERMINIZE_ENV = "CATAN_SEARCH_STRICT_DETERMINIZE"


def _seat_observation(observation: dict) -> dict | None:
    """The seat's v3 observation (``create_observation``), or None if the caller gave none.

    ``choose_action`` has already rejected any ``_state``/``state`` key: the true game
    state never enters the bot.
    """
    if "observation_version" in observation:
        return dict(observation)
    return None


def _determinized_world(
    seat_observation: dict, legal_actions: list[Action], rng: random.Random, *, validate_actions: bool = True
) -> tuple[GameState, list[Action]] | None:
    """A world sampled from the observation, with its own legal actions.

    ``determinize`` assigns the opponent's hidden dev slots and the deck from the unseen
    pool without replacement. Legal actions are regenerated on that world (the search's
    fast-path transitions require actions generated for the position) and must match the
    caller's set. Discard scoring uses the caller's legal actions directly because it
    scores the retained hand without applying any of those actions. On an inconsistent
    observation this warns and returns None (the caller
    plays its legal fallback; the true state is never consulted), or raises when
    ``CATAN_SEARCH_STRICT_DETERMINIZE=1`` (set for the search tests).
    """
    try:
        world = determinize(seat_observation, rng)
        if not validate_actions:  # Discard scores caller actions without applying them.
            return world, legal_actions
        world_legal = get_legal_actions(world)
        if {action_key(action) for action in world_legal} != {action_key(action) for action in legal_actions}:
            raise ValueError("legal actions in the determinized world differ from the caller's")
        return world, world_legal
    except ValueError as exc:
        if os.environ.get(STRICT_DETERMINIZE_ENV) == "1":
            raise
        warnings.warn(
            f"search could not determinize the observation ({exc}); playing the legal fallback",
            RuntimeWarning,
            stacklevel=2,
        )
        return None


def _buyer_unseen_pool(state: GameState, buyer: int) -> dict[Any, int]:
    """Dev cards the buyer can't see: the deck plus every other player's hidden cards.

    In a determinized world the deck alone reflects the searching seat's real hand (its
    cards are not in it). A simulated opponent doesn't know that hand, so its draw belief
    must include those cards; for the searching seat this is exactly its observation's
    unseen pool, independent of how the world was sampled.
    """
    pool: dict[Any, int] = {}
    for card in state.dev_card_deck:
        pool[card] = pool.get(card, 0) + 1
    for player_id, player in enumerate(state.players):
        if player_id == buyer:
            continue
        for cards in (player.dev_cards, player.new_dev_cards):
            for card, count in cards.items():
                if count:
                    pool[card] = pool.get(card, 0) + count
    return pool


def _with_card_on_top(state: GameState, buyer: int, card: Any) -> GameState:
    """A copy whose deck top is ``card``; if the deck has none, swap one in from another
    player's hidden hand (that player takes the deck's top card in its place)."""
    world = state.clone()
    deck = world.dev_card_deck
    if card in deck:
        deck.remove(card)
        deck.insert(0, card)
        return world
    for player_id, player in enumerate(world.players):
        if player_id == buyer:
            continue
        for cards in (player.dev_cards, player.new_dev_cards):
            if cards.get(card, 0):
                # The holder takes a deck card in its place: a non-VP one when possible, so
                # its hidden VP stays within what public information allows.
                index = next((i for i, item in enumerate(deck) if item != DevCard.VICTORY_POINT), 0)
                replacement = deck.pop(index)
                cards[card] -= 1
                cards[replacement] = cards.get(replacement, 0) + 1
                deck.insert(0, card)
                return world
    raise ValueError(f"{card} is not unseen by player {buyer}")


def _hidden_vp_bounds(state: GameState, holder: int, slots: int) -> tuple[int, int]:
    """Bounds on how many VP cards ``holder``'s hidden slots can hold, as public facts
    imply (the same rule ``catan_engine.observation.determinize`` applies): while the game
    is running the holder is below the target; a public winner reached it."""
    required = state.config.target_vp - visible_vp(state, holder)
    low = required if state.winner == holder else 0
    high = slots if state.phase == Phase.GAME_OVER else required - 1
    return low, high


def _buyer_draw_law(state: GameState, buyer: int) -> list[tuple[float, Any]]:
    """Probability of each card being the buyer's next draw, from the buyer's information.

    The buyer can't see the deck or the other player's hidden slots, so every card in that
    unseen pool is a candidate, weighted the way the determinizer weights worlds: the
    number of VP cards k in the other player's slots ranges over the publicly possible
    values with weight C(V, k) * C(O, slots - k) (``observation._sample_bounded_vp``).
    Without a binding bound this is exactly the pool proportions.
    """
    pool = _buyer_unseen_pool(state, buyer)
    total = sum(pool.values())
    proportional = [(pool[card] / total, card) for card in sorted(pool, key=lambda item: item.value)]
    others = [player_id for player_id in range(len(state.players)) if player_id != buyer]
    holder = others[0]
    holder_player = state.players[holder]
    slots = sum(holder_player.dev_cards.values()) + sum(holder_player.new_dev_cards.values())
    vp, deck_size = pool.get(DevCard.VICTORY_POINT, 0), len(state.dev_card_deck)
    other = total - vp
    free_low, free_high = max(0, slots - other), min(vp, slots)
    low, high = _hidden_vp_bounds(state, holder, slots)
    k_low, k_high = max(low, free_low), min(high, free_high)
    if len(others) != 1 or slots == 0 or deck_size == 0 or (k_low, k_high) == (free_low, free_high) or k_low > k_high:
        return proportional
    weights = {k: math.comb(vp, k) * math.comb(other, slots - k) for k in range(k_low, k_high + 1)}
    weight_total = sum(weights.values())
    p_vp = sum(w * (vp - k) / deck_size for k, w in weights.items()) / weight_total
    law = [(p_vp, DevCard.VICTORY_POINT)] if p_vp > 0 else []
    if other:
        law += [((1.0 - p_vp) * pool[card] / other, card) for card in sorted(pool, key=lambda item: item.value) if card != DevCard.VICTORY_POINT]
    return [(p, card) for p, card in law if p > 0]


def _world_after_draw(state: GameState, viewer: int, card: Any, rng: random.Random) -> GameState:
    """A world consistent with ``viewer``'s information in which ``card`` is the next draw.

    The drawn card is fixed first; the other player's hidden slots (old/new counts kept)
    and the rest of the deck are then re-sampled from the remaining unseen cards under the
    same public VP bounds the determinizer uses (``observation._sample_bounded_vp``), so the
    other hand is conditioned on the draw rather than patched by a swap.
    """
    world = state.clone()
    holder = next(player_id for player_id in range(len(world.players)) if player_id != viewer)
    player = world.players[holder]
    old_count, new_count = sum(player.dev_cards.values()), sum(player.new_dev_cards.values())
    slots = old_count + new_count
    pool = list(world.dev_card_deck)
    for cards in (player.dev_cards, player.new_dev_cards):
        pool.extend(item for item, count in cards.items() for _ in range(count))
    pool.remove(card)
    pool.sort(key=lambda item: item.value)  # sampling depends only on contents and rng
    low, high = _hidden_vp_bounds(state, holder, slots)
    arranged = _sample_bounded_vp(pool, slots, max(0, low), max(0, high), rng)
    player.dev_cards = normalize_dev_cards(dict(Counter(arranged[:old_count])))
    player.new_dev_cards = normalize_dev_cards(dict(Counter(arranged[old_count:slots])))
    world.dev_card_deck = [card, *arranged[slots:]]
    return world


# Purchases are evaluated exactly over the joint (draw x hidden assignment) space when it
# needs at most this many successors and each draw's assignment space has at most this many
# slot combinations; otherwise each draw is evaluated in one sampled re-deal. Sized so the
# worst exact case costs a few tens of milliseconds; the enumeration also checks the
# deadline as it goes.
_EXACT_DRAW_MAX_WORLDS = 64
_EXACT_DRAW_MAX_COMBINATIONS = 2_000


def _hidden_assignments(
    remaining: list[Any], old_count: int, new_count: int, low: int, high: int
) -> list[tuple[float, tuple[Any, ...], tuple[Any, ...]]] | None:
    """Exact law of the other player's (old, new) hidden cards: uniform over which remaining
    cards land in its slots, restricted to the public VP bounds (the determinizer's law).
    None when the slot-combination space is too large to enumerate."""
    n = len(remaining)
    if math.comb(n, old_count) * math.comb(n - old_count, new_count) > _EXACT_DRAW_MAX_COMBINATIONS:
        return None
    counts: dict[tuple[tuple[Any, ...], tuple[Any, ...]], int] = {}
    indexes = range(n)
    visited = 0
    for old_idx in itertools.combinations(indexes, old_count):
        rest = [i for i in indexes if i not in old_idx]
        for new_idx in itertools.combinations(rest, new_count):
            if visited % _DEADLINE_CHECK_STRIDE == 0:
                _check_deadline()
            visited += 1
            old_cards = tuple(sorted((remaining[i] for i in old_idx), key=lambda item: item.value))
            new_cards = tuple(sorted((remaining[i] for i in new_idx), key=lambda item: item.value))
            vp = sum(card == DevCard.VICTORY_POINT for card in old_cards + new_cards)
            if low <= vp <= high:
                counts[(old_cards, new_cards)] = counts.get((old_cards, new_cards), 0) + 1
    total = sum(counts.values())
    if total == 0:
        return None
    return [(count / total, old_cards, new_cards) for (old_cards, new_cards), count in counts.items()]


def _draw_successors(state: GameState, action: Action, viewer: int, rng: random.Random) -> list[tuple[float, GameState]]:
    """(probability, successor) for a purchase from ``viewer``'s information.

    Exact when small: every possible draw (bounded unseen-pool law) times every hidden
    assignment of the other player's slots consistent with it, with exact weights.
    Otherwise each draw is applied in one world re-dealt conditionally on it (sampled from
    the search RNG).
    """
    holder = next(player_id for player_id in range(len(state.players)) if player_id != viewer)
    player = state.players[holder]
    old_count, new_count = sum(player.dev_cards.values()), sum(player.new_dev_cards.values())
    pool = list(state.dev_card_deck)
    for cards in (player.dev_cards, player.new_dev_cards):
        pool.extend(item for item, count in cards.items() for _ in range(count))
    low, high = _hidden_vp_bounds(state, holder, old_count + new_count)
    law = _buyer_draw_law(state, viewer)
    plans = []
    for probability, card in law:
        remaining = sorted(pool, key=lambda item: item.value)
        remaining.remove(card)
        assignments = _hidden_assignments(remaining, old_count, new_count, max(0, low), max(0, high))
        if assignments is None:
            plans = None
            break
        plans.append((probability, card, remaining, assignments))
    if plans is not None and sum(len(item[3]) for item in plans) <= _EXACT_DRAW_MAX_WORLDS:
        outcomes = []
        for probability, card, remaining, assignments in plans:
            for weight, old_cards, new_cards in assignments:
                _check_deadline()
                world = state.clone()
                deck = list(remaining)
                for item in old_cards + new_cards:
                    deck.remove(item)
                world.players[holder].dev_cards = normalize_dev_cards(dict(Counter(old_cards)))
                world.players[holder].new_dev_cards = normalize_dev_cards(dict(Counter(new_cards)))
                world.dev_card_deck = [card, *deck]
                successor = apply_legal_action(world, action, outcome=DrawOutcome(card), record_history=False)
                outcomes.append((probability * weight, successor))
        return outcomes
    outcomes = []
    for probability, card in law:
        _check_deadline()
        world = _world_after_draw(state, viewer, card, rng)
        outcomes.append((probability, apply_legal_action(world, action, outcome=DrawOutcome(card), record_history=False)))
    return outcomes


def _dev_card_outcomes(state: GameState, action: Action) -> list[tuple[float, GameState]] | None:
    """For BUY_DEV_CARD: (probability, successor) per card the buyer might draw."""
    if action.action_type != ActionType.BUY_DEV_CARD or not state.dev_card_deck:
        return None
    buyer = action.player_id
    outcomes: list[tuple[float, GameState]] = []
    for probability, card in _buyer_draw_law(state, buyer):
        _check_deadline()
        try:
            outcomes.append((probability, _apply(_with_card_on_top(state, buyer, card), action, random.Random(0))))
        except Exception:
            return None
    return outcomes


# Chance branches up to this many outcomes are evaluated exactly (every current kind is:
# dice have 11 totals, steals at most 5 resources, draws at most 5 card types); larger
# ones are estimated from this many weighted samples drawn from the search RNG.
_EXACT_CHANCE_MAX_OUTCOMES = 12
_SAMPLED_CHANCE_OUTCOMES = 8


def _chance_nodes() -> bool:
    """Whether this decision uses T3.2 chance nodes (``HeuristicOptions.chance``, off by default)."""
    return bool(getattr(_HEURISTIC_OPTIONS.get(), "chance", False))


def _chance_law(state: GameState, action: Action) -> list[tuple[float, Any]] | None:
    """Exact outcome law of ``action`` from the searching seat's information, or None if
    the action involves no chance.

    Dice follow ``roll_distribution`` (2d6, with the balanced-dice nudge when it
    applies). A steal draws from the victim's hand (public through resource tracking). A
    dev-card draw (anyone's purchase) is uncertain to the searching seat: it comes from the
    seat's unseen pool (deck plus the other player's hidden cards), weighted by what
    public VP rules out, exactly as the root determinization weights worlds.
    """
    pending = pending_chance(state, action)
    if pending is None:
        return None
    kind, _ordinal, context = pending
    if kind == ChanceKind.ROLL:
        return [(float(p), RollOutcome(total)) for total, p in roll_distribution(context).items()]
    if kind == ChanceKind.STEAL:
        law = [(float(p), StealOutcome(resource)) for resource, p in steal_distribution(context).items()]
        return law or [(1.0, StealOutcome(None))]
    if not state.dev_card_deck:
        return None
    viewer = _SEARCH_SEAT.get()
    viewer = action.player_id if viewer is None else viewer
    return [(p, DrawOutcome(card)) for p, card in _buyer_draw_law(state, viewer)]


def _sample_outcome(law: list[tuple[float, Any]], rng: random.Random) -> Any:
    threshold = rng.random()
    cumulative = 0.0
    for probability, outcome in law:
        cumulative += probability
        if threshold < cumulative:
            return outcome
    return law[-1][1]


def _apply_outcome(state: GameState, action: Action, outcome: Any, rng: random.Random) -> GameState:
    if isinstance(outcome, DrawOutcome):
        # Condition the hidden cards on the draw (from the searching seat's information).
        viewer = _SEARCH_SEAT.get()
        state = _world_after_draw(state, action.player_id if viewer is None else viewer, outcome.card, rng)
    return apply_legal_action(state, action, outcome=outcome, record_history=False)


def _chance_successors(state: GameState, action: Action, rng: random.Random) -> list[tuple[float, GameState]] | None:
    """(weight, successor) pairs for a chance action: every outcome with its exact
    probability when the branch is small, else equally weighted samples from the search
    RNG (repeatable for a fixed search seed). None for deterministic actions.

    A dev-card purchase is scored from the buyer's own information (its unseen pool), so
    a simulated opponent never weighs its draw with the searcher's private cards."""
    if action.action_type == ActionType.BUY_DEV_CARD:
        if not state.dev_card_deck:
            return None
        return _draw_successors(state, action, action.player_id, rng)
    law = _chance_law(state, action)
    if law is None:
        return None
    if len(law) > _EXACT_CHANCE_MAX_OUTCOMES:
        picks = rng.choices(range(len(law)), weights=[p for p, _o in law], k=_SAMPLED_CHANCE_OUTCOMES)
        law = [(1.0 / _SAMPLED_CHANCE_OUTCOMES, law[index][1]) for index in picks]
    outcomes = []
    for probability, outcome in law:
        _check_deadline()
        outcomes.append((probability, _apply_outcome(state, action, outcome, rng)))
    return outcomes


def _with_dirichlet_noise(
    candidates: list[tuple[Action, float]],
    epsilon: float,
    alpha: float,
    rng: random.Random,
) -> list[tuple[Action, float]]:
    if epsilon <= 0.0 or alpha <= 0.0 or len(candidates) <= 1:
        return candidates
    samples = [rng.gammavariate(alpha, 1.0) for _action, _prior in candidates]
    total = sum(samples)
    if total <= 0.0:
        return candidates
    noisy = [
        (action, (1.0 - epsilon) * max(0.0, prior) + epsilon * (sample / total))
        for (action, prior), sample in zip(candidates, samples, strict=True)
    ]
    return _normalize_action_weights(noisy)


def _normalize_action_weights(candidates: list[tuple[Action, float]]) -> list[tuple[Action, float]]:
    if not candidates:
        return []
    weights = [max(0.0, weight) for _action, weight in candidates]
    total = sum(weights)
    if total <= 0.0:
        uniform = 1.0 / len(candidates)
        return [(action, uniform) for action, _weight in candidates]
    return [(action, weight / total) for (action, _old_weight), weight in zip(candidates, weights, strict=True)]


def _root_label_distribution(children: list[_Node]) -> dict[str, float] | None:
    weighted_actions = [
        (child.action, float(child.visits))
        for child in children
        if child.action is not None and child.visits > 0
    ]
    if len(weighted_actions) <= 1:
        return None
    return _label_distribution(weighted_actions)


def _candidate_label_distribution(candidates: list[tuple[Action, float]]) -> dict[str, float] | None:
    if not candidates:
        return None
    return _label_distribution(candidates)


def _label_distribution(weighted_actions: list[tuple[Action, float]]) -> dict[str, float] | None:
    labels: dict[str, float] = {}
    total = 0.0
    for action, weight in weighted_actions:
        weight = max(0.0, weight)
        if weight <= 0.0:
            continue
        labels[action_policy_label(action)] = labels.get(action_policy_label(action), 0.0) + weight
        total += weight
    if total <= 0.0:
        actions = [action for action, _weight in weighted_actions]
        if not actions:
            return None
        uniform = 1.0 / len(actions)
        for action in actions:
            labels[action_policy_label(action)] = labels.get(action_policy_label(action), 0.0) + uniform
        return labels
    return {label: weight / total for label, weight in labels.items()}


def _sample_root_action(
    children: list[_Node],
    candidates: list[tuple[Action, float]],
    temperature: float,
    rng: random.Random,
) -> Action:
    visited_children = [child for child in children if child.action is not None and child.visits > 0]
    if len(visited_children) > 1:
        return _weighted_action_choice(
            [
                (child.action, float(child.visits) ** (1.0 / max(temperature, 1e-6)))
                for child in visited_children
                if child.action is not None
            ],
            rng,
        )
    return _weighted_action_choice(
        [
            (action, max(0.0, prior) ** (1.0 / max(temperature, 1e-6)))
            for action, prior in candidates
        ],
        rng,
    )


def _weighted_action_choice(weighted_actions: list[tuple[Action, float]], rng: random.Random) -> Action:
    if not weighted_actions:
        raise ValueError("cannot sample from an empty action list")
    total = sum(max(0.0, weight) for _action, weight in weighted_actions)
    if total <= 0.0:
        return rng.choice([action for action, _weight in weighted_actions])
    threshold = rng.random() * total
    cumulative = 0.0
    for action, weight in weighted_actions:
        cumulative += max(0.0, weight)
        if cumulative >= threshold:
            return action
    return weighted_actions[-1][0]


def _policy_probs(
    state: GameState,
    value_network: ValueNetwork | None,
    chooser: int | None = None,
) -> dict[str, float] | None:
    """Run the NN policy head once for a state; callers reuse it for every action."""
    if value_network is None:
        return None
    viewer = state.current_player if chooser is None else chooser
    features = extract_state_features(_viewer_state(state, viewer), viewer)
    return value_network.predict_policy(features)


# The seat the current decision searches for (set by choose_action). The NN is only ever
# shown a position as its viewer may see it: when the viewer is the simulated opponent,
# the searching seat's hidden VP cards are masked (see _viewer_state).
_SEARCH_SEAT: ContextVar[int | None] = ContextVar("catan_search_seat", default=None)


def _viewer_state(state: GameState, viewer: int) -> GameState:
    """``state`` as ``viewer`` may see it, for NN features and heuristic evaluation.

    The feature encoder and ``_evaluate_state`` both use the other player's total VP. A simulated opponent must not
    see the searching seat's hidden VP cards, so in a copy they are relabelled as Knights:
    total dev-card counts (public) stay the same and the searcher's total VP becomes its
    visible VP. The searching seat sees the position unchanged.
    """
    seat = _SEARCH_SEAT.get()
    if seat is None or viewer == seat:
        return state
    player = state.players[seat]
    if not (player.dev_cards[DevCard.VICTORY_POINT] or player.new_dev_cards[DevCard.VICTORY_POINT]):
        return state
    masked = state.clone_for_search()
    for cards in (masked.players[seat].dev_cards, masked.players[seat].new_dev_cards):
        cards[DevCard.KNIGHT] += cards[DevCard.VICTORY_POINT]
        cards[DevCard.VICTORY_POINT] = 0
    return masked


def _chooser(state: GameState, legal_actions: list[Action], default: int | None = None) -> int:
    """The player who makes this decision: the owner of the legal actions.

    It differs from ``GameState.turn_owner()`` for out-of-turn discards, and it follows the
    snake order in setup (the same seat can choose twice in a row), robber moves and steals.
    """
    if legal_actions:
        return int(legal_actions[0].player_id)
    if default is not None:
        return int(default)
    return int(state.current_player)


def _action_prior(action: Action, policy_probs: dict[str, float] | None) -> float:
    if policy_probs is None:
        return 0.0
    exact = policy_probs.get(action_policy_label(action))
    if exact is not None:
        return exact
    return policy_probs.get(action.action_type.name, 0.0)


def _effective_budget(
    state: GameState,
    player_id: int,
    legal_actions: list[Action],
    *,
    iterations: int,
    rollout_depth: int,
    branch_limit: int,
    own_vp_hidden: bool = False,
) -> _SearchBudget:
    base_iterations = max(1, int(iterations))
    base_depth = max(1, int(rollout_depth))
    base_branch = max(1, int(branch_limit))

    if state.phase == Phase.SETUP_SETTLEMENT:
        return _SearchBudget(
            iterations=_raised_budget(base_iterations, multiplier=4.0, floor=12, cap=24),
            rollout_depth=_raised_budget(base_depth, multiplier=1.25, floor=7, cap=10),
            branch_limit=min(
                len(legal_actions),
                _raised_budget(base_branch, multiplier=2.0, floor=12, cap=16),
            ),
        )
    if state.phase == Phase.SETUP_ROAD:
        return _SearchBudget(
            iterations=_raised_budget(base_iterations, multiplier=3.0, floor=10, cap=18),
            rollout_depth=_raised_budget(base_depth, multiplier=1.15, floor=7, cap=9),
            branch_limit=min(
                len(legal_actions),
                _raised_budget(base_branch, multiplier=1.5, floor=6, cap=8),
            ),
        )
    if state.phase == Phase.MOVE_ROBBER:
        return _SearchBudget(
            iterations=_raised_budget(base_iterations, multiplier=3.0, floor=10, cap=18),
            rollout_depth=_raised_budget(base_depth, multiplier=1.15, floor=7, cap=9),
            branch_limit=min(
                len(legal_actions),
                _raised_budget(base_branch, multiplier=1.75, floor=10, cap=12),
            ),
        )
    if state.phase == Phase.MAIN and _is_near_win_or_block_turn(state, player_id, legal_actions, own_vp_hidden):
        return _SearchBudget(
            iterations=_raised_budget(base_iterations, multiplier=3.0, floor=10, cap=18),
            rollout_depth=_raised_budget(base_depth, multiplier=1.25, floor=8, cap=10),
            branch_limit=min(
                len(legal_actions),
                _raised_budget(base_branch, multiplier=1.75, floor=10, cap=14),
            ),
        )

    return _SearchBudget(
        iterations=base_iterations,
        rollout_depth=base_depth,
        branch_limit=min(len(legal_actions), base_branch),
    )


def _raised_budget(base: int, *, multiplier: float, floor: int, cap: int) -> int:
    raised = max(base, floor, math.ceil(base * multiplier))
    if base <= cap:
        return min(raised, cap)
    return base


def _is_near_win_or_block_turn(
    state: GameState,
    player_id: int,
    legal_actions: list[Action],
    own_vp_hidden: bool = False,
) -> bool:
    """Widen the search near the end of the game.

    ``player_id`` is the chooser. When the chooser is the searching seat's opponent
    (``own_vp_hidden``), only its visible VP may be used: its hidden VP cards are not
    known to the searcher. The searching seat may use its own true VP.
    """
    opponent_id = state.opponent_id(player_id)
    pressure_line = max(0, state.config.target_vp - 3)
    own_vp = visible_vp(state, player_id) if own_vp_hidden else total_vp(state, player_id)
    if own_vp >= pressure_line:
        return True
    if visible_vp(state, opponent_id) >= pressure_line:
        return True
    vp_action_types = {ActionType.BUILD_CITY, ActionType.BUILD_SETTLEMENT}
    return own_vp >= state.config.target_vp - 4 and any(
        action.action_type in vp_action_types for action in legal_actions
    )


def _candidates_with_priors(
    state: GameState,
    player_id: int,
    legal_actions: list[Action],
    branch_limit: int,
    weights: EvaluationWeights,
    value_network: ValueNetwork | None,
    rng: random.Random,
) -> list[tuple[Action, float]]:
    # Rank and weigh actions for whoever actually chooses here, not the searching player.
    chooser = _chooser(state, legal_actions, default=player_id)
    policy_probs = _policy_probs(state, value_network, chooser) if len(legal_actions) > 1 else None
    merit = None
    if state.phase == Phase.MAIN and _HEURISTIC_OPTIONS.get().widen:
        # Same candidates as _candidate_actions; keep their scores as the heuristic merit.
        scored = _scored_main_candidates(state, chooser, legal_actions, branch_limit, weights, value_network, rng, policy_probs)
        actions = [item.action for item in scored]
        merit = _score_priors([item.score for item in scored])
    else:
        actions = _candidate_actions(state, chooser, legal_actions, branch_limit, weights, value_network, rng, policy_probs)
    return _priors_for(state, chooser, actions, value_network, len(legal_actions) > 1, policy_probs=policy_probs, merit=merit)


def _score_priors(scores: list[float]) -> list[float]:
    """MAIN-phase heuristic priors (T3.3): a softmax of the candidates' preview scores mixed
    with a uniform floor, so widening and PUCT follow merit instead of uniform priors."""
    if not scores:
        return []
    top = max(scores)
    weights = [math.exp((score - top) / _MAIN_PRIOR_TEMPERATURE) for score in scores]
    total = sum(weights)
    uniform = 1.0 / len(scores)
    return [(1.0 - _MAIN_PRIOR_UNIFORM) * weight / total + _MAIN_PRIOR_UNIFORM * uniform for weight in weights]


def _priors_for(
    state: GameState,
    chooser: int,
    actions: list[Action],
    value_network: ValueNetwork | None,
    use_policy: bool = True,
    *,
    policy_probs: dict[str, float] | None = None,
    merit: list[float] | None = None,
) -> list[tuple[Action, float]]:
    """Priors for already-chosen candidates: NN policy when available, else heuristic
    (``merit``, the MAIN score priors, when given)."""

    def heuristic() -> list[tuple[Action, float]]:
        if merit is not None:
            return list(zip(actions, merit, strict=True))
        return _heuristic_priors(state, chooser, actions)

    if policy_probs is None and use_policy and value_network is not None:
        policy_probs = _policy_probs(state, value_network, chooser)
    if policy_probs is None:
        return heuristic()
    raw = [_action_prior(action, policy_probs) for action in actions]
    total = sum(raw)
    if total <= 0.0:
        return heuristic()
    return [(action, prior / total) for action, prior in zip(actions, raw, strict=True)]


def _heuristic_priors(state: GameState, player_id: int, actions: list[Action]) -> list[tuple[Action, float]]:
    if not actions:
        return []
    if state.phase == Phase.DISCARD and _HEURISTIC_OPTIONS.get().discard:
        cost = _discard_key(state, player_id)
        scores = [-cost(action) for action in actions]
    else:
        scores = [_phase_action_score(state, player_id, action) for action in actions]
    if all(score == 0.0 for score in scores):
        uniform = 1.0 / len(actions)
        return [(action, uniform) for action in actions]
    lowest = min(scores)
    adjusted = [max(0.05, score - lowest + 0.05) for score in scores]
    total = sum(adjusted)
    return [(action, prior / total) for action, prior in zip(actions, adjusted, strict=True)]


def _phase_action_score(state: GameState, player_id: int, action: Action) -> float:
    if state.phase == Phase.SETUP_SETTLEMENT and action.action_type == ActionType.PLACE_SETTLEMENT:
        return _setup_settlement_score(state, player_id, int(action.payload["node_id"]))
    if state.phase == Phase.SETUP_ROAD and action.action_type == ActionType.PLACE_ROAD:
        return _setup_road_score(state, player_id, int(action.payload["edge_id"]))
    if state.phase == Phase.MOVE_ROBBER and action.action_type == ActionType.MOVE_ROBBER:
        return _robber_score(state, player_id, int(action.payload["hex_id"]))
    if state.phase == Phase.DISCARD and action.action_type == ActionType.DISCARD:
        return -float(_discard_cost(action))
    return 0.0


def _rollout(
    state: GameState,
    player_id: int,
    depth: int,
    branch_limit: int,
    weights: EvaluationWeights,
    value_network: ValueNetwork | None,
    rng: random.Random,
    leaf_value: Callable[[dict], float] | None = None,
    leaf_weight: float = 1.0,
) -> float:
    current = state
    for _ in range(depth):
        _check_deadline()
        if current.phase == Phase.GAME_OVER:
            break
        if current.phase == Phase.DISCARD:
            # Stream the bundles (T2.7) instead of materializing every discard.
            actor = min(current.pending_discards, default=current.current_player)
            action = _least_valuable_discard(iter_discard_actions(current), current, actor)
            if action is None:
                break
            current = _apply(current, action, rng)
            continue
        legal_actions = get_legal_actions(current)
        if not legal_actions:
            break
        if current.phase in {Phase.ROLL, Phase.STEAL}:
            action = legal_actions[0]
        elif len(legal_actions) == 1:
            action = legal_actions[0]
        else:
            mover = _chooser(current, legal_actions)
            policy_probs = _policy_probs(current, value_network, mover)
            if current.phase == Phase.MAIN:
                # Candidates come back scored with the same _action_values, so reuse them.
                scored = _scored_main_candidates(current, mover, legal_actions, branch_limit, weights, value_network, rng, policy_probs)
                action = max(scored, key=lambda item: item.score).action
            else:
                candidates = _candidate_actions(current, mover, legal_actions, branch_limit, weights, value_network, rng, policy_probs)
                action_scores = _action_values(current, mover, candidates, weights, value_network, rng, policy_probs)
                action = max(zip(candidates, action_scores, strict=True), key=lambda item: item[1])[0]
        current = _rollout_step(current, action, rng)
    return _reward(current, player_id, weights, value_network, leaf_value, leaf_weight)


def _rollout_step(state: GameState, action: Action, rng: random.Random) -> GameState:
    """Apply a rollout move. With chance nodes on, chance actions resolve by sampling the
    same law the tree uses from the search RNG (a dev-card draw never reads the
    determinized deck order); otherwise the legacy transition applies."""
    if _chance_nodes():
        law = _chance_law(state, action)
        if law is not None:
            return _apply_outcome(state, action, _sample_outcome(law, rng), rng)
    return _apply(state, action, rng)


def _reward(
    state: GameState,
    player_id: int,
    weights: EvaluationWeights,
    value_network: ValueNetwork | None,
    leaf_value: Callable[[dict], float] | None = None,
    leaf_weight: float = 1.0,
) -> float:
    opponent_id = state.opponent_id(player_id)
    if state.winner == player_id:
        return 1.0
    if state.winner == opponent_id:
        return 0.0
    if leaf_value is not None:
        score = leaf_value(create_observation(state, player_id))
        if not 0 <= score <= 1:
            raise ValueError("invalid leaf value")
        if leaf_weight == 1:
            return score
        return leaf_weight * score + (1 - leaf_weight) * _reward(state, player_id, weights, None)
    delta = _evaluate_state(state, player_id, weights) - _evaluate_state(state, opponent_id, weights)
    heuristic_reward = 1.0 / (1.0 + math.exp(-delta / 25.0))
    if value_network is None:
        return heuristic_reward
    return 0.7 * value_network.predict_state(state, player_id) + 0.3 * heuristic_reward


_DEADLINE_CHECK_STRIDE = 256
_CHEAP_CHECK_STRIDE = 16


def _top_by(actions: Iterable[Action], key, limit: int, *, reverse: bool = False) -> list[Action]:
    """``sorted(actions, key=key, reverse=reverse)[:limit]`` as a streaming bounded heap.

    ``actions`` may be any iterable (e.g. ``iter_discard_actions``), so a huge discard set
    is never materialized; the deadline is checked as it streams. Ties keep input order,
    exactly like the stable sort.
    """

    def keyed():
        for index, action in enumerate(actions):
            if index % _DEADLINE_CHECK_STRIDE == 0:
                _check_deadline()
            yield key(action), index, action

    if reverse:
        best = heapq.nlargest(limit, keyed(), key=lambda item: (item[0], -item[1]))
    else:
        best = heapq.nsmallest(limit, keyed(), key=lambda item: (item[0], item[1]))
    return [action for _key, _index, action in best]


def _candidate_actions(
    state: GameState,
    player_id: int,
    legal_actions: list[Action],
    branch_limit: int,
    weights: EvaluationWeights,
    value_network: ValueNetwork | None,
    rng: random.Random,
    policy_probs: dict[str, float] | None = None,
) -> list[Action]:
    if state.phase == Phase.SETUP_SETTLEMENT:
        return _top_by(
            legal_actions,
            lambda action: _setup_settlement_score(state, player_id, int(action.payload["node_id"])),
            branch_limit,
            reverse=True,
        )
    if state.phase == Phase.SETUP_ROAD:
        return _top_by(
            legal_actions,
            lambda action: _setup_road_score(state, player_id, int(action.payload["edge_id"])),
            branch_limit,
            reverse=True,
        )
    if state.phase == Phase.MOVE_ROBBER:
        return _top_by(
            legal_actions,
            lambda action: _robber_score(state, player_id, int(action.payload["hex_id"])),
            branch_limit,
            reverse=True,
        )

    if state.phase == Phase.DISCARD:
        # Rank by the same rule the bot uses to discard (no successor previews), so
        # the kept discards include the one the discarder would actually choose. The sort
        # is stable, so the first candidate is exactly _least_valuable_discard's pick.
        return _top_by(legal_actions, _discard_key(state, player_id), branch_limit)
    if state.phase != Phase.MAIN:
        # ROLL / STEAL keep the old cheap path: no successor previews.
        return legal_actions[:branch_limit]
    return [
        item.action
        for item in _scored_main_candidates(state, player_id, legal_actions, branch_limit, weights, value_network, rng, policy_probs)
    ]


@dataclass(frozen=True)
class _ScoredAction:
    action: Action
    score: float
    successor: GameState | None = None


# Action types checked for guaranteed immediate wins: deterministic actions that can add VP
# (buildings, and roads/knights via the Longest Road / Largest Army awards). Chance-driven
# or hidden-information actions are never guaranteed wins: ROLL_DICE, STEAL_RESOURCE and
# BUY_DEV_CARD (the deck order is hidden, so a winning VP draw is not guaranteed). Trades,
# Year of Plenty, Monopoly and END_TURN can't change VP, so the scan skips them too.
_VP_CAPABLE_ACTION_TYPES = frozenset(
    {
        ActionType.BUILD_SETTLEMENT,
        ActionType.BUILD_CITY,
        ActionType.BUILD_ROAD,
        ActionType.PLAY_ROAD_BUILDING,
        ActionType.PLAY_KNIGHT,
    }
)
# Every variant of these types has the same VP effect (a city is +1; a knight's VP effect
# is Largest Army, which only depends on the knight count), so one representative decides
# for the whole type.
_VP_UNIFORM_ACTION_TYPES = frozenset({ActionType.BUILD_CITY, ActionType.PLAY_KNIGHT})
# Largest VP gain per action type: a settlement is +1 and can also swing Longest Road (+2)
# by cutting the opponent's road; roads / Road Building / knights only gain an award (+2).
_MAX_VP_GAIN_BY_TYPE = {
    ActionType.BUILD_SETTLEMENT: 3,
    ActionType.BUILD_CITY: 1,
    ActionType.BUILD_ROAD: 2,
    ActionType.PLAY_ROAD_BUILDING: 2,
    ActionType.PLAY_KNIGHT: 2,
}
_ROAD_AWARD_TYPES = frozenset({ActionType.BUILD_ROAD, ActionType.PLAY_ROAD_BUILDING})
_MAIN_PRIORITY_TYPES = (
    ActionType.BUILD_CITY,
    ActionType.BUILD_SETTLEMENT,
    ActionType.PLAY_KNIGHT,
    ActionType.PLAY_MONOPOLY,
    ActionType.PLAY_YEAR_OF_PLENTY,
    ActionType.PLAY_ROAD_BUILDING,
    ActionType.BUY_DEV_CARD,
    ActionType.BUILD_ROAD,
    ActionType.MARITIME_TRADE,
    ActionType.END_TURN,
)
# Score given to a guaranteed win so it always sorts first.
_WIN_SCORE = 1e9
# Full successor previews per action type when it has more actions than this.
_MIN_PREVIEWS_PER_TYPE = 2


def _apply(state: GameState, action: Action, rng: random.Random) -> GameState:
    """Search-internal transition (T2.6 fast path).

    ``action`` must come from ``get_legal_actions`` on this position (or an identical
    copy of it), which holds for every caller here: candidates, rollouts and previews all
    act on lists generated for the state they apply to. No history is recorded; public
    dev-card totals are kept. Chance resolves exactly as with ``apply_action``.
    """
    return apply_legal_action(state, action, rng, record_history=False)


def _successor(state: GameState, action: Action, rng: random.Random) -> GameState | None:
    """Apply ``action`` without advancing the caller's RNG stream (like ``_action_value``)."""
    rng_state = rng.getstate()
    try:
        return _apply(state, action, rng)
    except Exception:
        return None
    finally:
        rng.setstate(rng_state)


def _immediate_winning_actions(
    state: GameState,
    legal_actions: list[Action],
    rng: random.Random | None = None,
    successors: dict[int, GameState] | None = None,
    first_only: bool = False,
) -> list[Action]:
    """Legal actions that win the game on the spot, whatever chance does afterwards.

    Only deterministic, VP-capable actions are checked (``_VP_CAPABLE_ACTION_TYPES``), and
    only types whose maximum VP gain can reach the target. A knight's optional steal is
    random but its VP effect is not, so knights count. ``successors`` (if given) collects
    the applied states by index into ``legal_actions`` so callers can reuse them.
    """
    if state.phase != Phase.MAIN or not legal_actions:
        return []
    rng = rng or random.Random(0)
    wins: list[Action] = []
    uniform_result: dict[ActionType, bool] = {}
    for index, action in enumerate(legal_actions):
        action_type = action.action_type
        if action_type not in _VP_CAPABLE_ACTION_TYPES:
            continue
        mover = action.player_id
        if not 0 <= mover < len(state.players):
            continue
        need = state.config.target_vp - total_vp(state, mover)
        if need > _MAX_VP_GAIN_BY_TYPE[action_type]:
            continue
        if action_type in _ROAD_AWARD_TYPES and state.longest_road_owner == mover:
            continue
        _check_deadline()
        if action_type in _VP_UNIFORM_ACTION_TYPES and action_type in uniform_result:
            if uniform_result[action_type]:
                wins.append(action)
                if first_only:
                    return wins
            continue
        next_state = _successor(state, action, rng)
        if next_state is None:
            continue
        if successors is not None:
            successors[index] = next_state
        won = next_state.winner is not None and next_state.winner == mover
        if action_type in _VP_UNIFORM_ACTION_TYPES:
            uniform_result[action_type] = won
        if won:
            wins.append(action)
            if first_only:
                return wins
    return wins


def _per_type_cap(branch_limit: int) -> int:
    return max(2, branch_limit // 2)


def _cheap_action_score(
    state: GameState,
    action: Action,
    *,
    road_targets: Callable[[Iterable[int]], float] | None = None,
) -> float:
    """Ranks actions within one type from the current state only (no successor)."""
    actor = action.player_id
    action_type = action.action_type
    if not 0 <= actor < len(state.players):
        return 0.0
    if action_type == ActionType.BUILD_CITY:
        return _city_tactical_value(state, actor, int(action.payload["node_id"]))
    if action_type == ActionType.BUILD_SETTLEMENT:
        return _settlement_tactical_value(state, actor, int(action.payload["node_id"]))
    if action_type in _ROAD_AWARD_TYPES:
        edges = _action_edge_ids(action)
        target = road_targets(edges) if road_targets is not None else _best_road_frontier_target(state, actor, edges)
        return target + 0.5 * len(edges)
    if action_type == ActionType.PLAY_KNIGHT:
        return _robber_score(state, actor, int(action.payload["robber_hex_id"]), action.payload.get("target_player"))
    if action_type == ActionType.PLAY_MONOPOLY:
        resource = _resource_from_payload(action.payload["resource"])
        take = state.players[state.opponent_id(actor)].resources[resource]
        return take * (1.1 + _resource_need_value(state, actor, resource))
    if action_type == ActionType.PLAY_YEAR_OF_PLENTY:
        gained = [_resource_from_payload(resource) for resource in action.payload.get("resources", [])[:2]]
        fit = sum(_resource_need_value(state, actor, resource) for resource in gained)
        return 0.8 * fit + 0.85 * _affordability_gain(state, actor, {resource: gained.count(resource) for resource in gained})
    if action_type == ActionType.MARITIME_TRADE:
        give = _resource_from_payload(action.payload["give"])
        receive = _resource_from_payload(action.payload["receive"])
        give_count = int(action.payload.get("give_count", maritime_trade_ratio(state, actor, give)))
        delta = _resource_need_value(state, actor, receive) - 0.35 * give_count * _resource_need_value(state, actor, give)
        return delta + 0.7 * _affordability_gain(state, actor, {receive: 1, give: -give_count})
    return 0.0


def _affordability_gain(state: GameState, player_id: int, delta: dict[Resource, int]) -> float:
    """Cheap stand-in for ``_immediate_build_potential``: value of costs a hand change unlocks."""
    hand = dict(state.players[player_id].resources)
    after = {resource: hand.get(resource, 0) + delta.get(resource, 0) for resource in hand}

    def affordable(resources: dict[Resource, int], cost: dict[Resource, int]) -> bool:
        return all(resources.get(resource, 0) >= amount for resource, amount in cost.items())

    gain = 0.0
    for cost, value in ((CITY_COST, 6.0), (SETTLEMENT_COST, 4.0), (ROAD_COST, 1.5), (DEV_CARD_COST, 1.0)):
        gain += value * (affordable(after, cost) - affordable(hand, cost))
    return gain


def _score_successors(
    state: GameState,
    player_id: int,
    actions: list[Action],
    successors: list[GameState | None],
    weights: EvaluationWeights,
    value_network: ValueNetwork | None,
    policy_probs: dict[str, float] | None,
) -> list[float]:
    """Same score as ``_action_values`` for already-applied successors."""
    scores: list[float] = []
    nn_states: list[GameState] = []
    nn_indexes: list[int] = []
    for index, (action, next_state) in enumerate(zip(actions, successors, strict=True)):
        _check_deadline()
        if next_state is None:
            scores.append(-float("inf"))
            continue
        score = _evaluate_state(_viewer_state(next_state, player_id), player_id, weights) + _action_tactical_value(
            state, next_state, player_id, action
        )
        if value_network is not None:
            score += 3.0 * _action_prior(action, policy_probs)
            nn_states.append(next_state)
            nn_indexes.append(index)
        scores.append(score)
    if value_network is not None and nn_states:
        viewed = [_viewer_state(state_, player_id) for state_ in nn_states]
        for index, prediction in zip(nn_indexes, value_network.predict_states(viewed, player_id), strict=True):
            scores[index] += 8.0 * (prediction - 0.5)
    return scores


def _scored_main_candidates(
    state: GameState,
    player_id: int,
    legal_actions: list[Action],
    branch_limit: int,
    weights: EvaluationWeights,
    value_network: ValueNetwork | None,
    rng: random.Random,
    policy_probs: dict[str, float] | None = None,
) -> list[_ScoredAction]:
    """MAIN-phase candidates, best score first.

    ``branch_limit`` caps only the *extra* variants; a reserved set is always kept and
    may exceed it:

    1. If guaranteed immediate wins exist, every proven win plus legal ``END_TURN``.
    2. Otherwise legal ``END_TURN`` and the best previewed action of every available type.
       Remaining slots up to ``branch_limit`` fill by score with at most
       ``_per_type_cap`` per type while other types still have previewed actions, then by
       score without the cap.

    Actions are ranked within their type by a cheap current-state score, and only the top
    few per type get a full successor preview (evaluation + tactical score), so large
    types (Year of Plenty, trades, knights, Road Building pairs) stay cheap. Successors
    already built by the win scan are reused.
    """
    limit = max(1, branch_limit)
    win_successors: dict[int, GameState] = {}
    wins = _immediate_winning_actions(state, legal_actions, rng, win_successors)
    if wins:
        reserved = [_ScoredAction(action, _WIN_SCORE) for action in wins]
        end_turns = [action for action in legal_actions if action.action_type == ActionType.END_TURN]
        for action in end_turns[:1]:
            successor = _successor(state, action, rng)
            if successor is not None:
                score = _score_successors(state, player_id, [action], [successor], weights, value_network, policy_probs)[0]
                reserved.append(_ScoredAction(action, score, successor))
        return reserved

    groups: dict[ActionType, list[int]] = {}
    for index, action in enumerate(legal_actions):
        groups.setdefault(action.action_type, []).append(index)
    order = {action_type: rank for rank, action_type in enumerate(_MAIN_PRIORITY_TYPES)}
    type_order = sorted(groups, key=lambda action_type: order.get(action_type, len(order)))
    road_targets = None
    if _HEURISTIC_OPTIONS.get().roads and any(len(groups.get(kind, ())) > 1 for kind in _ROAD_AWARD_TYPES):
        road_targets = road_target_scorer(state, player_id, lambda node: _node_score(state, node))
    for action_type in type_order:
        indexes = groups[action_type]
        _check_deadline()
        if len(indexes) > 1:
            cheap = {}
            for position, index in enumerate(indexes):
                if position % _CHEAP_CHECK_STRIDE == 0:
                    _check_deadline()
                cheap[index] = _cheap_action_score(state, legal_actions[index], road_targets=road_targets)
            indexes.sort(key=lambda index: cheap[index], reverse=True)

    # Preview budget: enough to fill the cap, at least the top _MIN_PREVIEWS_PER_TYPE of
    # each type, extra slots handed out round-robin in type priority order.
    target_previews = min(len(legal_actions), limit)
    per_type = max(_MIN_PREVIEWS_PER_TYPE, math.ceil(limit / max(1, len(groups))))
    quota = {action_type: min(len(groups[action_type]), per_type) for action_type in type_order}
    while sum(quota.values()) < target_previews:
        grew = False
        for action_type in type_order:
            if sum(quota.values()) >= target_previews:
                break
            if quota[action_type] < len(groups[action_type]):
                quota[action_type] += 1
                grew = True
        if not grew:
            break

    by_type: dict[ActionType, list[_ScoredAction]] = {}
    for action_type in type_order:
        indexes = groups[action_type][: quota[action_type]]
        actions = [legal_actions[index] for index in indexes]
        successors: list[GameState | None] = []
        chance_outcomes: dict[int, list[tuple[float, GameState]]] = {}
        chance_nodes = _chance_nodes()
        for position, index in enumerate(indexes):
            _check_deadline()
            outcomes = _chance_successors(state, legal_actions[index], rng) if chance_nodes else None
            if outcomes:
                chance_outcomes[position] = outcomes
                successors.append(outcomes[0][1])
            else:
                successors.append(win_successors[index] if index in win_successors else _successor(state, legal_actions[index], rng))
        scores = _score_successors(state, player_id, actions, successors, weights, value_network, policy_probs)
        if not chance_nodes:
            # Without chance nodes (the default) only dev-card buys score by expectation.
            for position, action in enumerate(actions):
                outcomes = _dev_card_outcomes(state, action) if successors[position] is not None else None
                if outcomes:
                    chance_outcomes[position] = outcomes
        for position, outcomes in chance_outcomes.items():
            # Chance actions (dev-card buys, stealing knights) score by expectation over
            # their outcomes, never one sampled outcome.
            action = actions[position]
            outcome_scores = _score_successors(
                state, player_id, [action] * len(outcomes), [o for _w, o in outcomes], weights, value_network, policy_probs
            )
            scores[position] = sum(w * v for (w, _o), v in zip(outcomes, outcome_scores, strict=True))
        scored = [
            _ScoredAction(action, score, successor)
            for action, score, successor in zip(actions, scores, successors, strict=True)
            if successor is not None
        ]
        if scored:
            by_type[action_type] = sorted(scored, key=lambda item: item.score, reverse=True)

    previewed = sum(len(items) for items in by_type.values())
    if previewed <= limit:
        return sorted((item for items in by_type.values() for item in items), key=lambda item: item.score, reverse=True)

    # Reserved: END_TURN and every type's best action, whatever the cap.
    selected = [items[0] for items in by_type.values()]
    taken = {action_type: 1 for action_type in by_type}

    if len(selected) < limit:
        cap = _per_type_cap(limit)
        rest = sorted(
            ((action_type, item) for action_type, items in by_type.items() for item in items[taken[action_type]:]),
            key=lambda pair: pair[1].score,
            reverse=True,
        )
        overflow: list[_ScoredAction] = []
        for action_type, item in rest:
            if len(selected) >= limit:
                break
            if taken[action_type] >= cap:
                overflow.append(item)
                continue
            selected.append(item)
            taken[action_type] += 1
        for item in overflow:
            if len(selected) >= limit:
                break
            selected.append(item)

    return sorted(selected, key=lambda item: item.score, reverse=True)


def _action_values(
    state: GameState,
    player_id: int,
    actions: list[Action],
    weights: EvaluationWeights,
    value_network: ValueNetwork | None,
    rng: random.Random,
    policy_probs: dict[str, float] | None = None,
) -> list[float]:
    if value_network is None or len(actions) <= 1:
        return [_action_value(state, player_id, action, weights, value_network, rng, policy_probs) for action in actions]

    rng_state = rng.getstate()
    scores: list[float] = []
    next_states: list[GameState] = []
    next_indexes: list[int] = []
    for index, action in enumerate(actions):
        _check_deadline()
        try:
            rng.setstate(rng_state)
            next_state = _apply(state, action, rng)
        except Exception:
            scores.append(-float("inf"))
            continue
        finally:
            rng.setstate(rng_state)
        scores.append(
            _evaluate_state(_viewer_state(next_state, player_id), player_id, weights)
            + _action_tactical_value(state, next_state, player_id, action)
            + 3.0 * _action_prior(action, policy_probs)
        )
        next_states.append(next_state)
        next_indexes.append(index)

    viewed = [_viewer_state(state_, player_id) for state_ in next_states]
    for index, prediction in zip(next_indexes, value_network.predict_states(viewed, player_id), strict=True):
        scores[index] += 8.0 * (prediction - 0.5)
    return scores


def _action_value(
    state: GameState,
    player_id: int,
    action: Action,
    weights: EvaluationWeights,
    value_network: ValueNetwork | None,
    rng: random.Random,
    policy_probs: dict[str, float] | None = None,
) -> float:
    _check_deadline()
    rng_state = rng.getstate()
    try:
        next_state = _apply(state, action, rng)
    except Exception:
        return -float("inf")
    finally:
        rng.setstate(rng_state)
    score = _evaluate_state(_viewer_state(next_state, player_id), player_id, weights)
    score += _action_tactical_value(state, next_state, player_id, action)
    if value_network is not None:
        # The NN value head scores the resulting state, while the policy head
        # gives a small prior to exact actions self-play has favored before.
        # policy_probs is computed once per state by the caller.
        score += 8.0 * (value_network.predict_state(_viewer_state(next_state, player_id), player_id) - 0.5)
        score += 3.0 * _action_prior(action, policy_probs)
    return score


def _actor_action_tactical_value(state: GameState, next_state: GameState, player_id: int, action: Action) -> float:
    actor_id = action.player_id
    action_type = action.action_type
    if actor_id < 0 or actor_id >= len(state.players):
        return 0.0

    if action_type == ActionType.PLACE_SETTLEMENT and state.phase == Phase.SETUP_SETTLEMENT:
        raw_score = _setup_settlement_score(state, actor_id, int(action.payload["node_id"]))
    elif action_type == ActionType.PLACE_ROAD and state.phase == Phase.SETUP_ROAD:
        raw_score = _setup_road_score(state, actor_id, int(action.payload["edge_id"]))
    elif action_type in {ActionType.PLACE_SETTLEMENT, ActionType.BUILD_SETTLEMENT}:
        raw_score = _settlement_tactical_value(state, actor_id, int(action.payload["node_id"]))
    elif action_type == ActionType.BUILD_CITY:
        raw_score = _city_tactical_value(state, actor_id, int(action.payload["node_id"]))
    elif action_type in {ActionType.PLACE_ROAD, ActionType.BUILD_ROAD, ActionType.PLAY_ROAD_BUILDING}:
        raw_score = _road_tactical_value(state, next_state, actor_id, action)
    elif action_type == ActionType.MOVE_ROBBER:
        raw_score = _robber_score(state, actor_id, int(action.payload["hex_id"]))
    elif action_type == ActionType.PLAY_KNIGHT:
        target = action.payload.get("target_player")
        raw_score = _robber_score(state, actor_id, int(action.payload["robber_hex_id"]), target)
    elif action_type == ActionType.STEAL_RESOURCE:
        raw_score = _expected_steal_value(state, actor_id, int(action.payload["target_player"]))
    elif action_type == ActionType.PLAY_MONOPOLY:
        raw_score = _monopoly_tactical_value(state, next_state, actor_id, action)
    elif action_type == ActionType.PLAY_YEAR_OF_PLENTY:
        raw_score = _year_of_plenty_tactical_value(state, next_state, actor_id, action)
    elif action_type == ActionType.BUY_DEV_CARD:
        raw_score = _buy_dev_card_tactical_value(state, actor_id)
    elif action_type == ActionType.MARITIME_TRADE:
        raw_score = _trade_tactical_value(state, next_state, actor_id, action)
    else:
        raw_score = 0.0

    return raw_score if actor_id == player_id else -raw_score


def _settlement_tactical_value(state: GameState, player_id: int, node_id: int) -> float:
    node_pips = _node_pips_by_resource(state, int(node_id))
    total_pips = sum(node_pips.values())
    if total_pips <= 0.0 and state.board.nodes[int(node_id)].port is None:
        return 0.0

    production = _production_pips_by_resource(state, player_id)
    new_resources = sum(1 for resource in node_pips if production[resource] <= 0.0)
    diversity = len(node_pips)
    need_fit = sum(pips * _resource_need_value(state, player_id, resource) for resource, pips in node_pips.items())
    port_value = _port_tactical_value(state, player_id, int(node_id), node_pips)
    return 0.45 * total_pips + 0.75 * diversity + 1.1 * new_resources + 0.18 * need_fit + port_value


def _city_tactical_value(state: GameState, player_id: int, node_id: int) -> float:
    node_pips = _node_pips_by_resource(state, int(node_id))
    pip_gain = sum(node_pips.values())
    need_fit = sum(pips * _resource_need_value(state, player_id, resource) for resource, pips in node_pips.items())
    return 0.75 * pip_gain + 0.16 * need_fit


def _road_tactical_value(state: GameState, next_state: GameState, player_id: int, action: Action) -> float:
    edge_ids = _action_edge_ids(action)
    before_length = calculate_longest_road(state.board, state, player_id)
    after_length = calculate_longest_road(next_state.board, next_state, player_id)
    length_gain = max(0, after_length - before_length)

    award_gain = 0.0
    if state.longest_road_owner != player_id and next_state.longest_road_owner == player_id:
        award_gain += 4.0
        if state.longest_road_owner == state.opponent_id(player_id):
            award_gain += 2.0

    if _HEURISTIC_OPTIONS.get().roads:
        targets = road_target_scorer(state, player_id, lambda node: _node_score(state, node))
        return 1.15 * length_gain + award_gain + 0.8 * targets(edge_ids)

    before_spots = set(_settlement_spots(state, player_id))
    after_spots = set(_settlement_spots(next_state, player_id))
    new_spots = after_spots - before_spots
    best_new_spot = max((_settlement_tactical_value(next_state, player_id, node_id) for node_id in new_spots), default=0.0)
    frontier_target = _best_road_frontier_target(next_state, player_id, edge_ids)
    return 1.15 * length_gain + award_gain + 0.4 * len(new_spots) + 0.35 * best_new_spot + 0.15 * frontier_target


def _monopoly_tactical_value(state: GameState, next_state: GameState, player_id: int, action: Action) -> float:
    resource = _resource_from_payload(action.payload["resource"])
    opponent = state.players[state.opponent_id(player_id)]
    expected_take = opponent.resources[resource]
    if expected_take <= 0:
        return 0.0
    resource_value = _resource_need_value(state, player_id, resource)
    return expected_take * (1.1 + resource_value) + 0.35 * _immediate_build_potential(next_state, player_id)


def _year_of_plenty_tactical_value(state: GameState, next_state: GameState, player_id: int, action: Action) -> float:
    resources = [_resource_from_payload(resource) for resource in action.payload.get("resources", [])[:2]]
    resource_fit = sum(_resource_need_value(state, player_id, resource) for resource in resources)
    return 0.8 * resource_fit + 0.85 * _immediate_build_potential(next_state, player_id)


def _buy_dev_card_tactical_value(state: GameState, player_id: int) -> float:
    player = state.players[player_id]
    score = 1.0
    if visible_vp(state, player_id) >= state.config.target_vp - 2:
        score += 0.8
    if state.largest_army_owner != player_id and player.played_knights >= 2:
        score += 0.7
    if not player.played_dev_card_this_turn:
        score += 0.25
    return score


def _trade_tactical_value(state: GameState, next_state: GameState, player_id: int, action: Action) -> float:
    give = _resource_from_payload(action.payload["give"])
    receive = _resource_from_payload(action.payload["receive"])
    give_count = int(action.payload.get("give_count", maritime_trade_ratio(state, player_id, give)))
    resource_delta = _resource_need_value(state, player_id, receive) - 0.35 * give_count * _resource_need_value(state, player_id, give)
    return resource_delta + 0.7 * _immediate_build_potential(next_state, player_id)


def _immediate_build_potential(state: GameState, player_id: int) -> float:
    player = state.players[player_id]
    score = 0.0

    if player.cities_remaining > 0 and player.settlements and player.has_resources(CITY_COST):
        best_city = max((_city_tactical_value(state, player_id, node_id) for node_id in player.settlements), default=0.0)
        score += 6.0 + 0.35 * best_city

    if player.settlements_remaining > 0 and player.has_resources(SETTLEMENT_COST):
        spots = _settlement_spots(state, player_id)
        if spots:
            best_settlement = max((_settlement_tactical_value(state, player_id, node_id) for node_id in spots), default=0.0)
            score += 4.0 + 0.25 * best_settlement

    if player.roads_remaining > 0 and player.has_resources(ROAD_COST):
        edges = _buildable_edges(state, player_id)
        if edges:
            score += 1.5 + 0.15 * _best_open_node_for_edges(state, player_id, edges)

    if state.dev_card_deck and player.has_resources(DEV_CARD_COST):
        score += 1.0

    return score


def _resource_need_value(state: GameState, player_id: int, resource: Resource) -> float:
    player = state.players[player_id]
    value = _RESOURCE_BASE_VALUE[resource]
    if _production_pips_by_resource(state, player_id)[resource] <= 0.0:
        value += 0.45

    for cost in (ROAD_COST, SETTLEMENT_COST, CITY_COST, DEV_CARD_COST):
        if resource not in cost or player.resources[resource] >= cost[resource]:
            continue
        missing_total = sum(max(0, amount - player.resources[cost_resource]) for cost_resource, amount in cost.items())
        if missing_total <= 2:
            value += 0.35
    return value


def _production_pips_by_resource(state: GameState, player_id: int) -> dict[Resource, float]:
    production = {resource: 0.0 for resource in Resource}
    player = state.players[player_id]
    for node_id in player.settlements | player.cities:
        multiplier = 2.0 if node_id in player.cities else 1.0
        for resource, pips in _node_pips_by_resource(state, node_id).items():
            production[resource] += multiplier * pips
    return production


# Node pips depend only on the static board layout (hex types and number tokens; the robber
# is not considered), which clones share. Cache per layout, bounded to a few recent boards.
_PIPS_CACHE: dict[int, tuple[Any, dict[int, dict[Resource, float]]]] = {}
_PIPS_CACHE_BOARDS = 8
_PIPS_CACHE_LOCK = threading.Lock()  # admission and eviction are atomic, so the bound holds


def _node_pips_by_resource(state: GameState, node_id: int) -> dict[Resource, float]:
    """Pips per resource around a node (read-only result; cached per board layout)."""
    layout = state.board.hexes
    entry = _PIPS_CACHE.get(id(layout))
    if entry is None or entry[0] is not layout:
        with _PIPS_CACHE_LOCK:
            entry = _PIPS_CACHE.get(id(layout))
            if entry is None or entry[0] is not layout:
                _PIPS_CACHE.pop(id(layout), None)
                while len(_PIPS_CACHE) >= _PIPS_CACHE_BOARDS:
                    _PIPS_CACHE.pop(next(iter(_PIPS_CACHE)))
                entry = (layout, {})
                _PIPS_CACHE[id(layout)] = entry
    node_id = int(node_id)
    cached = entry[1].get(node_id)
    if cached is None:
        cached = entry[1][node_id] = _compute_node_pips(state, node_id)
    return cached


def _compute_node_pips(state: GameState, node_id: int) -> dict[Resource, float]:
    pips: dict[Resource, float] = {}
    for hex_id in state.board.get_hexes_for_node(int(node_id)):
        hex_tile = state.board.hexes[hex_id]
        if hex_tile.number_token is None or hex_tile.hex_type.name not in Resource.__members__:
            continue
        resource = Resource[hex_tile.hex_type.name]
        pips[resource] = pips.get(resource, 0.0) + _PIP_WEIGHTS.get(hex_tile.number_token, 0)
    return pips


def _port_tactical_value(state: GameState, player_id: int, node_id: int, node_pips: dict[Resource, float]) -> float:
    port = state.board.nodes[int(node_id)].port
    if port is None:
        return 0.0

    production = _production_pips_by_resource(state, player_id)
    if port.kind == "generic":
        return 1.1 + 0.03 * (sum(production.values()) + sum(node_pips.values()))

    if port.resource is None:
        return 0.0
    resource_pips = production[port.resource] + node_pips.get(port.resource, 0.0)
    return 1.0 + 0.22 * resource_pips


def _settlement_spots(state: GameState, player_id: int) -> list[int]:
    # Outside setup a site must touch one of the player's roads, so only road endpoints can
    # qualify; checking just those (in board order) gives the same list as scanning every node.
    board = state.board
    endpoints = {node for edge_id in state.players[player_id].roads for node in (board.edges[edge_id].node_a, board.edges[edge_id].node_b)}
    return [
        node_id
        for node_id in board.nodes
        if node_id in endpoints and can_place_settlement(state, node_id, setup=False, player_id=player_id)
    ]


def _buildable_edges(state: GameState, player_id: int) -> list[int]:
    return [
        edge_id
        for edge_id in state.board.edges
        if can_build_road(state, player_id, edge_id)
    ]


def _action_edge_ids(action: Action) -> list[int]:
    if action.action_type == ActionType.PLAY_ROAD_BUILDING:
        return [int(edge_id) for edge_id in action.payload.get("edge_ids", [])[:2]]
    edge_id = action.payload.get("edge_id")
    return [int(edge_id)] if edge_id is not None else []


def _best_road_frontier_target(state: GameState, player_id: int, edge_ids: list[int]) -> float:
    best = _best_open_node_for_edges(state, player_id, edge_ids)
    for edge_id in edge_ids:
        edge = state.board.edges[edge_id]
        for node_id in (edge.node_a, edge.node_b):
            for next_edge_id in state.board.get_edges_for_node(node_id):
                if not can_build_road(state, player_id, next_edge_id):
                    continue
                best = max(best, 0.8 * _best_open_node_for_edges(state, player_id, [next_edge_id]))
    return best


def _best_open_node_for_edges(state: GameState, player_id: int, edge_ids: list[int]) -> float:
    occupied_nodes = state.occupied_nodes()
    best = 0.0
    for edge_id in edge_ids:
        edge = state.board.edges[edge_id]
        for node_id in (edge.node_a, edge.node_b):
            if node_id in occupied_nodes:
                continue
            if any(adjacent in occupied_nodes for adjacent in state.board.get_adjacent_nodes(node_id)):
                continue
            best = max(best, _settlement_tactical_value(state, player_id, node_id))
    return best


def _resource_from_payload(value: Resource | str) -> Resource:
    if isinstance(value, Resource):
        return value
    resource_name = str(value)
    return Resource[resource_name] if resource_name in Resource.__members__ else Resource(resource_name)


def _evaluate_state(state: GameState, player_id: int, weights: EvaluationWeights = DEFAULT_WEIGHTS) -> float:
    player = state.players[player_id]
    opponent_id = state.opponent_id(player_id)
    opponent = state.players[opponent_id]
    score = weights.own_vp * total_vp(state, player_id)
    score += weights.opponent_vp * total_vp(state, opponent_id)
    score += weights.own_resources * player.total_resources()
    score += weights.opponent_resources * opponent.total_resources()
    score += weights.resource_diversity * sum(1 for amount in player.resources.values() if amount > 0)
    score += weights.production * _production_score(state, player_id)
    score += weights.port * _port_score(state, player_id)
    score += weights.expansion * _expansion_count(state, player_id)
    score += weights.road_length * calculate_longest_road(state.board, state, player_id)
    score += weights.own_knights * player.played_knights
    score += weights.opponent_knights * opponent.played_knights
    score += weights.dev_cards * sum(player.dev_cards.values())
    score += weights.new_dev_cards * sum(player.new_dev_cards.values())
    score += weights.visible_vp_deficit * max(0, visible_vp(state, opponent_id) - visible_vp(state, player_id))
    return score


def _action_tactical_value(state: GameState, next_state: GameState, player_id: int, action: Action) -> float:
    player = state.players[player_id]
    next_player = next_state.players[player_id]
    score = _actor_action_tactical_value(state, next_state, player_id, action)

    score += 20.0 * (total_vp(next_state, player_id) - total_vp(state, player_id))
    score += 0.25 * (next_player.total_resources() - player.total_resources())
    return score


def _setup_settlement_score(state: GameState, player_id: int, node_id: int) -> float:
    node_id = int(node_id)
    node_pips = _node_pips_by_resource(state, node_id)
    resource_counts = _node_resource_counts(state, node_id)
    total_pips = sum(node_pips.values())
    diversity = len(node_pips)
    score = 1.25 * total_pips + 1.6 * diversity

    score += sum(0.35 * _RESOURCE_BASE_VALUE[resource] * pips for resource, pips in node_pips.items())
    score += _setup_pair_bonus(node_pips)

    production = _production_pips_by_resource(state, player_id)
    if any(production.values()):
        missing_resources = [resource for resource, pips in node_pips.items() if pips > 0.0 and production[resource] <= 0.0]
        weak_resources = [resource for resource, pips in node_pips.items() if pips > 0.0 and production[resource] < 3.0]
        score += 1.7 * len(missing_resources)
        score += 0.25 * sum(node_pips[resource] for resource in missing_resources)
        score += 0.15 * sum(min(3.0, node_pips[resource]) for resource in weak_resources)
        score -= 0.08 * sum(max(0.0, production[resource] - 7.0) for resource in node_pips)

    if state.setup_step in _SETUP_SECOND_SETTLEMENT_STEPS:
        score += _starting_resource_score(resource_counts)

    return score + _setup_port_score(state, player_id, node_id, node_pips)


def _setup_road_score(state: GameState, player_id: int, edge_id: int) -> float:
    edge_id = int(edge_id)
    pending_node = state.pending_setup_node
    if pending_node is None or edge_id not in state.board.get_edges_for_node(pending_node):
        return _road_tactical_value(state, state, player_id, Action(ActionType.BUILD_ROAD, player_id, {"edge_id": edge_id}))

    next_node = state.board.get_opposite_node(edge_id, pending_node)
    occupied_edges = state.occupied_edges()
    continuation_edges = [
        next_edge_id
        for next_edge_id in state.board.get_edges_for_node(next_node)
        if next_edge_id != edge_id and next_edge_id not in occupied_edges
    ]
    score = 0.35 * len(continuation_edges)
    future_scores: list[float] = []
    for next_edge_id in continuation_edges:
        future_node = state.board.get_opposite_node(next_edge_id, next_node)
        if can_place_settlement(state, future_node, setup=True, player_id=player_id):
            future_scores.append(_setup_settlement_score(state, player_id, future_node))

    future_scores.sort(reverse=True)
    if future_scores:
        score += 0.38 * future_scores[0] + 0.12 * sum(future_scores[1:3]) + 0.55 * len(future_scores)
    else:
        score -= 1.5

    opponent_id = state.opponent_id(player_id)
    occupied_nodes = state.occupied_nodes()
    score -= 0.5 * sum(
        1
        for adjacent_node in state.board.get_adjacent_nodes(next_node)
        if occupied_nodes.get(adjacent_node) == opponent_id
    )
    return score


def _node_resource_counts(state: GameState, node_id: int) -> dict[Resource, int]:
    counts = {resource: 0 for resource in Resource}
    for hex_id in state.board.get_hexes_for_node(int(node_id)):
        hex_tile = state.board.hexes[hex_id]
        if hex_tile.hex_type.name in Resource.__members__:
            counts[Resource[hex_tile.hex_type.name]] += 1
    return counts


def _setup_pair_bonus(node_pips: dict[Resource, float]) -> float:
    score = 0.0
    score += 1.7 if node_pips.get(Resource.LUMBER, 0.0) and node_pips.get(Resource.BRICK, 0.0) else 0.0
    score += 1.4 if node_pips.get(Resource.GRAIN, 0.0) and node_pips.get(Resource.ORE, 0.0) else 0.0
    score += 0.8 if node_pips.get(Resource.GRAIN, 0.0) and node_pips.get(Resource.WOOL, 0.0) else 0.0
    score += 0.12 * min(node_pips.get(Resource.LUMBER, 0.0), node_pips.get(Resource.BRICK, 0.0))
    score += 0.10 * min(node_pips.get(Resource.GRAIN, 0.0), node_pips.get(Resource.ORE, 0.0))
    return score


def _starting_resource_score(resource_counts: dict[Resource, int]) -> float:
    score = sum(_RESOURCE_BASE_VALUE[resource] * count for resource, count in resource_counts.items())
    if resource_counts[Resource.LUMBER] and resource_counts[Resource.BRICK]:
        score += 2.2
    if resource_counts[Resource.GRAIN] and resource_counts[Resource.WOOL]:
        score += 1.0
    if resource_counts[Resource.GRAIN] and resource_counts[Resource.ORE]:
        score += 1.3
    return score


def _setup_port_score(
    state: GameState,
    player_id: int,
    node_id: int,
    node_pips: dict[Resource, float],
) -> float:
    port = state.board.nodes[int(node_id)].port
    if port is None:
        return 0.0

    production = _production_pips_by_resource(state, player_id)
    if port.kind == "generic":
        return 0.65 + 0.03 * (sum(production.values()) + sum(node_pips.values()))

    if port.resource is None:
        return 0.0
    resource_pips = production[port.resource] + node_pips.get(port.resource, 0.0)
    if resource_pips <= 0.0:
        return -0.35
    return 0.35 + min(2.0, 0.23 * resource_pips)


def _production_score(state: GameState, player_id: int) -> float:
    score = 0.0
    player = state.players[player_id]
    for node_id in player.settlements | player.cities:
        multiplier = 2 if node_id in player.cities else 1
        score += multiplier * _node_score(state, node_id)
        for hex_id in state.board.get_hexes_for_node(node_id):
            hex_tile = state.board.hexes[hex_id]
            if hex_tile.hex_type.name in {"ORE", "GRAIN"} and hex_tile.number_token is not None:
                score += multiplier * _PIP_WEIGHTS.get(hex_tile.number_token, 0) * 0.25
    return score


def _node_score(state: GameState, node_id: int) -> float:
    score = 0.0
    resources: set[str] = set()
    for hex_id in state.board.get_hexes_for_node(node_id):
        hex_tile = state.board.hexes[hex_id]
        if hex_tile.number_token is None:
            continue
        score += _PIP_WEIGHTS.get(hex_tile.number_token, 0)
        resources.add(hex_tile.hex_type.name)
    port = state.board.nodes[node_id].port
    if port is not None:
        score += 1.5 if port.kind == "generic" else 2.0
    return score + 0.5 * len(resources)


def _port_score(state: GameState, player_id: int) -> float:
    score = 0.0
    for resource in Resource:
        ratio = maritime_trade_ratio(state, player_id, resource)
        if ratio == 2:
            score += 2.0
        elif ratio == 3:
            score += 0.8
    return score


def _expansion_count(state: GameState, player_id: int) -> int:
    return len(_settlement_spots(state, player_id))


def _robber_score(state: GameState, player_id: int, hex_id: int, target_player: int | str | None = None) -> float:
    opponent_id = state.opponent_id(player_id)
    hex_tile = state.board.hexes[int(hex_id)]
    pips = _PIP_WEIGHTS.get(hex_tile.number_token or 0, 0)
    opponent_blocked = 0.0
    own_blocked = 0.0
    for node_id in state.board.get_nodes_for_hex(hex_id):
        if node_id in state.players[opponent_id].settlements:
            opponent_blocked += pips
        if node_id in state.players[opponent_id].cities:
            opponent_blocked += 2.0 * pips
        if node_id in state.players[player_id].settlements:
            own_blocked += pips
        if node_id in state.players[player_id].cities:
            own_blocked += 2.0 * pips
    return opponent_blocked - 0.85 * own_blocked + _robber_steal_potential(state, player_id, int(hex_id), target_player)


def _robber_steal_potential(state: GameState, player_id: int, hex_id: int, target_player: int | str | None = None) -> float:
    if target_player is not None:
        return _expected_steal_value(state, player_id, int(target_player))

    occupied_nodes = state.occupied_nodes()
    targets = {
        owner
        for node_id in state.board.get_nodes_for_hex(hex_id)
        if (owner := occupied_nodes.get(node_id)) is not None and owner != player_id
    }
    return max((_expected_steal_value(state, player_id, target) for target in targets), default=0.0)


def _expected_steal_value(state: GameState, player_id: int, target_player: int) -> float:
    if target_player == player_id:
        return 0.0
    target = state.players[target_player]
    hand_size = target.total_resources()
    if hand_size <= 0:
        return 0.0
    expected_resource = sum(
        amount * _resource_need_value(state, player_id, resource) / hand_size
        for resource, amount in target.resources.items()
    )
    return 1.0 + expected_resource + min(hand_size, 8) * 0.05


_DISCARD_RESOURCE_COST = {"LUMBER": 0, "BRICK": 1, "WOOL": 2, "GRAIN": 3, "ORE": 4}


def _discard_cost(action: Action) -> int:
    """How much a discard gives up under the cheap discard rule (lower is better)."""
    return sum(_DISCARD_RESOURCE_COST[resource] * count for resource, count in action.payload["resources"].items())


def _discard_key(state: GameState, actor: int) -> Callable[[Action], float]:
    if not _HEURISTIC_OPTIONS.get().discard:
        return _discard_cost
    score = discard_scorer(state, actor, _production_pips_by_resource(state, actor))
    return lambda action: -score(action)


def _least_valuable_discard(
    legal_actions: Iterable[Action], state: GameState | None = None, actor: int | None = None
) -> Action | None:
    """The first cheapest discard under the active policy, with deadline checks.

    Returns None only for an empty iterable (a list from ``get_legal_actions`` never is).
    """
    best, best_cost = None, None
    cost_key = _discard_key(state, actor) if state is not None and actor is not None else _discard_cost
    for index, action in enumerate(legal_actions):
        if index % _DEADLINE_CHECK_STRIDE == 0:
            _check_deadline()
        cost = cost_key(action)
        if best_cost is None or cost < best_cost:
            best, best_cost = action, cost
    return best
