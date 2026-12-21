"""Agent protocol and versioned registry spec."""

from __future__ import annotations

import hashlib
import json
import random
import re
import threading
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
from functools import cached_property, partial
from inspect import signature
from time import perf_counter
from types import MappingProxyType
from typing import Any, Protocol, TypedDict

from catan_bots import EvaluationWeights, MCTSBot, ValueNetwork, create_bot, load_value_network
from catan_bots.mcts_bot import DEFAULT_WEIGHTS, _action_tactical_value, _evaluate_state, _least_valuable_discard
from catan_bots.mcts_bot import DEADLINE_MARGIN_VERSION, DeadlineMargin
from catan_bots.search.heuristic import DEFAULT_HEURISTIC_OPTIONS
from catan_bots.search.lookahead import DEFAULT_BRANCH_LIMIT, LookaheadBot
from catan_engine.actions import Action, Phase
from catan_engine.observation import Observation, determinize
from catan_engine.rules import apply_action
from catan_engine.state import GameState

AGENT_REGISTRY_VERSION = 8
# v7 pilot specs take exactly ckpt=PATH. Identity binds the verified weight
# digest and the effective agent configuration, independent of file location.
CYCLE_AGENTS = ("cycle-pure", "cycle-blend", "cycle-prior")
# Additive trusted-only specs. The v8 digest already binds names and settings.
TEMPERED_AGENTS = ("tempered-pure", "tempered-blend", "tempered-prior")
PILOT_AGENTS = ("policy", "value", "blend", "prior-mcts") + CYCLE_AGENTS + TEMPERED_AGENTS
_IDENTIFIER = re.compile(r"[a-z][a-z0-9_-]*")
_HEURISTIC_OPTIONS = {"it": "iterations", "d": "rollout_depth", "b": "branch_limit"}
_HEURISTIC_FLAGS = ("discard", "roads", "chance", "widen")
# Also consumed by the web catalog. Never advertise local file specs there.
_AGENT_NAMES = ("random", "greedy", "heuristic", "legacy", "mcts", "optimal", "nn", "lookahead1", "lookahead2")


class AgentIdentity(TypedDict):
    """JSON-serializable identity for the settings and model pinned to an agent.

    model_digest hashes the registry version, effective weights, network, and
    resolved heuristic options as canonical JSON. Agents without a model use None.
    """

    registry_version: int
    name: str
    spec: str
    config: dict[str, Any]
    model_digest: str | None


DECISION_TELEMETRY_VERSION = 4


class RootChildVisits(TypedDict):
    """One root candidate of a search decision: how often the search visited it, its root
    prior and (v3) the search's value estimate of it."""

    action: dict[str, Any]  # canonical Action.to_dict() (v3; v2 could carry a raw Year of Plenty pair)
    visits: int
    prior: float  # v3
    search_estimate: float | None  # v3


class DecisionTelemetry(TypedDict, total=False):
    """Keys an agent's ``last_decision_info()`` may report (DECISION_TELEMETRY_VERSION 4).

    All keys are optional and values must be JSON-serializable. Runners act on one key:

    proven_win: True only when the returned action wins the game immediately whatever
        any chance resolution turns out to be (the searching agent proved it without
        reading hidden information). A runner may keep such an action even if it arrives
        after the deadline, but only after verifying on the true state that every
        possible chance outcome wins for the acting seat; it never trusts the claim.

    Purely informational keys include policy_distribution (action label -> probability),
    phase, mode, elapsed_s, budget_s, overshoot_s and iterations.

    Version 2 adds tree-search shape, reported only for decisions that ran a search:
    root_child_visits (each root candidate's search visits, static pseudo-visits
    excluded; distinct from the ML recorder's sparse ``root_visits`` target map),
    root_coverage (fraction of root candidates visited at least once), max_depth and
    mean_depth (decision plies from the root to the node each iteration's rollout or
    evaluation started from; a chance outcome is not a ply of its own).

    Version 3 gives each root_child_visits entry a canonical action, the search's root
    ``prior`` (Dirichlet noise included when enabled) and ``search_estimate``: the mean
    value of that candidate for the acting seat in [0, 1], counting a MAIN-phase static
    preview as one pseudo-visit, or None when it was neither visited nor evaluated. It is
    an uncalibrated search estimate, not a win probability. It also lists
    stopped_by_deadline (the deadline cut the search short). The snapshot an agent
    returns is its own copy of the last decision made on the calling thread: later
    decisions, concurrent calls on other threads, other agents and other games never change
    it. If reading a decision's telemetry fails, the decision stands and
    ``last_decision_info()`` raises (runners record a ``telemetry_error``).

    Version 4 adds optional per-slot iteration counts, usable root count, the
    indices of slots restarted after repeated misses, and parallel_fallback.
    A static preview is usable even with zero iterations. Older snapshots lack
    these guarantees and must be rejected for parallel fallback audits.
    """

    proven_win: bool
    policy_distribution: dict[str, float]
    phase: str
    mode: str
    elapsed_s: float
    budget_s: float | None
    overshoot_s: float | None
    iterations: int
    worker_iterations: list[int | None]  # slot order, None for a missing search
    workers_returned: int
    parallel_fallback: bool  # no usable root, independent of runner deadline substitution
    workers_restarted: list[int]  # zero-based slots replaced after this search
    stopped_by_deadline: bool
    root_child_visits: list[RootChildVisits]
    root_coverage: float
    max_depth: int
    mean_depth: float


class Agent(Protocol):
    """A player that selects one of the runner's legal actions."""

    @property
    def name(self) -> str: ...

    @property
    def requested_spec(self) -> str:
        """The exact factory input, separate from the canonical identity."""
        ...

    @property
    def config(self) -> dict[str, Any]: ...

    def describe(self) -> AgentIdentity: ...

    def choose_action(
        self,
        observation: dict,
        legal_actions: list[Action],
        rng: random.Random,
        *,
        deadline: float | None = None,
    ) -> Action:
        """Choose from a nonempty legal list using the supplied RNG without mutating game state.

        The optional deadline is an absolute time.perf_counter() value in seconds.
        Callers provide the acting seat's observation and own the actions.
        The frozen legacy adapter also receives a private state snapshot.
        """
        ...

    def last_decision_info(self) -> dict | None:
        """Return optional JSON-serializable information (DecisionTelemetry) about the last
        decision made on the calling thread. May raise if that telemetry is unavailable."""
        return None

    def reset(self, seat: int) -> None:
        """Optionally clear per-game state before play in the given seat."""


@dataclass(frozen=True)
class AgentSpec:
    """Parsed name and string options. str(spec) produces a canonical spec."""

    name: str
    options: Mapping[str, str]

    def __post_init__(self) -> None:
        object.__setattr__(self, "options", MappingProxyType(dict(self.options)))

    def __str__(self) -> str:
        if not self.options:
            return self.name
        options = ",".join(f"{key}={value}" for key, value in sorted(self.options.items()))
        return f"{self.name}:{options}"


@dataclass(frozen=True)
class SearchOptions:
    """Match-pinned root exploration settings for trainer self-play."""

    root_temperature: float = 0.0
    temperature_turns: int | None = None
    root_dirichlet_alpha: float = 0.3
    root_dirichlet_epsilon: float = 0.0


_OVERRIDE_VALUE = re.compile(r"-?(0|[1-9][0-9]?)(\.[0-9]{1,3})?")


def _tempered_overrides(options: dict[str, str]) -> dict:
    """Parse leaf=W and hw_FIELD=X for trusted style experiments (P5.3)."""
    overrides: dict = {}
    fields = set(EvaluationWeights.__dataclass_fields__)
    for key, raw in options.items():
        if key != "leaf" and not key.startswith("hw_"):
            continue
        if not _OVERRIDE_VALUE.fullmatch(raw):
            raise ValueError(f"invalid {key}")
        value = float(raw)
        if key == "leaf":
            if not 0 < value <= 1 or value == .5:
                raise ValueError("leaf must be in (0, 1] and differ from the default 0.5")
            overrides["leaf"] = value
        elif key[3:] in fields:
            if value == getattr(EvaluationWeights(), key[3:]):
                raise ValueError(f"{key} equals the default weight")
            overrides.setdefault("weights", {})[key[3:]] = value
        else:
            raise ValueError(f"unknown heuristic weight: {key[3:]}")
    return overrides


def parse_spec(spec: str) -> AgentSpec:
    """Parse name[:k=v,k=v]. Names and keys are case-insensitive.

    Values are case-sensitive and may contain colons and equals signs. Commas
    delimit options and cannot occur in a value. The factory validates which
    names and options it supports.
    """
    if not isinstance(spec, str):
        raise TypeError(f"agent spec must be a string, got {type(spec).__name__}")
    name, separator, option_text = spec.partition(":")
    name = name.strip().lower()
    if not _IDENTIFIER.fullmatch(name):
        raise ValueError(f"invalid agent name: {name!r}")

    options: dict[str, str] = {}
    if separator:
        for option in option_text.split(","):
            key, equals, value = option.partition("=")
            key = key.strip().lower()
            value = value.strip()
            if not equals or not _IDENTIFIER.fullmatch(key) or not value:
                raise ValueError(f"invalid agent option: {option!r}; expected key=value")
            if key in options:
                raise ValueError(f"duplicate agent option: {key}")
            options[key] = value
    return AgentSpec(name, options)


def create_agent(
    spec: str,
    *,
    weights: EvaluationWeights | None = None,
    value_network: ValueNetwork | None = None,
    search_options: SearchOptions | None = None,
    pin_value_network: bool = True,
    reload: bool = False,
    allow_local_checkpoints: bool = False,
) -> Agent:
    """Build an agent from a spec, pinning its config and model at creation.

    Greedy and lookahead accept custom heuristic weights. Lookahead2 accepts
    a positive branch limit (b). Heuristic and MCTS search accept
    custom weights and an explicit value network. Both specs support discard,
    roads, chance and widen overrides (0 or 1). Without a network override,
    heuristic uses weights only and MCTS loads the serving checkpoint, if any.
    Trainers can borrow an in-memory network held constant for a whole match
    with pin_value_network=False. Only local serving opts into reload.
    Trusted mcts and tempered-blend specs may add margin_ms for timed search.
    Trusted tempered-blend also accepts hidden=ensemble-v1 or hidden=ismcts-v1.
    Only the latter accepts workers=1..12 for root-parallel search.
    Trusted tempered-blend also accepts leaf=W (NN share of the leaf value,
    0 < W <= 1) and hw_FIELD=X overrides of the heuristic EvaluationWeights.
    Overrides appear in the resolved config, so the default identity is unchanged.
    Only trusted local callers may opt into file-backed pilot specs or
    the external Catanatron process via allow_local_checkpoints. Never
    enable allow_local_checkpoints for a spec taken from an HTTP request.
    """
    parsed = parse_spec(spec)
    name = parsed.name
    if name == "catanatron" and allow_local_checkpoints:
        # Same trusted boundary as local checkpoints. HTTP specs cannot launch processes.
        from catan_eval.external import BridgeAgent

        if weights is not None or value_network is not None or search_options is not None or reload:
            raise ValueError("catanatron does not accept model overrides or search options")
        return BridgeAgent(spec, parsed)
    names = _AGENT_NAMES + PILOT_AGENTS if allow_local_checkpoints else _AGENT_NAMES
    if name not in names:
        raise ValueError(f"unknown agent: {name}; valid names: {', '.join(names)}")
    if name == "nn":
        raise NotImplementedError("nn agent specs are reserved for the T4.x neural tasks")
    if reload and (name not in {"mcts", "optimal"} or value_network is not None):
        raise ValueError("reload requires mcts or optimal without a network override")
    if search_options is not None and name not in {"heuristic", "mcts", "optimal"}:
        raise ValueError(f"{name} does not accept search options")
    margin = None
    if allow_local_checkpoints and name in ("mcts", "tempered-blend") and "margin_ms" in parsed.options:
        raw = parsed.options["margin_ms"]
        if not re.fullmatch(r"[1-9][0-9]{0,4}", raw):
            raise ValueError("invalid margin_ms")
        margin = DeadlineMargin(int(raw))
    if name in PILOT_AGENTS:
        expected = {"ckpt", "margin_ms"} if margin else {"ckpt"}
        hidden = parsed.options.get("hidden") if name == "tempered-blend" else None
        if hidden is not None:
            from catan_bots.search.hidden import OPTIONS, variant

            if hidden not in OPTIONS:
                raise ValueError("unknown hidden search version")
            expected.add("hidden")
        workers = parsed.options.get("workers")
        if workers is not None:
            if hidden != "ismcts-v1" or not re.fullmatch(r"[1-9]|1[0-2]", workers):
                raise ValueError("workers requires hidden=ismcts-v1 and an integer from 1 to 12")
            expected.add("workers")
        overrides = _tempered_overrides(parsed.options) if name == "tempered-blend" else {}
        expected |= {key for key in parsed.options if key == "leaf" or key.startswith("hw_")} if overrides else set()
        if set(parsed.options) != expected or weights is not None or value_network is not None:
            raise ValueError(f"{name} requires only ckpt=PATH and no model overrides")
        # Keep Torch optional for all existing agents.
        if name in CYCLE_AGENTS + TEMPERED_AGENTS:
            from catan_ml.leaf import load_search as load
        else:
            from catan_ml.pilot_agents import load_pilot as load

        player, settings = load(name, parsed.options["ckpt"], **({"overrides": overrides} if overrides else {}))
        if hidden is not None:
            player = variant(player, hidden)
            settings["hidden"] = hidden
        if workers is not None:
            from catan_bots.search.parallel import PARALLEL_VERSION, ParallelSearch

            child = AgentSpec(name, {k: v for k, v in parsed.options.items() if k != "workers"})
            player.parallel = ParallelSearch(int(workers), str(child), settings["manifest"])
            settings.update(workers=int(workers), parallel_version=PARALLEL_VERSION)
        bot = player if isinstance(player, MCTSBot) else None
        if bot is not None:
            bot.deadline_margin = margin
            settings.update(_search_agent(name, spec, bot).config)
            player = partial(_choose_sampled_search, bot.choose_action)
        digest = _digest({"registry_version": AGENT_REGISTRY_VERSION, "name": name, "config": settings})
        return _RegisteredAgent(name, spec, str(parsed), settings, player, _model_digest=digest,
                                _search_bot=bot, _forwards_deadline=True,
                                _handles_expired_deadline=settings.get("workers", 1) > 1)
    exploration = asdict(search_options) if search_options is not None else {}
    if name in {"heuristic", "mcts", "optimal"}:
        settings = {}
        flags = {}
        for key, value in parsed.options.items():
            if key == "margin_ms" and margin:
                settings["deadline_margin"] = margin
                continue
            if key in _HEURISTIC_FLAGS:
                if value not in {"0", "1"}:
                    raise ValueError(f"heuristic option {key} must be 0 or 1")
                flags[key] = value == "1"
                continue
            if name != "heuristic":
                raise ValueError(f"unknown {name} option: {key}; expected {', '.join(_HEURISTIC_FLAGS)}")
            if key not in _HEURISTIC_OPTIONS:
                raise ValueError(f"unknown heuristic option: {key}; expected it, d, b, {', '.join(_HEURISTIC_FLAGS)}")
            if not value.isascii() or not value.isdecimal() or int(value) < 1:
                raise ValueError(f"heuristic option {key} must be a positive integer")
            settings[_HEURISTIC_OPTIONS[key]] = int(value)
        if flags:
            settings["heuristic_options"] = replace(DEFAULT_HEURISTIC_OPTIONS, **flags)
        network = value_network
        if network is not None and pin_value_network:
            network = _snapshot_network(network)
        elif network is None and name != "heuristic" and not reload:
            network = load_value_network(require_serving_ready=True)
        bot = MCTSBot(use_value_network=reload, weights=weights, value_network=network, **settings, **exploration)
        return _search_agent("heuristic" if name == "heuristic" else "mcts", spec, bot, reload=reload)
    if name in {"lookahead1", "lookahead2"}:
        return _lookahead_agent(parsed, spec, weights, value_network)
    if parsed.options:
        raise ValueError(f"agent {name} does not accept options")
    if name == "random":
        if weights is not None or value_network is not None:
            raise ValueError("random does not accept model overrides")
        return _RegisteredAgent(name, spec, str(parsed), {}, _choose_random)
    if name == "greedy":
        if value_network is not None:
            raise ValueError("greedy does not accept a value network override")
        effective_weights = weights or DEFAULT_WEIGHTS
        settings = {"weights": effective_weights.to_dict()}
        return _RegisteredAgent(
            name,
            spec,
            str(parsed),
            settings,
            partial(_choose_greedy, weights=effective_weights),
            _model_digest=_model_digest(settings["weights"], None),
        )
    if name == "legacy":
        if weights is not None or value_network is not None:
            raise ValueError("legacy does not accept model overrides")
        try:
            bot = create_bot("legacy")
        except ValueError as exc:
            raise ValueError("legacy agent is unavailable; it requires the frozen T0.3 bot") from exc
        return _search_agent("legacy", spec, bot)


@dataclass
class _RegisteredAgent:
    name: str
    requested_spec: str
    _spec: str
    _config: dict[str, Any]
    _choose: Callable[..., Action]
    _model_digest: str | None = None
    _search_bot: Any = None
    _forwards_deadline: bool = False
    _handles_expired_deadline: bool = False
    _reload: bool = False
    # This agent's own copy of each thread's last decision telemetry (or the error reading
    # it), taken when the decision returns (T3.6).
    _slot: threading.local = field(default_factory=threading.local, repr=False, compare=False)
    # Serializes decide-and-snapshot for bots without per-thread telemetry (frozen legacy).
    _serial: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def _network_identity(self) -> tuple[str | None, str | None]:
        network = self._search_bot.value_network
        data = network.to_dict() if network is not None else None
        digest = _digest(data) if data is not None else None
        return digest, _model_digest(self._config["weights"], data, self._config.get("heuristic_options"))

    @cached_property
    def _pinned_network_identity(self) -> tuple[str | None, str | None]:
        return self._network_identity()

    @property
    def config(self) -> dict[str, Any]:
        config = deepcopy(self._config)
        if self._search_bot is not None:
            digest, _ = self._network_identity() if self._reload else self._pinned_network_identity
            config["value_network_digest"] = digest
            config["use_value_network"] = digest is not None
        return config

    def describe(self) -> AgentIdentity:
        model_digest = self._model_digest
        if self._search_bot is not None and model_digest is None:
            _, model_digest = self._network_identity() if self._reload else self._pinned_network_identity
        return {
            "registry_version": AGENT_REGISTRY_VERSION,
            "name": self.name,
            "spec": self._spec,
            "config": self.config,
            "model_digest": model_digest,
        }

    def choose_action(
        self,
        observation: dict,
        legal_actions: list[Action],
        rng: random.Random,
        *,
        deadline: float | None = None,
    ) -> Action:
        self._store(None, None)
        if deadline is not None and not self._handles_expired_deadline and perf_counter() >= deadline:
            return legal_actions[0]
        if self._search_bot is not None and not isinstance(self._search_bot, MCTSBot):
            # The frozen legacy bot keeps its policy in instance attributes: decide and read
            # them under one lock so a concurrent call can't swap them.
            with self._serial:
                action = self._call(observation, legal_actions, rng, deadline)
                self._capture()
        else:
            action = self._call(observation, legal_actions, rng, deadline)
            self._capture()
        return action

    def last_decision_info(self) -> dict | None:
        """This thread's last decision telemetry, as a fresh copy (callers may mutate it).

        Raises RuntimeError if reading it failed when the decision returned; the decision
        itself still stands (runners record a telemetry_error)."""
        error = getattr(self._slot, "error", None)
        if error is not None:
            raise RuntimeError(f"decision telemetry unavailable: {type(error).__name__}: {error}") from error
        info = getattr(self._slot, "info", None)
        return deepcopy(info) if info is not None else None

    def reset(self, seat: int) -> None:
        self._store(None, None)

    def warm(self, timeout: float = 120.) -> None:
        """Wait for parallel workers before starting a move clock. Safe to repeat."""
        parallel = getattr(self._search_bot, "parallel", None)
        if parallel is not None:
            parallel.warm(timeout)

    def close(self) -> None:
        close = getattr(self._search_bot, "close", None)
        if close is not None:
            close()

    def _call(self, observation: dict, legal_actions: list[Action], rng: random.Random, deadline: float | None) -> Action:
        if deadline is not None and self._forwards_deadline:
            return self._choose(observation, legal_actions, rng, deadline=deadline)
        return self._choose(observation, legal_actions, rng)

    def _capture(self) -> None:
        """Snapshot the decision's telemetry; a failure is kept for last_decision_info()
        and never costs the chosen action."""
        try:
            info, error = self._snapshot_info(), None
        except Exception as exc:
            info, error = None, exc
        self._store(info, error)

    def _store(self, info: dict | None, error: Exception | None) -> None:
        self._slot.info, self._slot.error = info, error

    def _snapshot_info(self) -> dict | None:
        """Copy the bot's telemetry for the decision that just returned (T3.6).

        Read once, right after the call, so nothing the bot does later (another game's
        decision, a reset) can change what this decision reports. The current bot
        publishes one copied snapshot; only the frozen legacy bot still keeps its policy in
        a mutable attribute, which is copied here and never cleared on the bot.
        """
        if self._search_bot is None:
            return None
        read_info = getattr(self._search_bot, "last_decision_info", None)
        info = deepcopy(read_info() or {}) if read_info is not None else {}
        # A clock can expire before dispatch, even before determinization.
        # Preserve the audit signal without inventing worker iteration counts.
        if (self._config.get("workers", 1) > 1 and info.get("stopped_by_deadline")
                and "worker_iterations" not in info):
            info["parallel_fallback"] = True
        if "policy_distribution" in info:
            # One snapshot from the bot: timing and policy of the same decision.
            if info["policy_distribution"] is None:
                del info["policy_distribution"]
        elif (legacy_policy := getattr(self._search_bot, "last_policy_distribution", None)) is not None:
            info["policy_distribution"] = dict(legacy_policy)
        return info or None

def _choose_random(observation: dict, legal_actions: list[Action], rng: random.Random) -> Action:
    return rng.choice(legal_actions)


def _require_seat_observation(observation: dict) -> None:
    missing = Observation.__required_keys__ - observation.keys()
    if missing:
        fields = ", ".join(sorted(missing))
        raise ValueError(
            f"Agent previews require a seat observation from create_observation. Missing fields: {fields}"
        )


def _sample_world(observation: dict, rng: random.Random) -> GameState:
    _require_seat_observation(observation)
    return determinize(observation, rng)


def _choose_greedy(
    observation: dict, legal_actions: list[Action], rng: random.Random, *, weights: EvaluationWeights
) -> Action:
    phase = observation.get("phase")
    if len(legal_actions) == 1 or phase == Phase.ROLL.name:
        return legal_actions[0]
    if phase == Phase.DISCARD.name:
        return _least_valuable_discard(legal_actions)

    # Sample a fresh world per decision and give each candidate the same preview RNG state.
    trial_rng = random.Random(rng.getrandbits(128))
    state = _sample_world(observation, trial_rng)
    player_id = observation["player_id"]
    trial_state = trial_rng.getstate()

    def score(action: Action) -> float:
        trial_rng.setstate(trial_state)
        successor = apply_action(state, action, trial_rng)
        return _evaluate_state(successor, player_id, weights) + _action_tactical_value(
            state, successor, player_id, action
        )

    return max(legal_actions, key=score)


def _choose_sampled_search(
    choose: Callable[..., Action], observation: dict, legal_actions: list[Action], rng: random.Random, **kwargs: Any
) -> Action:
    # The search bot decides from the seat observation and determinizes it itself
    # (search T2.5), so pass the observation through with no state attached and leave
    # the agent RNG to the bot.
    search_observation = {key: value for key, value in observation.items() if key not in {"_state", "state"}}
    if len(legal_actions) > 1:
        _require_seat_observation(search_observation)
    return choose(search_observation, legal_actions, rng, **kwargs)


def _choose_legacy(
    choose: Callable[..., Action], observation: dict, legal_actions: list[Action], rng: random.Random, **kwargs: Any
) -> Action:
    if observation.get("_state") is None:
        raise ValueError(
            "Frozen legacy requires a private _state snapshot. Pass create_agent('legacy') directly to play_game."
        )
    return choose(observation, legal_actions, rng, **kwargs)


def _snapshot_network(network: ValueNetwork | None) -> ValueNetwork | None:
    return ValueNetwork.from_dict(network.to_dict()) if network is not None else None


def _digest(data: dict) -> str:
    payload = json.dumps(data, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _model_digest(weights: dict, network: dict | None, heuristic_options: dict | None = None) -> str:
    return _digest({
        "registry_version": AGENT_REGISTRY_VERSION,
        "weights": weights,
        "value_network": network,
        "heuristic_options": heuristic_options,
    })


def _lookahead_agent(
    parsed: AgentSpec, requested_spec: str, weights: EvaluationWeights | None, network: ValueNetwork | None
) -> Agent:
    name = parsed.name
    if network is not None:
        raise ValueError(f"{name} does not accept a value network override")
    branch_limit = None
    options = {}
    if name == "lookahead2":
        if parsed.options.keys() - {"b"}:
            raise ValueError("unknown lookahead2 option; expected b")
        branch = parsed.options.get("b", str(DEFAULT_BRANCH_LIMIT))
        if not branch.isascii() or not branch.isdecimal() or int(branch) < 1:
            raise ValueError("lookahead2 option b must be a positive integer")
        branch_limit = int(branch)
        options["b"] = str(branch_limit)
    elif parsed.options:
        raise ValueError(f"agent {name} does not accept options")
    bot = LookaheadBot(branch_limit=branch_limit, weights=weights or DEFAULT_WEIGHTS)
    resolved = {"plies": 1 if branch_limit is None else 2, "branch_limit": branch_limit}
    settings = {"weights": bot.weights.to_dict(), **resolved}
    return _RegisteredAgent(
        name,
        requested_spec,
        str(AgentSpec(name, options)),
        settings,
        bot.choose_action,
        _model_digest=_model_digest(settings["weights"], None, resolved),
        _forwards_deadline=True,
        _handles_expired_deadline=True,
    )


def _search_agent(name: str, requested_spec: str, bot: Any, *, reload: bool = False) -> Agent:
    """Adapt the shared settings of the current and frozen MCTS bots."""
    settings = {
        "iterations": bot.iterations,
        "rollout_depth": bot.rollout_depth,
        "branch_limit": bot.branch_limit,
        "exploration": bot.exploration,
        "root_temperature": bot.root_temperature,
        "temperature_turns": bot.temperature_turns,
        "root_dirichlet_alpha": bot.root_dirichlet_alpha,
        "root_dirichlet_epsilon": bot.root_dirichlet_epsilon,
        "weights": bot.weights.to_dict(),
        "reload": reload,
    }
    options = (
        {key: str(settings[field]) for key, field in _HEURISTIC_OPTIONS.items()}
        if name == "heuristic"
        else {}
    )
    if getattr(bot, "deadline_margin", None) is not None:
        settings.update(margin_ms=bot.deadline_margin.ms, margin_version=DEADLINE_MARGIN_VERSION)
        options["margin_ms"] = str(bot.deadline_margin.ms)
    if getattr(bot, "first_visit_main", False):
        from catan_bots.mcts_bot import FIRST_VISIT_VERSION

        settings.update(first_visit_main=True, first_visit_version=FIRST_VISIT_VERSION)
    if name != "legacy":
        flags = asdict(bot.heuristic_options)
        settings["heuristic_options"] = flags
        options.update({key: str(int(enabled)) for key, enabled in flags.items()})
    spec = str(AgentSpec(name, options))
    adapter = _choose_legacy if name == "legacy" else _choose_sampled_search
    return _RegisteredAgent(
        name,
        requested_spec,
        spec,
        settings,
        partial(adapter, bot.choose_action),
        _search_bot=bot,
        _forwards_deadline="deadline" in signature(bot.choose_action).parameters,
        _reload=reload,
    )
