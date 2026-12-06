"""Agent protocol and versioned registry spec."""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import asdict, dataclass
from functools import partial
from time import monotonic
from types import MappingProxyType
from typing import Any, Protocol, TypedDict

from catan_bots import EvaluationWeights, MCTSBot, ValueNetwork, create_bot, load_value_network
from catan_bots.mcts_bot import DEFAULT_WEIGHTS, _action_tactical_value, _evaluate_state, _least_valuable_discard
from catan_engine.actions import Action, Phase
from catan_engine.rules import apply_action

AGENT_REGISTRY_VERSION = 1
_IDENTIFIER = re.compile(r"[a-z][a-z0-9_-]*")
_HEURISTIC_OPTIONS = {"it": "iterations", "d": "rollout_depth", "b": "branch_limit"}
_AGENT_NAMES = ("random", "greedy", "heuristic", "legacy", "mcts", "optimal", "nn")


class AgentIdentity(TypedDict):
    """JSON-serializable identity for the settings and model pinned to an agent.

    model_digest hashes the canonical JSON of the effective weights and network.
    Agents without either use None.
    """

    registry_version: int
    name: str
    spec: str
    config: dict[str, Any]
    model_digest: str | None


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

        The optional deadline is an absolute monotonic time in seconds.
        Until T2.3/T2.5, state-based agents may use the simulator's private
        observation["_state"] field. Callers own the observation and actions.
        """
        ...

    def last_decision_info(self) -> dict | None:
        """Return optional JSON-serializable information about the last decision."""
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
) -> Agent:
    """Build an agent from a spec, pinning its config and model at creation.

    Greedy accepts custom heuristic weights. Heuristic and MCTS search accept
    custom weights and an explicit value network. Without a network override,
    heuristic uses weights only and MCTS loads the serving checkpoint, if any.
    """
    parsed = parse_spec(spec)
    name = parsed.name
    if name not in _AGENT_NAMES:
        raise ValueError(f"unknown agent: {name}; valid names: {', '.join(_AGENT_NAMES)}")
    if name == "nn":
        raise NotImplementedError("nn agent specs are reserved for the T4.x neural tasks")
    if search_options is not None and name not in {"heuristic", "mcts", "optimal"}:
        raise ValueError(f"{name} does not accept search options")
    exploration = asdict(search_options) if search_options is not None else {}
    if name == "heuristic":
        settings = {}
        for key, value in parsed.options.items():
            if key not in _HEURISTIC_OPTIONS:
                raise ValueError(f"unknown heuristic option: {key}; expected it, d, or b")
            if not value.isascii() or not value.isdecimal() or int(value) < 1:
                raise ValueError(f"heuristic option {key} must be a positive integer")
            settings[_HEURISTIC_OPTIONS[key]] = int(value)
        network = _snapshot_network(value_network)
        bot = MCTSBot(use_value_network=False, weights=weights, value_network=network, **settings, **exploration)
        return _search_agent("heuristic", spec, bot)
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

    # Match the default MCTSBot's checkpoint selection at construction time.
    # Passing the snapshot explicitly disables checkpoint refresh during play.
    network = (
        _snapshot_network(value_network)
        if value_network is not None
        else load_value_network(require_serving_ready=True)
    )
    bot = MCTSBot(weights=weights, value_network=network, use_value_network=False, **exploration)
    return _search_agent("mcts", spec, bot)


@dataclass(frozen=True)
class _RegisteredAgent:
    name: str
    requested_spec: str
    _spec: str
    _config: dict[str, Any]
    _choose: Callable[[dict, list[Action], random.Random], Action]
    _model_digest: str | None = None
    _search_bot: Any = None

    @property
    def config(self) -> dict[str, Any]:
        return deepcopy(self._config)

    def describe(self) -> AgentIdentity:
        return {
            "registry_version": AGENT_REGISTRY_VERSION,
            "name": self.name,
            "spec": self._spec,
            "config": self.config,
            "model_digest": self._model_digest,
        }

    def choose_action(
        self,
        observation: dict,
        legal_actions: list[Action],
        rng: random.Random,
        *,
        deadline: float | None = None,
    ) -> Action:
        if deadline is not None and monotonic() >= deadline:
            self._clear_policy()
            return legal_actions[0]
        return self._choose(observation, legal_actions, rng)

    def last_decision_info(self) -> dict | None:
        if self._search_bot is None or self._search_bot.last_policy_distribution is None:
            return None
        return {"policy_distribution": dict(self._search_bot.last_policy_distribution)}

    def reset(self, seat: int) -> None:
        self._clear_policy()

    def _clear_policy(self) -> None:
        if self._search_bot is not None:
            self._search_bot.last_policy_target = None
            self._search_bot.last_policy_distribution = None

def _choose_random(observation: dict, legal_actions: list[Action], rng: random.Random) -> Action:
    return rng.choice(legal_actions)


def _choose_greedy(
    observation: dict, legal_actions: list[Action], rng: random.Random, *, weights: EvaluationWeights
) -> Action:
    state = observation.get("_state")
    phase = state.phase if state is not None else observation.get("phase")
    if len(legal_actions) == 1 or phase == Phase.ROLL:
        return legal_actions[0]
    if phase == Phase.DISCARD:
        return _least_valuable_discard(legal_actions)

    state = observation["_state"].clone()
    state.action_log = []
    player_id = observation["player_id"]
    trial_rng = random.Random(0)
    trial_rng.setstate(rng.getstate())
    # Reseed from a private copy so hypothetical steals don't reuse the real
    # outcome while the simulator still shares its RNG with agents (T1.2/T1.5).
    trial_rng.seed(trial_rng.getrandbits(128) ^ 0x9E3779B9)
    trial_state = trial_rng.getstate()

    def score(action: Action) -> float:
        trial_rng.setstate(trial_state)
        successor = apply_action(state, action, trial_rng)
        return _evaluate_state(successor, player_id, weights) + _action_tactical_value(
            state, successor, player_id, action
        )

    return max(legal_actions, key=score)


def _snapshot_network(network: ValueNetwork | None) -> ValueNetwork | None:
    return ValueNetwork.from_dict(network.to_dict()) if network is not None else None


def _digest(data: dict) -> str:
    payload = json.dumps(data, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _model_digest(weights: dict, network: dict | None) -> str:
    return _digest({"weights": weights, "value_network": network})


def _search_agent(name: str, requested_spec: str, bot: Any) -> Agent:
    """Adapt the shared settings of the current and frozen MCTS bots."""
    network = bot.value_network.to_dict() if bot.value_network is not None else None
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
        "use_value_network": network is not None,
        "value_network_digest": _digest(network) if network is not None else None,
    }
    options = (
        {key: str(settings[field]) for key, field in _HEURISTIC_OPTIONS.items()}
        if name == "heuristic"
        else {}
    )
    spec = str(AgentSpec(name, options))
    digest = _model_digest(settings["weights"], network)
    return _RegisteredAgent(
        name, requested_spec, spec, settings, bot.choose_action, _model_digest=digest, _search_bot=bot
    )
