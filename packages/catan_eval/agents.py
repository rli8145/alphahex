"""Agent protocol and versioned registry spec."""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Protocol, TypedDict

from catan_bots import EvaluationWeights, MCTSBot, ValueNetwork, create_bot, load_value_network
from catan_bots.mcts_bot import DEFAULT_WEIGHTS, _evaluate_state
from catan_engine.actions import Action, Phase
from catan_engine.rules import apply_action

AGENT_REGISTRY_VERSION = 1
_IDENTIFIER = re.compile(r"[a-z][a-z0-9_-]*")
_HEURISTIC_OPTIONS = {"it": "iterations", "d": "rollout_depth", "b": "branch_limit"}


class AgentIdentity(TypedDict):
    """JSON-serializable identity for the settings and model pinned to an agent.

    model_digest is the SHA-256 of the loaded model's canonical JSON, or None.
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


def parse_spec(spec: str) -> AgentSpec:
    """Parse name[:k=v,k=v]. Names and keys are case-insensitive.

    Values are case-sensitive and may contain colons and equals signs. Commas
    delimit options and cannot occur in a value. The factory validates which
    names and options it supports.
    """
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
) -> Agent:
    """Build an agent from a spec, pinning its config and model at creation."""
    if weights is not None or value_network is not None:
        raise NotImplementedError("agent overrides are not available yet")
    parsed = parse_spec(spec)
    name = parsed.name
    if name == "nn":
        raise NotImplementedError("nn agent specs are reserved for the T4.x neural tasks")
    if name == "heuristic":
        settings = {}
        for key, value in parsed.options.items():
            if key not in _HEURISTIC_OPTIONS:
                raise ValueError(f"unknown heuristic option: {key}; expected it, d, or b")
            if not value.isascii() or not value.isdecimal() or int(value) < 1:
                raise ValueError(f"heuristic option {key} must be a positive integer")
            settings[_HEURISTIC_OPTIONS[key]] = int(value)
        return _search_agent(parsed, MCTSBot(use_value_network=False, **settings), spec)
    if name not in {"random", "greedy", "legacy", "mcts", "optimal"}:
        raise ValueError(f"unknown agent: {name}")
    if parsed.options:
        raise ValueError(f"agent {name} does not accept options")
    if name == "random":
        return _RegisteredAgent(name, spec, str(parsed), {}, _choose_random)
    if name == "greedy":
        return _RegisteredAgent(name, spec, str(parsed), {"weights": DEFAULT_WEIGHTS.to_dict()}, _choose_greedy)
    if name == "legacy":
        try:
            bot = create_bot("legacy")
        except ValueError as exc:
            raise ValueError("legacy agent is unavailable; it requires the frozen T0.3 bot") from exc
        return _search_agent(parsed, bot, spec)

    # Match the default MCTSBot's checkpoint selection at construction time.
    # Passing the snapshot explicitly disables checkpoint refresh during play.
    network = load_value_network(require_serving_ready=True)
    return _search_agent(parsed, MCTSBot(value_network=network, use_value_network=False), spec)


@dataclass(frozen=True)
class _RegisteredAgent:
    name: str
    requested_spec: str
    _spec: str
    _config: dict[str, Any]
    _choose: Callable[[dict, list[Action], random.Random], Action]
    _model_digest: str | None = None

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
        return self._choose(observation, legal_actions, rng)

    def last_decision_info(self) -> dict | None:
        return None

    def reset(self, seat: int) -> None:
        """These adapters have no per-game state to clear yet."""


def _choose_random(observation: dict, legal_actions: list[Action], rng: random.Random) -> Action:
    return rng.choice(legal_actions)


def _choose_greedy(observation: dict, legal_actions: list[Action], rng: random.Random) -> Action:
    if len(legal_actions) == 1 or observation.get("phase") == Phase.ROLL:
        return legal_actions[0]

    state = observation["_state"]
    player_id = observation["player_id"]
    trial_rng = random.Random(0)
    rng_state = rng.getstate()

    def score(action: Action) -> float:
        trial_rng.setstate(rng_state)
        successor = apply_action(state, action, trial_rng)
        return _evaluate_state(successor, player_id)

    return max(legal_actions, key=score)


def _search_agent(spec: AgentSpec, bot: Any, requested_spec: str) -> Agent:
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
        "use_value_network": bot.value_network is not None,
    }
    digest = None
    if bot.value_network is not None:
        model = json.dumps(bot.value_network.to_dict(), sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256(model.encode("utf-8")).hexdigest()
    name = "mcts" if spec.name == "optimal" else spec.name
    return _RegisteredAgent(name, requested_spec, str(spec), settings, bot.choose_action, digest)
