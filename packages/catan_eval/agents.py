"""Agent protocol and versioned registry spec."""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import Any, Protocol, TypedDict

from catan_engine.actions import Action

AGENT_REGISTRY_VERSION = 1
_IDENTIFIER = re.compile(r"[a-z][a-z0-9_-]*")


class AgentIdentity(TypedDict):
    """JSON-serializable identity for the settings and model pinned to an agent."""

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
    def config(self) -> dict[str, Any]: ...

    def describe(self) -> AgentIdentity: ...

    def choose_action(self, observation: dict, legal_actions: list[Action], rng: random.Random) -> Action:
        """Choose from a nonempty legal list using the supplied RNG without mutating game state.

        Until T2.3/T2.5, state-based agents may use the simulator's private
        observation["_state"] field. Callers own the observation and actions.
        """
        ...


@dataclass
class AgentSpec:
    """Parsed name and string options. str(spec) produces a canonical spec."""

    name: str
    options: dict[str, str]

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


def create_agent(spec: str) -> Agent:
    """Build an agent from a spec, pinning its config and model at creation."""
    raise NotImplementedError("agent registry implementation pending")
