"""Versioned laws and outcomes shared by environment, search, and replay.

Replay headers must record ``CHANCE_VERSION``. It covers outcome encoding,
seed derivation, canonical outcome order, and the probability laws. Changing
any of them requires a version bump.
An archival action-log entry carries a roll or steal under ``chance`` and
a development-card draw under ``_private.chance``.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from fractions import Fraction
from functools import lru_cache
from math import ceil
from types import MappingProxyType
from typing import Protocol, TypeVar, runtime_checkable

from catan_engine.dev_cards import DevCard
from catan_engine.resources import ALL_RESOURCES, Resource

CHANCE_VERSION = 2


class ChanceKind(str, Enum):
    ROLL = "roll"
    STEAL = "steal"
    DRAW = "draw"


@dataclass(frozen=True)
class RollContext:
    """Inputs to the dice law. History holds the seats that rolled each seven."""

    player_id: int
    balanced: bool
    seven_history: tuple[int, ...]


@dataclass
class ChanceCounters:
    """Zero-based ordinals of the next roll, targeted steal, and purchase.

    Both players and both kinds of targeted steal use the same per-game counters.
    A Knight with no target leaves the steal counter alone. Other decisions,
    including setup, leave all three counters alone.
    """

    roll: int = 0
    steal: int = 0
    draw: int = 0


@dataclass(frozen=True)
class RollOutcome:
    total: int

    def __post_init__(self) -> None:
        if type(self.total) is not int or not 2 <= self.total <= 12:
            raise ValueError(f"invalid dice total: {self.total!r}")


@dataclass(frozen=True)
class StealOutcome:
    """Resource transferred. None represents an empty hand, which has no legal target."""

    resource: Resource | None

    def validate(self, hand: Mapping[Resource, int]) -> None:
        if self.resource is None:
            if any(count > 0 for count in hand.values()):
                raise ValueError("cannot steal nothing from a nonempty hand")
        elif not isinstance(self.resource, Resource) or hand.get(self.resource, 0) <= 0:
            raise ValueError(f"stolen resource {self.resource!r} is not in the target hand")


@dataclass(frozen=True)
class DrawOutcome:
    """Development card drawn from the remaining pool."""

    card: DevCard

    def validate(self, pool: Mapping[DevCard, int]) -> None:
        if not isinstance(self.card, DevCard) or pool.get(self.card, 0) <= 0:
            raise ValueError(f"drawn card {self.card!r} is not in the remaining pool")


ChanceOutcome = RollOutcome | StealOutcome | DrawOutcome
ChanceKey = tuple[ChanceKind, int]


def outcome_to_dict(outcome: ChanceOutcome) -> dict:
    """Encode a resolved outcome using enum names for cards and resources."""
    if isinstance(outcome, RollOutcome):
        return {"kind": ChanceKind.ROLL.value, "total": outcome.total}
    if isinstance(outcome, StealOutcome):
        return {"kind": ChanceKind.STEAL.value, "resource": None if outcome.resource is None else outcome.resource.name}
    if isinstance(outcome, DrawOutcome):
        return {"kind": ChanceKind.DRAW.value, "card": outcome.card.name}
    raise TypeError(f"unknown chance outcome: {outcome!r}")


def outcome_from_dict(data: Mapping[str, object]) -> ChanceOutcome:
    """Decode a resolved outcome with an exact key set and valid value types."""
    if not isinstance(data, Mapping):
        raise ValueError("chance outcome must be a mapping")
    kind = data.get("kind")
    if kind == ChanceKind.ROLL and data.keys() == {"kind", "total"}:
        total = data["total"]
        if type(total) is not int:
            raise ValueError(f"invalid dice total: {total!r}")
        return RollOutcome(total)
    if kind == ChanceKind.STEAL and data.keys() == {"kind", "resource"}:
        resource = data["resource"]
        if resource is None:
            return StealOutcome(None)
        if isinstance(resource, str) and resource in Resource.__members__:
            return StealOutcome(Resource[resource])
    if kind == ChanceKind.DRAW and data.keys() == {"kind", "card"}:
        card = data["card"]
        if isinstance(card, str) and card in DevCard.__members__:
            return DrawOutcome(DevCard[card])
    raise ValueError(f"invalid chance outcome: {data!r}")


def derive_seed(root_seed: int, *labels: str) -> int:
    """SHA-256 of compact ASCII JSON ``[CHANCE_VERSION, root_seed, *labels]``.

    The digest is interpreted as an unsigned big-endian integer. ``board`` and
    ``agent/{seat}`` are reserved for the T1.5 runner to derive the initial-state
    and agent seeds. Existing callers initialize the board with their own seed.
    Environment events use ``dice``, ``steal``, or ``draw`` followed by the
    decimal ordinal as a second label. Pass the root seed to ``SeededChance``.
    """
    key = json.dumps([CHANCE_VERSION, root_seed, *labels], separators=(",", ":"), ensure_ascii=True)
    return int.from_bytes(hashlib.sha256(key.encode("ascii")).digest(), "big")


_NORMAL_ROLLS = MappingProxyType({total: Fraction(6 - abs(total - 7), 36) for total in range(2, 13)})
_BALANCED_SEVEN_REROLL = Fraction(3, 5)
_REROLL_MASS = _NORMAL_ROLLS[7] * _BALANCED_SEVEN_REROLL
_BALANCED_ROLLS = MappingProxyType({
    total: probability - _REROLL_MASS if total == 7
    else probability + _REROLL_MASS * probability / (1 - _NORMAL_ROLLS[7])
    for total, probability in _NORMAL_ROLLS.items()
})


def _nudges_seven(ctx: RollContext) -> bool:
    return ctx.balanced and ctx.seven_history[-3:].count(ctx.player_id) >= 2


def roll_distribution(ctx: RollContext) -> Mapping[int, Fraction]:
    """Exact 2d6 law in ascending total order, including the balanced-dice nudge.

    When the roller owns at least two of the last three sevens, balanced dice
    reroll an initial seven with probability 3/5 until the total differs from
    seven. This redistributes the reroll mass according to 2d6 conditioned on
    a non-seven. Mirrored games can diverge when their seven histories differ.
    """
    return _BALANCED_ROLLS if _nudges_seven(ctx) else _NORMAL_ROLLS


def steal_distribution(hand: Mapping[Resource, int]) -> Mapping[Resource, Fraction]:
    """Exact probabilities by resource multiplicity, in Resource declaration order."""
    return _count_distribution(hand, ALL_RESOURCES)


def draw_distribution(pool: Mapping[DevCard, int]) -> Mapping[DevCard, Fraction]:
    """Exact probabilities by card multiplicity, in DevCard declaration order.

    Pass the remaining environment deck as counts, or the unseen pool in search.
    An empty hand or pool produces an empty probability mapping.
    """
    return _count_distribution(pool, tuple(DevCard))


_Value = TypeVar("_Value")


def _count_distribution(counts: Mapping[_Value, int], order: tuple[_Value, ...]) -> Mapping[_Value, Fraction]:
    if any(count < 0 for count in counts.values()):
        raise ValueError("chance counts must be nonnegative")
    total = sum(counts.get(value, 0) for value in order)
    return {value: Fraction(counts[value], total) for value in order if counts.get(value, 0)}


@runtime_checkable
class ChanceSource(Protocol):
    """Resolve an event given its ordinal within its own event kind."""

    def roll(self, ordinal: int, ctx: RollContext) -> RollOutcome: ...

    def steal(self, ordinal: int, hand: Mapping[Resource, int]) -> StealOutcome: ...

    def draw(self, ordinal: int, pool: Mapping[DevCard, int]) -> DrawOutcome: ...


class ChanceSourceRequired(TypeError):
    """A legal decision reaches a chance event without an explicit resolver."""


_VARIATE_BITS = 53
_VARIATE_COUNT = 1 << _VARIATE_BITS


@lru_cache(maxsize=1024)
def _integer_cdf(law: tuple[tuple[_Value, Fraction], ...]) -> tuple[tuple[int, _Value], ...]:
    cumulative = Fraction(0)
    thresholds = []
    for outcome, probability in law:
        cumulative += probability
        thresholds.append((ceil(cumulative * _VARIATE_COUNT), outcome))
    return tuple(thresholds)


_ROLL_THRESHOLDS = (_integer_cdf(tuple(_NORMAL_ROLLS.items())), _integer_cdf(tuple(_BALANCED_ROLLS.items())))


class SeededChance:
    """Sample each law by inverse CDF with one uniform variate per event key.

    Use the most significant 53 bits of ``derive_seed(seed, label, str(ordinal))``.
    Each threshold is the ceiling of the exact cumulative probability times
    ``2**53``. The first threshold greater than the variate selects the outcome.
    Repeating the same call returns the same result regardless of earlier calls.
    """

    def __init__(self, seed: int) -> None:
        self.seed = seed

    def roll(self, ordinal: int, ctx: RollContext) -> RollOutcome:
        return RollOutcome(self._sample("dice", ordinal, _ROLL_THRESHOLDS[_nudges_seven(ctx)]))

    def steal(self, ordinal: int, hand: Mapping[Resource, int]) -> StealOutcome:
        law = steal_distribution(hand)
        return StealOutcome(self._sample("steal", ordinal, _integer_cdf(tuple(law.items()))) if law else None)

    def draw(self, ordinal: int, pool: Mapping[DevCard, int]) -> DrawOutcome:
        return DrawOutcome(self._sample("draw", ordinal, _integer_cdf(tuple(draw_distribution(pool).items()))))

    def _sample(self, label: str, ordinal: int, thresholds: tuple[tuple[int, _Value], ...]) -> _Value:
        variate = derive_seed(self.seed, label, str(ordinal)) >> (256 - _VARIATE_BITS)
        for threshold, outcome in thresholds:
            if variate < threshold:
                return outcome
        raise ValueError(f"cannot sample {label} from an empty distribution")


class UnscriptedChanceError(LookupError):
    """A script has no outcome for the requested (kind, ordinal)."""


_Outcome = TypeVar("_Outcome", RollOutcome, StealOutcome, DrawOutcome)


class ScriptedChance:
    """Resolve a full or partial script by (kind, ordinal), without consuming it.

    The engine supplies absolute game ordinals even when replay starts at a
    later snapshot. A missing key raises ``UnscriptedChanceError``. An outcome
    of the wrong kind or one illegal for the event inputs raises ``ValueError``.
    """

    def __init__(self, outcomes: Mapping[ChanceKey, ChanceOutcome]) -> None:
        self._outcomes = dict(outcomes)

    def roll(self, ordinal: int, ctx: RollContext) -> RollOutcome:
        return self._lookup(ChanceKind.ROLL, ordinal, RollOutcome)

    def steal(self, ordinal: int, hand: Mapping[Resource, int]) -> StealOutcome:
        outcome = self._lookup(ChanceKind.STEAL, ordinal, StealOutcome)
        outcome.validate(hand)
        return outcome

    def draw(self, ordinal: int, pool: Mapping[DevCard, int]) -> DrawOutcome:
        outcome = self._lookup(ChanceKind.DRAW, ordinal, DrawOutcome)
        outcome.validate(pool)
        return outcome

    def _lookup(self, kind: ChanceKind, ordinal: int, expected: type[_Outcome]) -> _Outcome:
        key = kind, ordinal
        try:
            outcome = self._outcomes[key]
        except KeyError as exc:
            raise UnscriptedChanceError(key) from exc
        if not isinstance(outcome, expected):
            raise ValueError(f"expected {expected.__name__} for {key!r}, got {outcome!r}")
        return outcome
