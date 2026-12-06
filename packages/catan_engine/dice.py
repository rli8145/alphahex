from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass

from catan_engine.chance import RollContext, _BALANCED_SEVEN_REROLL, _nudges_seven


@dataclass
class NormalDice:
    def roll(self, player_id: int, rng: random.Random) -> int:
        return rng.randint(1, 6) + rng.randint(1, 6)


@dataclass
class BalancedDice:
    """MVP stub with a light anti-streak nudge for repeated 7 ownership."""

    def roll(self, player_id: int, rng: random.Random, seven_history: Sequence[int] | None = None) -> int:
        value = rng.randint(1, 6) + rng.randint(1, 6)
        ctx = RollContext(player_id, True, tuple(seven_history or ()))
        if value == 7 and _nudges_seven(ctx) and rng.random() < float(_BALANCED_SEVEN_REROLL):
            while value == 7:
                value = rng.randint(1, 6) + rng.randint(1, 6)
        return value


def roll_dice(player_id: int, rng: random.Random, *, balanced: bool, seven_history: Sequence[int]) -> int:
    if balanced:
        return BalancedDice().roll(player_id, rng, seven_history)
    return NormalDice().roll(player_id, rng)
