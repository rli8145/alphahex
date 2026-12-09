from __future__ import annotations

import random
from abc import ABC, abstractmethod

from catan_engine.actions import Action


class Bot(ABC):
    name: str = "bot"

    @abstractmethod
    def choose_action(
        self,
        observation: dict,
        legal_actions: list[Action],
        rng: random.Random,
        *,
        deadline: float | None = None,
    ) -> Action:
        """Pick one legal action. ``deadline`` is an absolute ``time.perf_counter()`` time in
        seconds (T1.1 protocol); bots without time control may ignore it.

        ``observation`` should be the seat's v3 observation (``create_observation``).
        Fair bots decide from it alone (T2.5); a private ``_state`` some callers still
        attach must not be used for hidden information. The frozen ``legacy`` bot is the
        one exception, kept bit-for-bit as the historical baseline."""
        raise NotImplementedError


def create_bot(name: str) -> Bot:
    normalized = name.strip().lower()
    if normalized in {"mcts", "optimal"}:
        from catan_bots.mcts_bot import MCTSBot

        return MCTSBot()
    if normalized == "legacy":
        from catan_bots.legacy import LegacyMCTSBot

        return LegacyMCTSBot()
    raise ValueError(f"unknown bot: {name}")


def available_bots() -> list[str]:
    return ["mcts", "legacy"]
