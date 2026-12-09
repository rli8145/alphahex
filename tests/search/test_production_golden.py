"""Fixed-simulation decisions of the production bot match the recorded goldens."""

from __future__ import annotations

import json

import pytest
from production_golden import FIXTURE_PATH, GAME_SEEDS, SEEDS, record_game, record_positions

GOLDEN = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


@pytest.mark.parametrize("seed", SEEDS)
def test_fixed_simulation_position_decisions(seed: int) -> None:
    assert record_positions(seed) == GOLDEN["positions"][str(seed)]


@pytest.mark.parametrize("seed", GAME_SEEDS)
def test_fixed_simulation_games(seed: int) -> None:
    assert record_game(seed) == GOLDEN["games"][str(seed)]
