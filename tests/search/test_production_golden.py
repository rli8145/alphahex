"""Fixed-simulation decisions of the production bot match the recorded goldens.

``default`` is the default options' fixture (unchanged since v5: T3.3 widening is opt-in).
``widen`` pins the opt-in T3.3 search (``widen=1``).
"""

from __future__ import annotations

import json

import pytest
from production_golden import GAME_SEEDS, SEEDS, VARIANTS, record_game, record_positions

GOLDENS = {variant: json.loads(path.read_text(encoding="utf-8")) for variant, (path, _options) in VARIANTS.items()}


@pytest.mark.parametrize("variant", sorted(VARIANTS))
@pytest.mark.parametrize("seed", SEEDS)
def test_fixed_simulation_position_decisions(variant: str, seed: int) -> None:
    options = VARIANTS[variant][1]
    assert record_positions(seed, options) == GOLDENS[variant]["positions"][str(seed)]


@pytest.mark.parametrize("variant", sorted(VARIANTS))
@pytest.mark.parametrize("seed", GAME_SEEDS)
def test_fixed_simulation_games(variant: str, seed: int) -> None:
    options = VARIANTS[variant][1]
    assert record_game(seed, options=options) == GOLDENS[variant]["games"][str(seed)]


def test_widen_fixture_is_the_opt_in_search() -> None:
    assert VARIANTS["default"][1].widen is False
    assert VARIANTS["widen"][1].widen is True
    assert GOLDENS["widen"]["generated_at"]["dirty"] is False
