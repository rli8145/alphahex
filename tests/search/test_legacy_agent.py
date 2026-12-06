"""T0.3: the frozen ``legacy`` agent keeps making the decisions MCTSBot made at 6c3145a."""

from __future__ import annotations

import json

import pytest

from legacy_golden import FIXTURE_PATH, record_decisions

from catan_bots import available_bots, create_bot
from catan_bots.legacy import LegacyMCTSBot
from catan_engine.simulator import run_game
from catan_engine.state import GameConfig

GOLDEN = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


def test_registry_builds_legacy_and_keeps_aliases() -> None:
    assert "legacy" in available_bots()
    assert "mcts" in available_bots()
    legacy = create_bot("legacy")
    assert isinstance(legacy, LegacyMCTSBot)
    assert legacy.name == "legacy"
    assert legacy.value_network is None
    assert create_bot("mcts").name == "mcts"
    assert create_bot("optimal").name == "mcts"


@pytest.mark.parametrize("seed", sorted(GOLDEN["games"]))
def test_legacy_reproduces_golden_decisions(seed: str) -> None:
    expected = GOLDEN["games"][seed]
    actual = record_decisions(LegacyMCTSBot, int(seed))
    assert len(actual) == len(expected)
    for index, (got, want) in enumerate(zip(actual, expected, strict=True)):
        assert got == want, f"seed {seed} decision {index} diverged"


def test_legacy_plays_a_full_game() -> None:
    # Short target so the test stays fast; a 15-VP game takes about a minute.
    result = run_game(
        LegacyMCTSBot(),
        LegacyMCTSBot(),
        config=GameConfig(target_vp=6),
        seed=0,
        save_replay_file=False,
    )
    assert result["winner"] in (0, 1)
    assert max(result["final_score"]) >= 6
    assert result["illegal_action_count"] == 0
    assert result["crash_count"] == 0
