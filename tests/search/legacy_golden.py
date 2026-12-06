"""Fixed-seed decision recorder shared by the legacy golden test and its fixture generator.

The fixture always comes from the pinned ``LegacyMCTSBot`` (never the live ``MCTSBot``),
and records the git revision, dirty flag and engine ``RULES_VERSION`` it was generated at.
Regenerate it only when intentionally re-baselining, e.g. after an engine rules change that
alters legacy play inside the recorded window:

    python tests/search/legacy_golden.py

Provenance of the committed decisions: first recorded from ``MCTSBot(use_value_network=False,
weights=DEFAULT_WEIGHTS)`` at 5b27b2e, whose ``mcts_bot.py`` is byte-identical to 6c3145a,
then regenerated from ``LegacyMCTSBot`` on top of dev 4cc0b46 (engine RULES_VERSION 2) with
identical decisions.
"""

from __future__ import annotations

import json
import random
import subprocess
import sys
from pathlib import Path

if __name__ == "__main__":  # allow running as a script without an editable install
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "packages"))

from catan_engine.actions import Phase, action_key
from catan_engine.rules import apply_action, get_legal_actions
from catan_engine.state import RULES_VERSION, initialize_game

FIXTURE_PATH = Path(__file__).with_name("legacy_golden_decisions.json")
SEEDS = (0, 1)
MAX_DECISIONS = 40
# Stop well before Longest Road can exist: the engine lane is fixing Longest Road
# traversal/award rules (T0.4/T0.5), and road length feeds the legacy evaluator. Recording
# stops at turn 20 or as soon as either player has 4 built roads (Longest Road needs 5),
# whichever comes first, so the fixture stays valid across those engine fixes.
MAX_TURN = 20
MAX_ROADS = 4


def record_decisions(bot_factory, seed: int) -> list[dict]:
    """Play bot-vs-bot from ``seed`` and record every decision (forced ones included)."""
    bots = [bot_factory(), bot_factory()]
    rng = random.Random(seed)
    state = initialize_game(seed=seed)
    decisions: list[dict] = []
    while state.phase != Phase.GAME_OVER and len(decisions) < MAX_DECISIONS:
        if state.turn_number > MAX_TURN:
            break
        if any(len(player.roads) >= MAX_ROADS for player in state.players):
            break
        legal = get_legal_actions(state)
        if not legal:
            break
        player_id = state.current_player
        observation = {"player_id": player_id, "phase": state.phase.name, "_state": state}
        action = bots[player_id].choose_action(observation, legal, rng)
        decisions.append(
            {
                "turn": state.turn_number,
                "phase": state.phase.name,
                "player": player_id,
                "legal_count": len(legal),
                "key": _jsonable_key(action_key(action)),
            }
        )
        state = apply_action(state, action, rng)
    return decisions


def _jsonable_key(value):
    if isinstance(value, tuple):
        return [_jsonable_key(item) for item in value]
    return value


def _git_revision() -> dict:
    repo = Path(__file__).resolve().parents[2]

    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=True).stdout.strip()

    try:
        return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def main() -> int:
    from catan_bots.legacy import LegacyMCTSBot

    payload = {
        "schema_version": 2,
        "source": "LegacyMCTSBot() (catan_bots/legacy/legacy_mcts.py)",
        "generated_at": {**_git_revision(), "rules_version": RULES_VERSION},
        "baseline": "decisions first recorded from MCTSBot(use_value_network=False) at 5b27b2e "
        "(mcts_bot.py identical to 6c3145a)",
        "stop_rule": {"max_decisions": MAX_DECISIONS, "max_turn": MAX_TURN, "max_roads": MAX_ROADS},
        "games": {str(seed): record_decisions(LegacyMCTSBot, seed) for seed in SEEDS},
    }
    FIXTURE_PATH.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    for seed, decisions in payload["games"].items():
        print(f"seed {seed}: {len(decisions)} decisions, last turn {decisions[-1]['turn']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
