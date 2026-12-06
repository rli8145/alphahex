"""Fixed-seed decision recorder shared by the legacy golden test and its fixture generator.

Regenerate the fixture (only when intentionally re-baselining, e.g. after an engine rules
change that alters legacy play) with:

    PYTHONPATH=packages python tests/search/legacy_golden.py

The original fixture was produced from ``MCTSBot(use_value_network=False,
weights=DEFAULT_WEIGHTS)`` at commit 6c3145a (``mcts_bot.py`` unchanged at 5b27b2e).
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

from catan_engine.actions import Phase, action_key
from catan_engine.rules import apply_action, get_legal_actions
from catan_engine.state import initialize_game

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


def _current_mcts_factory():
    from catan_bots.mcts_bot import DEFAULT_WEIGHTS, MCTSBot

    return MCTSBot(use_value_network=False, weights=DEFAULT_WEIGHTS)


def main() -> int:
    payload = {
        "schema_version": 1,
        "source": "MCTSBot(use_value_network=False, weights=DEFAULT_WEIGHTS) @ 6c3145a",
        "stop_rule": {"max_decisions": MAX_DECISIONS, "max_turn": MAX_TURN, "max_roads": MAX_ROADS},
        "games": {str(seed): record_decisions(_current_mcts_factory, seed) for seed in SEEDS},
    }
    FIXTURE_PATH.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    for seed, decisions in payload["games"].items():
        print(f"seed {seed}: {len(decisions)} decisions, last turn {decisions[-1]['turn']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
