"""Fixed-simulation decision goldens for the production search bot (MCTSBot).

Engine performance changes must leave these decisions unchanged; search changes that
alter play re-record them on purpose:

    python tests/search/production_golden.py

The fixture records the git commit and engine rules version it was generated at.
(The engine lane's own fixtures pin the frozen legacy bot instead.)
"""

from __future__ import annotations

import json
import random
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

if __name__ == "__main__":  # allow running as a script without an editable install
    sys.path[:0] = [str(Path(__file__).resolve().parents[2] / "packages"), str(Path(__file__).resolve().parent)]

import search_fixtures as fixtures  # noqa: E402

from catan_bots.mcts_bot import DEFAULT_WEIGHTS, MCTSBot  # noqa: E402
from catan_engine.actions import Phase, action_key  # noqa: E402
from catan_engine.chance import SeededChance  # noqa: E402
from catan_engine.observation import create_observation
from catan_engine.rules import apply_action, get_legal_actions  # noqa: E402
from catan_engine.state import RULES_VERSION, GameConfig, initialize_game  # noqa: E402

FIXTURE_PATH = Path(__file__).with_name("production_golden.json")
SEEDS = (0, 1, 2)
GAME_SEEDS = (0, 1)
POSITIONS = {
    "trade_heavy": fixtures.trade_heavy_state,
    "many_actions": fixtures.many_actions_state,
    "logged_dev_plays": fixtures.logged_dev_plays_state,
    "year_of_plenty_heavy": fixtures.year_of_plenty_heavy_state,
    "end_turn_best": fixtures.end_turn_best_state,
    "discard": fixtures.discard_state,
}


def fixed_simulation_bot() -> MCTSBot:
    return MCTSBot(iterations=2, rollout_depth=2, branch_limit=4, weights=DEFAULT_WEIGHTS, use_value_network=False)


def _jsonable(value):
    return json.loads(json.dumps(value))


def record_positions(seed: int) -> dict:
    decisions = {}
    for name, build in POSITIONS.items():
        state = build()
        legal = get_legal_actions(state)
        action = fixed_simulation_bot().choose_action(
            create_observation(state, state.current_player), legal, random.Random(seed)
        )
        decisions[name] = [len(legal), _jsonable(action_key(action))]
    return decisions


def record_game(seed: int, target_vp: int = 6) -> dict:
    state = initialize_game(GameConfig(target_vp=target_vp), seed=seed)
    chance = SeededChance(seed)
    bots = [fixed_simulation_bot(), fixed_simulation_bot()]
    rngs = [random.Random(seed * 2 + seat) for seat in range(2)]
    keys = []
    while state.phase != Phase.GAME_OVER and len(keys) < 2000:
        legal = get_legal_actions(state)
        seat = state.current_player
        action = bots[seat].choose_action(create_observation(state, seat), legal, rngs[seat])
        keys.append(_jsonable(action_key(action)))
        state = apply_action(state, action, chance=chance)
    digest = sha256(json.dumps(keys, separators=(",", ":")).encode()).hexdigest()
    return {"winner": state.winner, "plies": len(keys), "actions_sha256": digest}


def main() -> int:
    repo = Path(__file__).resolve().parents[2]
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True).stdout.strip()
    payload = {
        "schema_version": 1,
        "generated_at": {"commit": commit or None, "rules_version": RULES_VERSION},
        "bot": "MCTSBot(iterations=2, rollout_depth=2, branch_limit=4), heuristic only",
        "positions": {str(seed): record_positions(seed) for seed in SEEDS},
        "games": {str(seed): record_game(seed) for seed in GAME_SEEDS},
    }
    FIXTURE_PATH.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(payload["games"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
