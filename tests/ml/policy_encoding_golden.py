"""Pinned action-scorer and flat-policy inputs for both seats.

A policy checkpoint records feature names and versions, so a change in what an
input means must bump ``ACTION_FEATURE_VERSION`` (or ``ACTION_ENCODING_VERSION``
for how an action splits into components, ``FLAT_FEATURE_VERSION`` for the flat
inputs). After a bump, run ``python tests/ml/policy_encoding_golden.py`` from
the repo root. It keeps the stored states and refuses to change an output whose
version did not move. If a rules change makes them unloadable, delete the JSON
file and run the script to record new ones.
"""

from __future__ import annotations

import json
import random
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "packages"))

from catan_engine.actions import Phase  # noqa: E402
from catan_engine.chance import SeededChance  # noqa: E402
from catan_engine.dev_cards import DevCard  # noqa: E402
from catan_engine.observation import create_observation  # noqa: E402
from catan_engine.resources import Resource  # noqa: E402
from catan_engine.rules import apply_action, get_legal_actions  # noqa: E402
from catan_engine.state import GameState, initialize_game  # noqa: E402
from catan_eval import create_agent  # noqa: E402
from catan_ml.action_features import context_features, decode_action_id, encode_actions, encode_discard  # noqa: E402
from catan_ml.policy_checkpoint import (  # noqa: E402
    ACTION_ENCODING_VERSION,
    ACTION_FEATURE_VERSION,
    FLAT_FEATURE_VERSION,
)
from catan_ml.policy_samples import flat_features  # noqa: E402
from catan_ml.schema import canonical_action_id  # noqa: E402

GOLDEN_PATH = Path(__file__).with_name("policy_encoding_golden.json")


def _rounded(vectors: list[list[float]]) -> list[list[float]]:
    return [[round(value, 6) for value in vector] for vector in vectors]


def outputs(cases: list[dict]) -> list[dict]:
    """Encode each stored position from its chooser's observation."""
    results = []
    for case in cases:
        state = GameState.from_dict(case["state"])
        observation = create_observation(state, state.current_player)
        if state.phase == Phase.DISCARD:
            encoding = encode_discard(observation)
            layout = [list(row) for row in encoding.options]
        else:
            encoding = encode_actions(observation, [decode_action_id(item) for item in case["actions"]])
            layout = [list(indices) for indices in encoding.candidates]
        results.append({
            "context": _rounded([context_features(observation)])[0],
            "components": _rounded(encoding.components),
            "layout": layout,
            "flat": _rounded([flat_features(observation)])[0],
        })
    return results


def _record_cases() -> list[dict]:
    """A mid-game board, then a main-phase and a discard position for each seat."""
    state = initialize_game(seed=7)
    agent = create_agent("greedy")
    agent_rng = random.Random(7)
    chance = SeededChance(7)
    for _ in range(130):
        observation = create_observation(state, state.current_player)
        action = agent.choose_action(observation, get_legal_actions(state), agent_rng)
        state = apply_action(state, action, chance=chance)
    assert state.phase != Phase.GAME_OVER
    state.action_log = []
    state.config = replace(state.config, target_vp=15)

    cases = []
    for seat in (0, 1):
        main = state.clone()
        main.phase, main.current_player, main.dice_roll, main.winner = Phase.MAIN, seat, 8, None
        main.pending_discards = set()
        for owner, player in enumerate(main.players):
            player.resources = {resource: 1 + (index + owner) % 3 for index, resource in enumerate(Resource)}
            player.resources.update({Resource.LUMBER: 5, Resource.GRAIN: 3, Resource.ORE: 3})
            player.played_dev_card_this_turn = False
            if not player.cities_remaining:
                player.cities.remove(max(player.cities))
                player.cities_remaining = 1
        for card in (DevCard.KNIGHT, DevCard.ROAD_BUILDING, DevCard.YEAR_OF_PLENTY, DevCard.MONOPOLY):
            main.players[seat].dev_cards[card] = 1
        main.dev_card_deck = [DevCard.KNIGHT] * 5
        legal = get_legal_actions(main)
        chosen = {}
        for action in legal:
            # First and last of every type, plus a two-road Road Building.
            chosen.setdefault((action.action_type.name, "first"), action)
            chosen[(action.action_type.name, "last")] = action
        ids = sorted({canonical_action_id(action) for action in chosen.values()})
        cases.append({"state": main.to_dict(), "actions": ids})

        discard = main.clone()
        discard.phase, discard.pending_discards = Phase.DISCARD, {seat}
        discard.pending_robber_player = seat
        discard.players[seat].resources = dict(zip(Resource, (4, 3, 0, 2, 3), strict=True))
        cases.append({"state": discard.to_dict(), "actions": []})
    return cases


def main() -> None:
    old = json.loads(GOLDEN_PATH.read_text(encoding="utf-8")) if GOLDEN_PATH.exists() else None
    cases = old["cases"] if old else _record_cases()
    new = {
        "action_feature_version": ACTION_FEATURE_VERSION,
        "action_encoding_version": ACTION_ENCODING_VERSION,
        "flat_feature_version": FLAT_FEATURE_VERSION,
        "cases": cases,
        "outputs": outputs(cases),
    }
    versions = ("action_feature_version", "action_encoding_version", "flat_feature_version")
    unchanged_versions = old and all(old[key] == new[key] for key in versions)
    if unchanged_versions and old["outputs"] != new["outputs"]:
        raise SystemExit(
            "Policy inputs changed without a version bump: bump ACTION_FEATURE_VERSION, "
            "ACTION_ENCODING_VERSION or FLAT_FEATURE_VERSION in catan_ml/policy_checkpoint.py first."
        )
    GOLDEN_PATH.write_text(json.dumps(new, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
