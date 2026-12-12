"""Pinned full-state and observation encoder outputs and policy labels.

``encoding_golden.json`` stores game states, actions and what the encoder made
of them. A checkpoint records only names and these two versions, so a change in
what a feature or label means must bump the matching version.

After a bump, run ``python tests/ml/encoding_golden.py`` from the repo root. It
keeps the stored states and actions and refuses to change an output whose
version did not move. If a rules change makes the states unloadable, delete the
JSON file and run the script to record new ones.
"""

from __future__ import annotations

import json
import random
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "packages"))

from catan_bots.value_network import (  # noqa: E402
    ACTION_LABEL_VERSION,
    FEATURE_NAMES,
    FEATURE_SCHEMA_VERSION,
    action_policy_label,
    extract_state_features,
)
from catan_engine.actions import Action, ActionType, Phase  # noqa: E402
from catan_engine.chance import SeededChance  # noqa: E402
from catan_engine.dev_cards import DevCard  # noqa: E402
from catan_engine.observation import create_observation  # noqa: E402
from catan_engine.resources import Resource  # noqa: E402
from catan_engine.rules import apply_action, get_legal_actions  # noqa: E402
from catan_engine.state import GameState, initialize_game  # noqa: E402
from catan_eval import create_agent  # noqa: E402
from catan_ml import observation_features  # noqa: E402

GOLDEN_PATH = Path(__file__).with_name("encoding_golden.json")
BUMP_HINT = (
    "{what} changed while {constant} is still {version}. Checkpoints trained before the change "
    "would load and be misread: bump {constant} in catan_bots/value_network.py, then run "
    "`python tests/ml/encoding_golden.py`."
)
OBSERVATION_BUMP_HINT = (
    "Observation features changed within schema version {version}. Bump FEATURE_SCHEMA_VERSION in "
    "catan_ml/observation_features.py, then run `python tests/ml/encoding_golden.py`."
)


def feature_outputs(states: list[dict]) -> list[list[float]]:
    """Features of every stored state from both seats."""
    return [extract_state_features(GameState.from_dict(data), seat) for data in states for seat in (0, 1)]


def observation_feature_outputs(states: list[dict]) -> list[list[float]]:
    """Observation features of the same stored snapshots from both seats."""
    return [
        observation_features.extract_observation_features(create_observation(GameState.from_dict(data), seat))
        for data in states for seat in (0, 1)
    ]


def label_outputs(states: list[dict], actions: list[dict]) -> dict:
    """Labels of the stored actions, and of the engine's own actions in each state."""
    return {
        "stored_actions": [action_policy_label(Action.from_dict(data)) for data in actions],
        "legal_actions": [
            sorted({action_policy_label(action) for action in get_legal_actions(GameState.from_dict(data))})
            for data in states
        ],
    }


def _record_states() -> list[dict]:
    """Snapshots of one greedy game, then a hand-edited copy that exercises rarer features."""
    state = initialize_game(seed=7)
    agent = create_agent("greedy")
    agent_rng = random.Random(7)
    chance = SeededChance(7)
    states = []
    for ply in range(401):
        if ply in (0, 3, 40, 150, 400) or state.phase == Phase.GAME_OVER:
            states.append(state.clone())
        if state.phase == Phase.GAME_OVER:
            break
        observation = create_observation(state, state.current_player)
        action = agent.choose_action(observation, get_legal_actions(state), agent_rng)
        state = apply_action(state, action, chance=chance)

    rich = states[-1].clone()
    rich.phase, rich.winner, rich.dice_roll = Phase.MAIN, None, 8
    # Exercise development-card features and put seat 0 close to a win.
    rich.dev_card_deck = rich.dev_card_deck[:17]
    rich.config = replace(rich.config, target_vp=11)
    rich.longest_road_owner, rich.largest_army_owner = 0, 1
    for seat, player in enumerate(rich.players):
        player.resources = {resource: index + 3 * seat for index, resource in enumerate(Resource)}
        player.dev_cards[DevCard.KNIGHT] = 1 + seat
        player.dev_cards[DevCard.VICTORY_POINT] = 2 - seat
        player.new_dev_cards[DevCard.MONOPOLY] = 1 + seat
        player.played_knights = 3 + seat
        player.played_dev_card_this_turn = seat == 0
    states.append(rich)
    for snapshot in states:
        snapshot.action_log = []
    return [snapshot.to_dict() for snapshot in states]


def _probe_actions() -> list[dict]:
    """At least one action for every branch of action_policy_label, plus every bare type."""
    payloads = {
        ActionType.PLACE_SETTLEMENT: {"node_id": 4},
        ActionType.BUILD_SETTLEMENT: {"node_id": 11},
        ActionType.BUILD_CITY: {"node_id": 53},
        ActionType.PLACE_ROAD: {"edge_id": 0},
        ActionType.BUILD_ROAD: {"edge_id": 71},
        ActionType.PLAY_ROAD_BUILDING: {"edge_ids": [9, 2]},
        ActionType.MOVE_ROBBER: {"hex_id": 6},
        ActionType.PLAY_KNIGHT: {"robber_hex_id": 18, "target_player": 1},
        ActionType.STEAL_RESOURCE: {"target_player": 0},
        ActionType.PLAY_MONOPOLY: {"resource": "ORE"},
        ActionType.PLAY_YEAR_OF_PLENTY: {"resources": ["WOOL", "BRICK"]},
        ActionType.MARITIME_TRADE: {"give": "GRAIN", "receive": "LUMBER"},
        ActionType.DISCARD: {"resources": {"BRICK": 2}},
    }
    actions = [Action(kind, 0, payload) for kind, payload in payloads.items()]
    actions.append(Action(ActionType.PLAY_KNIGHT, 1, {"robber_hex_id": 2}))
    actions.extend(Action(kind, 0, {}) for kind in ActionType)
    return [action.to_dict() for action in actions]


def main() -> None:
    old = json.loads(GOLDEN_PATH.read_text(encoding="utf-8")) if GOLDEN_PATH.exists() else None
    states = old["states"] if old else _record_states()
    actions = old["actions"] if old else _probe_actions()
    new = {
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "action_label_version": ACTION_LABEL_VERSION,
        "feature_names": FEATURE_NAMES,
        "states": states,
        "actions": actions,
        "features": feature_outputs(states),
        "labels": label_outputs(states, actions),
        "observation_feature_schema_version": observation_features.FEATURE_SCHEMA_VERSION,
        "observation_feature_names": list(observation_features.FEATURE_NAMES),
        "observation_features": observation_feature_outputs(states),
    }
    if old:
        pins = (
            ("features", "feature_schema_version", "extract_state_features", "FEATURE_SCHEMA_VERSION"),
            ("labels", "action_label_version", "action_policy_label", "ACTION_LABEL_VERSION"),
        )
        for output, version, what, constant in pins:
            if new[output] != old[output] and new[version] == old[version]:
                raise SystemExit(BUMP_HINT.format(what=what, constant=constant, version=new[version]))
        version = new["observation_feature_schema_version"]
        if version == old.get("observation_feature_schema_version") and any(
            new[field] != old[field] for field in ("observation_feature_names", "observation_features")
        ):
            raise SystemExit(OBSERVATION_BUMP_HINT.format(version=version))
    GOLDEN_PATH.write_text(json.dumps(new, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
