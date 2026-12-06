"""Verify saved state and trainer version policies at their caller boundaries."""

import json
import random

import pytest

from catan_engine.actions import Phase
from catan_engine.rules import get_legal_actions
from catan_engine.state import RULES_VERSION, initialize_game

OLD_BOARD_RULE_VERSION = "random_start_balanced_board_random_ports_friendly_robber_exact_policy_tactical_v2"


@pytest.mark.parametrize("endpoint", ["action", "bot-step"])
def test_game_routes_return_bad_request_for_active_v1_state(endpoint):
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from catan_api.app import app

    state = initialize_game(seed=0)
    saved = state.to_dict()
    del saved["rules_version"]
    del saved["chance_counters"]
    request = {"state": saved}
    if endpoint == "action":
        request["action"] = get_legal_actions(state)[0].to_dict()

    with TestClient(app) as client:
        response = client.post(f"/games/{endpoint}", json=request)

    assert response.status_code == 400
    assert response.json() == {"detail": "saved game predates rules v2; start a new game"}


def test_game_action_returns_bad_request_for_forged_roll():
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from catan_api.app import app

    state = initialize_game(seed=0)
    state.phase = Phase.ROLL
    forged = get_legal_actions(state)[0].to_dict()
    forged["payload"] = {"roll": 8}
    with TestClient(app) as client:
        response = client.post("/games/action", json={"state": state.to_dict(), "action": forged})
    assert response.status_code == 400
    assert response.json()["detail"].startswith("illegal action:")


def test_trainer_filters_old_and_untagged_replay_rows(tmp_path):
    from catan_bots.train_mcts_nn import BOARD_RULE_VERSION, FEATURE_NAMES, _load_replay_examples

    features = [0.0] * len(FEATURE_NAMES)
    rows = [
        {"board_rule_version": OLD_BOARD_RULE_VERSION, "examples": [{"features": features, "target": 0.1}]},
        {"examples": [{"features": features, "target": 0.2}]},
        {"board_rule_version": BOARD_RULE_VERSION, "examples": [{"features": features, "target": 0.9}]},
    ]
    replay = tmp_path / "replay.jsonl"
    replay.write_text("\n".join(map(json.dumps, rows)) + "\n", encoding="utf-8")

    assert BOARD_RULE_VERSION.endswith(f"_rules{RULES_VERSION}")
    assert _load_replay_examples(replay, random.Random(0), limit=10) == [(features, 0.9, None)]


def test_trainer_checkpoint_filter_requires_current_rules(tmp_path):
    from catan_bots.train_mcts_nn import BOARD_RULE_VERSION, _checkpoint_matches_board_rules

    checkpoint = tmp_path / "network.json"
    checkpoint.write_text(json.dumps({"training": {"board_rule_version": OLD_BOARD_RULE_VERSION}}), encoding="utf-8")
    assert not _checkpoint_matches_board_rules(checkpoint)

    checkpoint.write_text(json.dumps({"training": {"board_rule_version": BOARD_RULE_VERSION}}), encoding="utf-8")
    assert _checkpoint_matches_board_rules(checkpoint)
