"""Verify version policies at the trainer's caller boundaries."""

import json
import random

from catan_engine.state import RULES_VERSION

OLD_BOARD_RULE_VERSION = "random_start_balanced_board_random_ports_friendly_robber_exact_policy_tactical_v2"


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
