import json
import random
from pathlib import Path

import pytest

from catan_bots.train_mcts_nn import BOARD_RULE_VERSION, main
from catan_bots.value_network import FEATURE_NAMES


def test_eval_report(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rng = random.Random(0)
    input_size = len(FEATURE_NAMES)
    hidden_size = 4
    checkpoint = tmp_path / "candidate.json"
    checkpoint_data = {
        "schema_version": 1,
        "kind": "mcts_value_network",
        "network": {
            "input_size": input_size,
            "hidden_size": hidden_size,
            "hidden_weights": [
                [rng.uniform(-0.1, 0.1) for _ in range(input_size)] for _ in range(hidden_size)
            ],
            "hidden_bias": [0.0] * hidden_size,
            "output_weights": [rng.uniform(-0.1, 0.1) for _ in range(hidden_size)],
            "output_bias": 0.0,
        },
        "training": {"board_rule_version": BOARD_RULE_VERSION},
    }
    checkpoint.write_text(json.dumps(checkpoint_data), encoding="utf-8")

    # One mirrored pair with a shallow search and a short turn cap keeps the test fast.
    exit_code = main([
        "--eval-report",
        "--output", str(checkpoint),
        "--history-dir", str(tmp_path),
        "--eval-games", "2",
        "--iterations", "1",
        "--rollout-depth", "1",
        "--branch-limit", "2",
        "--max-turns", "2",
        "--workers", "1",
    ])

    assert exit_code == 0
    report = json.loads(capsys.readouterr().out)
    assert report["opponent"] == "heuristic_baseline"
    assert report["result"]["games"] == 2
    assert report["result"]["board_seeds"] == 1
    assert report["result"]["mirrored"] is True
    assert report["result"]["crashes"] == 0
