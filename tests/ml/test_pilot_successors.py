"""Pin the successor support gap of the recorded T4.6 agents."""

import json
import random
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from catan_engine import GameConfig, Phase, Resource, get_legal_actions, initialize_game
from catan_engine.observation import create_observation
from catan_ml.observation_features import FEATURE_NAMES, extract_observation_features
from catan_ml.pilot_agents import _one_ply


@pytest.mark.parametrize("phase, unseen", [
    (Phase.MAIN, "phase_roll"),
    (Phase.MOVE_ROBBER, "phase_steal"),
])
def test_pilot_scores_successors_outside_chooser_training_support(phase, unseen):
    report = Path(__file__).resolve().parents[2] / "docs/ml/T4.6-pilot.summary.json"
    phases = json.loads(report.read_text(encoding="utf-8"))["dataset"]["train"]["phases"]
    assert phases[phase.name] > 0 and "ROLL" not in phases and "STEAL" not in phases

    state = initialize_game(GameConfig(friendly_robber=False), seed=3)
    state.phase = phase
    state.setup_step = 8
    state.players[0].resources[Resource.BRICK] = 4  # trade or end turn
    if phase == Phase.MOVE_ROBBER:
        state.pending_robber_player = 0
        target = get_legal_actions(state)[0].payload["hex_id"]
        state.players[1].settlements.add(next(iter(state.board.get_nodes_for_hex(target))))
        state.players[1].resources[Resource.GRAIN] = 1
    obs = create_observation(state, 0)
    chooser = FEATURE_NAMES.index("is_chooser")
    assert extract_observation_features(obs)[chooser] == 1
    scored = []

    def capture(batch):
        scored.extend(batch.tolist())
        return torch.zeros(len(batch))

    _one_ply(capture, None, obs, get_legal_actions(state), random.Random(0))
    outside = [row for row in scored if row[FEATURE_NAMES.index(unseen)]]
    assert outside
    if phase == Phase.MAIN:
        assert len(outside) == 1
        assert outside[0][chooser] == outside[0][FEATURE_NAMES.index("is_turn_owner")] == 0
    else:
        assert all(row[chooser] == 1 for row in outside)  # unseen phase even with the same chooser
