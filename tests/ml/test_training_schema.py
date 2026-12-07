import json

from catan_engine.observation import create_observation, observation_from_dict
from catan_engine.state import initialize_game
from catan_ml.schema import TRAINING_DATA_VERSION, DatasetManifest, GameMetadata, TrainingRecord


def test_training_data_contract_json_round_trip():
    state = initialize_game(seed=12)
    seat = state.current_player
    game: GameMetadata = {
        "game_id": "sample",
        "seed_pair": {"runner_seed": 1, "board_seed": 12},
        "board_suite": "dev",
    }
    action_id = f'["PLACE_SETTLEMENT",{seat},[["node_id",0]]]'
    record: TrainingRecord = {
        "version": TRAINING_DATA_VERSION,
        "game": game,
        "ply": 0,
        "seat": seat,
        "observation": create_observation(state, seat),
        "action_id": action_id,
        "legal_mask": [action_id],
        "visit_counts": {action_id: 9},
        "teacher_action_id": None,
        "provenance": {
            "teacher_type": "search_visits",
            "agent_spec": "heuristic:it=9",
            "agent_digest": None,
            "budget": {"iterations": 9},
        },
        "outcome": None,
        "value_mask": False,
        "truncated": True,
    }
    manifest: DatasetManifest = {
        "version": TRAINING_DATA_VERSION,
        "games": [{"version": TRAINING_DATA_VERSION, "game": game, "written_at_ns": 1, "record_count": 1}],
    }

    wire = json.dumps({"record": record, "manifest": manifest}, allow_nan=False)
    restored = json.loads(wire)
    assert restored == {"record": record, "manifest": manifest}
    assert observation_from_dict(restored["record"]["observation"]) == record["observation"]
