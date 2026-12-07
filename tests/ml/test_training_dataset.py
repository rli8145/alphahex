import json
from collections import Counter
from copy import deepcopy
from dataclasses import replace

import pytest

from catan_engine.actions import Action, ActionType
from catan_engine.chance import derive_seed
from catan_engine.observation import OBSERVATION_VERSION
from catan_engine.state import GameConfig
from catan_eval.runner import play_game
from catan_ml import dataset as storage
from catan_ml.dataset import TrainingDataset, split_game
from catan_ml.recording import TrainingRecorder
from catan_ml.schema import TRAINING_DATA_VERSION, canonical_action_id


class VisitTeacher:
    def describe(self):
        return {
            "registry_version": 1,
            "name": "test",
            "spec": "test:it=5",
            "config": {"iterations": 5},
            "model_digest": "test-digest",
        }

    def choose_action(self, observation, legal_actions, rng):
        samples = [legal_actions[0]] * 3 + [legal_actions[-1]] * 2
        self.visits = dict(Counter(canonical_action_id(action) for action in samples))
        return samples[0]

    def last_decision_info(self):
        return {"root_visits": self.visits, "target_budget": {"iterations": 5}}


@pytest.fixture
def capped_game():
    recorder = TrainingRecorder(game_id="capped-game", seed=14, board_suite="dev")
    result = play_game((VisitTeacher(), VisitTeacher()), seed=14, max_actions=6, on_action=recorder.on_action)
    assert result.truncated and result.winner is None
    return recorder.game, recorder.finish(result)


def test_canonical_ids_preserve_compound_actions_and_normalize_engine_keys():
    first = Action(ActionType.PLAY_ROAD_BUILDING, 0, {"edge_ids": [1, 2]})
    second = Action(ActionType.PLAY_ROAD_BUILDING, 0, {"edge_ids": [1, 3]})
    assert canonical_action_id(first) == '["PLAY_ROAD_BUILDING",0,[["edge_ids",[1,2]]]]'
    assert canonical_action_id(first) != canonical_action_id(second)
    assert canonical_action_id(first) != canonical_action_id(replace(first, player_id=1))

    discard = Action(ActionType.DISCARD, 0, {"resources": {"WOOL": 2, "ORE": 1}})
    reordered = replace(discard, payload={"resources": {"ORE": 1, "WOOL": 2}})
    changed = replace(discard, payload={"resources": {"ORE": 2, "WOOL": 1}})
    assert canonical_action_id(discard) == canonical_action_id(reordered)
    assert canonical_action_id(discard) != canonical_action_id(changed)

    plenty = Action(ActionType.PLAY_YEAR_OF_PLENTY, 0, {"resources": ["LUMBER", "ORE"]})
    flipped = replace(plenty, payload={"resources": ["ORE", "LUMBER"]})
    assert canonical_action_id(plenty) == canonical_action_id(flipped)


def test_runner_writer_reader_round_trip_with_exact_visits_and_masked_cap(tmp_path, capped_game):
    game, records = capped_game
    dataset = TrainingDataset(tmp_path)
    dataset.append_game(game, records)
    loaded = dataset.read()
    assert loaded.records == tuple(records)
    assert loaded.rejected_rows == loaded.missing_rows == loaded.rejected_headers == 0
    assert loaded.quarantine_path is None
    assert game["seed_pair"] == {"runner_seed": 14, "board_seed": derive_seed(14, "board")}
    assert dataset.manifest()["games"][0]["record_count"] == 6

    first = loaded.records[0]
    assert sorted(first["visit_counts"].values()) == [2, 3]
    assert first["visit_counts"][first["action_id"]] == 3
    assert set(first["visit_counts"]) < set(first["legal_mask"])
    assert first["observation"]["observation_version"] == OBSERVATION_VERSION
    assert "_state" not in first["observation"]
    assert "opponent_dev_cards" not in first["observation"]
    assert first["provenance"] == {
        "teacher_type": "search_visits",
        "agent_spec": "test:it=5",
        "agent_digest": "test-digest",
        "budget": {"iterations": 5},
    }
    assert all(row["outcome"] is None and not row["value_mask"] and row["truncated"] for row in loaded.records)


def test_finished_runner_game_uses_seat_outcome_and_ignores_legacy_policy(tmp_path):
    recorder = TrainingRecorder(game_id="finished", seed=14, board_suite="dev")
    run = play_game(
        ("heuristic:it=1,d=1,b=2", "heuristic:it=1,d=1,b=2"),
        seed=14,
        config=GameConfig(target_vp=2),
        on_action=recorder.on_action,
    )
    assert run.winner in (0, 1) and not run.truncated
    dataset = TrainingDataset(tmp_path)
    dataset.append_game(recorder.game, recorder.finish(run))
    rows = dataset.read().records
    assert {row["seat"] for row in rows} == {0, 1}
    assert all(row["outcome"] == int(row["seat"] == run.winner) for row in rows)
    assert all(row["value_mask"] and not row["truncated"] for row in rows)
    assert all(row["provenance"]["teacher_type"] == "value_only" and not row["visit_counts"] for row in rows)


def test_reader_quarantines_bad_rows_and_continues(tmp_path, capped_game):
    game, records = capped_game
    dataset = TrainingDataset(tmp_path)
    shard = dataset.append_game(game, records)
    lines = shard.read_text(encoding="utf-8").splitlines(keepends=True)
    wrong_version = {**records[2], "version": TRAINING_DATA_VERSION + 1}
    mismatch = {**records[3], "visit_counts": {canonical_action_id(Action(ActionType.END_TURN, 0)): 3}}
    nan_record = deepcopy(records[4])
    nan_record["provenance"]["budget"]["deadline_ms"] = float("nan")
    lines[2:6] = [
        '{"version":\n',
        json.dumps(wrong_version) + "\n",
        json.dumps(mismatch) + "\n",
        json.dumps(nan_record) + "\n",
    ]
    shard.write_text("".join(lines), encoding="utf-8", newline="\n")

    loaded = dataset.read()
    assert loaded.records == (records[0], records[5])
    assert loaded.rejected_rows == 4
    report = [json.loads(line) for line in loaded.quarantine_path.read_text(encoding="utf-8").splitlines()]
    assert [rejected["line"] for rejected in report] == [3, 4, 5, 6]
    assert all(rejected["shard"] == shard.name and rejected["version"] == TRAINING_DATA_VERSION for rejected in report)
    assert [rejected["raw"] for rejected in report] == lines[2:6]
    reasons = ("Expecting value", "unsupported training data version", "legal_mask", "non-finite")
    for rejected, expected in zip(report, reasons, strict=True):
        assert expected in rejected["reason"]


def test_reader_reports_corrupt_header_and_missing_rows(tmp_path, capped_game):
    game, records = capped_game
    dataset = TrainingDataset(tmp_path)
    path = dataset.append_game(game, records[:2])
    header, first, _ = path.read_bytes().splitlines(keepends=True)
    path.write_bytes(header + first)

    second_game = {**game, "game_id": "corrupt-header"}
    second_path = dataset.append_game(second_game, [{**records[0], "game": second_game}])
    _, second = second_path.read_bytes().splitlines(keepends=True)
    second_path.write_bytes(b'{"version":0}\n' + second)

    loaded = dataset.read()
    assert loaded.records == (records[0],)
    assert (loaded.rejected_rows, loaded.missing_rows, loaded.rejected_headers) == (1, 1, 1)
    report = [json.loads(line) for line in loaded.quarantine_path.read_text(encoding="utf-8").splitlines()]
    assert "missing 1 of 2 declared rows" in report[0]["reason"]
    assert "unsupported training data version" in report[1]["reason"]
    assert report[2]["reason"] == "unreadable shard header"
    with pytest.raises(ValueError, match="invalid shard header"):
        dataset.manifest()


def test_interrupted_write_keeps_old_shard(tmp_path, capped_game, monkeypatch):
    game, records = capped_game
    dataset = TrainingDataset(tmp_path)
    shard = dataset.append_game(game, records)
    previous = shard.read_bytes()
    encode = storage._json_line

    def interrupt_after_first_record(value):
        if value.get("ply") == 1:
            raise OSError("simulated interruption during shard write")
        return encode(value)

    with monkeypatch.context() as patch:
        patch.setattr(storage, "_json_line", interrupt_after_first_record)
        with pytest.raises(OSError, match="simulated interruption"):
            dataset.append_game(game, records[:3])

    assert shard.read_bytes() == previous
    assert dataset.read().records == tuple(records)
    assert list(tmp_path.iterdir()) == [shard]


def test_recent_games_and_deterministic_splits(tmp_path, capped_game, monkeypatch):
    game, records = capped_game
    dataset = TrainingDataset(tmp_path)
    times = iter(range(1, 200))
    monkeypatch.setattr(storage, "time_ns", lambda: next(times))
    games = [{**game, "game_id": f"game-{index}"} for index in range(60)]
    games += [{**game, "game_id": "heldout-position", "board_suite": "heldout"}]
    expected = {entry["game_id"]: split_game(entry) for entry in games}
    assert set(expected.values()) == {"train", "val", "eval"}
    assert expected["heldout-position"] == "eval"
    assert {entry["game_id"]: split_game(entry) for entry in reversed(games)} == expected
    assert split_game(games[0], suite_splits={"dev": "val"}) == "val"

    # Persist two positions per game. Every split read must retain both or neither.
    selected = [next(entry for entry in games if expected[entry["game_id"]] == split) for split in ("train", "val")]
    selected.append(games[-1])
    for entry in selected:
        dataset.append_game(entry, [{**record, "game": entry} for record in records[:2]])
    assert [header["game"] for header in dataset.manifest()["games"]] == selected
    for entry in selected:
        partition = dataset.read(split=expected[entry["game_id"]]).records
        assert [row["game"] for row in partition] == [entry, entry]
    assert [row["game"] for row in dataset.read(recent_games=1).records] == [games[-1], games[-1]]
    assert not dataset.read(recent_games=0).records
