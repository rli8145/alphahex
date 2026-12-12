import json
import os
from collections import Counter
from copy import deepcopy
from dataclasses import replace

import pytest

from catan_engine.actions import Action, ActionType
from catan_engine.chance import derive_seed
from catan_engine.observation import OBSERVATION_VERSION
from catan_engine.state import GameConfig
from catan_eval.agents import create_agent
from catan_eval.arena import SUITES
from catan_eval.runner import play_game
from catan_ml import dataset as storage
from catan_ml.dataset import TrainingDataset, shard_content_digest, shard_set_digest, split_game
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
        return {"root_visits": self.visits, "target_budget": {"iterations": 5}, "teacher_observation": "fair"}


def append_capped(dataset, game, records):
    return dataset.append_game(game, records, winner=None, truncated=True)


def read_report(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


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
    append_capped(dataset, game, records)
    loaded = dataset.read()
    assert loaded.records == tuple(records)
    assert loaded.rejected_rows == loaded.missing_rows == loaded.rejected_headers == 0
    assert loaded.quarantine_paths == ()
    assert not (tmp_path / "quarantine").exists()
    assert game["seeds"] == {"runner_seed": 14, "board_seed": derive_seed(14, "board")}
    header = dataset.manifest()["games"][0]
    assert (header["record_count"], header["winner"], header["truncated"]) == (6, None, True)

    first = loaded.records[0]
    assert sorted(first["visit_counts"].values()) == [2, 3]
    assert first["visit_counts"][first["action_id"]] == 3
    assert set(first["visit_counts"]) < set(first["legal_mask"])
    assert first["observation"]["observation_version"] == OBSERVATION_VERSION
    assert "_state" not in first["observation"]
    assert "opponent_dev_cards" not in first["observation"]
    assert first["provenance"] == {
        "teacher_type": "search_visits",
        "teacher_observation": "fair",
        "agent_spec": "test:it=5",
        "agent_digest": "test-digest",
        "budget": {"iterations": 5},
    }
    assert all(row["outcome"] is None and not row["value_mask"] and row["truncated"] for row in loaded.records)


def test_finished_runner_game_uses_seat_outcome_and_ignores_coarse_policy(tmp_path):
    recorder = TrainingRecorder(game_id="finished", seed=14, board_suite="dev")
    run = play_game(
        ("heuristic:it=1,d=1,b=2", "heuristic:it=1,d=1,b=2"),
        seed=14,
        config=GameConfig(target_vp=2),
        on_action=recorder.on_action,
    )
    assert run.winner in (0, 1) and not run.truncated
    dataset = TrainingDataset(tmp_path)
    dataset.append_game(recorder.game, recorder.finish(run), winner=run.winner, truncated=run.truncated)
    rows = dataset.read().records
    assert {row["seat"] for row in rows} == {0, 1}
    assert all(row["outcome"] == int(row["seat"] == run.winner) for row in rows)
    assert all(row["value_mask"] and not row["truncated"] for row in rows)
    assert all(row["provenance"]["teacher_type"] == "value_only" and not row["visit_counts"] for row in rows)
    assert all(row["provenance"]["teacher_observation"] == "fair" for row in rows)


@pytest.mark.parametrize(
    ("spec", "access"),
    [
        ("random", "fair"),
        ("greedy", "fair"),
        ("heuristic:it=1,d=1,b=2", "fair"),
        ("mcts", "fair"),
        ("optimal", "fair"),
        ("legacy", "privileged"),
    ],
)
def test_recorder_uses_each_registered_agents_observation_access(spec, access):
    recorder = TrainingRecorder(game_id="registered", seed=14, board_suite="dev")
    result = play_game((spec, "random"), seed=14, starting_player=0, max_actions=1, on_action=recorder.on_action)
    row, = recorder.finish(result)
    assert row["provenance"]["teacher_observation"] == access
    assert row["provenance"]["teacher_type"] == "value_only"


def test_unregistered_agent_defaults_to_privileged_even_with_registered_identity():
    class GreedyWrapper(VisitTeacher):
        def describe(self):
            return create_agent("greedy").describe()

        def last_decision_info(self):
            return {"root_visits": self.visits}

    recorder = TrainingRecorder(game_id="unregistered", seed=14, board_suite="dev")
    result = play_game(
        (GreedyWrapper(), "random"), seed=14, starting_player=0, max_actions=1, on_action=recorder.on_action,
    )
    row, = recorder.finish(result)
    assert row["provenance"]["agent_spec"] == "greedy"
    assert row["provenance"]["teacher_observation"] == "privileged"
    assert not row["visit_counts"]


def test_recorder_rejects_fair_policy_telemetry_from_legacy():
    legacy = create_agent("legacy")
    legacy.last_decision_info = lambda: {"teacher_observation": "fair", "teacher_action_id": "imitation"}
    recorder = TrainingRecorder(game_id="legacy-telemetry", seed=14, board_suite="dev")
    result = play_game((legacy, "random"), seed=14, starting_player=0, max_actions=1, on_action=recorder.on_action)
    row, = recorder.finish(result)
    assert row["provenance"]["teacher_observation"] == "privileged"
    assert row["provenance"]["teacher_type"] == "value_only"
    assert row["teacher_action_id"] is None


def test_registry_v1_privileged_greedy_provenance_still_round_trips(tmp_path):
    recorder = TrainingRecorder(game_id="registry-v1", seed=14, board_suite="dev")
    result = play_game(
        ("greedy", "greedy"), seed=14, starting_player=0, max_actions=1, on_action=recorder.on_action,
    )
    historical_result = replace(
        result,
        agents=tuple({**identity, "registry_version": 1} for identity in result.agents),
        agent_observation_only=(None, None),
    )
    old_row, = recorder.finish(historical_result)
    new_row, = recorder.finish(result)
    assert old_row["provenance"]["teacher_observation"] == "privileged"
    assert new_row["provenance"]["teacher_observation"] == "fair"
    assert old_row["version"] == new_row["version"] == 1
    dataset = TrainingDataset(tmp_path)
    append_capped(dataset, recorder.game, [old_row])
    assert dataset.read().records == (old_row,)


def test_reader_quarantines_bad_rows_and_continues(tmp_path, capped_game):
    game, records = capped_game
    dataset = TrainingDataset(tmp_path)
    shard = append_capped(dataset, game, records)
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
    (report_path,) = loaded.quarantine_paths
    assert report_path.parent == tmp_path / "quarantine"
    report = read_report(report_path)
    assert [rejected["line"] for rejected in report] == [3, 4, 5, 6]
    assert all(rejected["shard"] == shard.name and rejected["version"] == TRAINING_DATA_VERSION for rejected in report)
    assert [rejected["raw"] for rejected in report] == lines[2:6]
    reasons = ("Expecting value", "unsupported training data version", "legal_mask", "non-finite")
    for rejected, expected in zip(report, reasons, strict=True):
        assert expected in rejected["reason"]


def test_reader_reports_corrupt_header_and_missing_rows(tmp_path, capped_game):
    game, records = capped_game
    dataset = TrainingDataset(tmp_path)
    path = append_capped(dataset, game, records[:2])
    header, first, _ = path.read_bytes().splitlines(keepends=True)
    path.write_bytes(header + first)

    second_game = {**game, "game_id": "corrupt-header"}
    second_path = append_capped(dataset, second_game, [{**records[0], "game": second_game}])
    _, second = second_path.read_bytes().splitlines(keepends=True)
    second_path.write_bytes(b'{"version":0}\n' + second)

    loaded = dataset.read()
    assert loaded.records == (records[0],)
    assert (loaded.rejected_rows, loaded.missing_rows, loaded.rejected_headers) == (1, 1, 1)
    reports = {rows[0]["shard"]: rows for rows in map(read_report, loaded.quarantine_paths)}
    assert "missing 1 of 2 declared rows" in reports[path.name][0]["reason"]
    assert "unsupported training data version" in reports[second_path.name][0]["reason"]
    assert reports[second_path.name][1]["reason"] == "unreadable shard header"

    # Rereading reuses the reports and still counts the same problems.
    written = sorted((tmp_path / "quarantine").iterdir())
    stamps = [entry.stat().st_mtime_ns for entry in written]
    for _ in range(3):
        assert dataset.read() == loaded
    assert sorted((tmp_path / "quarantine").iterdir()) == written
    assert [entry.stat().st_mtime_ns for entry in written] == stamps
    assert len(written) == 2
    with pytest.raises(ValueError, match="invalid shard header"):
        dataset.manifest()


def test_interrupted_write_keeps_old_shard(tmp_path, capped_game, monkeypatch):
    game, records = capped_game
    dataset = TrainingDataset(tmp_path)
    shard = append_capped(dataset, game, records)
    previous = shard.read_bytes()
    encode = storage._json_line

    def interrupt_after_first_record(value):
        if value.get("ply") == 1:
            raise OSError("simulated interruption during shard write")
        return encode(value)

    with monkeypatch.context() as patch:
        patch.setattr(storage, "_json_line", interrupt_after_first_record)
        with pytest.raises(OSError, match="simulated interruption"):
            append_capped(dataset, game, records[:3])

    assert shard.read_bytes() == previous
    assert dataset.read().records == tuple(records)
    assert list(tmp_path.iterdir()) == [shard]


def test_recent_games_and_deterministic_splits(tmp_path, capped_game, monkeypatch):
    game, records = capped_game
    dataset = TrainingDataset(tmp_path)
    times = iter(range(1, 200))
    monkeypatch.setattr(storage, "time_ns", lambda: next(times))
    games = [
        {**game, "game_id": f"game-{index}", "seeds": {**game["seeds"], "runner_seed": index}} for index in range(60)
    ]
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
        append_capped(dataset, entry, [{**record, "game": entry} for record in records[:2]])
    assert [header["game"] for header in dataset.manifest()["games"]] == selected
    for entry in selected:
        partition = dataset.read(split=expected[entry["game_id"]]).records
        assert [row["game"] for row in partition] == [entry, entry]
    assert [row["game"] for row in dataset.read(recent_games=1).records] == [games[-1], games[-1]]
    assert not dataset.read(recent_games=0).records


def test_seat_swapped_games_share_a_split(capped_game):
    game, _ = capped_game
    seen = set()
    for seed in range(200):
        seeds = {"runner_seed": seed, "board_seed": derive_seed(seed, "board")}
        pair = [
            {**game, "game_id": f"{seed}-a{seat}", "seeds": seeds, "pair_id": f"pair-{seed}"} for seat in (0, 1)
        ]
        (split,) = {split_game(entry) for entry in pair}
        seen.add(split)
    assert seen == {"train", "val", "eval"}


def test_pair_with_different_runner_seeds_stays_together(tmp_path, capped_game):
    game, records = capped_game
    dataset = TrainingDataset(tmp_path)
    games = [
        {**game, "game_id": f"game-{seed}", "seeds": {**game["seeds"], "runner_seed": seed}}
        for seed in (1, 0)
    ]
    assert [split_game(entry) for entry in games] == ["train", "val"]
    for entry in games:
        entry["pair_id"] = "pair-with-different-seeds"
        append_capped(dataset, entry, [{**records[0], "game": entry}])

    assignment = "val"  # The group uses the lower runner seed, 0.
    # Membership, not order: two quick writes can share a timestamp on Windows, and the
    # read order then falls back to game ID.
    by_id = lambda rows: sorted(rows, key=lambda row: row["game_id"])  # noqa: E731
    for split in ("train", "val", "eval"):
        expected = by_id(games) if split == assignment else []
        assert by_id([row["game"] for row in dataset.read(split=split).records]) == expected


@pytest.mark.parametrize("pair_ids", [("arena-a", "arena-b"), ("arena-a", None)])
def test_games_sharing_a_seed_keep_its_original_split(tmp_path, capped_game, pair_ids):
    game, records = capped_game
    dataset = TrainingDataset(tmp_path)
    for index, pair_id in enumerate(pair_ids):
        entry = {**game, "game_id": f"game-{index}", "seeds": {**game["seeds"], "runner_seed": 0}}
        if pair_id is not None:
            entry["pair_id"] = pair_id
        append_capped(dataset, entry, [{**records[0], "game": entry}])

    assert len(dataset.read(split="val").records) == 2
    assert not dataset.read(split="train").records
    assert not dataset.read(split="eval").records


@pytest.mark.parametrize(
    ("suite_splits", "assignment"),
    [({}, "val"), ({"dev": "train", "self-play": "val"}, "val"),
     ({"dev": "eval", "self-play": "val"}, "eval")],
)
def test_cross_suite_pair_connects_games_transitively(tmp_path, capped_game, suite_splits, assignment):
    game, records = capped_game
    dataset = TrainingDataset(tmp_path)
    identities = [("self-play", 1, "cross-suite"), ("dev", 0, "cross-suite"), ("dev", 0, "other-pair")]
    for index, (suite, seed, pair_id) in enumerate(identities):
        entry = {
            **game, "game_id": f"game-{index}", "board_suite": suite, "pair_id": pair_id,
            "seeds": {**game["seeds"], "runner_seed": seed},
        }
        append_capped(dataset, entry, [{**records[0], "game": entry}])

    for split in ("train", "val", "eval"):
        assert len(dataset.read(split=split, suite_splits=suite_splits).records) == (3 if split == assignment else 0)


@pytest.mark.parametrize("heldout_suite", ["heldout", "heldout2"])
def test_heldout_seed_moves_the_whole_pair_to_eval(tmp_path, capped_game, monkeypatch, heldout_suite):
    game, records = capped_game
    dataset = TrainingDataset(tmp_path)
    times = iter((1, 2))
    monkeypatch.setattr(storage, "time_ns", lambda: next(times))
    heldout, peer = games = [
        {**game, "game_id": f"game-{seed}", "pair_id": "heldout-pair",
         "seeds": {**game["seeds"], "runner_seed": seed}}
        for seed in (SUITES[heldout_suite][0], 1)
    ]
    for entry in games:
        append_capped(dataset, entry, [{**records[0], "game": entry}])

    suite_splits = {"dev": "train"}
    assert split_game(heldout, suite_splits=suite_splits) == "eval"
    assert split_game(peer, suite_splits=suite_splits) == "train"
    assert not dataset.read(split="train", suite_splits=suite_splits).records
    assert not dataset.read(split="val", suite_splits=suite_splits).records
    assert [row["game"] for row in dataset.read(split="eval", suite_splits=suite_splits).records] == games
    recent = dataset.read(recent_games=1, split="eval", suite_splits=suite_splits)
    assert [row["game"] for row in recent.records] == [peer]


@pytest.mark.parametrize("suite", ["dev", "heldout", "heldout2", "self-play"])
@pytest.mark.parametrize("heldout_suite", ["heldout", "heldout2"])
def test_heldout_runner_seeds_are_always_eval(capped_game, suite, heldout_suite):
    game, _ = capped_game
    for seed in (SUITES[heldout_suite][0], SUITES[heldout_suite][-1]):
        entry = {**game, "board_suite": suite, "seeds": {**game["seeds"], "runner_seed": seed}}
        assert split_game(entry) == "eval"
        assert split_game(entry, suite_splits={suite: "train"}) == "eval"


@pytest.mark.parametrize("suite", ["heldout", "heldout2", "heldout-future"])
def test_heldout_suite_label_forces_eval_even_without_a_reserved_seed(capped_game, suite):
    game, _ = capped_game
    entry = {**game, "board_suite": suite, "seeds": {**game["seeds"], "runner_seed": 1}}
    assert split_game(entry, suite_splits={suite: "train"}) == "eval"


@pytest.mark.parametrize("split", ["train", "val"])
def test_arena_development_seeds_cannot_be_assigned_to_training_or_validation(tmp_path, capped_game, split):
    metadata, records = capped_game
    seed = SUITES["dev2"][0]
    game = {**metadata, "board_suite": "self-play", "seeds": {**metadata["seeds"], "runner_seed": seed}}
    dataset = TrainingDataset(tmp_path)
    append_capped(dataset, game, [{**records[0], "game": game}])
    suite_splits = {"self-play": split}
    message = f"{split} game runner_seed {seed} is in the arena dev2 seed suite"

    with pytest.raises(ValueError, match=message):
        split_game(game, suite_splits=suite_splits)
    with pytest.raises(ValueError, match=message):
        dataset.read(split=split, suite_splits=suite_splits)
    assert dataset.read().records[0]["game"] == game


@pytest.mark.parametrize("teacher_type", ["search_visits", "heuristic_imitation"])
def test_writer_rejects_policy_targets_from_a_privileged_teacher(tmp_path, capped_game, teacher_type):
    game, records = capped_game
    row = deepcopy(records[0])
    row["provenance"].update(teacher_type=teacher_type, teacher_observation="privileged")
    if teacher_type == "heuristic_imitation":
        row.update(visit_counts={}, teacher_action_id=row["action_id"])
    dataset = TrainingDataset(tmp_path)
    with pytest.raises(ValueError, match="require teacher_observation 'fair'"):
        append_capped(dataset, game, [row])
    assert not list(tmp_path.iterdir())

    row["provenance"]["teacher_observation"] = "fair"
    append_capped(dataset, game, [row])
    assert dataset.read().records == (row,)


@pytest.mark.parametrize(
    ("telemetry", "teacher_type", "has_visits", "has_teacher_action"),
    [
        ({"teacher_observation": "fair"}, "search_visits", True, False),
        ({"teacher_observation": "privileged"}, "value_only", False, False),
        ({}, "value_only", False, False),
        ({"teacher_observation": "fair", "root_visits": {}}, "heuristic_imitation", False, True),
    ],
)
def test_recorder_keeps_only_usable_policy_targets(tmp_path, telemetry, teacher_type, has_visits, has_teacher_action):
    class BothTargets(VisitTeacher):
        def last_decision_info(self):
            return {"root_visits": self.visits, "teacher_action_id": next(iter(self.visits)), **telemetry}

    recorder = TrainingRecorder(game_id="targets", seed=14, board_suite="dev", pair_id="targets-pair")
    result = play_game((BothTargets(), BothTargets()), seed=14, max_actions=2, on_action=recorder.on_action)
    dataset = TrainingDataset(tmp_path)
    append_capped(dataset, recorder.game, recorder.finish(result))
    rows = dataset.read().records
    assert len(rows) == 2
    for row in rows:
        assert row["game"]["pair_id"] == "targets-pair"
        assert row["provenance"]["teacher_type"] == teacher_type
        assert row["provenance"]["teacher_observation"] == telemetry.get("teacher_observation", "privileged")
        assert bool(row["visit_counts"]) == has_visits
        assert (row["teacher_action_id"] is not None) == has_teacher_action


def test_recorder_rejects_unknown_teacher_observation():
    class Mislabelled(VisitTeacher):
        def last_decision_info(self):
            return {"teacher_observation": "honest"}

    recorder = TrainingRecorder(game_id="mislabelled", seed=14, board_suite="dev")
    with pytest.raises(ValueError, match="teacher_observation must be"):
        play_game((Mislabelled(), Mislabelled()), seed=14, max_actions=1, on_action=recorder.on_action)


def test_rows_must_agree_with_the_shard_outcome(tmp_path, capped_game):
    game, records = capped_game
    rows = [
        {**record, "outcome": int(record["seat"] == 0), "value_mask": True, "truncated": False}
        for record in records
    ]
    dataset = TrainingDataset(tmp_path)
    with pytest.raises(ValueError, match="does not match shard winner"):
        dataset.append_game(game, rows, winner=1, truncated=False)
    with pytest.raises(ValueError, match="does not match shard"):
        append_capped(dataset, game, rows)
    for winner, truncated in ((None, False), (0, True), (2, False), (True, False)):
        with pytest.raises(ValueError, match="winner|truncated"):
            dataset.append_game(game, [], winner=winner, truncated=truncated)

    shard = dataset.append_game(game, rows, winner=0, truncated=False)
    header, *lines = shard.read_bytes().splitlines(keepends=True)
    flipped = {**rows[1], "outcome": 1 - rows[1]["outcome"]}
    lines[1] = (json.dumps(flipped) + "\n").encode()
    lines[2] = (json.dumps(records[2]) + "\n").encode()
    shard.write_bytes(b"".join([header, *lines]))

    loaded = dataset.read()
    assert loaded.records == (rows[0], *rows[3:])
    reasons = [row["reason"] for row in read_report(loaded.quarantine_paths[0])]
    assert reasons == ["row outcome does not match shard winner", "row truncated flag does not match shard"]


@pytest.mark.parametrize("during", ["validate_shard", "validate_record"])
def test_writer_can_replace_a_shard_while_it_is_being_validated(tmp_path, capped_game, monkeypatch, during):
    """On Windows an open reader handle would make the writer's rename fail."""
    game, records = capped_game
    dataset = TrainingDataset(tmp_path)
    append_capped(dataset, game, records)
    original = getattr(storage, during)
    replaced = []

    def replace_then_validate(*args, **kwargs):
        if not replaced:
            replaced.append(True)
            append_capped(dataset, game, records[:2])
        return original(*args, **kwargs)

    # No retries: the rename must succeed because the reader has closed the file.
    monkeypatch.setattr(storage, "_RETRY_DELAYS_S", ())
    with monkeypatch.context() as patch:
        patch.setattr(storage, during, replace_then_validate)
        dataset.read()
    assert replaced
    assert dataset.read().records == tuple(records[:2])


def test_replace_retries_permission_errors_with_backoff(tmp_path, capped_game, monkeypatch):
    game, records = capped_game
    dataset = TrainingDataset(tmp_path)
    replace_file = os.replace
    delays = []
    failures = [PermissionError("held"), PermissionError("held")]

    def flaky_replace(source, target):
        if failures:
            raise failures.pop()
        replace_file(source, target)

    monkeypatch.setattr(storage.os, "replace", flaky_replace)
    monkeypatch.setattr(storage, "sleep", delays.append)
    shard = append_capped(dataset, game, records)
    assert delays == list(storage._RETRY_DELAYS_S[:2])
    assert list(tmp_path.iterdir()) == [shard]

    def always_held(source, target):
        raise PermissionError("held")

    previous = shard.read_bytes()
    monkeypatch.setattr(storage.os, "replace", always_held)
    with pytest.raises(PermissionError):
        append_capped(dataset, game, records[:1])
    assert shard.read_bytes() == previous
    assert list(tmp_path.iterdir()) == [shard]


def test_unwritable_quarantine_still_returns_counts(tmp_path, capped_game, monkeypatch):
    game, records = capped_game
    dataset = TrainingDataset(tmp_path)
    shard = append_capped(dataset, game, records[:2])
    shard.write_bytes(shard.read_bytes() + b"not json\n")

    def read_only(path, rows):
        raise PermissionError("read-only dataset root")

    monkeypatch.setattr(storage, "_write_jsonl", read_only)
    loaded = dataset.read()
    assert loaded.records == tuple(records[:2])
    assert loaded.rejected_rows == 1
    assert loaded.quarantine_paths == ()


def test_append_removes_only_stale_temp_files(tmp_path, capped_game):
    game, records = capped_game
    (tmp_path / "quarantine").mkdir()
    stale = [tmp_path / ".training-old.jsonl", tmp_path / "quarantine" / ".training-old.jsonl"]
    fresh = tmp_path / ".training-active.jsonl"
    for path in (*stale, fresh):
        path.write_bytes(b"partial")
    for path in stale:
        os.utime(path, (0, 0))
    append_capped(TrainingDataset(tmp_path), game, records)
    assert not any(path.exists() for path in stale)
    assert fresh.exists()


def test_reads_report_the_content_digest_of_each_shard_they_used(tmp_path, capped_game):
    game, records = capped_game
    dataset = TrainingDataset(tmp_path)
    append_capped(dataset, game, [{**records[0], "game": game}])
    first = dataset.read().shard_digests
    (name, digest), = first.items()
    assert digest == shard_content_digest((tmp_path / name).read_bytes())
    # Publishing the same game again changes only its write time.
    append_capped(dataset, game, [{**records[0], "game": game}])
    assert dataset.read().shard_digests == first
    append_capped(dataset, game, [{**row, "game": game} for row in records[:2]])
    assert dataset.read().shard_digests[name] != digest
    assert shard_set_digest(first) != shard_set_digest(dataset.read().shard_digests)
