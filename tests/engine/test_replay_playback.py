import json
from dataclasses import replace
from hashlib import sha256

import pytest

from catan_engine import replay as replay_module
from catan_engine.actions import Action, ActionType, Phase
from catan_engine.chance import (
    ChanceCounters,
    ChanceKind,
    DrawOutcome,
    RollOutcome,
    ScriptedChance,
    SeededChance,
    StealOutcome,
)
from catan_engine.dev_cards import DevCard
from catan_engine.observation import OBSERVATION_VERSION
from catan_engine.replay import (
    FailureKind,
    Replay,
    ReplayEvent,
    ReplayFailure,
    ReplayFormatError,
    ReplayHeader,
    ReplayRecorder,
    ReplayResult,
    StopReason,
    decode_replay,
    encode_replay,
    player_view,
    reconstruct,
    state_at,
    state_digest,
)
from catan_engine.resources import Resource
from catan_engine.rules import apply_action, get_legal_actions
from catan_engine.state import GameConfig, initialize_game


def test_recorder_and_playback_use_the_snapshot_and_absolute_chance_counters():
    initial = initialize_game(GameConfig(starting_player=1), seed=22)
    initial.phase = Phase.ROLL
    initial.chance_counters = ChanceCounters(roll=7, steal=4, draw=2)
    initial.action_log.append(Action(ActionType.END_TURN, 0).to_dict())
    recorder = ReplayRecorder(initial, seed=77, engine_git_sha="test-sha")
    roll = Action(ActionType.ROLL_DICE, 1)
    chance = ScriptedChance({(ChanceKind.ROLL, 7): RollOutcome(8)})
    after = apply_action(initial, roll, chance=chance)
    recorder.record(after, telemetry={"visits": 10})
    replay = decode_replay(encode_replay(recorder.finish(StopReason.TURN_CAP)))

    assert replay.header.seed == 77
    assert replay.header.initial_state.rng_seed == 22
    assert replay.header.engine_git_sha == "test-sha"
    assert replay.events == (ReplayEvent(1, roll, 1, (RollOutcome(8),), {"visits": 10}),)
    expected_digest = sha256(json.dumps(after.to_dict(), sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert replay.result == ReplayResult(None, (0, 0), StopReason.TURN_CAP, True, expected_digest)
    assert [state.to_dict() for state in reconstruct(replay)] == [initial.to_dict(), after.to_dict()]
    assert state_at(replay, 0).to_dict() == initial.to_dict()
    assert state_at(replay, 1).to_dict() == after.to_dict()
    with pytest.raises(IndexError, match="out of range"):
        state_at(replay, 2)


def test_recorder_rejects_skipped_or_duplicate_transitions():
    initial = initialize_game(GameConfig(starting_player=0))
    initial.phase = Phase.ROLL
    recorder = ReplayRecorder(initial, seed=0)
    chance = ScriptedChance({(ChanceKind.ROLL, 0): RollOutcome(3)})
    first = apply_action(initial, Action(ActionType.ROLL_DICE, 0), chance=chance)
    second = apply_action(first, Action(ActionType.END_TURN, 0))

    with pytest.raises(ReplayFormatError, match="one successful action"):
        recorder.record(second)
    recorder.record(first)
    with pytest.raises(ReplayFormatError, match="one successful action"):
        recorder.record(first)
    recorder.record(second)
    assert len(recorder.finish(StopReason.ACTION_CAP).events) == 2


def test_reconstruct_rejects_impossible_scripted_chance():
    state = initialize_game(GameConfig(starting_player=0))
    state.phase = Phase.STEAL
    state.legal_steal_targets = [1]
    state.players[1].resources[Resource.ORE] = 1
    action = Action(ActionType.STEAL_RESOURCE, 0, {"target_player": 1})
    replay = Replay(
        ReplayHeader(0, state),
        (ReplayEvent(1, action, 0, (StealOutcome(Resource.BRICK),)),),
        ReplayResult(None, (0, 0), StopReason.ACTION_CAP, True, state_digest(state)),
    )
    with pytest.raises(ReplayFormatError, match="invalid transition at ply 1.*not in the target hand"):
        list(reconstruct(replay))


def test_end_of_playback_validates_result_and_legacy_cannot_reconstruct():
    initial = initialize_game(seed=0)
    replay = ReplayRecorder(initial, seed=0).finish(StopReason.ACTION_CAP)
    corrupted = replace(replay, result=replace(replay.result, final_vp=(0, 1)))
    with pytest.raises(ReplayFormatError, match="result differs"):
        state_at(corrupted, 0)

    legacy = decode_replay({"seed": 0, "action_log": []})
    with pytest.raises(ReplayFormatError, match="requires an archival replay"):
        list(reconstruct(legacy))


def test_reconstruction_checks_digest_after_a_legal_changed_late_roll():
    state = initialize_game(GameConfig(starting_player=0))
    state.phase = Phase.ROLL
    recorder = ReplayRecorder(state, seed=0)
    state = apply_action(state, Action(ActionType.ROLL_DICE, 0), outcome=RollOutcome(3))
    recorder.record(state)
    state = apply_action(state, Action(ActionType.END_TURN, 0))
    recorder.record(state)
    state = apply_action(state, Action(ActionType.ROLL_DICE, 1), outcome=RollOutcome(8))
    recorder.record(state)

    data = encode_replay(recorder.finish(StopReason.ACTION_CAP))
    data["events"][-1]["outcomes"][0]["total"] = 6
    corrupted = decode_replay(data)

    with pytest.raises(ReplayFormatError, match="final_state_digest differs"):
        state_at(corrupted, 3)


def test_reconstruction_detects_a_tampered_initial_deck():
    state = initialize_game(GameConfig(starting_player=0))
    state.phase = Phase.MAIN
    state.players[0].add_resources({Resource.WOOL: 1, Resource.GRAIN: 1, Resource.ORE: 1})
    state.dev_card_deck = [DevCard.KNIGHT, DevCard.MONOPOLY, DevCard.VICTORY_POINT]
    recorder = ReplayRecorder(state, seed=0)
    bought = apply_action(state, Action(ActionType.BUY_DEV_CARD, 0), outcome=DrawOutcome(DevCard.KNIGHT))
    recorder.record(bought)
    data = encode_replay(recorder.finish(StopReason.ACTION_CAP))
    data["header"]["initial_state"]["dev_card_deck"].reverse()

    with pytest.raises(ReplayFormatError, match="final_state_digest differs"):
        list(reconstruct(decode_replay(data)))


@pytest.mark.parametrize("foreign_seed", [False, True])
def test_recorder_rejects_a_state_with_a_foreign_board_or_seed(foreign_seed):
    initial = initialize_game(GameConfig(starting_player=0), seed=0)
    initial.phase = Phase.ROLL
    recorder = ReplayRecorder(initial, seed=0)
    if foreign_seed:
        foreign = initial.clone()
        foreign.rng_seed = 9
    else:
        foreign = initialize_game(initial.config, seed=9)
        foreign.phase = Phase.ROLL
        foreign.rng_seed = initial.rng_seed
    roll = Action(ActionType.ROLL_DICE, 0)
    with pytest.raises(ReplayFormatError, match="state from the same game"):
        recorder.record(apply_action(foreign, roll, outcome=RollOutcome(4)))
    recorder.record(apply_action(initial, roll, outcome=RollOutcome(4)))


@pytest.mark.parametrize("kind", list(FailureKind))
def test_failure_metadata_is_required_only_for_errors_and_redacts_detail(kind):
    initial = initialize_game(seed=0)
    recorder = ReplayRecorder(initial, seed=0)
    failure = ReplayFailure(1, kind, "private runner detail")
    with pytest.raises(ReplayFormatError, match="failure is required exactly when"):
        recorder.finish(StopReason.ERROR)
    with pytest.raises(ReplayFormatError, match="failure is required exactly when"):
        recorder.finish(StopReason.ACTION_CAP, failure=failure)

    replay = decode_replay(encode_replay(recorder.finish(StopReason.ERROR, failure=failure)))
    assert replay.result.failure == failure
    assert state_at(replay, 0).to_dict() == initial.to_dict()
    view = player_view(replay, 0)["result"]
    assert view["failure"] == {"seat": 1, "kind": kind.value}
    assert "final_state_digest" not in view


@pytest.mark.parametrize("value", [float("nan"), {1, 2}])
def test_recorder_validates_agents_and_telemetry_before_recording(value):
    initial = initialize_game(GameConfig(starting_player=0))
    initial.phase = Phase.MAIN
    with pytest.raises(ReplayFormatError, match="agents must be JSON-serializable"):
        ReplayRecorder(initial, seed=0, agents=({"options": value}, None))

    recorder = ReplayRecorder(initial, seed=0)
    after = apply_action(initial, Action(ActionType.END_TURN, 0))
    with pytest.raises(ReplayFormatError, match="telemetry must be JSON-serializable"):
        recorder.record(after, telemetry={"latency_ms": value})
    recorder.record(after, telemetry={"latency_ms": 1.25, "phase": "MAIN", "fallback": False})
    assert len(recorder.finish(StopReason.ACTION_CAP).events) == 1


def test_recorder_defaults_to_current_observation_version_and_git_dirty_flag(monkeypatch):
    monkeypatch.setattr(replay_module, "_engine_git_info", lambda: ("test-sha", True))
    with pytest.raises(TypeError, match="seed"):
        ReplayRecorder(initialize_game())

    recorder = ReplayRecorder(initialize_game(), seed=0)
    replay = decode_replay(encode_replay(recorder.finish(StopReason.ACTION_CAP)))
    assert replay.header.observation_version == OBSERVATION_VERSION
    assert replay.header.engine_git_sha == "test-sha"
    assert replay.header.engine_git_dirty is True


def _recorded_prefix(plies=60):
    initial = initialize_game(GameConfig(starting_player=0), seed=5)
    chance = SeededChance(5)
    recorder = ReplayRecorder(initial, seed=5, engine_git_sha="test-sha")
    state = initial
    for _ in range(plies):
        state = apply_action(state, get_legal_actions(state)[0], chance=chance)
        recorder.record(state)
    return recorder, state


def test_final_state_digest_is_pinned_for_a_short_seeded_game():
    """A change here means the state schema, chance sampling, or rules changed: bump versions."""
    recorder, state = _recorded_prefix()
    replay = decode_replay(encode_replay(recorder.finish(StopReason.ACTION_CAP)))
    assert replay.header.replay_version == 2
    assert replay.result.final_state_digest == state_digest(state)
    assert replay.result.final_state_digest == "364d36ef5abd0b9afb7d1287c839cd4ab3e2649d5f53f7ad475721f2be78d50e"


def test_agents_and_telemetry_are_stored_as_normalized_json():
    initial = initialize_game(GameConfig(starting_player=0))
    initial.phase = Phase.MAIN
    recorder = ReplayRecorder(initial, seed=0, agents=({"seeds": (1, 2)}, None))
    after = apply_action(initial, Action(ActionType.END_TURN, 0))
    recorder.record(after, telemetry={"latency_ms": 2, "path": (1, 2), "nested": {"k": [(3, 4)]}})
    replay = recorder.finish(StopReason.ACTION_CAP)
    assert replay.header.agents == ({"seeds": [1, 2]}, None)
    assert replay.events[0].telemetry == {"latency_ms": 2, "path": [1, 2], "nested": {"k": [[3, 4]]}}
    assert decode_replay(json.loads(json.dumps(encode_replay(replay)))) == replay


@pytest.mark.parametrize("bad", [{1: "x"}, {"a": {2: "x"}}, {"a": [{None: 1}]}, {True: 1}])
def test_non_string_keys_are_rejected_in_agents_and_telemetry(bad):
    initial = initialize_game(GameConfig(starting_player=0))
    initial.phase = Phase.MAIN
    with pytest.raises(ReplayFormatError, match="agents must use string keys"):
        ReplayRecorder(initial, seed=0, agents=(bad, None))
    recorder = ReplayRecorder(initial, seed=0)
    after = apply_action(initial, Action(ActionType.END_TURN, 0))
    with pytest.raises(ReplayFormatError, match="telemetry must use string keys"):
        recorder.record(after, telemetry=bad)


@pytest.mark.parametrize(("key", "value", "error"), [
    ("latency_ms", True, "latency_ms must be a non-negative number"),
    ("latency_ms", -0.5, "latency_ms must be a non-negative number"),
    ("latency_ms", "5", "latency_ms must be a non-negative number"),
    ("phase", 3, "phase must be a string"),
    ("fallback", 1, "fallback must be a boolean"),
])
def test_reserved_telemetry_keys_are_type_checked(key, value, error):
    initial = initialize_game(GameConfig(starting_player=0))
    initial.phase = Phase.MAIN
    recorder = ReplayRecorder(initial, seed=0)
    after = apply_action(initial, Action(ActionType.END_TURN, 0))
    with pytest.raises(ReplayFormatError, match=error):
        recorder.record(after, telemetry={key: value})
    data = encode_replay(_one_event_replay(initial, after))
    data["events"][0]["telemetry"] = {key: value}
    with pytest.raises(ReplayFormatError, match=error):
        decode_replay(data)


def _one_event_replay(initial, after):
    recorder = ReplayRecorder(initial, seed=0)
    recorder.record(after)
    return recorder.finish(StopReason.ACTION_CAP)
