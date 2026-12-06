from dataclasses import replace

import pytest

from catan_engine.actions import Action, ActionType, Phase
from catan_engine.chance import ChanceCounters, ChanceKind, RollOutcome, ScriptedChance, StealOutcome
from catan_engine.replay import (
    Replay,
    ReplayEvent,
    ReplayFormatError,
    ReplayHeader,
    ReplayRecorder,
    ReplayResult,
    StopReason,
    decode_replay,
    encode_replay,
    reconstruct,
    state_at,
)
from catan_engine.resources import Resource
from catan_engine.rules import apply_action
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
    assert replay.result == ReplayResult(None, (0, 0), StopReason.TURN_CAP, truncated=True)
    assert [state.to_dict() for state in reconstruct(replay)] == [initial.to_dict(), after.to_dict()]
    assert state_at(replay, 0).to_dict() == initial.to_dict()
    assert state_at(replay, 1).to_dict() == after.to_dict()
    with pytest.raises(IndexError, match="out of range"):
        state_at(replay, 2)


def test_recorder_rejects_skipped_or_duplicate_transitions():
    initial = initialize_game(GameConfig(starting_player=0))
    initial.phase = Phase.ROLL
    recorder = ReplayRecorder(initial)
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
        ReplayResult(None, (0, 0), StopReason.ACTION_CAP, truncated=True),
    )
    with pytest.raises(ReplayFormatError, match="invalid transition at ply 1.*not in the target hand"):
        list(reconstruct(replay))


def test_end_of_playback_validates_result_and_legacy_cannot_reconstruct():
    initial = initialize_game(seed=0)
    replay = ReplayRecorder(initial).finish(StopReason.ERROR)
    corrupted = replace(replay, result=replace(replay.result, final_vp=(0, 1)))
    with pytest.raises(ReplayFormatError, match="result differs"):
        state_at(corrupted, 0)

    legacy = decode_replay({"seed": 0, "action_log": []})
    with pytest.raises(ReplayFormatError, match="requires an archival replay"):
        list(reconstruct(legacy))
