import json
from dataclasses import replace

import pytest

from catan_engine import replay as replay_module
from catan_engine.actions import Action, ActionType, Phase
from catan_engine.chance import DrawOutcome
from catan_engine.dev_cards import DevCard
from catan_engine.observation import OBSERVATION_VERSION
from catan_engine.replay import (
    LegacyReplay,
    Replay,
    ReplayEvent,
    ReplayFormatError,
    ReplayHeader,
    ReplayResult,
    StopReason,
    decode_replay,
    encode_replay,
    list_replays,
    load_replay,
    player_view,
    save_replay,
    state_digest,
)
from catan_engine.resources import Resource
from catan_engine.rules import apply_action
from catan_engine.state import GameConfig, initialize_game


@pytest.fixture
def archive():
    state = initialize_game(GameConfig(starting_player=0), seed=13)
    state.phase = Phase.MAIN
    state.players[0].add_resources({Resource.WOOL: 1, Resource.GRAIN: 1, Resource.ORE: 1})
    state.players[0].dev_cards[DevCard.VICTORY_POINT] = 1
    action = Action(ActionType.BUY_DEV_CARD, 0)
    outcome = DrawOutcome(DevCard.KNIGHT)
    after = apply_action(state, action, outcome=outcome)
    return Replay(
        ReplayHeader(42, state, ({"name": "random", "seed": 42}, {"name": "legacy"})),
        (ReplayEvent(1, action, 0, (outcome,), {"deck": ["KNIGHT"]}),),
        ReplayResult(None, (1, 0), StopReason.ACTION_CAP, True, state_digest(after)),
    )


def test_replay_archive_round_trips_through_json(archive):
    encoded = json.loads(json.dumps(encode_replay(archive)))
    assert decode_replay(encoded) == archive


def test_player_view_exposes_public_resources_and_keeps_private_fields_private(archive):
    view = player_view(archive, 1)
    header = view["header"]
    initial = header["initial_state"]
    assert view["kind"] == "player_view"
    assert {"seed", "agents"}.isdisjoint(header)
    assert {"rng_seed", "dev_card_deck", "action_log", "chance_counters"}.isdisjoint(initial)
    assert initial["public_players"][0]["resources"]["WOOL"] == 1
    assert initial["public_players"][0]["visible_vp"] == 0
    assert initial["public_players"][0]["dev_card_count"] == 1
    assert initial["dev_cards_remaining"] == len(archive.header.initial_state.dev_card_deck)
    assert view["events"][0]["outcomes"] == [{"kind": "draw"}]
    assert "telemetry" not in view["events"][0]
    assert view["result"]["final_vp"] == [None, 0]
    assert player_view(archive, 0)["events"][0]["outcomes"] == [{"kind": "draw", "card": "KNIGHT"}]
    for seat in (0, 1):
        assert "_private" not in json.dumps(player_view(archive, seat))


@pytest.mark.parametrize("recorded_version", [None, 2])
def test_player_view_preserves_recorded_observation_version(archive, recorded_version):
    archive = replace(archive, header=replace(archive.header, observation_version=recorded_version))
    header = player_view(archive, 0)["header"]

    assert header["observation_version"] == recorded_version
    assert header["initial_state"]["observation_version"] == OBSERVATION_VERSION


@pytest.mark.parametrize(("section", "key", "value", "error"), [
    ("header", "replay_version", 3, "unsupported replay_version"),
    ("event", "ply", 0, "expected event ply 1"),
    ("event", "actor", 1, "event actor differs"),
    ("event", "outcomes", [], "unexpected chance outcomes"),
    ("result", "truncated", False, "truncated must be true"),
])
def test_decode_validates_replay_metadata_and_event_shape(archive, section, key, value, error):
    data = encode_replay(archive)
    target = data["events"][0] if section == "event" else data[section]
    target[key] = value
    with pytest.raises(ReplayFormatError, match=error):
        decode_replay(data)


def test_legacy_and_archive_file_helpers_remain_json_object_apis(tmp_path, monkeypatch, archive):
    monkeypatch.setattr(replay_module, "DEFAULT_REPLAY_DIR", tmp_path)
    legacy = {"seed": 13, "winner": 1, "final_score": [4, 5], "action_log": []}
    save_replay(legacy, str(tmp_path / "old.json"))
    save_replay(archive, str(tmp_path / "new.json"))
    assert "\n" not in (tmp_path / "new.json").read_text(encoding="utf-8")
    assert list_replays() == ["new.json", "old.json"]
    assert load_replay("old.json") == {**legacy, "kind": "legacy_summary"}
    assert decode_replay(load_replay("old.json")) == LegacyReplay(legacy)
    assert decode_replay(load_replay("new.json")) == archive


def test_replay_v1_archives_are_rejected_with_a_clear_error(archive):
    data = encode_replay(archive)
    data["header"]["replay_version"] = 1
    with pytest.raises(ReplayFormatError, match="replay_version 1 archives are no longer supported.*re-record"):
        decode_replay(data)
