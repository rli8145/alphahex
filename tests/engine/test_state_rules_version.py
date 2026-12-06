"""Rules-version policy for serialized game states."""

import pytest

from catan_engine.actions import Phase
from catan_engine.state import (
    LEGACY_RULES_VERSION,
    RULES_VERSION,
    GameState,
    UnsupportedStateVersion,
    initialize_game,
)


def _stale_award_state() -> GameState:
    state = initialize_game(seed=0)
    state.phase = Phase.MAIN
    state.players[0].roads = {11, 9, 10}
    state.longest_road_owner = 0  # v1 could keep the award with fewer than five roads.
    return state


def test_to_dict_writes_current_rules_version():
    assert initialize_game(seed=0).to_dict()["rules_version"] == RULES_VERSION


@pytest.mark.parametrize("version", [None, LEGACY_RULES_VERSION])
def test_active_legacy_game_must_be_restarted(version):
    data = _stale_award_state().to_dict()
    if version is None:
        del data["rules_version"]
    else:
        data["rules_version"] = version
    with pytest.raises(UnsupportedStateVersion, match="saved game predates rules v2; start a new game"):
        GameState.from_dict(data)


def test_legacy_load_of_finished_game_keeps_recorded_result():
    state = _stale_award_state()
    state.phase = Phase.GAME_OVER
    state.winner = 0
    data = state.to_dict()
    del data["rules_version"]
    del data["chance_counters"]

    loaded = GameState.from_dict(data)

    assert loaded.to_dict() == state.to_dict()
    assert loaded.phase == Phase.GAME_OVER
    assert loaded.longest_road_owner == loaded.winner == 0


@pytest.mark.parametrize("version", [2, RULES_VERSION])
def test_supported_active_games_keep_serialized_fields(version):
    state = _stale_award_state()
    data = state.to_dict()
    data["rules_version"] = version
    assert GameState.from_dict(data).to_dict() == state.to_dict()


@pytest.mark.parametrize("phase", [Phase.MAIN, Phase.GAME_OVER])
def test_newer_rules_version_is_rejected(phase):
    data = initialize_game(seed=0).to_dict()
    data["phase"] = phase.name
    data["rules_version"] = RULES_VERSION + 1
    with pytest.raises(UnsupportedStateVersion, match="rules_version.*newer than"):
        GameState.from_dict(data)
