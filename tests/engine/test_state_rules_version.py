"""Rules-version policy for serialized game states."""

import pytest

from catan_engine.actions import Phase
from catan_engine.resources import Resource
from catan_engine.state import (
    LEGACY_RULES_VERSION,
    RULES_VERSION,
    GameState,
    InvalidSavedState,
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


@pytest.mark.parametrize("version", [None, LEGACY_RULES_VERSION, 2, 3])
def test_active_legacy_game_must_be_restarted(version):
    data = _stale_award_state().to_dict()
    if version is None:
        del data["rules_version"]
    else:
        data["rules_version"] = version
    minimum = 2 if version in (None, LEGACY_RULES_VERSION) else RULES_VERSION
    with pytest.raises(UnsupportedStateVersion, match=f"saved game predates rules v{minimum}; start a new game"):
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


def test_current_active_games_keep_serialized_fields():
    state = _stale_award_state()
    assert GameState.from_dict(state.to_dict()).to_dict() == state.to_dict()


@pytest.mark.parametrize("version", [2, 3])
def test_finished_unlimited_bank_save_keeps_overstocked_hands(version):
    state = _stale_award_state()
    state.phase = Phase.GAME_OVER
    state.winner = 0
    state.players[0].resources[Resource.WOOL] = 24
    state.players[1].resources[Resource.WOOL] = 7
    data = state.to_dict()
    data["rules_version"] = version
    if version == 2:
        del data["chance_counters"]

    loaded = GameState.from_dict(data)

    assert loaded.to_dict() == state.to_dict()
    assert loaded.winner == 0


@pytest.mark.parametrize("holdings", [(10, 10), (1, -1)])
def test_current_active_save_rejects_impossible_bank_holdings(holdings):
    state = _stale_award_state()
    for player, amount in zip(state.players, holdings, strict=True):
        player.resources[Resource.WOOL] = amount
    with pytest.raises(InvalidSavedState, match="19-card bank") as raised:
        GameState.from_dict(state.to_dict())
    assert isinstance(raised.value, UnsupportedStateVersion)  # the games API maps this to HTTP 400


def test_games_api_returns_bad_request_for_impossible_v4_save():
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from catan_api.app import app

    state = _stale_award_state()
    state.players[0].resources[Resource.WOOL] = 20
    with TestClient(app) as client:
        response = client.post("/games/bot-step", json={"state": state.to_dict()})
    assert response.status_code == 400
    assert "19-card bank" in response.json()["detail"]


@pytest.mark.parametrize("phase", [Phase.MAIN, Phase.GAME_OVER])
def test_newer_rules_version_is_rejected(phase):
    data = initialize_game(seed=0).to_dict()
    data["phase"] = phase.name
    data["rules_version"] = RULES_VERSION + 1
    with pytest.raises(UnsupportedStateVersion, match="rules_version.*newer than"):
        GameState.from_dict(data)
