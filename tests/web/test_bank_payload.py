from catan_api.state_payload import state_payload
from catan_engine.resources import Resource
from catan_engine.state import initialize_game


def test_state_payload_bank_counts_match_engine():
    state = initialize_game(seed=1)
    state.players[0].resources[Resource.ORE] = 4
    state.players[1].resources[Resource.ORE] = 2
    payload = state_payload(state)
    assert payload["bank_counts"] == {r.name: n for r, n in state.bank_counts().items()}
    assert payload["bank_counts"]["ORE"] == 13
    assert payload["bank_counts"]["LUMBER"] == 19
    assert state_payload(state)["board"] == state.to_dict()["board"]
