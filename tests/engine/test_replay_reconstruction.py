from pathlib import Path
from random import Random

import pytest

from catan_engine import replay as replay_module
from catan_engine.actions import ActionType, Phase
from catan_engine.chance import DrawOutcome, RollOutcome, SeededChance, StealOutcome, derive_seed
from catan_engine.replay import Replay, ReplayRecorder, StopReason, decode_replay, load_replay, player_view, reconstruct, save_replay
from catan_engine.rules import apply_action, get_legal_actions
from catan_engine.scoring import total_vp
from catan_engine.state import GameConfig, initialize_game


@pytest.mark.parametrize("seed", [4, 5, 23])
def test_reconstruct_complete_seeded_game(seed, tmp_path, monkeypatch):
    # The configurable five-card discard limit makes both seats discarding in
    # these short random games reproducible. Every move still uses normal rules.
    config = GameConfig(starting_player=0, target_vp=6, discard_limit=5, friendly_robber=False)
    initial = initialize_game(config, seed=derive_seed(seed, "board"))
    agent_rngs = [Random(derive_seed(seed, f"agent/{seat}")) for seat in (0, 1)]
    chance = SeededChance(seed)
    recorder = ReplayRecorder(initial, seed=seed, agents=({"name": "random"}, {"name": "random"}))
    states = [initial]
    for _ in range(1250):
        state = states[-1]
        action = agent_rngs[state.current_player].choice(get_legal_actions(state))
        after = apply_action(state, action, chance=chance)
        recorder.record(after)
        states.append(after)
        if after.phase == Phase.GAME_OVER:
            break
    else:
        pytest.fail(f"seed {seed} did not finish within 1,250 actions")

    monkeypatch.setattr(replay_module, "DEFAULT_REPLAY_DIR", tmp_path)
    path = Path(save_replay(recorder.finish(StopReason.FINISHED)))
    archive = decode_replay(load_replay(path.name))
    assert isinstance(archive, Replay)
    assert [event.action.type for event in archive.events[:8]] == [ActionType.PLACE_SETTLEMENT, ActionType.PLACE_ROAD] * 4
    assert states[0].phase == Phase.SETUP_SETTLEMENT
    assert states[8].phase == Phase.ROLL

    seven_plies = [
        event.ply for event in archive.events
        if event.outcomes == (RollOutcome(7),) and states[event.ply].pending_discards == {0, 1}
    ]
    assert seven_plies
    for ply in seven_plies:
        discards = archive.events[ply:ply + 2]
        assert [event.action.type for event in discards] == [ActionType.DISCARD, ActionType.DISCARD]
        assert {event.actor for event in discards} == {0, 1}
    for action_type, outcome_type in (
        (ActionType.STEAL_RESOURCE, StealOutcome),
        (ActionType.PLAY_KNIGHT, StealOutcome),
        (ActionType.BUY_DEV_CARD, DrawOutcome),
    ):
        assert any(
            event.action.type == action_type and isinstance(outcome, outcome_type)
            for event in archive.events for outcome in event.outcomes
        ), f"seed {seed} did not resolve chance for {action_type.name}"

    final = states[-1]
    assert archive.result.stop_reason == StopReason.FINISHED
    assert archive.result.winner == final.winner
    assert final.winner in (0, 1) and total_vp(final, final.winner) >= config.target_vp

    draws = [
        (event.ply, event.actor, outcome.card.name)
        for event in archive.events for outcome in event.outcomes if isinstance(outcome, DrawOutcome)
    ]
    for seat in (0, 1):
        view = player_view(archive, seat)
        initial_view = view["header"]["initial_state"]
        assert {"dev_card_deck", "rng_seed"}.isdisjoint(initial_view)
        assert {"dev_cards", "new_dev_cards"}.isdisjoint(initial_view["public_players"][1 - seat])
        for ply, actor, card_name in draws:
            expected = {"kind": "draw", "card": card_name} if actor == seat else {"kind": "draw"}
            assert view["events"][ply - 1]["outcomes"] == [expected]

    def forbidden_seeded_chance(*args, **kwargs):
        pytest.fail("reconstruction must use recorded outcomes")

    for method in ("__init__", "roll", "steal", "draw"):
        monkeypatch.setattr(SeededChance, method, forbidden_seeded_chance)
    # Reconstruction receives only the persisted archive and never calls the agents.
    for ply, (rebuilt, original) in enumerate(zip(reconstruct(archive), states, strict=True)):
        assert rebuilt.to_dict() == original.to_dict(), f"seed {seed} diverged at ply {ply}"
