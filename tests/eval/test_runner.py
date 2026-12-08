import random

import pytest

from catan_engine.actions import Action, ActionType
from catan_engine.chance import SeededChance, derive_seed
from catan_engine.observation import OBSERVATION_VERSION, determinize
from catan_engine.replay import StopReason, decode_replay, encode_replay, reconstruct
from catan_engine.robber import eligible_steal_targets
from catan_engine.rules import roll_context
from catan_engine import simulator
from catan_engine.state import GameConfig, initialize_game
from catan_eval import runner


class FixedAgent:
    def __init__(self, draws=0):
        self.draws = draws
        self.seats = []
        self.first_draw = None

    def reset(self, seat):
        self.seats.append(seat)

    def choose_action(self, observation, legal, rng, *, deadline=None):
        if self.first_draw is None:
            self.first_draw = rng.random()
        for _ in range(self.draws):
            rng.random()
        assert "_state" not in observation
        for action in legal:
            if action.type == ActionType.BUY_DEV_CARD:
                return action
        if legal[0].type == ActionType.MOVE_ROBBER:
            state = determinize(observation, random.Random(0))
            for action in legal:
                if eligible_steal_targets(state, action.payload["hex_id"], action.player_id):
                    return action
        return legal[0]

    def last_decision_info(self):
        return {"source": "fixture"}


def test_agent_randomness_does_not_change_environment():
    seed = 2
    config = GameConfig(friendly_robber=False, target_vp=50)
    plain = (FixedAgent(), FixedAgent())
    noisy = (FixedAgent(17), FixedAgent(29))
    original = runner.play_game(plain, seed=seed, config=config, max_turns=60)
    changed = runner.play_game(noisy, seed=seed, config=config, max_turns=60)
    assert original.truncated and changed.truncated
    assert changed.state.to_dict() == original.state.to_dict()
    assert original.state.chance_counters.roll > 0
    assert original.state.chance_counters.steal > 0
    assert original.state.chance_counters.draw > 0
    assert original.state.rng_seed == derive_seed(seed, "board")
    for seat in range(2):
        assert plain[seat].seats == noisy[seat].seats == [seat]
        expected_draw = random.Random(derive_seed(seed, f"agent/{seat}")).random()
        assert plain[seat].first_draw == noisy[seat].first_draw == expected_draw


@pytest.mark.parametrize(
    ("max_turns", "max_actions", "reason"),
    [(0, 10, StopReason.TURN_CAP), (100, 1, StopReason.ACTION_CAP)],
)
def test_caps_are_draws_with_original_state(max_turns, max_actions, reason):
    game = runner.play_game(("random", "random"), seed=0, max_turns=max_turns, max_actions=max_actions)
    assert game.stop_reason == reason and game.truncated
    assert game.winner is None
    assert game.state.phase.name != "GAME_OVER"
    if max_actions == 1:
        assert game.final_score[0] != game.final_score[1]
        assert len(game.state.action_log) == 1


@pytest.mark.parametrize("kind", ["agent_crash", "illegal_action", "empty_legal_set"])
def test_runner_stops_and_records_failures(monkeypatch, kind):
    class BrokenAgent(FixedAgent):
        def choose_action(self, observation, legal, rng):
            if kind == "agent_crash":
                raise RuntimeError("broken agent")
            return Action(ActionType.END_TURN, observation["player_id"])

    if kind == "empty_legal_set":
        monkeypatch.setattr(runner, "get_legal_actions", lambda state: [])
    game = runner.play_game((BrokenAgent(), BrokenAgent()), seed=0, record_replay=True)
    assert game.stop_reason == StopReason.ERROR
    assert not game.truncated and game.winner is None
    assert game.failure.kind == kind and game.errors(kind) == 1
    assert not game.state.action_log and not game.replay.events


def test_runner_reports_recorder_failure_with_reconstructable_prefix(monkeypatch):
    record = runner.ReplayRecorder.record

    def fail_replay(self, state, *, telemetry):
        if len(state.action_log) == 2:
            raise RuntimeError("broken recorder")
        record(self, state, telemetry=telemetry)

    monkeypatch.setattr(runner.ReplayRecorder, "record", fail_replay)
    game = runner.play_game((FixedAgent(), FixedAgent()), seed=0, record_replay=True)

    assert game.stop_reason == StopReason.ERROR
    assert game.errors("recorder_error") == 1
    assert not game.replay_complete
    assert game.failure == runner.GameFailure(
        "recorder_error", game.state.current_player, game.state.phase,
        "broken recorder", ply=2, exception_type="RuntimeError",
    )
    replay = decode_replay(encode_replay(game.replay))
    assert len(replay.events) == 1
    assert replay.result.failure.detail.endswith("ply 2: RuntimeError: broken recorder")
    assert list(reconstruct(replay))[-1].to_dict() == game.state.to_dict()


def test_runner_returns_failure_when_recorder_cannot_open(monkeypatch):
    def fail_open(*args, **kwargs):
        raise OSError("cannot open recorder")

    monkeypatch.setattr(runner, "ReplayRecorder", fail_open)
    game = runner.play_game((FixedAgent(), FixedAgent()), seed=0, record_replay=True)

    assert game.stop_reason == StopReason.ERROR and game.winner is None
    assert game.replay is None and not game.replay_complete
    assert not game.decisions
    assert game.failure == runner.GameFailure(
        "recorder_error", game.state.current_player, game.state.phase,
        "cannot open recorder", ply=0, exception_type="OSError",
    )


def test_runner_excludes_unfinished_game_when_recorder_cannot_finish(monkeypatch):
    def fail_finish(*args, **kwargs):
        raise OSError("cannot finish recorder")

    monkeypatch.setattr(runner.ReplayRecorder, "finish", fail_finish)
    game = runner.play_game((FixedAgent(), FixedAgent()), seed=0, max_actions=1, record_replay=True)

    assert game.stop_reason == StopReason.ERROR and game.winner is None and not game.truncated
    assert game.replay is None and not game.replay_complete
    assert len(game.state.action_log) == 1
    assert game.failure == runner.GameFailure(
        "recorder_error", game.state.current_player, game.state.phase,
        "cannot finish recorder", ply=1, exception_type="OSError",
    )


def test_runner_replay_reconstructs_with_telemetry():
    seed = 1
    game = runner.play_game((FixedAgent(), FixedAgent()), seed=seed, max_turns=4, record_replay=True)
    replay = decode_replay(encode_replay(game.replay))
    assert replay.header.seed == seed
    assert replay.header.observation_version == OBSERVATION_VERSION
    assert replay.header.initial_state.to_dict() == initialize_game(seed=derive_seed(seed, "board")).to_dict()
    assert replay.events[0].telemetry["agent"] == {"source": "fixture"}
    assert replay.events[0].telemetry["latency_ms"] >= 0
    states = list(reconstruct(replay))
    chance = SeededChance(seed)
    for state, event in zip(states, replay.events):
        if event.action.type == ActionType.ROLL_DICE:
            assert event.outcomes == (chance.roll(state.chance_counters.roll, roll_context(state, event.actor)),)
    assert states[-1].to_dict() == game.state.to_dict()


@pytest.mark.parametrize("record_replay", [False, True])
def test_runner_treats_raising_telemetry_read_as_a_warning(record_replay):
    class BrokenTelemetry(FixedAgent):
        def last_decision_info(self):
            raise RuntimeError("telemetry unavailable")

    observed = []

    def on_action(state, action, info):
        observed.append(info)

    game = runner.play_game(
        (BrokenTelemetry(), BrokenTelemetry()), seed=0, max_actions=1, record_replay=record_replay, on_action=on_action,
    )

    assert game.stop_reason == StopReason.ACTION_CAP and game.failure is None
    assert len(game.state.action_log) == 1 and observed == [None]
    assert game.decisions[0].telemetry_error == "RuntimeError: telemetry unavailable"
    if record_replay:
        assert game.replay_complete and game.replay.events[0].telemetry["agent"] is None


def test_deadline_fallback_is_legal_and_reported_separately():
    game = runner.play_game(("random", "random"), seed=0, max_actions=1, deadline_s=0, record_replay=True)
    assert game.failure is None
    assert game.decisions[0].deadline_fallback
    assert game.replay.events[0].telemetry["fallback"]


def test_wrapped_legacy_fails_without_a_private_snapshot():
    class WrappedLegacy:
        def __init__(self):
            self.legacy = runner.create_agent("legacy")

        def choose_action(self, observation, legal, rng):
            return self.legacy.choose_action(observation, legal, rng)

    game = runner.play_game((WrappedLegacy(), "random"), seed=0, starting_player=0)
    assert game.stop_reason == StopReason.ERROR
    assert game.failure.kind == "agent_crash"
    assert "Frozen legacy requires a private _state snapshot" in game.failure.message
    assert not game.state.action_log


def test_runner_rejects_legacy_mutation_and_preserves_recorded_state(monkeypatch):
    def mutate(observation, legal, rng):
        observation["_state"].players[0].settlements.add(7)
        return legal[0]

    legacy = runner.create_agent("legacy")
    monkeypatch.setattr(legacy, "_choose", mutate)
    game = runner.play_game((legacy, legacy), seed=0, record_replay=True)
    assert game.stop_reason == StopReason.ERROR
    assert game.failure.kind == "agent_crash"
    assert "mutated" in game.failure.message
    assert not game.state.players[0].settlements and not game.state.action_log
    assert list(reconstruct(game.replay))[-1].to_dict() == game.state.to_dict()


def test_rule_config_keeps_board_seed_starting_seat():
    for seed in range(4):
        expected = random.Random(derive_seed(seed, "board")).randrange(2)
        game = runner.play_game(("random", "random"), seed=seed, config=GameConfig(target_vp=4), max_actions=0)
        assert game.state.config.starting_player == expected
        assert game.state.config.target_vp == 4


def test_simulator_averages_exclude_failed_games(monkeypatch):
    fields = {"truncated": False, "illegal_action_count": 0, "crash_count": 0, "replay_path": None}
    games = iter([
        {**fields, "winner": None, "stop_reason": "error", "turn_count": 1, "final_score": [1, 0]},
        {**fields, "winner": 0, "stop_reason": "finished", "turn_count": 21, "final_score": [15, 4]},
    ])
    monkeypatch.setattr(simulator, "run_game", lambda *args, **kwargs: next(games))
    summary = simulator.run_many_games(None, None, 2, save_replays=False)
    assert summary["failed_games"] == 1
    assert summary["average_turns"] == 21 and summary["average_final_vp"] == [15, 4]
