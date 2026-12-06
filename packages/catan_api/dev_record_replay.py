"""Record a local agent match for the replay viewer."""

from __future__ import annotations

import argparse
import random
import sys
from uuid import uuid4

from catan_engine import replay as replay_format
from catan_engine.actions import IllegalActionError, Phase
from catan_engine.chance import SeededChance, derive_seed
from catan_engine.observation import create_observation
from catan_engine.replay import DEFAULT_REPLAY_DIR, Replay, ReplayRecorder, StopReason, save_replay
from catan_engine.rules import apply_action, get_legal_actions
from catan_engine.state import initialize_game
from catan_eval.agents import create_agent


def _record_failure(
    recorder: ReplayRecorder, seat: int, kind: str, detail: str
) -> tuple[Replay, str]:
    # T1.3b adds structured errors to v1. Keep recording on the earlier v1
    # contract while the replay viewer and engine hardening land separately.
    failure_type = getattr(replay_format, "ReplayFailure", None)
    if failure_type is None:
        return recorder.finish(StopReason.ERROR), detail
    failure = failure_type(seat, replay_format.FailureKind(kind), detail)
    return recorder.finish(StopReason.ERROR, failure=failure), detail


def record_game(
    spec_a: str,
    spec_b: str,
    *,
    seed: int,
    target_vp: int | None = None,
    max_turns: int = 400,
) -> tuple[Replay, str | None]:
    """Return the recorded game and the reason if an agent failed."""
    if (target_vp is not None and target_vp < 1) or max_turns < 1:
        raise ValueError("target VP and max turns must be positive")

    agents = (create_agent(spec_a), create_agent(spec_b))
    agent_rngs = [random.Random(derive_seed(seed, f"agent/{seat}")) for seat in range(2)]
    for seat, agent in enumerate(agents):
        agent.reset(seat)

    state = initialize_game(seed=seed)
    if target_vp is not None:
        state.config.target_vp = target_vp
    chance = SeededChance(seed)
    recorder = ReplayRecorder(state, seed=seed, agents=(agents[0].describe(), agents[1].describe()))
    ply = 0
    while state.phase != Phase.GAME_OVER:
        if state.turn_number > max_turns:
            return recorder.finish(StopReason.TURN_CAP), None
        if ply >= max_turns * 200:
            return recorder.finish(StopReason.ACTION_CAP), None

        seat = state.current_player
        legal = get_legal_actions(state)
        if not legal:
            return _record_failure(recorder, seat, "empty_legal", f"Seat {seat} has no legal actions at ply {ply}")

        observation = create_observation(state, seat)
        observation["_state"] = state
        try:
            action = agents[seat].choose_action(observation, legal, agent_rngs[seat])
        except Exception as exc:
            return _record_failure(recorder, seat, "crash", f"Seat {seat} failed at ply {ply}: {exc}")
        try:
            state = apply_action(state, action, chance=chance)
        except IllegalActionError as exc:
            return _record_failure(recorder, seat, "illegal_move", f"Seat {seat} at ply {ply}: {exc}")
        recorder.record(state)
        ply += 1

    return recorder.finish(StopReason.FINISHED), None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", default="heuristic", help="agent spec for seat 0")
    parser.add_argument("--b", default="legacy", help="agent spec for seat 1")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--target-vp", type=int, help="override the victory point target")
    parser.add_argument("--max-turns", type=int, default=400)
    args = parser.parse_args(argv)

    try:
        replay, error = record_game(
            args.a, args.b, seed=args.seed, target_vp=args.target_vp, max_turns=args.max_turns
        )
    except (ValueError, NotImplementedError) as exc:
        parser.error(str(exc))

    path = DEFAULT_REPLAY_DIR / f"replay_seed_{args.seed}_{uuid4().hex[:12]}.json"
    save_replay(replay, str(path))
    result = replay.result
    winner = "no winner" if result.winner is None else f"seat {result.winner} won"
    print(f"{path} ({len(replay.events)} plies, {result.stop_reason.value}, {winner})")
    if error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
