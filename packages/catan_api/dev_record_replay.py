"""Record a local agent match for the replay viewer."""

from __future__ import annotations

import argparse
import sys
from uuid import uuid4

from catan_engine.replay import DEFAULT_REPLAY_DIR, Replay, save_replay
from catan_engine.state import GameConfig
from catan_eval.agents import create_agent
from catan_eval.runner import play_game


def record_game(
    spec_a: str,
    spec_b: str,
    *,
    seed: int,
    target_vp: int | None = None,
    max_turns: int = 400,
) -> tuple[Replay, str | None]:
    """Return the recorded game and the failure detail if an agent failed.

    The shared strict runner (T1.5) plays and records the match, so replay
    seeds, failures and digests follow the same contract as arena games.
    """
    if (target_vp is not None and target_vp < 1) or max_turns < 1:
        raise ValueError("target VP and max turns must be positive")

    config = None if target_vp is None else GameConfig(target_vp=target_vp)
    result = play_game(
        (create_agent(spec_a), create_agent(spec_b)),
        seed=seed,
        config=config,
        max_turns=max_turns,
        record_replay=True,
    )
    if result.replay is None:
        raise RuntimeError("recording was requested but the game runner returned no replay")
    failure = result.replay.result.failure
    return result.replay, None if failure is None else failure.detail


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
