from __future__ import annotations

import argparse
import json
from typing import Any

from catan_engine.replay import save_replay
from catan_engine.scoring import total_vp
from catan_engine.state import GameConfig
from catan_eval.runner import play_game


def run_game(
    bot_a,
    bot_b,
    config: GameConfig | None = None,
    seed: int = 0,
    max_turns: int = 1000,
    save_replay_file: bool = True,
) -> dict:
    game = play_game(
        (bot_a, bot_b), seed=seed, config=config, max_turns=max_turns,
        starting_player=config.starting_player if config is not None else None,
    )
    state = game.state
    result = {
        "seed": seed,
        "config": state.config.to_dict(),
        "winner": game.winner,
        "final_score": list(game.final_score),
        "turn_count": state.turn_number,
        "action_log": state.action_log,
        "final_state_summary": _final_state_summary(state),
        "stop_reason": game.stop_reason.value,
        "truncated": game.truncated,
        "illegal_action_count": game.errors("illegal_action"),
        "crash_count": game.errors("agent_crash") + game.errors("transition_error"),
        "empty_legal_set_count": game.errors("empty_legal_set"),
    }
    # The existing API serves these simulator summaries. Full private replay
    # archives are opt-in through the runner and use the arena's own directory.
    result["replay_path"] = save_replay(result) if save_replay_file else None
    return result


def run_many_games(bot_a, bot_b, n: int, seed: int = 0, save_replays: bool = True) -> dict:
    wins = {0: 0, 1: 0, "draw": 0}
    total_turns = 0
    total_vp = [0, 0]
    illegal_action_count = 0
    crash_count = 0
    failed_games = 0
    truncated_games = 0
    replay_paths: list[str] = []
    results: list[dict[str, Any]] = []

    for index in range(n):
        result = run_game(bot_a, bot_b, seed=seed + index, save_replay_file=save_replays)
        winner = result["winner"]
        truncated_games += result["truncated"]
        if result["stop_reason"] == "error":
            failed_games += 1
        elif winner in (0, 1):
            wins[winner] += 1
        else:
            wins["draw"] += 1
        if result["stop_reason"] != "error":
            total_turns += result["turn_count"]
            total_vp[0] += result["final_score"][0]
            total_vp[1] += result["final_score"][1]
        illegal_action_count += result["illegal_action_count"]
        crash_count += result["crash_count"]
        if result["replay_path"] is not None:
            replay_paths.append(result["replay_path"])
        results.append(result)

    valid_games = n - failed_games
    return {
        "games_played": n,
        "failed_games": failed_games,
        "truncated_games": truncated_games,
        "wins_by_player": {"0": wins[0], "1": wins[1], "draw": wins["draw"]},
        "average_turns": total_turns / valid_games if valid_games else 0.0,
        "average_final_vp": [vp / valid_games if valid_games else 0.0 for vp in total_vp],
        "illegal_action_count": illegal_action_count,
        "crash_count": crash_count,
        "replay_path": replay_paths[-1] if replay_paths else None,
        "replay_paths": replay_paths,
        "results": results,
    }


def _final_state_summary(state) -> dict:
    return {
        "phase": state.phase.name,
        "winner": state.winner,
        "turn_number": state.turn_number,
        "final_vp": [total_vp(state, 0), total_vp(state, 1)],
        "longest_road_owner": state.longest_road_owner,
        "largest_army_owner": state.largest_army_owner,
        "players": [
            {
                "settlements": sorted(player.settlements),
                "cities": sorted(player.cities),
                "roads": sorted(player.roads),
                "played_knights": player.played_knights,
                "resource_count": player.total_resources(),
            }
            for player in state.players
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run standalone 1v1 Catan bot simulations.")
    parser.add_argument("--bot-a", default="mcts", help="seat A agent spec, e.g. heuristic:it=8")
    parser.add_argument("--bot-b", default="mcts", help="seat B agent spec, e.g. random")
    parser.add_argument("--games", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-replay", action="store_true", help="run simulations without writing replay JSON files")
    args = parser.parse_args(argv)

    from catan_eval import create_agent

    try:
        bot_a = create_agent(args.bot_a)
        bot_b = create_agent(args.bot_b)
    except (ValueError, NotImplementedError) as exc:
        parser.error(str(exc))

    summary = run_many_games(
        bot_a,
        bot_b,
        args.games,
        seed=args.seed,
        save_replays=not args.no_replay,
    )
    printable = {key: value for key, value in summary.items() if key != "results"}
    print(json.dumps(printable, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
