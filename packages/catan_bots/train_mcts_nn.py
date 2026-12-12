"""Read-only legacy evaluation. Use python -m catan_ml.cycle for fair self-play."""

from __future__ import annotations

import argparse
import json
import logging
import math
import random
from collections.abc import Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from catan_bots.value_network import (
    DEFAULT_VALUE_NETWORK_PATH,
    FEATURE_NAMES,
    TrainingExample,
    ValueNetwork,
    load_value_checkpoint,
    load_value_network,
)
from catan_engine.state import RULES_VERSION
from catan_eval import create_agent
from catan_eval.runner import play_game
from catan_ml.checkpoint import CheckpointError, CheckpointMetadata

REPO_ROOT = Path(__file__).resolve().parents[3]
TRAINING_DIR = REPO_ROOT / "data" / "training"
DEFAULT_HISTORY_DIR = TRAINING_DIR / "checkpoints"
BOARD_RULE_VERSION = f"random_start_balanced_board_random_ports_friendly_robber_exact_policy_tactical_v2_rules{RULES_VERSION}"

@dataclass
class ReplayEntry:
    example: TrainingExample
    priority: float


def _evaluation_job(args: tuple) -> tuple[int, dict[str, Any]]:
    (game_index, game_seed, candidate, current, candidate_player, iterations, rollout_depth, branch_limit, max_turns) = args
    result = _play_evaluation_game(
        seed=game_seed,
        candidate=candidate,
        current=current,
        candidate_player=candidate_player,
        iterations=iterations,
        rollout_depth=rollout_depth,
        branch_limit=branch_limit,
        max_turns=max_turns,
    )
    return game_index, result


def evaluate_candidate(
    *,
    candidate: ValueNetwork,
    current: ValueNetwork | None,
    seed: int,
    games: int,
    iterations: int,
    rollout_depth: int,
    branch_limit: int,
    max_turns: int,
    workers: int = 1,
    mirrored: bool = False,
) -> dict[str, Any]:
    if games <= 0:
        return {
            "requested_games": games,
            "games": 0,
            "board_seeds": 0,
            "mirrored": mirrored,
            "candidate_wins": 0,
            "current_wins": 0,
            "draws": 0,
            "average_vp_margin": 0.0,
            "illegal_actions": 0,
            "crashes": 0,
            "average_turns": 0.0,
            "early_stopped": False,
        }
    candidate_wins = 0
    current_wins = 0
    draws = 0
    illegal_actions = 0
    crashes = 0
    total_turns = 0
    total_margin = 0
    played = 0
    played_board_seeds = 0
    early_stopped = False
    chunk_size = max(1, workers)
    # Mirrored evaluation keeps games as the requested arena size and rounds
    # odd requests up so every board seed gets both candidate seats.
    board_seed_count = (games + 1) // 2 if mirrored else games
    target_games = board_seed_count * 2 if mirrored else games
    executor = ProcessPoolExecutor(max_workers=workers) if workers > 1 and target_games > 1 else None
    try:
        while played_board_seeds < board_seed_count:
            chunk = range(played_board_seeds, min(board_seed_count, played_board_seeds + chunk_size))
            jobs = []
            for board_index in chunk:
                game_seed = seed + board_index
                if mirrored:
                    for candidate_player in range(2):
                        game_index = board_index * 2 + candidate_player
                        jobs.append(
                            (
                                game_index,
                                game_seed,
                                candidate,
                                current,
                                candidate_player,
                                iterations,
                                rollout_depth,
                                branch_limit,
                                max_turns,
                            )
                        )
                else:
                    jobs.append(
                        (
                            board_index,
                            game_seed,
                            candidate,
                            current,
                            board_index % 2,
                            iterations,
                            rollout_depth,
                            branch_limit,
                            max_turns,
                        )
                    )
            outcomes = list(executor.map(_evaluation_job, jobs)) if executor else [_evaluation_job(job) for job in jobs]
            for game_index, result in outcomes:
                candidate_player = game_index % 2
                winner = result["winner"]
                if winner == candidate_player:
                    candidate_wins += 1
                elif winner is None:
                    draws += 1
                else:
                    current_wins += 1
                score = result["final_score"]
                total_margin += score[candidate_player] - score[1 - candidate_player]
                illegal_actions += result["illegal_actions"]
                crashes += result["crashes"]
                total_turns += result["turn_count"]
            played += len(jobs)
            played_board_seeds += len(chunk)
            # Stop early once the remaining games can no longer change which
            # side has more wins.
            if played < target_games and abs(candidate_wins - current_wins) > target_games - played:
                early_stopped = True
                break
    finally:
        if executor is not None:
            executor.shutdown()
    return {
        "requested_games": games,
        "games": played,
        "board_seeds": played_board_seeds,
        "mirrored": mirrored,
        "candidate_wins": candidate_wins,
        "current_wins": current_wins,
        "draws": draws,
        "average_vp_margin": round(total_margin / played, 3),
        "illegal_actions": illegal_actions,
        "crashes": crashes,
        "average_turns": round(total_turns / played, 2),
        "early_stopped": early_stopped,
    }


def build_eval_report(
    *,
    candidate_path: Path,
    opponent_checkpoint: Path | None,
    history_dir: Path,
    seed: int,
    games: int,
    iterations: int,
    rollout_depth: int,
    branch_limit: int,
    max_turns: int,
    workers: int = 1,
) -> dict[str, Any]:
    candidate = load_value_network(candidate_path)
    if candidate is None:
        raise SystemExit(f"could not load candidate checkpoint: {candidate_path}")

    if opponent_checkpoint is not None:
        opponent_path = opponent_checkpoint
        opponent = load_value_network(opponent_path)
        if opponent is None:
            raise SystemExit(f"could not load opponent checkpoint: {opponent_path}")
    else:
        opponent_path, opponent = _select_report_opponent(candidate_path, history_dir)

    result = evaluate_candidate(
        candidate=candidate,
        current=opponent,
        seed=seed,
        games=games,
        iterations=iterations,
        rollout_depth=rollout_depth,
        branch_limit=branch_limit,
        max_turns=max_turns,
        workers=workers,
        mirrored=True,
    )
    return {
        "candidate": str(candidate_path),
        "opponent": str(opponent_path) if opponent_path is not None else "heuristic_baseline",
        "board_rule_version": BOARD_RULE_VERSION,
        "settings": {
            "games": games,
            "iterations": iterations,
            "rollout_depth": rollout_depth,
            "branch_limit": branch_limit,
            "max_turns": max_turns,
            "seed": seed,
        },
        "result": result,
    }


def _play_evaluation_game(
    *,
    seed: int,
    candidate: ValueNetwork,
    current: ValueNetwork | None,
    candidate_player: int,
    iterations: int,
    rollout_depth: int,
    branch_limit: int,
    max_turns: int,
) -> dict[str, Any]:
    spec = _search_spec(iterations, rollout_depth, branch_limit)
    networks = (candidate, current) if candidate_player == 0 else (current, candidate)
    bots = [create_agent(spec, value_network=network, pin_value_network=False) for network in networks]
    game = play_game(bots, seed=seed, max_turns=max_turns, describe_agents=False)
    return {
        "winner": game.winner,
        "final_score": list(game.final_score),
        "turn_count": game.state.turn_number,
        "illegal_actions": game.errors("illegal_action"),
        "crashes": int(game.failure is not None and game.failure.kind != "illegal_action"),
    }


def _search_spec(iterations: int, rollout_depth: int, branch_limit: int) -> str:
    return f"heuristic:it={max(1, iterations)},d={max(1, rollout_depth)},b={max(1, branch_limit)}"


def _clamp_float(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def _load_replay_examples(path: Path, rng: random.Random, limit: int) -> list[TrainingExample]:
    if limit <= 0 or not path.exists():
        return []
    entries: list[ReplayEntry] = []
    try:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                payload = json.loads(line)
                if payload.get("board_rule_version") != BOARD_RULE_VERSION:
                    continue
                raw_examples = payload.get("examples", [])
                if not isinstance(raw_examples, list):
                    continue
                for index, item in enumerate(raw_examples):
                    if not isinstance(item, dict):
                        continue
                    try:
                        features = [float(value) for value in item.get("features", [])]
                    except (TypeError, ValueError):
                        continue
                    if len(features) != len(FEATURE_NAMES):
                        continue
                    raw_policy_target = item.get("policy_target")
                    policy_target = raw_policy_target if isinstance(raw_policy_target, str) else None
                    example = (features, _safe_float(item.get("target", 0.5), 0.5), policy_target)
                    entries.append(
                        ReplayEntry(
                            example=example,
                            priority=_replay_priority(payload, item, features, index, len(raw_examples)),
                        )
                    )
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        return []
    return _sample_replay_entries(entries, rng, limit)


def _sample_replay_entries(entries: list[ReplayEntry], rng: random.Random, limit: int) -> list[TrainingExample]:
    if len(entries) <= limit:
        return [entry.example for entry in entries]
    ranked = []
    for index, entry in enumerate(entries):
        priority = max(0.01, entry.priority)
        key = -math.log(max(rng.random(), 1e-12)) / priority
        ranked.append((key, index, entry.example))
    ranked.sort(key=lambda item: (item[0], item[1]))
    return [example for _, _, example in ranked[:limit]]


def _replay_priority(
    game_payload: dict[str, Any],
    item: dict[str, Any],
    features: list[float],
    position_index: int,
    position_count: int,
) -> float:
    priority = 1.0
    final_score = game_payload.get("final_score")
    if isinstance(final_score, list) and len(final_score) >= 2:
        margin = abs(_safe_float(final_score[0]) - _safe_float(final_score[1]))
        priority *= 1.0 + _clamp_float((6.0 - margin) / 6.0, 0.0, 1.0)

    high_vp = max(_feature_value(features, "own_total_vp"), _feature_value(features, "opp_total_vp"))
    priority *= 1.0 + _clamp_float(high_vp, 0.0, 1.0)

    move_distance = item.get("move_distance")
    if move_distance is None:
        move_distance = max(0, position_count - position_index - 1)
    late_weight = 1.0 / (1.0 + max(0.0, _safe_float(move_distance)) / 48.0)
    priority *= 1.0 + late_weight

    if _metadata_truthy(game_payload, item, "accepted", "candidate_accepted_vs_incumbent"):
        priority *= 1.35
    baseline_evaluation = _metadata_value(game_payload, "baseline_evaluation")
    if _metadata_truthy(game_payload, item, "baseline_gate_passed", "baseline_strong") or _strong_evaluation(
        baseline_evaluation
    ):
        priority *= 1.2
    return priority


def _feature_value(features: list[float], name: str) -> float:
    try:
        return float(features[FEATURE_NAMES.index(name)])
    except (ValueError, IndexError, TypeError):
        return 0.0


def _metadata_truthy(game_payload: dict[str, Any], item: dict[str, Any], *names: str) -> bool:
    sources = [item, game_payload]
    for key in ("metadata", "training"):
        nested = game_payload.get(key)
        if isinstance(nested, dict):
            sources.append(nested)
    for source in sources:
        for name in names:
            value = source.get(name)
            if value is True or value == 1 or (
                isinstance(value, str) and value.lower() in {"true", "1", "yes", "accepted", "passed"}
            ):
                return True
    return False


def _metadata_value(game_payload: dict[str, Any], name: str) -> Any:
    if name in game_payload:
        return game_payload[name]
    for key in ("metadata", "training"):
        nested = game_payload.get(key)
        if isinstance(nested, dict) and name in nested:
            return nested[name]
    return None


def _strong_evaluation(value: Any) -> bool:
    if not isinstance(value, dict):
        return False
    candidate_wins = int(_safe_float(value.get("candidate_wins", 0)))
    current_wins = int(_safe_float(value.get("current_wins", 0)))
    return candidate_wins > current_wins or (
        candidate_wins == current_wins and _safe_float(value.get("average_vp_margin", 0.0)) > 0.0
    )


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _select_report_opponent(candidate_path: Path, history_dir: Path) -> tuple[Path | None, ValueNetwork | None]:
    logger = logging.getLogger(__name__)
    candidate_resolved = _safe_resolve(candidate_path)
    history = []
    for path in history_dir.glob("*.json"):
        if _safe_resolve(path) == candidate_resolved:
            continue
        try:
            history.append((path.stat().st_mtime_ns, path))
        except OSError as exc:
            logger.error("Skipping history checkpoint %s: %s", path, exc)

    fallback: tuple[Path | None, ValueNetwork | None] = (None, None)
    paths = (path for _, path in sorted(history, reverse=True))
    for path, network, metadata in _verified_history_checkpoints(paths):
        if metadata["training"].get("board_rule_version") == BOARD_RULE_VERSION:
            return path, network
        if fallback[0] is None:
            fallback = path, network
    return fallback


def _safe_resolve(path: Path) -> Path:
    try:
        return path.resolve()
    except OSError:
        return path


def _verified_history_checkpoints(
    paths: Iterable[Path],
) -> Iterator[tuple[Path, ValueNetwork, CheckpointMetadata]]:
    logger = logging.getLogger(__name__)
    for path in paths:
        try:
            network, metadata = load_value_checkpoint(path)
        except CheckpointError as exc:
            logger.error("Skipping history checkpoint: %s", exc)
            continue
        yield path, network, metadata


def _load_history_networks(history_dir: Path, *, limit: int) -> list[ValueNetwork]:
    if limit <= 0:
        return []
    networks: list[ValueNetwork] = []
    paths = sorted(history_dir.glob("*.json"), reverse=True)
    for _, network, metadata in _verified_history_checkpoints(paths):
        if metadata["training"].get("board_rule_version") != BOARD_RULE_VERSION:
            continue
        networks.append(network)
        if len(networks) >= limit:
            break
    return networks


def _checkpoint_matches_board_rules(path: Path) -> bool:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    training = data.get("training") if isinstance(data, dict) else None
    return isinstance(training, dict) and training.get("board_rule_version") == BOARD_RULE_VERSION


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-report", action="store_true")
    parser.add_argument("--output", type=Path, default=DEFAULT_VALUE_NETWORK_PATH)
    parser.add_argument("--opponent-checkpoint", type=Path)
    parser.add_argument("--evaluate-candidate", type=Path)
    parser.add_argument("--history-dir", type=Path, default=DEFAULT_HISTORY_DIR)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--eval-games", type=int, default=50)
    parser.add_argument("--iterations", type=int, default=12)
    parser.add_argument("--rollout-depth", type=int, default=5)
    parser.add_argument("--branch-limit", type=int, default=8)
    parser.add_argument("--max-turns", type=int, default=260)
    parser.add_argument("--profile", choices=("quick", "offline"), default="offline")
    parser.add_argument("--no-dataset", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    workers = args.workers
    settings = vars(args)
    if args.eval_report:
        report_games = args.eval_games if args.eval_games is not None else 50
        report = build_eval_report(
            candidate_path=args.output,
            opponent_checkpoint=args.opponent_checkpoint,
            history_dir=args.history_dir,
            seed=args.seed,
            games=report_games,
            iterations=settings["iterations"],
            rollout_depth=settings["rollout_depth"],
            branch_limit=settings["branch_limit"],
            max_turns=settings["max_turns"],
            workers=workers,
        )
        print(json.dumps(report, indent=2))
        return 0

    if args.evaluate_candidate is not None:
        candidate = load_value_network(args.evaluate_candidate)
        if candidate is None:
            raise SystemExit(f"could not load candidate checkpoint: {args.evaluate_candidate}")
        current = load_value_network(args.output)
        summary = evaluate_candidate(
            candidate=candidate,
            current=current,
            seed=args.seed,
            games=settings["eval_games"] or 2,
            iterations=settings["iterations"],
            rollout_depth=settings["rollout_depth"],
            branch_limit=settings["branch_limit"],
            max_turns=settings["max_turns"],
            workers=workers,
            mirrored=True,
        )
        print(json.dumps(summary, indent=2))
        return 0

    if args.output.exists():
        load_value_checkpoint(args.output)
    parser.error("legacy training is retired. Run python -m catan_ml.cycle")


if __name__ == "__main__":
    raise SystemExit(main())
