"""Run seat-swapped matches with fixed work or a per-move time budget."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from statistics import mean

from catan_engine.chance import CHANCE_VERSION
from catan_engine.observation import OBSERVATION_VERSION
from catan_engine.replay import REPLAY_VERSION, _engine_git_info, save_replay
from catan_engine.state import RULES_VERSION, GameConfig
from catan_eval.agents import AgentIdentity, create_agent as _create_agent
from catan_eval.runner import DecisionWindowObserver, GameFailure, play_game

# v5: run metadata records deadline_s (null for fixed work).
# v4: decision records carry late_proven_win (a late action kept because it wins whatever
# chance does; see DecisionTelemetry). v2/v3 records lack it; readers migrate them with
# late_proven_win=False (catan_eval.pilot) and reject any other version.
ARENA_REPORT_VERSION = 5
SUITE_VERSION = 4
# Independent of arena suites and agent identities. V2 adds phase 3 at 2M.
ML_SCALE_SEEDS_VERSION = 2
ML_SCALE_SEEDS = range(1_000_000, 3_000_000)
SUITES = {
    "dev": tuple(range(10_000, 10_500)),
    "dev2": tuple(range(25_000, 30_000)),
    "heldout": tuple(range(20_000, 20_500)),
    "heldout2": tuple(range(20_500, 25_000)),
}
DEFAULT_OUTPUT_ROOT = Path("data/eval")
BOOTSTRAP_REPLICATES = 2000
MIN_BOOTSTRAP_PAIRS = 5

# Arena specs come from the local experiment, never the web catalog or HTTP.
_trusted_create_agent = partial(_create_agent, allow_local_checkpoints=True)


def _failure_record(error: GameFailure | None, a_seat: int) -> dict | None:
    if error is None:
        return None
    role = "a" if error.seat == a_seat else "b"
    return {
        **asdict(error),
        "phase": error.phase.name,
        "agent": None if error.kind == "recorder_error" else role,
    }


def _play_pair(
    seed: int,
    *,
    specs: tuple[str, str],
    config: GameConfig | None,
    max_turns: int,
    max_actions: int,
    deadline_s: float | None,
    directory: Path,
    expected_agents: tuple[AgentIdentity, AgentIdentity] | None = None,
    on_decision_window: DecisionWindowObserver | None = None,
) -> tuple[dict, dict]:
    agents = _trusted_create_agent(specs[0]), _trusted_create_agent(specs[1])
    if expected_agents is not None and tuple(agent.describe() for agent in agents) != expected_agents:
        raise RuntimeError("resolved arena agent changed during the run")
    games = []
    for a_seat in (0, 1):
        seats = agents if a_seat == 0 else agents[::-1]
        result = play_game(
            seats, seed=seed, config=config, max_turns=max_turns, max_actions=max_actions, record_replay=True,
            deadline_s=deadline_s, on_decision_window=on_decision_window,
        )
        replay = result.replay
        replay_path = save_error = None
        if replay is not None:
            path = Path("replays") / f"{seed}-a{a_seat}.json"
            try:
                save_replay(replay, str(directory / path))
            except Exception as exc:
                save_error = {"exception_type": type(exc).__name__, "message": str(exc)}
            else:
                replay_path = path.as_posix()
        games.append({
            "report_version": ARENA_REPORT_VERSION,
            "seed": seed,
            "a_seat": a_seat,
            "starting_seat": result.state.config.starting_player,
            "config": result.state.config.to_dict(),
            "agents_by_seat": result.agents,
            "versions": {
                "engine_git_sha": replay.header.engine_git_sha if replay is not None else _engine_git_info()[0],
                "rules": RULES_VERSION,
                "chance": CHANCE_VERSION,
                "observation": OBSERVATION_VERSION,
                "replay": REPLAY_VERSION,
            },
            "winner": result.winner,
            "final_vp": result.final_score,
            "turn_count": result.state.turn_number,
            "stop_reason": result.stop_reason.value,
            "truncated": result.truncated,
            "failure": _failure_record(result.failure, a_seat),
            "recorder_failure": _failure_record(result.recorder_failure, a_seat),
            "decisions": [{**asdict(decision), "phase": decision.phase.name} for decision in result.decisions],
            "replay_path": replay_path,
            "replay_complete": replay_path is not None and result.replay_complete,
            "replay_save_error": save_error,
        })
        if replay is not None and any(bot.name == "catanatron" for bot in seats):
            # Include late decisions too. on_action receives no info after expiry.
            reasons = Counter()
            for event in replay.events:
                info = (event.telemetry or {}).get("agent") or {}
                if info.get("bridge_substitution"):
                    reasons[info["bridge_reason"]] += 1
            games[-1]["bridge"] = {
                "version": next(bot.config["bridge_version"] for bot in seats if bot.name == "catanatron"),
                "substitutions": sum(reasons.values()),
                "translation_failures": reasons["translation"],
                "by_reason": dict(reasons),
            }
    return games[0], games[1]


def _game_score(game: dict) -> float | None:
    failure = game["failure"]
    if failure is not None and (failure["kind"] != "recorder_error" or game["winner"] is None):
        return None
    if game["winner"] is None:
        return 0.5
    return float(game["winner"] == game["a_seat"])


def _percentile(sorted_values: list[float], fraction: float) -> float:
    index = (len(sorted_values) - 1) * fraction
    lo = int(index)
    hi = min(lo + 1, len(sorted_values) - 1)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (index - lo)


def _paired_analysis(pairs: list[tuple[dict, dict]]) -> dict:
    pair_scores = []
    for first, second in pairs:
        first_score, second_score = _game_score(first), _game_score(second)
        if first_score is not None and second_score is not None:
            pair_scores.append((first_score + second_score) / 2)
    interval = None
    if len(pair_scores) >= MIN_BOOTSTRAP_PAIRS:
        rng = random.Random(0)
        samples = sorted(
            mean(rng.choices(pair_scores, k=len(pair_scores))) for _ in range(BOOTSTRAP_REPLICATES)
        )
        interval = [_percentile(samples, 0.025), _percentile(samples, 0.975)]
    return {
        "complete_pairs": len(pair_scores),
        "excluded_pairs": len(pairs) - len(pair_scores),
        "score": mean(pair_scores) if pair_scores else None,
        "bootstrap_replicates": BOOTSTRAP_REPLICATES if interval is not None else 0,
        "minimum_ci_pairs": MIN_BOOTSTRAP_PAIRS,
        "score_ci95": interval,
    }


def _summarize(pairs: list[tuple[dict, dict]]) -> dict:
    games = [game for pair in pairs for game in pair]
    scores = Counter()
    errors = Counter()
    errors_by_agent = {"a": Counter(), "b": Counter()}
    games_with_errors = 0
    telemetry_errors = {"a": 0, "b": 0}
    stop_reasons = Counter()
    margins = []
    latencies = {"a": defaultdict(list), "b": defaultdict(list)}
    fallbacks = 0
    starting_seat_wins = 0
    for game in games:
        stop_reasons[game["stop_reason"]] += 1
        a_seat = game["a_seat"]
        if any(game.get(key) is not None for key in ("failure", "recorder_failure", "replay_save_error")):
            games_with_errors += 1
        if game.get("replay_save_error") is not None:
            errors["replay_save_error"] += 1
        if (recorder_failure := game.get("recorder_failure")) is not None:
            errors[recorder_failure["kind"]] += 1
        if game["failure"] is not None:
            failure = game["failure"]
            errors[failure["kind"]] += 1
            if failure["kind"] != "recorder_error":
                role = "a" if failure["seat"] == a_seat else "b"
                errors_by_agent[role][failure["kind"]] += 1
                scores[float(role == "b")] += 1
        if (score := _game_score(game)) is not None:
            scores[score] += 1
            margins.append(game["final_vp"][a_seat] - game["final_vp"][1 - a_seat])
            starting_seat_wins += game["winner"] == game["starting_seat"]
        for decision in game["decisions"]:
            role = "a" if decision["seat"] == game["a_seat"] else "b"
            latencies[role][decision["phase"]].append(decision["latency_s"])
            fallbacks += decision["deadline_fallback"]
            telemetry_errors[role] += decision.get("telemetry_error") is not None

    by_agent = {}
    for role, phases in latencies.items():
        by_agent[role] = {}
        for phase, values in sorted(phases.items()):
            ordered = sorted(values)
            by_agent[role][phase] = {
                "count": len(ordered),
                "p50_s": _percentile(ordered, 0.50),
                "p95_s": _percentile(ordered, 0.95),
                "max_s": ordered[-1],
            }
    scored = sum(scores.values())
    return {
        "games": len(games),
        "scored_games": scored,
        "finished_games": stop_reasons["finished"],
        "truncated_games": sum(game["truncated"] for game in games),
        "wins": scores[1.0],
        "draws": scores[0.5],
        "losses": scores[0.0],
        "score": (scores[1.0] + 0.5 * scores[0.5]) / scored if scored else None,
        "mean_vp_margin": mean(margins) if margins else None,
        "starting_seat_wins": starting_seat_wins,
        "stop_reasons": dict(stop_reasons),
        "errors": dict(errors),
        "games_with_errors": games_with_errors,
        "errors_by_agent": {role: dict(counts) for role, counts in errors_by_agent.items()},
        "telemetry_errors_by_agent": telemetry_errors,
        "deadline_fallbacks": fallbacks,
        "latency_by_agent_and_phase": by_agent,
        "paired": _paired_analysis(pairs),
    }


def _report(summary: dict) -> str:
    a, b = summary["agents"]
    score = summary["score"]
    paired = summary["paired"]
    interval = paired["score_ci95"]
    paired_score = paired["score"]
    failures = sum(summary["errors"].values())
    deadline = summary["deadline_s"]
    budget = "Fixed work" if deadline is None else f"{deadline:g} s per move for each agent"
    lines = [
        "# Arena report",
        "",
        f"Agent A `{a['spec']}` vs Agent B `{b['spec']}`",
        "",
        f"Suite `{summary['suite']}` v{summary['suite_version']} with {len(summary['seeds'])} seed pairs",
        "",
        f"Seeds {summary['seed_start']} through {summary['seeds'][-1]} (inclusive)",
        "",
        budget,
        "",
    ]
    if failures:
        affected = summary["games_with_errors"]
        entry = "entry" if failures == 1 else "entries"
        game = "game" if affected == 1 else "games"
        lines.extend([f"**score not valid for gating ({failures} failure {entry} in {affected} {game})**", ""])
    lines.extend([
        "| Metric | Result |",
        "| --- | --- |",
        f"| Paired A score | {f'{paired_score:.1%}' if paired_score is not None else 'Unavailable'} |",
        f"| Paired score 95% bootstrap CI | {f'{interval[0]:.1%} to {interval[1]:.1%}' if interval else 'Unavailable'} |",
        f"| Complete / excluded pairs | {paired['complete_pairs']} / {paired['excluded_pairs']} |",
        f"| A wins / draws / losses | {summary['wins']} / {summary['draws']} / {summary['losses']} |",
        f"| Game-level A score | {f'{score:.1%}' if score is not None else 'Unavailable'} |",
        f"| Finished / truncated / failure entries | {summary['finished_games']} / {summary['truncated_games']} / {failures} |",
        f"| Mean A VP margin | {summary['mean_vp_margin']} |",
        "",
        "Caps count as draws. Agent failures count as losses. A game stopped by its recorder before a winner "
        "is excluded from scoring and its pair is dropped from paired scoring. "
        "The other game can still count toward game-level scores. "
        "Decided winners count even when recording or saving fails. Caps count even when saving fails. "
        f"Paired estimates use complete pairs, with at least {MIN_BOOTSTRAP_PAIRS} required for a confidence interval.",
        "",
    ])
    if recorder_errors := summary["errors"].get("recorder_error"):
        lines.extend([f"Recorder failures ({recorder_errors}).", ""])
    if save_errors := summary["errors"].get("replay_save_error"):
        lines.extend([f"Replay save failures ({save_errors}).", ""])
    for role, count in summary["telemetry_errors_by_agent"].items():
        if count:
            lines.extend([f"Agent {role.upper()} decisions with omitted telemetry ({count}).", ""])
    if summary["errors"]:
        for role, counts in summary["errors_by_agent"].items():
            if counts:
                errors = ", ".join(f"{kind} ({count})" for kind, count in sorted(counts.items()))
                lines.extend([f"Agent {role.upper()} failures — {errors}.", ""])
    lines.extend([
        "| Agent | Phase | Decisions | p50 (s) | p95 (s) | Max (s) |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ])
    for role, phases in summary["latency_by_agent_and_phase"].items():
        for phase, values in phases.items():
            lines.append(
                f"| {role.upper()} | {phase} | {values['count']} | {values['p50_s']:.6f} | "
                f"{values['p95_s']:.6f} | {values['max_s']:.6f} |"
            )
    return "\n".join(lines) + "\n"


def run_arena(
    agent_a: str,
    agent_b: str,
    *,
    suite: str = "dev",
    pairs: int = 4,
    seed_start: int | None = None,
    workers: int = 1,
    config: GameConfig | None = None,
    max_turns: int = 300,
    max_actions: int | None = None,
    deadline_s: float | None = None,
    output_dir: Path | None = None,
) -> dict:
    """Run both seat assignments per seed and return the persisted summary.

    Select ``pairs`` consecutive seeds in ``suite`` beginning at ``seed_start``.
    By default the selection begins at the first seed of the suite.
    Timing and replay creation timestamps vary across runs. Seeds, states and
    decisions are reproducible for fixed-simulation agents with pinned models.
    Set ``deadline_s`` to give both agents the same wall-clock budget per decision.
    """
    if suite not in SUITES:
        choices = ", ".join(SUITES)
        raise ValueError(f"unknown suite {suite!r}; choose one of: {choices}")
    suite_seeds = SUITES[suite]
    if seed_start is None:
        seed_start = suite_seeds[0]
    if type(seed_start) is not int or seed_start not in suite_seeds:
        raise ValueError(f"seed_start must be a seed in suite {suite!r} ({suite_seeds[0]} through {suite_seeds[-1]})")
    start_index = suite_seeds.index(seed_start)
    remaining = len(suite_seeds) - start_index
    if not 1 <= pairs <= remaining:
        raise ValueError(f"pairs must be between 1 and {remaining} starting at seed {seed_start} in suite {suite!r}")
    if workers < 1 or max_turns < 0 or (max_actions is not None and max_actions < 0):
        raise ValueError("workers must be positive and caps must be nonnegative")
    if deadline_s is not None and (not math.isfinite(deadline_s) or deadline_s < 0):
        raise ValueError("deadline_s must be finite and nonnegative")
    action_cap = max_actions if max_actions is not None else max_turns * 200
    seeds = suite_seeds[start_index:start_index + pairs]
    agents = _trusted_create_agent(agent_a), _trusted_create_agent(agent_b)
    identities = agents[0].describe(), agents[1].describe()
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    directory = (output_dir if output_dir is not None else DEFAULT_OUTPUT_ROOT / run_id).resolve()
    relative_directory = Path(os.path.relpath(directory)).as_posix()
    directory.mkdir(parents=True, exist_ok=False)
    play_pair = partial(
        _play_pair, specs=(agent_a, agent_b), config=config, max_turns=max_turns,
        max_actions=action_cap, deadline_s=deadline_s, directory=directory, expected_agents=identities,
    )
    completed = []
    with (directory / "games.jsonl").open("w", encoding="utf-8") as stream:
        def collect(results):
            for pair in results:
                completed.append(pair)
                for game in pair:
                    stream.write(json.dumps(game, allow_nan=False) + "\n")
                stream.flush()

        if workers == 1:
            collect(map(play_pair, seeds))
        else:
            with ProcessPoolExecutor(max_workers=min(workers, pairs)) as pool:
                collect(pool.map(play_pair, seeds))

    metadata = {
        "report_version": ARENA_REPORT_VERSION,
        "suite": suite,
        "suite_version": SUITE_VERSION,
        "seed_start": seed_start,
        "seeds": list(seeds),
        "requested_specs": [agent.requested_spec for agent in agents],
        "agents": list(identities),
        "versions": completed[0][0]["versions"],
        "config": config.to_dict() if config is not None else None,
        "max_turns": max_turns,
        "max_actions": action_cap,
        "deadline_s": deadline_s,
        "workers": min(workers, pairs),
    }
    summary = {**metadata, **_summarize(completed), "run_dir": relative_directory}
    for name, data in (("config.json", metadata), ("summary.json", summary)):
        (directory / name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (directory / "report.md").write_text(_report(summary), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent-a", "--bot-a", required=True)
    parser.add_argument("--agent-b", "--bot-b", required=True)
    parser.add_argument("--suite", choices=SUITES, default="dev")
    parser.add_argument("--pairs", type=int, default=4)
    parser.add_argument("--seed-start", type=int, help="first seed in the selected suite (default: start of suite)")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--target-vp", type=int)
    parser.add_argument("--max-turns", type=int, default=300)
    parser.add_argument("--max-actions", type=int)
    parser.add_argument("--deadline-s", type=float, help="wall-clock seconds per move for each agent")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    if args.target_vp is not None and args.target_vp < 1:
        parser.error("--target-vp must be positive")
    config = GameConfig(target_vp=args.target_vp) if args.target_vp is not None else None
    try:
        summary = run_arena(
            args.agent_a, args.agent_b, suite=args.suite, pairs=args.pairs, seed_start=args.seed_start,
            workers=args.workers, config=config, max_turns=args.max_turns, max_actions=args.max_actions,
            deadline_s=args.deadline_s, output_dir=args.output_dir,
        )
    except (ValueError, NotImplementedError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(summary, indent=2, allow_nan=False))
    return int(bool(summary["errors"]))


if __name__ == "__main__":
    raise SystemExit(main())
