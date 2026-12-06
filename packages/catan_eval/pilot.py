"""Aggregate arena runs into a pilot baseline: per-pair variance, sample sizes and latency tables."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import NormalDist, mean, stdev

from catan_eval.arena import _game_score, _percentile

PILOT_SUMMARY_VERSION = 1
ALPHA = 0.05
POWER = 0.80
TARGET_SCORES = (0.55, 0.60, 0.65)
# Pair score is the mean of two seat-swapped game scores. With independent fair games its
# variance is 0.25 / 2, which gives the reference an unpaired design would need.
INDEPENDENT_PAIR_VARIANCE = 0.125


def pairs_required(sigma: float, effect: float, *, alpha: float = ALPHA, power: float = POWER) -> int:
    """Pairs for a two-sided one-sample z test of pair score 0.5 vs 0.5 + effect, pair SD sigma."""
    if sigma < 0 or effect <= 0:
        raise ValueError("sigma must be nonnegative and effect positive")
    normal = NormalDist()
    z = normal.inv_cdf(1 - alpha / 2) + normal.inv_cdf(power)
    return max(1, math.ceil((z * sigma / effect) ** 2))


def _pair_scores(games: list[dict]) -> list[float]:
    by_seed: dict[int, list[dict]] = defaultdict(list)
    for game in games:
        by_seed[game["seed"]].append(game)
    scores = []
    for seed in sorted(by_seed):
        pair = by_seed[seed]
        values = [_game_score(game) for game in pair]
        if len(pair) == 2 and None not in values:
            scores.append(sum(values) / 2)
    return scores


def _load_run(run_dir: Path) -> tuple[dict, list[dict]]:
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    with (run_dir / "games.jsonl").open(encoding="utf-8") as stream:
        games = [json.loads(line) for line in stream if line.strip()]
    return summary, games


def _matchup(run_dir: Path) -> tuple[dict, list[dict]]:
    summary, games = _load_run(run_dir)
    scores = _pair_scores(games)
    paired = summary["paired"]
    first_seat = sum(game["winner"] == game["starting_seat"] for game in games if game["winner"] is not None)
    finished = sum(game["winner"] is not None for game in games)
    row = {
        "run_dir": run_dir.as_posix(),
        "agent_a": summary["agents"][0]["spec"],
        "agent_b": summary["agents"][1]["spec"],
        "seeds": summary["seeds"],
        "pairs": len(summary["seeds"]),
        "complete_pairs": paired["complete_pairs"],
        "score_a": paired["score"],
        "score_ci95": paired["score_ci95"],
        "pair_sd": stdev(scores) if len(scores) > 1 else None,
        "pair_scores": scores,
        "wins": summary["wins"],
        "draws": summary["draws"],
        "losses": summary["losses"],
        "games": summary["games"],
        "finished_games": summary["finished_games"],
        "truncated_games": summary["truncated_games"],
        "cap_rate": summary["truncated_games"] / summary["games"],
        "errors": summary["errors"],
        "errors_by_agent": summary["errors_by_agent"],
        "deadline_fallbacks": summary["deadline_fallbacks"],
        "starting_seat_wins": first_seat,
        "finished_for_start_rate": finished,
        "mean_vp_margin": summary["mean_vp_margin"],
        "mean_turns": mean(game["turn_count"] for game in games),
    }
    return row, games


def aggregate_latency(all_games: list[list[dict]], specs_by_run: list[tuple[str, str]]) -> dict:
    """Decision latency by agent spec and phase, pooled over every game the agent played."""
    values: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for games, (spec_a, spec_b) in zip(all_games, specs_by_run):
        for game in games:
            for decision in game["decisions"]:
                spec = spec_a if decision["seat"] == game["a_seat"] else spec_b
                values[spec][decision["phase"]].append(decision["latency_s"])
    table = {}
    for spec, phases in values.items():
        table[spec] = {}
        pooled = [value for phase_values in phases.values() for value in phase_values]
        for phase, entries in [("ALL", pooled), *sorted(phases.items())]:
            ordered = sorted(entries)
            table[spec][phase] = {
                "count": len(ordered),
                "mean_s": mean(ordered),
                "p50_s": _percentile(ordered, 0.50),
                "p95_s": _percentile(ordered, 0.95),
                "max_s": ordered[-1],
            }
    return table


def sample_sizes(sigma: float) -> dict[str, int]:
    return {f"{target:.2f}": pairs_required(sigma, target - 0.5) for target in TARGET_SCORES}


def build_summary(run_dirs: list[Path]) -> dict:
    rows, all_games, specs = [], [], []
    for run_dir in run_dirs:
        row, games = _matchup(run_dir)
        rows.append(row)
        all_games.append(games)
        specs.append((row["agent_a"], row["agent_b"]))

    # Saturated matchups (every pair identical) carry no variance information about close agents.
    informative = [row for row in rows if row["pair_sd"] and row["pair_sd"] > 0 and 0.2 < row["score_a"] < 0.8]
    sigmas = {
        f"{row['agent_a']} vs {row['agent_b']}": row["pair_sd"] for row in rows if row["pair_sd"] is not None
    }
    pooled = None
    if informative:
        pooled = math.sqrt(mean(row["pair_sd"] ** 2 for row in informative))
    max_sigma = max((row["pair_sd"] for row in informative), default=None)
    return {
        "pilot_summary_version": PILOT_SUMMARY_VERSION,
        "alpha": ALPHA,
        "power": POWER,
        "matchups": rows,
        "latency": aggregate_latency(all_games, specs),
        "sizing": {
            "method": "n = ((z_{1-alpha/2} + z_{power}) * sigma / (target - 0.5))^2 on seed-pair scores",
            "independent_games_reference": sample_sizes(math.sqrt(INDEPENDENT_PAIR_VARIANCE)),
            "pair_sd_by_matchup": sigmas,
            "informative_matchups": [f"{row['agent_a']} vs {row['agent_b']}" for row in informative],
            "pooled_informative_sd": pooled,
            "pairs_at_pooled_sd": sample_sizes(pooled) if pooled is not None else None,
            "max_informative_sd": max_sigma,
            "pairs_at_max_sd": sample_sizes(max_sigma) if max_sigma is not None else None,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path, help="arena run directories (summary.json + games.jsonl)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    summary = build_summary(args.runs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
