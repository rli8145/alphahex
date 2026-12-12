"""Summarize paired arena runs for a fixed-simulation baseline pilot."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import NormalDist, mean, variance

from catan_eval.arena import ARENA_REPORT_VERSION, _game_score, _percentile

PILOT_SUMMARY_VERSION = 1
LEGACY_ARENA_REPORT_VERSION = 2
# Arena v3 decision records predate late_proven_win (added in v4); they are migrated on load.
PRE_LATE_WIN_ARENA_REPORT_VERSION = 3
PRE_DEADLINE_ARENA_REPORT_VERSION = 4
SUPPORTED_ARENA_REPORT_VERSIONS = (
    LEGACY_ARENA_REPORT_VERSION, PRE_LATE_WIN_ARENA_REPORT_VERSION, PRE_DEADLINE_ARENA_REPORT_VERSION, ARENA_REPORT_VERSION,
)
# v2: dev and heldout; v3 adds dev2; v4 adds heldout2. Existing ranges are unchanged.
SUPPORTED_SUITE_VERSIONS = (2, 3, 4)
ALPHA = 0.05
POWER = 0.80
TARGET_SCORES = (0.55, 0.60, 0.65)
INDEPENDENT_PAIR_VARIANCE = 0.125


def pairs_required(sigma: float, effect: float, *, alpha: float = ALPHA, power: float = POWER) -> int:
    """Approximate the number of independent pairs for a two-sided test against 0.5."""
    if not math.isfinite(sigma) or sigma <= 0 or not 0 < effect <= 0.5:
        raise ValueError("sizing requires a positive finite pair SD and an effect in (0, 0.5]")
    if not 0 < alpha < 1 or not 0.5 < power < 1:
        raise ValueError("alpha must be in (0, 1) and power in (0.5, 1)")
    normal = NormalDist()
    z = normal.inv_cdf(1 - alpha / 2) + normal.inv_cdf(power)
    return max(1, math.ceil((z * sigma / effect) ** 2))


def sample_sizes(pair_variance: float | None) -> dict[str, int] | None:
    """Leave sizing unavailable when the pilot supplies no positive variance estimate."""
    if pair_variance is None or pair_variance == 0:
        return None
    return {
        f"{target:.2f}": pairs_required(math.sqrt(pair_variance), target - 0.5)
        for target in TARGET_SCORES
    }


def _pair_scores(games: list[dict], seeds: list[int]) -> dict[int, float]:
    by_seed: dict[int, list[dict]] = defaultdict(list)
    for game in games:
        by_seed[game["seed"]].append(game)
    if len(set(seeds)) != len(seeds) or set(by_seed) != set(seeds):
        raise ValueError("arena summary and game records must cover the same unique seeds")
    scores = {}
    for seed in seeds:
        pair = by_seed[seed]
        if sorted(game["a_seat"] for game in pair) != [0, 1] or pair[0]["starting_seat"] != pair[1]["starting_seat"]:
            raise ValueError(f"seed {seed} must have two seat-swapped games with a shared starting seat")
        first, second = map(_game_score, pair)
        if first is not None and second is not None:
            scores[seed] = (first + second) / 2
    return scores


def _trace_digest(replay_path: Path) -> str:
    """Hash what happened in a game, leaving out agent identities and timings."""
    replay = json.loads(replay_path.read_text(encoding="utf-8"))
    trace = [[event["action"], event["outcomes"]] for event in replay["events"]]
    payload = json.dumps([trace, replay["result"]["final_state_digest"]], sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _migrate_decisions(games: list[dict]) -> None:
    """Bring pre-v4 decision records up to v4: nothing was kept late before late_proven_win."""
    for game in games:
        for decision in game.get("decisions", []):
            decision.setdefault("late_proven_win", False)


def _load_run(run_dir: Path) -> tuple[dict, list[dict]]:
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    if summary["report_version"] not in SUPPORTED_ARENA_REPORT_VERSIONS:
        raise ValueError(f"unsupported arena report version in {run_dir}")
    if summary.get("suite_version") not in SUPPORTED_SUITE_VERSIONS:
        raise ValueError(f"unsupported arena suite version {summary.get('suite_version')!r} in {run_dir}")
    with (run_dir / "games.jsonl").open(encoding="utf-8") as stream:
        games = [json.loads(line) for line in stream if line.strip()]
    for game in games:
        # Check every record before interpreting or migrating it: a run's records share the
        # summary's version. Every supported writer stamps each record, so a missing version
        # is refused rather than assumed.
        record_version = game.get("report_version")
        if record_version not in SUPPORTED_ARENA_REPORT_VERSIONS or record_version != summary["report_version"]:
            raise ValueError(f"unsupported or mismatched game record version {record_version!r} in {run_dir}")
    if summary["report_version"] <= PRE_LATE_WIN_ARENA_REPORT_VERSION:
        _migrate_decisions(games)
    if len(games) != summary["games"]:
        raise ValueError(f"arena summary and game records disagree on game count in {run_dir}")
    for game in games:
        path = game["replay_path"]
        complete = path is not None and game.get("replay_complete", True)
        game["trace_digest"] = _trace_digest(run_dir / path) if complete else None
    return summary, games


def _seed_traces(summary: dict, games: list[dict]) -> tuple | None:
    """Identify a run by its complete replay traces, independent of agent names."""
    traces = defaultdict(list)
    for game in games:
        if (digest := game["trace_digest"]) is None:
            return None
        traces[game["seed"]].append(digest)
    return (summary["suite"], *((seed, tuple(sorted(traces[seed]))) for seed in summary["seeds"]))


def _matchup(summary: dict, games: list[dict], seed_traces: tuple | None) -> dict:
    scores = _pair_scores(games, summary["seeds"])
    paired = summary["paired"]
    if len(scores) != paired["complete_pairs"] or (mean(scores.values()) if scores else None) != paired["score"]:
        raise ValueError("arena summary and game records disagree on paired scores")
    pair_variance = variance(scores.values()) if len(scores) > 1 else None
    return {
        **{key: summary[key] for key in (
            "run_dir", "suite", "suite_version", "seeds", "requested_specs", "agents", "versions", "config",
            "max_turns", "max_actions", "workers", "games", "finished_games", "truncated_games", "stop_reasons",
            "wins", "draws", "losses", "mean_vp_margin", "starting_seat_wins", "errors", "errors_by_agent",
        )},
        "deadline_s": summary.get("deadline_s"),
        "complete_pairs": len(scores),
        "score_a": paired["score"],
        "score_ci95": paired["score_ci95"],
        "pair_variance": pair_variance,
        "pair_sd": math.sqrt(pair_variance) if pair_variance is not None else None,
        "pair_scores": scores,
        "pairs_required": sample_sizes(pair_variance) if seed_traces is not None else None,
        "mean_turns": mean(game["turn_count"] for game in games),
        "trace_comparison_available": seed_traces is not None,
        # Both seatings played out identically, so each decisive pair scores 0.5
        # by construction and its variance says nothing about distinct agents.
        "identical_seatings": seed_traces is not None and all(len(set(traces)) == 1 for _, traces in seed_traces[1:]),
    }


def _latency_stats(entries: list[float]) -> dict:
    ordered = sorted(entries)
    return {
        "count": len(ordered),
        "mean_s": mean(ordered),
        "p50_s": _percentile(ordered, 0.50),
        "p95_s": _percentile(ordered, 0.95),
        "max_s": ordered[-1],
    }


def _agent_stats(runs: list[tuple[dict, list[dict]]]) -> dict:
    counts = defaultdict(Counter)
    failures = defaultdict(Counter)
    latencies = defaultdict(lambda: defaultdict(list))
    for summary, games in runs:
        a, b = (agent["spec"] for agent in summary["agents"])
        for game in games:
            specs = (a, b) if game["a_seat"] == 0 else (b, a)
            for spec in specs:
                counts[spec]["games"] += 1
                counts[spec]["capped_games"] += game["truncated"]
            if game["winner"] is not None:
                first_seat = game["starting_seat"]
                counts[specs[first_seat]]["finished_games_started"] += 1
                counts[specs[first_seat]]["wins_when_starting"] += game["winner"] == first_seat
            if (failure := game["failure"]) is not None and failure["kind"] != "recorder_error":
                failures[specs[failure["seat"]]][failure["kind"]] += 1
            for decision in game["decisions"]:
                spec = specs[decision["seat"]]
                latencies[spec][decision["phase"]].append(decision["latency_s"])
                counts[spec]["deadline_fallbacks"] += decision["deadline_fallback"]

    stats = {}
    for spec, agent_counts in sorted(counts.items()):
        started = agent_counts["finished_games_started"]
        phases = latencies[spec]
        pooled = [value for entries in phases.values() for value in entries]
        stats[spec] = {
            **agent_counts,
            "wins_when_starting": agent_counts["wins_when_starting"],
            "finished_games_started": started,
            "first_seat_win_rate": agent_counts["wins_when_starting"] / started if started else None,
            "cap_rate": agent_counts["capped_games"] / agent_counts["games"],
            "failures": dict(failures[spec]),
            "deadline_fallbacks": agent_counts["deadline_fallbacks"],
            "latency_by_phase": {
                phase: _latency_stats(entries)
                for phase, entries in [("ALL", pooled), *sorted(phases.items())] if entries
            },
        }
    return stats


def _pass_summary(run_dirs: list[Path]) -> dict:
    runs = [_load_run(path) for path in run_dirs]
    matchups, seen = [], {}
    for summary, games in runs:
        seed_traces = _seed_traces(summary, games)
        row = _matchup(summary, games, seed_traces)
        specs = [agent["spec"] for agent in row["agents"]]
        original = seen.setdefault(seed_traces, specs) if seed_traces is not None else specs
        row["duplicate_of"] = None if original is specs else original
        matchups.append(row)
    return {"matchups": matchups, "agents": _agent_stats(runs)}


def _exclusion_reason(row: dict) -> str | None:
    if not row["trace_comparison_available"]:
        return "trace comparison unavailable"
    if any(agent["name"] == "random" for agent in row["agents"]):
        return "random is a strength floor"
    if row["identical_seatings"]:
        return "identical play in both seatings"
    if row["duplicate_of"] is not None:
        return "same games as an earlier matchup"
    if row["pair_variance"] is None:
        return "fewer than two complete pairs"
    return None


def _sizing(matchups: list[dict]) -> dict:
    # Pool within-matchup variation among distinct contenders, with one degree
    # of freedom spent on each matchup mean.
    eligible = [row for row in matchups if _exclusion_reason(row) is None]
    degrees = sum(row["complete_pairs"] - 1 for row in eligible)
    pooled = (
        sum((row["complete_pairs"] - 1) * row["pair_variance"] for row in eligible) / degrees
        if degrees else None
    )
    largest = max((row["pair_variance"] for row in eligible), default=None)
    return {
        "method": "ceil(((z_(1-alpha/2) + z_power) * pair_sd / (target_score - 0.5))^2)",
        "pooled_matchups": [[agent["spec"] for agent in row["agents"]] for row in eligible],
        "excluded_matchups": [
            {"agents": [agent["spec"] for agent in row["agents"]], "reason": reason}
            for row in matchups if (reason := _exclusion_reason(row)) is not None
        ],
        "pooled_degrees_of_freedom": degrees,
        "pooled_pair_variance": pooled,
        "pairs_at_pooled_variance": sample_sizes(pooled),
        "largest_pair_variance": largest,
        "pairs_at_largest_variance": sample_sizes(largest),
        "independent_fair_games_pair_variance": INDEPENDENT_PAIR_VARIANCE,
        "pairs_at_independent_reference": sample_sizes(INDEPENDENT_PAIR_VARIANCE),
    }


def build_summary(run_dirs: list[Path], follow_up_dirs: list[Path] | None = None) -> dict:
    pass1 = _pass_summary(run_dirs)
    return {
        "pilot_summary_version": PILOT_SUMMARY_VERSION,
        "alpha": ALPHA,
        "power": POWER,
        "pass1": pass1,
        "sizing": _sizing(pass1["matchups"]),
        "pass2": _pass_summary(follow_up_dirs) if follow_up_dirs else None,
    }


def _label(spec: str) -> str:
    name, _, options = spec.partition(":")
    settings = dict(option.split("=") for option in options.split(",") if option)
    return f"{name}@{settings['it']}" if "it" in settings else spec


def _percent(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1%}"


def _table(header: list[str], rows: list[list]) -> list[str]:
    lines = [header, ["---"] * len(header), *rows]
    return ["| " + " | ".join(map(str, line)) + " |" for line in lines] + [""]


def _matchup_table(matchups: list[dict]) -> list[str]:
    rows = []
    for row in matchups:
        interval = row["score_ci95"]
        ci = f"{_percent(interval[0])} to {_percent(interval[1])}" if interval else "n/a"
        spread = row["pair_variance"]
        rows.append([
            " vs ".join(_label(agent["spec"]) for agent in row["agents"]),
            f"{row['complete_pairs']}/{len(row['seeds'])}",
            _percent(row["score_a"]),
            ci,
            f"{row['wins']:.0f}-{row['draws']:.0f}-{row['losses']:.0f}",
            row["truncated_games"],
            sum(row["errors"].values()),
            f"{row['starting_seat_wins']}/{row['finished_games']}",
            "n/a" if row["mean_vp_margin"] is None else f"{row['mean_vp_margin']:+.2f}",
            "n/a" if spread is None else f"{spread:.4f}",
        ])
    return _table([
        "A vs B", "Pairs", "A score", "95% CI", "A W-D-L", "Caps", "Failures", "First-seat wins",
        "A VP margin", "Pair variance",
    ], rows)


def _agent_table(agents: dict) -> list[str]:
    return _table(["Agent", "Games", "Caps", "Failures", "Win rate when starting"], [
        [
            _label(spec), row["games"], row["capped_games"], sum(row["failures"].values()),
            f"{row['wins_when_starting']}/{row['finished_games_started']} ({_percent(row['first_seat_win_rate'])})",
        ]
        for spec, row in agents.items()
    ])


def _latency_table(agents: dict) -> list[str]:
    return _table(["Agent", "Phase", "Decisions", "Mean ms", "p50 ms", "p95 ms", "Max ms"], [
        [
            _label(spec), phase, stats["count"],
            *(f"{stats[key] * 1000:.1f}" for key in ("mean_s", "p50_s", "p95_s", "max_s")),
        ]
        for spec, row in agents.items()
        for phase, stats in row["latency_by_phase"].items()
    ])


def render_tables(summary: dict) -> str:
    """Render the pilot summary's numbers as Markdown tables."""
    lines = []
    passes = [("Pass 1", summary["pass1"]), ("Pass 2", summary["pass2"])]
    for title, data in passes:
        if data:
            lines += [f"### {title} matchups", "", *_matchup_table(data["matchups"])]
            lines += [f"### {title} agents", "", *_agent_table(data["agents"])]
    sizing = summary["sizing"]
    sources = [
        (f"Pooled, {len(sizing['pooled_matchups'])} distinct matchups", "pooled_pair_variance",
         "pairs_at_pooled_variance"),
        ("Largest of those matchups", "largest_pair_variance", "pairs_at_largest_variance"),
        ("Reference: independent fair games", "independent_fair_games_pair_variance",
         "pairs_at_independent_reference"),
    ]
    rows = [(name, sizing[variance_key], sizing[sizes_key]) for name, variance_key, sizes_key in sources]
    for title, data in passes[1:]:
        for row in (data or {}).get("matchups", []):
            name = " vs ".join(_label(agent["spec"]) for agent in row["agents"])
            rows.append((f"{title}: {name}", row["pair_variance"], row["pairs_required"]))
    targets = [f"{target:.2f}" for target in TARGET_SCORES]
    lines += ["### Pairs needed", "", *_table(
        ["Variance source", "Pair variance", "Pair SD", *(f"{float(t):.0%} score" for t in targets)],
        [
            [
                name,
                "n/a" if spread is None else f"{spread:.4f}",
                "n/a" if spread is None else f"{math.sqrt(spread):.4f}",
                *(["n/a"] * len(targets) if sizes is None else [sizes[t] for t in targets]),
            ]
            for name, spread, sizes in rows
        ],
    )]
    for title, data in passes:
        if data:
            lines += [f"### {title} decision latency", "", *_latency_table(data["agents"])]
    return "\n".join(lines).rstrip() + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path, help="pass 1 arena run directories")
    parser.add_argument("--follow-up", action="append", type=Path, help="pass 2 arena run directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tables", type=Path, help="also write the numbers as Markdown tables")
    args = parser.parse_args(argv)
    summary = build_summary(args.runs, args.follow_up)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if args.tables is not None:
        args.tables.parent.mkdir(parents=True, exist_ok=True)
        args.tables.write_text(render_tables(summary), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
