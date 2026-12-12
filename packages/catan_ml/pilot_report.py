"""Rebuild the T4.6 summary from the local fit, arena records and replay archives."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import variance

from catan_engine.observation import create_observation
from catan_engine.replay import decode_replay, reconstruct
from catan_engine.rules import get_legal_actions
from catan_eval.agents import PILOT_AGENTS, create_agent
from catan_eval.arena import ARENA_REPORT_VERSION, SUITE_VERSION, _summarize
from catan_eval.pilot import _pair_scores, sample_sizes
from catan_ml.observation_features import FEATURE_NAMES, extract_observation_features
from catan_ml.pilot_contract import PILOT_VERSION

SCREEN = ("lookahead1", "policy", "value", "blend", "mcts", "prior-mcts")


def replay_diagnostics(game, replay, counters):
    """Validate resolved outcomes and count build opportunities on screen boards."""
    states = reconstruct(decode_replay(replay))
    state = next(states)
    for ply, event in enumerate(replay["events"]):
        if counters and ply == 8:  # Two settlements and two roads per seat.
            for seat in (0, 1):
                role = "a" if seat == game["a_seat"] else "b"
                features = extract_observation_features(create_observation(state, seat))
                counters[role]["setup_pips"] += round(20 * sum(
                    x for name, x in zip(FEATURE_NAMES, features, strict=True) if name.startswith("own_production_")
                ))
        if counters and state.phase.name == "MAIN":
            role = "a" if event["actor"] == game["a_seat"] else "b"
            available = {action.action_type.name for action in get_legal_actions(state)}
            for kind in ("BUILD_CITY", "BUILD_SETTLEMENT"):
                counters[role][kind] += kind in available
        state = next(states)
    if state.turn_number != game["turn_count"] or state.winner != game["winner"]:
        raise ValueError("reconstructed result mismatch")


def audit(path, a, b, suite, start, pairs, checkpoints):
    """Verify the design and recompute the paired results before publication."""
    run = json.loads((path / "summary.json").read_text(encoding="utf-8"))
    if (run["report_version"] != ARENA_REPORT_VERSION or run["suite_version"] != SUITE_VERSION
            or run["suite"] != suite or run["seeds"] != list(range(start, start + pairs))
            or run["deadline_s"] != (None if b == "legacy" else 1.5)
            or (run["workers"], run["max_turns"], run["max_actions"], run["config"]["target_vp"]) != (8, 300, 60000, 15)
            or [agent["name"] for agent in run["agents"]] != [a, b]
            or [create_agent(spec, allow_local_checkpoints=True).describe()
                for spec in run["requested_specs"]] != run["agents"]):
        raise ValueError(f"unexpected arena configuration at {path}")
    if a in PILOT_AGENTS:
        head = "value" if a in ("blend", "value") else "policy"
        if run["agents"][0]["config"]["weights_digest"] != checkpoints[head]["weights_digest"]:
            raise ValueError("pilot model changed")
    with (path / "games.jsonl").open(encoding="utf-8") as stream:
        games = [json.loads(line) for line in stream]
    if [(g["seed"], g["a_seat"]) for g in games] != [(s, i) for s in run["seeds"] for i in (0, 1)]:
        raise ValueError("incomplete or misordered pairs")
    stats = _summarize(list(zip(games[::2], games[1::2], strict=True)))
    if any(run[key] != value for key, value in stats.items()):
        raise ValueError("summary and game records disagree")
    scores = _pair_scores(games, run["seeds"])
    run.update(pair_scores=scores, pair_variance=variance(scores.values()))
    actions = {"a": Counter(), "b": Counter()}
    counters = {"a": Counter(), "b": Counter()} if start == 25434 else None
    for game in games:
        seats = run["agents"][::-1] if game["a_seat"] else run["agents"]
        if (game["versions"] != run["versions"] or game["agents_by_seat"] != seats
                or game["report_version"] != run["report_version"] or not game["replay_complete"]):
            raise ValueError("unverified game")
        replay = json.loads((path / game["replay_path"]).read_text(encoding="utf-8"))
        header = replay["header"]
        if (header["agents"] != seats or header["seed"] != game["seed"] or header["engine_git_dirty"] is not False
                or header["engine_git_sha"] != run["versions"]["engine_git_sha"]
                or any(replay["result"][key] != game[key] for key in ("winner", "final_vp", "stop_reason"))):
            raise ValueError("unverified replay")
        replay_diagnostics(game, replay, counters)
        for event, decision in zip(replay["events"], game["decisions"], strict=True):
            telemetry = event["telemetry"]
            role = "a" if decision["seat"] == game["a_seat"] else "b"
            phase = decision["phase"]
            if event["actor"] != decision["seat"] or telemetry["phase"] != phase:
                raise ValueError("replay and decision disagree")
            if phase == "MAIN":
                actions[role][event["action"]["action_type"]] += 1
            latency = run["latency_by_agent_and_phase"][role][phase]
            latency["fallbacks"] = latency.get("fallbacks", 0) + decision["deadline_fallback"]
            latency["late_wins"] = latency.get("late_wins", 0) + decision["late_proven_win"]
            fallback = (telemetry["agent"] or {}).get("determinize_fallback", False)
            latency["determinize_fallbacks"] = latency.get("determinize_fallbacks", 0) + fallback
    run["main_actions"] = actions
    if counters:
        run["opportunities"] = counters
    run["verified_replays"] = len(games)
    return run


def select(screen):
    def rank(run):
        phases = run["latency_by_agent_and_phase"]["a"].values()
        return -run["paired"]["score"], sum(p["fallbacks"] for p in phases), run["agents"][0]["spec"]

    candidates = [r for r in screen if r["agents"][0]["name"] in PILOT_AGENTS]
    winner = min(candidates, key=rank)["agents"][0]["name"]
    sizes = sample_sizes(max(r["pair_variance"] for r in screen))
    return winner, max(123, sizes["0.60"] if sizes else 0)


def clears_gate(run):
    return (run["paired"]["score_ci95"][0] > 0.525 and run["truncated_games"] == 0
            and not run["errors"] and not any(run["telemetry_errors_by_agent"].values())
            and run["games"] == run["verified_replays"] == run["finished_games"]
            and all(not p["fallbacks"] and not p["determinize_fallbacks"] and p["p95_s"] < 1.5 and p["max_s"] < 1.5
                    for p in run["latency_by_agent_and_phase"]["a"].values()))


def build(root, fit):
    if fit["version"] != PILOT_VERSION:
        raise ValueError("unsupported pilot version")
    models = fit["checkpoints"]
    screen = [audit(root / "screen" / a, a, "greedy", "dev2", 25434, 24, models) for a in SCREEN]
    winner, n = select(screen)
    confirmation = [
        audit(root / "confirmation" / b, winner, b, "heldout", start, n, models)
        for b, start in (("lookahead1", 20128), ("greedy", 20128 + n if n <= 185 else 20128))
    ]
    head = "value" if winner in ("blend", "value") else "policy"
    losses = [row[head]["best"]["validation_loss"] for row in fit["fits"]]
    calibrated = head == "policy" or fit["offline"]["value_minus_control"]["brier"]["difference"] <= 0
    passed = (all(clears_gate(run) for run in confirmation) and losses[-1] < losses[0] and calibrated
              and all(not r["errors"] and not any(r["telemetry_errors_by_agent"].values()) for r in screen))
    return {**fit, "screen": screen, "confirmation": confirmation,
            "historical": audit(root / "legacy", winner, "legacy", "dev2", 25458, 20, models),
            "decision": "scale" if passed else "do not scale"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arena_root", type=Path)
    parser.add_argument("fit", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = build(args.arena_root, json.loads(args.fit.read_text(encoding="utf-8")))
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
