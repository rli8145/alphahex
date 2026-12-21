"""Descriptive playing style from verified replays. See docs/eval/P5.2-style-stats.md."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from catan_engine.actions import ActionType, Phase
from catan_engine.dev_cards import DevCard
from catan_engine.replay import Replay, StopReason, decode_replay, reconstruct
from catan_engine.state import GameState
from catan_engine.validation import DEV_CARD_ACTION_TYPES

STYLE_STATS_VERSION = 1
BOOTSTRAPS = 5000
SEED = 52

Row = dict[str, int | None]
Games = dict[int, list[Row]]


def _win(state: GameState, seat: int) -> Row:
    army = state.largest_army_owner == seat
    road = state.longest_road_owner == seat
    player = state.players[seat]
    vp = DevCard.VICTORY_POINT
    return {
        "army": army, "road": road, "both": army and road, "neither": not (army or road),
        "army_only": army and not road, "road_only": road and not army,
        "vp_settlements": len(player.settlements), "vp_cities": 2 * len(player.cities),
        "vp_cards": player.dev_cards[vp] + player.new_dev_cards[vp],
        "vp_army": 2 * army, "vp_road": 2 * road,
    }


def _measure(replay: Replay) -> list[Row]:
    """Consume the entire reconstruction, including final score and digest checks."""
    states = reconstruct(replay)
    state = next(states)
    if state.phase != Phase.SETUP_SETTLEMENT or state.setup_step or state.turn_number != 1:
        raise ValueError("style statistics require a replay from the start of setup")
    counts = [Counter(), Counter()]
    trades = [Counter(), Counter()]
    first = [None, None]
    turns = [None, None]
    rolls = [None, None]
    for event, state in zip(replay.events, states, strict=True):
        seat, action = event.actor, event.action
        counts[seat][action.type] += 1
        if action.type == ActionType.MARITIME_TRADE:
            trades[seat][action.payload["give_count"]] += 1
        if action.type in (ActionType.BUILD_SETTLEMENT, ActionType.BUILD_CITY) and first[seat] is None:
            first[seat] = action.type
        if action.type == ActionType.BUILD_SETTLEMENT and turns[seat] is None:
            turns[seat] = state.turn_number
            rolls[seat] = state.chance_counters.roll

    both_expand = all(build == ActionType.BUILD_SETTLEMENT for build in first)
    played = [sum(c[kind] for kind in DEV_CARD_ACTION_TYPES) for c in counts]
    rows = []
    for seat, rates in enumerate(trades):
        row: Row = {
            "dev_bought": counts[seat][ActionType.BUY_DEV_CARD],
            "dev_played": played[seat], "opponent_dev_played": played[1 - seat],
            "city_first": None if first[seat] is None else first[seat] == ActionType.BUILD_CITY,
            "first_settlement_turn": turns[seat], "first_settlement_roll": rolls[seat],
            "both_expand_turn": turns[seat] if both_expand else None,
            "both_expand_roll": rolls[seat] if both_expand else None,
            "opponent_both_expand_roll": rolls[1 - seat] if both_expand else None,
            "any_port": rates[2] + rates[3] > 0, "port_2": rates[2] > 0, "port_3": rates[3] > 0,
            "trades_2": rates[2], "trades_3": rates[3], "trades_4": rates[4],
            "game_turns": state.turn_number, "game_rolls": state.chance_counters.roll,
        }
        win = _win(state, seat)
        row.update(win if seat == state.winner else dict.fromkeys(win))
        # Award holder at game end over ALL seat-games, wins and losses. VINCO's
        # award shares may use this denominator rather than wins only.
        army, road = state.largest_army_owner == seat, state.longest_road_owner == seat
        row.update(game_army=army, game_road=road, game_both=army and road, game_neither=not (army or road))
        rows.append(row)
    return rows


def _estimate(values: np.ndarray, n: int) -> dict:
    """The first entry is the observed estimate, the rest are resamples."""
    samples = values[1:][np.isfinite(values[1:])]
    return {
        "n": n, "estimate": float(values[0]) if np.isfinite(values[0]) else None,
        "ci95": np.quantile(samples, [0.025, 0.975]).tolist() if samples.size else None,
    }


def _summary(games: Games) -> dict:
    # Aggregate per-game sums and eligible seat counts before drawing bootstrap
    # weights. Two seats from the same game always receive the same weight.
    names = list(next(iter(games.values()))[0])
    sums = np.zeros((len(games), len(names)))
    counts = np.zeros_like(sums)
    for i, rows in enumerate(games.values()):
        for row in rows:
            for j, name in enumerate(names):
                if row[name] is not None:
                    sums[i, j] += row[name]
                    counts[i, j] += 1

    rng = np.random.default_rng(SEED)
    probabilities = np.full(len(games), 1 / len(games))
    totals = np.empty((BOOTSTRAPS + 1, len(names)))
    denominators = np.empty_like(totals)
    totals[0], denominators[0] = sums.sum(axis=0), counts.sum(axis=0)
    for start in range(1, BOOTSTRAPS + 1, 256):
        batch = slice(start, start + 256)
        weights = rng.multinomial(len(games), probabilities, size=len(totals[batch]))
        totals[batch] = weights @ sums
        denominators[batch] = weights @ counts
    with np.errstate(divide="ignore", invalid="ignore"):
        means = dict(zip(names, (totals / denominators).T, strict=True))
        metrics = {name: _estimate(means[name], int(denominators[0, j])) for j, name in enumerate(names)}
        for name in ("dev_played", "both_expand_roll"):
            relative = means[name] / means["opponent_" + name] - 1
            metrics[name + "_relative"] = _estimate(relative, metrics[name]["n"])
    return {
        "games": len(games), "seat_games": metrics["game_turns"]["n"], "wins": metrics["army"]["n"],
        "trade_totals": {str(rate): int(totals[0, names.index(f"trades_{rate}")]) for rate in (2, 3, 4)},
        "metrics": metrics,
    }


def _inputs(paths: Iterable[Path], skip: Path | None = None) -> dict[Path, bool]:
    """Deduplicate overlapping paths and remember explicitly requested files.

    Directory scans ignore `skip`, the resolved report output, which may sit inside an input.
    """
    files = {}
    for path in paths:
        if path.is_dir():
            for child in path.rglob("*.json"):
                if child.is_file() and child.resolve() != skip:
                    files.setdefault(child.resolve(), False)
        elif path.is_file():
            files[path.resolve()] = True
        else:
            raise ValueError(f"input does not exist: {path}")
    return files


def _looks_like_archive(data: object) -> bool:
    return isinstance(data, dict) and (data.get("kind") == "archive" or {"header", "events"} <= data.keys())


def analyze(paths: Iterable[Path], agent_filter: str | None = None, output: Path | None = None) -> dict:
    """Group finished games by full recorded identity, seat and their intersection."""
    groups = defaultdict(lambda: defaultdict(list))
    excluded = Counter()
    agents = {}
    skip = output.resolve() if output is not None else None
    for game, (path, explicit) in enumerate(sorted(_inputs(paths, skip).items())):
        try:
            data = json.loads(path.read_bytes())
            # Arena directories also contain settings, journals and reports.
            if not explicit and not _looks_like_archive(data):
                excluded["non_archive_json"] += 1
                continue
            replay = decode_replay(data)
            if not isinstance(replay, Replay):
                raise ValueError("expected a full replay archive")
            if replay.result.stop_reason != StopReason.FINISHED:
                excluded[replay.result.stop_reason.value] += 1
                continue
            descriptors = replay.header.agents
            selected = [
                seat for seat, agent in enumerate(descriptors)
                if agent_filter is None or (agent or {}).get("spec") == agent_filter
            ]
            if not selected:
                excluded["filtered_games"] += 1
                continue
            rows = _measure(replay)
        except (ValueError, TypeError, LookupError, OSError) as exc:
            raise ValueError(f"{path}: {exc}") from exc
        for seat in selected:
            key = json.dumps(descriptors[seat], sort_keys=True)
            agent = agents.setdefault(key, f"agent{len(agents) + 1}")
            for identity in (agent, "all"):
                for position in (seat, "all"):
                    groups[identity, position][game].append(rows[seat])
    if not groups:
        raise ValueError(f"no matching finished replay archives (excluded {dict(excluded)})")
    return {
        "report_version": STYLE_STATS_VERSION, "agent_filter": agent_filter,
        "bootstrap": {"unit": "game", "replicates": BOOTSTRAPS, "seed": SEED},
        "excluded": dict(excluded), "agents": {v: json.loads(k) for k, v in agents.items()},
        "groups": [
            {"agent": agent, "seat": seat, **_summary(games)}
            for (agent, seat), games in groups.items()
        ],
    }


def _is_archive_file(path: Path) -> bool:
    """Only a readable replay archive is protected. Empty or non-JSON output files may be replaced."""
    try:
        return _looks_like_archive(json.loads(path.read_bytes()))
    except ValueError:
        return False


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path, help="archive files or recursive JSON directories")
    parser.add_argument("--agent-filter", metavar="SPEC", help="exact recorded agent spec, applied per seat")
    parser.add_argument("--json", type=Path, metavar="OUT", help="write the versioned report")
    args = parser.parse_args(argv)
    try:
        if args.json and args.json.exists() and _is_archive_file(args.json):
            raise ValueError(f"refusing to overwrite replay archive: {args.json}")
        report = analyze(args.paths, args.agent_filter, args.json)
        if args.json:
            args.json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Excluded: {report['excluded']}  |  {BOOTSTRAPS} game bootstrap samples, 95% CIs")
    for agent, descriptor in report["agents"].items():
        info = descriptor or {}
        print(agent, info.get("spec") or info.get("name") or "unknown", info.get("model_digest") or "")
    for group in report["groups"]:
        print("\n{agent} seat={seat} games={games} seat-games={seat_games} wins={wins} "
              "trade totals={trade_totals}".format(**group))
        for name, metric in group["metrics"].items():
            value, ci = metric["estimate"], metric["ci95"]
            estimate = "n/a" if value is None else f"{value:.3f}"
            interval = "" if ci is None else f" [{ci[0]:.3f}, {ci[1]:.3f}]"
            print(f"  {name:30} {estimate}{interval} n={metric['n']}")


if __name__ == "__main__":
    main()
