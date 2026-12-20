"""Preregistered fixed-sample cycle one, journaled at the seat-pair boundary."""

import hashlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from statistics import mean, variance

from catan_engine.replay import _engine_git_info
from catan_engine.state import GameConfig
from catan_eval.agents import CYCLE_AGENTS, create_agent
from catan_eval.arena import ARENA_REPORT_VERSION, SUITES, SUITE_VERSION, _game_score, _play_pair, _summarize
from catan_eval.pilot import _pair_scores

from ._validation import load_json
from .cycle_contract import CYCLE_VERSION
from .gc_trace import DecisionCollections, summarize
from .pilot_report import replay_diagnostics
from .scale_contract import GC_TRACE_VERSION
from .self_play import atomic, encode

PROTOCOL = dict(version=CYCLE_VERSION, margin=.025, pairs=123, deadline_s=1.5, max_turns=300, max_actions=60000,
                target_vp=15, max_caps=0, screen_start=25538, lookahead_start=25544, legacy_start=25550,
                screen_pairs=6, confirmation_start=20869, suite_version=SUITE_VERSION, arena=ARENA_REPORT_VERSION)


def _play(seed, directory, specs, identities, deadline, trace=False):
    args = dict(specs=specs, config=GameConfig(target_vp=15), max_turns=300, max_actions=60000,
                deadline_s=deadline, directory=directory, expected_agents=identities)
    if trace:
        with DecisionCollections() as observer:
            pair = _play_pair(seed, **args, on_decision_window=observer.window)
        observer.attach(pair)
    else:
        pair = _play_pair(seed, **args)
    atomic(directory / f"{seed}.json", encode(pair))
    return seed


def _audit(directory, game, expected, sha):
    """Reconstruct complete games, including resolved chance and final digest."""
    if (game["agents_by_seat"] != expected or game["versions"]["engine_git_sha"] != sha
            or game["report_version"] != ARENA_REPORT_VERSION or game["config"]["target_vp"] != 15):
        raise ValueError("game identity changed")
    if not game["replay_complete"] or game["failure"] or game["recorder_failure"]:
        return False
    replay = load_json((directory / game["replay_path"]).read_bytes())
    header = replay["header"]
    if (header["seed"] != game["seed"] or header["agents"] != expected or header["engine_git_dirty"] is not False
            or header["engine_git_sha"] != sha
            or any(replay["result"][k] != game[k] for k in ("winner", "final_vp", "stop_reason"))):
        raise ValueError("replay identity or result changed")
    replay_diagnostics(game, replay, None)
    for event, decision in zip(replay["events"], game["decisions"], strict=True):
        telemetry = event["telemetry"]
        if event["actor"] != decision["seat"] or telemetry["phase"] != decision["phase"]:
            raise ValueError("replay decision mismatch")
        decision["determinize_fallback"] = (telemetry["agent"] or {}).get("determinize_fallback", False)
    return True


def match(root, workers, name, opponent, start, n, models):
    suite = "heldout2" if opponent == "mcts" else "dev2"
    deadline = None if opponent == "legacy" else PROTOCOL["deadline_s"]
    seeds = list(range(start, start + n))
    specs = (f"{name}:ckpt={(root / 'manifest.json').as_posix()}", opponent)
    identities = tuple(create_agent(spec, allow_local_checkpoints=True).describe() for spec in specs)
    if any(identities[0]["config"][k] != v for k, v in models.items()):
        raise ValueError("checkpoint changed after offline checks")
    if opponent == "mcts" and identities[1]["config"]["use_value_network"]:
        raise ValueError("cycle one requires the model-free incumbent")
    return paired_match(root, workers, f"{name}-{opponent}", specs, identities, seeds, suite, deadline, PROTOCOL)


def paired_match(root, workers, label, specs, identities, seeds, suite, deadline, protocol, *, revision=None):
    """Journal a strict, trusted local matchup independently of agent names."""
    if not seeds or len(set(seeds)) != len(seeds) or not set(seeds) <= set(SUITES[suite]):
        raise ValueError("outside registered suite or repeated seeds")
    trace = "gc_trace_version" in protocol
    if trace and (deadline is None or protocol["gc_trace_version"] != GC_TRACE_VERSION):
        raise ValueError("invalid timed collection tracing protocol")
    n = len(seeds)
    sha, dirty = _engine_git_info()
    if revision is not None and sha != revision:
        raise ValueError("cycle revision changed")
    if not sha or dirty is not False:
        raise ValueError("run the gate from a clean committed checkout")
    directory = root / "arena" / label
    directory.mkdir(parents=True, exist_ok=True)
    plan = dict(protocol=protocol, seeds=seeds, suite=suite, specs=specs, agents=identities, sha=sha,
                deadline_s=deadline, workers=workers)
    path = directory / "plan.json"
    if path.exists() and path.read_bytes() != encode(plan):
        raise ValueError("cannot resume a different experiment")
    atomic(path, encode(plan))
    missing = [s for s in seeds if not (directory / f"{s}.json").exists()]
    with ProcessPoolExecutor(workers) as pool:
        jobs = [pool.submit(_play, s, directory, specs, identities, deadline, trace) for s in missing]
        for i, future in enumerate(as_completed(jobs), n - len(jobs) + 1):
            future.result()
            print(label, i, "/", n, flush=True)
    # Do not inspect results during play.
    pairs = [load_json((directory / f"{s}.json").read_bytes()) for s in seeds]
    games = [g for pair in pairs for g in pair]
    if [(g["seed"], g["a_seat"]) for g in games] != [(s, seat) for s in seeds for seat in (0, 1)]:
        raise ValueError("missing or reordered games")
    metrics = _summarize(pairs)
    if trace:
        metrics["gc"] = summarize(games)
    verified = 0
    for g in games:
        expected = list(identities[::(-1 if g["a_seat"] else 1)])
        verified += _audit(directory, g, expected, sha)
        for d in g["decisions"]:
            role = "a" if d["seat"] == g["a_seat"] else "b"
            phase = metrics["latency_by_agent_and_phase"][role][d["phase"]]
            for key in ("deadline_fallback", "late_proven_win", "determinize_fallback"):
                phase[key] = phase.get(key, 0) + int(d.get(key, False))
    scores = _pair_scores(games, seeds)
    finished = [_game_score(g) for g in games if g["stop_reason"] == "finished"]
    traces = hashlib.sha256(b"".join((directory / f"{s}.json").read_bytes() for s in seeds))
    return dict(**plan, **metrics, verified=verified, versions=games[0]["versions"],
                finished_score=mean(finished) if finished else None, pair_scores=list(scores.values()),
                pair_variance=variance(scores.values()) if len(scores) >= 2 else None, records_sha256=traces.hexdigest())


def healthy(run):
    return (run["verified"] == run["games"] and not run["errors"] and not run["paired"]["excluded_pairs"]
            and not any(run["telemetry_errors_by_agent"].values()))


def select(screen):
    def order(run):
        phases = run["latency_by_agent_and_phase"]["a"].values()
        return (-run["paired"]["score"], sum(p["deadline_fallback"] for p in phases), run["agents"][0]["name"])

    if not all(healthy(run) for run in screen):
        return None
    return min(screen, key=order)["agents"][0]["name"]


def gate(run):
    reasons = []
    if (not healthy(run) or run["paired"]["complete_pairs"] != PROTOCOL["pairs"]
            or run["agents"][1]["name"] != "mcts" or run["agents"][1]["config"]["use_value_network"]
            or run["suite"] != "heldout2" or run["deadline_s"] != PROTOCOL["deadline_s"]
            or run["seeds"] != list(range(20869, 20992))):
        reasons.append("incomplete or invalid confirmation")
    return reasons + performance_reasons(run, protocol=PROTOCOL)


def performance_reasons(run, *, protocol, qualify=False):
    """Apply the T4.7 safety gates and the specified paired strength criterion."""
    reasons = []
    ci = run["paired"]["score_ci95"]
    threshold = .5 + protocol["margin"]
    cutoff = f"{100 * threshold:g}%"
    if qualify:
        score = run["paired"]["score"]
        if score is None or not score > threshold:
            reasons.append(f"development score did not clear {cutoff}")
    elif not ci or not ci[0] > threshold:
        reasons.append(f"paired lower bound did not clear {cutoff}")
    if run["truncated_games"] > protocol["max_caps"]:
        reasons.append("turn or action cap")
    phases = run["latency_by_agent_and_phase"]["a"]
    if not phases or any(p["deadline_fallback"] or p["late_proven_win"] or p["determinize_fallback"]
                         or p["max_s"] >= protocol["deadline_s"] or p["p95_s"] >= protocol["deadline_s"]
                         for p in phases.values()):
        reasons.append("candidate latency or fallback")
    return reasons


def panel(root: Path, workers, models):
    screen = [match(root, workers, name, "greedy", PROTOCOL["screen_start"], PROTOCOL["screen_pairs"], models)
              for name in CYCLE_AGENTS]
    winner = select(screen)
    if winner is None:
        return screen, ["screen errors"]
    tracking = [match(root, workers, winner, b, PROTOCOL[key], PROTOCOL["screen_pairs"], models)
                for b, key in (("lookahead1", "lookahead_start"), ("legacy", "legacy_start"))]
    confirmed = match(root, workers, winner, "mcts", PROTOCOL["confirmation_start"], PROTOCOL["pairs"], models)
    reasons = gate(confirmed)
    if not all(healthy(run) for run in tracking):
        reasons.append("tracking errors")
    return screen + tracking + [confirmed], reasons
