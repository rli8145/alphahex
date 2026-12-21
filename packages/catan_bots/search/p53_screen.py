"""P5.3 style screens on heldout2. Several pairs run at once; only terminal receipts disclose outcomes.

Each arm is the champion (cycle 6 tempered-blend SO-ISMCTS) with one change to
what its search evaluates, screened against the unchanged champion with the
P4.3 sequential test. Arm S changes heuristic weights wherever search uses
them (candidate shortlist, rollout policy and the heuristic half of the leaf);
arm P changes only the final leaf mix. Pairs are dispatched and scored strictly in seed order. A
pair that finishes early waits, unread, until every earlier pair is scored.
See docs/search/P5.3-protocol.md.
"""

from __future__ import annotations

import argparse
import math
import multiprocessing
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from statistics import mean, median

from catan_engine.chance import derive_seed
from catan_engine.replay import _engine_git_info, decode_replay, reconstruct
from catan_engine.rules import get_legal_actions
from catan_engine.state import GameConfig
from catan_eval import agents, arena
from catan_eval.runner import RUNNER_TELEMETRY_VERSION
from catan_bots.mcts_bot import _immediate_winning_actions
from catan_ml import cycle_arena, gc_trace
from catan_ml._validation import load_json
from catan_ml.scale_contract import GC_TRACE_VERSION
from catan_ml.self_play import atomic, encode

from . import p41_ledger as ledger
from .p41_ledger import check, digest, entries, exact, publish
from .p41_screen import REPO, Unsafe, cpu, pause_on_unsafe
from .p43_screen import THREAD_ENV, CheckoutError, host_settings, players, require
from .world_probe import PIN

VERSION = 1
BASE = REPO / "data/training/p53"
PROTOCOL = "b1a2467eb8112acf08b69cd740683c4e765098e8e1bde315c7714fd13f23befb"
CAP = 120
POOL = 3  # pairs in flight per arm; two arms use six game processes on six cores
STAGES = ("screen", "deploy")
CHAMPION = "tempered-blend:ckpt={ckpt},hidden=ismcts-v1,margin_ms={margin}"
# Arm S: heuristic weights (shortlist, rollouts, leaf heuristic half). Arm P: leaf mix only.
# Blocks are inclusive heldout2 seeds.
ARMS = {
    "S": dict(suffix=",hw_port=0.5,hw_expansion=1.4,hw_road_length=0.45",
              screen=(22347, 22466), deploy=(22587, 22590)),
    "P": dict(suffix=",leaf=1", screen=(22467, 22586), deploy=(22591, 22594)),
}
CHANGED = {"S": {"weights", "heuristic_overrides"}, "P": {"leaf_weight"}}


@dataclass(frozen=True)
class Evidence:
    """The P4.3 test martingales, exact arithmetic, threshold 20 and cap 120."""

    count: int = 0
    upper: Fraction = Fraction(1)
    lower: Fraction = Fraction(1)

    def decision(self):
        if self.upper >= 20:
            return "H1"
        if self.lower >= 20:
            return "H0"
        return "inconclusive" if self.count == CAP else "continue"

    def advance(self, score):
        check(self.decision() == "continue", "screen closed")
        check(score in (0, .25, .5, .75, 1), "invalid pair")
        x = Fraction(score)
        return Evidence(self.count + 1, self.upper * (7 + 6 * x) / 10, self.lower * (Fraction(8, 5) - x))


def block(bounds):
    return list(range(bounds[0], bounds[1] + 1))


def panel(manifest, arm, seeds, deadline, margin):
    champion = CHAMPION.format(ckpt=manifest.as_posix(), margin=margin)
    specs = [champion.replace(",margin_ms", ARMS[arm]["suffix"] + ",margin_ms"), champion]
    with players(specs) as bots:
        identities = [bot.describe() for bot in bots]
    for spec, identity in zip(specs, identities, strict=True):
        fields = dict(registry_version=agents.AGENT_REGISTRY_VERSION, name="tempered-blend",
                      config=identity["config"])
        check(identity == dict(fields, spec=str(agents.parse_spec(spec)), model_digest=agents._digest(fields)),
              "changed resolved identity")
    a, b = [identity["config"] for identity in identities]
    changed = {k for k in a.keys() | b.keys() if a.get(k) != b.get(k)}
    check(changed == CHANGED[arm] and b["hidden"] == "ismcts-v1" and "workers" not in a | b and
          b["margin_ms"] == margin and b["manifest"] == load_json(manifest.read_bytes()),
          "arm differs from the champion beyond its declared change")
    check(load_json(encode(identities)) == identities, "noncanonical identity")
    return dict(seeds=seeds, deadline_s=deadline, margin_ms=margin, specs=specs, agents=identities)


def make_plan(manifest):
    import numpy
    import torch

    sha, dirty = _engine_git_info() or (None, None)
    check(sha and dirty is False, "clean checkout required")
    protocol = REPO / "docs/search/P5.3-protocol.md"
    check(digest(protocol.read_bytes().replace(b"\r\n", b"\n")) == PROTOCOL, "protocol changed")
    manifest = manifest.resolve()
    check(digest(manifest.read_bytes()) == PIN, "changed cycle 6 manifest")
    check(arena.SUITE_VERSION == 4 and set(range(22347, 22595)) <= set(arena.SUITES["heldout2"])
          and agents.DECISION_TELEMETRY_VERSION == 4 and arena.BOOTSTRAP_REPLICATES == 2000,
          "unexpected suite or telemetry or bootstrap version")
    arms = {arm: dict(screen=panel(manifest, arm, block(spec["screen"]), 5, 500),
                      deploy=panel(manifest, arm, block(spec["deploy"]), 15, 1000))
            for arm, spec in ARMS.items()}
    return dict(version=VERSION, sha=sha, protocol_sha256=PROTOCOL, manifest_sha256=PIN,
                manifest=manifest.as_posix(), python=sys.version.split()[0], torch=str(torch.__version__),
                numpy=numpy.__version__, registry=agents.AGENT_REGISTRY_VERSION, arena=arena.ARENA_REPORT_VERSION,
                rules=arena.RULES_VERSION, replay=arena.REPLAY_VERSION, observation=arena.OBSERVATION_VERSION,
                chance=arena.CHANCE_VERSION, runner_telemetry=RUNNER_TELEMETRY_VERSION,
                decision_telemetry=agents.DECISION_TELEMETRY_VERSION, gc_trace_version=GC_TRACE_VERSION,
                suite="heldout2", suite_version=arena.SUITE_VERSION, pool=POOL, cap=CAP,
                device="cpu", target_vp=15, max_turns=300, max_actions=60000, seat_order=[0, 1],
                threshold=20, arithmetic="exact products", bootstrap_replicates=2000, bootstrap_seed=0,
                arms=arms, **host_settings())


def inspect_decision(phase, info, before):
    """P4.3's checks for a single-process searcher, applied to both agents."""
    context = dict(phase=phase)
    if info:
        require(info.get("parallel_fallback", False) is False, "parallel_fallback", **context)
        require(info.get("determinize_fallback") is False, "determinize_fallback or missing flag", **context)
        require(info.get("mode") == "deadline" and info.get("phase") == phase, "bad telemetry", **context)
        require("workers_returned" not in info and "worker_iterations" not in info, "unexpected pool", **context)
    if phase in ("DISCARD", "ROLL", "STEAL"):
        return None
    if not info or info.get("legal_actions") == 1 or info.get("proven_win"):
        state, action = before()
        if len(get_legal_actions(state)) == 1 or _immediate_winning_actions(state, [action]):
            return None
    require(info and type(info.get("iterations")) is int, "missing search telemetry", **context)
    require(info["iterations"] > 0, "zero search iterations", **context)
    return info["iterations"]


class Safety:
    """Accumulate only audited observations, without retaining full replay objects."""

    def __init__(self):
        self.times = {"A": [], "B": []}
        self.main = {"A": [], "B": []}
        self.gc_max = 0.

    def audit(self, folder, game, stage_panel, plan):
        seed, seat = game["seed"], game["a_seat"]
        path = f"replays/{seed}-a{seat}.json"
        require(not game["failure"] and not game["recorder_failure"], "agent or recorder failure")
        check(game["replay_path"] == path and not game["replay_save_error"] and game["decisions"],
              "missing replay or decisions")
        self.gc_max = max(self.gc_max, gc_trace.summarize([game])["longest_s"])
        try:
            raw = (folder / path).read_bytes()
        except FileNotFoundError:
            raise Unsafe("missing replay", dict(seed=seed, a_seat=seat)) from None
        replay = load_json(raw)
        initial = replay["header"]["initial_state"]
        check(initial["rng_seed"] == derive_seed(seed, "board") and initial["config"] == game["config"] ==
              GameConfig(target_vp=15, starting_player=game["starting_seat"]).to_dict(), "board/config mismatch")

        def pre_moves():
            decoded = decode_replay(replay)
            for i, (state, event) in enumerate(zip(reconstruct(decoded), decoded.events)):
                yield i, state, event.action

        moves = pre_moves()
        for ply, (event, d) in enumerate(zip(replay["events"], game["decisions"], strict=True)):
            def before():
                return next((state, action) for i, state, action in moves if i == ply)

            role = "A" if d["seat"] == seat else "B"
            telemetry = event["telemetry"]
            require(d["deadline_fallback"] is False and telemetry["fallback"] is False, "deadline substitution",
                    role=role)
            require(d["telemetry_error"] is None, "telemetry_error", role=role)
            require(d["late_proven_win"] is False and 0 <= d["latency_s"] < stage_panel["deadline_s"], "latency",
                    role=role)
            check(telemetry["version"] == RUNNER_TELEMETRY_VERSION and
                  telemetry["latency_ms"] == d["latency_s"] * 1000 and
                  event["actor"] == d["seat"] and telemetry["phase"] == d["phase"], "replay decision mismatch")
            iterations = inspect_decision(d["phase"], telemetry["agent"], before)
            self.times[role].append(d["latency_s"])
            if iterations is not None and d["phase"] == "MAIN":
                self.main[role].append(iterations)
        expected = stage_panel["agents"][::-1] if seat else stage_panel["agents"]
        check(cycle_arena._audit(folder, game, expected, plan["sha"]), "replay audit failed")
        reason = game["stop_reason"]
        check(reason in ("finished", "turn_cap", "action_cap") and game["truncated"] is (reason != "finished")
              and (reason != "turn_cap" or game["turn_count"] > plan["max_turns"])
              and (reason != "action_cap" or len(game["decisions"]) == plan["max_actions"]), "bad cap")
        return digest(raw)

    def report(self):
        return dict(findings=0, gc_max_s=self.gc_max,
                    agents={role: dict(decisions=len(times), max_s=max(times),
                                       p95_s=arena._percentile(sorted(times), .95),
                                       searched_main=len(self.main[role]),
                                       median_main_iterations=median(self.main[role]) if self.main[role] else None)
                            for role, times in self.times.items()})


def worker(folder, seed, stage_panel, sha):
    """Play one seat-swapped pair in a child process. It writes but never reads outcomes.

    Host faults (git probe timeouts, a file held during a replay save) raise
    CheckoutError before the journal exists, so the pair is quarantined and
    replayed instead of being audited as unsafe. Agent faults stay in the
    journal for the audit.
    """
    if _engine_git_info() != (sha, False):
        raise CheckoutError("worker checkout changed or git probe failed")
    with ledger.exclusive(folder / f"{seed}.lock"):
        if (folder / f"{seed}.json").exists() or any((folder / "replays").glob(f"{seed}-a*.json")):
            raise CheckoutError("pair already started")
        with gc_trace.DecisionCollections() as observer:
            pair = arena._play_pair(seed, specs=tuple(stage_panel["specs"]), config=GameConfig(target_vp=15),
                                    max_turns=300, max_actions=60000, deadline_s=stage_panel["deadline_s"],
                                    directory=folder, expected_agents=tuple(stage_panel["agents"]),
                                    on_decision_window=observer.window)
        observer.attach(pair)
        for game in pair:
            if game["replay_save_error"]:
                raise CheckoutError("replay save failed")
            path = folder / f"replays/{seed}-a{game['a_seat']}.json"
            if game["replay_path"] is not None and path.is_file():
                header = load_json(path.read_bytes())["header"]
                if header["engine_git_sha"] != sha or header["engine_git_dirty"] is not False:
                    raise CheckoutError("recorder git probe failed or checkout changed")
        atomic(folder / f"{seed}.json", encode(pair))
        return seed


def read_pair(folder, seed, stage_panel, plan, safety):
    raw = (folder / f"{seed}.json").read_bytes()
    pair = load_json(raw)
    check(raw == encode(pair) and [(g["seed"], g["a_seat"]) for g in pair] == [(seed, 0), (seed, 1)],
          "invalid journal")
    check(pair[0]["starting_seat"] == pair[1]["starting_seat"], "different starting seats")
    for game in pair:
        game["replay_sha256"] = safety.audit(folder, game, stage_panel, plan)
    return pair, digest(raw)


def quarantine(folder, keep, why):
    """Move every artifact of an unjournaled or unscored seed, unread, out of the ledger.

    `keep` are seeds whose journals may be scored. Files are moved, never
    parsed. Their names and SHA-256 digests go into DISPOSITION.json.
    """
    names = entries(folder) - {"schedule.json", "receipt.json", "replays"}
    replays = entries(folder / "replays") if (folder / "replays").is_dir() else set()
    keep_files = {f"{s}.json" for s in keep}
    moved = sorted([n for n in names if n not in keep_files] +
                   [f"replays/{n}" for n in replays if n.split("-a")[0] + ".json" not in keep_files])
    if not moved:
        return None
    # Hash first, record the intent, then move. A crash leaves a pending
    # record that validate() refuses until an operator reviews it.
    hashes = {name: digest((folder / name).read_bytes()) for name in moved}
    record = dict(version=VERSION, stage=folder.name, reason=why, files=hashes, note="moved unread; never scored")
    target = folder.parent / "quarantine" / f"{folder.name}-{time.strftime('%Y%m%dT%H%M%S')}-{time.time_ns()}"
    (target / "replays").mkdir(parents=True)
    publish(target / "DISPOSITION.pending.json", record)
    for name in moved:
        shutil.move(folder / name, target / name)
    publish(target / "DISPOSITION.json", record)
    return target


def quarantines_complete(path):
    return all((d / "DISPOSITION.json").is_file() for d in path.iterdir())


def live_workers(folder):
    """Locks still held by a running child, e.g. an orphan after a killed coordinator."""
    held = []
    for lock in sorted(folder.glob("*.lock")):
        try:
            with ledger.exclusive(lock):
                pass
        except OSError:
            held.append(lock.name)
    return held


def journaled(folder, seeds):
    names = entries(folder)
    return [s for s in seeds if f"{s}.json" in names]


def paired_analysis(pairs, scores):
    result = arena._paired_analysis(pairs)
    check(result["complete_pairs"] == len(pairs) and result["score"] == mean(scores), "invalid sample")
    if result["score_ci95"] is None:
        import random

        rng = random.Random(0)
        samples = sorted(mean(rng.choices(scores, k=len(scores))) for _ in range(2000))
        result.update(bootstrap_replicates=2000, score_ci95=[arena._percentile(samples, p) for p in (.025, .975)])
    del result["minimum_ci_pairs"]
    return dict(result, interpretation="descriptive after sequential stopping")


def receipt(plan, arm, stage, evidence, pairs, scores, safety, journals, screen_sha):
    paired = paired_analysis(pairs, scores)
    games = [g for pair in pairs for g in pair]
    finished = [arena._game_score(g) for g in games if not g["truncated"]]
    result = dict(version=VERSION, arm=arm, stage=stage, plan_sha256=digest(encode(plan)), journals=journals,
                  pairs=len(pairs), stopping_seed=games[-1]["seed"], log_U=math.log(evidence.upper),
                  log_L=math.log(evidence.lower), U=str(evidence.upper), L=str(evidence.lower),
                  pair_scores=scores, paired=paired, sweeps=scores.count(1), splits=scores.count(.5),
                  losses=scores.count(0), three_quarter=scores.count(.75), one_quarter=scores.count(.25),
                  caps=len(games) - len(finished), finished_games=len(finished),
                  finished_only_score=mean(finished) if finished else None, safety=safety.report())
    if stage == "screen":
        result.update(decision=evidence.decision())
    else:
        red_flag = paired["score"] < .5
        result.update(screen_sha256=screen_sha, decision="red_flag" if red_flag else "pass", red_flag=red_flag)
    return result


def records(root, plan):
    pin = digest(encode(plan))
    yield root / "plan.json", plan
    for arm, arm_plan in plan["arms"].items():
        for stage in STAGES:
            yield root / arm / stage / "schedule.json", dict(version=VERSION, plan_sha256=pin, arm=arm,
                                                              stage=stage, seeds=arm_plan[stage]["seeds"],
                                                              seats=plan["seat_order"])


def initialize(root, plan):
    root.mkdir(parents=True, exist_ok=False)
    for arm in plan["arms"]:
        for stage in STAGES:
            (root / arm / stage / "replays").mkdir(parents=True)
        (root / arm / "lock").write_bytes(b"1")
    for path, record in records(root, plan):
        publish(path, record)


MIN_FREE_BYTES = 2 * 1024 ** 3


def validate(root, arm, plan):
    check(_engine_git_info() == (plan["sha"], False), "checkout changed")
    check(shutil.disk_usage(root).free >= MIN_FREE_BYTES, "less than 2 GiB free for the ledger")
    names = entries(root / arm)
    check("pause.json" not in names, "paused for review")
    check({"lock", *STAGES} <= names <= {"lock", "STOP", "quarantine", "deployment-claim.json", *STAGES},
          "unexpected ledger entry")
    if "quarantine" in names:
        check(quarantines_complete(root / arm / "quarantine"), "incomplete quarantine: review DISPOSITION.pending.json")
    for path, record in records(root, plan):
        exact(path, record)


def stop_pool(pool):
    # Running children cannot be cancelled through the executor API. Their
    # partial files are quarantined unread on the next start.
    for process in list(getattr(pool, "_processes", {}).values()):
        process.terminate()
    pool.shutdown(wait=True, cancel_futures=True)


def new_pool():
    return ProcessPoolExecutor(POOL, mp_context=multiprocessing.get_context("spawn"), initializer=cpu)


def run_stage(root, arm, plan, stage, *, verify=False, screen_sha=None, executor=new_pool, play=worker):
    """Dispatch up to POOL pairs in seed order and score them in seed order.

    Returns None after an operator STOP. Raises Unsafe on any safety finding.
    """
    folder = root / arm / stage
    stage_panel = plan["arms"][arm][stage]
    seeds = stage_panel["seeds"]
    seal = folder / "receipt.json"
    checking = verify or seal.exists()
    check(not verify or seal.is_file(), "missing terminal receipt")
    if stage == "deploy":
        check(screen_sha, "deployment requires verified screen")
        binding = dict(version=VERSION, plan_sha256=digest(encode(plan)), arm=arm, screen_sha256=screen_sha)
        claim = root / arm / "deployment-claim.json"
        if not claim.exists():
            check(not checking and entries(folder) <= {"schedule.json", "replays"} and
                  not entries(folder / "replays"), "unclaimed deployment")
            publish(claim, binding)
        exact(claim, binding)
    done = set(journaled(folder, seeds))
    if checking:
        check(not entries(folder / "replays") - {f"{s}-a{a}.json" for s in done for a in (0, 1)},
              "orphan replay in a sealed stage")
    else:
        held = live_workers(folder)
        check(not held, f"orphan worker in flight: {', '.join(held)}")
        # Partial pairs from an interrupted run carry no score. Keep journals.
        quarantine(folder, done, "interrupted pair: replay or lock without a journal")
    evidence, safety = Evidence(), Safety()
    scores, pairs, journals = [], [], []
    in_flight, failures = {}, {}
    pool = None if checking else executor()
    stopped = False
    try:
        index = 0
        while True:
            # Score every completed pair in seed order. Later pairs wait unread.
            while (index < len(seeds) and (seeds[index] in done or seeds[index] in failures)
                   and evidence.decision() == "continue"):
                seed = seeds[index]
                if seed in failures:
                    # Raised only in seed order: an earlier stop would have quarantined it.
                    failures[seed].report.update(completed_pairs=index)
                    raise failures[seed]
                try:
                    pair, journal = read_pair(folder, seed, stage_panel, plan, safety)
                except Unsafe as exc:
                    exc.report.update(seed=seed, completed_pairs=index)
                    raise
                except OSError:
                    raise
                except Exception as exc:
                    raise Unsafe("pair or replay audit failed", dict(seed=seed, completed_pairs=index,
                                                                    error=type(exc).__name__)) from None
                journals.append(journal)
                pairs.append(pair)
                scores.append(mean(arena._game_score(g) for g in pair))
                evidence = evidence.advance(scores[-1])
                index += 1
                if not checking:
                    print(f"{arm} {stage} {index} / {len(seeds)}", flush=True)
            closed = index == len(seeds) or (stage == "screen" and evidence.decision() != "continue")
            if closed:
                break
            check(not checking, "missing sealed pair")
            if (root / arm / "STOP").exists():
                stopped = True
                break
            validate(root, arm, plan)
            if stage == "deploy":
                exact(claim, binding)
                check(digest((root / arm / "screen" / "receipt.json").read_bytes()) == screen_sha, "changed screen")
            for seed in seeds[index:]:
                if len(in_flight) >= POOL:
                    break
                if seed not in done and seed not in failures and seed not in in_flight.values():
                    lock = folder / f"{seed}.lock"
                    if not lock.exists():
                        lock.write_bytes(b"1")
                    in_flight[pool.submit(play, folder, seed, stage_panel, plan["sha"])] = seed
            finished, _ = wait(list(in_flight), timeout=60, return_when=FIRST_COMPLETED)
            for job in finished:
                seed = in_flight.pop(job)
                try:
                    check(job.result() == seed, "misdirected worker")
                except (CheckoutError, OSError, BrokenProcessPool):
                    # Host faults never burn the arm. The partial pair is
                    # quarantined and replayed on the next start.
                    raise
                except Exception as exc:
                    failures[seed] = Unsafe("agent crash or worker failure", dict(
                        seed=seed, error=type(exc).__name__, detail=str(exc)[:200]))
                    continue
                (folder / f"{seed}.lock").unlink(missing_ok=True)
                done.add(seed)
    finally:
        if pool is not None:
            stop_pool(pool)
    if stopped:
        quarantine(folder, set(seeds[:index]) | done, "operator stop")
        return None
    scored = set(seeds[:index])
    if not checking:
        # Pairs past the stopping pair were never read. Move them out unread.
        quarantine(folder, scored, "beyond the stopping pair")
    check(set(journaled(folder, seeds)) == scored, "played beyond stopping pair")
    validate(root, arm, plan)
    result = receipt(plan, arm, stage, evidence, pairs, scores, safety, journals, screen_sha)
    (exact if checking else publish)(seal, result)
    return result


def run(root, plan, mode, arm):
    if mode == "plan":
        initialize(root, plan)
        return None
    with ledger.exclusive(root / arm / "lock"):
        validate(root, arm, plan)
        claimed = (root / arm / "deployment-claim.json").exists()
        with pause_on_unsafe(root / arm, "screen", VERSION):
            screen = run_stage(root, arm, plan, "screen", verify=mode != "screen" or claimed)
        if screen is None:
            return None
        if mode == "deploy" or (mode == "verify" and claimed):
            check(screen["decision"] == "H1" and screen["safety"]["findings"] == 0, "safe H1 required")
            with pause_on_unsafe(root / arm, "deploy", VERSION):
                return run_stage(root, arm, plan, "deploy", verify=mode == "verify", screen_sha=digest(encode(screen)))
        return screen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "screen", "deploy", "verify"))
    parser.add_argument("--arm", choices=tuple(ARMS))
    parser.add_argument("--ckpt", type=Path, default=ledger.T49 / "phase2/cycle6/manifest.json")
    args = parser.parse_args()
    if args.mode != "plan" and args.arm is None:
        parser.error("--arm is required")
    if any(os.environ.get(k) != v for k, v in THREAD_ENV.items()):
        raise SystemExit(subprocess.call([sys.executable, "-m", __spec__.name, *sys.argv[1:]],
                                         env={**os.environ, **THREAD_ENV}))
    cpu()
    run(BASE, make_plan(args.ckpt), args.mode, args.arm)


if __name__ == "__main__":
    main()
