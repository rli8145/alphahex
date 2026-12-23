"""P4.1 screen only. Never request confirmation or play past a stopping cohort.

Run from a clean checkout with --initialize once, then --resume only.
A STOP file in the allocation base asks for a clean stop between cohorts.
Only complete, audited 60-pair milestones and the terminal decision are
reported. Individual journals are private until the screen closes.
"""

from __future__ import annotations

import argparse
import math
import os
import platform
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from catan_engine.chance import derive_seed
from catan_engine.replay import _engine_git_info
from catan_engine.state import GameConfig
from catan_eval import arena
from catan_eval.agents import AGENT_REGISTRY_VERSION, create_agent
from catan_eval.runner import RUNNER_TELEMETRY_VERSION
from catan_ml import cycle_arena, gc_trace
from catan_ml._validation import load_json
from catan_ml.scale_contract import GC_TRACE_VERSION
from catan_ml.self_play import encode

from . import p41_ledger as ledger
from .p41_ledger import VERSION, check, digest, entries, exact, publish
from .world_probe import PANEL, PIN

FIRST, COHORT_SIZE, CAP = 27300, 6, 600
WORKERS = 6
REPO = Path(__file__).resolve().parents[3]
MARGIN_PIN = "2dae852c84a7439c1864c7289776957892b0861345396fed8845a61fabe2f612"


@dataclass(frozen=True)
class Evidence:
    count: int = 0
    upper: Fraction = Fraction(1)
    lower: Fraction = Fraction(1)

    def decision(self):
        check(self.count % COHORT_SIZE == 0 and 0 <= self.count <= CAP, "not a cohort boundary")
        up, down = self.upper >= 20, self.lower >= 20
        if up != down:
            return "H1" if up else "H0"
        return "inconclusive" if up or self.count == CAP else "continue"

    def advance(self, scores):
        check(self.decision() == "continue" and len(scores) == COHORT_SIZE, "need one complete next cohort")
        u, l = self.upper, self.lower
        for score in scores:
            check(type(score) in (float, int) and score in (0, .25, .5, .75, 1), "bad paired score")
            x = Fraction(score)
            u *= x * Fraction(11, 10) + (1 - x) * Fraction(9, 10)
            l *= x * Fraction(10, 11) + (1 - x) * Fraction(10, 9)
        return Evidence(self.count + COHORT_SIZE, u, l)

    def record(self):
        return dict(pairs=self.count, decision=self.decision(), U=str(self.upper), L=str(self.lower),
                    log_U=math.log(self.upper), log_L=math.log(self.lower))


def cpu():
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def settings(manifest, block, deadline, margin):
    specs = [f"tempered-blend:ckpt={manifest.as_posix()}{suffix},margin_ms={margin}"
             for suffix in (",hidden=ismcts-v1", "")]
    agents = [create_agent(spec, allow_local_checkpoints=True).describe() for spec in specs]
    a, b = [agent["config"] for agent in agents]
    check(a == dict(b, hidden="ismcts-v1") and "hidden" not in b and
          b["margin_ms"] == margin and b["margin_version"] == 1, "asymmetric configuration")
    check(load_json(encode(agents)) == agents, "noncanonical agent identity")
    return dict(block=block, deadline_s=deadline, margin_ms=margin, specs=specs, agents=agents)


def make_plan(t49):
    import numpy
    import torch

    sha, dirty = _engine_git_info()
    check(sha and dirty is False, "screen requires a clean revision")
    protocol = REPO / "docs/search/P4.1-protocol.md"
    check(digest(protocol.read_bytes().replace(b"\r\n", b"\n")) == ledger.PROTOCOL, "protocol changed")
    manifest = (t49 / "phase2/cycle6/manifest.json").resolve()
    check(digest(manifest.read_bytes()) == PIN, "changed cycle 6 manifest")
    local = REPO / "data/training/p41-v1"
    check(digest((local / "margin-v1.json").read_bytes()) == MARGIN_PIN, "unverified GC preflight")
    raw = (local / "panel.json").read_bytes()
    check(digest(raw) == PANEL, "changed training panel")
    positions = load_json(raw)["positions"]
    training = {p["seed"] for p in positions}
    boards = {p["board"] for p in positions}
    check(len(positions) == len(training) == len(boards) == 200 and
          all(2_000_000 <= p["seed"] <= 2_000_204 and derive_seed(p["seed"], "board") == p["board"]
              for p in positions), "unexpected cycle 7 board seed")
    dev = set(range(FIRST, FIRST + CAP)) | set(range(27900, 27924))
    reserved = set(range(25000, 27230)) | set(range(28000, 30000)) | set(range(21115, 21238))
    planned = {derive_seed(s, "board") for s in dev}
    check(arena.SUITE_VERSION == 4 and dev <= set(arena.SUITES["dev2"]) and
          set(range(21115, 21238)) <= set(arena.SUITES["heldout2"]) and len(planned) == 624 and
          not (dev & (reserved | training) or planned & (boards | {derive_seed(s, "board") for s in reserved})),
          "seed collision or suite mismatch")
    return dict(version=VERSION, sha=sha, protocol_sha256=ledger.PROTOCOL, manifest_sha256=PIN,
                margin_preflight_sha256=MARGIN_PIN, panel_sha256=PANEL, models=load_json(manifest.read_bytes()),
                python=platform.python_version(), torch=str(torch.__version__), numpy=numpy.__version__,
                registry=AGENT_REGISTRY_VERSION, suite_version=arena.SUITE_VERSION, arena=arena.ARENA_REPORT_VERSION,
                gc_trace_version=GC_TRACE_VERSION, workers=WORKERS, torch_threads=1, device="cpu",
                target_vp=15, max_turns=300, max_actions=60000, order="ascending", threshold=20,
                screen=settings(manifest, [FIRST, CAP], 5, 500),
                confirmation=settings(manifest, ledger.BLOCK, 10, 750),
                deployment=settings(manifest, [27900, 24], 15, 1000))


class Safety:
    """Aggregate latency by agent and phase without reading any game scores."""

    def __init__(self):
        self.latency = defaultdict(list)
        self.fallback = defaultdict(int)
        self.longest = 0.

    def add(self, games):
        trace = gc_trace.summarize(games)
        self.longest = max(self.longest, trace["longest_s"])
        for game in games:
            for d in game["decisions"]:
                check(d["seat"] in (0, 1) and type(d["deadline_fallback"]) is bool, "bad decision")
                key = ("A" if d["seat"] == game["a_seat"] else "B", d["phase"])
                self.latency[key].append(d["latency_s"])
                self.fallback[key] += int(d["deadline_fallback"])
        return trace

    def report(self):
        phases = {"A": {}, "B": {}}
        combined = {"A": [], "B": []}
        for (role, phase), values in sorted(self.latency.items()):
            times = sorted(values)
            combined[role].extend(times)
            phases[role][phase] = dict(count=len(times), deadline_fallback=self.fallback[role, phase],
                                       determinize_fallback=0, replay_audit_failure=0,
                                       p95_s=arena._percentile(times, .95), max_s=times[-1])
        totals = {role: sum(p["deadline_fallback"] for p in stats.values()) for role, stats in phases.items()}
        agents = {role: dict(p95_s=arena._percentile(sorted(times), .95), max_s=max(times))
                  for role, times in combined.items() if times}
        return dict(deadline_fallback=totals, phases=phases, agents=agents, gc_max_s=self.longest)


class Unsafe(ValueError):
    def __init__(self, reason, report):
        super().__init__(reason)
        self.report = report


@contextmanager
def pause_on_unsafe(root, stage, version=VERSION):
    try:
        yield
    except Unsafe as exc:
        pause = dict(version=version, stage=stage, reason=str(exc), safety=exc.report)
        publish(root / "pause.json", pause)
        print(encode(pause).decode(), file=sys.stderr, flush=True)
        raise


def audit_game(folder, game, plan):
    """Check the real archive and classify telemetry faults before scoring.

    A header/digest failure affects the whole game. Attribute that failure
    once to each participating (side, phase), not to an invented culprit.
    """
    seed, seat = game["seed"], game["a_seat"]
    path = f"replays/{seed}-a{seat}.json"
    expected = plan[plan.get("stage", "screen")]["agents"][::(-1 if seat else 1)]
    issues = []
    decision = None
    try:
        check(game["replay_path"] == path and not game["replay_save_error"], "unexpected replay")
        raw = (folder / path).read_bytes()
        replay = load_json(raw)
        initial = replay["header"]["initial_state"]
        check(initial["rng_seed"] == derive_seed(seed, "board") and initial["config"] == game["config"] ==
              GameConfig(target_vp=15, starting_player=game["starting_seat"]).to_dict(), "board/config mismatch")
        for event, decision in zip(replay["events"], game["decisions"], strict=True):
            telemetry = event["telemetry"]
            agent = telemetry["agent"]
            check(telemetry["version"] == RUNNER_TELEMETRY_VERSION and telemetry["fallback"] is False and
                  telemetry["latency_ms"] == decision["latency_s"] * 1000 and
                  event["actor"] == decision["seat"] and telemetry["phase"] == decision["phase"] and
                  agent and agent["mode"] == "deadline" and agent["phase"] == decision["phase"] and
                  type(agent["determinize_fallback"]) is bool, "invalid decision evidence")
            if agent["determinize_fallback"]:
                issues.append(("determinize_fallback", decision))
            decision = None
        check(cycle_arena._audit(folder, game, expected, plan["sha"]), "failed replay audit")
    except Exception as exc:
        issues.append(("replay_audit_failure", decision))
        reason = f"replay audit failed for {seed}-a{seat} ({type(exc).__name__})"
    else:
        if not issues:
            return digest(raw)
        reason = f"determinization fallback for {seed}-a{seat}"
    counts = defaultdict(int)
    for name, affected in issues:
        scope = [affected] if affected is not None else game["decisions"]
        for role, phase in {("A" if d["seat"] == seat else "B", d["phase"]) for d in scope}:
            counts[role, phase, name] += 1
    raise Unsafe(reason, dict(seed=seed, a_seat=seat,
                              counts=[[role, phase, name, n] for (role, phase, name), n in sorted(counts.items())]))


def audited_scores(folder, pairs, plan, total):
    """Audit the complete screen cohort or an entire fixed confirmation or deployment panel."""
    stage = plan.get("stage", "screen")
    size = COHORT_SIZE if stage == "screen" else plan[stage]["block"][1]
    check(len(pairs) == size and all(len(pair) == 2 for pair in pairs), "incomplete sample")
    games = [g for pair in pairs for g in pair]
    local = Safety()
    trace = local.add(games)
    summary = dict(local.report(), gc=trace)
    if any(summary["deadline_fallback"].values()):
        raise Unsafe("deadline substitution", summary)
    for game in games:
        if (game["truncated"] is not False or game["stop_reason"] != "finished" or game["failure"]
                or game["recorder_failure"] or not game["decisions"] or game["winner"] not in (0, 1)):
            raise Unsafe("cap or failed game", summary)
        for d in game["decisions"]:
            if (d["late_proven_win"] is not False or d["telemetry_error"] is not None
                    or not 0 <= d["latency_s"] < plan[stage]["deadline_s"]):
                raise Unsafe("late or invalid decision", summary)
    # Every latency is below deadline, so each observed phase p95 and max are too.
    check(all(summary["phases"].values()), "agent has no decisions")
    replays, failures = [], []
    for game in games:
        try:
            replays.append(audit_game(folder, game, plan))
        except Unsafe as exc:
            failures.append(dict(reason=str(exc), **exc.report))
            for role, phase, name, n in exc.report["counts"]:
                summary["phases"][role][phase][name] += n
    if failures:
        raise Unsafe("unsafe replay or determinization fallback", dict(summary, failures=failures))
    total.add(games)
    scores = [(arena._game_score(a) + arena._game_score(b)) / 2 for a, b in pairs]
    return scores, summary, replays


def worker(folder, seed, plan):
    panel = plan[plan.get("stage", "screen")]
    check(_engine_git_info() == (plan["sha"], False), "worker checkout changed")
    # An interrupted coordinator can leave a live child. A second process
    # must never overwrite its files, even if the first seat is still playing.
    with ledger.exclusive(folder / f"{seed}.lock"):
        check(not (folder / f"{seed}.json").exists() and
              not any((folder / "replays").glob(f"{seed}-a*.json")), "pair already started")
        return cycle_arena._play(seed, folder, tuple(panel["specs"]), tuple(panel["agents"]),
                                 panel["deadline_s"], trace=True)


def dispatch(folder, missing, plan):
    for seed in missing:
        lock = folder / f"{seed}.lock"
        if not lock.exists():
            with lock.open("xb") as stream:
                stream.write(b"1")
    with ProcessPoolExecutor(WORKERS, initializer=cpu) as pool:
        jobs = [pool.submit(worker, folder, seed, plan) for seed in missing]
        for seed, job in zip(missing, jobs, strict=True):
            check(job.result() == seed, "misdirected worker")


def inventory(folder, seeds):
    """Filename checks only. Orphan replays cannot silently lead to a replayed pair."""
    names = entries(folder)
    done = [seed for seed in seeds if f"{seed}.json" in names]
    allowed = ({"schedule.json", "receipt.json", "replays"} | {f"{s}.json" for s in done}
               | {f"{s}.lock" for s in seeds})
    check(names <= allowed, "unexpected or partial cohort artifact")
    replays = entries(folder / "replays") if "replays" in names else set()
    # A missing archive for a journaled pair is a replay audit failure.
    check(replays <= {f"{s}-a{a}.json" for s in done for a in (0, 1)}, "orphan replay")
    return [seed for seed in seeds if seed not in done]


def sample(folder, seeds, plan, previous, total, *, verify=False):
    schedule = dict(version=VERSION, seeds=seeds, previous_sha256=previous)
    receipt = folder / "receipt.json"
    if not verify and plan.get("stage") == "confirmation" and not entries(folder):
        # The reservation creates its empty journal before dispatch.
        publish(folder / "schedule.json", schedule)
    elif folder.exists():
        exact(folder / "schedule.json", schedule)
    else:
        check(not verify, "missing cohort")
        folder.mkdir()
        publish(folder / "schedule.json", schedule)
    missing = inventory(folder, seeds)
    if missing:
        check(not verify and not receipt.exists(), "missing sealed pair")
        dispatch(folder, missing, plan)
        check(not inventory(folder, seeds), "incomplete cohort")
    # No journal contents or boundary checks until every pair is complete.
    raw = [(folder / f"{seed}.json").read_bytes() for seed in seeds]
    pairs = [load_json(data) for data in raw]
    check([(g["seed"], g["a_seat"]) for pair in pairs for g in pair] ==
          [(s, a) for s in seeds for a in (0, 1)], "misordered pair")
    scores, safety, replays = audited_scores(folder, pairs, plan, total)
    return pairs, dict(**schedule, pair_scores=scores, safety=safety,
                       journals=[digest(data) for data in raw], replays=replays)


def cohort(folder, seeds, plan, previous, evidence, total, *, verify=False):
    _, sample_record = sample(folder, seeds, plan, previous, total, verify=verify)
    scores = sample_record["pair_scores"]
    updated = evidence.advance(scores)
    receipt = folder / "receipt.json"
    record = dict(**sample_record, **updated.record())
    if verify:
        exact(receipt, record)
    else:
        publish(receipt, record)
    return updated, digest(encode(record)), scores


def screen(root, plan, *, verify=False):
    folder = root / "screen"
    names = entries(folder)
    starts = list(range(FIRST, FIRST + CAP, COHORT_SIZE))
    check(names == {str(s) for s in starts[:len(names)]} and len(names) <= len(starts), "cohort gap")
    previous = digest(encode(plan))
    evidence = Evidence()
    total = Safety()
    scores = []
    closed = root / "closed.json"
    checking = verify or closed.exists()
    for index, start in enumerate(starts):
        current = folder / str(start)
        sealed = (current / "receipt.json").exists()
        check(sealed or (not checking and index + 1 >= len(names)), "missing cohort receipt")
        if not checking and not sealed:
            if (root.parents[1] / "STOP").exists():
                print("Stopped before next cohort", flush=True)
                return None
            ledger.verify_ancestors(ledger.T49)
            exact(root / "genesis.json", ledger.GENESIS)
            exact(root / "plan.json", plan)
            check(_engine_git_info() == (plan["sha"], False), "checkout changed")
        seeds = list(range(start, start + COHORT_SIZE))
        evidence, previous, batch = cohort(current, seeds, plan, previous, evidence, total,
                                           verify=checking or sealed)
        scores.extend(batch)
        terminal = evidence.decision() != "continue"
        if terminal or evidence.count % 60 == 0:
            result = dict(version=VERSION, **evidence.record(), safety=total.report(), last_sha256=previous)
            if terminal:
                check(len(names) <= index + 1, "speculative dispatch past boundary")
                result.update(pair_scores=scores, stopping_seeds=seeds, plan_sha256=digest(encode(plan)))
                if checking:
                    exact(closed, result)
                else:
                    publish(closed, result)
                return result
            if not checking and not sealed:
                print(encode({k: v for k, v in result.items() if k not in ("U", "L")}).decode(), flush=True)
    raise ValueError("missing cap decision")


def verify_closed(root, plan):
    return screen(root, plan, verify=True)


def run_confirmation(*, approved_screen_sha256):
    """Separate post-review entry point. Never invoked by the screen CLI."""
    cpu()
    plan = make_plan(ledger.T49)
    directory = ledger.claim_confirmation(ledger.BASE, ledger.T49, plan,
                                          approved_screen_sha256=approved_screen_sha256)
    with ledger.opened(ledger.BASE, ledger.T49, plan, confirmation=True) as root:
        with pause_on_unsafe(root, "confirmation"):
            start, count = ledger.BLOCK
            seeds = list(range(start, start + count))
            receipt = directory / "receipt.json"
            pairs, record = sample(directory, seeds, dict(plan, stage="confirmation"),
                                   approved_screen_sha256, Safety(), verify=receipt.exists())
            paired = arena._paired_analysis(pairs)
            check(paired["complete_pairs"] == count and paired["excluded_pairs"] == 0,
                  "incomplete confirmation")
            result = dict(**record, paired=paired, promote=paired["score_ci95"][0] > .525)
            publish(receipt, result)
            return result


def run_deployment(*, confirmation_receipt_sha256):
    """Fixed 24-pair 15 s deployment check after a safe completed confirmation.

    Separate explicit entry point. Descriptive only: it can neither reopen the
    confirmation block nor promote. It reads the sealed confirmation receipt it
    binds and writes nothing inside the phase 4 ledger.
    """
    cpu()
    plan = make_plan(ledger.T49)
    root = ledger.BASE / "heldout/phase4"
    check(not (root / "pause.json").exists(), "paused for review")
    receipt = root / str(ledger.BLOCK[0]) / "receipt.json"
    check(receipt.exists() and digest(receipt.read_bytes()) == confirmation_receipt_sha256,
          "deployment requires the reviewed completed confirmation")
    panel = plan["deployment"]
    check(panel["block"] == [27900, 24] and panel["deadline_s"] == 15 and panel["margin_ms"] == 1000,
          "deployment settings changed")
    folder = ledger.BASE / "deployment"
    start, count = panel["block"]
    seeds = list(range(start, start + count))
    binding = digest(encode([confirmation_receipt_sha256, digest(encode(plan))]))
    sealed = folder / "receipt.json"
    with pause_on_unsafe(folder, "deployment"):
        pairs, record = sample(folder, seeds, dict(plan, stage="deployment"), binding, Safety(),
                               verify=sealed.exists())
    paired = arena._paired_analysis(pairs)
    check(paired["complete_pairs"] == count and paired["excluded_pairs"] == 0, "incomplete deployment check")
    result = dict(**record, paired=paired, red_flag=paired["score"] < .5,
                  confirmation_receipt_sha256=confirmation_receipt_sha256, plan_sha256=digest(encode(plan)))
    publish(sealed, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("initialize", "resume", "verify"))
    args = parser.parse_args()
    cpu()
    plan = make_plan(ledger.T49)
    with ledger.opened(ledger.BASE, ledger.T49, plan, fresh=args.mode == "initialize") as root:
        with pause_on_unsafe(root, "screen"):
            result = screen(root, plan, verify=args.mode == "verify")
        if result:
            print(encode(dict(pairs=result["pairs"], decision=result["decision"], log_U=result["log_U"],
                              log_L=result["log_L"], safety=result["safety"],
                              seal_sha256=digest(encode(result)))).decode(), flush=True)


if __name__ == "__main__":
    main()
