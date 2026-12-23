"""P4.3 serial heldout2 gate. Only terminal receipts disclose outcomes."""

from __future__ import annotations

import argparse
import math
import os
import platform
import random
import shutil
import subprocess
import sys
from collections import Counter
from contextlib import ExitStack, closing, contextmanager
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from statistics import mean, median

from catan_bots.mcts_bot import _immediate_winning_actions
from catan_engine.chance import derive_seed
from catan_engine.replay import _engine_git_info, decode_replay, reconstruct, save_replay
from catan_engine.rules import get_legal_actions
from catan_engine.state import GameConfig
from catan_eval import agents, arena
from catan_eval.runner import RUNNER_TELEMETRY_VERSION, play_game
from catan_ml import cycle_arena, gc_trace
from catan_ml._validation import load_json
from catan_ml.scale_contract import GC_TRACE_VERSION
from catan_ml.self_play import encode

from . import p41_ledger as ledger
from .p41_ledger import check, digest, entries, exact, publish
from .p41_screen import REPO, Unsafe, cpu, inventory, pause_on_unsafe
from .world_probe import PIN

VERSION = 2
BASE = REPO / "data/training/p43-v2"  # v1 stays paused under data/training/p43
PROTOCOL = "a8fff7ea22cc5ebce2743bdc324e51a77b5020c028bb416b10b7edca6a8f2304"
WORKERS = 6
CAP = 120
STAGES = ("screen", "deploy")
THREAD_ENV = dict(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")


class CheckoutError(RuntimeError):
    """The live recorder could not attest to the pinned checkout."""


@dataclass(frozen=True)
class Evidence:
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


@contextmanager
def players(specs):
    with ExitStack() as stack:
        yield [stack.enter_context(closing(agents.create_agent(spec, allow_local_checkpoints=True)))
               for spec in specs]


def settings(manifest, seeds, deadline, margin):
    specs = [f"tempered-blend:ckpt={manifest.as_posix()},hidden=ismcts-v1{extra},margin_ms={margin}"
             for extra in (f",workers={WORKERS}", "")]
    with players(specs) as bots:
        identities = [bot.describe() for bot in bots]
    # The canonical spec and registry digest must follow from these exact configs.
    for spec, identity in zip(specs, identities, strict=True):
        fields = dict(registry_version=agents.AGENT_REGISTRY_VERSION, name="tempered-blend",
                      config=identity["config"])
        check(identity == dict(fields, spec=str(agents.parse_spec(spec)), model_digest=agents._digest(fields)),
              "changed resolved identity")
    a, b = [identity["config"] for identity in identities]
    check("workers" not in b and "parallel_version" not in b and
          a == dict(b, workers=WORKERS, parallel_version=2) and b["hidden"] == "ismcts-v1" and
          b["margin_ms"] == margin and b["margin_version"] == 1 and
          b["manifest"] == load_json(manifest.read_bytes()), "asymmetric configuration")
    check(load_json(encode(identities)) == identities, "noncanonical identity")
    return dict(seeds=list(seeds), deadline_s=deadline, margin_ms=margin, specs=specs, agents=identities)


def host_settings():
    import torch

    if sys.platform == "win32":
        # platform.processor() on Windows only identifies the family and stepping.
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            processor = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    else:
        processor = platform.processor()
    intra, inter = torch.get_num_threads(), torch.get_num_interop_threads()
    check(intra == inter == 1, "Torch must be single-threaded")
    try:
        from threadpoolctl import threadpool_info
    except ImportError:
        blas = None
    else:
        blas = [dict(api=p["internal_api"], threads=p["num_threads"])
                for p in threadpool_info() if p["user_api"] == "blas"]
        check(all(p["threads"] == 1 for p in blas), "BLAS must be single-threaded")
        blas.sort(key=lambda p: p["api"])
    return dict(cpu_count=os.cpu_count(), processor=processor, torch_threads=intra,
                torch_interop_threads=inter, blas_threads=blas)


def make_plan(manifest):
    import numpy
    import torch

    sha, dirty = _engine_git_info() or (None, None)
    check(sha and dirty is False, "clean checkout required")
    protocol = REPO / "docs/search/P4.3-protocol-v2.md"
    check(digest(protocol.read_bytes().replace(b"\r\n", b"\n")) == PROTOCOL, "protocol changed")
    manifest = manifest.resolve()
    check(digest(manifest.read_bytes()) == PIN, "changed cycle 6 manifest")
    check(arena.SUITE_VERSION == 4 and set(range(22223, 22347)) <= set(arena.SUITES["heldout2"])
          and agents.DECISION_TELEMETRY_VERSION == 4 and arena.BOOTSTRAP_REPLICATES == 2000,
          "unexpected suite or telemetry or bootstrap version")
    return dict(version=VERSION, sha=sha, protocol_sha256=PROTOCOL, manifest_sha256=PIN,
                manifest=manifest.as_posix(), python=platform.python_version(), torch=str(torch.__version__),
                numpy=numpy.__version__, registry=agents.AGENT_REGISTRY_VERSION, arena=arena.ARENA_REPORT_VERSION,
                rules=arena.RULES_VERSION, replay=arena.REPLAY_VERSION, observation=arena.OBSERVATION_VERSION,
                chance=arena.CHANCE_VERSION, runner_telemetry=RUNNER_TELEMETRY_VERSION,
                decision_telemetry=agents.DECISION_TELEMETRY_VERSION, gc_trace_version=GC_TRACE_VERSION,
                suite="heldout2", suite_version=arena.SUITE_VERSION, workers=WORKERS,
                device="cpu", target_vp=15, max_turns=300, max_actions=60000, seat_order=[0, 1],
                threshold=20, arithmetic="exact products", bootstrap_replicates=2000, bootstrap_seed=0,
                screen=settings(manifest, range(22223, 22343), 5, 500),
                deploy=settings(manifest, range(22343, 22347), 15, 1000), **host_settings())


def require(ok, reason, **context):
    if not ok:
        raise Unsafe(reason, context)


def inspect_decision(role, phase, info, before):
    """Check both live and archived decisions. Recover missing shortcut evidence from pre-move state."""
    context = dict(role=role, phase=phase)
    if info:
        require(info.get("parallel_fallback", False) is False, "parallel_fallback", **context)
        require(info.get("determinize_fallback") is False, "determinize_fallback or missing flag", **context)
        require(info.get("mode") == "deadline" and info.get("phase") == phase, "bad telemetry", **context)
    pool = info and ("workers_returned" in info or "worker_iterations" in info)
    if not pool:
        if phase in ("DISCARD", "ROLL", "STEAL"):
            return None
        if not info or info.get("legal_actions") == 1 or info.get("proven_win"):
            state, action = before()
            if len(get_legal_actions(state)) == 1 or _immediate_winning_actions(state, [action]):
                return None
    require(info and type(info.get("iterations")) is int, "missing search telemetry", **context)
    require(info["iterations"] > 0, "zero search iterations", **context)
    if role == "A":
        returned, counts = info.get("workers_returned"), info.get("worker_iterations")
        # v2: partial pools are allowed, but every pooled root must come from
        # a real search. A static-only root (0 iterations) can steer the final
        # choice through its preview, so it pauses.
        require(type(returned) is int and 1 <= returned <= WORKERS, "workers_returned", **context)
        require(isinstance(counts, list) and len(counts) == WORKERS and
                all(n is None or type(n) is int and n > 0 for n in counts), "worker_iterations", **context)
        found = [n for n in counts if n is not None]
        require(len(found) == returned and sum(found) == info["iterations"], "worker_iterations", **context)
        require(info.get("parallel_fallback") is False, "missing parallel telemetry", **context)
    return info["iterations"]


class Safety:
    """Accumulate only audited observations, without retaining full replay objects."""

    def __init__(self):
        self.times = {"A": [], "B": []}
        self.main = {"A": [], "B": []}
        self.returned = Counter()
        self.restarts = 0
        self.gc_max = 0.

    def audit(self, folder, game, plan, stage):
        panel = plan[stage]
        seed, seat = game["seed"], game["a_seat"]
        path = f"replays/{seed}-a{seat}.json"
        require(not game["failure"] and not game["recorder_failure"], "agent or recorder failure")
        check(game["replay_path"] == path and not game["replay_save_error"] and game["decisions"],
              "missing replay or decisions")
        trace = gc_trace.summarize([game])
        self.gc_max = max(self.gc_max, trace["longest_s"])
        try:
            raw = (folder / path).read_bytes()
        except FileNotFoundError:
            raise Unsafe("missing replay", dict(seed=seed, a_seat=seat)) from None
        replay = load_json(raw)
        initial = replay["header"]["initial_state"]
        check(initial["rng_seed"] == derive_seed(seed, "board") and initial["config"] == game["config"] ==
              GameConfig(target_vp=15, starting_player=game["starting_seat"]).to_dict(), "board/config mismatch")
        # Walk pre-action states lazily for shortcut checks, at most one pass.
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
            require(d["deadline_fallback"] is False and telemetry["fallback"] is False, "deadline substitution")
            require(d["telemetry_error"] is None, "telemetry_error")
            require(d["late_proven_win"] is False and 0 <= d["latency_s"] < panel["deadline_s"], "latency")
            check(telemetry["version"] == RUNNER_TELEMETRY_VERSION and
                  telemetry["latency_ms"] == d["latency_s"] * 1000 and
                  event["actor"] == d["seat"] and telemetry["phase"] == d["phase"], "replay decision mismatch")
            info = telemetry["agent"]
            iterations = inspect_decision(role, d["phase"], info, before)
            self.times[role].append(d["latency_s"])
            if iterations is not None:
                if role == "A":
                    self.returned[info["workers_returned"]] += 1
                    self.restarts += len(info.get("workers_restarted") or ())
                if d["phase"] == "MAIN":
                    self.main[role].append(iterations)
        expected = panel["agents"][::-1] if seat else panel["agents"]
        check(cycle_arena._audit(folder, game, expected, plan["sha"]), "replay audit failed")
        reason = game["stop_reason"]
        check(reason in ("finished", "turn_cap", "action_cap") and game["truncated"] is (reason != "finished")
              and (reason != "turn_cap" or game["turn_count"] > plan["max_turns"])
              and (reason != "action_cap" or len(game["decisions"]) == plan["max_actions"]), "bad cap")
        return digest(raw)

    def report(self):
        return dict(findings=0, gc_max_s=self.gc_max, workers_returned={
            "count": self.returned.total(), "histogram": {str(k): v for k, v in sorted(self.returned.items())},
            "partial": self.returned.total() - self.returned[WORKERS],
            "partial_share": ((self.returned.total() - self.returned[WORKERS]) / self.returned.total()
                              if self.returned.total() else 0.),
            "restarts": self.restarts},
            agents={role: dict(decisions=len(times), max_s=max(times), p95_s=arena._percentile(sorted(times), .95),
                               searched_main=len(self.main[role]),
                               median_main_iterations=median(self.main[role]) if self.main[role] else None)
                    for role, times in self.times.items()})


def play_seat(folder, seed, seat, bots, plan, stage):
    deadline = plan[stage]["deadline_s"]

    def window(start, end):
        observer.window(start, end)
        require(end - start < deadline, "latency or deadline substitution")

    def inspect(state, action, info):
        role = "A" if state.current_player == seat else "B"
        inspect_decision(role, state.phase.name, info, lambda: (state, action))

    with gc_trace.DecisionCollections() as observer:
        result = play_game(bots[::-1] if seat else bots, seed=seed, config=GameConfig(target_vp=15),
                           max_turns=plan["max_turns"], max_actions=plan["max_actions"], record_replay=True,
                           deadline_s=deadline, on_decision_window=window, on_action=inspect)
    require(result.failure is None, "agent crash or game failure")
    require(result.recorder_failure is None and result.replay_complete, "incomplete recording")
    require(all(d.telemetry_error is None for d in result.decisions), "telemetry_error")
    require(all(not d.deadline_fallback for d in result.decisions), "deadline substitution")
    path = f"replays/{seed}-a{seat}.json"
    save_replay(result.replay, str(folder / path))
    # Preserve the orphan for blind quarantine. Only a fresh recorder's Git
    # probe is operational. A changed archived header still fails the audit.
    header = result.replay.header
    if header.engine_git_sha != plan["sha"] or header.engine_git_dirty is not False:
        raise CheckoutError("live replay checkout changed or unavailable")
    game = dict(report_version=arena.ARENA_REPORT_VERSION, seed=seed, a_seat=seat,
                starting_seat=result.state.config.starting_player, config=result.state.config.to_dict(),
                agents_by_seat=list(result.agents), versions=dict(engine_git_sha=result.replay.header.engine_git_sha),
                winner=result.winner, final_vp=list(result.final_score), turn_count=result.state.turn_number,
                truncated=result.truncated, stop_reason=result.stop_reason.value, failure=None, recorder_failure=None,
                decisions=[dict(asdict(d), phase=d.phase.name) for d in result.decisions],
                replay_path=path, replay_complete=True, replay_save_error=None)
    observer.attach([game])
    return game


def play_pair(folder, seed, plan, stage, safety):
    panel = plan[stage]
    pair = []
    with players(panel["specs"]) as bots:
        require([bot.describe() for bot in bots] == panel["agents"], "resolved identities changed")
        try:
            bots[0].warm()
        except Exception as exc:
            raise Unsafe("warm failure", dict(error=type(exc).__name__)) from None
        for seat in plan["seat_order"]:
            game = play_seat(folder, seed, seat, bots, plan, stage)
            game["replay_sha256"] = safety.audit(folder, game, plan, stage)
            pair.append(game)
    publish(folder / f"{seed}.json", pair)
    return pair


def read_pair(folder, seed, plan, stage, safety):
    raw = (folder / f"{seed}.json").read_bytes()
    pair = load_json(raw)
    check(raw == encode(pair) and [(g["seed"], g["a_seat"]) for g in pair] == [(seed, 0), (seed, 1)],
          "invalid journal")
    for game in pair:
        check(safety.audit(folder, game, plan, stage) == game["replay_sha256"], "changed archive")
    return pair


def paired_analysis(pairs, scores):
    result = arena._paired_analysis(pairs)
    check(result["complete_pairs"] == len(pairs) and result["score"] == mean(scores), "invalid sample")
    if result["score_ci95"] is None:
        # The shared arena suppresses intervals below five pairs. P4.3 explicitly
        # requires the same paired resampling on the four deployment pairs.
        rng = random.Random(0)
        samples = sorted(mean(rng.choices(scores, k=len(scores))) for _ in range(2000))
        result.update(bootstrap_replicates=2000,
                      score_ci95=[arena._percentile(samples, p) for p in (.025, .975)])
    del result["minimum_ci_pairs"]
    return dict(result, interpretation="descriptive after sequential stopping")


def receipt(plan, stage, evidence, pairs, scores, safety, journals, screen_sha):
    paired = paired_analysis(pairs, scores)
    games = [g for pair in pairs for g in pair]
    finished = [arena._game_score(g) for g in games if not g["truncated"]]
    result = dict(version=VERSION, stage=stage, plan_sha256=digest(encode(plan)), journals=journals,
                  pairs=evidence.count, stopping_pair=evidence.count, stopping_seed=games[-1]["seed"],
                  log_U=math.log(evidence.upper), log_L=math.log(evidence.lower),
                  U=str(evidence.upper), L=str(evidence.lower), pair_scores=scores, paired=paired,
                  sweeps=scores.count(1), splits=scores.count(.5), losses=scores.count(0),
                  three_quarter=scores.count(.75), one_quarter=scores.count(.25),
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
    yield root / "claim.json", dict(version=VERSION, plan_sha256=pin, suite=plan["suite"],
                                   blocks={stage: plan[stage]["seeds"] for stage in STAGES})
    for stage in STAGES:
        yield root / stage / "schedule.json", dict(version=VERSION, plan_sha256=pin, stage=stage,
                                                    seeds=plan[stage]["seeds"], seats=plan["seat_order"])


def initialize(root, plan):
    # The directory itself is the exclusive initialization marker. Never
    # regenerate a missing plan, schedule or claim on a later invocation.
    root.mkdir(parents=True, exist_ok=False)
    for stage in STAGES:
        (root / stage).mkdir()
    for path, record in records(root, plan):
        publish(path, record)
    (root / "lock").write_bytes(b"1")


# Keep pause.json writable: a full disk must never hide an unsafe pause.
MIN_FREE_BYTES = 2 * 1024 ** 3


def validate(root, plan):
    check(_engine_git_info() == (plan["sha"], False), "checkout changed")
    check(shutil.disk_usage(root).free >= MIN_FREE_BYTES, "less than 2 GiB free for the ledger")
    names = entries(root)
    check("pause.json" not in names, "paused for review")
    required = {"plan.json", "claim.json", "lock", *STAGES}
    check(required <= names <= required | {"STOP", "deployment-claim.json"}, "unexpected ledger entry")
    for path, record in records(root, plan):
        exact(path, record)


def run_stage(root, plan, stage, *, verify=False, screen_sha=None):
    folder = root / stage
    seeds = plan[stage]["seeds"]
    seal = folder / "receipt.json"
    checking = verify or seal.exists()
    missing = inventory(folder, seeds)
    complete = len(seeds) - len(missing)
    check(missing == seeds[complete:], "journal gap")
    check(not verify or seal.is_file(), "missing terminal receipt")
    if stage == "deploy":
        check(screen_sha, "deployment requires verified screen")
        binding = dict(version=VERSION, plan_sha256=digest(encode(plan)), screen_sha256=screen_sha)
        claim = root / "deployment-claim.json"
        if not claim.exists():
            check(not checking and entries(folder) == {"schedule.json"}, "unclaimed deployment")
            publish(claim, binding)
        exact(claim, binding)
    evidence, safety = Evidence(), Safety()
    scores, pairs, journals = [], [], []
    for index, seed in enumerate(seeds):
        new = index >= complete
        if new:
            check(not checking, "missing sealed pair")
            if (root / "STOP").exists():
                return None
            validate(root, plan)
            if stage == "deploy":
                exact(claim, binding)
                check(digest((root / "screen/receipt.json").read_bytes()) == screen_sha, "changed screen")
            check(inventory(folder, seeds) == seeds[index:], "unexpected dispatch")
        try:
            pair = (play_pair if new else read_pair)(folder, seed, plan, stage, safety)
            check(pair[0]["starting_seat"] == pair[1]["starting_seat"], "different starting seats")
        except Unsafe as exc:
            exc.report.update(seed=seed, completed_pairs=index)
            raise
        except (CheckoutError, OSError):
            # Host I/O must not burn the protocol. warm() and play_game
            # already classify agent exceptions (including OSError) above.
            raise
        except Exception as exc:
            raise Unsafe("pair or replay audit failed", dict(seed=seed, completed_pairs=index,
                                                            error=type(exc).__name__)) from None
        # No game is scored until both seats pass all audits. Until the
        # terminal receipt, even the products exist only in process memory.
        journals.append(digest((folder / f"{seed}.json").read_bytes()))
        pairs.append(pair)
        score = mean(arena._game_score(g) for g in pair)
        scores.append(score)
        evidence = evidence.advance(score)
        if new:
            print(f"{stage} {evidence.count} / {len(seeds)}", flush=True)
        if stage == "screen" and evidence.decision() != "continue":
            break
    check(stage != "screen" or evidence.decision() != "continue", "missing boundary")
    check(inventory(folder, seeds) == seeds[evidence.count:], "played beyond stopping pair")
    validate(root, plan)
    result = receipt(plan, stage, evidence, pairs, scores, safety, journals, screen_sha)
    (exact if checking else publish)(seal, result)
    return result


def run(root, plan, mode):
    if mode == "plan":
        initialize(root, plan)
        return
    with ledger.exclusive(root / "lock"):
        validate(root, plan)
        if "deployment-claim.json" not in entries(root):
            check(entries(root / "deploy") == {"schedule.json"}, "unclaimed deployment")
        with pause_on_unsafe(root, "screen", VERSION):
            screen = run_stage(root, plan, "screen", verify=mode != "screen" or
                               (root / "deployment-claim.json").exists())
        if mode == "deploy" or (mode == "verify" and (root / "deployment-claim.json").exists()):
            check(screen["decision"] == "H1" and screen["safety"]["findings"] == 0, "safe H1 required")
            with pause_on_unsafe(root, "deploy", VERSION):
                return run_stage(root, plan, "deploy", verify=mode == "verify", screen_sha=digest(encode(screen)))
        return screen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "screen", "deploy", "verify"))
    parser.add_argument("--ckpt", type=Path, default=ledger.T49 / "phase2/cycle6/manifest.json")
    args = parser.parse_args()
    # python -m imports catan_bots (and thus NumPy and Torch) before this
    # module. Start a fresh interpreter if native pools could be initialized
    # with the wrong limits. Only that interpreter may touch the ledger.
    if any(os.environ.get(k) != v for k, v in THREAD_ENV.items()):
        raise SystemExit(subprocess.call([sys.executable, "-m", __spec__.name, *sys.argv[1:]],
                                         env={**os.environ, **THREAD_ENV}))
    cpu()
    run(BASE, make_plan(args.ckpt), args.mode)


if __name__ == "__main__":
    main()
