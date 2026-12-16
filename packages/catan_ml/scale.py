"""Run or resume one preregistered T4.9 cycle from a clean checkout."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import torch

from catan_engine.replay import _engine_git_info
from catan_eval.agents import CYCLE_AGENTS, TEMPERED_AGENTS, create_agent, parse_spec
from catan_eval.arena import ARENA_REPORT_VERSION, SUITE_VERSION

from ._validation import load_json
from .cycle_arena import healthy, paired_match, performance_reasons, select
from .cycle_contract import CYCLE_VERSION
from .cycle_fit import fit, supported
from .heldout import FIRST, PAIRS, next_confirmation, reserve
from .leaf import digest, load_models
from .scale_contract import (
    LINEAGE_VERSION, PHASE2_PLAN_VERSION, PHASE2_REPORT_VERSION, PLAN_VERSION, REPORT_VERSION,
    CyclePlan, Lineage, Promotion, ScaleReport, Teacher,
)
from .scale_data import ScaleActor, directory, generate, seeds
from .self_play import atomic, encode

PROTOCOL = dict(version=PLAN_VERSION, margin=.025, pairs=123, deadline_s=1.5, max_turns=300,
                max_actions=60000, target_vp=15, max_caps=0, suite_version=SUITE_VERSION,
                arena=ARENA_REPORT_VERSION)
ROOT = Path("data/training/t49")


def variants_for(plan):
    return TEMPERED_AGENTS if plan["version"] == PHASE2_PLAN_VERSION else CYCLE_AGENTS


def protocol_for(plan):
    return dict(PROTOCOL, version=plan["version"])



def make_plan(cycle, history, gen_workers, panel_workers, sha, started_ns, *, first=None):
    i = cycle - 2
    # Phase 1 is closed after cycles 2-3. Later indices would reuse phase 2's dev2 blocks
    # (cycle 4 = screen 25592, qualify 25598, tracking 28012), so refuse them.
    if not 0 <= i < 2 or i != len(history):
        raise ValueError("nonconsecutive cycle or exhausted seed allocation")
    if not 1 <= gen_workers <= 12 or not 1 <= panel_workers <= 8:
        raise ValueError("use 1-12 generation and 1-8 panel workers")
    promotions = history[-1]["lineage"]["promotions"] if history else []
    incumbent = promotions[-1]["spec"] if promotions else "mcts"
    teacher = Teacher(spec=incumbent if promotions else "heuristic",
                      manifest_sha256=promotions[-1]["manifest_sha256"] if promotions else None,
                      full=24, cheap=1, depth=1, breadth=4)
    minimum = FIRST + PAIRS * sum(r["confirmation"] is not None for r in history)
    if first is None:
        first = minimum
    if first < minimum or (first - FIRST) % PAIRS or first + PAIRS > 24000:
        raise ValueError("invalid confirmation allocation")
    base = 1_000_000 + 10_000 * i
    blocks = dict(train=[base, 192], val=[base + 1000, 24], eval=[base + 2000, 20],
                  probe=[base + 3000, 60], screen=[25556 + 18*i, 6], qualifier=[25562 + 18*i, 12],
                  tracking=[28000 + 6*i, 6], confirmation=[first, PAIRS], final=[24000, 123])
    return CyclePlan(version=PLAN_VERSION, cycle=cycle, sha=sha, started_ns=started_ns,
                     teacher=teacher, incumbent=incumbent, blocks=blocks,
                     replay_cycles=list(range(max(2, cycle-1), cycle+1)),
                     gen_workers=gen_workers, panel_workers=panel_workers)


def checked(path, schema, version):
    record = load_json(path.read_bytes())
    if (not isinstance(record, dict) or record.keys() != schema.__required_keys__
            or type(record["version"]) is not int or record["version"] != version):
        raise ValueError(f"unsupported {schema.__name__} at {path}")
    return record


def spec_for(root, name):
    if name not in CYCLE_AGENTS + TEMPERED_AGENTS:
        raise ValueError("expected a cycle variant")
    return f"{name}:ckpt={(root / 'manifest.json').as_posix()}"


def resolve(spec, pins):
    identity = create_agent(spec, allow_local_checkpoints=True).describe()
    if identity["name"] == "mcts" and identity["config"]["use_value_network"]:
        raise ValueError("model-free mcts required")
    if identity["name"] in CYCLE_AGENTS + TEMPERED_AGENTS:
        manifest = Path(parse_spec(spec).options["ckpt"])
        if digest(manifest) != pins[spec] or identity["config"]["manifest"] != load_json(manifest.read_bytes()):
            raise ValueError("changed cycle manifest")
    return identity


def play(root, plan, stage, label, a, b, pins):
    specs = (a, b)
    identities = tuple(resolve(spec, pins) for spec in specs)
    suite = "heldout2" if stage in ("confirmation", "final") else "dev2"
    protocol = protocol_for(plan)
    deadline = None if stage in ("screen", "tracking") else protocol["deadline_s"]
    if suite == "heldout2":
        base = root.parent.parent if plan["version"] == PHASE2_PLAN_VERSION else root.parent
        root = reserve(base, plan, stage, specs, identities)
    row = paired_match(root, plan["panel_workers"], label, specs, identities, list(seeds(plan, stage)),
                       suite, deadline, protocol, revision=plan["sha"])
    if plan["version"] == PHASE2_PLAN_VERSION and not healthy(row):
        raise ValueError(f"infrastructure fault in {label}, pause for review")
    return row


def gate(run, plan, stage, candidate):
    """Only the timed qualification, confirmation or final can enter a gate."""
    if stage not in ("qualifier", "confirmation", "final"):
        raise ValueError("tracking and selection are never gate evidence")
    qualify = stage == "qualifier"
    opponent = "mcts" if stage == "final" else plan["incumbent"]
    block = list(seeds(plan, stage))
    protocol = protocol_for(plan)
    if (not healthy(run) or run["protocol"] != protocol or run["sha"] != plan["sha"]
            or run["suite"] != ("dev2" if qualify else "heldout2")
            or run["seeds"] != block or run["paired"]["complete_pairs"] != len(block)
            or run["games"] != run["finished_games"] or run["games"] != 2*len(block)
            or run["workers"] != plan["panel_workers"] or run["deadline_s"] != 1.5
            or list(run["specs"]) != [candidate, opponent]
            or run["agents"][0]["name"] not in variants_for(plan)
            or [a["name"] for a in run["agents"]] != [s.split(":")[0] for s in (candidate, opponent)]
            or (opponent == "mcts" and run["agents"][1]["config"]["use_value_network"])):
        return [f"incomplete or invalid {stage}"]
    return performance_reasons(run, protocol=protocol, qualify=qualify)


def promotion(plan, candidate, pin, confirmation):
    return Promotion(cycle=plan["cycle"], spec=candidate, manifest_sha256=pin,
                     confirmation_sha256=hashlib.sha256(encode(confirmation)).hexdigest())


def stopped(report):
    limit = 3 if report["version"] == PHASE2_REPORT_VERSION else 2
    return report["consecutive_retains"] >= limit or report["final"] is not None


def evaluate(root, plan, result, history):
    previous = history[-1] if history else None
    promotions = list(previous["lineage"]["promotions"]) if previous else []
    pin = digest(root / "manifest.json")
    phase2 = plan["version"] == PHASE2_PLAN_VERSION
    names = variants_for(plan)
    variants = [spec_for(root, name) for name in names]
    pins = {p["spec"]: p["manifest_sha256"] for p in promotions}
    pins.update(dict.fromkeys(variants, pin))
    incumbent = plan["incumbent"]
    screens, tracking = [], []
    qualifier = confirmation = None
    candidate = ""
    reasons = ["offline support gate failed"]
    if phase2 and not supported(result):
        raise ValueError("offline support failure, pause for review")
    if supported(result):
        for name, spec in zip(names, variants, strict=True):
            screens.append(play(root, plan, "screen", name, spec, "greedy", pins))
        winner = select(screens)
        reasons = ["screen errors"]
        if phase2 and winner is None:
            raise ValueError("screen failure, pause for review")
        if winner:
            candidate = spec_for(root, winner)
            qualifier = play(root, plan, "qualifier", "qualifier", candidate, incumbent, pins)
            reasons = gate(qualifier, plan, "qualifier", candidate)
            opponents = ["legacy", "greedy", "lookahead1", "mcts"] + [p["spec"] for p in promotions[:-1]]
            for role, a in (("candidate", candidate), ("champion", incumbent)):
                for i, b in enumerate(opponents):
                    tracking.append(play(root, plan, "tracking", f"track-{role}-{i}", a, b, pins))
            if not reasons:
                confirmation = play(root, plan, "confirmation", "confirmation", candidate, incumbent, pins)
                reasons = gate(confirmation, plan, "confirmation", candidate)

    streak = (previous["consecutive_retains"] if previous else 0) + 1 if reasons else 0
    if not reasons:
        promotions.append(promotion(plan, candidate, pin, confirmation))
    version = PHASE2_REPORT_VERSION if phase2 else REPORT_VERSION
    report = ScaleReport(version=version, plan=plan, fit=result, manifest_sha256=pin,
                         candidate=candidate, screens=screens, qualifier=qualifier, tracking=tracking,
                         confirmation=confirmation, decision="retain" if reasons else "promote", reasons=reasons,
                         lineage=Lineage(version=LINEAGE_VERSION, promotions=promotions),
                         consecutive_retains=streak, final=None, accepted=False, wall_seconds=0.)
    if promotions and (phase2 or streak >= 2 or len(promotions) >= 2):
        champion = promotions[-1]["spec"]
        report["final"] = play(root, plan, "final", "final", champion, "mcts", pins)
        report["accepted"] = not gate(report["final"], plan, "final", champion)
    report["wall_seconds"] = (time.time_ns() - plan["started_ns"]) / 1e9
    return report


def check_fit(root, result, plans):
    if (type(result["version"]) is not int or result["version"] != CYCLE_VERSION
            or load_models(root / "manifest.json")[2] != result["models"]
            or result["dataset"]["teacher"] != ScaleActor(plans[-1]["teacher"]).describe()):
        raise ValueError("incompatible fit or changed model")
    for split in ("train", "val", "eval"):
        expected = plans if split == "train" else plans[-1:]
        sources = result["dataset"][split]["sources"]
        for source, plan in zip(sources, expected, strict=True):
            block = seeds(plan, split)
            if (source["cycle"], source["first"], source["last"]) != (plan["cycle"], block[0], block[-1]):
                raise ValueError("changed replay window or split")


def verify_evidence(row, pins):
    """Check the identities behind both specs, including earlier champion files."""
    if row["agents"] != [resolve(spec, pins) for spec in row["specs"]]:
        raise ValueError("promotion identity mismatch")


def replay_decision(root, report, pins):
    """Recompute the path to a retention or promotion from the saved evidence."""
    plan = report["plan"]
    screens = report["screens"]
    if not supported(report["fit"]):
        if screens or report["qualifier"] or report["confirmation"] or report["candidate"]:
            raise ValueError("unexpected arena after support failure")
        return ["offline support gate failed"]
    if [m["agents"][0]["name"] for m in screens] != list(variants_for(plan)):
        raise ValueError("missing variant screen")
    winner = select(screens)
    if winner is None:
        if report["qualifier"] or report["confirmation"] or report["candidate"]:
            raise ValueError("unexpected arena after screen failure")
        return ["screen errors"]
    candidate = spec_for(root, winner)
    if report["candidate"] != candidate or not report["qualifier"]:
        raise ValueError("missing or mismatched finalist")
    pins[candidate] = report["manifest_sha256"]
    verify_evidence(report["qualifier"], pins)
    reasons = gate(report["qualifier"], plan, "qualifier", candidate)
    if reasons:
        if report["confirmation"] is not None:
            raise ValueError("unexpected confirmation")
        return reasons
    if not report["confirmation"]:
        raise ValueError("missing confirmation")
    verify_evidence(report["confirmation"], pins)
    return gate(report["confirmation"], plan, "confirmation", candidate)


def read_history(base, cycle):
    history, promotions = [], []
    streak = 0
    for n in range(2, cycle):
        if history and stopped(history[-1]):
            raise ValueError("series stopped before requested cycle")
        root = directory(base, n)
        report = checked(root / "summary.json", ScaleReport, REPORT_VERSION)
        plan = checked(root / "plan.json", CyclePlan, PLAN_VERSION)
        expected = make_plan(n, history, plan["gen_workers"], plan["panel_workers"], plan["sha"],
                             plan["started_ns"], first=plan["blocks"]["confirmation"][0])
        if (encode(plan) != encode(expected) or plan != report["plan"]
                or report["manifest_sha256"] != digest(root / "manifest.json")
                or report["fit"] != load_json((root / "fit.json").read_bytes())):
            raise ValueError("changed history")
        pins = {p["spec"]: p["manifest_sha256"] for p in promotions}
        reasons = replay_decision(root, report, pins)
        if reasons != report["reasons"]:
            raise ValueError("unverified decision reasons")
        if report["decision"] == "promote" and not reasons:
            promotions.append(promotion(plan, report["candidate"], report["manifest_sha256"], report["confirmation"]))
            streak = 0
        elif report["decision"] == "retain" and report["reasons"]:
            streak += 1
        else:
            raise ValueError("invalid decision")
        if (report["consecutive_retains"] != streak or
                encode(report["lineage"]) != encode(Lineage(version=LINEAGE_VERSION, promotions=promotions))):
            raise ValueError("changed lineage")
        final_due = bool(promotions) and (streak >= 2 or len(promotions) >= 2)
        if final_due != (report["final"] is not None):
            raise ValueError("unexpected or missing final replication")
        if final_due:
            verify_evidence(report["final"], pins)
        accepted = final_due and not gate(report["final"], plan, "final", promotions[-1]["spec"])
        if report["accepted"] is not accepted:
            raise ValueError("unverified acceptance")
        history.append(report)
    return history


def run(base, cycle, gen_workers, panel_workers):
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"
    torch.set_num_threads(1)
    root = directory(base, cycle)
    summary = root / "summary.json"
    if summary.exists():
        return read_history(base, cycle + 1)[-1]
    history = read_history(base, cycle)
    if history and stopped(history[-1]):
        raise ValueError("series stopped, review required")
    sha, dirty = _engine_git_info()
    if not sha or dirty is not False:
        raise ValueError("run from a clean committed checkout")
    path = root / "plan.json"
    prior = checked(path, CyclePlan, PLAN_VERSION) if path.exists() else None
    first = prior["blocks"]["confirmation"][0] if prior else next_confirmation(base)
    plan = make_plan(cycle, history, gen_workers, panel_workers, sha,
                     prior["started_ns"] if prior else time.time_ns(), first=first)
    if prior and encode(prior) != encode(plan):
        raise ValueError("cannot resume a different cycle plan")
    if not prior and root.exists() and any(p.is_dir() or p.suffix != ".tmp" for p in root.iterdir()):
        raise ValueError("missing cycle plan")
    resolve("mcts", {})
    atomic(path, encode(plan))
    plans = [r["plan"] for r in history if r["plan"]["cycle"] in plan["replay_cycles"]] + [plan]
    path = root / "fit.json"
    if not path.exists():
        generate(root, plan)
        result = fit(root, min(6, gen_workers), plans=plans)
        atomic(path, encode(result))
    result = load_json(path.read_bytes())
    check_fit(root, result, plans)
    report = evaluate(root, plan, result, history)
    atomic(summary, (json.dumps(report, allow_nan=False, indent=2) + "\n").encode())
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cycle", type=int, required=True)
    parser.add_argument("--gen-workers", type=int, help="default 8, or 12 on cycle 3")
    parser.add_argument("--panel-workers", type=int, default=6)
    args = parser.parse_args()
    workers = (12 if args.cycle == 3 else 8) if args.gen_workers is None else args.gen_workers
    report = run(ROOT, args.cycle, workers, args.panel_workers)
    print(report["decision"], report["reasons"], "accepted", report["accepted"], flush=True)
