"""Run one phase 3 cycle from the verified champion. Resume at the same clean revision."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import torch

from catan_bots.mcts_bot import DEADLINE_MARGIN_VERSION
from catan_engine.replay import _engine_git_info
from catan_eval.arena import ML_SCALE_SEEDS_VERSION

from ._validation import load_json
from .cycle_arena import healthy, paired_match, performance_reasons
from .cycle_fit import supported
from .diagnostic_games import CHAMPION, CHAMPION_PIN, TEACHERS, collect, config
from .heldout import PAIRS
from .leaf import digest, load_models
from .phase2 import ROOT as PREVIOUS, read_history as previous_history
from .phase2_fit import corpus_name, fit_cycle
from .scale import PROTOCOL, checked, directory, promotion, resolve, spec_for
from .scale_contract import (
    LINEAGE_VERSION, PHASE3_PLAN_VERSION, PHASE3_REPORT_VERSION, TEACHER_REPORT_VERSION,
    GC_TRACE_VERSION, TIMED_PLAN_VERSION, TIMED_REPORT_VERSION,
    ChampionPlan, ChampionReport, PhaseTeacher, TeacherReport, TimedPlan, TimedReport,
)
from .scale_data import ScaleActor, seeds
from .self_play import atomic, encode
from .series_ledger import FINAL, FIRST, claim, ledger, next_block, publish

ROOT = PREVIOUS.parent / "phase3"
TIMES = (1.5, 5., 15.)
BUDGET = "128x9"
FROZEN_SHA = "f1e379b7ccea9582e35bd3c9221aad4281b494cb2e6304bce6e33157aaeb733a"
SELECTION_NOTE = ("Winner's curse may inflate the prior development score. Cycle 8 remains a retention. "
                  "Use only the fresh qualification and independent confirmation, without pooling.")
DOCS = Path(__file__).resolve().parents[2] / "docs/ml"


def make_plan(n, history, sha, start):
    """History starts with the promoted cycle 6 report, never a phase 1 actor."""
    i = n - 7
    if not 0 <= i < 10 or len(history) != i + 1 or history[-1]["consecutive_retains"] >= 3:
        raise ValueError("out of sequence, stopped or allocation exhausted")
    winner = history[-1]["lineage"]["promotions"][-1]
    it, width = TEACHERS[BUDGET]
    teacher = PhaseTeacher(spec=winner["spec"], manifest_sha256=winner["manifest_sha256"],
                           full=it, depth=6, breadth=width, cheap=1, cheap_depth=1, cheap_breadth=4)
    base = 2000000 + 100000*i
    first = FIRST + PAIRS * sum(r["confirmation"] is not None for r in history[1:])
    blocks = dict(train=[base, 3000], val=[base+20000, 240], eval=[base+30000, 240],
                  probe=[base+40000, 60], qualifier=[25646+12*i, 12], long=[25818+6*i, 6],
                  confirmation=[first, PAIRS], final=[FINAL, PAIRS])
    for j in range(3):
        blocks[f"track{j}"] = [28030+18*i+6*j, 6]
        blocks[f"time{j}"] = [25800+6*j, 6]
    replay = [k for k in range(7, n+1) if k != 9][-2:]
    plan = ChampionPlan(version=PHASE3_PLAN_VERSION, cycle=n, sha=sha, started_ns=start, blocks=blocks,
                        teacher=teacher, incumbent=teacher["spec"], replay_cycles=replay,
                        gen_workers=10, panel_workers=6, seed_version=ML_SCALE_SEEDS_VERSION)
    if n < 9:
        return plan
    if n == 9:
        for key in ("train", "val", "eval", "probe"):
            del blocks[key]
        plan["gen_workers"] = 0
    return TimedPlan(**dict(plan, version=TIMED_PLAN_VERSION), margin_version=DEADLINE_MARGIN_VERSION,
                     margin_ms=250, gc_trace_version=GC_TRACE_VERSION, frozen_cycle=8 if n == 9 else None,
                     frozen_sha256=FROZEN_SHA if n == 9 else None)


def plan_schema(n):
    return (ChampionPlan, PHASE3_PLAN_VERSION) if n < 9 else (TimedPlan, TIMED_PLAN_VERSION)


def timed_spec(spec, plan):
    if plan.get("margin_ms") is None:
        return spec
    return spec + ("," if ":" in spec else ":") + f"margin_ms={plan['margin_ms']}"


def gate(row):
    """Check both sides' deadlines so a weakened opponent cannot qualify a candidate."""
    protocol = row["protocol"]
    reasons = performance_reasons(row, protocol=protocol, qualify=row["suite"] == "dev2")
    if row["games"] != row["finished_games"] + row["truncated_games"]:
        raise ValueError("inconsistent finished and capped game counts")
    phases = row["latency_by_agent_and_phase"]["b"].values()
    if not phases or any(p["deadline_fallback"] or p["late_proven_win"] or p["determinize_fallback"]
                         or max(p["max_s"], p["p95_s"]) >= protocol["deadline_s"] for p in phases):
        reasons.append("incumbent latency or fallback")
    return reasons


def panel(root, plan, stage, a, b, deadline, pins, saved=None):
    verified = saved is not None
    receipt = root / f"{stage}.json"
    timed = deadline is not None and plan["version"] == TIMED_PLAN_VERSION
    specs = tuple(timed_spec(spec, plan) if timed else spec for spec in (a, b))
    panel_pins = {s: pins[base] for base, s in zip((a, b), specs) if base in pins}
    agents = tuple(resolve(s, panel_pins) for s in specs)
    suite = "heldout2" if stage in ("confirmation", "final") else "dev2"
    block = list(seeds(plan, stage))
    protocol = dict(PROTOCOL, version=plan["version"], deadline_s=deadline, pairs=len(block))
    if timed:
        timing = {k: plan[k] for k in ("margin_version", "margin_ms")}
        if any(agent["config"].get(k) != v for agent in agents for k, v in timing.items()):
            raise ValueError("asymmetric or missing stop margin")
        protocol.update(**timing, gc_trace_version=plan["gc_trace_version"])
    if suite == "heldout2":
        root = claim(root.parent.parent, plan, stage, specs, agents, verify=verified or receipt.exists())
    if verified or receipt.exists():
        proof = saved if verified else load_json(receipt.read_bytes())
        journal = root / "arena" / stage
        traces = hashlib.sha256()
        for seed in block:
            traces.update((journal / f"{seed}.json").read_bytes())
        if traces.hexdigest() != proof["records_sha256"]:
            raise ValueError(f"changed {stage} journal")
    if not verified:
        saved = paired_match(root, plan["panel_workers"], stage, specs, agents, block, suite, deadline, protocol, revision=plan["sha"])
    if timed and saved.get("gc", {}).get("version") != plan["gc_trace_version"]:
        raise ValueError("missing panel collection trace")
    if (not healthy(saved) or saved["seeds"] != block or saved["sha"] != plan["sha"]
            or saved["protocol"] != protocol or saved["deadline_s"] != deadline
            or saved["suite"] != suite or saved["workers"] != 6
            or saved["games"] != 2*len(block) or saved["paired"]["complete_pairs"] != len(block)
            or encode(saved["agents"]) != encode(agents) or tuple(saved["specs"]) != specs):
        raise ValueError(f"invalid or incomplete {stage}, pause for review")
    return saved


def evaluate(root, plan, fit, history, saved=None, *, through=None):
    """Replay the same gate and opponent selection when loading an existing report."""
    if not supported(fit):
        raise ValueError("offline support failure")
    base = history[0]["lineage"]["promotions"]
    promos = list(history[-1]["lineage"]["promotions"])
    if not base or promos[:len(base)] != base:
        raise ValueError("missing or changed starting lineage")
    incumbent = plan["incumbent"]
    source = directory(root.parent, plan["frozen_cycle"]) if plan.get("frozen_cycle") else root
    candidate = spec_for(source, "tempered-blend")
    pin = digest(source / "manifest.json")
    if plan.get("frozen_cycle") and (
            pin != plan["frozen_sha256"] or pin != history[-1]["manifest_sha256"]
            or history[-1]["candidate"] != candidate or incumbent != CHAMPION
            or history[-1]["consecutive_retains"] != 2 or fit != history[-1]["fit"]):
        raise ValueError("unexpected frozen candidate or entering champion")
    pins = {p["spec"]: p["manifest_sha256"] for p in promos}
    pins[candidate] = pin

    def play(stage, a, b, deadline, key=None, index=None):
        existing = None
        if saved is not None:
            existing = saved[key or stage]
            if index is not None:
                existing = existing[index]
            if existing is None:
                raise ValueError("missing " + stage)
        return panel(root, plan, stage, a, b, deadline, pins, existing)

    def milestone(stage, row):
        # An audited panel published at a pause must match on resumption.
        path = root / f"{stage}.json"
        if path.exists() or through == stage:
            publish(path, row)

    qualifier = play("qualifier", candidate, incumbent, 1.5)
    milestone("qualifier", qualifier)
    reasons = gate(qualifier)
    if through == "qualifier":
        return qualifier
    previous = promos[-2 if len(promos) > len(base) else -1]["spec"]
    tracking = [play(f"track{i}", candidate, b, None, "tracking", i)
                for i, b in enumerate(("mcts", "lookahead1", previous))]
    confirmation = final = None
    if not reasons:
        confirmation = play("confirmation", candidate, incumbent, 5.)
        milestone("confirmation", confirmation)
        reasons = gate(confirmation)
        if through == "confirmation":
            return confirmation
    streak = history[-1]["consecutive_retains"] + 1 if reasons else 0
    scaling = []
    if not reasons:
        promos.append(promotion(plan, candidate, pin, confirmation))
        scaling.append(play("long", candidate, incumbent, 15., "time_scaling", 0))
    promoted_here = len(promos) - len(base)
    if (not reasons and promoted_here == 1) or (streak == 3 and promoted_here == 0):
        for i, deadline in enumerate(TIMES):
            scaling.append(play(f"time{i}", promos[-1]["spec"], "mcts", deadline, "time_scaling", len(scaling)))
    if streak == 3 and promoted_here:
        final = play("final", promos[-1]["spec"], promos[-2]["spec"], 5.)
    wall = saved["wall_seconds"] if saved is not None else (time.time_ns() - plan["started_ns"]) / 1e9
    result = ChampionReport(version=PHASE3_REPORT_VERSION, plan=plan, fit=fit, manifest_sha256=pin,
                            candidate=candidate, screens=[], qualifier=qualifier, tracking=tracking,
                            confirmation=confirmation, decision="retain" if reasons else "promote", reasons=reasons,
                            lineage=dict(version=LINEAGE_VERSION, promotions=promos), consecutive_retains=streak,
                            time_scaling=scaling, final=final, accepted=final is not None and not gate(final),
                            wall_seconds=wall)
    if plan["version"] == TIMED_PLAN_VERSION:
        result = TimedReport(**dict(result, version=TIMED_REPORT_VERSION),
                             selection_note=SELECTION_NOTE if plan.get("frozen_cycle") else None)
    if saved is not None and encode(result) != encode(saved):
        raise ValueError("changed champion, gate or evidence")
    return result


def long_budget_warning(report):
    """Flag only a loss to the displaced incumbent, never the separate mcts time sweep."""
    return any(row["deadline_s"] == 15. and row["specs"][1] == timed_spec(report["plan"]["incumbent"], report["plan"])
               and row["paired"]["score"] < .5 for row in report["time_scaling"])


def verified_fit(root, plan):
    fit = load_json((root / "fit.json").read_bytes())
    data = fit["dataset"]
    if (fit["version"] != PHASE3_REPORT_VERSION or fit["models"] != load_models(root / "manifest.json")[2]
            or data["teacher"] != ScaleActor(plan["teacher"]).describe() or not supported(fit)
            or data["train"]["games"] != 3000 * len(plan["replay_cycles"])):
        raise ValueError("phase 3 fit or support mismatch")
    for n, card in zip(plan["replay_cycles"], data["corpora"], strict=True):
        source = directory(root.parent, n)
        if (card["blocks"] != config(corpus_name(plan, n))["blocks"]
                or card["manifest_sha256"] != digest(source / "corpus.json")
                or card["revision"] != load_json((source / "plan.json").read_bytes())["sha"]):
            raise ValueError("changed replay corpus")
    return fit


def history_before(n):
    last = previous_history(PREVIOUS, 7)[-1]
    if not last["accepted"] or last["candidate"] != CHAMPION or last["manifest_sha256"] != CHAMPION_PIN:
        raise ValueError("unverified starting champion")
    calibration = checked(ROOT / "teacher.json", TeacherReport, TEACHER_REPORT_VERSION)
    published = load_json((DOCS / "T4.9-phase3-teacher.summary.json").read_bytes())
    if calibration != published or calibration["selected"] != BUDGET:
        raise ValueError("teacher selection mismatch")
    history = [last]
    book = ledger(ROOT.parent)
    for cycle in range(7, n):
        root = directory(ROOT, cycle)
        plan = checked(root / "plan.json", *plan_schema(cycle))
        if (plan != make_plan(cycle, history, plan["sha"], plan["started_ns"])
                or (book / "plans" / f"{cycle}.json").read_bytes() != encode(plan)):
            raise ValueError("changed champion plan")
        schema = (ChampionReport, PHASE3_REPORT_VERSION) if cycle < 9 else (TimedReport, TIMED_REPORT_VERSION)
        saved = checked(root / "summary.json", *schema)
        published = DOCS / f"T4.9-cycle{cycle}.summary.json"
        if published.exists() and encode(saved) != encode(load_json(published.read_bytes())):
            raise ValueError("published evidence differs from local history")
        fit = history[-1]["fit"] if plan.get("frozen_cycle") else verified_fit(root, plan)
        history.append(evaluate(root, plan, fit, history, saved))
    return history


def run(n, *, through=None):
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"
    torch.set_num_threads(1)
    root = directory(ROOT, n)
    path = root / "plan.json"
    summary = root / "summary.json"
    if summary.exists():
        return history_before(n+1)[-1]
    history = history_before(n)
    sha, dirty = _engine_git_info()
    if not sha or dirty is not False:
        raise ValueError("clean checkout required")
    book = ledger(ROOT.parent)
    receipt = book / "plans" / f"{n}.json"
    if receipt.exists():
        prior = checked(receipt, *plan_schema(n))
        plan = make_plan(n, history, sha, prior["started_ns"])
        if not root.exists() and encode(plan) == encode(prior):
            # A crash after writing the receipt can precede the plan. Never regenerate
            # if a dispatched cycle could instead have been deleted.
            raise ValueError("missing cycle, reconcile plan receipt before resuming")
        if not path.exists() or encode(plan) != encode(prior) or path.read_bytes() != encode(plan):
            raise ValueError("missing or changed plan, stop for review")
    else:
        if root.exists():
            raise ValueError("cycle exists without receipt")
        plan = make_plan(n, history, sha, time.time_ns())
        if next_block(book) != plan["blocks"]["confirmation"][0]:
            raise ValueError("unreconciled confirmation ledger")
        publish(receipt, plan)
        atomic(path, encode(plan))
    resolve(plan["incumbent"], {plan["incumbent"]: plan["teacher"]["manifest_sha256"]})
    if plan.get("frozen_cycle"):
        fit = history[-1]["fit"]
    else:
        if not (root / "fit.json").exists():
            collect(corpus_name(plan, n), plan["gen_workers"])
            result = fit_cycle(root, plan, history[1:])
            atomic(root / "fit.json", encode(result))
        fit = verified_fit(root, plan)
    report = evaluate(root, plan, fit, history, through=through)
    if "decision" not in report:
        return report
    data = (json.dumps(report, indent=2, allow_nan=False) + "\n").encode()
    evaluate(root, plan, fit, history, load_json(data))
    atomic(summary, data)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cycle", type=int, choices=range(7, 17), required=True)
    parser.add_argument("--through", choices=("qualifier", "confirmation"),
                        help="Pause after a complete audited panel, then resume at the pinned revision.")
    args = parser.parse_args()
    outcome = run(args.cycle, through=args.through)
    if "decision" not in outcome:
        print(args.through, outcome["paired"], gate(outcome), flush=True)
        raise SystemExit(0)
    print(outcome["decision"], outcome["reasons"], "streak", outcome["consecutive_retains"], flush=True)
    if outcome["decision"] == "promote":
        print("15 s red flag vs displaced champion", long_budget_warning(outcome), flush=True)
