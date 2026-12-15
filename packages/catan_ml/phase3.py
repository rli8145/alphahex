"""Run one phase 3 cycle from the verified champion. Resume at the same clean revision."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import torch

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
    ChampionPlan, ChampionReport, PhaseTeacher, TeacherReport,
)
from .scale_data import ScaleActor, seeds
from .self_play import atomic, encode
from .series_ledger import FINAL, FIRST, claim, ledger, next_block, publish

ROOT = PREVIOUS.parent / "phase3"
TIMES = (1.5, 5., 15.)
BUDGET = "128x9"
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
    return ChampionPlan(version=PHASE3_PLAN_VERSION, cycle=n, sha=sha, started_ns=start, blocks=blocks,
                        teacher=teacher, incumbent=teacher["spec"], replay_cycles=list(range(max(7,n-1), n+1)),
                        gen_workers=10, panel_workers=6, seed_version=ML_SCALE_SEEDS_VERSION)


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
    specs = (a, b)
    agents = tuple(resolve(s, pins) for s in specs)
    suite = "heldout2" if stage in ("confirmation", "final") else "dev2"
    block = list(seeds(plan, stage))
    protocol = dict(PROTOCOL, version=PHASE3_PLAN_VERSION, deadline_s=deadline, pairs=len(block))
    if suite == "heldout2":
        root = claim(root.parent.parent, plan, stage, specs, agents, verify=verified)
    if verified:
        journal = root / "arena" / stage
        traces = hashlib.sha256()
        for seed in block:
            traces.update((journal / f"{seed}.json").read_bytes())
        if traces.hexdigest() != saved["records_sha256"]:
            raise ValueError(f"changed {stage} journal")
    else:
        saved = paired_match(root, 6, stage, specs, agents, block, suite, deadline, protocol, revision=plan["sha"])
    if (not healthy(saved) or saved["seeds"] != block or saved["sha"] != plan["sha"]
            or saved["protocol"] != protocol or saved["deadline_s"] != deadline
            or saved["suite"] != suite or saved["workers"] != 6
            or saved["games"] != 2*len(block) or saved["paired"]["complete_pairs"] != len(block)
            or encode(saved["agents"]) != encode(agents) or tuple(saved["specs"]) != specs):
        raise ValueError(f"invalid or incomplete {stage}, pause for review")
    return saved


def evaluate(root, plan, fit, history, saved=None):
    """Replay the same gate and opponent selection when loading an existing report."""
    if not supported(fit):
        raise ValueError("offline support failure")
    base = history[0]["lineage"]["promotions"]
    promos = list(history[-1]["lineage"]["promotions"])
    if not base or promos[:len(base)] != base:
        raise ValueError("missing or changed starting lineage")
    incumbent = plan["incumbent"]
    candidate = spec_for(root, "tempered-blend")
    pin = digest(root / "manifest.json")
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

    qualifier = play("qualifier", candidate, incumbent, 1.5)
    reasons = gate(qualifier)
    previous = promos[-2 if len(promos) > len(base) else -1]["spec"]
    tracking = [play(f"track{i}", candidate, b, None, "tracking", i)
                for i, b in enumerate(("mcts", "lookahead1", previous))]
    confirmation = final = None
    if not reasons:
        confirmation = play("confirmation", candidate, incumbent, 5.)
        reasons = gate(confirmation)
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
    if saved is not None and encode(result) != encode(saved):
        raise ValueError("changed champion, gate or evidence")
    return result


def long_budget_warning(report):
    """Flag only a loss to the displaced incumbent, never the separate mcts time sweep."""
    return any(row["deadline_s"] == 15. and row["specs"][1] == report["plan"]["incumbent"]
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
        plan = checked(root / "plan.json", ChampionPlan, PHASE3_PLAN_VERSION)
        if (plan != make_plan(cycle, history, plan["sha"], plan["started_ns"])
                or (book / "plans" / f"{cycle}.json").read_bytes() != encode(plan)):
            raise ValueError("changed champion plan")
        saved = checked(root / "summary.json", ChampionReport, PHASE3_REPORT_VERSION)
        published = DOCS / f"T4.9-cycle{cycle}.summary.json"
        if published.exists() and encode(saved) != encode(load_json(published.read_bytes())):
            raise ValueError("published evidence differs from local history")
        history.append(evaluate(root, plan, verified_fit(root, plan), history, saved))
    return history


def run(n):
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
        prior = checked(receipt, ChampionPlan, PHASE3_PLAN_VERSION)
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
    if not (root / "fit.json").exists():
        collect(corpus_name(plan, n), plan["gen_workers"])
        result = fit_cycle(root, plan, history[1:])
        atomic(root / "fit.json", encode(result))
    fit = verified_fit(root, plan)
    report = evaluate(root, plan, fit, history)
    data = (json.dumps(report, indent=2, allow_nan=False) + "\n").encode()
    evaluate(root, plan, fit, history, load_json(data))
    atomic(summary, data)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cycle", type=int, choices=range(7, 17), required=True)
    outcome = run(parser.parse_args().cycle)
    print(outcome["decision"], outcome["reasons"], "streak", outcome["consecutive_retains"], flush=True)
    if outcome["decision"] == "promote":
        print("15 s red flag vs displaced champion", long_budget_warning(outcome), flush=True)
