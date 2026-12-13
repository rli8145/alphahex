"""Run one preregistered phase 2 cycle, resuming from local shards, fits and pairs."""

import argparse
import json
import os
import time

import torch

from catan_engine.replay import _engine_git_info

from ._validation import load_json
from .cycle_arena import healthy
from .cycle_fit import supported
from .diagnostic_games import ROOT, collect, config
from .heldout import FINAL, FIRST, PAIRS, claim_for, ensure_ledger, next_confirmation
from .leaf import digest, load_models
from .phase2_fit import fit_cycle
from .scale import (
    checked, directory, evaluate, gate, promotion, replay_decision, resolve, stopped, verify_evidence,
)
from .scale_contract import LINEAGE_VERSION, PHASE2_PLAN_VERSION, PHASE2_REPORT_VERSION, CyclePlan, ScaleReport
from .scale_data import ScaleActor, seeds
from .self_play import atomic, encode


def make_plan(n, sha, started_ns, first):
    if n not in (4, 5, 6) or first < FIRST or (first-FIRST) % PAIRS or first+PAIRS > FINAL:
        raise ValueError("invalid cycle or held-out allocation")
    spec = config(f"cycle{n}")
    i = n - 4
    blocks = dict(spec["blocks"], probe=[1540000 + i*100000, 60], screen=[25592 + i*18, 6],
                  qualifier=[25598 + i*18, 12], tracking=[28012 + i*6, 6],
                  confirmation=[first, PAIRS], final=[FINAL, PAIRS])
    return CyclePlan(version=PHASE2_PLAN_VERSION, cycle=n, sha=sha, started_ns=started_ns, blocks=blocks,
                     teacher=spec["teacher"], incumbent="mcts", replay_cycles=list(range(4, n+1)),
                     gen_workers=10, panel_workers=6)


def verify_fit(root, plan, result):
    data = result["dataset"]
    if (type(result["version"]) is not int or result["version"] != PHASE2_REPORT_VERSION
            or result["models"] != load_models(root / "manifest.json")[2]
            or data["teacher"] != ScaleActor(plan["teacher"]).describe() or not supported(result)):
        raise ValueError("phase 2 fit, teacher or support mismatch")
    for n, corpus in zip(plan["replay_cycles"], data["corpora"], strict=True):
        source = directory(root.parent, n)
        if (corpus["blocks"] != config(source.name)["blocks"]
                or corpus["manifest_sha256"] != digest(source / "corpus.json")):
            raise ValueError("changed replay window")


def verify_report(root, report, history):
    plan = report["plan"]
    pins = {}
    reasons = replay_decision(root, report, pins)
    if reasons != report["reasons"] or report["decision"] != ("retain" if reasons else "promote"):
        raise ValueError("inconsistent decision")
    if not report["qualifier"] or len(report["tracking"]) != 8:
        raise ValueError("incomplete cycle")
    for stage, rows in (("screen", report["screens"]), ("tracking", report["tracking"]),
                        ("qualifier", [report["qualifier"]]), ("confirmation", [report["confirmation"]]),
                        ("final", [report["final"]])):
        for row in rows:
            if row is None:
                continue
            if not healthy(row) or row["seeds"] != list(seeds(plan, stage)) or row["sha"] != plan["sha"]:
                raise ValueError("invalid cycle evidence")
            if stage in ("confirmation", "final"):
                # The ledger must outlive every summary that depends on it.
                first = plan["blocks"][stage][0]
                path = ensure_ledger(root.parent.parent) / f"{first}.json"
                claim = claim_for(plan, stage, row["specs"], row["agents"])
                if not path.exists() or path.read_bytes() != encode(claim):
                    raise ValueError("held-out reservation missing or changed")
    promoted = []
    accepted = False
    if not reasons:
        promoted.append(promotion(plan, report["candidate"], report["manifest_sha256"], report["confirmation"]))
        if report["final"] is None:
            raise ValueError("missing final replication")
        verify_evidence(report["final"], pins)
        accepted = not gate(report["final"], plan, "final", report["candidate"])
    elif report["final"] is not None:
        raise ValueError("unexpected final replication")
    if (report["lineage"] != dict(version=LINEAGE_VERSION, promotions=promoted)
            or report["consecutive_retains"] != (len(history)+1 if reasons else 0)
            or report["accepted"] is not accepted):
        raise ValueError("unverified phase 2 outcome")


def read_history(base, n):
    history = []
    for cycle in range(4, n):
        if history and stopped(history[-1]):
            raise ValueError("series already stopped")
        root = directory(base, cycle)
        report = checked(root / "summary.json", ScaleReport, PHASE2_REPORT_VERSION)
        plan = checked(root / "plan.json", CyclePlan, PHASE2_PLAN_VERSION)
        expected = make_plan(cycle, plan["sha"], plan["started_ns"], plan["blocks"]["confirmation"][0])
        if (encode(plan) != encode(expected) or plan != report["plan"]
                or report["manifest_sha256"] != digest(root / "manifest.json")
                or report["fit"] != load_json((root / "fit.json").read_bytes())):
            raise ValueError("changed cycle history")
        verify_fit(root, plan, report["fit"])
        verify_report(root, report, history)
        history.append(report)
    return history


def run(n):
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"
    torch.set_num_threads(1)
    root = directory(ROOT, n)
    summary = root / "summary.json"
    if summary.exists():
        return read_history(ROOT, n + 1)[-1]
    history = read_history(ROOT, n)
    if history and stopped(history[-1]):
        raise ValueError("phase 2 stopped, review required")
    sha, dirty = _engine_git_info()
    if not sha or dirty is not False:
        raise ValueError("run from a clean committed checkout")
    ensure_ledger(ROOT.parent)
    path = root / "plan.json"
    if path.exists():
        prior = checked(path, CyclePlan, PHASE2_PLAN_VERSION)
        plan = make_plan(n, sha, prior["started_ns"], prior["blocks"]["confirmation"][0])
        if encode(prior) != encode(plan):
            raise ValueError("different cycle plan, follow the crash recovery protocol")
    else:
        if root.exists() and any(p.suffix != ".tmp" for p in root.iterdir()):
            raise ValueError("missing cycle plan")
        plan = make_plan(n, sha, time.time_ns(), next_confirmation(ROOT.parent))
        atomic(path, encode(plan))
    resolve("mcts", {})
    fit_path = root / "fit.json"
    if not fit_path.exists():
        collect(root.name, plan["gen_workers"])
        result = fit_cycle(root, plan, history)
        atomic(fit_path, encode(result))
    result = load_json(fit_path.read_bytes())
    verify_fit(root, plan, result)
    report = evaluate(root, plan, result, history)
    # Compare the wire representation, including resolved identities, before publishing.
    data = (json.dumps(report, indent=2, allow_nan=False) + "\n").encode()
    verify_report(root, load_json(data), history)
    atomic(summary, data)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cycle", type=int, choices=(4, 5, 6), required=True)
    outcome = run(parser.parse_args().cycle)
    print(outcome["decision"], outcome["reasons"], "accepted", outcome["accepted"], flush=True)
