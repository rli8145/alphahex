"""Run a preregistered SO-ISMCTS teacher cycle or resume its pinned stages."""

import argparse
import platform
import time
from pathlib import Path

import numpy
import torch

from catan_bots.search import p41_ledger as prior, p41_screen
from catan_bots.search.p41_ledger import check, entries, exact, publish
from catan_engine.replay import _engine_git_info
from catan_eval import arena
from catan_eval.agents import AGENT_REGISTRY_VERSION

from . import diagnostic_games as games, p42_contract as c, p42_ledger as ledger
from ._validation import load_json
from .cycle_fit import supported
from .heldout import PAIRS
from .leaf import digest, load_models
from .p42_panels import evaluate
from .phase2_fit import corpus_name, fit_cycle
from .scale import checked, resolve, spec_for
from .scale_contract import GC_TRACE_VERSION, PhaseTeacher
from .scale_data import ScaleActor, directory, seeds

TRAIN_GAMES = 3000
OFFLINE_GAMES = 240  # Per offline split, independent of arena pairs.


def model(root, manifest_sha256):
    return dict(spec=spec_for(root, "tempered-blend") + f",hidden={c.HIDDEN}", manifest_sha256=manifest_sha256)


def blocks(n, confirmations):
    i = n - c.CYCLES.start
    check(n in c.CYCLES and 0 <= confirmations <= i, "invalid cycle or confirmation count")
    base = c.TRAINING.start + 100_000 * i
    if n < c.AMENDMENT_START:
        dev, count = 27230 + 18*i, 12
    else:
        # Skip 25766–25835, including the T4.9 cycle 9 time comparison.
        dev = (25682, 25724, 25836, 25878, 25920)[n - c.AMENDMENT_START]
        count = c.LOOKS[-1]
    result = dict(train=[base, TRAIN_GAMES], val=[base+20000, OFFLINE_GAMES], eval=[base+30000, OFFLINE_GAMES],
                  probe=[base+40000, 60], qualifier=[dev, count], deployment=[dev+count, 6],
                  confirmation=[c.FIRST + PAIRS*confirmations, PAIRS])
    for key in c.TIMING:
        suite = "heldout2" if key == "confirmation" else "dev2"
        check(set(seeds({"blocks": result}, key)) <= set(arena.SUITES[suite]), "outside arena suite")
    return result


def make_plan(n, history, header, sha, started_ns):
    check(n == c.CYCLES.start + len(history) and (not history or history[-1]["consecutive_retains"] < 3),
          "series stopped or out of order")
    incumbent = history[-1]["champion"] if history else model(prior.T49 / "phase2/cycle6", games.CHAMPION_PIN)
    teacher = PhaseTeacher(**incumbent, full=90, depth=6, breadth=9, cheap=1, cheap_depth=1, cheap_breadth=4)
    environment = dict(python=platform.python_version(), torch=str(torch.__version__), numpy=numpy.__version__,
                       registry=AGENT_REGISTRY_VERSION, suite=arena.SUITE_VERSION, arena=arena.ARENA_REPORT_VERSION,
                       gc_trace=GC_TRACE_VERSION, threads=1, device="cpu", target_vp=15,
                       max_turns=300, max_actions=60000)
    schema, version = c.plan_schema(n)
    amendment = {}
    if n >= c.AMENDMENT_START:
        path = Path(__file__).resolve().parents[2] / "docs/ml/P4.2-amendment-1.md"
        check(prior.digest(path.read_bytes().replace(b"\r\n", b"\n")) == c.AMENDMENT, "amendment changed")
        amendment = dict(amendment_sha256=c.AMENDMENT)
    return schema(version=version, cycle=n, sha=sha, started_ns=started_ns, **amendment,
                  protocol_sha256=c.PROTOCOL, previous_sha256=ledger.pin(history[-1] if history else header),
                  environment=environment, timing={k: list(v) for k, v in c.TIMING.items()},
                  teacher=teacher, incumbent=teacher["spec"], gen_workers=10, panel_workers=p41_screen.WORKERS,
                  blocks=blocks(n, sum(r["confirmation"] is not None for r in history)),
                  replay_cycles=[n-1, n] if history else [n])


def verify_fit(root, plan):
    fit = load_json((root / "fit.json").read_bytes())
    data = fit["dataset"]
    check(fit["version"] == c.FIT_VERSION and fit["models"] == load_models(root / "manifest.json")[2]
          and data["teacher"] == ScaleActor(plan["teacher"]).describe() and supported(fit)
          and data["train"]["games"] == TRAIN_GAMES * len(plan["replay_cycles"])
          and data["val"]["games"] == data["eval"]["games"] == OFFLINE_GAMES, "unsupported or mismatched fit")
    for n, card in zip(plan["replay_cycles"], data["corpora"], strict=True):
        source = directory(c.ROOT, n)
        name = corpus_name(plan, n)
        corpus = games.read_corpus(name)
        check(card["blocks"] == games.config(name)["blocks"] and card["workers"] == plan["gen_workers"]
              and card["manifest_sha256"] == digest(source / "corpus.json")
              and card["revision"] == corpus["revision"] == load_json((source / "plan.json").read_bytes())["sha"],
              "changed replay corpus")
    return fit


def train(root, plan, through):
    """Use the phase 3 chunk encoder and learner with a P4.2-only replay window."""
    if not (root / "fit.json").exists():
        name = corpus_name(plan, plan["cycle"])
        if (root / "corpus.json").exists():
            check(games.read_corpus(name, complete=False)["revision"] == plan["sha"], "changed generator")
        else:
            check(entries(root) == {"plan.json"}, "missing corpus journal")
        games.collect(name, plan["gen_workers"])
        check(games.read_corpus(name)["revision"] == plan["sha"], "unexpected generation revision")
        if through == "generate":
            return
        check(_engine_git_info() == (plan["sha"], False), "checkout changed during generation")
        previous = [dict(fit=load_json((directory(c.ROOT, n) / "fit.json").read_bytes()))
                    for n in plan["replay_cycles"][:-1]]
        publish(root / "fit.json", fit_cycle(root, plan, previous))


def run(n, through=None):
    sha, dirty = _engine_git_info()
    check(sha and dirty is False, "clean checkout required")
    with ledger.opened() as (book, header, (planned, completed, first)):
        check(n in c.CYCLES and n in (c.CYCLES.start + planned - 1, c.CYCLES.start + completed),
              "finish or verify the current cycle first")
        history = []
        for cycle in range(c.CYCLES.start, n+1):
            root = directory(c.ROOT, cycle)
            name = f"{cycle}.json"
            path = book / "plans" / name
            result = book / "results" / name
            sealed = result.is_file()
            if path.exists():
                saved = checked(path, *c.plan_schema(cycle))
                plan = make_plan(cycle, history, header, saved["sha"] if sealed else sha, saved["started_ns"])
                exact(path, plan)
                exact(root / "plan.json", plan)
            else:
                plan = make_plan(cycle, history, header, sha, time.time_ns())
                check(first == plan["blocks"]["confirmation"][0] and not root.exists(), "unreconciled ledger")
                publish(path, plan)
                root.mkdir()
                publish(root / "plan.json", plan)
            resolve(plan["incumbent"], {plan["incumbent"]: plan["teacher"]["manifest_sha256"]})
            if not sealed:
                expected = plan["blocks"]["confirmation"][0]
                check(first in (expected, expected + PAIRS), "unexpected confirmation allocation")
                if first > expected:
                    claim = load_json((book / "claims" / f"{expected}.json").read_bytes())
                    check(claim["cycle"] == cycle and (root / "qualifier/receipt.json").is_file(),
                          "orphaned confirmation claim")
                check(not (root / "summary.json").exists(), "missing result receipt")
                if not (root / "fit.json").exists():
                    check(not (root / "qualifier").exists() and not (root / "deployment").exists(),
                          "missing fit after dispatch")
                train(root, plan, through)
                if through == "generate":
                    return dict(stage=through, corpus_sha256=digest(root / "corpus.json"))
            verify_fit(root, plan)
            candidate = model(root, digest(root / "manifest.json"))
            fit_sha = digest(root / "fit.json")
            if not sealed and through == "fit":
                return dict(stage=through, candidate=candidate, fit_sha256=fit_sha)
            streak = history[-1]["consecutive_retains"] if history else 0
            report = evaluate(book, root, plan, fit_sha, candidate, streak, verify=sealed,
                              through=None if sealed else through)
            if "decision" not in report:
                return dict(stage=through, paired=report["paired"], safety=report["safety"])
            if sealed:
                exact(result, report)
                exact(root / "summary.json", report)
            else:
                check(_engine_git_info() == (sha, False), "checkout changed during cycle")
                publish(root / "summary.json", report)
                publish(result, report)
            history.append(report)
        check(ledger.inventory(book)[2] == c.FIRST + PAIRS * sum(r["confirmation"] is not None for r in history),
              "extra claim after final panel")
        return history[-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("initialize").add_argument("--confirmation-sha256", required=True)
    command = modes.add_parser("run")
    command.add_argument("--cycle", choices=c.CYCLES, type=int, required=True)
    command.add_argument("--through", choices=("generate", "fit", "qualifier", "confirmation"))
    args = parser.parse_args()
    p41_screen.cpu()
    protocol = Path(__file__).resolve().parents[2] / "docs/ml/P4.2-protocol.md"
    check(prior.digest(protocol.read_bytes().replace(b"\r\n", b"\n")) == c.PROTOCOL, "protocol changed")
    if args.mode == "initialize":
        sha, dirty = _engine_git_info()
        check(sha and dirty is False, "initialize from clean checkout")
        ledger.initialize(args.confirmation_sha256)
    else:
        print(run(args.cycle, args.through), flush=True)


if __name__ == "__main__":
    main()
