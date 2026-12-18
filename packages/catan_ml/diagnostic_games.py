"""Collect or resume T4.9 phase 2 diagnostic blocks, never an arena."""

import argparse
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

from catan_engine.replay import _engine_git_info

from . import p42_contract as p42
from .diagnostic_contract import CORPUS_VERSION, Corpus
from .leaf import digest
from .scale import checked
from .scale_contract import PHASE3_PLAN_VERSION, TIMED_PLAN_VERSION, ChampionPlan, PhaseTeacher, Teacher, TimedPlan
from .scale_data import _generate, seeds
from .self_play import atomic, encode

ROOT = Path("data/training/t49/phase2")
BLOCKS = {
    "scale": {"val": [1120000, 240], "eval": [1130000, 240], "train": [1100000, 6000]},
    "extra": {"train": [1106000, 6000]},
    "prior": {"eval": [1200000, 96]},
    "teacher24": {"eval": [1300000, 48]},
    "teacher96": {"eval": [1300000, 48]},
    **{f"cycle{n}": {"train": [base, 2004], "val": [base + 20000, 240], "eval": [base + 30000, 240]}
       for n, base in enumerate((1500000, 1600000, 1700000), 4)},
}


CHAMPION = "tempered-blend:ckpt=data/training/t49/phase2/cycle6/manifest.json"
CHAMPION_PIN = "f8061e975af2f71a7835be9be7122550a4770ebf6d43f85f1e7fc91af6647928"
TEACHERS = {"32x6": (32, 6), "128x6": (128, 6), "128x9": (128, 9)}


def folder(name):
    if name.startswith("p42-cycle"):
        return p42.ROOT / name.removeprefix("p42-")
    if name.startswith("phase3-"):
        return ROOT.parent / "phase3" / name.removeprefix("phase3-")
    return ROOT / name


def config(name):
    if name.startswith("p42-cycle"):
        cycle = int(name.removeprefix("p42-cycle"))
        p = checked(folder(name) / "plan.json", *p42.plan_schema(cycle))
        if (p["cycle"] not in p42.CYCLES or name != f"p42-cycle{p['cycle']}"
                or p["protocol_sha256"] != p42.PROTOCOL
                or (cycle >= p42.AMENDMENT_START and p["amendment_sha256"] != p42.AMENDMENT)
                or not p["teacher"]["spec"].endswith(f",hidden={p42.HIDDEN}")):
            raise ValueError("misplaced or incompatible P4.2 teacher plan")
        return dict(cycle=name, teacher=p["teacher"],
                    blocks={k: p["blocks"][k] for k in ("train", "val", "eval")})
    if name.startswith("phase3-teacher-"):
        key = name.removeprefix("phase3-teacher-")
        full, width = TEACHERS[key]
        start = 2050000 + 100 * list(TEACHERS).index(key)
        teacher = PhaseTeacher(spec=CHAMPION, manifest_sha256=CHAMPION_PIN, full=full, cheap=1,
                               depth=6, breadth=width, cheap_depth=1, cheap_breadth=4)
        return dict(cycle=name, blocks={"eval": [start, 48]}, teacher=teacher)
    if name.startswith("phase3-cycle"):
        n = int(name.removeprefix("phase3-cycle"))
        if n == 9:
            raise ValueError("cycle 9 is evaluation only")
        schema = (TimedPlan, TIMED_PLAN_VERSION) if n >= 10 else (ChampionPlan, PHASE3_PLAN_VERSION)
        p = checked(folder(name) / "plan.json", *schema)
        if name != f"phase3-cycle{p['cycle']}":
            raise ValueError("misplaced champion plan")
        blocks = {k: p["blocks"][k] for k in ("train", "val", "eval")}
        return dict(cycle=name, blocks=blocks, teacher=p["teacher"])
    teacher = Teacher(spec="heuristic", manifest_sha256=None, full=96 if name == "teacher96" else 24,
                      cheap=1, depth=1, breadth=4)
    if name.startswith("cycle"):
        teacher = PhaseTeacher(spec="heuristic", manifest_sha256=None, full=24, cheap=1, depth=6, breadth=6,
                               cheap_depth=1, cheap_breadth=4)
    return dict(cycle=f"p2-{name}", blocks=BLOCKS[name], teacher=teacher)


def read_corpus(name, *, complete=True):
    root = folder(name)
    doc = checked(root / "corpus.json", Corpus, CORPUS_VERSION)
    plan = config(name)
    expected = [str(seed) for split in plan["blocks"] for seed in seeds(plan, split)]
    if (doc["name"] != name or doc["teacher"] != plan["teacher"] or doc["blocks"] != plan["blocks"]
            or set(doc["games"]) != set(expected[:len(doc["games"])])
            or (complete and len(doc["games"]) != len(expected))):
        raise ValueError("mismatched or incomplete diagnostic corpus")
    return doc


def collect(name, workers):
    if not 1 <= workers <= 10:
        raise ValueError("use 1-10 generation workers")
    root, plan = folder(name), config(name)
    path = root / "corpus.json"
    if name == "extra" and read_corpus("scale")["seconds"] >= 7200:
        raise ValueError("optional point exceeds preregistered time allowance")
    sha, dirty = _engine_git_info()
    if not sha or dirty is not False:
        raise ValueError("start from a clean committed checkout")
    if path.exists():
        doc = read_corpus(name, complete=False)
        if workers != doc["workers"]:
            raise ValueError("changed generation workers")
        for seed, pin in doc["games"].items():
            if digest(root / "games" / f"{seed}.json.gz") != pin:
                raise ValueError("saved game changed")
        if len(doc["games"]) == sum(count for _, count in doc["blocks"].values()):
            return doc
        # Later diagnostic commits may add analysis, never mix generator revisions.
        if doc["revision"] != sha:
            subprocess.run(["git", "diff", "--exit-code", "--quiet", doc["revision"], sha, "--",
                            "packages/catan_bots", "packages/catan_engine", "packages/catan_eval",
                            *(f"packages/catan_ml/{f}.py" for f in (
                                "scale_data", "self_play", "recording", "_validation", "p42_contract"))],
                           check=True)
    else:
        doc = Corpus(version=CORPUS_VERSION, name=name, revision=sha, workers=workers, teacher=plan["teacher"],
                     blocks=plan["blocks"], seconds=0., games={})
        atomic(path, encode(doc))
    jobs = [(root, plan, split, seed) for split in plan["blocks"] for seed in seeds(plan, split)
            if str(seed) not in doc["games"]]
    if not jobs:
        return doc
    before, start = doc["seconds"], perf_counter()
    with ProcessPoolExecutor(workers) as pool:
        for i, seed in enumerate(pool.map(_generate, jobs), 1):
            doc["games"][str(seed)] = digest(root / "games" / f"{seed}.json.gz")
            if i % 32 == 0 or i == len(jobs):
                doc["seconds"] = before + perf_counter() - start
                atomic(path, encode(doc))
                if i % 160 == 0 or i == len(jobs):
                    print(name, len(doc["games"]), seed, round(doc["seconds"], 1), flush=True)
    return doc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+", choices=BLOCKS)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"
    for name in args.names:
        collect(name, args.workers)
