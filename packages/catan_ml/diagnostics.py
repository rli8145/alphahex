"""Run phase 2 offline diagnostics from complete, pinned game corpora."""

import argparse
import gzip
import json
import os

from catan_engine.replay import _engine_git_info

from ._validation import load_json
from .diagnostic_cache import prepare
from .diagnostic_contract import DIAGNOSTIC_VERSION, DiagnosticReport
from .diagnostic_fit import SETTINGS, fit_head, paired_changes, paths
from .diagnostic_games import ROOT, folder as corpus_folder, read_corpus
from .diagnostic_probes import probe
from .leaf import digest
from .self_play import atomic


def corpus_card(name):
    folder = corpus_folder(name)
    doc = read_corpus(name)
    finished = 0
    splits = {}
    for seed, pin in doc["games"].items():
        path = folder / "games" / f"{seed}.json.gz"
        if digest(path) != pin:
            raise ValueError("changed self-play game")
        if name in ("teacher24", "teacher96", "prior") or name.startswith("phase3-teacher-"):
            header = load_json(gzip.decompress(path.read_bytes()))["header"]
            finished += int(not header["truncated"])
    if name in ("scale", "extra") or name.startswith(("cycle", "phase3-cycle", "p42-cycle")):
        from .diagnostic_cache import jobs, unpack

        for split in doc["blocks"]:
            counts = dict.fromkeys(("games", "capped", "values", "policies"), 0)
            for path, source, *_ in jobs(name, split, doc):
                meta = unpack(path, source)[0]
                finished += meta["games"] - meta["capped"]
                for key in counts:
                    counts[key] += meta[key]
                if split == "train" and counts["games"] in (384, 1500, 6000):
                    splits[f"train_{counts['games']}"] = counts.copy()
            splits[split] = counts
    return dict(revision=doc["revision"], workers=doc["workers"], seconds=doc["seconds"],
                manifest_sha256=digest(folder / "corpus.json"), blocks=doc["blocks"], splits=splits,
                games=len(doc["games"]), finished=finished, seconds_per_finish=doc["seconds"] / finished)


def run(stage):
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"
    sha, dirty = _engine_git_info()
    if dirty is not False or not sha:
        raise ValueError("run from a clean committed checkout")
    sizes = [384, 1500, 6000]
    names = ["scale"]
    if read_corpus("scale")["seconds"] < 7200:
        names.append("extra")
        sizes.append(12000)
    if stage in ("prepare", "all"):
        prepare(names)
    if stage == "prepare":
        return
    fits = [fit_head(n, head) for n in sizes for head in ("value", "policy")]
    fits.extend(fit_head(sizes[-1], head) for head in SETTINGS if head not in ("value", "policy"))
    if stage == "fit":
        return
    deltas = paired_changes(sizes)
    final = deltas[f"{sizes[-1]}-{sizes[-2]}"]
    gain = [k for k in ("brier", "cross_entropy") if final[k]["ci95"][1] < 0]
    probes = dict(prior=probe("prior", paths(sizes[-1], "policy")[0]), teacher=probe("teacher24"))
    cards = {name: corpus_card(name) for name in names + ["prior", "teacher24", "teacher96"]}
    doc = DiagnosticReport(version=DIAGNOSTIC_VERSION, revision=sha, corpora=cards, fits=fits,
                           differences=deltas, probes=probes, continuing_gain=gain)
    atomic(ROOT / "diagnostics.json", (json.dumps(doc, indent=2, allow_nan=False) + "\n").encode())
    print("continuing gain", gain, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["all", "prepare", "fit", "report"], default="all")
    run(parser.parse_args().stage)
