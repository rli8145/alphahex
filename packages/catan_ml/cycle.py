"""Run or resume the preregistered T4.7 cycle from a clean checkout."""

import argparse
import json
import os
from pathlib import Path

from ._validation import load_json
from .cycle_arena import PROTOCOL, panel
from .cycle_contract import CYCLE_VERSION, CycleSummary
from .cycle_fit import fit, supported
from .leaf import load_models
from .self_play import atomic, encode, generate


def run(root, workers):
    if not 1 <= workers <= 8:
        raise ValueError("use 1 to 8 workers")
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"
    path = root / "fit.json"
    if path.exists():
        result = load_json(path.read_bytes())
        if result["version"] != CYCLE_VERSION or load_models(root / "manifest.json")[2] != result["models"]:
            raise ValueError("incompatible fit or changed checkpoints")
    else:
        generate(root, workers)
        result = fit(root, workers)
        atomic(path, encode(result))
    if not supported(result):
        matches, reasons = [], ["offline support gate failed"]
    else:
        matches, reasons = panel(root, workers, result["models"])
    summary = CycleSummary(**result, protocol=PROTOCOL, matches=matches, reasons=reasons,
                           decision="retain" if reasons else "promote")
    atomic(root / "summary.json", (json.dumps(summary, allow_nan=False, indent=2) + "\n").encode())
    print(summary["decision"], reasons, flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/training/t47-cycle1"))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    run(args.root, args.workers)
