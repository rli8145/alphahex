"""Generate the fixed T4.6 board sample with the fair T4.4 teacher."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .pilot_contract import PILOT_SEEDS
from .policy_games import _play_one

SPLITS = {f"pilot-v1-{split}": split for split in PILOT_SEEDS}
MAX_TURNS = 300
STRIDE = 3


def generate(root: Path, workers: int) -> None:
    if not 1 <= workers <= 8 or (root.exists() and any(root.iterdir())):
        raise ValueError("use 1–8 workers and an empty dataset directory")
    jobs = [
        (str(root), suite, seed, MAX_TURNS, STRIDE)
        for suite, split in SPLITS.items() for seed in PILOT_SEEDS[split]
    ]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, game in enumerate(pool.map(_play_one, jobs), 1):
            if i % 16 == 0:
                print(i, game, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    generate(args.root, args.workers)
