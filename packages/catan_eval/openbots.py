"""An offline ladder: play our agents against open-source bots under the VINCO site's exact rules (P6.1).

The opponents (Clairo and Qatan, GPL-3.0) run in their own interpreter behind
`tools/eval/openbots_host.py`. The host speaks the site's view format, so the
client verified against VINCO (`catan_eval.vinco`) plays these games unchanged.
Nothing here imports the external packages.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

from catan_eval import vinco

HOST = Path(__file__).resolve().parents[2] / "tools" / "eval" / "openbots_host.py"
LADDER_VERSION = 1


class LocalSite:
    """The part of `vinco.Client` that `vinco.play` uses, backed by a local host process."""

    def __init__(self, bot: str, *, device="cpu"):
        python, path = os.environ.get("OPENBOTS_PYTHON"), os.environ.get("OPENBOTS_PATH")
        if not python or not path:
            raise ValueError("set OPENBOTS_PYTHON and OPENBOTS_PATH to the isolated external environment")
        env = dict(os.environ, PYTHONPATH=path, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        self.process = subprocess.Popen(
            [python, "-u", str(HOST), "--bot", bot, "--device", device], stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, text=True, encoding="utf-8", env=env,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self.seed, self.human, self.current = 0, 0, None
        if self._read().get("ready") != bot:
            raise vinco.BridgeError("host did not start")

    def _read(self):
        line = self.process.stdout.readline()
        if not line:
            raise vinco.BridgeError("host exited")
        reply = json.loads(line)
        if "error" in reply:
            raise vinco.BridgeError(f"host: {reply['error']}")
        return reply

    def _call(self, **request):
        self.process.stdin.write(json.dumps(request) + "\n")
        self.process.stdin.flush()
        self.current = self._read()
        return self.current

    def seat(self, seed: int, human: int):
        self.seed, self.human = seed, human

    def session(self):
        return {}

    def create(self):
        return self._call(op="create", seed=self.seed, human=self.human)

    def get(self, game_id):
        return self.current

    def act(self, game_id, revision, kind, args):
        return self._call(op="act", kind=kind, args=args)

    def close(self):
        self.process.kill()
        self.process.wait()


def main(argv=None):
    from catan_eval.agents import create_agent

    parser = argparse.ArgumentParser(description="Seat-swapped pairs against a local open-source bot.")
    parser.add_argument("--agent", required=True)
    parser.add_argument("--bot", required=True, help="qatan:v53 or clairo:v53 (full strength), qatan:bare, clairo:bare, clairo:light, ...")
    parser.add_argument("--pairs", type=int, required=True)
    parser.add_argument("--seed-start", type=int, required=True)
    parser.add_argument("--deadline-s", type=float, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=False)
    site = LocalSite(args.bot, device=args.device)
    agent = create_agent(args.agent, allow_local_checkpoints=True)
    rows = []
    try:
        with (args.out / "results.jsonl").open("w", encoding="utf-8") as out:
            for seed in range(args.seed_start, args.seed_start + args.pairs):
                for human in (0, 1):
                    site.seat(seed, human)
                    row = vinco.play(site, agent, deadline_s=args.deadline_s, seed=seed,
                                     record=args.out / f"{seed}-s{human}.jsonl")
                    row.update(seed=seed, ladder_version=LADDER_VERSION, bot=args.bot)
                    out.write(json.dumps(row) + "\n")
                    out.flush()
                    rows.append(row)
                    vp = [p["vp"] for p in row["players"]]
                    print(f"{seed} seat {human}: {'WIN' if row['winner'] == human else 'loss'} "
                          f"{vp[human]}-{vp[1 - human]} {row['stats']}", flush=True)
    finally:
        site.close()
        getattr(agent, "close", lambda: None)()
    wins = sum(r["winner"] == r["human"] for r in rows)
    print(f"{args.agent} vs {args.bot}: {wins}/{len(rows)}")


if __name__ == "__main__":
    main()
