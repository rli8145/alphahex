"""Audit the published stall without installed checkpoints, replays or Torch."""

import hashlib
import json
import random
from pathlib import Path
from statistics import mean

from catan_eval.arena import _percentile
from catan_ml.cycle_arena import healthy, performance_reasons, select
from catan_ml.scale_contract import LINEAGE_VERSION, PLAN_VERSION, REPORT_VERSION, ScaleReport
from catan_ml.self_play import encode


def test_published_stall():
    docs = Path(__file__).resolve().parents[2] / "docs/ml"
    sources = []
    for n in (2, 3):
        r = json.loads((docs / f"T4.9-cycle{n}.summary.json").read_bytes())
        assert r.keys() == ScaleReport.__required_keys__ and r["version"] == REPORT_VERSION
        p = r["plan"]
        assert p["version"] == PLAN_VERSION and p["cycle"] == n and p["incumbent"] == "mcts"
        assert p["gen_workers"] == (8 if n == 2 else 12) and p["panel_workers"] == 6
        train = r["fit"]["dataset"]["train"]
        sources.append(train["sources"][-1])
        assert train["sources"] == sources and train["games"] == 192 * (n - 1)
        models = r["fit"]["models"]
        assert hashlib.sha256(encode(models["manifest"])).hexdigest() == r["manifest_sha256"]
        assert select(r["screens"]) == "cycle-prior"
        assert r["qualifier"]["specs"] == [r["candidate"], "mcts"]
        assert r["qualifier"]["deadline_s"] == 1.5
        assert performance_reasons(r["qualifier"], protocol=r["qualifier"]["protocol"], qualify=True) == r["reasons"] != []
        assert r["decision"] == "retain" and r["consecutive_retains"] == n - 1
        assert r["lineage"] == {"version": LINEAGE_VERSION, "promotions": []}
        assert r["confirmation"] is r["final"] is None and r["accepted"] is False
        assert [m["specs"] for m in r["tracking"]] == [
            [a, b] for a in (r["candidate"], "mcts") for b in ("legacy", "greedy", "lookahead1", "mcts")
        ]
        for stage, matches in (("screen", r["screens"]), ("qualifier", [r["qualifier"]]), ("tracking", r["tracking"])):
            start, count = p["blocks"][stage]
            for m in matches:
                assert m["sha"] == p["sha"] and m["suite"] == "dev2" and healthy(m)
                assert m["seeds"] == list(range(start, start + count))
                assert m["finished_games"] == m["verified"] == 2 * count
                if stage != "qualifier":
                    assert m["deadline_s"] is None
                if m["agents"][0]["name"].startswith("cycle-"):
                    assert all(m["agents"][0]["config"][k] == v for k, v in models.items())
                scores = m["pair_scores"]
                assert len(scores) == count and mean(scores) == m["paired"]["score"] == m["wins"] / m["games"]
                rng = random.Random(0)
                samples = sorted(mean(rng.choices(scores, k=count)) for _ in range(2000))
                assert m["paired"]["score_ci95"] == [_percentile(samples, q) for q in (.025, .975)]
