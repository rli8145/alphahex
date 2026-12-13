"""Smoke test for the T2.9b GC benchmark script (packages/catan_bots/search/gc_benchmark.py)."""

from __future__ import annotations

import json

from catan_bots.search import gc_benchmark
from catan_engine.replay import encode_replay
from catan_eval.runner import play_game


def test_benchmark_runs_on_arena_replays_and_finds_no_cycles(tmp_path) -> None:
    result = play_game(["greedy", "greedy"], seed=11, max_turns=6, record_replay=True)
    replays = tmp_path / "replays"
    replays.mkdir()
    (replays / "11-a0.json").write_text(json.dumps(encode_replay(result.replay)))
    out = tmp_path / "bench.jsonl"
    rows = gc_benchmark.run(out, deadline_s=0.05, count=3, replay_dir=replays, cycle_sample=2)
    summary = gc_benchmark.summarize(rows)
    assert summary["positions"] == 3 and summary["cycle_sample"] == 2
    assert summary["cyclic_left_max"] == 0
    assert [json.loads(line) for line in out.read_text().splitlines()] == rows
    assert gc_benchmark.main(["compare", str(out)]) == 0
