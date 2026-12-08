import dataclasses
import json
import math
import shutil

import pytest

torch = pytest.importorskip("torch")

import numpy as np

from catan_engine.chance import derive_seed
from catan_engine.state import GameConfig
from catan_eval.runner import play_game
from catan_ml import policy_baseline
from catan_ml.dataset import TrainingDataset, shard_set_digest
from catan_ml.policy_baseline import _matching_generation, main, read_policy_splits, run_policy_baseline
from catan_ml.policy_games import FairGreedyTeacher, generate_policy_games
from catan_ml.policy_metrics import fit_type_prior, listed_row, type_prior_rows, uniform_rows
from catan_ml.policy_model import load_policy_model
from catan_ml.policy_report import render_report
from catan_ml.recording import TrainingRecorder


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    shards = TrainingDataset(tmp_path_factory.mktemp("policy") / "shards")
    generate_policy_games(
        shards, train_games=2, validation_games=1, eval_games=2, max_turns=16, train_stride=3, eval_stride=3,
    )
    return shards


def test_row_metrics_match_a_hand_computed_example():
    log_p = np.log([0.4, 0.4, 0.2])
    target = np.array([0.75, 0.0, 0.25])
    # Two actions tie for the model's top and one of them is the target's.
    # The first two share a label.
    top1, cross_entropy, label_top1, label_ce = listed_row(log_p, target, np.array([7, 7, 9]))
    assert top1 == 0.5
    assert cross_entropy == pytest.approx(-(0.75 * math.log(0.4) + 0.25 * math.log(0.2)))
    assert label_top1 == 1.0
    assert label_ce == pytest.approx(-(0.75 * math.log(0.8) + 0.25 * math.log(0.2)))


def test_baselines_on_recorded_rows(dataset):
    samples, stats, _ = read_policy_splits(dataset)
    rows = uniform_rows(samples["eval"])
    for row, sample in zip(rows, samples["eval"], strict=True):
        assert row[0] == pytest.approx(1 / sample.size)
        assert row[1] == pytest.approx(math.log(sample.size))
    prior = fit_type_prior(samples["train"])
    assert all(0 < rate < 1 for rate in prior.values())
    assert np.isfinite(type_prior_rows(prior, samples["eval"])).all()
    assert stats["eval"]["first_seed"] == 20_064
    assert stats["train"]["teacher_observation"] == {"fair": stats["train"]["rows"]}


def test_symmetry_expands_only_the_training_split(dataset):
    plain = read_policy_splits(dataset)[0]
    augmented = read_policy_splits(dataset, symmetry=True)[0]
    assert len(augmented["train"]) == 12 * len(plain["train"])
    assert len(augmented["val"]) == len(plain["val"])
    assert len(augmented["eval"]) == len(plain["eval"])


def test_training_games_on_arena_seeds_are_refused(tmp_path):
    shards = TrainingDataset(tmp_path)
    recorder = TrainingRecorder(game_id="stale", seed=10_000, board_suite="policy-pilot")
    teacher = (FairGreedyTeacher(), FairGreedyTeacher())
    result = play_game(
        teacher, seed=10_000, config=GameConfig(target_vp=3), max_actions=12, on_action=recorder.on_action,
    )
    shards.append_game(recorder.game, recorder.finish(result), winner=result.winner, truncated=result.truncated)
    with pytest.raises(ValueError, match="arena seed suite"):
        read_policy_splits(shards)


def _record(shards, seed, suite, *, keep, **game):
    recorder = TrainingRecorder(game_id=f"{suite}/{seed}", seed=seed, board_suite=suite)
    teacher = (FairGreedyTeacher(), FairGreedyTeacher())
    result = play_game(teacher, seed=seed, on_action=recorder.on_action, **game)
    kept = [row for row in recorder.finish(result) if keep(row)]
    shards.append_game(recorder.game, kept, winner=result.winner, truncated=result.truncated)
    return kept


def test_a_discard_only_holdout_reports_an_empty_subset_and_finishes(tmp_path):
    shards = TrainingDataset(tmp_path / "shards")
    for seed, suite in ((40_000, "policy-pilot"), (41_000, "policy-val")):
        _record(shards, seed, suite, keep=lambda row: len(row["legal_mask"]) > 1, max_actions=40)
    held_out = _record(
        shards, 20_064, "heldout",
        keep=lambda row: row["observation"]["phase"] == "DISCARD" and len(row["legal_mask"]) > 1,
    )
    assert held_out

    summary = run_policy_baseline(shards, output_dir=tmp_path, seeds=(0,), hidden_sizes=(8,), epochs=1)
    assert summary["unshared_label_eval"] == {"positions": 0}
    assert summary["metrics"]["eval"]["scorer"]["positions"] == len(held_out)
    assert "This subset is empty here" in render_report(summary)


def _relabel(source, root, change):
    """Copy a dataset, rewriting rows. The generation file comes along unchanged."""
    records = source.read().records
    target = TrainingDataset(root)
    for shard in source.manifest()["games"]:
        rows = sorted((row for row in records if row["game"] == shard["game"]), key=lambda row: row["ply"])
        changed = [change(row) for row in rows]
        target.append_game(
            changed[0]["game"] if changed else shard["game"], changed,
            winner=shard["winner"], truncated=shard["truncated"],
        )
    (target.root / "generation.json").write_bytes((source.root / "generation.json").read_bytes())
    return target


def _as_search(row):
    first, second = row["legal_mask"][:2]
    provenance = dict(
        row["provenance"], teacher_type="search_visits", agent_spec="search:other", agent_digest="f" * 64,
    )
    return dict(row, visit_counts={first: 3, second: 1}, teacher_action_id=None, provenance=provenance)


def _report(shards, tmp_path):
    summary = run_policy_baseline(shards, output_dir=tmp_path, seeds=(0,), hidden_sizes=(8,), epochs=1)
    return summary, render_report(summary)


def test_the_report_describes_the_pilot_teacher_only_for_its_rows(dataset, tmp_path):
    summary, report = _report(dataset, tmp_path)
    assert "one-hot imitation of `ml:fair-greedy`" in report
    assert summary["generation"] is not None
    assert "20498–20499 were also used by a smoke run" in report
    assert "from seed 20128 onward" in report


def _shift_heldout(row):
    """The same rows and teacher, filed under held-out seeds 64 later."""
    game = row["game"]
    if game["board_suite"] != "heldout":
        return row
    seed = game["seeds"]["runner_seed"] + 64
    moved = {
        **game, "game_id": f"moved-{seed}",
        "seeds": {"runner_seed": seed, "board_seed": derive_seed(seed, "board")},
    }
    return dict(row, game=moved)


def _matched(shards):
    return _matching_generation(shards.root, read_policy_splits(shards)[2])


def test_a_generation_file_matches_only_the_shards_it_was_written_for(dataset, tmp_path):
    original = _matched(dataset)
    assert original["splits"]["eval"]["first_seed"] == 20_064
    # Publishing the same games again changes only their write times.
    assert _matched(_relabel(dataset, tmp_path / "copy", dict)) == original

    shifted = _relabel(dataset, tmp_path / "shifted", _shift_heldout)
    _, stats, _ = read_policy_splits(shifted)
    assert stats["eval"]["first_seed"] == 20_128
    assert stats["eval"]["rows"] == original["splits"]["eval"]["recorded"]
    assert _matched(shifted) is None

    partial = _relabel(dataset, tmp_path / "partial", dict)
    removed = next(path for path in sorted(partial.root.glob("game-*.jsonl")) if path.stat().st_size)
    removed.unlink()
    assert _matching_generation(partial.root, original["shards_digest"]) == original
    assert _matching_generation(partial.root, shard_set_digest(partial.read().shard_digests)) is None

    unbound = _relabel(dataset, tmp_path / "unbound", dict)
    sidecar = unbound.root / "generation.json"
    legacy = {key: value for key, value in original.items() if key not in ("version", "shards_digest")}
    sidecar.write_text(json.dumps(legacy), encoding="utf-8")
    assert _matched(unbound) is None


def test_generating_the_same_games_again_gives_the_same_digest(dataset, tmp_path):
    again = TrainingDataset(tmp_path / "again")
    summary = generate_policy_games(
        again, train_games=2, validation_games=1, eval_games=2, max_turns=16, train_stride=3, eval_stride=3,
    )
    assert summary["shards_digest"] == _matched(dataset)["shards_digest"]
    assert summary["shards_digest"] == shard_set_digest(again.read().shard_digests)


def test_a_directory_swapped_after_loading_does_not_lend_its_generation_file(dataset, tmp_path, monkeypatch):
    other = TrainingDataset(tmp_path / "other")
    generate_policy_games(
        other, train_games=2, validation_games=1, eval_games=2, train_start=40_100,
        max_turns=16, train_stride=3, eval_stride=3,
    )
    root = tmp_path / "live"
    shutil.copytree(dataset.root, root)
    load = policy_baseline.read_policy_splits

    def load_then_swap(shards, **kwargs):
        loaded = load(shards, **kwargs)
        shutil.rmtree(root)
        shutil.copytree(other.root, root)
        return loaded

    monkeypatch.setattr(policy_baseline, "read_policy_splits", load_then_swap)
    summary = run_policy_baseline(
        TrainingDataset(root), output_dir=tmp_path, seeds=(0,), hidden_sizes=(8,), epochs=1,
    )
    # The samples are the original games, and the file now in the directory is valid for the others.
    assert summary["splits"]["train"]["first_seed"] == 40_000
    assert _matching_generation(root, load(TrainingDataset(root))[2])["splits"]["train"]["first_seed"] == 40_100
    assert summary["generation"] is None


def test_a_shard_rewritten_between_split_reads_is_refused(dataset, monkeypatch):
    # Each split is its own read. A shard name read by an earlier split that comes back with
    # other bytes (for example rewritten with a different seed) must not be mixed in.
    read = TrainingDataset.read
    first: dict[str, str] = {}

    def read_then_rewrite(self, **kwargs):
        loaded = read(self, **kwargs)
        if not first:
            first.update(loaded.shard_digests)
            return loaded
        name = next(iter(first))
        return dataclasses.replace(loaded, shard_digests={**loaded.shard_digests, name: "0" * 64})

    monkeypatch.setattr(TrainingDataset, "read", read_then_rewrite)
    with pytest.raises(ValueError, match="changed while the splits were being read"):
        read_policy_splits(dataset)


def test_the_report_takes_search_targets_from_provenance(dataset, tmp_path):
    summary, report = _report(_relabel(dataset, tmp_path / "search", _as_search), tmp_path)
    assert [source["agent_spec"] for source in summary["splits"]["eval"]["provenance"]] == ["search:other"]
    # The stale generation file describes other rows, so it is not used.
    assert summary["generation"] is None
    assert "agreement metrics against search visit counts" in report
    assert "root visit counts normalized over the legal set" in report
    assert "`search:other`" in report and "`ffffffffffff`" in report
    for claim in ("fair-greedy", "fair greedy", "imitation", "one-hot", "MCTSBot"):
        assert claim not in report, claim


@pytest.mark.parametrize(
    ("change", "differing_splits"),
    [
        (lambda row: _as_search(row) if row["ply"] % 2 else row, False),
        (lambda row: _as_search(row) if row["game"]["board_suite"] == "policy-pilot" else row, True),
    ],
    ids=["within-splits", "between-splits"],
)
def test_the_report_lists_mixed_provenance(dataset, tmp_path, change, differing_splits):
    summary, report = _report(_relabel(dataset, tmp_path / "mixed", change), tmp_path)
    specs = {source["agent_spec"] for split in summary["splits"].values() for source in split["provenance"]}
    assert specs == {"search:other", "ml:fair-greedy"}
    for split in summary["splits"].values():
        assert sum(source["samples"] for source in split["provenance"]) == split["samples"]
    assert "mix of visit counts and imitated actions" in report
    assert "more than one source" in report
    assert "`search:other`" in report and "`ml:fair-greedy`" in report
    assert "one-hot imitation of" not in report
    if differing_splits:
        assert "don't have the same sources" in report


def test_command_writes_summary_report_and_loadable_checkpoints(dataset, tmp_path):
    summary_path, report_path = tmp_path / "t44.summary.json", tmp_path / "t44.md"
    main([
        "--dataset", str(dataset.root), "--output-dir", str(tmp_path), "--summary", str(summary_path),
        "--report", str(report_path), "--seeds", "0", "1", "--hidden-sizes", "8", "--epochs", "1",
    ])
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    for split in ("train", "val", "eval"):
        assert set(summary["metrics"][split]) == {"scorer", "flat", "uniform", "type_prior"}
    assert summary["metrics"]["eval"]["scorer"]["games"] == 2
    assert [run["seed"] for run in summary["seed_runs"]["flat"]] == [0, 1]
    assert len(summary["flat_sensitivity"]) == 7
    for kind in ("scorer", "flat"):
        _, metadata = load_policy_model(tmp_path / f"t44-policy-{kind}.json", kind)
        assert metadata["weights_digest"] == summary["models"][kind]["weights_digest"]
        assert metadata["training"]["serving_ready"] is False
    report = report_path.read_text(encoding="utf-8")
    assert report == render_report(summary, summary_name=summary_path.name)
    assert "Legal-action scorer" in report and "--epochs 1" in report
