import pytest

torch = pytest.importorskip("torch")

from catan_bots.value_network import load_value_checkpoint
from catan_engine.state import GameConfig
from catan_eval.runner import play_game
from catan_ml.checkpoint import CHECKPOINT_FORMAT_VERSION, CheckpointError
from catan_ml.dataset import TrainingDataset
from catan_ml.observation_features import FEATURE_NAMES
from catan_ml.observation_value import fit_value_network, load_observation_value, save_observation_value, value_samples
from catan_ml.recording import TrainingRecorder
from catan_ml.value_baseline import read_value_splits, run_value_baseline
from catan_ml.value_games import PILOT_SUITE, VALUE_SUITE_SPLITS, generate_value_games


def _record_game(dataset, seed, suite, *, max_actions=None, pair_id=None):
    recorder = TrainingRecorder(game_id=f"{suite}/{seed}", seed=seed, board_suite=suite, pair_id=pair_id)
    result = play_game(
        ("greedy", "greedy"), seed=seed, config=GameConfig(target_vp=2),
        max_actions=max_actions, on_action=recorder.on_action,
    )
    rows = recorder.finish(result)
    dataset.append_game(recorder.game, rows, winner=result.winner, truncated=result.truncated)
    return rows, result


@pytest.fixture
def games(tmp_path):
    dataset = TrainingDataset(tmp_path / "shards")
    finished, result = _record_game(dataset, 14, PILOT_SUITE)
    capped, cap_result = _record_game(dataset, 15, PILOT_SUITE, max_actions=4)
    evaluation, _ = _record_game(dataset, 20_000, "heldout")
    assert result.winner in (0, 1)
    assert cap_result.truncated and cap_result.winner is None
    return dataset, finished, capped, evaluation, result


def test_caps_are_removed_before_training_and_optional_margins_use_the_chooser(games):
    dataset, finished, capped, evaluation, result = games
    train, holdout, stats = read_value_splits(dataset)
    assert stats["train"]["masked_positions"] == len(capped) == 4
    assert stats["train"]["capped_games"] == 1
    assert len(holdout.outcomes) == len(evaluation)
    assert set(train.game_ids).isdisjoint(holdout.game_ids)
    assert train.outcomes.tolist() == [int(row["seat"] == result.winner) for row in finished]
    assert train.margins is None
    assert not len(value_samples(capped).outcomes)

    game_id = finished[0]["game"]["game_id"]
    margin = result.final_score[0] - result.final_score[1]
    with_margins = value_samples(finished + capped, final_margins={game_id: margin})
    assert with_margins.margins.tolist() == [margin * (1 if row["seat"] == 0 else -1) / 2 for row in finished]
    with pytest.raises(ValueError, match="real final margin"):
        fit_value_network(train, margin_weight=0.1)
    model = fit_value_network(with_margins, seed=7, epochs=2, margin_weight=0.1)
    assert model(train.features).shape == train.outcomes.shape


def test_training_is_deterministic_and_observation_checkpoint_round_trips(games, tmp_path):
    _, finished, capped, _, _ = games
    samples = value_samples(finished)
    model = fit_value_network(samples, seed=42, epochs=3, batch_size=4)
    repeated = fit_value_network(value_samples(finished + capped), seed=42, epochs=3, batch_size=4)
    expected = model(samples.features)
    assert torch.equal(expected, repeated(samples.features))
    path = save_observation_value(tmp_path / "value.json", model)
    restored, metadata = load_observation_value(path)
    assert metadata["format_version"] == CHECKPOINT_FORMAT_VERSION == 2
    assert metadata["features"]["source"] == "observation"
    assert metadata["features"]["version"] == 2
    assert metadata["actions"] is None
    assert metadata["training"]["serving_ready"] is False
    assert torch.equal(expected, restored(samples.features))
    with pytest.raises(CheckpointError, match="feature schema mismatch"):
        load_value_checkpoint(path)


def test_compares_all_four_models_on_the_same_holdout(games, tmp_path):
    dataset, _, _, evaluation, _ = games
    summary = run_value_baseline(dataset, checkpoint=tmp_path / "value.json")
    names = {"observation_mlp", "visible_vp_logistic", "vp_production_logistic", "full_linear"}
    assert set(summary["metrics"]) == set(summary["train_metrics"]) == names
    columns = summary["logistic_features"]
    assert columns["visible_vp_logistic"] == ("visible_vp_delta",)
    assert set(columns["vp_production_logistic"]) == {
        "visible_vp_delta", *(name for name in FEATURE_NAMES if "_production_" in name),
    }
    assert len(columns["vp_production_logistic"]) == 11
    assert columns["full_linear"] == FEATURE_NAMES
    assert summary["constant_train_features"]["is_chooser"] == 1.0
    for model in summary["metrics"].values():
        assert model["games"] == 1
        assert model["positions"] == len(evaluation)
        assert sum(entry["count"] for entry in model["bins"]) == len(evaluation)
    for reference in ("visible_vp_logistic", "vp_production_logistic"):
        comparisons = summary["paired_differences"][reference]
        assert set(comparisons) == names - {reference}
        for model, result in comparisons.items():
            for loss in ("brier", "log_loss"):
                delta = summary["metrics"][model][loss] - summary["metrics"][reference][loss]
                assert result[loss]["difference"] == pytest.approx(delta)
                assert result[loss]["ci95"] == pytest.approx([delta, delta])


def test_repeated_runner_seeds_cannot_cross_splits(games):
    dataset, *_ = games
    _record_game(dataset, 14, "heldout")
    with pytest.raises(ValueError, match="runner_seed 14 appears in both train and eval"):
        read_value_splits(dataset)


@pytest.mark.parametrize(("seed", "suite"), [(10_005, "dev"), (25_005, "dev2")])
def test_existing_training_shards_cannot_use_arena_dev_seeds(games, seed, suite):
    dataset, *_ = games
    _record_game(dataset, seed, PILOT_SUITE)
    with pytest.raises(ValueError, match=f"train game runner_seed {seed} is in the arena {suite} seed suite"):
        read_value_splits(dataset)


def test_value_comparison_uses_the_dataset_grouped_split(games):
    dataset, *_ = games
    _record_game(dataset, 16, PILOT_SUITE, pair_id="linked-seeds")
    _record_game(dataset, 20_001, "heldout", pair_id="linked-seeds")

    train, heldout, stats = read_value_splits(dataset)

    eval_rows = dataset.read(split="eval", suite_splits=VALUE_SUITE_SPLITS).records
    assert set(heldout.game_ids) == {row["game"]["game_id"] for row in eval_rows}
    assert f"{PILOT_SUITE}/16" in heldout.game_ids
    assert f"{PILOT_SUITE}/16" not in train.game_ids
    assert stats["eval"]["games"] == 3


@pytest.mark.parametrize(("start_seed", "suite"), [(9_999, "dev"), (19_999, "heldout"), (24_999, "dev2")])
def test_generated_training_seeds_stay_outside_arena_suites(tmp_path, start_seed, suite):
    with pytest.raises(ValueError, match=f"overlap the arena {suite} seed suite"):
        generate_value_games(TrainingDataset(tmp_path), start_seed=start_seed, train_games=2, eval_games=1)
