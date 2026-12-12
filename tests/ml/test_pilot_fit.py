import pytest

torch = pytest.importorskip("torch")

from catan_ml import pilot_fit
from catan_ml.dataset import TrainingDataset
from catan_ml.observation_features import FEATURE_NAMES
from catan_ml.observation_value import ValueSamples, value_samples
from catan_ml.policy_games import FairGreedyTeacher, _play_one
from catan_ml.policy_samples import policy_samples


def test_capped_pilot_rows_keep_imitation_only(tmp_path, monkeypatch):
    monkeypatch.setattr(pilot_fit, "PILOT_SEEDS", {"train": range(50000, 50001)})
    _play_one((str(tmp_path), "pilot-v1-train", 50000, 1, 1))
    dataset = TrainingDataset(tmp_path)
    teacher = FairGreedyTeacher().describe()
    rows, card = pilot_fit.read_split(dataset, "train", teacher, set())
    assert card["rows"] == card["masked"] == len(policy_samples(rows)) > 0
    assert not len(value_samples(rows).outcomes)
    with pytest.raises(ValueError, match="provenance"):
        pilot_fit.read_split(dataset, "train", dict(teacher, model_digest="other"), set())
    with pytest.raises(ValueError, match="boards"):
        pilot_fit.read_split(dataset, "train", teacher, {rows[0]["game"]["seeds"]["board_seed"]})
    with next(tmp_path.glob("game-*.jsonl")).open("ab") as stream:
        stream.write(b"bad row\n")
    with pytest.raises(ValueError, match="quarantined"):
        pilot_fit.read_split(dataset, "train", teacher, set())


def test_validation_patience_restores_best_value_epoch(monkeypatch):
    monkeypatch.setattr(pilot_fit, "PATIENCE", 2)
    x = torch.ones(8, len(FEATURE_NAMES))
    ids = ("one",) * 8
    train = ValueSamples(x, torch.ones(8), ids, None)
    val = ValueSamples(x, torch.zeros(8), ids, None)
    model, curve = pilot_fit.fit_value(train, val)
    assert len(curve) == 3
    assert curve[0]["validation_loss"] < curve[-1]["validation_loss"]
    bce = torch.nn.functional.binary_cross_entropy_with_logits(model(x), val.outcomes)
    assert bce.item() == pytest.approx(curve[0]["validation_loss"])
