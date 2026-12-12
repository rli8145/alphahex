import pytest

torch = pytest.importorskip("torch")

from catan_ml import pilot_fit
from catan_ml.observation_features import FEATURE_NAMES
from catan_ml.observation_value import ValueSamples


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
