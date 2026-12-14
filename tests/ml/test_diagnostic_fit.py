import numpy as np
import pytest

torch = pytest.importorskip("torch")

from catan_ml import diagnostic_cache as cache, diagnostic_fit as fitting
from catan_ml.diagnostic_games import config
from catan_ml.leaf import features
from catan_ml.observation_value import ObservationValueNetwork, fit_value_network
from catan_ml.policy_model import PolicyNetwork, scorer_losses
from catan_ml.policy_samples import policy_sample
from catan_ml.scale_data import ScaleActor, recorder
from catan_ml.self_play import _collect


def test_cache_preserves_cycle_rows_and_turn_boundaries(tmp_path):
    plan = config("scale")
    seed = 1400000
    plan = dict(plan, blocks={"train": [seed, 1]})
    rows = recorder(plan, "train", seed)
    game, _ = _collect(rows, [ScaleActor(plan["teacher"]) for _ in range(2)], 24)
    # Use a controlled label fixture to test both perspectives on this short game.
    game["header"].update(winner=0, truncated=False)
    for position in game["positions"]:
        position["chooser"]["value_mask"] = True
    path = tmp_path / "test.npz"
    path.write_bytes(cache.compress([(seed, game)], "pin"))
    with pytest.raises(ValueError, match="mismatched"):
        cache.unpack(path, "changed")
    schedule = [(path, "pin")]
    values, ends = cache.value_data(schedule)
    expected = [features(o) for p in game["positions"] for o in (p["chooser"]["observation"], p["other"])]
    assert torch.equal(torch.tensor(expected), values.features)
    assert len(ends) >= 1
    for i in ends:
        assert game["positions"][i // 2 + 1]["other"]["phase"] == "ROLL"
    model = ObservationValueNetwork(4, values.features.shape[1])
    metrics, _ = fitting.value_metrics(model, values, ends)
    assert metrics["opponent_roll"]["positions"] == len(ends)
    samples = [s for p in game["positions"] if (s := policy_sample(p["chooser"])) is not None]
    packed = cache.ScorerData(schedule)
    assert len(packed) == len(samples) > 0
    for actual, expected in zip(packed, samples, strict=True):
        for key in ("components", "labels", "candidates", "target", "context"):
            assert np.array_equal(getattr(actual, key), getattr(expected, key))
    scorer = PolicyNetwork("scorer", 64)
    assert torch.equal(scorer_losses(scorer, samples), scorer_losses(scorer, packed[:]))
    with pytest.raises(ValueError, match="dropout"):
        fit_value_network(values, dropout=1.)
    torch.random.default_generator.manual_seed(0)
    net = fit_value_network(values, dropout=.2, epochs=1)
    assert not net.training and torch.equal(net(values.features), net(values.features))
