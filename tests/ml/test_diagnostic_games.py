import pytest

pytest.importorskip("torch")

from catan_ml import diagnostic_games as games


def test_fixed_split_blocks():
    used = set()
    for name in ("scale", "extra", "prior", "teacher24"):
        plan = games.config(name)
        for split in plan["blocks"]:
            block = set(games.seeds(plan, split))
            assert not used.intersection(block)
            used.update(block)
    assert min(used) == 1100000 and max(used) == 1300047
    assert games.config("teacher96")["blocks"] == games.config("teacher24")["blocks"]
    with pytest.raises(ValueError):
        games.collect("scale", 11)


def test_restored_probe_uses_original_as_reference(monkeypatch):
    import json
    from catan_ml import diagnostic_probes as probes
    from catan_ml.self_play import encode

    monkeypatch.setattr("catan_ml.leaf._priors", lambda *_: [1., 0.])
    assert probes.mixed(None, {}, [0, 1]) == [.875, .125]
    miss = dict(action="x", coverage=.5, shortlist=["x", "y"])
    hit = dict(action="y", coverage=1., shortlist=["x", "y"])
    samples = [dict(seed=1, decisions=[dict(reference=hit, arms=dict(original=miss, mixed=miss, first_visit=hit))])]
    result = probes.summarize(json.loads(encode(samples)))
    assert result == probes.summarize(samples)
    assert result["original"]["change"] == 0 and result["first_visit"]["change"] == 1
