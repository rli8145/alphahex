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
