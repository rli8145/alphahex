from catan_ml.pilot_contract import PILOT_SEEDS, PILOT_VERSION


def test_pilot_v1_uses_distinct_whole_boards():
    assert PILOT_VERSION == 1
    seeds = [seed for split in PILOT_SEEDS.values() for seed in split]
    assert len(set(seeds)) == len(seeds) == 256 + 48 + 64
    assert set(seeds) <= set(range(50_000, 60_000))
