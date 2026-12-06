import json
from fractions import Fraction

import pytest

from catan_engine.chance import (
    ChanceKind,
    ChanceSource,
    DrawOutcome,
    RollContext,
    RollOutcome,
    ScriptedChance,
    SeededChance,
    StealOutcome,
    UnscriptedChanceError,
    derive_seed,
    draw_distribution,
    outcome_from_dict,
    outcome_to_dict,
    roll_distribution,
    steal_distribution,
)
from catan_engine.dev_cards import DevCard
from catan_engine.resources import Resource


def test_chance_outcomes_round_trip_through_json():
    outcomes = [RollOutcome(7), StealOutcome(Resource.ORE), StealOutcome(None), DrawOutcome(DevCard.KNIGHT)]
    encoded = json.dumps([outcome_to_dict(outcome) for outcome in outcomes])
    decoded = [outcome_from_dict(item) for item in json.loads(encoded)]
    assert decoded == outcomes


@pytest.mark.parametrize("data", [
    {"kind": "unknown", "total": 7},
    {"kind": "roll", "total": True},
    {"kind": "roll", "total": "7"},
    {"kind": "roll", "total": 13},
    {"kind": "roll", "total": 7, "extra": None},
    {"kind": "steal"},
    {"kind": "steal", "resource": "stone"},
    {"kind": "draw", "card": None},
])
def test_decode_rejects_malformed_outcomes(data):
    with pytest.raises(ValueError):
        outcome_from_dict(data)


def test_exact_dice_laws():
    normal = roll_distribution(RollContext(0, False, (0, 1, 0)))
    assert normal == roll_distribution(RollContext(0, True, (0, 1, 1, 0)))
    assert list(normal) == list(range(2, 13))
    assert sum(normal.values()) == 1
    assert normal[2] == Fraction(1, 36)
    assert normal[7] == Fraction(1, 6)

    balanced = roll_distribution(RollContext(0, True, (0, 1, 0)))
    assert sum(balanced.values()) == 1
    assert balanced[7] == Fraction(1, 15)
    for total in normal.keys() - {7}:
        assert balanced[total] == normal[total] * Fraction(28, 25)


def test_count_laws_and_sampling_use_canonical_order():
    hand = {Resource.ORE: 1, Resource.LUMBER: 2, Resource.BRICK: 0}
    pool = {DevCard.MONOPOLY: 1, DevCard.KNIGHT: 3}
    assert list(steal_distribution(hand).items()) == [(Resource.LUMBER, Fraction(2, 3)), (Resource.ORE, Fraction(1, 3))]
    assert list(draw_distribution(pool).items()) == [(DevCard.KNIGHT, Fraction(3, 4)), (DevCard.MONOPOLY, Fraction(1, 4))]
    source = SeededChance(11)
    assert isinstance(source, ChanceSource)
    for ordinal in range(10):
        assert source.steal(ordinal, hand) == source.steal(ordinal, dict(reversed(list(hand.items()))))
        assert source.draw(ordinal, pool) == source.draw(ordinal, dict(reversed(list(pool.items()))))
    assert steal_distribution({}) == draw_distribution({}) == {}
    assert source.steal(0, {}) == StealOutcome(None)


def test_partial_script_is_keyed_by_kind_and_ordinal():
    source = ScriptedChance({(ChanceKind.ROLL, 3): RollOutcome(7)})
    ctx = RollContext(0, False, ())
    assert isinstance(source, ChanceSource)
    with pytest.raises(UnscriptedChanceError):
        source.roll(2, ctx)
    with pytest.raises(UnscriptedChanceError):
        source.steal(3, {Resource.ORE: 1})
    assert source.roll(3, ctx) == source.roll(3, ctx) == RollOutcome(7)


def test_seed_derivation_is_stable_and_separates_labels():
    assert derive_seed(42, "dice", "3") == 0xA250B91C3E3D5A45BF52A9B31FF1741EF23DCF4E058F73202FF1517DA73872AB
    labels = ("board", "agent/0", "agent/1", "dice", "steal", "draw")
    assert len({derive_seed(42, label) for label in labels}) == len(labels)
