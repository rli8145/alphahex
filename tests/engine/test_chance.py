import json
import random
from collections import Counter
from fractions import Fraction

import pytest

from catan_engine.actions import Action, ActionType, IllegalActionError, Phase
from catan_engine.chance import (
    ChanceCounters,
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
from catan_engine.rules import apply_action, get_legal_actions, is_legal_action
from catan_engine.state import RULES_VERSION, GameConfig, GameState, initialize_game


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
    ["roll", 7],
    None,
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
    assert derive_seed(42, "dice", "3") == 0x943E822CBDBE429767E502CB6123F8AAF6DDEB963E33232215B64A98534AE6CF
    source = SeededChance(42)
    ctx = RollContext(0, False, ())
    assert [source.roll(i, ctx).total for i in range(8)] == [6, 9, 7, 7, 11, 8, 6, 9]
    labels = ("board", "agent/0", "agent/1", "dice", "steal", "draw")
    assert len({derive_seed(42, label) for label in labels}) == len(labels)


@pytest.mark.parametrize(("method", "field", "inputs", "distribution", "bound"), [
    ("roll", "total", RollContext(0, False, ()), roll_distribution, 32),
    ("roll", "total", RollContext(0, True, (0, 1, 0)), roll_distribution, 32),
    ("steal", "resource", {Resource.BRICK: 4, Resource.ORE: 3, Resource.WOOL: 2}, steal_distribution, 18),
    ("draw", "card", {DevCard.KNIGHT: 14, DevCard.MONOPOLY: 2, DevCard.VICTORY_POINT: 5}, draw_distribution, 18),
])
def test_seeded_samples_follow_exact_chance_laws(method, field, inputs, distribution, bound):
    resolve = getattr(SeededChance(173), method)
    law = distribution(inputs)
    n = 7200
    samples = Counter(getattr(resolve(ordinal, inputs), field) for ordinal in range(n))
    assert samples.keys() == law.keys()
    chi_squared = sum((samples[outcome] - n * mass) ** 2 / (n * mass) for outcome, mass in law.items())
    assert chi_squared < bound


def _record_game(chance: ChanceSource | None = None, *, agent_rng_burn: int = 0) -> list[GameState]:
    # Hold decisions fixed while the agent consumes a variable number of draws.
    decision_rng = random.Random(1)
    agent_rng = random.Random(derive_seed(1, "agent/0"))
    config = GameConfig(target_vp=5, starting_player=0, friendly_robber=False)
    states = [initialize_game(config, seed=1)]
    for _ in range(500):
        state = states[-1]
        if state.phase == Phase.GAME_OVER:
            return states
        for _ in range(agent_rng_burn):
            agent_rng.random()
        decision = decision_rng.choice(get_legal_actions(state))
        states.append(apply_action(state, decision, chance=chance))
    pytest.fail("seeded fixture did not finish within 500 actions")


def _resolved_event(entry: dict) -> dict | None:
    return entry.get("chance") or entry.get("_private", {}).get("chance")


def test_agent_rng_consumption_does_not_change_environment_schedule():
    source = SeededChance(1)
    baseline = _record_game(source)[-1]
    busy_agent = _record_game(source, agent_rng_burn=31)[-1]
    default_source = _record_game()[-1]
    assert busy_agent.action_log == baseline.action_log == default_source.action_log
    events = [event for entry in baseline.action_log if (event := _resolved_event(entry)) is not None]
    counts = Counter(event["kind"] for event in events)
    assert baseline.chance_counters == ChanceCounters(roll=counts["roll"], steal=counts["steal"], draw=counts["draw"])
    assert len({event["total"] for event in events if event["kind"] == "roll"}) > 1


def test_extra_trade_does_not_shift_roll_by_action_index():
    state = initialize_game(GameConfig(starting_player=0), seed=5)
    state.phase = Phase.MAIN
    state.players[0].resources[Resource.LUMBER] = 4
    trade = next(action for action in get_legal_actions(state) if action.type == ActionType.MARITIME_TRADE)
    after_trade = apply_action(state, trade)
    end_turn = Action(ActionType.END_TURN, 0)
    roll = Action(ActionType.ROLL_DICE, 1)
    baseline = apply_action(apply_action(state, end_turn), roll)
    with_trade = apply_action(apply_action(after_trade, end_turn), roll)
    assert len(with_trade.action_log) == len(baseline.action_log) + 1
    assert with_trade.chance_counters == baseline.chance_counters == ChanceCounters(roll=1)
    assert with_trade.dice_roll == baseline.dice_roll == SeededChance(5).roll(0, RollContext(1, False, ())).total


def test_default_roll_resumes_from_a_serialized_ordinal():
    state = initialize_game(GameConfig(starting_player=0), seed=5)
    state.phase = Phase.ROLL
    state.chance_counters = ChanceCounters(roll=8, steal=2, draw=1)
    restored = GameState.from_dict(json.loads(json.dumps(state.to_dict())))
    after = apply_action(restored, Action(ActionType.ROLL_DICE, 0))
    assert restored.chance_counters == ChanceCounters(roll=8, steal=2, draw=1)
    assert after.chance_counters == ChanceCounters(roll=9, steal=2, draw=1)
    assert after.dice_roll == SeededChance(5).roll(8, RollContext(0, False, ())).total


def test_forged_roll_is_rejected_before_resolving_chance():
    state = initialize_game(GameConfig(starting_player=0))
    state.phase = Phase.ROLL
    forged = Action(ActionType.ROLL_DICE, 0, {"roll": 8})
    assert not is_legal_action(state, forged)
    with pytest.raises(IllegalActionError):
        apply_action(state, forged, chance=ScriptedChance({}))
    chance = ScriptedChance({(ChanceKind.ROLL, 0): RollOutcome(5)})
    rolled = apply_action(state, Action(ActionType.ROLL_DICE, 0), chance=chance)
    assert rolled.dice_roll == 5
    assert rolled.action_log[-1]["payload"] == {}


def test_seeded_purchase_depends_on_counts_and_records_a_private_draw():
    state = initialize_game(GameConfig(starting_player=0))
    state.phase = Phase.MAIN
    state.players[0].add_resources({Resource.WOOL: 1, Resource.GRAIN: 1, Resource.ORE: 1})
    state.dev_card_deck = [DevCard.KNIGHT, DevCard.KNIGHT, DevCard.MONOPOLY]
    reordered = state.clone()
    reordered.dev_card_deck.reverse()
    purchase = Action(ActionType.BUY_DEV_CARD, 0)

    first = apply_action(state, purchase)
    second = apply_action(reordered, purchase)
    assert first.action_log == second.action_log
    entry = first.action_log[-1]
    assert entry["payload"] == {}
    assert "chance" not in entry
    card = DevCard[entry["_private"]["chance"]["card"]]
    assert first.players[0].new_dev_cards[card] == 1
    assert Counter(first.dev_card_deck) == Counter(second.dev_card_deck)
    assert first.dev_card_deck.count(card) == state.dev_card_deck.count(card) - 1


def test_legacy_random_keeps_its_consumption_and_draw_order():
    state = initialize_game(GameConfig(starting_player=0))
    state.phase = Phase.MAIN
    state.players[0].add_resources({Resource.WOOL: 1, Resource.GRAIN: 1, Resource.ORE: 1})
    rng = random.Random(17)
    expected_rng = random.Random(17)

    bought = apply_action(state, Action(ActionType.BUY_DEV_CARD, 0), rng)
    assert bought.dev_card_deck == state.dev_card_deck[1:]
    assert rng.getstate() == expected_rng.getstate()

    passed = apply_action(bought, Action(ActionType.END_TURN, 0), rng)
    rolled = apply_action(passed, Action(ActionType.ROLL_DICE, 1), rng)
    assert rolled.dice_roll == expected_rng.randint(1, 6) + expected_rng.randint(1, 6)
    assert rng.getstate() == expected_rng.getstate()

    rolled.phase = Phase.STEAL
    rolled.legal_steal_targets = [0]
    rolled.players[0].add_resources({Resource.LUMBER: 2, Resource.ORE: 1})
    stolen = apply_action(rolled, Action(ActionType.STEAL_RESOURCE, 1, {"target_player": 0}), rng)
    expected_resource = expected_rng.choice([Resource.LUMBER, Resource.LUMBER, Resource.ORE])
    assert stolen.action_log[-1]["chance"] == outcome_to_dict(StealOutcome(expected_resource))
    assert rng.getstate() == expected_rng.getstate()


def test_scripted_chance_replays_recorded_game_at_every_transition():
    states = _record_game()
    initial, final = states[0], states[-1]
    assert final.winner is not None
    entries = json.loads(json.dumps(final.action_log))
    assert {entry["action_type"] for entry in entries if _resolved_event(entry) is not None} == {
        "ROLL_DICE", "STEAL_RESOURCE", "PLAY_KNIGHT", "BUY_DEV_CARD",
    }
    ordinals = Counter()
    outcomes = {}
    for entry in entries:
        event = _resolved_event(entry)
        if event is not None:
            kind = ChanceKind(event["kind"])
            outcomes[kind, ordinals[kind]] = outcome_from_dict(event)
            ordinals[kind] += 1
    script = ScriptedChance(outcomes)
    replay = GameState.from_dict(json.loads(json.dumps(initial.to_dict())))
    for entry, expected in zip(entries, states[1:], strict=True):
        replay = apply_action(replay, Action.from_dict(entry), chance=script)
        assert replay.to_dict() == expected.to_dict()


def test_scripted_chance_rejects_illegal_steal_without_mutating_state():
    state = initialize_game(GameConfig(starting_player=0))
    state.phase = Phase.STEAL
    state.legal_steal_targets = [1]
    state.players[1].resources[Resource.BRICK] = 1
    decision = Action(ActionType.STEAL_RESOURCE, 0, {"target_player": 1})
    source = ScriptedChance({(ChanceKind.STEAL, 0): StealOutcome(Resource.ORE)})
    before = state.to_dict()
    with pytest.raises(ValueError, match="not in the target hand"):
        apply_action(state, decision, chance=source)
    assert state.to_dict() == before
    assert source.steal(0, {Resource.ORE: 1}) == StealOutcome(Resource.ORE)


def test_scripted_chance_rejects_absent_cards_and_wrong_outcome_kind():
    source = ScriptedChance({(ChanceKind.DRAW, 0): DrawOutcome(DevCard.KNIGHT), (ChanceKind.STEAL, 0): RollOutcome(7)})
    with pytest.raises(ValueError, match="not in the remaining pool"):
        source.draw(0, {DevCard.MONOPOLY: 1})
    with pytest.raises(ValueError, match="expected StealOutcome"):
        source.steal(0, {})


def test_seeded_rolls_follow_the_two_dice_distribution():
    source = SeededChance(173)
    ctx = RollContext(0, False, ())
    sample_size = 7200
    totals = Counter(source.roll(ordinal, ctx).total for ordinal in range(sample_size))
    law = roll_distribution(ctx)
    assert totals.keys() == law.keys()
    for total, probability in law.items():
        assert totals[total] == pytest.approx(float(sample_size * probability), rel=0.25)


@pytest.mark.parametrize("version", [1, 2])
def test_legacy_snapshot_defaults_to_zero_counters(version):
    state = initialize_game(GameConfig(starting_player=0))
    state.phase = Phase.ROLL
    decision = Action(ActionType.ROLL_DICE, 0)
    chance = ScriptedChance({(ChanceKind.ROLL, 0): RollOutcome(8)})
    data = apply_action(state, decision, chance=chance).to_dict()
    data["rules_version"] = version
    del data["chance_counters"]
    data["action_log"] = [Action(ActionType.ROLL_DICE, 0, {"roll": 8}).to_dict()]
    restored = GameState.from_dict(data)
    assert restored.chance_counters == ChanceCounters()
    assert restored.dice_roll == 8
    assert restored.to_dict()["rules_version"] == RULES_VERSION == 3
