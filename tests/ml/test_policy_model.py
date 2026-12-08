import json
import math
import random
from fractions import Fraction
from itertools import product

import pytest

torch = pytest.importorskip("torch")

import numpy as np
from policy_encoding_golden import GOLDEN_PATH

from catan_bots.value_network import ACTION_LABEL_VERSION, POLICY_NAMES, load_value_checkpoint
from catan_engine.actions import Action, ActionType, Phase
from catan_engine.observation import create_observation
from catan_engine.resources import Resource
from catan_engine.rules import get_legal_actions
from catan_engine.state import GameState
from catan_ml.action_features import decode_action_id, encode_discard
from catan_ml.checkpoint import CheckpointError
from catan_ml.policy_metrics import scorer_rows
from catan_ml.policy_model import (
    PolicyNetwork,
    action_probabilities,
    best_discard,
    candidate_logits,
    discard_log_probability,
    discard_tables,
    fit_policy,
    flat_losses,
    load_policy_model,
    save_policy_model,
    scorer_losses,
)
from catan_ml.policy_samples import PolicySample, policy_sample
from catan_ml.schema import TRAINING_DATA_VERSION, canonical_action_id


def _record(state, targets, *, game_id="g", ply=0):
    """A minimal in-memory row for a stored position."""
    seat = state.current_player
    legal = sorted(canonical_action_id(action) for action in get_legal_actions(state))
    visits = {legal[index]: count for index, count in targets.items()}
    return {
        "version": TRAINING_DATA_VERSION,
        "game": {"game_id": game_id},
        "ply": ply,
        "seat": seat,
        "observation": create_observation(state, seat),
        "legal_mask": legal,
        "visit_counts": visits,
        "teacher_action_id": None,
    }


@pytest.fixture(scope="module")
def positions():
    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    states = [GameState.from_dict(case["state"]) for case in golden["cases"]]
    return {(state.phase, state.current_player): state for state in states}


@pytest.fixture(scope="module")
def rows(positions):
    main = _record(positions[Phase.MAIN, 0], {0: 3, 5: 1}, game_id="a")
    other = _record(positions[Phase.MAIN, 1], {2: 1}, game_id="b")
    discard = _record(positions[Phase.DISCARD, 1], {0: 1, 4: 1}, game_id="c")
    return [main, other, discard]


def _sample(candidates, target, components):
    return PolicySample(
        game_id="g", ply=0, phase="MAIN", target_type="END_TURN", size=len(candidates),
        context=np.zeros(1, dtype=np.float32), components=np.asarray(components, dtype=np.float32),
        flat=np.zeros(1, dtype=np.float32), candidates=np.asarray(candidates, dtype=np.int64),
        target=np.asarray(target, dtype=np.float32),
    )


class _FirstInput(torch.nn.Module):
    """Scores a component by its first feature, so losses can be worked by hand."""

    kind = "scorer"

    def forward(self, inputs):
        return inputs[:, 1:2]


def test_loss_matches_a_hand_computed_example():
    # Component scores 0, ln 2 and ln 3. Action 2 sums the last two: ln 6.
    components = [[0.0], [math.log(2)], [math.log(3)]]
    first = _sample([[0, -1], [1, -1], [1, 2]], [0.25, 0.0, 0.75], components)
    # Probabilities are 1/9, 2/9 and 6/9.
    second = _sample([[0, -1], [2, -1]], [0.0, 1.0], components)
    losses = scorer_losses(_FirstInput(), [first, second])
    assert losses[0].item() == pytest.approx(-(0.25 * math.log(1 / 9) + 0.75 * math.log(6 / 9)))
    assert losses[1].item() == pytest.approx(-math.log(3 / 4))
    assert candidate_logits(torch.tensor([1.0, 2.0, 4.0]), np.array([[2, -1], [0, 1]])).tolist() == [4.0, 3.0]


def _bundles(options, size):
    return [counts for counts in product(*(range(len(row)) for row in options)) if sum(counts) == size]


def _exact_log_probabilities(values, options, size):
    """The reference: every bundle's score summed and compared as exact rationals."""
    bundles = _bundles(options, size)
    totals = [sum(Fraction(values[row[k]]) for row, k in zip(options, counts, strict=True)) for counts in bundles]
    top = max(totals)
    relative = [float(total - top) for total in totals]
    normalizer = math.log(sum(math.exp(value) for value in relative))
    return {counts: value - normalizer for counts, value in zip(bundles, relative, strict=True)}


def test_discard_convolution_matches_enumeration():
    values = [0.3, -0.4, 1.1, 0.0, 0.7, -0.2, 0.5, 0.9]
    scores = torch.tensor(values, dtype=torch.float64, requires_grad=True)
    options, size = ((0, 1, 2), (3, 4), (5, 6, 7)), 3
    expected = _exact_log_probabilities(values, options, size)
    tables = discard_tables(scores, options, size)
    for counts, log_probability in expected.items():
        assert tables.log_probability(counts).item() == pytest.approx(log_probability, abs=1e-12)
    totals = [sum(values[row[k]] for row, k in zip(options, counts, strict=True)) for counts in expected]
    assert tables.best_score == pytest.approx(max(totals))
    assert tables.log_partition.item() == pytest.approx(math.log(sum(math.exp(total) for total in totals)))
    # The log-partition's gradient is each component's marginal probability.
    gradient, = torch.autograd.grad(tables.log_normalizer, scores)
    for row_index, row in enumerate(options):
        for count, component in enumerate(row):
            marginal = sum(math.exp(value) for counts, value in expected.items() if counts[row_index] == count)
            assert gradient[component].item() == pytest.approx(marginal)

    counts, ties = tables.best()
    assert expected[counts] == max(expected.values())
    assert ties == sum(value > max(expected.values()) - 1e-5 for value in expected.values())
    assert discard_tables(torch.zeros(8), options, size).best()[1] == len(expected)


def test_discard_convolution_ignores_impossible_totals_at_any_scale():
    # The only bundle of two takes one card of each, and its components are tiny.
    options = ((0, 1), (2, 3))
    scores = torch.tensor([0.0, -1e10, 0.0, -1e10], requires_grad=True)
    tables = discard_tables(scores, options, 2)
    assert tables.log_partition.item() == pytest.approx(-2e10)
    assert tables.log_probability((1, 1)).item() == 0.0
    gradient, = torch.autograd.grad(tables.log_normalizer, scores)
    assert torch.isfinite(gradient).all()
    with pytest.raises(ValueError, match="no legal discard"):
        discard_tables(scores, options, 3)


def test_discard_argmax_is_strict_while_ties_use_the_tolerance():
    options = ((0, 1), (2, 3))
    # Each bundle of one card leads by 5e-6 in turn, well inside the tie tolerance.
    for values, best in (([0.0, 5e-6, 0.0, 0.0], (1, 0)), ([0.0, 0.0, 0.0, 5e-6], (0, 1))):
        tables = discard_tables(torch.tensor(values, dtype=torch.float64), options, 1)
        assert tables.best() == (best, 2)
        assert tables.best_score == 5e-6
    # Gaps of 8e-6 don't chain into a tie with a bundle 1.6e-5 behind the best.
    options = ((0, 1, 2), (3, 4, 5))
    values = torch.tensor([0.0, 8e-6, 1.6e-5, 0.0, 0.0, 0.0], dtype=torch.float64)
    assert discard_tables(values, options, 2).best() == ((2, 0), 2)


class _Fixed:
    """A scorer whose component logits are prescribed."""

    kind = "scorer"

    def __init__(self, values):
        self.values = torch.tensor(values, dtype=torch.float32)

    def __call__(self, inputs):
        assert len(inputs) == len(self.values)
        return self.values[:, None]


def _check_all_paths(state, logit, *, tolerance=1e-6):
    """Listed inference, factorized inference, loss and metrics against exact enumeration.

    ``logit(resource, count)`` gives each component's score.
    """
    observation = create_observation(state, state.current_player)
    encoding = encode_discard(observation)
    values = [0.0] * len(encoding.components)
    for resource, row in enumerate(encoding.options):
        for count, component in enumerate(row):
            values[component] = logit(resource, count)
    model = _Fixed(values)
    values = model.values.tolist()
    expected = _exact_log_probabilities(values, encoding.options, encoding.size)
    legal = sorted(canonical_action_id(action) for action in get_legal_actions(state))
    assert len(legal) == len(expected)
    listed = action_probabilities(model, observation, legal)
    target = legal[len(legal) // 2]
    for action_id in legal:
        action = decode_action_id(action_id)
        reference = expected[encoding.counts(action)]
        assert discard_log_probability(model, observation, action) == pytest.approx(
            reference, rel=1e-6, abs=tolerance,
        )
        assert listed[action_id] == pytest.approx(math.exp(reference), abs=tolerance)
    row = dict(_record(state, {0: 1}), visit_counts={target: 1})
    sample = policy_sample(row)
    reference = expected[encoding.counts(decode_action_id(target))]
    assert scorer_losses(model, [sample]).item() == pytest.approx(-reference, rel=1e-6, abs=tolerance)
    top1, cross_entropy, _, _ = scorer_rows(model, [sample])[0]
    assert cross_entropy == pytest.approx(-reference, rel=1e-6, abs=tolerance)
    best = max(expected.values())
    ties = sum(value >= best - 1e-5 for value in expected.values())
    assert top1 == pytest.approx((reference >= best - 1e-5) / ties)
    assert expected[encoding.counts(best_discard(model, observation))] == pytest.approx(best, abs=tolerance)
    return expected


def _forty_bundle_position(positions):
    state = positions[Phase.DISCARD, 0].clone()
    state.players[0].resources = dict(zip(Resource, (0, 2, 3, 3, 4), strict=True))
    legal = [canonical_action_id(action) for action in get_legal_actions(state)]
    return state, legal


@pytest.mark.parametrize("scale", [1e9, 2.0**65], ids=["1e9", "2**65"])
def test_count_proportional_logits_leave_every_bundle_equally_likely(positions, scale):
    # Every bundle discards six cards, so all forty scores are the same.
    state, legal = _forty_bundle_position(positions)
    assert len(legal) == 40
    expected = _check_all_paths(state, lambda resource, count: scale * count)
    assert list(expected.values()) == pytest.approx([-math.log(40)] * 40)


@pytest.mark.parametrize("scale", [1e9, 2.0**65], ids=["1e9", "2**65"])
def test_a_zero_count_bonus_survives_a_huge_common_offset(positions, scale):
    state, _ = _forty_bundle_position(positions)
    expected = _check_all_paths(state, lambda resource, count: scale * count if count else 0.5)
    # More untouched resources means a higher probability, by e**0.5 each.
    untouched = {counts: sum(count == 0 for count in counts) for counts in expected}
    low, high = min(untouched, key=untouched.get), max(untouched, key=untouched.get)
    assert expected[high] - expected[low] == pytest.approx(0.5 * (untouched[high] - untouched[low]))
    assert len(set(untouched.values())) > 1


def test_a_huge_constant_bias_keeps_every_bundles_probability(positions):
    state, legal = _forty_bundle_position(positions)
    model = PolicyNetwork("scorer", 8).eval()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.output.bias.fill_(1e9)
    observation = create_observation(state, 0)
    assert list(action_probabilities(model, observation, legal).values()) == pytest.approx([1 / 40] * 40)
    for action_id in legal:
        assert discard_log_probability(model, observation, decode_action_id(action_id)) == pytest.approx(-math.log(40))


@pytest.mark.parametrize("seed", range(40))
def test_listed_and_factorized_paths_agree_on_random_hands_and_scales(positions, seed):
    rng = random.Random(seed)
    state = positions[Phase.DISCARD, 0].clone()
    while True:
        hand = [rng.randint(0, 6) for _ in Resource]
        if 10 <= sum(hand) <= 14:
            break
    state.players[0].resources = dict(zip(Resource, hand, strict=True))
    # A large per-card term common to all bundles, large per-resource offsets, and small
    # differences that matter. The reference uses the values as float32 rounds them.
    per_card = rng.choice([0.0, 1.0, 2.0**20, 2.0**40, 2.0**65])
    offsets = [rng.choice([0.0, 2.0**18, -(2.0**30)]) for _ in Resource]

    def logit(resource, count):
        detail = rng.randint(-8, 8) / 4
        if count == 0:
            return detail if not offsets[resource] else offsets[resource]
        return per_card * count + (offsets[resource] or detail * (per_card < 2.0**20))

    _check_all_paths(state, logit)


@pytest.mark.parametrize("kind", ["scorer", "flat"])
def test_only_legal_actions_get_probability(positions, kind):
    torch.manual_seed(1)
    state = positions[Phase.MAIN, 0]
    observation = create_observation(state, 0)
    legal = [canonical_action_id(action) for action in get_legal_actions(state)]
    model = PolicyNetwork(kind, 8).eval()
    probabilities = action_probabilities(model, observation, legal[:7])
    assert set(probabilities) == set(legal[:7])
    assert sum(probabilities.values()) == pytest.approx(1.0)
    assert all(value > 0 for value in probabilities.values())
    assert probabilities.get(legal[7], 0.0) == 0.0


def test_flat_loss_masks_illegal_labels(rows):
    torch.manual_seed(0)
    sample = policy_sample(rows[0])
    model = PolicyNetwork("flat", 8)
    with torch.no_grad():
        before = flat_losses(model, [sample]).item()
        illegal = [index for index in range(len(POLICY_NAMES)) if index not in set(sample.labels.tolist())]
        model.output.bias[illegal] = 1e6
        assert flat_losses(model, [sample]).item() == pytest.approx(before)


def test_discard_probabilities_agree_with_the_listed_legal_set(positions):
    torch.manual_seed(2)
    state = positions[Phase.DISCARD, 0]
    observation = create_observation(state, 0)
    legal = [canonical_action_id(action) for action in get_legal_actions(state)]
    model = PolicyNetwork("scorer", 8).eval()
    listed = action_probabilities(model, observation, legal)
    for action_id, probability in listed.items():
        factorized = discard_log_probability(model, observation, decode_action_id(action_id))
        assert math.exp(factorized) == pytest.approx(probability, rel=1e-4)
    best = canonical_action_id(best_discard(model, observation))
    assert listed[best] == pytest.approx(max(listed.values()), rel=1e-4)
    too_many = Action(ActionType.DISCARD, 0, {"resources": {"WOOL": 6}})
    assert discard_log_probability(model, observation, too_many) == float("-inf")


def test_a_huge_common_logit_offset_gives_the_expected_loss(positions):
    state, legal = _forty_bundle_position(positions)
    assert len(legal) == 40
    observation = create_observation(state, 0)
    model = PolicyNetwork("scorer", 8).eval()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.output.bias.fill_(1e9)

    listed = action_probabilities(model, observation, legal)
    assert list(listed.values()) == pytest.approx([1 / 40] * 40)
    for action_id in legal:
        assert discard_log_probability(model, observation, decode_action_id(action_id)) == pytest.approx(-math.log(40))
    record = dict(_record(state, {0: 1}), observation=observation, legal_mask=sorted(legal))
    record["visit_counts"] = {record["legal_mask"][0]: 1}
    sample = policy_sample(record)
    with torch.no_grad():
        assert scorer_losses(model, [sample]).item() == pytest.approx(math.log(40))
    top1, cross_entropy, _, _ = scorer_rows(model, [sample])[0]
    assert (top1, cross_entropy) == pytest.approx((1 / 40, math.log(40)))
    assert canonical_action_id(best_discard(model, observation)) in legal


def test_infeasible_counts_do_not_affect_the_distribution():
    # Five cards from ten lumber and one brick: lumber counts 0-3 can't complete
    # a bundle, so their huge scores must not matter.
    options = ((0, 1, 2, 3, 4, 5), (6, 7))
    scores = torch.tensor([1e9, 1e9, 1e9, 1e9, 0.25, 1.0, 0.0, 0.5])
    tables = discard_tables(scores, options, 5)
    # The bundles are (5, 0) and (4, 1).
    normalizer = math.log(math.exp(1.0) + math.exp(0.75))
    assert tables.log_probability((5, 0)).item() == pytest.approx(1.0 - normalizer)
    assert tables.log_probability((4, 1)).item() == pytest.approx(0.75 - normalizer)


@pytest.mark.parametrize("kind", ["scorer", "flat"])
def test_a_bool_seat_gets_no_probability(positions, kind):
    state = positions[Phase.MAIN, 1]
    observation = create_observation(state, 1)
    legal = [canonical_action_id(action) for action in get_legal_actions(state)]
    forged = legal[0].replace(',1,', ',true,', 1)
    assert forged != legal[0]
    with pytest.raises(ValueError, match="observing seat"):
        action_probabilities(PolicyNetwork(kind, 8).eval(), observation, [forged, *legal[1:]])
    discard = create_observation(positions[Phase.DISCARD, 1], 1)
    bundle = decode_action_id(canonical_action_id(get_legal_actions(positions[Phase.DISCARD, 1])[0]))
    forged_bundle = Action(ActionType.DISCARD, True, bundle.payload)
    assert discard_log_probability(PolicyNetwork("scorer", 8).eval(), discard, forged_bundle) == float("-inf")


@pytest.mark.parametrize("kind", ["scorer", "flat"])
def test_inference_rejects_discards_the_observation_does_not_allow(positions, kind):
    torch.manual_seed(2)
    state = positions[Phase.DISCARD, 0]
    observation = create_observation(state, 0)
    legal = [canonical_action_id(action) for action in get_legal_actions(state)]
    model = PolicyNetwork(kind, 8).eval()
    bundle = dict(decode_action_id(legal[0]).payload["resources"])
    illegal = {
        "wrong seat": Action(ActionType.DISCARD, 1, {"resources": bundle}),
        "extra field": Action(ActionType.DISCARD, 0, {"resources": bundle, "note": 1}),
        "over limit": Action(ActionType.DISCARD, 0, {"resources": {"WOOL": 6}}),
    }
    for name, action in illegal.items():
        assert discard_log_probability(model, observation, action) == float("-inf"), name
        with pytest.raises(ValueError):
            action_probabilities(model, observation, [*legal, canonical_action_id(action)])
    with pytest.raises(ValueError, match="repeats"):
        action_probabilities(model, observation, [legal[0], legal[0]])


@pytest.mark.parametrize("targets", [{0: 1}, {}], ids=["teacher-only", "target-less"])
def test_a_truncated_discard_mask_is_not_mistaken_for_a_forced_move(positions, targets):
    state, legal = _forty_bundle_position(positions)
    row = _record(state, targets)
    assert len(row["legal_mask"]) == 40
    kept = list(row["visit_counts"]) or [row["legal_mask"][0]]
    with pytest.raises(ValueError, match="does not list every bundle"):
        policy_sample(dict(row, legal_mask=kept))
    # A hand of one resource really does have a single bundle.
    state.players[0].resources = dict.fromkeys(Resource, 0) | {Resource.ORE: 12}
    forced = _record(state, targets and {0: 1})
    assert len(forced["legal_mask"]) == 1 and policy_sample(forced) is None


@pytest.mark.parametrize("fault", ["over limit", "wrong seat", "extra field", "duplicate", "missing", "target"])
def test_discard_masks_must_list_exactly_the_legal_bundles(rows, fault):
    row = rows[2]
    legal = list(row["legal_mask"])
    bundle = dict(decode_action_id(legal[1]).payload["resources"])
    seat = row["seat"]
    # Every fault but "missing" keeps the mask as long as the real legal set.
    replacements = {
        "over limit": Action(ActionType.DISCARD, seat, {"resources": {"WOOL": 6}}),
        "wrong seat": Action(ActionType.DISCARD, 1 - seat, {"resources": bundle}),
        "extra field": Action(ActionType.DISCARD, seat, {"resources": bundle, "note": 1}),
    }
    targets = dict(row["visit_counts"])
    if fault in replacements:
        legal[1] = canonical_action_id(replacements[fault])
    elif fault == "duplicate":
        legal[1] = legal[2]
    elif fault == "missing":
        del legal[1]
    else:
        targets = {canonical_action_id(replacements["over limit"]): 1}
    assert policy_sample(row) is not None
    with pytest.raises(ValueError, match="discard"):
        policy_sample(dict(row, legal_mask=legal, visit_counts=targets))


def test_batched_loss_matches_per_action_probabilities(rows):
    torch.manual_seed(3)
    model = PolicyNetwork("scorer", 8).eval()
    samples = [policy_sample(row) for row in rows]
    assert samples[2].discard is not None and samples[2].candidates is None
    with torch.no_grad():
        losses = scorer_losses(model, samples).tolist()
    for row, loss in zip(rows, losses, strict=True):
        probabilities = action_probabilities(model, row["observation"], row["legal_mask"])
        total = sum(row["visit_counts"].values())
        expected = -sum(
            count / total * math.log(probabilities[action_id]) for action_id, count in row["visit_counts"].items()
        )
        assert loss == pytest.approx(expected, rel=1e-4)


def test_forced_and_target_free_rows_are_skipped(rows):
    forced = dict(rows[0], legal_mask=rows[0]["legal_mask"][:1])
    untargeted = dict(rows[0], visit_counts={})
    assert policy_sample(forced) is None and policy_sample(untargeted) is None
    imitation = dict(untargeted, teacher_action_id=rows[0]["legal_mask"][3])
    assert policy_sample(imitation).target.tolist().index(1.0) == 3


@pytest.mark.parametrize("kind", ["scorer", "flat"])
def test_training_is_deterministic_and_lowers_the_loss(rows, kind):
    torch.set_num_threads(1)
    samples = [policy_sample(row) for row in rows]
    fits = [
        fit_policy(kind, samples, samples, seed=5, hidden_size=8, epochs=6, batch_size=2, learning_rate=0.01)
        for _ in range(2)
    ]
    for name, weights in fits[0][0].state_dict().items():
        assert torch.equal(weights, fits[1][0].state_dict()[name]), name
    assert fits[0][1] == fits[1][1]
    history = fits[0][1]
    assert history[-1]["validation_loss"] < history[0]["validation_loss"]


@pytest.mark.parametrize("kind", ["scorer", "flat"])
def test_checkpoint_round_trip_and_loud_rejection(tmp_path, positions, kind):
    torch.manual_seed(4)
    state = positions[Phase.MAIN, 1]
    observation = create_observation(state, 1)
    legal = [canonical_action_id(action) for action in get_legal_actions(state)]
    model = PolicyNetwork(kind, 8).eval()
    path = save_policy_model(tmp_path / f"{kind}.json", model, training={"seed": 4})
    loaded, metadata = load_policy_model(path, kind)
    assert action_probabilities(loaded, observation, legal) == action_probabilities(model, observation, legal)
    assert metadata["features"]["source"] == "observation"
    assert metadata["training"]["serving_ready"] is False
    if kind == "flat":
        assert metadata["actions"]["version"] == ACTION_LABEL_VERSION

    with pytest.raises(CheckpointError):
        load_policy_model(path, "flat" if kind == "scorer" else "scorer")
    with pytest.raises(CheckpointError, match="kind mismatch"):
        load_value_checkpoint(path)

    data = json.loads(path.read_text(encoding="utf-8"))
    for section, message in (("features", "feature schema"), ("actions", "action schema")):
        stale = json.loads(json.dumps(data))
        stale[section]["version"] += 1
        path.write_text(json.dumps(stale), encoding="utf-8")
        with pytest.raises(CheckpointError, match=message):
            load_policy_model(path, kind)
