import random

import pytest

from catan_engine.actions import Action
from catan_engine.dev_cards import DevCard
from catan_engine.observation import Observation, create_observation
from catan_engine.rules import get_legal_actions
from catan_engine.state import GameConfig, initialize_game
from catan_bots import EvaluationWeights
from catan_eval.agents import AGENT_REGISTRY_VERSION, create_agent
from catan_eval.runner import play_game
from catan_ml.dataset import TrainingDataset
from catan_ml.policy_games import (
    POLICY_SUITE_SPLITS,
    TEACHER_VERSION,
    FairGreedyTeacher,
    generate_policy_games,
)
from catan_ml.recording import TrainingRecorder
from catan_ml.schema import canonical_action_id


def _hidden_variants(state):
    """The same public position with different opponent cards and deck order.

    Move one card from the deck to the opponent: a knight in one world and a
    victory point in the other.
    """
    opponent = 1 - state.current_player
    worlds = []
    for card, reverse in ((DevCard.KNIGHT, False), (DevCard.VICTORY_POINT, True)):
        world = state.clone()
        if card in world.dev_card_deck:
            world.dev_card_deck.remove(card)
            world.players[opponent].dev_cards[card] += 1
        if reverse:
            world.dev_card_deck.reverse()
        worlds.append(world)
    return worlds


def test_teacher_choices_depend_only_on_the_observation():
    checked = 0

    def compare(state, action, info):
        nonlocal checked
        legal = get_legal_actions(state)
        if len(legal) < 2:
            return
        worlds = _hidden_variants(state)
        if len(worlds[0].dev_card_deck) != len(worlds[1].dev_card_deck):
            return
        views = [create_observation(world, world.current_player) for world in worlds]
        assert views[0] == views[1]
        choices = []
        # The runner passes no private state. Even if a caller did, it is ignored.
        for observation in (views[0], {**views[1], "_state": worlds[1]}, {**views[1], "_state": object()}):
            teacher = FairGreedyTeacher()
            chosen = teacher.choose_action(observation, legal, random.Random(checked))
            assert teacher.last_decision_info() == {
                "teacher_observation": "fair", "teacher_action_id": canonical_action_id(chosen),
            }
            choices.append(canonical_action_id(chosen))
        assert len(set(choices)) == 1
        checked += 1

    play_game(
        (FairGreedyTeacher(), FairGreedyTeacher()), seed=40_001, config=GameConfig(target_vp=6),
        max_actions=120, on_action=compare,
    )
    assert checked > 20


class _Spy:
    """Stands in for greedy to record exactly what the teacher hands it."""

    def __init__(self):
        self.seen = []

    def choose_action(self, observation, legal_actions, rng):
        self.seen.append((observation, rng))
        return legal_actions[-1]


def test_only_observation_fields_and_the_teachers_own_rng_reach_greedy():
    state = initialize_game(seed=3)
    teacher = FairGreedyTeacher()
    teacher._greedy = spy = _Spy()
    observation = create_observation(state, state.current_player)
    rng = random.Random(1)
    teacher.choose_action({**observation, "_state": state, "seed": 5}, get_legal_actions(state), rng)
    (seen, seen_rng), = spy.seen
    assert set(seen) == Observation.__required_keys__
    assert seen == observation and seen_rng is rng


@pytest.mark.parametrize("forced", [False, True], ids=["choice", "forced-move"])
def test_a_state_only_input_is_refused_and_never_labelled_fair(forced):
    state = initialize_game(seed=3)
    legal = get_legal_actions(state)
    legal = legal[:1] if forced else legal
    teacher = FairGreedyTeacher()
    with pytest.raises(ValueError, match="needs the acting seat's observation"):
        teacher.choose_action({"_state": state, "player_id": state.current_player}, legal, random.Random(0))
    assert teacher.last_decision_info() is None


@pytest.mark.parametrize("forced", [False, True], ids=["choice", "forced-move"])
def test_the_other_seats_observation_is_refused(forced):
    state = initialize_game(seed=3)
    legal = get_legal_actions(state)
    legal = legal[:1] if forced else legal
    teacher = FairGreedyTeacher()
    with pytest.raises(ValueError, match="another seat"):
        teacher.choose_action(create_observation(state, 1 - state.current_player), legal, random.Random(0))
    assert teacher.last_decision_info() is None


@pytest.mark.parametrize(
    ("changes", "player_id", "message"),
    [
        ({"chooser": 0}, 1, "another seat"),
        ({"chooser": None}, 1, "another seat"),
        ({"chooser": True}, 1, "acting seat's observation"),
        ({}, True, "legal actions of the acting seat"),
        ({}, 0, "legal actions of the acting seat"),
    ],
    ids=["chooser-other", "chooser-none", "chooser-bool", "action-bool-seat", "action-other-seat"],
)
def test_a_malformed_forced_move_is_never_labelled_fair(changes, player_id, message):
    state = initialize_game(seed=3)
    state.current_player = 1
    observation = create_observation(state, 1)
    first = get_legal_actions(state)[0]
    teacher = FairGreedyTeacher()
    # The unaltered forced move is accepted.
    assert teacher.choose_action(observation, [first], random.Random(0)) == first
    assert teacher.last_decision_info()["teacher_observation"] == "fair"
    forged = Action(first.action_type, player_id, first.payload)
    with pytest.raises(ValueError, match=message):
        teacher.choose_action({**observation, **changes}, [forged], random.Random(0))
    assert teacher.last_decision_info() is None


def test_teacher_identity_names_its_version_and_follows_the_registry():
    teacher = FairGreedyTeacher()
    identity = teacher.describe()
    assert TEACHER_VERSION == 2 and identity["config"]["teacher_version"] == 2
    assert identity["registry_version"] == AGENT_REGISTRY_VERSION
    teacher._greedy = create_agent("greedy", weights=EvaluationWeights(own_vp=1.0))
    assert teacher.describe()["model_digest"] != identity["model_digest"]


def test_recorded_rows_are_fair_imitation_targets():
    recorder = TrainingRecorder(game_id="fair", seed=40_002, board_suite="policy-pilot")
    result = play_game(
        (FairGreedyTeacher(), FairGreedyTeacher()), seed=40_002, max_actions=30, on_action=recorder.on_action,
    )
    records = recorder.finish(result)
    assert result.failure is None
    assert all(row["provenance"]["teacher_type"] == "heuristic_imitation" for row in records)
    assert all(row["provenance"]["teacher_observation"] == "fair" for row in records)
    assert all(row["teacher_action_id"] == row["action_id"] for row in records)
    assert records[0]["provenance"]["agent_spec"] == "ml:fair-greedy"


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"train_start": 10_000}, "arena dev"),
        ({"train_start": 19_990}, "arena heldout"),
        ({"validation_start": 20_499}, "arena heldout"),
        ({"train_start": 24_999}, "arena dev2"),
        ({"validation_start": 29_999}, "arena dev2"),
        ({"validation_start": 40_000}, "train and validation"),
        ({"eval_start": 20_000}, "from 20064"),
        ({"eval_start": 20_450, "eval_games": 64}, "from 20064"),
    ],
)
def test_generation_rejects_used_or_overlapping_seeds(tmp_path, kwargs, message):
    with pytest.raises(ValueError, match=message):
        generate_policy_games(TrainingDataset(tmp_path), **kwargs)
    assert not list(tmp_path.glob("game-*.jsonl"))


def test_generated_games_land_in_their_splits_without_forced_rows(tmp_path):
    dataset = TrainingDataset(tmp_path)
    summary = generate_policy_games(
        dataset, train_games=1, validation_games=1, eval_games=1, max_turns=12, train_stride=2, eval_stride=1,
    )
    for split in ("train", "val", "eval"):
        loaded = dataset.read(split=split, suite_splits=POLICY_SUITE_SPLITS)
        assert len(loaded.records) == summary["splits"][split]["recorded"] > 0
        assert not loaded.rejected_rows and all(len(row["legal_mask"]) > 1 for row in loaded.records)
    assert summary["splits"]["eval"]["first_seed"] == 20_064
    with pytest.raises(ValueError, match="already holds games"):
        generate_policy_games(dataset)
