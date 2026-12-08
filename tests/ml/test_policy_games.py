import random

import pytest

from catan_engine.dev_cards import DevCard
from catan_engine.observation import create_observation
from catan_engine.rules import get_legal_actions
from catan_engine.state import GameConfig
from catan_eval.runner import play_game
from catan_ml.dataset import TrainingDataset
from catan_ml.policy_games import POLICY_SUITE_SPLITS, FairGreedyTeacher, generate_policy_games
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
        for world, view in zip(worlds, views, strict=True):
            teacher = FairGreedyTeacher()
            chosen = teacher.choose_action({**view, "_state": world}, legal, random.Random(checked))
            assert teacher.last_decision_info() == {
                "teacher_observation": "fair", "teacher_action_id": canonical_action_id(chosen),
            }
            choices.append(canonical_action_id(chosen))
        assert choices[0] == choices[1]
        checked += 1

    play_game(
        (FairGreedyTeacher(), FairGreedyTeacher()), seed=40_001, config=GameConfig(target_vp=6),
        max_actions=120, on_action=compare,
    )
    assert checked > 20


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
