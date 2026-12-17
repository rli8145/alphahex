"""P4.2 fixtures use synthetic records and individual decisions, never game dispatch."""

import random
from types import SimpleNamespace

import pytest

pytest.importorskip("torch")

from catan_bots.search import hidden
from catan_engine.actions import Phase
from catan_engine.dev_cards import DevCard
from catan_engine.observation import create_observation
from catan_engine.resources import Resource
from catan_engine.rules import get_legal_actions
from catan_engine.state import GameConfig, initialize_game
from catan_eval.arena import ML_SCALE_SEEDS, SUITES
from catan_ml import diagnostic_games as games, p42, p42_contract as c, p42_panels as panels
from catan_ml import phase2_fit
from catan_ml.leaf import digest, save_models, schema
from catan_ml.observation_value import ObservationValueNetwork
from catan_ml.policy_model import PolicyNetwork
from catan_ml.policy_samples import policy_sample
from catan_ml.recording import TrainingRecorder
from catan_ml.scale_data import ScaleActor, recorder, seeds
from catan_ml.schema import canonical_action_id
from catan_ml.self_play import encode


def weights(root):
    save_models(root, PolicyNetwork("scorer", 64), ObservationValueNetwork(32, len(schema()["names"])), {})
    return p42.model(root, digest(root / "manifest.json"))


@pytest.fixture
def plan(tmp_path, monkeypatch):
    monkeypatch.setattr(c, "ROOT", tmp_path / "p42")
    monkeypatch.setattr(p42.prior, "T49", tmp_path / "t49")
    champion = weights(p42.prior.T49 / "phase2/cycle6")
    monkeypatch.setattr(games, "CHAMPION_PIN", champion["manifest_sha256"])
    return p42.make_plan(10, [], {}, "abc", 1)


def test_teacher_and_symmetric_gates(plan, tmp_path):
    actor = ScaleActor(plan["teacher"])
    assert plan["incumbent"] == plan["teacher"]["spec"]
    assert actor.describe()["config"]["source"]["config"]["hidden"] == "ismcts-v1"
    assert all(isinstance(bot, hidden.HiddenBot) and bot.option == "ismcts-v1" for bot in actor.bots.values())
    assert [(b.iterations, b.rollout_depth, b.branch_limit, b.leaf_weight)
            for b in actor.bots.values()] == [(90, 6, 9, .5), (1, 1, 4, .5)]
    with pytest.raises(ValueError, match="promoted"):
        ScaleActor(dict(plan["teacher"], spec=plan["incumbent"].replace("ismcts", "ensemble")))
    old = ScaleActor(dict(plan["teacher"], spec=plan["incumbent"].split(",")[0]))
    assert old.describe()["spec"] == "ml:scale-v1"
    assert actor.describe()["model_digest"] != old.describe()["model_digest"]
    challenger = weights(tmp_path / "challenger")
    for stage, deadline, margin in (("qualifier", 5, 500), ("confirmation", 10, 750), ("deployment", 15, 1000)):
        panel = panels.settings(plan, challenger, stage)
        assert (panel["deadline_s"], panel["margin_ms"]) == (deadline, margin)
        assert all(a["config"]["hidden"] == "ismcts-v1" and a["config"]["margin_ms"] == margin
                   for a in panel["agents"])


def test_is_root_visits_and_fair_record_across_hidden_worlds(plan, monkeypatch):
    # One fixed-work decision twice. No environment steps or self-play.
    actor = ScaleActor(dict(plan["teacher"], full=5, depth=1))
    bot = actor.bots["full"]
    iteration = bot._iteration
    traversals = []

    def observe(tree, world, *args):
        traversals.append((tree.bandit, tuple(world.dev_card_deck)))
        return iteration(tree, world, *args)

    monkeypatch.setattr(bot, "_iteration", observe)
    records = []
    for card in (DevCard.KNIGHT, DevCard.VICTORY_POINT):
        state = initialize_game(GameConfig(starting_player=0), seed=3)
        state.phase, state.turn_number, state.setup_step = Phase.MAIN, 10, 8
        state.players[0].resources[Resource.LUMBER] = 4
        state.players[1].dev_cards[card] = 1
        state.dev_card_deck.remove(card)
        if records:
            state.dev_card_deck.reverse()
        obs = create_observation(state, 0)
        legal = get_legal_actions(state)
        traversals.clear()
        action = actor.choose_action(obs, legal, random.Random(1))
        root = bot.last_search_root
        assert len(traversals) == root.visits == 5 and all(r is root for r, _ in traversals)
        assert len({deck for _, deck in traversals}) > 1
        rec = TrainingRecorder(game_id="fixture", seed=3, board_suite="fixture")
        rec.on_action(state, action, actor.last_decision_info())
        result = SimpleNamespace(failure=None, seed=3, winner=0, truncated=False, agents=[actor.describe()],
                                 decisions=[SimpleNamespace(seat=0, phase=state.phase)], agent_observation_only=[None])
        row, = rec.finish(result)
        assert row["visit_counts"] == {canonical_action_id(e.action): e.visits for e in root.children if e.visits}
        sample = policy_sample(row)
        assert sample.target.tolist() == pytest.approx([row["visit_counts"].get(k, 0) / root.visits
                                                        for k in row["legal_mask"]])
        assert row["provenance"]["teacher_observation"] == "fair"
        assert "hidden=ismcts-v1" in row["provenance"]["agent_spec"]
        assert row["observation"] == obs and obs["opponent_dev_card_count"] == 1
        assert row["outcome"] == 1
        records.append(encode(row))
    assert records[0] == records[1]
    actor.choose_action(obs, legal, random.Random(2))
    assert actor.last_decision_info()["search"] == "cheap"
    assert not actor.last_decision_info()["root_visits"]


def test_new_corpus_and_replay_window(plan):
    name = phase2_fit.corpus_name(plan, 10)
    assert name == "p42-cycle10"
    root = games.folder(name)
    root.mkdir(parents=True)
    (root / "plan.json").write_bytes(encode(plan))
    cfg = games.config(name)
    assert list(cfg["blocks"]) == ["train", "val", "eval"]
    assert cfg["teacher"] == plan["teacher"]
    recorder(cfg, "train", 4000000)
    with pytest.raises(ValueError, match="outside"):
        recorder(cfg, "eval", 4000000)
    assert phase2_fit.cycle_settings(plan, "policy")["patience"] == 15
    assert plan["replay_cycles"] == [10]
    history = [dict(champion={"spec": "new", "manifest_sha256": "pin"}, consecutive_retains=0,
                    confirmation="receipt")] * 2
    next_plan = p42.make_plan(12, history, {}, "abc", 1)
    assert next_plan["incumbent"] == "new" and next_plan["replay_cycles"] == [11, 12]
    history[-1]["consecutive_retains"] = 3
    with pytest.raises(ValueError, match="stopped"):
        p42.make_plan(12, history, {}, "abc", 1)


def test_disjoint_allocations():
    used = set(range(25000, 27230)) | set(range(27300, 27924)) | set(range(28000, 30000))
    used |= set(range(20000, 21238)) | set(range(24000, 25000))
    for i, n in enumerate(c.CYCLES):
        blocks = p42.blocks(n, i)
        for name, (start, count) in blocks.items():
            block = seeds({"blocks": blocks}, name)
            assert used.isdisjoint(block)
            used.update(block)
            if name in ("qualifier", "deployment"):
                assert set(block) <= set(SUITES["dev2"])
            elif name == "confirmation":
                assert set(block) <= set(SUITES["heldout2"]) and count == 123
                assert start == 21238 + 123*i
            else:
                assert block.start in c.TRAINING and block[-1] in c.TRAINING and start >= ML_SCALE_SEEDS.stop
                assert all(set(suite).isdisjoint(block) for suite in SUITES.values())
    assert p42.blocks(12, 0)["confirmation"] == [21238, 123]
    with pytest.raises(ValueError):
        p42.blocks(17, 7)
