"""P4.2 fixtures use synthetic records and individual decisions, never game dispatch."""

import gzip
import random
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

pytest.importorskip("torch")

from catan_bots.search import hidden
from catan_engine.actions import ActionType, Phase
from catan_engine.dev_cards import DevCard
from catan_engine.observation import create_observation
from catan_engine.resources import Resource
from catan_engine.rules import get_legal_actions
from catan_engine.state import GameConfig, initialize_game
from catan_eval.arena import ML_SCALE_SEEDS, SUITES
from catan_ml import diagnostic_games as games, p42, p42_contract as c, p42_panels as panels
from catan_ml import cycle_fit, diagnostic_cache, diagnostic_fit, phase2_fit, self_play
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


def recorded_snapshots(actors, *, seed, on_action, max_turns):
    """Feed hand-built positions to the real recorder without simulating a game."""
    state = initialize_game(GameConfig(friendly_robber=False), seed=3)
    state.setup_step, state.turn_number = 8, 10
    state.players[0].resources[Resource.LUMBER] = 4
    state.players[1].resources[Resource.WOOL] = 1
    tile = next(h for h in state.board.hex_ids if h != state.board.robber_hex_id)
    state.players[1].settlements.add(state.board.get_nodes_for_hex(tile)[0])
    state.players[1].settlements_remaining -= 1
    decisions = []
    # Cover the end-turn boundary, both discard perspectives, both successor
    # rankings and the production probe at position eight.
    for phase in (Phase.MAIN, Phase.ROLL, Phase.DISCARD, Phase.MOVE_ROBBER, Phase.STEAL,
                  Phase.MAIN, Phase.ROLL, Phase.MAIN, Phase.ROLL):
        view = state.clone()
        view.phase, view.current_player = phase, int(phase == Phase.ROLL)
        if phase == Phase.DISCARD:
            view.players[0].resources[Resource.LUMBER] = 10
            view.pending_discards, view.pending_robber_player = {0}, 0
        if phase == Phase.STEAL:
            view.legal_steal_targets = [1]
        legal = get_legal_actions(view)
        action = next((a for a in legal if a.type == ActionType.END_TURN), legal[0])
        visits = {canonical_action_id(action): 3} if phase == Phase.MAIN else {}
        mode = "full" if visits else "cheap" if phase == Phase.MOVE_ROBBER else "shortcut"
        on_action(view, action, dict(search=mode, teacher_observation="fair", root_visits=visits,
                                     target_budget={"iterations": 3 if visits else int(mode == "cheap")}))
        decisions.append(SimpleNamespace(seat=view.current_player, phase=phase))
    return SimpleNamespace(failure=None, seed=seed, winner=0, truncated=False, decisions=decisions,
                           agents=[a.describe() for a in actors], agent_observation_only=[None, None])


def test_recorded_corpus_through_fit_and_hidden_probe(plan, monkeypatch):
    # Shrink the allocation at its source. Keep the real count and support checks.
    monkeypatch.setattr(p42, "TRAIN_GAMES", 1)
    monkeypatch.setattr(p42, "OFFLINE_GAMES", 1)
    plan["blocks"] = p42.blocks(10, 0)
    name = phase2_fit.corpus_name(plan, 10)
    root = games.folder(name)
    self_play.atomic(root / "plan.json", encode(plan))
    cfg = games.config(name)
    actor = ScaleActor(cfg["teacher"])
    monkeypatch.setattr(self_play, "play_game", recorded_snapshots)
    pins = {}
    for split, (seed, _) in cfg["blocks"].items():
        game, _ = self_play._collect(recorder(cfg, split, seed), [actor, actor], 300)
        path = root / "games" / f"{seed}.json.gz"
        self_play.atomic(path, gzip.compress(encode(game)))
        pins[str(seed)] = digest(path)
    corpus = games.Corpus(version=games.CORPUS_VERSION, name=name, revision=plan["sha"], workers=plan["gen_workers"],
                          teacher=cfg["teacher"], blocks=cfg["blocks"], seconds=1., games=pins)
    self_play.atomic(root / "corpus.json", encode(corpus))
    for module in (games, p42):
        monkeypatch.setattr(module, "_engine_git_info", lambda: (plan["sha"], False))
    monkeypatch.setattr(games, "ProcessPoolExecutor", lambda *_: pytest.fail("attempted generation"))
    for module in (diagnostic_cache, phase2_fit):
        monkeypatch.setattr(module, "ProcessPoolExecutor", lambda *_: nullcontext(SimpleNamespace(map=map)))

    # Skip optimization alone. fit_head still reads all chunks, writes each
    # checkpoint, reloads it and evaluates both heads on the offline split.
    curve = [dict(epoch=1, validation_loss=1.)]
    monkeypatch.setattr(diagnostic_fit, "fit_value", lambda train, val, **kw:
                        (ObservationValueNetwork(32, train.features.shape[1]), curve))
    monkeypatch.setattr(diagnostic_fit, "fit_policy", lambda kind, train, val, **kw:
                        (PolicyNetwork(kind, 64), curve))
    choose = hidden.HiddenBot.choose_action
    searches = []

    def tiny_search(bot, observation, legal, rng):
        searches.append((bot.option, observation["phase"]))
        bot.iterations = bot.rollout_depth = 1
        return choose(bot, observation, legal, rng)

    monkeypatch.setattr(hidden.HiddenBot, "choose_action", tiny_search)
    monkeypatch.setattr(cycle_fit, "play_game", lambda *a, **kw: SimpleNamespace(
        failure=None, truncated=False, winner=kw["from_observation"]["player_id"]))
    p42.train(root, plan, "fit")
    fit = p42.verify_fit(root, plan)
    assert fit["version"] == 5 and fit["dataset"]["teacher"] == actor.describe()
    assert fit["dataset"]["train"]["values"] == 18 and fit["dataset"]["train"]["policies"] == 3
    assert fit["offline"]["leaves"]["positions"] == 3
    assert searches == [("ismcts-v1", "MAIN")] * 3
    fit["version"] = 4
    (root / "fit.json").write_bytes(encode(fit))
    with pytest.raises(ValueError, match="mismatched fit"):
        p42.verify_fit(root, plan)


def test_disjoint_allocations():
    used = set(range(25000, 27230)) | set(range(27300, 27924)) | set(range(28000, 30000))
    # Only these closed T4.9 reservations are released. In particular the
    # cycle 9 time comparison at 25800–25817 stays off limits.
    used.difference_update(range(25682, 25766), range(25836, 25962))
    used |= set(range(20000, 21238)) | set(range(24000, 25000))
    for i, n in enumerate(c.CYCLES):
        blocks = p42.blocks(n, i)
        dev = [27230, 27248, 25682, 25724, 25836, 25878, 25920][i]
        size = 12 if n <= 11 else 36
        assert blocks["qualifier"] == [dev, size] and blocks["deployment"] == [dev + size, 6]
        assert [blocks[k][1] for k in ("train", "val", "eval")] == [3000, 240, 240]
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
