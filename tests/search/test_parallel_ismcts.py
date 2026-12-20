import multiprocessing as mp
import random
from concurrent.futures import Future
from time import perf_counter

import pytest
from search_fixtures import trade_heavy_state, winning_road_state

from catan_bots import mcts_bot as m
from catan_bots.search import parallel
from catan_bots.search.hidden import pool_roots
from catan_engine.actions import action_key
from catan_engine.observation import create_observation
from catan_engine.rules import get_legal_actions
from catan_eval.agents import create_agent


@pytest.fixture
def spec(tmp_path):
    pytest.importorskip("torch")
    from catan_ml.leaf import save_models, schema
    from catan_ml.observation_value import ObservationValueNetwork
    from catan_ml.policy_model import PolicyNetwork

    save_models(tmp_path, PolicyNetwork("scorer", 4), ObservationValueNetwork(4, len(schema()["names"])), {})
    return f"tempered-blend:ckpt={tmp_path / 'manifest.json'},hidden=ismcts-v1"


def trusted(spec):
    return create_agent(spec, allow_local_checkpoints=True)


@pytest.mark.parametrize("workers", ["", "0", "-1", "+2", "1.5", "02", "13", "100", "２", "2,workers=1"])
def test_workers_rejects_invalid_counts(workers):
    with pytest.raises(ValueError):
        trusted(f"tempered-blend:ckpt=test,hidden=ismcts-v1,workers={workers}")


@pytest.mark.parametrize("prefix", ["tempered-blend:ckpt=test", "tempered-blend:ckpt=test,hidden=ensemble-v1",
                                    "cycle-blend:ckpt=test,hidden=ismcts-v1", "mcts:margin_ms=100"])
def test_workers_requires_trusted_ismcts(prefix):
    with pytest.raises(ValueError):
        trusted(prefix + ",workers=2")


def test_identity(spec):
    with pytest.raises(ValueError):
        create_agent(spec + ",workers=2")
    default = trusted(spec + ",margin_ms=50")
    digests = {default.describe()["model_digest"]}
    for workers in (1, 2, 12):
        agent = trusted(spec + f",workers={workers},margin_ms=50")
        assert agent.config == dict(default.config, workers=workers, parallel_version=1)
        assert trusted(agent.describe()["spec"]).describe() == agent.describe()
        digests.add(agent.describe()["model_digest"])
    assert len(digests) == 4


def test_no_workers_keeps_original_v8_digest(monkeypatch):
    pytest.importorskip("torch")
    from catan_ml import leaf

    bot = m.MCTSBot(use_value_network=False, weights=m.DEFAULT_WEIGHTS)
    monkeypatch.setattr(leaf, "load_search", lambda *args: (bot, {}))
    agent = trusted("tempered-blend:ckpt=test,hidden=ismcts-v1")
    assert agent.describe()["model_digest"] == "edaee31e85e88dc6d3870c7fc950a52c972b43bb900edf2dc35f554ef7375d16"


def test_pool_sums_simulations_but_counts_one_preview():
    state = trade_heavy_state()
    a, b = get_legal_actions(state)[:2]
    first = parallel.Edge(action_key(a), a, 2, 1.5, .7, .4)
    other = parallel.Edge(action_key(b), b, 1, .8, .3, .5)
    second = parallel.Edge(action_key(a), a, 3, 1., .6, .9)
    root = pool_roots(state, 0, [parallel.Result([first, other], 3, 2.3, 4, 2, False),
                                 parallel.Result([second], 3, 1., 6, 3, False)])
    assert root.visits == 6 and root.value == pytest.approx(3.3)
    assert [c.visits for c in root.children] == [5, 1]
    assert root.children[0].q() == pytest.approx(2.9 / 6)
    assert root.children[0].prior == .7


def choose(agent, state, seconds=None):
    legal = get_legal_actions(state)
    obs = create_observation(state, state.current_player)
    rng = random.Random(42)
    original = rng.getstate()
    deadline = None if seconds is None else perf_counter() + seconds
    action = agent.choose_action(obs, legal, rng, deadline=deadline)
    if deadline is not None:
        assert perf_counter() < deadline
    assert rng.getstate() == original
    assert any(a is action for a in legal)
    return action, agent.last_decision_info()


def test_one_worker_is_exactly_single_root(spec):
    state = trade_heavy_state()
    action, info = choose(trusted(spec), state)
    agent = trusted(spec + ",workers=1")
    selected, single = choose(agent, state)
    assert selected == action and single["root_child_visits"] == info["root_child_visits"]
    assert single["worker_iterations"] == [info["iterations"]]
    assert single["workers_returned"] == 1 and "workers_returned" not in info
    assert not agent._search_bot.parallel._pool


def test_shortcuts_skip_pool(spec, monkeypatch):
    agent = trusted(spec + ",workers=2")
    state, _ = winning_road_state()
    assert choose(agent, state)[1]["proven_win"]
    monkeypatch.setattr(m, "_determinized_world", lambda *args: None)
    assert choose(agent, state)[1]["determinize_fallback"]
    assert not agent._search_bot.parallel._pool


def test_dispatch_privacy_seed_order_margin_and_visit_choice(spec, monkeypatch):
    state = trade_heavy_state()
    obs = create_observation(state, 0)
    legal = get_legal_actions(state)
    low, high = legal[:2]
    jobs = []

    def submit(worker, job):
        jobs.append(job)
        # Q favors high. Pooled visits favor low, including when an
        # unresponsive slot times out before the parent collection cutoff.
        future = Future()
        if len(jobs) % 2 == 0:
            edges = [parallel.Edge(action_key(a), a, n, v, .5, None)
                     for a, n, v in ((low, 3, .6), (high, 1, .9))]
            future.set_result(parallel.Result(edges, 4, 1.5, 6, 3, False))
        return future

    monkeypatch.setattr(parallel._Worker, "submit", submit)
    agent = trusted(spec + ",workers=2,margin_ms=80")
    try:
        for _ in range(2):
            deadline = perf_counter() + .3
            action = agent.choose_action(dict(obs, _state=state, debug=object()), legal, random.Random(5),
                                         deadline=deadline)
            assert action is low
            info = agent.last_decision_info()
            assert info["worker_iterations"] == [None, 4]
            assert info["stopped_by_deadline"] and info["workers_returned"] == 1
            assert info["mean_depth"] == 1.5 and info["max_depth"] == 3
            assert info["policy_distribution"] == m._label_distribution([(low, 3), (high, 1)])
            for view, actions, _, stop in jobs[-2:]:
                assert view == obs and actions == legal
                assert deadline - stop == pytest.approx(.080 + parallel.DISPATCH_RESERVE_S)
        seeds = [job[2] for job in jobs]
        assert seeds[0] != seeds[1] and seeds[:2] == seeds[2:]
    finally:
        agent.close()


@pytest.mark.slow
def test_spawn_reuse_determinism_deadlines_failure_and_shutdown(spec):
    state = trade_heavy_state()
    agent = trusted(spec + ",workers=2,margin_ms=60")
    pool = agent._search_bot.parallel._pool
    before = {p.pid for p in mp.active_children()}
    try:
        action, cold = choose(agent, state, .15)
        assert cold["deadline_fallback"] and cold["workers_returned"] == 0
        assert not cold["determinize_fallback"] and action == get_legal_actions(state)[0]
        first, info = choose(agent, state)
        assert info["workers_returned"] == 2 and info["worker_iterations"] == [4, 4]
        assert info["iterations"] == sum(c["visits"] for c in info["root_child_visits"]) == 8
        assert info["max_depth"] >= info["mean_depth"] >= 1
        assert sum(info["policy_distribution"].values()) == pytest.approx(1)
        pids = [worker.process.pid for worker in pool]
        assert len(set(pids)) == 2
        second, repeat = choose(agent, state)
        assert first == second
        assert info["root_child_visits"] == repeat["root_child_visits"]
        assert [worker.process.pid for worker in pool] == pids
        _, timed = choose(agent, state, .8)
        assert timed["workers_returned"] == 2 and timed["stopped_by_deadline"]
        assert timed["iterations"] == sum(timed["worker_iterations"]) > 0
        pool[0].process.kill()
        pool[0].process.join()
        _, partial = choose(agent, state)
        assert partial["workers_returned"] == 1
        assert partial["worker_iterations"] == [None, 4]
        assert not partial["deadline_fallback"] and partial["iterations"] == 4
    finally:
        agent.close()
        agent.close()
    assert all(not w.thread.is_alive() for w in pool)
    assert {p.pid for p in mp.active_children()} <= before
