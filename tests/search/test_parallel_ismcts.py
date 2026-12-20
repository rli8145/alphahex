import multiprocessing as mp
import random
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing
from time import perf_counter

import pytest
from search_fixtures import trade_heavy_state, winning_road_state

from catan_bots import mcts_bot as m
from catan_bots.search import parallel
from catan_bots.search.hidden import pool_roots
from catan_engine.actions import action_key
from catan_engine.observation import create_observation
from catan_engine.rules import get_legal_actions
from catan_engine.state import initialize_game
from catan_eval.agents import create_agent
from catan_eval.runner import play_game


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
        assert agent.config == dict(default.config, workers=workers, parallel_version=2)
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
    root = pool_roots(state, 0, [parallel.Result([first, other], 3, 2.3, 4, 2, False, [(a, .7), (b, .3)]),
                                 parallel.Result([second], 3, 1., 6, 3, False, [(a, .6)])])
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
    agent.warm()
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
    assert "worker_iterations" not in agent.last_decision_info()


def test_expired_clock_before_dispatch_is_auditable(spec):
    state = trade_heavy_state()
    with closing(trusted(spec + ",workers=2")) as agent:
        agent.choose_action(create_observation(state, 0), get_legal_actions(state), random.Random(3),
                            deadline=perf_counter() - 1)
        info = agent.last_decision_info()
        assert info["parallel_fallback"] and info["stopped_by_deadline"]
        assert "worker_iterations" not in info and not agent._search_bot.parallel._pool


def test_dispatch_privacy_seed_order_margin_and_main_q_choice(spec, monkeypatch):
    state = trade_heavy_state()
    obs = create_observation(state, 0)
    legal = get_legal_actions(state)
    low, high = legal[:2]
    jobs = []

    def submit(worker, job):
        jobs.append(job)
        # Both slots favor low by visits, high by Q. Their priors differ.
        candidates = [(high, .8), (low, .2)] if len(jobs) % 2 else [(low, .6), (high, .4)]
        edges = [parallel.Edge(action_key(a), a, n, v, .5, .5)
                 for a, n, v in ((low, 3, .6), (high, 1, .9))]
        future = Future()
        future.set_result(parallel.Result(edges, 4, 1.5, 6, 3, False, candidates))
        return future

    monkeypatch.setattr(parallel._Worker, "_connect", lambda worker: None)
    monkeypatch.setattr(parallel._Worker, "submit", submit)
    with closing(trusted(spec + ",workers=2,margin_ms=80")) as agent:
        for _ in range(2):
            deadline = perf_counter() + 2
            action = agent.choose_action(dict(obs, _state=state, debug=object()), legal, random.Random(5),
                                         deadline=deadline)
            assert action is high
            info = agent.last_decision_info()
            assert info["worker_iterations"] == [4, 4]
            assert not info["parallel_fallback"] and info["workers_returned"] == 2
            assert info["mean_depth"] == 1.5 and info["max_depth"] == 3
            assert [row["prior"] for row in info["root_child_visits"]] == [.8, .2]
            assert info["policy_distribution"] == m._label_distribution([(low, 3), (high, 1)])
            for view, actions, _, stop in jobs[-2:]:
                assert view == obs and actions == legal
                assert deadline - stop == pytest.approx(.080 + parallel.DISPATCH_RESERVE_S)
        seeds = [job[2] for job in jobs]
        assert seeds[0] != seeds[1] and seeds[:2] == seeds[2:]


def test_no_reply_without_deadline_uses_single_root_shortlist(spec, monkeypatch):
    state = initialize_game(seed=0)
    _, single = choose(trusted(spec), state)
    expected = single["root_child_visits"][0]["action"]
    assert expected != get_legal_actions(state)[0].to_dict()
    monkeypatch.setattr(parallel._Worker, "_connect", lambda worker: None)
    with closing(trusted(spec + ",workers=2")) as agent:
        action, info = choose(agent, state)
        assert action.to_dict() == expected
        assert info["parallel_fallback"] and not info["stopped_by_deadline"]
        assert info["worker_iterations"] == [None, None] and info["workers_returned"] == 0
        assert "deadline_fallback" not in info


def test_deadline_during_static_preview_keeps_edges_and_candidate_policy(spec, monkeypatch):
    state = trade_heavy_state()
    bot = trusted(spec)._search_bot
    evaluate = bot._evaluated_root

    def interrupt(decision, state, seat, candidates, rng):
        evaluate(decision, state, seat, candidates[:1], rng)
        raise m._DeadlineReached

    monkeypatch.setattr(bot, "_evaluated_root", interrupt)
    result = parallel._run(bot, create_observation(state, 0), get_legal_actions(state), 42, perf_counter() + 30)
    assert result.stopped_by_deadline and result.visits == 0
    assert len(result.children) == 1 and result.children[0].initial_value is not None
    assert len(result.candidates) > 1

    def reply(worker, job):
        future = Future()
        future.set_result(result)
        return future

    monkeypatch.setattr(parallel._Worker, "_connect", lambda worker: None)
    monkeypatch.setattr(parallel._Worker, "submit", reply)
    with closing(trusted(spec + ",workers=2")) as agent:
        action, info = choose(agent, state)
        assert action == result.children[0].action
        assert info["stopped_by_deadline"] and not info["parallel_fallback"]
        assert info["worker_iterations"] == [0, 0] and info["workers_returned"] == 2
        assert info["root_coverage"] == 0 and info["mean_depth"] == 0
        assert len(info["root_child_visits"]) == len(result.candidates)
        assert info["policy_distribution"] == m._candidate_label_distribution(result.candidates)


@pytest.mark.slow
def test_cold_fallback_fresh_determinism_and_setup(spec):
    setup = initialize_game(seed=0)
    _, single = choose(trusted(spec), setup)
    state = trade_heavy_state()
    runs = []
    for i in range(2):
        with closing(trusted(spec + ",workers=2,margin_ms=100")) as agent:
            if i == 0:
                # Worker stop precedes dispatch even on a very fast machine.
                action, cold = choose(agent, setup, .24)
                assert cold["parallel_fallback"] and cold["workers_returned"] == 0
                assert cold["stopped_by_deadline"] and not cold["determinize_fallback"]
                assert action.to_dict() == single["root_child_visits"][0]["action"]
            action, info = choose(agent, state)
            assert info["worker_iterations"] == [4, 4]
            assert info["iterations"] == sum(c["visits"] for c in info["root_child_visits"]) == 8
            assert info["max_depth"] >= info["mean_depth"] >= 1
            assert sum(info["policy_distribution"].values()) == pytest.approx(1)
            runs.append((action, info["root_child_visits"], info["policy_distribution"]))
            _, placed = choose(agent, setup)
            assert placed["phase"] == "SETUP_SETTLEMENT" and not placed["parallel_fallback"]
            assert placed["worker_iterations"] == [single["iterations"]] * 2
            assert placed["iterations"] == sum(c["visits"] for c in placed["root_child_visits"])
            assert len(placed["root_child_visits"]) == len(single["root_child_visits"])
            assert 0 < placed["root_coverage"] <= 1
    assert runs[0] == runs[1]


@pytest.mark.slow
def test_warm_first_timed_move_reuse_killed_slot_recovery_and_shutdown(spec):
    state = trade_heavy_state()
    before = {p.pid for p in mp.active_children()}
    with closing(trusted(spec + ",workers=2,margin_ms=150")) as agent:
        pool = agent._search_bot.parallel._pool
        agent.warm()
        pids = [worker.process.pid for worker in pool]
        assert len(set(pids)) == 2
        agent.warm()
        assert agent.last_decision_info() is None
        _, timed = choose(agent, state, 1.5)
        assert timed["workers_returned"] == 2 and timed["stopped_by_deadline"]
        assert not timed["parallel_fallback"]
        assert timed["iterations"] == sum(timed["worker_iterations"]) > 0
        assert [worker.process.pid for worker in pool] == pids
        pool[0].process.kill()
        pool[0].process.join(timeout=5)
        for miss in range(parallel._MISS_LIMIT):
            _, partial = choose(agent, state)
            assert partial["workers_returned"] == 1
            assert partial["worker_iterations"] == [None, 4]
            assert not partial["parallel_fallback"] and partial["iterations"] == 4
            assert partial["workers_restarted"] == ([0] if miss + 1 == parallel._MISS_LIMIT else [])
        _, restored = choose(agent, state)
        assert restored["worker_iterations"] == [4, 4]
        assert pool[0].process.pid != pids[0] and pool[1].process.pid == pids[1]
    agent.close()
    assert all(not w.thread.is_alive() for w in pool)
    assert {p.pid for p in mp.active_children()} <= before


def test_spawn_exception_is_sticky_and_does_not_retry_per_move(spec, monkeypatch):
    attempts = []

    def fail(process):
        attempts.append(process)
        raise ImportError("missing dependency")

    monkeypatch.setattr(parallel, "_start", fail)
    with closing(trusted(spec + ",workers=2")) as agent:
        with pytest.raises(RuntimeError, match="missing dependency"):
            agent.warm()
        for _ in range(parallel._MISS_LIMIT + 1):
            with pytest.raises(RuntimeError, match="missing dependency"):
                choose(agent, trade_heavy_state())
    assert len(attempts) == 2


@pytest.mark.slow
def test_sticky_manifest_failure_raises_in_search_and_warm(spec):
    with closing(trusted(spec + ",workers=2")) as agent:
        pool = agent._search_bot.parallel
        pool.manifest = "changed"
        with pytest.raises(RuntimeError, match="checkpoint changed"):
            choose(agent, trade_heavy_state())
        failed = pool._pool.copy()
        for _ in range(parallel._MISS_LIMIT + 1):
            with pytest.raises(RuntimeError, match="checkpoint changed"):
                choose(agent, trade_heavy_state())
        with pytest.raises(RuntimeError, match="checkpoint changed"):
            agent.warm()
        game = play_game((agent, create_agent("greedy")), seed=0, starting_player=0, max_actions=1)
        assert game.failure.kind == "agent_crash" and "checkpoint changed" in game.failure.message
        assert failed == pool._pool and agent.last_decision_info() is None


@pytest.mark.slow
def test_close_during_spawn_is_bounded(spec, monkeypatch):
    started = threading.Event()
    release = threading.Event()
    start = parallel._start

    def hold_start(process):
        start(process)
        started.set()
        release.wait(timeout=10)

    monkeypatch.setattr(parallel, "_start", hold_start)
    agent = trusted(spec + ",workers=2")
    pool = agent._search_bot.parallel._pool
    with ThreadPoolExecutor(max_workers=1) as executor:
        warming = executor.submit(agent.warm, 30)
        try:
            assert started.wait(timeout=10)
            assert any(w.process is not None and w.process.pid is not None for w in pool)
            begin = perf_counter()
            agent.close()
            assert perf_counter() - begin < 5
        finally:
            release.set()
            agent.close()
        with pytest.raises(RuntimeError, match="closed"):
            warming.result(timeout=10)
    for worker in pool:
        worker.thread.join(timeout=5)
        assert not worker.thread.is_alive() and worker.process is None


@pytest.mark.slow
def test_late_pipe_reply_is_never_used_for_the_next_decision(spec, monkeypatch):
    with closing(trusted(spec + ",workers=2,margin_ms=150")) as agent:
        agent.warm()
        worker = agent._search_bot.parallel._pool[0]
        recv = worker.pipe.recv
        submit = worker.submit
        release = threading.Event()
        replies = []

        def delayed_read():
            # Keep the real MAIN reply unread until SETUP is queued on the same pipe.
            if not replies:
                release.wait(timeout=10)
            replies.append(recv())
            return replies[-1]

        def submit_next(job):
            future = submit(job)
            release.set()
            return future

        monkeypatch.setattr(worker.pipe, "recv", delayed_read)
        try:
            _, first = choose(agent, trade_heavy_state(), 1.5)
            assert first["worker_iterations"][0] is None and first["workers_returned"] == 1
            assert first["stopped_by_deadline"] and first["workers_restarted"] == []
            monkeypatch.setattr(worker, "submit", submit_next)
            _, second = choose(agent, initialize_game(seed=0))
            assert len(replies) == 2 and replies[0].stopped_by_deadline
            assert replies[0].candidates != replies[1].candidates
            assert second["worker_iterations"] == [replies[1].visits] * 2
            assert second["root_child_visits"][0]["action"] == replies[1].candidates[0][0].to_dict()
            assert second["workers_restarted"] == []
        finally:
            release.set()
