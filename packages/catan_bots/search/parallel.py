"""Root-parallel SO-ISMCTS for trusted, locally pinned agents."""

from __future__ import annotations

import logging
import multiprocessing as mp
import os
import random
import threading
import weakref
from concurrent.futures import Future, wait
from dataclasses import dataclass
from queue import Queue
from time import perf_counter

from catan_bots import mcts_bot as m
from catan_bots.search.hidden import pool_roots
from catan_engine.actions import Action, action_key
from catan_engine.observation import create_observation

PARALLEL_VERSION = 1
DISPATCH_RESERVE_S = .150
_COLLECT_RESERVE_S = .020
_SPAWN = mp.get_context("spawn")
_SPAWN_LOCK = threading.Lock()
_LOG = logging.getLogger(__name__)


@dataclass
class Edge:
    key: tuple
    action: Action
    visits: int
    value: float
    prior: float
    initial_value: float | None


@dataclass
class Result:
    children: list[Edge]
    visits: int
    value: float
    depth_total: int
    depth_max: int
    stopped_by_deadline: bool


def _run(bot, obs, legal, seed, stop):
    # The parent has already subtracted the agent margin. Install the exact
    # worker stop once, without calling choose_action and subtracting it again.
    decision = m._Decision(legal[0])
    clock = m._SEARCH_DEADLINE.set(stop)
    seat = m._SEARCH_SEAT.set(obs["player_id"])
    options = m._HEURISTIC_OPTIONS.set(bot.heuristic_options)
    try:
        m._check_deadline()
        bot._decide(decision, obs, legal, random.Random(seed), stop is not None)
    except m._DeadlineReached:
        return None
    finally:
        m._HEURISTIC_OPTIONS.reset(options)
        m._SEARCH_SEAT.reset(seat)
        m._SEARCH_DEADLINE.reset(clock)
    root = decision.search_root
    if root is None or not decision.iterations:
        return None
    edges = [Edge(action_key(c.action), c.action, c.visits, c.value, c.prior, c.initial_value)
             for c in root.children]
    return Result(edges, decision.iterations, root.value, decision.depth_total,
                  decision.depth_max, decision.stopped_by_deadline)


def _serve(pipe, spec, manifest):
    import torch
    from catan_eval.agents import create_agent

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    agent = create_agent(spec, allow_local_checkpoints=True)
    if agent.config["manifest"] != manifest:
        raise ValueError("parallel worker checkpoint changed after agent creation")
    with pipe:
        while True:
            try:
                job = pipe.recv()
            except EOFError:
                return
            try:
                result = _run(agent._search_bot, *job)
            except Exception:
                _LOG.exception("ISMCTS worker failed")
                result = None
            pipe.send(result)


def _start(process):
    # Spawn imports catan_bots (and thus Torch/NumPy) before _serve. Set
    # OpenBLAS's startup variable for inheritance and restore the caller's.
    with _SPAWN_LOCK:
        old = os.environ.get("OPENBLAS_NUM_THREADS")
        os.environ["OPENBLAS_NUM_THREADS"] = "1"
        try:
            process.start()
        finally:
            if old is None:
                del os.environ["OPENBLAS_NUM_THREADS"]
            else:
                os.environ["OPENBLAS_NUM_THREADS"] = old


class _Worker:
    """A dedicated pipe per process isolates crashes and late replies.

    One I/O thread owns both ends of a request/response exchange in the
    parent. Even spawn and a blocked pipe write cannot hold up a timed call.
    """

    def __init__(self, spec, manifest):
        self.spec = spec
        self.manifest = manifest
        self.process = None
        self.pipe = None
        self.jobs = Queue()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def submit(self, job):
        future = Future()
        self.jobs.put((future, job))
        return future

    def _loop(self):
        while (entry := self.jobs.get()) is not None:
            future, job = entry
            if not future.set_running_or_notify_cancel():
                continue
            try:
                if self.process is None:
                    self.pipe, remote = _SPAWN.Pipe()
                    with remote:
                        process = _SPAWN.Process(target=_serve, args=(remote, self.spec, self.manifest),
                                                 daemon=True)
                        _start(process)
                        self.process = process
                self.pipe.send(job)
                result = self.pipe.recv()
            except Exception:
                _LOG.exception("ISMCTS worker unavailable")
                self._dispose()
                result = None
            future.set_result(result)
        self._dispose()

    def _dispose(self):
        if self.pipe is not None:
            self.pipe.close()
            self.pipe = None
        if self.process is not None:
            self.process.join(timeout=.5)
            if self.process.is_alive():
                self.process.terminate()
                self.process.join()
            self.process.close()
            self.process = None


def _shutdown(pool, lock):
    with lock:
        for worker in pool:
            worker.jobs.put(None)
    # A lost reply must not block close or interpreter exit indefinitely.
    end = perf_counter() + 1.
    for worker in pool:
        worker.thread.join(timeout=max(0., end - perf_counter()))
        process = worker.process
        if worker.thread.is_alive() and process is not None:
            try:
                process.terminate()
            except (OSError, ValueError):  # the I/O thread already reaped it
                pass
    for worker in pool:
        worker.thread.join()


class ParallelSearch:
    def __init__(self, workers, spec, manifest):
        self.workers = workers
        self.spec = spec
        self.manifest = manifest
        self._lock = threading.Lock()
        self._pool = []
        self._finalizer = weakref.finalize(self, _shutdown, self._pool, self._lock)

    def close(self):
        self._finalizer()

    def search(self, decision, state, seat, legal, rng):
        deadline = m._SEARCH_DEADLINE.get()
        stop = None if deadline is None else deadline - DISPATCH_RESERVE_S
        seed = rng.getrandbits(128)
        # Re-encode the viewer's observation so even caller-added fields and
        # mutable references cannot travel to a child after a timeout.
        obs = create_observation(state, seat)
        with self._lock:
            if not self._finalizer.alive:
                raise RuntimeError("parallel agent is closed")
            if not self._pool:
                for _ in range(self.workers):
                    self._pool.append(_Worker(self.spec, self.manifest))
            futures = [worker.submit((obs, legal, seed + i, stop))
                       for i, worker in enumerate(self._pool)]
        timeout = None if deadline is None else max(0., deadline - _COLLECT_RESERVE_S - perf_counter())
        done, pending = wait(futures, timeout=timeout)
        for future in pending:
            future.cancel()
        # Pool in slot order, including for equal visits and Q. A late
        # response belongs only to its own Future, never the next request.
        results = [f.result() if f in done else None for f in futures]
        decision.worker_iterations = [r.visits if r else None for r in results]
        roots = [r for r in results if r is not None]
        decision.stopped_by_deadline = (any(r.stopped_by_deadline for r in roots)
                                        or bool(pending) or (stop is not None and perf_counter() >= stop))
        if not roots:
            decision.record_policy({m.action_policy_label(decision.fallback): 1.})
            return decision.fallback
        root = pool_roots(state, seat, roots, edge_key=lambda edge: edge.key)
        decision.root = decision.search_root = root
        decision.root_candidates = [(c.action, c.prior) for c in root.children]
        decision.iterations = root.visits
        decision.depth_total = sum(r.depth_total for r in roots)
        decision.depth_max = max(r.depth_max for r in roots)
        decision.record_policy(m._label_distribution([(c.action, c.visits) for c in root.children]))
        return max(root.children, key=lambda c: (c.visits, c.q())).action
