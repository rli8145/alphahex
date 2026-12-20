"""Root-parallel SO-ISMCTS for trusted, locally pinned agents."""

from __future__ import annotations

import logging
import multiprocessing as mp
import os
import random
import threading
import weakref
from concurrent.futures import FIRST_EXCEPTION, Future, wait
from copy import copy
from dataclasses import dataclass
from queue import Queue
from time import perf_counter

from catan_bots import mcts_bot as m
from catan_bots.search.hidden import pool_roots
from catan_engine.actions import Action, action_key
from catan_engine.observation import create_observation

PARALLEL_VERSION = 2
_STARTUP_TIMEOUT_S = 120.
_MISS_LIMIT = 2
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
    candidates: list[tuple[Action, float]]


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
        decision.stopped_by_deadline = True
        decision.best_so_far()
    finally:
        m._HEURISTIC_OPTIONS.reset(options)
        m._SEARCH_SEAT.reset(seat)
        m._SEARCH_DEADLINE.reset(clock)
    root = decision.search_root
    if root is None or not root.children:
        return None
    edges = [Edge(action_key(c.action), c.action, c.visits, c.value, c.prior, c.initial_value)
             for c in root.children]
    return Result(edges, decision.iterations, root.value, decision.depth_total,
                  decision.depth_max, decision.stopped_by_deadline, decision.root_candidates)


def _serve(pipe, spec, manifest):
    with pipe:
        try:
            import torch
            from catan_eval.agents import create_agent

            torch.set_num_threads(1)
            torch.set_num_interop_threads(1)
            agent = create_agent(spec, allow_local_checkpoints=True)
            if agent.config["manifest"] != manifest:
                raise ValueError("parallel worker checkpoint changed after agent creation")
        except Exception as exc:
            pipe.send(f"{type(exc).__name__}: {exc}")
            return
        pipe.send("ready")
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
        self.ready = Future()
        self.closed = threading.Event()
        self.misses = 0
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def submit(self, job):
        future = Future()
        self.jobs.put((future, job))
        return future

    def _connect(self):
        self.pipe, remote = _SPAWN.Pipe()
        with remote:
            self.process = _SPAWN.Process(target=_serve, args=(remote, self.spec, self.manifest),
                                          daemon=True)
            _start(self.process)
        if self.closed.is_set():
            self.abort()
            raise RuntimeError("parallel agent is closed")
        if not self.pipe.poll(_STARTUP_TIMEOUT_S):
            raise TimeoutError("worker ready handshake timed out")
        status = self.pipe.recv()
        if status != "ready":
            raise RuntimeError(status)

    def _loop(self):
        try:
            self._connect()
        except Exception as exc:
            # Keep the failure on this slot. Even an import failure before
            # _serve (EOF on the pipe) must fail every subsequent search.
            self.ready.set_exception(RuntimeError(f"ISMCTS startup failed: {type(exc).__name__}: {exc}"))
            self._dispose()
        else:
            self.ready.set_result(None)
        while (entry := self.jobs.get()) is not None:
            future, job = entry
            if not future.set_running_or_notify_cancel():
                continue
            result = None
            if self.ready.exception() is not None:
                future.set_exception(self.ready.exception())
                continue
            if self.pipe is not None and not self.closed.is_set():
                try:
                    self.pipe.send(job)
                    result = self.pipe.recv()
                except Exception:  # include serialization failures on the pipe
                    _LOG.warning("ISMCTS worker disconnected", exc_info=True)
                    self._dispose()
            future.set_result(result)
        self._dispose()

    def stop(self):
        self.closed.set()
        self.jobs.put(None)

    def abort(self, *, kill=False):
        process = self.process
        try:
            if process is not None and process.pid is not None:
                if kill:
                    process.kill()
                else:
                    process.terminate()
        except (OSError, ValueError):  # already reaped by the I/O thread
            pass

    def _dispose(self):
        if self.pipe is not None:
            self.pipe.close()
            self.pipe = None
        process = self.process
        if process is not None:
            if process.pid is not None:
                process.join(timeout=.25)
                if process.is_alive():
                    self.abort()
                    process.join(timeout=.5)
                if process.is_alive():
                    self.abort(kill=True)
                    process.join(timeout=.5)
                if process.is_alive():
                    _LOG.error("could not reap ISMCTS worker %s", process.pid)
                    return
            process.close()
            self.process = None


def _shutdown(pool, retired, lock):
    with lock:
        workers = pool + retired
        for worker in workers:
            worker.stop()
    # Each grace period is shared across K slots, including blocked spawns.
    for grace in (.25, .5, 1.):
        end = perf_counter() + grace
        for worker in workers:
            worker.thread.join(timeout=max(0., end - perf_counter()))
            if worker.thread.is_alive():
                worker.abort(kill=grace >= .5)


class ParallelSearch:
    def __init__(self, workers, spec, manifest):
        self.workers = workers
        self.spec = spec
        self.manifest = manifest
        self._lock = threading.Lock()
        self._pool = []
        self._retired = []
        self._finalizer = weakref.finalize(self, _shutdown, self._pool, self._retired, self._lock)

    def close(self):
        self._finalizer()

    def _ensure_pool(self):
        if not self._finalizer.alive:
            raise RuntimeError("parallel agent is closed")
        if not self._pool and self.workers > 1:
            for _ in range(self.workers):
                self._pool.append(_Worker(self.spec, self.manifest))
        for worker in self._pool:
            if worker.ready.done():
                worker.ready.result()

    def warm(self, timeout=_STARTUP_TIMEOUT_S):
        """Start all slots and wait for verified model loads outside a move clock."""
        with self._lock:
            self._ensure_pool()
            ready = [worker.ready for worker in self._pool]
        done, pending = wait(ready, timeout=timeout, return_when=FIRST_EXCEPTION)
        for future in done:
            future.result()
        if pending:
            raise TimeoutError("parallel worker warm-up timed out")

    def _recover(self, workers, results, pending, futures):
        restarted = []
        with self._lock:
            self._ensure_pool()
            self._retired[:] = [w for w in self._retired if w.thread.is_alive()]
            for i, worker in enumerate(workers):
                if worker is not self._pool[i] or not worker.ready.done():
                    continue  # never recycle a slot that's still loading
                worker.ready.result()
                # A timely empty reply (e.g. too little time to expand)
                # proves the child is responsive. Only replace lost slots.
                missed = futures[i] in pending or worker.pipe is None
                worker.misses = worker.misses + 1 if missed and results[i] is None else 0
                # A closed pipe already proves the child is gone. Restart now.
                if worker.misses >= _MISS_LIMIT or (missed and worker.pipe is None):
                    _LOG.warning("Restarting ISMCTS slot %d after %d misses", i, worker.misses)
                    worker.stop()
                    worker.abort()
                    self._retired.append(worker)
                    self._pool[i] = _Worker(self.spec, self.manifest)
                    restarted.append(i)
        return restarted

    def search(self, decision, state, seat, legal, rng, shortlist):
        deadline = m._SEARCH_DEADLINE.get()
        stop = None if deadline is None else deadline - DISPATCH_RESERVE_S
        # Preserve the original search stream for the parent's K=1 shortlist.
        seed = copy(rng).getrandbits(128)
        obs = create_observation(state, seat)
        with self._lock:
            self._ensure_pool()
            workers = self._pool.copy()
            futures = [worker.submit((obs, legal, seed + i, stop))
                       for i, worker in enumerate(workers)]
        try:
            decision.root_candidates = shortlist()
            decision.fallback = decision.root_candidates[0][0]
        except m._DeadlineReached:
            # Still collect any completed roots and publish a fallback flag.
            decision.stopped_by_deadline = True

        timeout = (_STARTUP_TIMEOUT_S if deadline is None
                   else max(0., deadline - _COLLECT_RESERVE_S - perf_counter()))
        done, pending = wait(futures, timeout=timeout, return_when=FIRST_EXCEPTION)
        for future in pending:
            future.cancel()
        # A late response belongs only to its own Future, never the next request.
        results = [f.result() if f in done else None for f in futures]
        decision.workers_restarted = self._recover(workers, results, pending, futures)
        decision.worker_iterations = [r.visits if r else None for r in results]
        roots = [r for r in results if r is not None]
        decision.stopped_by_deadline |= (any(r.stopped_by_deadline for r in roots)
                                         or (deadline is not None and (bool(pending) or perf_counter() >= stop)))
        if not roots:
            decision.record_policy(m._candidate_label_distribution(decision.root_candidates)
                                   or {m.action_policy_label(decision.fallback): 1.})
            return decision.fallback
        root = pool_roots(state, seat, roots, edge_key=lambda edge: edge.key)
        decision.root = decision.search_root = root
        decision.root_candidates = roots[0].candidates
        decision.iterations = root.visits
        decision.depth_total = sum(r.depth_total for r in roots)
        decision.depth_max = max(r.depth_max for r in roots)
        decision.record_policy(m._root_label_distribution(root.children)
                               or m._candidate_label_distribution(decision.root_candidates))
        return m._final_root_choice(root.children).action
