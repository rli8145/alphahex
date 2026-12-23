"""Trusted local arena adapter. No external Python packages enter the referee."""

from __future__ import annotations

import json
import os
from pathlib import Path
from queue import Empty, Queue
import re
import subprocess
import threading
from time import perf_counter
import weakref

from catan_eval.agents import AgentSpec, _RegisteredAgent
from catan_eval.bridge import (
    BRIDGE_VERSION, CORE_VERSION, PLAYER_REVISION, PROTOCOL_VERSION, decode, position, resolve, robber_targets,
)

SHIM = Path(__file__).resolve().parents[2] / "tools" / "eval" / "catanatron_shim.py"
PLAYER_DIGEST = "e41d402e42870fee1342f21777a7faa6c9526b4b73b05c5eeb4b5f07357f47b9"


def _exchange(process, requests, replies):
    # Keep BOTH directions off the clock thread. A stalled pipe write must
    # obey the same deadline as a slow search. First line is the handshake.
    try:
        while line := process.stdout.readline():
            replies.put(json.loads(line))
            request = requests.get()
            if request is None:
                return
            process.stdin.write(json.dumps(request, allow_nan=False) + "\n")
            process.stdin.flush()
    except Exception as exc:
        replies.put({"error": str(exc)})
    finally:
        replies.put({"error": "shim exited, check CATANATRON_PYTHON and external installation"})
        process.stdin.close()
        process.stdout.close()
        process.wait()


def _stop(process, requests):
    requests.put(None)
    if process.poll() is None:
        process.kill()


class Pipe:
    """One request in flight. Retire both queues on timeout to prevent stale replies."""

    def __init__(self, python):
        self.python = python
        self.stop = None
        self.ready = False

    def close(self):
        if self.stop:
            self.stop()
        self.stop = None
        self.ready = False

    def _read(self, deadline):
        try:
            reply = self.replies.get(timeout=max(0, deadline - perf_counter()))
        except Empty:
            raise TimeoutError("Catanatron deadline") from None
        if "error" in reply:
            raise RuntimeError(reply["error"])
        if reply.get("protocol") != PROTOCOL_VERSION:
            raise ValueError("unsupported shim response")
        return reply

    def warm(self, deadline):
        if self.ready:
            return
        if self.stop is None:
            # Not -I: that ignores PYTHONHASHSEED, and upstream iterates sets of
            # strings, so replies would vary per process. Use an explicit minimal
            # environment instead, with no user site and no script dir on sys.path.
            env = {"PYTHONHASHSEED": "0"}
            env.update({k: os.environ[k] for k in ("SYSTEMROOT",) if k in os.environ})
            process = subprocess.Popen(
                [self.python, "-s", "-P", "-u", str(SHIM)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                text=True, encoding="utf-8", env=env, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            self.requests, self.replies = Queue(), Queue()
            self.stop = weakref.finalize(self, _stop, process, self.requests)
            threading.Thread(target=_exchange, args=(process, self.requests, self.replies), daemon=True).start()
        try:
            hello = self._read(deadline)
        except TimeoutError:
            # A cold restart may span more than one short decision window.
            raise
        except Exception:
            self.close()
            raise
        versions = (hello.get("core"), hello.get("features"), hello.get("players"))
        if versions != (CORE_VERSION, CORE_VERSION, PLAYER_DIGEST):
            self.close()
            raise ValueError("wrong Catanatron core, features or player revision")
        self.ready = True

    def request(self, data, deadline=None):
        limit = deadline if deadline is not None else perf_counter() + 120
        if perf_counter() >= limit:
            raise TimeoutError("budget exhausted before dispatch")
        self.warm(limit)
        self.requests.put({"protocol": PROTOCOL_VERSION, **data, "deadline": deadline})
        try:
            return self._read(limit)
        except Exception:
            self.close()
            raise


class BridgeAgent(_RegisteredAgent):
    """Use the registered agent's per-thread snapshots and observation-only runner path."""

    def __init__(self, spec: str, parsed: AgentSpec):
        player = parsed.options.get("player")
        depth = parsed.options.get("depth", "2")
        if (player not in ("alphabeta", "value") or parsed.options.keys() - {"depth", "player"}
                or not re.fullmatch("[1-9][0-9]?", depth) or (player == "value" and "depth" in parsed.options)):
            raise ValueError("expected catanatron:player=alphabeta[,depth=1..99] or catanatron:player=value")
        python = os.environ.get("CATANATRON_PYTHON")
        if not python or not Path(python).is_file():
            raise ValueError("set CATANATRON_PYTHON to the dedicated venv interpreter")
        settings = {
            "bridge_version": BRIDGE_VERSION, "protocol_version": PROTOCOL_VERSION,
            "catanatron": CORE_VERSION, "player_revision": PLAYER_REVISION, "player": player,
            "depth": int(depth) if player == "alphabeta" else None,
        }
        self.pipe = Pipe(python)
        super().__init__(parsed.name, spec, str(parsed), settings, self.pipe.request)

    def warm(self, timeout=120.):
        with self._serial:
            self.pipe.warm(perf_counter() + timeout)

    def reset(self, seat):
        super().reset(seat)
        self.warm()

    def close(self):
        with self._serial:
            self.pipe.close()

    def choose_action(self, observation, legal_actions, rng, *, deadline=None):
        info = {"bridge_version": BRIDGE_VERSION, "bridge_substitution": False}
        self._store(info, None)
        # Native robber moves include the one possible victim. The referee
        # splits off this forced step and owns the actual chance outcome.
        if observation.get("phase") == "STEAL":
            return legal_actions[0]
        limit = None if deadline is None else deadline - .005
        try:
            if limit is not None and perf_counter() >= limit:
                raise TimeoutError("no budget")
            payload = {"position": position(observation, rng), "player": self._config["player"],
                       "depth": self._config["depth"], "robber": robber_targets(legal_actions)}
            if not self._serial.acquire(timeout=-1 if limit is None else max(0, limit - perf_counter())):
                raise TimeoutError("bridge busy")
            try:
                reply = self._choose(payload, limit)
            finally:
                self._serial.release()
            if reply.get("no_native_road"):
                info.update(bridge_substitution=True, bridge_reason="no_native_road")
                return legal_actions[0]
            choice = decode(reply["move"], observation["player_id"], observation["phase"])
            action, reason = resolve(choice, legal_actions)
            if reason:
                info.update(bridge_substitution=True, bridge_reason=reason, bridge_choice=choice.to_dict())
            return action
        except TimeoutError:
            info.update(bridge_substitution=True, bridge_reason="deadline", stopped_by_deadline=True)
        except Exception as exc:
            info.update(bridge_substitution=True, bridge_reason="translation",
                        bridge_error=f"{type(exc).__name__}: {exc}")
            if "search budget exhausted" in str(exc):
                info.update(bridge_reason="deadline", stopped_by_deadline=True)
        return legal_actions[0]
