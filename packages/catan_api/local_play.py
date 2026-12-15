"""Server-selected, per-game opponents for local human play."""

from __future__ import annotations

import hashlib
import json
import logging
import os
from functools import lru_cache
from pathlib import Path

from catan_eval import create_agent
from catan_eval.agents import Agent

_LOGGER = logging.getLogger(__name__)
LOCAL_PLAY_VERSION = 1
MANIFEST_SHA256 = "f8061e975af2f71a7835be9be7122550a4770ebf6d43f85f1e7fc91af6647928"
DEFAULT_MANIFEST = Path("data/training/t49/phase2/cycle6/manifest.json")
# Provisional until the post-phase-3 timed panels in docs/EVALUATION.md.
DEFAULT_OPPONENT = "tempered-blend"
DIFFICULTIES = {"quick": 1.5, "standard": 5.0, "deep": 10.0, "expert": 15.0}


def set_inference_threads() -> None:
    """Match the one-thread CPU panels, including on a different request worker."""
    import torch

    if torch.get_num_threads() != 1:
        torch.set_num_threads(1)


def _manifest_path() -> Path:
    return Path(os.environ.get("ALPHAHEX_MANIFEST", DEFAULT_MANIFEST))


def _neural_agent() -> Agent:
    """Only server configuration can supply a path to the trusted registry."""
    path = _manifest_path()
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != MANIFEST_SHA256:
        raise ValueError("unrecognized cycle 6 manifest")
    set_inference_threads()
    # The registry validates both files and their feature and action schemas.
    # Also bind the manifest it actually read to the bytes we just verified.
    agent = create_agent(f"tempered-blend:ckpt={path.as_posix()}", allow_local_checkpoints=True)
    if agent.describe()["config"]["manifest"] != json.loads(raw):
        raise ValueError("manifest changed during load")
    return agent


def pin_opponent(opponent: str = "default", difficulty: str = "standard") -> tuple[Agent, dict]:
    """Resolve once at creation. Keep the local checkpoint path out of public identity."""
    target = DEFAULT_OPPONENT if opponent == "default" else opponent
    reason = None
    if target == "tempered-blend":
        try:
            agent = _neural_agent()
        except FileNotFoundError:
            reason = "checkpoint_missing"
        except PermissionError:
            # An OSError, but a file-access problem, not a missing Torch runtime.
            reason = "checkpoint_unreadable"
        except (ImportError, OSError):
            reason = "inference_unavailable"
        except Exception:
            # Optional Torch libraries and malformed model files can fail in different
            # ways. No exception details or file paths go into a public identity.
            _LOGGER.warning("Failed to load the pinned local NN-MCTS model", exc_info=True)
            reason = "checkpoint_invalid"
        if reason:
            agent = create_agent("heuristic")
    else:
        agent = create_agent(target)
    identity = agent.describe()
    neural = identity["name"] == "tempered-blend"
    return agent, {
        "local_play_version": LOCAL_PLAY_VERSION,
        "default_opponent": DEFAULT_OPPONENT,
        "default_provisional": True,
        "bot": identity["name"],
        "spec": "tempered-blend" if neural else identity["spec"],
        "registry_version": identity["registry_version"],
        "version": f"nn-{MANIFEST_SHA256[:12]}" if neural else identity["name"],
        "model_digest": identity["model_digest"],
        "manifest_sha256": MANIFEST_SHA256 if neural else None,
        "active_model": "neural" if neural else "heuristic",
        "serving_ready": neural,
        "fallback": reason is not None,
        "fallback_reason": reason,
        "difficulty": difficulty,
        "deadline_s": DIFFICULTIES[difficulty],
    }


@lru_cache(maxsize=1)
def _preview(default: str, fingerprint: tuple) -> dict:
    """Cache only public metadata. New games always verify and load fresh agents."""
    return pin_opponent("tempered-blend")[1]


def opponent_version(opponent: str, difficulty: str) -> dict:
    """Reuse a preview across budgets until the manifest or either head changes."""
    target = DEFAULT_OPPONENT if opponent == "default" else opponent
    if target != "tempered-blend":
        return pin_opponent(target, difficulty)[1]
    path = _manifest_path()
    try:
        files = (path, path.with_name("policy.json"), path.with_name("value.json"))
        stamps = tuple((s.st_mtime_ns, s.st_size, s.st_ino) for s in (file.stat() for file in files))
    except (OSError, ValueError):
        # Use the same missing/invalid file handling as a real game.
        return pin_opponent(target, difficulty)[1]
    version = _preview(DEFAULT_OPPONENT, (path.absolute(), MANIFEST_SHA256, stamps))
    if version["fallback"]:
        # A transient inference failure can clear without a change to the model.
        _preview.cache_clear()
    return {**version, "difficulty": difficulty, "deadline_s": DIFFICULTIES[difficulty]}
