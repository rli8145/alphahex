"""Fair randomized-cap actors and atomic, two-perspective T4.1 game envelopes."""

import gzip
import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from catan_bots.mcts_bot import DEFAULT_WEIGHTS
from catan_engine.actions import Action
from catan_engine.observation import create_observation, observation_from_dict
from catan_eval.agents import AGENT_REGISTRY_VERSION, create_agent
from catan_eval.runner import play_game

from ._validation import load_json, validate_record, validate_shard
from .cycle_contract import SEEDS, SELF_PLAY_VERSION, Position, SelfPlayGame
from .recording import TrainingRecorder
from .schema import TRAINING_DATA_VERSION, canonical_action_id

FULL_RATE = 0.25


def atomic(path: Path, data: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    with temp.open("wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


def encode(data):
    return json.dumps(data, separators=(",", ":"), allow_nan=False, sort_keys=True).encode()


def root_visits(info):
    visits = {}
    for entry in info.get("root_child_visits", []):
        key = canonical_action_id(Action.from_dict(entry["action"]))
        if entry["visits"]:
            visits[key] = visits.get(key, 0) + entry["visits"]
    if sum(visits.values()) != info["iterations"]:
        raise ValueError("missing search visits")
    return visits


class Actor:
    """Only agent RNG drives the cap draw. Keep the phase-specific budget boosts."""

    def __init__(self):
        self.bots = {
            mode: create_agent(f"heuristic:it={cap},d=1,b=4", weights=DEFAULT_WEIGHTS)
            for mode, cap in (("full", 12), ("cheap", 1))
        }

    def describe(self):
        config = {"rate": FULL_RATE, "version": SELF_PLAY_VERSION,
                  "actors": {k: v.describe() for k, v in self.bots.items()}}
        return dict(name="self-play", spec="ml:self-play-v1", config=config,
                    registry_version=AGENT_REGISTRY_VERSION, model_digest=hashlib.sha256(encode(config)).hexdigest())

    def choose_action(self, observation, legal, rng):
        mode = "full" if len(legal) > 1 and rng.random() < FULL_RATE else "cheap"
        bot = self.bots[mode]
        action = bot.choose_action(observation, legal, rng)
        info = bot.last_decision_info()
        if info["determinize_fallback"]:
            raise ValueError("failed determinization")
        visits = root_visits(info)
        self.info = dict(search=mode if visits else "shortcut", teacher_observation="fair",
                         root_visits=visits if mode == "full" else {},
                         target_budget={"iterations": info["iterations"]})
        return action

    def last_decision_info(self):
        return self.info


def recorder(split, seed):
    if seed not in SEEDS[split]:
        raise ValueError("wrong split")
    return TrainingRecorder(game_id=f"cycle1-{seed}", seed=seed, board_suite=f"cycle1-{split}")


def collect(split, seed, max_turns=300):
    return _collect(recorder(split, seed), [Actor(), Actor()], max_turns)[0]


def _collect(rows, actors, max_turns):
    """Share the recorder path with profiling without widening the cycle seed allowlist."""
    others = []

    def observe(state, action, info):
        rows.on_action(state, action, info)
        others.append((create_observation(state, 1 - state.current_player), info["search"]))

    result = play_game(actors, seed=rows.game["seeds"]["runner_seed"], max_turns=max_turns, on_action=observe)
    if result.failure:
        raise ValueError(str(result.failure))
    positions = [
        Position(chooser=row, other=obs, search=mode)
        for row, (obs, mode) in zip(rows.finish(result), others, strict=True)
    ]
    header = dict(version=TRAINING_DATA_VERSION, game=rows.game, written_at_ns=time.time_ns(),
                  record_count=len(positions), winner=result.winner, truncated=result.truncated)
    return SelfPlayGame(version=SELF_PLAY_VERSION, positions=positions, header=header), result


def validate(game, split, seed):
    return _validate(game, recorder(split, seed).game, Actor().describe())


def _validate(game, expected_game, identity):
    if (game.keys() != SelfPlayGame.__required_keys__ or type(game["version"]) is not int
            or game["version"] != SELF_PLAY_VERSION):
        raise ValueError("unsupported self-play version")
    header = validate_shard(game["header"])
    if (header["game"] != expected_game or not game["positions"]
            or len(game["positions"]) != header["record_count"]):
        raise ValueError("missing or mismatched game")
    rejected = 0
    for ply, pos in enumerate(game["positions"]):
        try:
            row = validate_record(pos["chooser"], header, after_ply=ply - 1)
            other = observation_from_dict(pos["other"])
            src = row["provenance"]
            mode = pos["search"]
            count = src["budget"]["iterations"]
            if (pos.keys() != Position.__required_keys__ or row["ply"] != ply
                    or other["player_id"] != 1 - row["seat"]
                    or any(other[k] != row["observation"][k] for k in
                           ("phase", "chooser", "turn_number", "turn_owner", "public_players", "board"))
                    or src["agent_spec"] != identity["spec"] or src["agent_digest"] != identity["model_digest"]
                    or src["teacher_observation"] != "fair" or row["teacher_action_id"] is not None
                    or mode not in ("full", "cheap", "shortcut") or (mode == "shortcut") != (count == 0)
                    or (mode == "full") != bool(row["visit_counts"])
                    or (mode == "full" and sum(row["visit_counts"].values()) != count)):
                raise ValueError("inconsistent provenance or observation")
        except (ValueError, TypeError, KeyError, AttributeError, IndexError):
            rejected += 1
    if rejected:
        raise ValueError(f"{expected_game['game_id']}: {rejected} rejected rows, refusing shard")
    return game


def read_game(root, split, seed):
    data = gzip.decompress((root / "games" / f"{seed}.json.gz").read_bytes())
    return validate(load_json(data), split, seed)


def _generate(job):
    root, split, seed = job
    path = root / "games" / f"{seed}.json.gz"
    if path.exists():
        read_game(root, split, seed)
    else:
        game = validate(collect(split, seed), split, seed)
        atomic(path, gzip.compress(encode(game), compresslevel=2, mtime=0))
    return seed


def generate(root, workers):
    jobs = [(root, split, seed) for split, seeds in SEEDS.items() for seed in seeds]
    with ProcessPoolExecutor(workers) as pool:
        for i, seed in enumerate(pool.map(_generate, jobs), 1):
            print(f"self-play {i}/{len(jobs)} through {seed}", flush=True)
