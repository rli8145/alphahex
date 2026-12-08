"""Fair imitation data for the policy pilot.

No current agent can supply search targets: the registered search agents report
visits per coarse label rather than per canonical action, and don't declare
``teacher_observation``, so the recorder treats their rows as privileged. The
pilot therefore imitates ``FairGreedyTeacher``: the registry's greedy heuristic,
given only the chooser's observation. Greedy samples a hidden world from it with
its own RNG, so a choice depends only on the observation and that RNG, which the
runner keeps apart from the environment's chance.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from catan_engine.actions import Action
from catan_engine.observation import Observation, observation_from_dict
from catan_eval.agents import AGENT_REGISTRY_VERSION, AgentIdentity, create_agent
from catan_eval.arena import SUITES
from catan_eval.runner import play_game

from .dataset import TrainingDataset
from .recording import TrainingRecorder
from .schema import Split, canonical_action_id

# Version 2: greedy (agent registry v2) takes the seat observation and samples its
# own world, advancing its RNG every decision. Version 1 sampled the world here.
TEACHER_VERSION = 2
TEACHER_NAME = "fair-greedy"
TRAIN_SUITE, VALIDATION_SUITE = "policy-pilot", "policy-val"
POLICY_SUITE_SPLITS: dict[str, Split] = {TRAIN_SUITE: "train", VALIDATION_SUITE: "val"}
# Arena held-out seeds below this one were scored by earlier ML experiments.
FIRST_UNUSED_HELDOUT_SEED = 20_064
# The T4.4 pilot scored the default evaluation seeds up to this one, and a smoke
# run of this pipeline also scored the two later seeds. T4.6 should use others.
PILOT_LAST_HELDOUT_SEED = 20_127
SMOKE_HELDOUT_SEEDS = (20_498, 20_499)
GENERATION_FILE = "generation.json"
# Version 2 binds the summary to its shards with shards_digest.
GENERATION_VERSION = 2


def _seat_observation(observation: dict, legal_actions: list[Action]) -> Observation:
    """Only the contract's fields, validated, for the seat that is choosing.

    Greedy skips its own check on forced moves, so a row could otherwise be
    labelled fair without any observation having been seen.
    """
    public = {key: value for key, value in observation.items() if key in Observation.__required_keys__}
    try:
        seat_observation = observation_from_dict(public)
    except ValueError as exc:
        raise ValueError(f"the teacher needs the acting seat's observation: {exc}") from exc
    seat = seat_observation["player_id"]
    if seat != seat_observation["current_player"] or any(action.player_id != seat for action in legal_actions):
        raise ValueError("the teacher needs the acting seat's observation, not another seat's")
    return seat_observation


class FairGreedyTeacher:
    """The registered greedy agent, restricted to the seat observation and labelled fair."""

    name = TEACHER_NAME
    requested_spec = TEACHER_NAME

    def __init__(self) -> None:
        self._greedy = create_agent("greedy")
        self._info: dict | None = None

    @property
    def config(self) -> dict:
        return {"teacher_version": TEACHER_VERSION, **self._greedy.config}

    def describe(self) -> AgentIdentity:
        # Greedy's digest covers the registry version, so a registered behaviour
        # change also changes the teacher's identity.
        identity = {**self.config, "greedy_digest": self._greedy.describe()["model_digest"]}
        payload = json.dumps(identity, sort_keys=True, separators=(",", ":"))
        return {
            "registry_version": AGENT_REGISTRY_VERSION,
            "name": self.name,
            "spec": f"ml:{TEACHER_NAME}",
            "config": self.config,
            "model_digest": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
        }

    def choose_action(
        self, observation: dict, legal_actions: list[Action], rng: random.Random, *, deadline: float | None = None,
    ) -> Action:
        self._info = None
        action = self._greedy.choose_action(_seat_observation(observation, legal_actions), legal_actions, rng)
        self._info = {"teacher_observation": "fair", "teacher_action_id": canonical_action_id(action)}
        return action

    def last_decision_info(self) -> dict | None:
        return self._info

    def reset(self, seat: int) -> None:
        self._info = None


def _play_one(job: tuple[str, str, int, int, int]) -> dict:
    root, suite, seed, max_turns, stride = job
    game_id = f"policy/{TEACHER_NAME}/cap-{max_turns}/stride-{stride}/{seed}"
    recorder = TrainingRecorder(game_id=game_id, seed=seed, board_suite=suite)
    teacher = (FairGreedyTeacher(), FairGreedyTeacher())
    result = play_game(teacher, seed=seed, max_turns=max_turns, on_action=recorder.on_action)
    if result.failure is not None:
        raise RuntimeError(f"pilot game {seed} failed: {result.failure}")
    records = recorder.finish(result)
    # Forced decisions carry no policy information, so only real choices are kept.
    choices = [record for record in records if len(record["legal_mask"]) > 1]
    kept = choices[seed % stride::stride]
    TrainingDataset(root).append_game(recorder.game, kept, winner=result.winner, truncated=result.truncated)
    return {
        "suite": suite, "seed": seed, "capped": result.truncated, "decisions": len(records),
        "choices": len(choices), "recorded": len(kept),
    }


def shard_set_digest(root: str | Path) -> str:
    """Identify a dataset's shards by name and content.

    Each header's write time is left out, so generating the same games again
    gives the same digest.
    """
    digest = hashlib.sha256()
    for path in sorted(Path(root).glob("game-*.jsonl"), key=lambda path: path.name):
        first_line, _, rows = path.read_bytes().partition(b"\n")
        header = json.loads(first_line)
        header.pop("written_at_ns", None)
        content = hashlib.sha256(json.dumps(header, sort_keys=True).encode("utf-8") + b"\n" + rows)
        digest.update(f"{path.name} {content.hexdigest()};".encode("utf-8"))
    return digest.hexdigest()


def _check_seeds(train: range, validation: range, evaluation: range) -> None:
    for name, seeds in (("train", train), ("validation", validation)):
        for suite, arena_seeds in SUITES.items():
            if set(arena_seeds).intersection(seeds):
                raise ValueError(f"{name} seeds overlap the arena {suite} seed suite")
    if set(train).intersection(validation):
        raise ValueError("train and validation seeds overlap")
    if not set(evaluation) <= set(SUITES["heldout"]) or evaluation.start < FIRST_UNUSED_HELDOUT_SEED:
        raise ValueError(f"evaluation needs arena heldout seeds from {FIRST_UNUSED_HELDOUT_SEED} onward")


def generate_policy_games(
    dataset: TrainingDataset,
    *,
    train_games: int = 480,
    validation_games: int = 48,
    eval_games: int = 64,
    train_start: int = 40_000,
    validation_start: int = 41_000,
    eval_start: int = FIRST_UNUSED_HELDOUT_SEED,
    max_turns: int = 200,
    train_stride: int = 4,
    eval_stride: int = 2,
    workers: int = 1,
) -> dict:
    """Write whole-game shards for the three splits and a generation summary.

    Each game keeps every ``stride``-th unforced decision, starting at
    ``runner_seed % stride``. Training and validation seeds are outside both
    arena suites. Evaluation uses unused arena held-out seeds.
    """
    if min(train_games, validation_games, eval_games, max_turns, train_stride, eval_stride, workers) < 1:
        raise ValueError("generation needs positive game counts, turn cap, strides and workers")
    if min(train_start, validation_start) < 0:
        raise ValueError("seeds must be nonnegative")
    seeds = {
        TRAIN_SUITE: range(train_start, train_start + train_games),
        VALIDATION_SUITE: range(validation_start, validation_start + validation_games),
        "heldout": range(eval_start, eval_start + eval_games),
    }
    _check_seeds(seeds[TRAIN_SUITE], seeds[VALIDATION_SUITE], seeds["heldout"])
    if dataset.root.exists() and any(dataset.root.glob("game-*.jsonl")):
        raise ValueError(f"{dataset.root} already holds games; generate into an empty directory")
    jobs = [
        (str(dataset.root), suite, seed, max_turns, eval_stride if suite == "heldout" else train_stride)
        for suite, suite_seeds in seeds.items() for seed in suite_seeds
    ]
    if workers == 1:
        games = [_play_one(job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            games = list(pool.map(_play_one, jobs, chunksize=4))

    splits = {}
    for suite, suite_seeds in seeds.items():
        played = [game for game in games if game["suite"] == suite]
        totals = Counter()
        for game in played:
            totals.update({key: int(game[key]) for key in ("capped", "decisions", "choices", "recorded")})
        splits[POLICY_SUITE_SPLITS.get(suite, "eval")] = {
            "suite": suite, "first_seed": suite_seeds.start, "last_seed": suite_seeds[-1],
            "games": len(played), "capped_games": totals["capped"], "decisions": totals["decisions"],
            "unforced_decisions": totals["choices"], "recorded": totals["recorded"],
        }
    summary = {
        "version": GENERATION_VERSION, "shards_digest": shard_set_digest(dataset.root),
        "teacher": TEACHER_NAME, "teacher_version": TEACHER_VERSION, "max_turns": max_turns,
        "train_stride": train_stride, "eval_stride": eval_stride, "splits": splits,
    }
    (Path(dataset.root) / GENERATION_FILE).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
