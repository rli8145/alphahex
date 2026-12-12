"""Post-hoc T4.6 support probe. Run from the repo root with local pilot files.

Reads training and validation shards and optionally archived replays.
No training or arena games.
"""

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import torch

from catan_engine.observation import create_observation, determinize
from catan_engine.replay import decode_replay, reconstruct
from catan_engine.robber import eligible_steal_targets
from catan_engine.rules import apply_action, get_legal_actions
from catan_eval.agents import create_agent
from catan_ml.dataset import TrainingDataset
from catan_ml.observation_features import FEATURE_NAMES, extract_observation_features
from catan_ml.observation_value import load_observation_value
from catan_ml.pilot_agents import BLEND_SCALE, _one_ply
from catan_ml.pilot_fit import read_split
from catan_ml.policy_games import FairGreedyTeacher
from catan_ml.schema import canonical_action_id

ROOT = Path("data/training/t46")
WEIGHTS = "d6c5871f06bb8a8f96f8dd194bc2bae70d5e9fddc89fe38e5ea601117d716024"


def successors(observation, legal, seed):
    """Reproduce the original sampled world and common preview stream."""
    trial = random.Random(random.Random(seed).getrandbits(128))
    world = determinize(observation, trial)
    common = trial.getstate()
    for action in legal:
        trial.setstate(common)
        after = apply_action(world, action, trial)
        if after.winner is None:
            yield action, create_observation(after, observation["player_id"])


@torch.inference_mode()
def probe():
    torch.set_num_threads(1)
    model, meta = load_observation_value(ROOT / "value.json")
    assert meta["weights_digest"] == WEIGHTS
    teacher = FairGreedyTeacher().describe()
    dataset, seen = TrainingDataset(ROOT / "games"), set()
    train, card = read_split(dataset, "train", teacher, seen)
    assert card == meta["training"]["train"]
    indices = [FEATURE_NAMES.index(k) for k in ("is_chooser", "phase_roll", "phase_steal")]
    support = Counter()
    for row in train:
        features = extract_observation_features(row["observation"])
        support[tuple(features[i] for i in indices)] += 1
    print("training support (chooser, roll, steal)", support, flush=True)
    del train
    val, card = read_split(dataset, "val", teacher, seen)
    assert card == meta["training"]["val"]
    greedy = create_agent("greedy")
    for phase, limit in (("MAIN", 600), ("MOVE_ROBBER", 150)):
        rows = [r for r in val if r["observation"]["phase"] == phase][:limit]
        counts, deltas = Counter(), defaultdict(list)
        for seed, row in enumerate(rows):
            obs = row["observation"]
            legal = get_legal_actions(determinize(obs, random.Random(seed)))
            assert sorted(map(canonical_action_id, legal)) == row["legal_mask"]
            before = model(torch.tensor([extract_observation_features(obs)]))[0]
            if seed < 400:
                for action, after in successors(obs, legal, seed):
                    key = action.action_type.name if phase == "MAIN" else after["phase"]
                    logit = model(torch.tensor([extract_observation_features(after)]))[0]
                    deltas[key].append((logit.sigmoid() - before.sigmoid()).item())
            value = _one_ply(model, None, obs, legal, random.Random(seed))
            if phase == "MOVE_ROBBER":
                _, chosen = next(successors(obs, [value], seed))
                counts["chose steal"] += chosen["phase"] == "STEAL"
                continue

            def proxy(x):
                # Only END_TURN leads from MAIN to the opponent's ROLL.
                return torch.where(x[:, FEATURE_NAMES.index("phase_roll")].bool(), before, model(x))

            blend = _one_ply(model, BLEND_SCALE, obs, legal, random.Random(seed))
            patched = _one_ply(proxy, BLEND_SCALE, obs, legal, random.Random(seed))
            formula = greedy.choose_action(obs, legal, random.Random(seed))
            counts["changed"] += blend != patched
            end = next(a for a in legal if a.action_type.name == "END_TURN")
            counts["teacher"] += canonical_action_id(end) == row["teacher_action_id"]
            for name, action in (("blend", blend), ("proxy", patched), ("formula", formula), ("value", value)):
                counts[name] += action.action_type.name == "END_TURN"
        print(phase, len(rows), counts)
        for name, changes in sorted(deltas.items()):
            print(name, len(changes), mean(changes), mean(x > 0 for x in changes))


def exposure(root):
    """Count opportunities in recorded positions, without invoking either agent."""
    for panel in ("screen/value", "confirmation/lookahead1", "confirmation/greedy"):
        counts = Counter()
        for path in (root / panel / "replays").glob("*.json"):
            replay = decode_replay(json.loads(path.read_text(encoding="utf-8")))
            states = reconstruct(replay)
            after = next(states)
            for event in replay.events:
                state, after = after, next(states)
                if replay.header.agents[event.actor]["name"] not in ("blend", "value"):
                    continue
                counts["all"] += 1
                if state.phase.name not in ("MAIN", "MOVE_ROBBER"):
                    continue
                legal = get_legal_actions(state)
                if len(legal) <= 1:
                    continue
                if state.phase.name == "MAIN":
                    if any(a.action_type.name == "END_TURN" for a in legal):
                        counts["END_TURN available"] += 1
                        counts["ended turn"] += event.action.action_type.name == "END_TURN"
                        counts["terminal"] += after.winner is not None
                elif any(eligible_steal_targets(state, a.payload["hex_id"], event.actor) for a in legal):
                    counts["STEAL available"] += 1
                    counts["entered STEAL"] += after.phase.name == "STEAL"
        print(panel, counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replays", type=Path, help="local T4.6 arena root")
    args = parser.parse_args()
    probe()
    if args.replays:
        exposure(args.replays)
