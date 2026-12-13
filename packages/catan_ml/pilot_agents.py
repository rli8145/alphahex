"""CPU inference for the opt-in T4.6 agents. No serving file or private state."""

import random
from functools import partial
from time import perf_counter

import torch

from catan_bots.mcts_bot import DEFAULT_WEIGHTS, MCTSBot, _action_tactical_value, _evaluate_state
from catan_engine.observation import create_observation, determinize
from catan_engine.rules import apply_action

from .observation_features import extract_observation_features
from .observation_value import load_observation_value
from .policy_model import action_probabilities, best_discard, load_policy_model
from .schema import canonical_action_id

# A 10 percentage point value difference contributes 1.8 formula units.
BLEND_SCALE = 18.0


def _priors(model, observation, actions):
    ids = [canonical_action_id(a) for a in actions]
    probabilities = action_probabilities(model, observation, ids)
    return [probabilities[key] for key in ids]


def _policy(model, observation, legal, rng, *, deadline=None):
    if len(legal) == 1:
        return legal[0]
    if observation["phase"] == "DISCARD":
        return best_discard(model, observation)
    scores = _priors(model, observation, legal)
    return legal[max(range(len(scores)), key=scores.__getitem__)]


@torch.inference_mode()
def _one_ply(model, scale, observation, legal, rng, *, deadline=None):
    """Score sampled successors from the original seat, even after END_TURN.

    Historical T4.6 behavior only. The value fit saw chooser-to-move rows
    and no ROLL or STEAL. END_TURN reaches the other seat's ROLL and a
    robber placement can enter STEAL. Both scores extrapolate outside
    training support and affect the value-only and blend rankings.

    Use common random numbers across actions as in greedy. The same seat
    always sees only its own cards. A terminal outcome overrides predictions.
    Batch in chunks so large discard hands cannot exhaust memory.
    """
    if len(legal) == 1:
        return legal[0]
    seat = observation["player_id"]
    trial = random.Random(rng.getrandbits(128))
    state = determinize(observation, trial)
    common = trial.getstate()
    best, best_score = legal[0], float("-inf")
    for offset in range(0, len(legal), 64):
        batch, features, formula = [], [], []
        for action in legal[offset:offset + 64]:
            if deadline is not None and perf_counter() >= deadline - 0.02:
                break
            trial.setstate(common)
            after = apply_action(state, action, trial)
            if after.winner == seat:
                return action
            if after.winner is not None:
                continue
            batch.append(action)
            features.append(extract_observation_features(create_observation(after, seat)))
            formula.append(0 if scale is None else (
                _evaluate_state(after, seat, DEFAULT_WEIGHTS) + _action_tactical_value(state, after, seat, action)
            ))
        if batch:
            values = model(torch.tensor(features, dtype=torch.float32)).sigmoid().tolist()
            for action, base, value in zip(batch, formula, values, strict=True):
                score = value if scale is None else base + scale * value
                if score > best_score:
                    best, best_score = action, score
        if deadline is not None and perf_counter() >= deadline - 0.02:
            break
    return best


def load_pilot(name: str, path: str):
    """Return a pinned callable or MCTS bot, plus its identity settings."""
    settings = {}
    if name in ("policy", "prior-mcts"):
        model, meta = load_policy_model(path, "scorer")
        if name == "policy":
            player = partial(_policy, model)
        else:
            player = MCTSBot(use_value_network=False, weights=DEFAULT_WEIGHTS, root_policy=partial(_priors, model))
    elif name in ("value", "blend"):
        model, meta = load_observation_value(path)
        scale = BLEND_SCALE if name == "blend" else None
        if scale is not None:
            settings.update(weights=DEFAULT_WEIGHTS.to_dict(), value_scale=scale)
        player = partial(_one_ply, model, scale)
    else:
        raise ValueError(f"unknown pilot agent {name}")
    settings.update(weights_digest=meta["weights_digest"], features_digest=meta["features"]["digest"],
                    actions_digest=meta["actions"]["digest"] if meta["actions"] else None,
                    inference=meta["inference"])
    return player, settings
