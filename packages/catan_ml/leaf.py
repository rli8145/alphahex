"""Observation-only production and expansion features, pinned CPU inference."""

import hashlib
from dataclasses import replace
from functools import partial
from pathlib import Path

import torch

from catan_bots.mcts_bot import DEFAULT_WEIGHTS, MCTSBot

from ._validation import load_json
from .checkpoint import feature_schema
from .cycle_contract import LEAF_FEATURE_VERSION, LOCAL_NAMES, MANIFEST_VERSION, ModelManifest
from .observation_features import FEATURE_NAMES, extract_observation_features
from .observation_value import load_observation_value, save_observation_value
from .pilot_agents import _priors
from .policy_model import load_policy_model, save_policy_model
from .self_play import atomic, encode


def schema():
    return feature_schema(FEATURE_NAMES + LOCAL_NAMES, version=LEAF_FEATURE_VERSION, source="observation")


def features(obs):
    """Score distance-legal endpoints, sites one road beyond, and city options."""
    board = obs["board"]
    players = obs["public_players"]
    occupied = {n for p in players for n in p["cities"] + p["settlements"]}
    roads = {e for p in players for e in p["roads"]}

    def ends(edge):
        e = board["edges"][str(edge)]
        return e["node_a"], e["node_b"]

    def adjacent(node, unused_only=False):
        for e in board["nodes"][str(node)]["edge_ids"]:
            if not unused_only or e not in roads:
                a, b = ends(e)
                yield b if a == node else a

    def pips(n):
        return sum(6 - abs(7 - token) for h in board["nodes"][str(n)]["hex_ids"]
                   if h != board["robber_hex_id"] and (token := board["hexes"][str(h)]["number_token"]))

    blocked = occupied | {x for n in occupied for x in adjacent(n)}
    values = extract_observation_features(obs)
    for seat in (obs["player_id"], 1 - obs["player_id"]):
        p = players[seat]
        network = {n for e in p["roads"] for n in ends(e)}
        sites = network - blocked
        sources = (network - occupied) | set(p["settlements"] + p["cities"])
        frontier = {x for n in sources for x in adjacent(n, True)} - blocked - sites
        values.extend((max(map(pips, sites), default=0) / 15, len(sites) / 10,
                       max(map(pips, frontier), default=0) / 15,
                       max(map(pips, p["settlements"]), default=0) / 15))
    return values


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_models(root, policy, value, training):
    save_policy_model(root / "policy.json", policy, training=training)
    save_observation_value(root / "value.json", value, schema=schema(), training=training)
    manifest = ModelManifest(version=MANIFEST_VERSION, policy_sha256=digest(root / "policy.json"),
                             value_sha256=digest(root / "value.json"))
    atomic(root / "manifest.json", encode(manifest))


def load_models(path):
    path = Path(path)
    manifest = load_json(path.read_bytes())
    if (not isinstance(manifest, dict) or manifest.keys() != ModelManifest.__required_keys__
            or type(manifest["version"]) is not int or manifest["version"] != MANIFEST_VERSION):
        raise ValueError("unsupported model manifest")
    policy_path, value_path = path.parent / "policy.json", path.parent / "value.json"
    policy, pm = load_policy_model(policy_path, "scorer")
    value, vm = load_observation_value(value_path, schema=schema())
    if digest(policy_path) != manifest["policy_sha256"] or digest(value_path) != manifest["value_sha256"]:
        raise ValueError("manifest digest mismatch")
    settings = {"manifest": manifest}
    for head, meta in (("policy", pm), ("value", vm)):
        settings[head] = dict(weights=meta["weights_digest"], features=meta["features"]["digest"],
                              actions=meta["actions"]["digest"] if meta["actions"] else None,
                              inference=meta["inference"])
    return policy, value, settings


@torch.inference_mode()
def score(model, obs):
    return model(torch.tensor(features(obs), dtype=torch.float32)).sigmoid().item()


def mixed(policy, obs, actions):
    """Cover the shortlist with 25% uniform mass, preserving normalized probabilities."""
    return [.75 * value + .25 / len(actions) for value in _priors(policy, obs, actions)]


def load_search(name, path, overrides=None):
    """overrides (trusted experiments only): {"leaf": W, "weights": {field: value}}."""
    policy, value, settings = load_models(path)
    overrides = overrides or {}
    prior = _priors
    if name.startswith("tempered-"):
        prior = mixed
        settings["uniform_mix"] = .25
        name = name.replace("tempered-", "cycle-", 1)
    weight = {"cycle-pure": 1., "cycle-blend": .5, "cycle-prior": 0.}[name]
    weights = DEFAULT_WEIGHTS
    if overrides:
        if name != "cycle-blend" or set(overrides) - {"leaf", "weights"}:
            raise ValueError("overrides apply to tempered-blend only")
        weight = overrides.get("leaf", weight)
        if overrides.get("weights"):
            weights = replace(DEFAULT_WEIGHTS, **overrides["weights"])
            settings["heuristic_overrides"] = dict(sorted(overrides["weights"].items()))
    bot = MCTSBot(weights=weights, use_value_network=False, root_policy=partial(prior, policy),
                  leaf_value=partial(score, value) if weight else None, leaf_weight=weight)
    return bot, {**settings, "leaf_weight": weight}
