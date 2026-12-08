"""Turn T4.1 rows into inputs and targets for both policy models.

Every sample keeps the row's legal set as its softmax domain. A discard row's
mask must list each of the observation's bundles exactly once, by canonical ID,
including rows that are then skipped. The target is the
normalized root visit counts, or one-hot on the teacher action for imitation
rows. Rows without a policy target and forced rows (one legal action) are
skipped.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from catan_bots.value_network import ACTION_LABEL_VERSION, POLICY_INDEX, POLICY_NAMES, action_policy_label
from catan_engine.observation import Observation

from .action_features import (
    CONTEXT_NAMES,
    HEX_NAMES,
    NODE_NAMES,
    BoardView,
    DiscardEncoding,
    context_features,
    decode_action_id,
    encode_actions,
    encode_discard,
)
from .checkpoint import ActionSchema, FeatureSchema, action_schema, feature_schema
from .policy_checkpoint import FLAT_FEATURE_VERSION
from .schema import ActionId, TrainingRecord

_NODE_COUNT, _EDGE_COUNT, _HEX_COUNT = 54, 72, 19
DISCARD_LABEL = POLICY_INDEX["DISCARD"]


def flat_features(observation: Observation) -> list[float]:
    """Every node, edge and hex in ID order, followed by the shared context."""
    view = BoardView(observation)
    if (len(view.nodes), len(view.edges), len(view.hexes)) != (_NODE_COUNT, _EDGE_COUNT, _HEX_COUNT):
        raise ValueError("the flat model needs the standard board")
    return [
        *(value for node_id in range(_NODE_COUNT) for value in view.node_features(node_id)),
        *(
            float(edge_id in roads)
            for edge_id in range(_EDGE_COUNT)
            for roads in (view.own_roads, view.opponent_roads)
        ),
        *(value for hex_id in range(_HEX_COUNT) for value in view.hex_features(hex_id)),
        *context_features(observation),
    ]


def flat_feature_schema() -> FeatureSchema:
    names = (
        *(f"node{node_id}.{name}" for node_id in range(_NODE_COUNT) for name in NODE_NAMES),
        *(f"edge{edge_id}.{seat}_road" for edge_id in range(_EDGE_COUNT) for seat in ("own", "opponent")),
        *(f"hex{hex_id}.{name}" for hex_id in range(_HEX_COUNT) for name in HEX_NAMES),
        *CONTEXT_NAMES,
    )
    return feature_schema(names, version=FLAT_FEATURE_VERSION, source="observation")


def flat_action_schema() -> ActionSchema:
    return action_schema("policy_label", POLICY_NAMES, version=ACTION_LABEL_VERSION)


@dataclass(frozen=True)
class PolicySample:
    """One decision. Candidate arrays are None for discard rows, which factorize.

    ``candidates[i]`` holds the component indices of legal action ``i``, with -1
    padding. ``target`` aligns with it. ``bundles`` lists the targeted discard
    bundles as (count per resource, probability).
    """

    game_id: str
    ply: int
    phase: str
    target_type: str
    size: int
    context: np.ndarray
    components: np.ndarray
    flat: np.ndarray
    candidates: np.ndarray | None = None
    labels: np.ndarray | None = None
    target: np.ndarray | None = None
    types: tuple[str, ...] = ()
    action_ids: tuple[ActionId, ...] = ()
    discard: DiscardEncoding | None = None
    bundles: tuple[tuple[tuple[int, ...], float], ...] = ()


def target_distribution(record: TrainingRecord) -> dict[ActionId, float]:
    """Normalized visit counts, else the teacher action, else empty."""
    if visits := record["visit_counts"]:
        total = sum(visits.values())
        return {action_id: count / total for action_id, count in visits.items()}
    if record["teacher_action_id"] is not None:
        return {record["teacher_action_id"]: 1.0}
    return {}


def _check_discard_mask(encoding: DiscardEncoding, legal: list[ActionId]) -> None:
    """Require the mask to be the observation's legal set, without featurizing bundles.

    Distinct legal bundles, as many as exist, are exactly the legal set.
    """
    if len(set(legal)) != len(legal):
        raise ValueError("discard legal_mask repeats an action")
    if any(encoding.counts_for_id(action_id) is None for action_id in legal):
        raise ValueError("discard legal_mask lists an action the observation does not allow")
    if len(legal) != encoding.bundle_count():
        raise ValueError("discard legal_mask does not list every bundle of the observation")


def policy_sample(record: TrainingRecord) -> PolicySample | None:
    """Encode one row, or return None for a forced or target-less decision."""
    legal = record["legal_mask"]
    targets = target_distribution(record)
    observation = record["observation"]
    encoding = None
    # Before skipping anything: a truncated discard mask can look like a forced move.
    if observation["phase"] == "DISCARD":
        encoding = encode_discard(observation)
        _check_discard_mask(encoding, legal)
    if len(legal) < 2 or not targets:
        return None
    top = decode_action_id(max(targets, key=targets.__getitem__))
    shared = {
        "game_id": record["game"]["game_id"],
        "ply": record["ply"],
        "phase": observation["phase"],
        "target_type": top.action_type.name,
        "size": len(legal),
        "context": np.asarray(context_features(observation), dtype=np.float32),
        "flat": np.asarray(flat_features(observation), dtype=np.float32),
    }
    if encoding is not None:
        if not set(targets) <= set(legal):
            raise ValueError("discard target is not in legal_mask")
        return PolicySample(
            **shared, components=np.asarray(encoding.components, dtype=np.float32), discard=encoding,
            bundles=tuple((encoding.counts_for_id(action_id), share) for action_id, share in targets.items()),
        )

    actions = [decode_action_id(action_id) for action_id in legal]
    encoding = encode_actions(observation, actions)
    width = max(len(indices) for indices in encoding.candidates)
    candidates = np.full((len(actions), max(width, 2)), -1, dtype=np.int64)
    for row, indices in enumerate(encoding.candidates):
        candidates[row, : len(indices)] = indices
    return PolicySample(
        **shared,
        components=np.asarray(encoding.components, dtype=np.float32),
        candidates=candidates,
        labels=np.asarray([POLICY_INDEX[action_policy_label(action)] for action in actions], dtype=np.int64),
        target=np.asarray([targets.get(action_id, 0.0) for action_id in legal], dtype=np.float32),
        types=tuple(action.action_type.name for action in actions),
        action_ids=tuple(legal),
    )


def policy_samples(records: Iterable[TrainingRecord]) -> list[PolicySample]:
    return [sample for record in records if (sample := policy_sample(record)) is not None]
