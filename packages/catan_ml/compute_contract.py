"""T4.8 local profiling only. Reject unknown versions, never serve these runs."""

from dataclasses import dataclass
from typing import Literal, TypedDict

import numpy as np

PROFILE_VERSION = 1
INFERENCE_VERSION = 1
PROFILE_SEEDS = range(64000, 65000)


@dataclass(frozen=True)
class InferenceRequest:
    """One outstanding request per actor pipe, made from fair features only.

    Float32 matrix with one value row or one row per policy component.
    Reply in order with one raw logit per row. Actors keep candidate grouping,
    normalization and all search state local.
    """

    head: Literal["policy", "value"]
    rows: np.ndarray
    version: int = INFERENCE_VERSION


class ComputeProfile(TypedDict):
    """One configuration. Separate cold start and warm-up from timed repeats.

    Actor runs use consecutive disjoint blocks within a configuration, reused
    across configurations. Learner repeats use the same fixed training data.
    Durations are seconds except for explicitly labeled millisecond metrics.
    """

    version: int
    workload: Literal["games", "moves", "fit"]
    settings: dict
    environment: dict
    startup_s: float
    warmup: dict
    repeats: list[dict]
