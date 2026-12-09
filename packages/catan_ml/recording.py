"""Collect training rows through the shared runner's read-only action hook."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, cast

from catan_engine.actions import Action
from catan_engine.chance import derive_seed
from catan_engine.observation import Observation, create_observation
from catan_engine.rules import get_legal_actions
from catan_engine.state import GameState
from catan_eval.runner import GameResult

from .schema import (
    TRAINING_DATA_VERSION,
    ActionId,
    GameMetadata,
    TeacherBudget,
    TeacherObservation,
    TeacherType,
    TrainingRecord,
    canonical_action_id,
)


@dataclass(frozen=True)
class _Position:
    observation: Observation
    action_id: ActionId
    legal_mask: list[ActionId]
    visits: dict[ActionId, int]
    teacher_action_id: ActionId | None
    teacher_observation: TeacherObservation | None
    budget: TeacherBudget


class TrainingRecorder:
    """Collect one game using ``play_game(..., on_action=recorder.on_action)``.

    Use the same seed and deadline for both the recorder and runner. Keep the
    runner's agent identities enabled for provenance. ``finish(result)`` returns
    the rows to pass to ``dataset.append_game(recorder.game, rows,
    winner=result.winner, truncated=result.truncated)``.

    The hook accepts optional agent telemetry ``root_visits`` as a sparse map
    of canonical IDs to positive integer counts, or ``teacher_action_id`` for
    an explicit imitation target. If both are present the visits are kept and
    the teacher action is dropped. ``target_budget`` can provide effective
    limits in TeacherBudget units, overriding the registered limits.

    Registry v2 agents choose from the acting seat's observation, with the
    frozen ``legacy`` adapter receiving a private snapshot. The runner reports
    this access per seat. Custom agents default to ``"privileged"`` and may
    declare ``teacher_observation: "fair"`` for observation-only targets.
    Policy targets require fair access. Decisions without usable policy
    targets, including deadline fallbacks, supply only a value target.
    Coarse ``policy_distribution`` telemetry is ignored.
    """

    def __init__(
        self,
        *,
        game_id: str,
        seed: int,
        board_suite: str,
        pair_id: str | None = None,
        deadline_s: float | None = None,
    ) -> None:
        self.game: GameMetadata = {
            "game_id": game_id,
            "seeds": {"runner_seed": seed, "board_seed": derive_seed(seed, "board")},
            "board_suite": board_suite,
        }
        if pair_id is not None:
            self.game["pair_id"] = pair_id
        self._deadline_s = deadline_s
        self._positions: list[_Position] = []

    def on_action(self, state: GameState, action: Action, info: dict | None) -> None:
        """Snapshot the fair observation and legal actions before the accepted move."""
        seat = state.current_player
        info = info if info is not None else {}
        visits = info.get("root_visits", {})
        budget = info.get("target_budget", {})
        if type(visits) is not dict or type(budget) is not dict:
            raise ValueError("root_visits and target_budget must be maps")
        # A custom agent's own ``teacher_observation`` claim is trusted, not verified: only the
        # runner's access report for registered agents is a guarantee.
        access = info.get("teacher_observation")
        if "teacher_observation" in info and access not in ("fair", "privileged"):
            raise ValueError(f"teacher_observation must be 'fair' or 'privileged', not {access!r}")
        self._positions.append(_Position(
            observation=create_observation(state, seat),
            action_id=canonical_action_id(action),
            legal_mask=sorted({canonical_action_id(legal) for legal in get_legal_actions(state)}),
            visits=dict(visits),
            teacher_action_id=info.get("teacher_action_id"),
            teacher_observation=access,
            budget=dict(budget),
        ))

    def finish(self, result: GameResult) -> list[TrainingRecord]:
        """Finalize targets from the runner result. Failed games are rejected."""
        if result.failure is not None:
            raise ValueError(f"cannot collect a failed game: {result.failure.kind}")
        if result.seed != self.game["seeds"]["runner_seed"] or len(self._positions) != len(result.decisions):
            raise ValueError("runner result does not match the recorded game")
        winner, truncated = result.winner, result.truncated
        if winner is None and not truncated:
            raise ValueError("runner result has no winner or truncation reason")

        records: list[TrainingRecord] = []
        for ply, (position, decision) in enumerate(zip(self._positions, result.decisions, strict=True)):
            seat = position.observation["player_id"]
            if seat != decision.seat or position.observation["phase"] != decision.phase.name:
                raise ValueError("runner decision does not match the recorded position")
            identity = result.agents[seat]
            if identity is None:
                raise ValueError(f"training data requires an agent identity for seat {seat}")
            limits = {
                field: identity["config"][field]
                for field in ("iterations", "rollout_depth", "branch_limit")
                if field in identity["config"]
            }
            if self._deadline_s is not None:
                limits["deadline_ms"] = 1000 * self._deadline_s
            limits.update(position.budget)

            observation_only = result.agent_observation_only[seat]
            access = position.teacher_observation
            if observation_only is False:
                access = "privileged"
            elif access is None:
                access = "fair" if observation_only else "privileged"
            visits = position.visits if access == "fair" else {}
            teacher_action_id = position.teacher_action_id if access == "fair" and not visits else None
            teacher: TeacherType = "value_only"
            if visits:
                teacher = "search_visits"
            elif teacher_action_id is not None:
                teacher = "heuristic_imitation"
            outcome: Literal[0, 1] | None = None if truncated else (1 if winner == seat else 0)
            records.append({
                "version": TRAINING_DATA_VERSION,
                "game": self.game,
                "ply": ply,
                "seat": seat,
                "observation": position.observation,
                "action_id": position.action_id,
                "legal_mask": position.legal_mask,
                "visit_counts": visits,
                "teacher_action_id": teacher_action_id,
                "provenance": {
                    "teacher_type": teacher,
                    "teacher_observation": access,
                    "agent_spec": identity["spec"],
                    "agent_digest": identity["model_digest"],
                    "budget": cast(TeacherBudget, limits),
                },
                "outcome": outcome,
                "value_mask": not truncated,
                "truncated": truncated,
            })
        return records
