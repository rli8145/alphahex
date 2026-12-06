"""Full-state JSON for web clients."""

from __future__ import annotations

from catan_engine.state import GameState


def state_payload(state: GameState) -> dict:
    """Return ``state.to_dict()`` plus the engine's bank stock per resource.

    ``bank_counts`` is derived data: the 19-card bank minus both hands, using
    the same names as ``GameState.to_dict()`` resources. The state parser
    ignores it, so clients may send the dict back unchanged.
    """
    payload = state.to_dict()
    payload["bank_counts"] = {resource.name: count for resource, count in state.bank_counts().items()}
    return payload
