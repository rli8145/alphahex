"""Random-game invariants (TASKS.md T0.2, PLAN.md 2.2).

Each seed plays one game of uniformly random legal moves. A single ``random.Random(seed)``
drives both move choice and the engine's chance events, so a seed fully determines the game.
Games stop at ``GAME_OVER`` or after ``HALF_TURN_CAP`` half-turns (one player's turn; the
engine increments ``turn_number`` on every ``END_TURN``).

After every transition we check:

- no negative resource or dev-card counts
- piece counts: placed + remaining equals the starting supply, remaining never negative
- no node or edge held by both players
- dev cards held plus left in the deck never exceed the starting deck

and before every transition:

- the legal set is non-empty unless the game is over
- no two legal actions share an ``action_key``
- every generated legal action applies without raising and yields a state that passes the
  checks above. Each candidate is applied to the same pre-move state with its own
  ``random.Random`` copied from the game RNG, so the game's RNG stream is untouched and
  the game then advances with the selected action. No sampling: every candidate in every
  state is checked (about 6,400 states and 1 s per seed).

and once the game is over, the legal set is empty.

An independent ``MAX_ACTIONS_PER_GAME`` budget fails the game (with seed, phase and turn)
if the turn counter stalls, so a non-advancing game cannot hang CI.

Each game records whether it truly finished or hit the cap. The test asserts on the
structure of that outcome, not on which outcome occurred.
"""

from __future__ import annotations

import random
import sys
from dataclasses import dataclass

import pytest

from catan_engine import GameConfig, GameState, Phase, apply_action, get_legal_actions, initialize_game, total_vp
from catan_engine.actions import Action, ActionType, action_key
from catan_engine.dev_cards import default_dev_card_deck

SEEDS = range(8)
HALF_TURN_CAP = 300
MAX_ACTIONS_PER_GAME = 20_000

ROADS_SUPPLY = 15
SETTLEMENTS_SUPPLY = 5
CITIES_SUPPLY = 4
DEV_DECK_SIZE = len(default_dev_card_deck())


@dataclass(frozen=True)
class GameOutcome:
    seed: int
    status: str  # "finished" or "capped"
    winner: int | None
    half_turns: int
    actions: int
    final_vp: tuple[int, int]


def _check_state_invariants(state: GameState, context: str) -> None:
    for player_id, player in enumerate(state.players):
        where = f"{context}, player {player_id}"
        negative_resources = {r.name: n for r, n in player.resources.items() if n < 0}
        assert not negative_resources, f"negative resources {negative_resources} ({where})"
        for label, cards in (("dev_cards", player.dev_cards), ("new_dev_cards", player.new_dev_cards)):
            negative_cards = {c.name: n for c, n in cards.items() if n < 0}
            assert not negative_cards, f"negative {label} {negative_cards} ({where})"
        assert player.played_knights >= 0, f"negative played_knights ({where})"

        for label, placed, remaining, supply in (
            ("roads", player.roads, player.roads_remaining, ROADS_SUPPLY),
            ("settlements", player.settlements, player.settlements_remaining, SETTLEMENTS_SUPPLY),
            ("cities", player.cities, player.cities_remaining, CITIES_SUPPLY),
        ):
            assert remaining >= 0, f"negative {label}_remaining={remaining} ({where})"
            assert len(placed) + remaining == supply, (
                f"{label}: {len(placed)} placed + {remaining} remaining != {supply} ({where})"
            )
        assert not (player.settlements & player.cities), f"node is both settlement and city ({where})"

    p0, p1 = state.players
    shared_nodes = (p0.settlements | p0.cities) & (p1.settlements | p1.cities)
    assert not shared_nodes, f"nodes held by both players: {sorted(shared_nodes)} ({context})"
    shared_edges = p0.roads & p1.roads
    assert not shared_edges, f"edges held by both players: {sorted(shared_edges)} ({context})"

    held_dev = sum(sum(p.dev_cards.values()) + sum(p.new_dev_cards.values()) for p in state.players)
    assert held_dev + len(state.dev_card_deck) <= DEV_DECK_SIZE, f"dev cards created from nothing ({context})"


def check_every_candidate_applies(state: GameState, legal: list[Action], rng: random.Random, context: str) -> None:
    rng_state = rng.getstate()
    for candidate in legal:
        candidate_rng = random.Random()
        candidate_rng.setstate(rng_state)
        try:
            next_state = apply_action(state, candidate, candidate_rng)
        except Exception as exc:
            pytest.fail(f"generated legal action {candidate} failed to apply: {exc!r} ({context})")
        _check_state_invariants(next_state, f"{context}, candidate {candidate.action_type.name}")
    assert rng.getstate() == rng_state, f"candidate checks consumed the game RNG ({context})"


def play_random_game(seed: int, half_turn_cap: int = HALF_TURN_CAP) -> GameOutcome:
    rng = random.Random(seed)
    state = initialize_game(GameConfig(), seed=seed)
    _check_state_invariants(state, f"seed {seed}, initial state")
    actions = 0

    while state.phase != Phase.GAME_OVER and state.turn_number <= half_turn_cap:
        context = f"seed {seed}, action {actions}, turn {state.turn_number}, phase {state.phase.name}"
        if actions >= MAX_ACTIONS_PER_GAME:
            pytest.fail(f"action budget of {MAX_ACTIONS_PER_GAME} exhausted without reaching the cap ({context})")

        legal = get_legal_actions(state)
        assert legal, f"empty legal action set before GAME_OVER ({context})"

        keys = [action_key(action) for action in legal]
        assert len(keys) == len(set(keys)), f"duplicate action keys in legal set ({context})"

        check_every_candidate_applies(state, legal, rng, context)

        action = rng.choice(legal)
        try:
            state = apply_action(state, action, rng)
        except Exception as exc:  # pragma: no cover - failure path
            pytest.fail(f"selected legal action {action} failed to apply: {exc!r} ({context})")
        actions += 1
        _check_state_invariants(state, f"{context}, after {action.action_type.name}")

    if state.phase == Phase.GAME_OVER:
        assert get_legal_actions(state) == [], f"legal actions offered after GAME_OVER (seed {seed})"
        status = "finished"
    else:
        status = "capped"
    final_vp = (total_vp(state, 0), total_vp(state, 1))
    return GameOutcome(
        seed=seed,
        status=status,
        winner=state.winner,
        half_turns=state.turn_number - 1,
        actions=actions,
        final_vp=final_vp,
    )


@pytest.mark.parametrize("seed", SEEDS)
def test_random_game_invariants(seed: int, record_property: pytest.RecordProperty) -> None:
    outcome = play_random_game(seed)

    record_property("status", outcome.status)
    record_property("winner", outcome.winner)
    record_property("half_turns", outcome.half_turns)
    record_property("actions", outcome.actions)
    record_property("final_vp", outcome.final_vp)
    print(
        f"seed={seed} status={outcome.status} winner={outcome.winner} "
        f"half_turns={outcome.half_turns} actions={outcome.actions} vp={outcome.final_vp}"
    )

    assert outcome.actions > 0
    if outcome.status == "finished":
        assert outcome.winner in (0, 1)
        assert outcome.final_vp[outcome.winner] >= GameConfig().target_vp
        assert outcome.half_turns <= HALF_TURN_CAP
    else:
        assert outcome.status == "capped"
        assert outcome.winner is None, "a capped game must not have a winner set by the engine"


def _bogus_city(state: GameState) -> Action:
    # A city on a node nobody owns, paid for by nobody: never legal.
    occupied = set(state.occupied_nodes())
    node_id = next(node for node in sorted(state.board.nodes) if node not in occupied)
    return Action(ActionType.BUILD_CITY, state.current_player, {"node_id": node_id})


def test_injected_invalid_legal_action_is_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    real_get_legal_actions = get_legal_actions

    def with_bogus_action(state: GameState) -> list[Action]:
        legal = real_get_legal_actions(state)
        return [*legal, _bogus_city(state)] if legal else legal

    monkeypatch.setattr(sys.modules[__name__], "get_legal_actions", with_bogus_action)
    with pytest.raises(pytest.fail.Exception, match=r"generated legal action .*BUILD_CITY.* failed to apply"):
        play_random_game(seed=0)


def test_action_budget_stops_a_stalled_game(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys.modules[__name__], "MAX_ACTIONS_PER_GAME", 25)
    with pytest.raises(pytest.fail.Exception, match=r"action budget of 25 exhausted .*seed 0, .*turn \d+, phase \w+"):
        play_random_game(seed=0)
