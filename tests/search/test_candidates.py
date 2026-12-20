"""T0.6: MAIN-phase candidates keep guaranteed wins, END_TURN, and per-type coverage."""

from __future__ import annotations

import random
from collections import Counter

import pytest
from search_fixtures import (
    discard_state,
    end_turn_best_state,
    hidden_vp_draw_state,
    knight_win_state,
    many_actions_state,
    road_building_one_road_win_state,
    road_building_two_road_win_state,
    set_dev_cards,
    set_played_knights,
    trade_heavy_state,
    trade_only_state,
    two_road_near_win_state,
    winning_road_state,
    year_of_plenty_heavy_state,
)

import catan_bots.mcts_bot as mcts_bot
from catan_bots.mcts_bot import (
    DEFAULT_WEIGHTS,
    MCTSBot,
    _candidate_actions,
    _effective_budget,
    _immediate_winning_actions,
    _per_type_cap,
    _scored_main_candidates,
)
from catan_engine.actions import ActionType, action_key
from catan_engine.observation import create_observation
from catan_engine.rules import apply_action, get_legal_actions


def _bot(**kwargs) -> MCTSBot:
    return MCTSBot(use_value_network=False, weights=DEFAULT_WEIGHTS, **kwargs)


def _choose(bot: MCTSBot, state, seed: int = 0):
    return bot.choose_action(create_observation(state, state.current_player), get_legal_actions(state), random.Random(seed))


def _stolen(state) -> str | None:
    """The resource the last action stole, from its recorded chance outcome (T1.2 log)."""
    return state.action_log[-1].get("chance", {}).get("resource")


@pytest.fixture
def applied_actions(monkeypatch):
    """Records every successor the bot builds (search uses ``apply_legal_action``)."""
    calls: list = []
    original = mcts_bot.apply_legal_action

    def recording(state, action, rng=None, **kwargs):
        calls.append(action_key(action))
        return original(state, action, rng, **kwargs)

    monkeypatch.setattr(mcts_bot, "apply_legal_action", recording)
    return calls


def _candidates(state, branch_limit: int | None = None):
    legal = get_legal_actions(state)
    if branch_limit is None:
        branch_limit = _effective_budget(
            state, state.current_player, legal, iterations=4, rollout_depth=6, branch_limit=6
        ).branch_limit
    return legal, _candidate_actions(state, state.current_player, legal, branch_limit, DEFAULT_WEIGHTS, None, random.Random(0))


def test_winning_road_fixture_is_a_real_win() -> None:
    state, edge_id = winning_road_state()
    legal = get_legal_actions(state)
    road = next(a for a in legal if a.action_type == ActionType.BUILD_ROAD and a.payload["edge_id"] == edge_id)
    assert apply_action(state, road).winner == 0
    # The trap: Year of Plenty variants outnumber everything else.
    assert sum(a.action_type == ActionType.PLAY_YEAR_OF_PLENTY for a in legal) > 11


def test_winning_actions_detected_and_kept_as_candidates() -> None:
    state, edge_id = winning_road_state()
    legal = get_legal_actions(state)
    wins = _immediate_winning_actions(state, legal)
    assert edge_id in {a.payload.get("edge_id") for a in wins}
    assert all(apply_action(state, a).winner == 0 for a in wins)
    _legal, candidates = _candidates(state)
    # Every proven win plus END_TURN, nothing else.
    end_turn = [a for a in legal if a.action_type == ActionType.END_TURN]
    assert sorted(map(action_key, candidates)) == sorted(map(action_key, wins + end_turn))


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_bot_plays_the_winning_road(seed: int) -> None:
    state, _edge_id = winning_road_state()
    legal = get_legal_actions(state)
    action = _bot().choose_action(create_observation(state, 0), legal, random.Random(seed))
    assert action.action_type == ActionType.BUILD_ROAD
    assert apply_action(state, action).winner == 0


def test_no_false_wins_without_enough_vp() -> None:
    state = year_of_plenty_heavy_state()
    assert _immediate_winning_actions(state, get_legal_actions(state)) == []


def test_random_actions_never_count_as_guaranteed_wins() -> None:
    state, _edge_id = winning_road_state()
    legal = [a for a in get_legal_actions(state) if a.action_type == ActionType.END_TURN]
    assert _immediate_winning_actions(state, legal) == []


@pytest.mark.parametrize("branch_limit", [2, 4, 6])
def test_trade_only_state_keeps_end_turn(branch_limit: int) -> None:
    state = trade_only_state()
    legal, candidates = _candidates(state, branch_limit)
    assert {a.action_type for a in legal} == {ActionType.MARITIME_TRADE, ActionType.END_TURN}
    assert len(legal) > branch_limit
    assert len(candidates) == branch_limit
    assert any(a.action_type == ActionType.END_TURN for a in candidates)


def test_trade_heavy_state_keeps_end_turn_and_every_type() -> None:
    state = trade_heavy_state()
    legal, candidates = _candidates(state)
    assert any(a.action_type == ActionType.END_TURN for a in candidates)
    legal_types = {a.action_type for a in legal}
    assert len(legal_types) <= len(candidates)
    assert {a.action_type for a in candidates} == legal_types


@pytest.mark.parametrize("branch_limit", [3, 6, 11])
def test_one_type_cannot_fill_the_cap(branch_limit: int) -> None:
    state = year_of_plenty_heavy_state()
    legal, candidates = _candidates(state, branch_limit)
    assert len(candidates) == min(branch_limit, len(legal))
    counts = Counter(a.action_type for a in candidates)
    assert counts[ActionType.END_TURN] == 1
    assert counts[ActionType.BUILD_ROAD] >= 1
    # While another type still has unselected actions, no type exceeds the per-type cap.
    leftover_types = {a.action_type for a in legal if a not in candidates}
    for action_type, count in counts.items():
        if leftover_types - {action_type}:
            assert count <= _per_type_cap(branch_limit), (action_type, count)


def test_candidates_are_unique_and_legal() -> None:
    for state in (trade_heavy_state(), trade_only_state(), year_of_plenty_heavy_state()):
        legal, candidates = _candidates(state)
        keys = [repr(a) for a in candidates]
        assert len(keys) == len(set(keys))
        assert all(a in legal for a in candidates)


# --- Guaranteed wins: Road Building, knights, hidden VP draws ------------------------------


def test_one_road_road_building_win() -> None:
    state = road_building_one_road_win_state()
    wins = _immediate_winning_actions(state, get_legal_actions(state))
    assert any(len(a.payload["edge_ids"]) == 1 for a in wins)
    assert all(a.action_type == ActionType.PLAY_ROAD_BUILDING for a in wins)
    assert all(apply_action(state, a).winner == 0 for a in wins)
    action = _choose(_bot(), state)
    assert apply_action(state, action).winner == 0


def test_two_road_road_building_win() -> None:
    state = road_building_two_road_win_state()
    legal = get_legal_actions(state)
    wins = _immediate_winning_actions(state, legal)
    assert wins and all(len(a.payload["edge_ids"]) == 2 for a in wins)
    assert all(apply_action(state, a).winner == 0 for a in wins)
    # No single-road play wins here, and every non-detected action really doesn't win.
    assert all(apply_action(state, a).winner is None for a in legal if a not in wins)
    action = _choose(_bot(), state)
    assert apply_action(state, action).winner == 0


def test_knight_largest_army_win_across_steal_outcomes() -> None:
    state = knight_win_state()
    wins = _immediate_winning_actions(state, get_legal_actions(state))
    stealing = [a for a in wins if a.payload.get("target_player") is not None]
    assert stealing, "fixture must offer a knight that steals"
    for action in stealing:
        stolen = set()
        for seed in range(12):
            next_state = apply_action(state, action, random.Random(seed))
            assert next_state.winner == 0
            stolen.add(_stolen(next_state))
        assert len(stolen) > 1, "steal outcome should vary while the win doesn't"
    action = _choose(_bot(), state)
    assert action.action_type == ActionType.PLAY_KNIGHT
    assert apply_action(state, action, random.Random(99)).winner == 0


def test_hidden_vp_draw_is_not_a_guaranteed_win() -> None:
    state = hidden_vp_draw_state()
    legal = get_legal_actions(state)
    buy = next(a for a in legal if a.action_type == ActionType.BUY_DEV_CARD)
    assert apply_action(state, buy, random.Random(0)).winner == 0  # it would win, but only because of the hidden deck
    assert _immediate_winning_actions(state, legal) == []
    candidates = _candidate_actions(state, 0, legal, 6, DEFAULT_WEIGHTS, None, random.Random(0))
    assert {a.action_type for a in candidates} == {ActionType.BUY_DEV_CARD, ActionType.END_TURN}


def test_all_proven_wins_and_end_turn_survive_any_cap() -> None:
    state = road_building_one_road_win_state()
    legal = get_legal_actions(state)
    wins = _immediate_winning_actions(state, legal)
    assert len(wins) > 3
    for limit in (1, 3):
        scored = _scored_main_candidates(state, 0, legal, limit, DEFAULT_WEIGHTS, None, random.Random(0))
        kept = [item.action for item in scored]
        assert all(win in kept for win in wins)
        assert sum(a.action_type == ActionType.END_TURN for a in kept) == 1
        assert len(kept) == len(wins) + 1


# --- END_TURN competes at the root -----------------------------------------------------------


def _record_for(evaluations: dict, action) -> dict:
    return evaluations[action_key(action)]


def test_first_visit_main_is_opt_in() -> None:
    assert mcts_bot.FIRST_VISIT_VERSION == 1
    assert _bot().first_visit_main is False
    assert _bot(first_visit_main=True).first_visit_main is True


def test_first_visit_main_covers_even_zero_prior_moves() -> None:
    def concentrated(obs, actions):
        return [1.] + [0.] * (len(actions) - 1)

    bot = _bot(iterations=6, branch_limit=6, root_policy=concentrated, first_visit_main=True)
    _choose(bot, trade_only_state())
    assert [item["visits"] for item in bot.last_root_evaluations.values()] == [1] * 6


def test_root_evaluates_every_candidate_including_end_turn() -> None:
    state = trade_only_state()
    bot = _bot(iterations=1, branch_limit=6)
    action = _choose(bot, state)
    evaluations = bot.last_root_evaluations
    assert evaluations is not None and len(evaluations) == 6
    assert any(item["label"] == "END_TURN" for item in evaluations.values())
    assert all(item["initial_value"] is not None for item in evaluations.values())
    # With one iteration the only rollout goes to the best-evaluated child, not list order.
    best_initial = max(item["initial_value"] for item in evaluations.values())
    visited = [item for item in evaluations.values() if item["visits"] == 1]
    assert len(visited) == 1 and visited[0]["initial_value"] == best_initial
    # The final choice compares Q (preview counted as one pseudo-visit), not visits.
    assert _record_for(evaluations, action)["q"] == max(item["q"] for item in evaluations.values())


def test_final_choice_survives_a_reversing_first_rollout() -> None:
    # Review case: trade-only, seed 0, 1 iteration, cap 2. The first rollout drops the
    # visited child's Q below END_TURN's preview, so END_TURN must be played.
    state = trade_only_state()
    bot = _bot(iterations=1, branch_limit=2)
    action = _choose(bot, state, seed=0)
    evaluations = bot.last_root_evaluations
    visited = next(item for item in evaluations.values() if item["visits"] == 1)
    assert visited["initial_value"] > visited["q"]
    assert action.action_type == ActionType.END_TURN
    assert _record_for(evaluations, action)["visits"] == 0


def test_final_root_choice_prefers_q_over_a_single_visit() -> None:
    from catan_bots.mcts_bot import _final_root_choice, _Node

    state = trade_only_state()
    visited = _Node(state=state, player_id=0, initial_value=0.885, visits=1, value=0.876)
    fresh = _Node(state=state, player_id=0, initial_value=0.882)
    assert _final_root_choice([visited, fresh]) is fresh
    # Lazy (non-MAIN) roots keep the most-visited rule.
    lazy_a = _Node(state=state, player_id=0, visits=3, value=1.5)
    lazy_b = _Node(state=state, player_id=0, visits=1, value=0.9)
    assert _final_root_choice([lazy_a, lazy_b]) is lazy_a


@pytest.mark.parametrize("branch_limit", [1, 6])
def test_end_turn_wins_when_it_evaluates_best(branch_limit: int) -> None:
    state = end_turn_best_state()
    action = _choose(_bot(iterations=1, branch_limit=branch_limit), state)
    assert action.action_type == ActionType.END_TURN


@pytest.mark.parametrize("fixture,branch_limit", [("trade_heavy", 1), ("many_actions", 6)])
def test_reserved_set_survives_small_caps(fixture: str, branch_limit: int) -> None:
    # END_TURN and one representative per available type are kept even when that
    # exceeds the cap (review: cap 1 dropped END_TURN; cap 6 with 9 types lost 3).
    state = trade_heavy_state() if fixture == "trade_heavy" else many_actions_state()
    legal = get_legal_actions(state)
    legal_types = {a.action_type for a in legal}
    assert len(legal_types) > branch_limit
    scored = _scored_main_candidates(state, 0, legal, branch_limit, DEFAULT_WEIGHTS, None, random.Random(0))
    assert {item.action.action_type for item in scored} == legal_types
    assert len(scored) == len(legal_types)


def test_cap_of_one_lets_the_search_pick_the_build() -> None:
    # With the reserved set, a cap of 1 no longer forces END_TURN or a build: the search
    # decides. The city is the best move in this position.
    state = trade_heavy_state()
    assert _choose(_bot(iterations=1, branch_limit=1), state).action_type == ActionType.BUILD_CITY


# --- Cost ------------------------------------------------------------------------------------


def test_discard_candidates_build_no_successors(applied_actions) -> None:
    state = discard_state()
    legal = get_legal_actions(state)
    assert len(legal) > 100
    candidates = _candidate_actions(state, 0, legal, 6, DEFAULT_WEIGHTS, None, random.Random(0))
    # Ranked by the cheap discard rule, still without building any successor.
    assert candidates == sorted(legal, key=mcts_bot._discard_cost)[:6]
    assert applied_actions == []


@pytest.mark.parametrize("branch_limit", [6, 14])
def test_main_previews_are_bounded_per_type(applied_actions, branch_limit: int) -> None:
    state = many_actions_state()
    legal = get_legal_actions(state)
    types = {a.action_type for a in legal}
    assert len(legal) > 60  # ~69 since T2.2 canonical Year of Plenty (15 variants)
    _candidate_actions(state, 0, legal, branch_limit, DEFAULT_WEIGHTS, None, random.Random(0))
    per_type = max(2, -(-branch_limit // len(types)))
    distinct_dev_cards = len(set(state.dev_card_deck))  # BUY_DEV_CARD is scored by expectation
    assert len(applied_actions) <= per_type * len(types) + distinct_dev_cards
    assert len(applied_actions) < len(legal) // 3


def test_win_scan_successors_are_reused(applied_actions) -> None:
    state = two_road_near_win_state()
    legal = get_legal_actions(state)
    _candidate_actions(state, 0, legal, 2, DEFAULT_WEIGHTS, None, random.Random(0))
    roads = [action_key(a) for a in legal if a.action_type == ActionType.BUILD_ROAD]
    assert all(applied_actions.count(key) == 1 for key in roads), applied_actions


# --- Chance and hidden information in search ------------------------------------------------


def test_search_does_not_consume_the_callers_rng() -> None:
    state = trade_heavy_state()
    rng = random.Random(5)
    before = rng.getstate()
    _bot().choose_action(create_observation(state, 0), get_legal_actions(state), rng)
    assert rng.getstate() == before


def test_knight_preview_is_an_expectation_over_the_victims_hand() -> None:
    # T3.2: a stealing knight is a chance action. Its root value is the exact expectation
    # over the victim's hand, so it can't replay (or depend on) the real steal.
    state = knight_win_state()
    set_played_knights(state, 0, 0)  # no Largest Army: knights are ordinary moves here
    legal = get_legal_actions(state)
    from dataclasses import replace

    chance = replace(mcts_bot.DEFAULT_HEURISTIC_OPTIONS, chance=True)  # chance nodes are opt-in
    values = set()
    for seed in range(6):
        bot = _bot(iterations=1, branch_limit=len(legal), heuristic_options=chance)
        bot.choose_action(create_observation(state, 0), legal, random.Random(seed))
        knights = [
            record
            for record in bot.last_root_evaluations.values()
            if record["action"]["action_type"] == "PLAY_KNIGHT" and record["action"]["payload"].get("target_player") is not None
        ]
        assert knights
        values.add(tuple(sorted(round(record["initial_value"], 12) for record in knights)))
    assert len(values) == 1


def test_hidden_deck_order_does_not_change_the_decision() -> None:
    state = hidden_vp_draw_state()
    swapped = hidden_vp_draw_state()
    deck = swapped.dev_card_deck
    deck[0], deck[5] = deck[5], deck[0]  # the VP card is no longer on top
    assert state.dev_card_deck[0] != swapped.dev_card_deck[0]
    for seed in range(4):
        bots = [_bot(iterations=4), _bot(iterations=4)]
        actions = [
            bot.choose_action(create_observation(st, 0), get_legal_actions(st), random.Random(seed))
            for bot, st in zip(bots, (state, swapped), strict=True)
        ]
        assert actions[0] == actions[1]
        assert bots[0].last_root_evaluations == bots[1].last_root_evaluations
    buy = next(r for r in bots[0].last_root_evaluations.values() if r["label"] == "BUY_DEV_CARD")
    assert buy["initial_value"] < 1.0  # scored by expectation, not by the winning top card


def test_root_records_are_keyed_by_action() -> None:
    # Road Building pairs that share a first edge used to overwrite each other.
    from catan_engine.dev_cards import DevCard

    state = road_building_two_road_win_state()
    set_dev_cards(state, 0, DevCard.VICTORY_POINT, 0)  # no win: the search must run
    legal = get_legal_actions(state)
    assert _immediate_winning_actions(state, legal) == []
    bot = _bot(iterations=2, branch_limit=6)
    bot.choose_action(create_observation(state, 0), legal, random.Random(0))
    records = bot.last_root_evaluations
    labels = [record["label"] for record in records.values()]
    assert len(set(labels)) < len(labels), "fixture should produce colliding policy labels"
    by_key = {action_key(a): a for a in legal}
    for key, record in records.items():
        assert by_key[key].to_dict() == record["action"]


# --- Setup and robber roots keep the original search -----------------------------------------


def test_setup_root_is_not_eagerly_evaluated() -> None:
    # Setup keeps the original lazy, list-order search: no initial values, and the first
    # iterations visit the top setup-score candidates in order. (The exact node depends on
    # the search's own random stream, so it is not pinned to legacy's choice.)
    from catan_engine.state import initialize_game

    state = initialize_game(seed=0)
    legal = get_legal_actions(state)
    bot = _bot()
    action = _choose(bot, state)
    records = bot.last_root_evaluations
    assert all(r["initial_value"] is None for r in records.values())
    budget = _effective_budget(state, state.current_player, legal, iterations=4, rollout_depth=6, branch_limit=6)
    assert sum(1 for r in records.values() if r["visits"] > 0) == min(budget.iterations, budget.branch_limit)
    ranked = sorted(legal, key=lambda a: mcts_bot._setup_settlement_score(state, state.current_player, a.payload["node_id"]), reverse=True)
    assert action in ranked[: budget.branch_limit]


def test_robber_root_covers_candidates_in_order() -> None:
    from catan_engine.actions import Action

    state = end_turn_best_state()
    state.phase = mcts_bot.Phase.ROLL
    from catan_engine.chance import RollOutcome

    state = apply_action(state, Action(ActionType.ROLL_DICE, 0), outcome=RollOutcome(7))
    assert state.phase == mcts_bot.Phase.MOVE_ROBBER
    legal = get_legal_actions(state)
    bot = _bot()
    _choose(bot, state)
    records = bot.last_root_evaluations
    assert all(r["initial_value"] is None for r in records.values())
    budget = _effective_budget(state, 0, legal, iterations=4, rollout_depth=6, branch_limit=6)
    visited = sum(1 for r in records.values() if r["visits"] > 0)
    assert visited == min(budget.iterations, budget.branch_limit)


# --- Reproducibility across processes -------------------------------------------------------

_DECISION_SCRIPT = """
import random, sys
sys.path[:0] = [{packages!r}, {tests!r}]
from search_fixtures import trade_heavy_state
from catan_bots.mcts_bot import DEFAULT_WEIGHTS, MCTSBot, _search_rng
from catan_engine.actions import action_key
from catan_engine.observation import create_observation
from catan_engine.rules import get_legal_actions
state = trade_heavy_state()
bot = MCTSBot(use_value_network=False, weights=DEFAULT_WEIGHTS)
action = bot.choose_action(create_observation(state, 0), get_legal_actions(state), random.Random(7))
print(_search_rng(random.Random(7)).random())
print(action_key(action))
print(sorted((repr(k), round(v["q"], 12), v["visits"]) for k, v in bot.last_root_evaluations.items()))
"""


def test_fixed_seed_decision_is_identical_across_processes() -> None:
    import os
    import subprocess
    import sys
    from pathlib import Path

    here = Path(__file__).resolve().parent
    script = _DECISION_SCRIPT.format(packages=str(here.parents[1] / "packages"), tests=str(here))
    outputs = []
    for hash_seed in ("1", "2"):
        env = {**os.environ, "PYTHONHASHSEED": hash_seed}
        completed = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, env=env, check=True)
        outputs.append(completed.stdout)
    assert outputs[0] == outputs[1]
    assert outputs[0].strip()


def test_hidden_allocation_does_not_change_the_search() -> None:
    # Review case: swapping the opponent's hidden card with a deck card leaves player 0's
    # observation unchanged, so the search (fixed seed and budget) must not change.
    from catan_engine.dev_cards import DevCard
    from catan_engine.observation import create_observation, observation_to_dict

    worlds = []
    for opponent_card in (DevCard.KNIGHT, DevCard.VICTORY_POINT):
        state = trade_heavy_state()
        set_dev_cards(state, 1, opponent_card, 1)
        worlds.append(state)
    assert worlds[0].dev_card_deck != worlds[1].dev_card_deck
    assert observation_to_dict(create_observation(worlds[0], 0)) == observation_to_dict(create_observation(worlds[1], 0))
    results = []
    for state in worlds:
        bot = _bot(iterations=6)
        action = bot.choose_action(create_observation(state, 0), get_legal_actions(state), random.Random(3))
        results.append((action_key(action), bot.last_root_evaluations))
    assert results[0] == results[1]
    buy = next(r for r in results[0][1].values() if r["label"] == "BUY_DEV_CARD")
    assert buy["initial_value"] is not None


# --- Determinization on real logged games (review: the cleared log broke it) -----------------


def test_logged_dev_plays_determinize_without_fallback() -> None:
    from catan_engine.observation import create_observation, determinize
    from search_fixtures import logged_dev_plays_state

    state = logged_dev_plays_state()
    played = {entry["action_type"] for entry in state.action_log}
    assert {"PLAY_YEAR_OF_PLENTY", "PLAY_MONOPOLY", "PLAY_ROAD_BUILDING"} <= played
    # The old pattern (clone, then clear the log) loses those plays and can't determinize.
    stale = state.clone()
    stale.action_log = []
    with pytest.raises(ValueError):
        determinize(create_observation(stale, 0), random.Random(0))
    bot = _bot()
    _choose(bot, state)  # strict mode (conftest) raises on any fallback
    assert bot.determinize_fallbacks == 0 and not bot.last_determinize_fallback
    assert bot.last_decision_info()["determinize_fallback"] is False


def test_hidden_allocation_does_not_change_the_search_after_logged_plays() -> None:
    from catan_engine.dev_cards import DevCard
    from catan_engine.observation import create_observation, observation_to_dict
    from search_fixtures import logged_dev_plays_state

    worlds = []
    for opponent_card in (DevCard.KNIGHT, DevCard.VICTORY_POINT):
        state = logged_dev_plays_state()
        set_dev_cards(state, 1, opponent_card, 1)
        worlds.append(state)
    assert worlds[0].dev_card_deck != worlds[1].dev_card_deck
    assert observation_to_dict(create_observation(worlds[0], 0)) == observation_to_dict(create_observation(worlds[1], 0))
    results = []
    for state in worlds:
        bot = _bot(iterations=6)
        action = bot.choose_action(create_observation(state, 0), get_legal_actions(state), random.Random(3))
        results.append((action_key(action), bot.last_root_evaluations))
    assert results[0] == results[1]


def test_no_determinize_fallback_in_real_self_play() -> None:
    from catan_engine.state import GameConfig
    from catan_eval.runner import play_game

    public_plays = 0
    for seed in (0, 1, 2):
        # Strict mode makes any fallback an agent crash, which the runner reports.
        game = play_game(("heuristic", "heuristic"), seed=seed, config=GameConfig(target_vp=8), max_turns=300)
        assert game.failure is None, game.failure
        public_plays += sum(
            entry["action_type"] in {"PLAY_YEAR_OF_PLENTY", "PLAY_MONOPOLY", "PLAY_ROAD_BUILDING"}
            for entry in game.state.action_log
        )
    assert public_plays > 0, "games should exercise logged public dev-card plays"


def test_explicit_deadline_margin_contract():
    assert mcts_bot.DEADLINE_MARGIN_VERSION == 1
    assert mcts_bot.DeadlineMargin(250).ms == 250
    for invalid in (0, -1, True, 1.5, 60001):
        with pytest.raises(ValueError):
            mcts_bot.DeadlineMargin(invalid)


def test_explicit_soft_stop_keeps_default_and_half_budget_limit():
    fixed = mcts_bot.DeadlineMargin(250)
    for budget in (1.5, 5., 15.):
        assert mcts_bot._soft_deadline(0., budget) == budget - .1
        assert mcts_bot._soft_deadline(0., budget, fixed) == budget - .25
    assert mcts_bot._soft_deadline(0., .1, fixed) == .05
    assert _bot().deadline_margin is None
