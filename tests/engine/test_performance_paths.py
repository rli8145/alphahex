from collections import Counter
from copy import deepcopy
from dataclasses import replace
from itertools import islice, product
from pickle import dumps, loads
from random import Random

import pytest

from catan_engine import rules
from catan_engine.actions import Action, ActionType, IllegalActionError, Phase
from catan_engine.board import Board, create_standard_board
from catan_engine.chance import RollOutcome, SeededChance, derive_seed
from catan_engine.dev_cards import DevCard
from catan_engine.observation import create_observation
from catan_engine.replay import ReplayRecorder, StopReason, state_digest
from catan_engine.resources import ALL_RESOURCES, HexType, Resource
from catan_engine.scoring import _recompute_longest_road, calculate_longest_road, total_vp, visible_vp
from catan_engine.state import GameConfig, GameState, initialize_game


# Replay results recorded on the unmodified engine at 314e82f.
FINAL_DIGESTS = {
    0: "cb29b69ad87807ed757f027a040cbdd0058a40a26cba45a9759d1c9364bc4d41",
    1: "e475c71129e20e3a384e9c113fc96eccc7052734b598933abf9ba491f2ac9f37",
    2: "18bd336546895c502c8e844c6758cfa241dd28fe66ad3937e3dd093fb2d464a6",
    3: "2a60c9cf0f5915529cf5c9be82254eb9cca21bc143b9003a286cc77c8b74cba2",
    4: "e76b94a8a1a879adf250e52b7fecffa3789ed15cd95bdd15f01e08e93f750424",
    5: "f7923285057648f6e4c16407df929374507071e7704802fa934f39a42901b2a9",
    7: "e01877db04a5fd2573b1ce3affe3e21a2da80cf93360dd40c65fe29c0c3f2d32",
    9: "532c826054bc0a43c051b0e6565cd62acd7c59fb42432ab53172e3f38624c97a",
    13: "79e9c42eb143890bae0578cc74068aa50849b046e0ad9f4851f15f84a48ac352",
    17: "8a77e505d30bf8ca298736fee6aa524d62c50f5e271f11fc236ecafa374a297f",
    23: "1853b0fcab30cd7c1b54bb0309cb14cfb0b3bf9a109845c747cdd42c30b34e7c",
    31: "36833293e74c8a9ac8da8c7e3214c595d814c94938063c0e4b614ae007385646",
}
# The builder policy reaches the rare actions far more often than uniform play.
# Computed with apply_action here and on the pre-T2.6 tree at 314e82f.
BUILDER_DIGESTS = {
    0: "c141e8f30c3270054a5a32ed68662c5edcb59cc863868e6af55c73ec2aa9ea15",
    2: "f14223a3c032a2407ea204ff785829cc4e67413a6cf6f850c1d0d5650324e1dc",
    4: "01e705a1b36f85c855c6ff891e8f8cbea4e24d6a0487bbdd6e87c8e576ab78f8",
    8: "c841dee97798da8ab9c793bc31367774b104c8b79f5235b5af2569b058ee378d",
}
SLOW_BUILDER_SEEDS = {2, 8}
BUILDER_PREFERRED = {
    ActionType.BUILD_ROAD,
    ActionType.BUILD_SETTLEMENT,
    ActionType.BUILD_CITY,
    ActionType.BUY_DEV_CARD,
    ActionType.PLAY_KNIGHT,
    ActionType.PLAY_ROAD_BUILDING,
    ActionType.PLAY_YEAR_OF_PLENTY,
    ActionType.PLAY_MONOPOLY,
}


def _uniform_choice(rng, legal):
    return rng.randrange(len(legal))


def _builder_choice(rng, legal):
    preferred = [index for index, action in enumerate(legal) if action.type in BUILDER_PREFERRED]
    if preferred and rng.random() < 0.7:
        return preferred[rng.randrange(len(preferred))]
    return rng.randrange(len(legal))


def _assert_search_position(search, full):
    assert search.action_log == []
    assert search.rng_seed == 0
    assert search.public_dev_card_plays() == full.public_dev_card_plays()
    # Compare every other field with the full state after accounting for where
    # each copy stores the public dev plays.
    players = [
        replace(player, played_dev_cards_before_log=original.played_dev_cards_before_log)
        for player, original in zip(search.players, full.players, strict=True)
    ]
    assert replace(search, action_log=full.action_log, rng_seed=full.rng_seed, players=players) == full


def _assert_uncached_scoring(before, after):
    lengths = [_recompute_longest_road(after.board, after, seat) for seat in (0, 1)]
    assert [calculate_longest_road(after.board, after, seat) for seat in (0, 1)] == lengths
    leaders = [seat for seat, length in enumerate(lengths) if length >= 5 and length == max(lengths)]
    road = leaders[0] if len(leaders) == 1 else before.longest_road_owner if leaders else None
    assert after.longest_road_owner == road

    knights = [player.played_knights for player in after.players]
    army = before.largest_army_owner
    if max(knights) >= 3 and knights[0] != knights[1]:
        army = knights.index(max(knights))
    assert after.largest_army_owner == army

    for seat, player in enumerate(after.players):
        visible = len(player.settlements) + 2 * len(player.cities)
        visible += 2 * (road == seat) + 2 * (army == seat)
        assert visible_vp(after, seat) == visible
        assert total_vp(after, seat) == visible + player.dev_cards[DevCard.VICTORY_POINT] + player.new_dev_cards[DevCard.VICTORY_POINT]


def _play_all_paths(seed, *, target_vp, choose):
    """Play one game on all three paths in step; return its digest and action counts."""
    config = GameConfig(
        starting_player=seed % 2, target_vp=target_vp, discard_limit=5,
        friendly_robber=seed % 3 == 0, balanced_dice=seed % 2 == 0,
    )
    initial = initialize_game(config, seed=derive_seed(seed, "board"))
    policies = [Random(derive_seed(seed, f"agent/{seat}")) for seat in (0, 1)]
    chance = SeededChance(seed)
    recorder = ReplayRecorder(initial, seed=seed)
    checked = initial
    fast = initial.clone()
    search = initial.clone_for_search()
    counts = Counter()
    for _ in range(2500):
        legal = rules.get_legal_actions(checked)
        fast_legal = rules.get_legal_actions(fast)
        search_legal = rules.get_legal_actions(search)
        assert legal == fast_legal == search_legal
        index = choose(policies[checked.current_player], legal)
        counts[legal[index].type] += 1
        before = search
        checked = rules.apply_action(checked, legal[index], chance=chance)
        fast = rules.apply_legal_action(fast, fast_legal[index], chance=chance)
        search = rules.apply_legal_action(search, search_legal[index], chance=chance, record_history=False)
        _assert_uncached_scoring(before, search)
        assert fast == checked
        assert state_digest(fast) == state_digest(checked)
        _assert_search_position(search, checked)
        assert checked.clone_for_search() == search
        recorder.record(checked)
        if checked.phase == Phase.GAME_OVER:
            assert rules.get_legal_actions(checked) == rules.get_legal_actions(fast) == rules.get_legal_actions(search) == []
            return recorder.finish(StopReason.FINISHED).result.final_state_digest, counts
    pytest.fail(f"seed {seed} did not finish within 2,500 actions")


@pytest.fixture
def unchecked_fast_path(monkeypatch):
    """Compare the fast path as production runs it, with only the cheap guard."""
    monkeypatch.setattr(rules, "CHECK_FAST_PATH", False)


@pytest.mark.parametrize("seed", FINAL_DIGESTS)
def test_checked_fast_and_search_play_match_baseline(seed, unchecked_fast_path):
    digest, _ = _play_all_paths(seed, target_vp=6, choose=_uniform_choice)
    assert digest == FINAL_DIGESTS[seed]


@pytest.mark.parametrize("seed", [
    pytest.param(seed, marks=pytest.mark.slow) if seed in SLOW_BUILDER_SEEDS else seed
    for seed in BUILDER_DIGESTS
])
def test_builder_play_matches_baseline_and_covers_rare_actions(seed, unchecked_fast_path):
    digest, counts = _play_all_paths(seed, target_vp=10, choose=_builder_choice)
    assert digest == BUILDER_DIGESTS[seed]
    for action_type in (
        ActionType.PLAY_ROAD_BUILDING,
        ActionType.PLAY_MONOPOLY,
        ActionType.PLAY_YEAR_OF_PLENTY,
        ActionType.PLAY_KNIGHT,
        ActionType.DISCARD,
    ):
        assert counts[action_type], action_type
    # The cheap guard's phase table has to admit every generated action type.
    assert set(counts) == set(ActionType)


def test_fast_path_skips_legal_generation_and_preserves_roll_validation(monkeypatch):
    state = initialize_game(seed=0)
    state.phase = Phase.ROLL
    roll, = rules.get_legal_actions(state)

    def forbidden(*args, **kwargs):
        pytest.fail("the fast path regenerated legal actions")

    with pytest.raises(IllegalActionError):
        rules.apply_action(state, replace(roll, player_id=1 - roll.player_id), outcome=RollOutcome(8))

    monkeypatch.setattr(rules, "CHECK_FAST_PATH", False)
    monkeypatch.setattr(rules, "get_legal_actions", forbidden)
    after = rules.apply_legal_action(state, roll, outcome=RollOutcome(8))
    assert after.dice_roll == 8
    assert after.action_log[-1]["chance"] == {"kind": "roll", "total": 8}
    with pytest.raises(ValueError, match="pass only one"):
        rules.apply_legal_action(state, roll, chance=SeededChance(0), outcome=RollOutcome(8))


def test_scoring_memos_are_transient_and_guard_direct_mutations():
    state = initialize_game(seed=0)
    state.players[0].roads.add(0)
    state.players[0].roads_remaining -= 1
    rules.update_awards(state)
    assert state._road_lengths[0] is not None

    for restored in (GameState.from_dict(state.to_dict()), loads(dumps(state)), deepcopy(state)):
        assert restored == state
        assert restored._road_lengths == (None, None)
        assert calculate_longest_road(restored.board, restored, 0) == 1

    clone = state.clone_for_search()
    clone.players[0].roads.add(1)
    assert calculate_longest_road(clone.board, clone, 0) == _recompute_longest_road(clone.board, clone, 0)
    assert calculate_longest_road(state.board, state, 0) == 1


def _chain(board):
    """A six-edge simple path whose middle node has a spare third edge."""
    def touching(node_id):
        return [(edge_id, edge.node_b if edge.node_a == node_id else edge.node_a)
                for edge_id, edge in sorted(board.edges.items()) if node_id in (edge.node_a, edge.node_b)]

    def paths(nodes, edges):
        if len(edges) == 6:
            yield edges, nodes
            return
        for edge_id, other in touching(nodes[-1]):
            if other not in nodes:
                yield from paths([*nodes, other], [*edges, edge_id])

    for start in sorted(board.nodes):
        for edges, nodes in paths([start], []):
            spare = [edge_id for edge_id, _ in touching(nodes[3]) if edge_id not in edges]
            if spare:
                return edges, nodes[3], spare[0]


def test_opponent_settlement_breaks_a_cached_road_on_the_clone_only():
    state = initialize_game(GameConfig(starting_player=0), seed=0)
    state.phase = Phase.MAIN
    state.setup_step = 8
    edges, middle, spur = _chain(state.board)
    state.players[0].roads.update(edges)
    state.players[0].roads_remaining -= len(edges)
    rules.update_awards(state)
    assert calculate_longest_road(state.board, state, 0) == 6
    assert state.longest_road_owner == 0
    assert (visible_vp(state, 0), total_vp(state, 0)) == (2, 2)
    warm = state._road_lengths[0]

    # The opponent connects to the middle of the chain and settles on it.
    clone = state.clone_for_search()
    assert clone._road_lengths[0] is warm
    clone.current_player = 1
    clone.players[1].roads.add(spur)
    clone.players[1].roads_remaining -= 1
    clone.players[1].resources.update(rules.SETTLEMENT_COST)
    build = next(action for action in rules.get_legal_actions(clone)
                 if action.type == ActionType.BUILD_SETTLEMENT and action.payload["node_id"] == middle)
    broken = rules.apply_legal_action(clone, build, record_history=False)

    assert calculate_longest_road(broken.board, broken, 0) == 3
    assert broken.longest_road_owner is None
    assert (visible_vp(broken, 0), total_vp(broken, 0)) == (0, 0)
    assert (visible_vp(broken, 1), total_vp(broken, 1)) == (1, 1)
    for source in (state, clone):
        assert source._road_lengths[0] is warm
        assert calculate_longest_road(source.board, source, 0) == 6
        assert source.longest_road_owner == 0
        assert total_vp(source, 0) == 2

    # An upgrade changes no blocked node, so the other player's entry is reused.
    entry = broken._road_lengths[0]
    broken.players[1].settlements.remove(middle)
    broken.players[1].cities.add(middle)
    assert calculate_longest_road(broken.board, broken, 0) == 3
    assert broken._road_lengths[0] is entry


def test_debug_fast_path_cross_checks_cached_lengths(monkeypatch):
    state = initialize_game(seed=0)
    state.phase = Phase.MAIN
    state.players[0].roads.add(0)
    assert calculate_longest_road(state.board, state, 0) == 1
    state._road_lengths = (state._road_lengths[0]._replace(length=9), None)
    end_turn = next(action for action in rules.get_legal_actions(state) if action.type == ActionType.END_TURN)

    monkeypatch.setattr(rules, "CHECK_FAST_PATH", True)
    with pytest.raises(AssertionError, match="stale road length"):
        rules.apply_legal_action(state, end_turn, record_history=False)


def test_search_clone_detaches_dynamic_fields_and_keeps_public_dev_history():
    state = initialize_game(GameConfig(starting_player=0), seed=4)
    state.phase = Phase.MAIN
    player = state.players[0]
    player.played_knights = 1
    player.played_dev_cards_before_log[DevCard.MONOPOLY] = 1
    player.dev_cards[DevCard.YEAR_OF_PLENTY] = 1
    play = next(action for action in rules.get_legal_actions(state) if action.type == ActionType.PLAY_YEAR_OF_PLENTY)
    full = rules.apply_action(state, play)
    search = full.clone_for_search()
    original = full.to_dict()
    _assert_search_position(search, full)
    assert search.players[0].played_dev_cards_before_log == {DevCard.MONOPOLY: 1, DevCard.YEAR_OF_PLENTY: 1}
    assert create_observation(search, 0) == create_observation(full, 0)
    assert GameState.from_dict(search.to_dict()) == search

    search.config.target_vp += 1
    search.board.robber_hex_id = (search.board.robber_hex_id + 1) % len(search.board.hexes)
    search.players[0].resources[Resource.WOOL] += 1
    search.players[0].dev_cards[DevCard.KNIGHT] += 1
    search.players[0].new_dev_cards[DevCard.KNIGHT] += 1
    search.players[0].played_dev_cards_before_log.clear()
    search.players[0].roads.add(0)
    search.players[0].settlements.add(0)
    search.players[0].cities.add(1)
    search.pending_discards.add(1)
    search.legal_steal_targets.append(1)
    search.dev_card_deck.clear()
    search.seven_roll_history.append(0)
    search.chance_counters.roll += 1
    assert full.to_dict() == original


def test_board_layout_indexes_are_read_only_and_scoped_to_each_layout():
    original = create_standard_board()
    assert repr(original) == f"Board(robber_hex_id={original.robber_hex_id})"
    hexes = dict(original.hexes)
    hexes[0] = replace(hexes[0], hex_type=HexType.ORE, number_token=12)
    altered = Board(hexes, original.nodes, original.edges, original.robber_hex_id)
    node = original.hexes[0].node_ids[0]

    assert altered.get_adjacent_nodes(node) == original.get_adjacent_nodes(node)
    assert (original.hexes[0], Resource.LUMBER) in original.production_for_roll(4)
    assert (altered.hexes[0], Resource.ORE) in altered.production_for_roll(12)
    assert all(tile.id != 0 for tile, _ in altered.production_for_roll(4))
    assert dict(altered.starting_resources(node))[Resource.ORE] == dict(original.starting_resources(node)).get(Resource.ORE, 0) + 1

    hexes.clear()
    assert 0 in altered.hexes
    with pytest.raises(TypeError):
        altered.hexes[0] = original.hexes[0]
    for clone in (altered.clone(), deepcopy(altered)):
        clone.robber_hex_id = 0
        assert altered.robber_hex_id != clone.robber_hex_id
        assert clone.production_for_roll(12) is altered.production_for_roll(12)


@pytest.mark.parametrize("roads_remaining", [1, 2])
def test_compound_road_building_matches_sequential_road_checks(roads_remaining):
    state = initialize_game(GameConfig(starting_player=0), seed=0)
    state.phase = Phase.MAIN
    state.players[0].roads.add(0)
    state.players[0].roads_remaining = roads_remaining
    state.players[0].dev_cards[DevCard.ROAD_BUILDING] = 1
    state.players[1].settlements.add(state.board.edges[0].node_a)
    edge_ids = sorted(state.board.edges)
    first_roads = [edge_id for edge_id in edge_ids if rules.can_build_road(state, 0, edge_id)]
    expected = [[edge_id] for edge_id in first_roads]
    if roads_remaining > 1:
        for first in first_roads:
            after_first = state.clone()
            after_first.players[0].roads.add(first)
            expected.extend([first, edge_id] for edge_id in edge_ids if rules.can_build_road(after_first, 0, edge_id))
    actual = [
        action.payload["edge_ids"] for action in rules.get_legal_actions(state)
        if action.type == ActionType.PLAY_ROAD_BUILDING
    ]
    assert first_roads
    assert actual == expected


@pytest.mark.parametrize("hand", [(4, 4, 4, 4, 4), (0, 2, 0, 3, 6)])
def test_discard_enumerates_the_same_bundles_in_count_order(hand):
    state = initialize_game(GameConfig(starting_player=0), seed=0)
    state.phase = Phase.DISCARD
    state.pending_discards = {0}
    state.players[0].resources.update(zip(ALL_RESOURCES, hand, strict=True))
    expected = [
        {resource.name: count for resource, count in zip(ALL_RESOURCES, counts, strict=True) if count}
        for counts in product(*(range(count + 1) for count in hand))
        if sum(counts) == sum(hand) // 2
    ]
    assert [action.payload["resources"] for action in rules.get_legal_actions(state)] == expected
    assert [action.payload["resources"] for action in rules.iter_discard_actions(state)] == expected


def test_large_discard_has_bounded_iteration_and_direct_checked_apply(monkeypatch):
    state = initialize_game(GameConfig(starting_player=0), seed=0)
    state.players[0].resources.update(dict.fromkeys(ALL_RESOURCES, 19))
    roll, = rules.get_legal_actions(replace(state, phase=Phase.ROLL))
    state = rules.apply_action(replace(state, phase=Phase.ROLL), roll, outcome=RollOutcome(7))
    visited = []
    action_cls = rules.Action

    def observe(*args):
        action = action_cls(*args)
        visited.append(action)
        return action

    monkeypatch.setattr(rules, "Action", observe)
    prefix = list(islice(rules.iter_discard_actions(state), 3))
    assert visited == prefix
    assert len(prefix) == 3

    def forbidden(*args, **kwargs):
        pytest.fail("checking a discard must not enumerate any bundles")

    monkeypatch.setattr(rules, "get_legal_actions", forbidden)
    monkeypatch.setattr(rules, "iter_discard_actions", forbidden)
    for action in prefix:
        assert rules.is_legal_action(state, action)
        after = rules.apply_action(state, action)
        assert after.phase == Phase.MOVE_ROBBER
        assert after.players[0].total_resources() == 48

    resources = prefix[0].payload["resources"]
    for payload in (
        None,
        [("resources", resources)],
        {"resources": {name: float(count) for name, count in resources.items()}},
        {"resources": {}},
        {"resources": {"ORE": 47}},
        {"resources": {**resources, "INVALID": 1}},
        {"resources": {**resources, "LUMBER": 0}},
        {"resources": resources, "extra": True},
        {"resources": list(resources.items())},
        {"resources": {**resources, next(iter(resources)): -1}},
        _bool_count_payload(state, resources),
    ):
        action = Action(ActionType.DISCARD, 0, payload)
        assert not rules.is_legal_action(state, action)
        with pytest.raises(IllegalActionError):
            rules.apply_action(state, action)
    assert not rules.is_legal_action(state, replace(prefix[0], player_id=1))
    for player_id in (0.0, False):
        assert not rules.is_legal_action(state, replace(prefix[0], player_id=player_id))


def _bool_count_payload(state, resources):
    """A bundle with the right total where only a bool count makes it illegal."""
    from catan_engine.resources import ALL_RESOURCES

    held = state.players[0].resources
    for name, count in resources.items():
        for resource in ALL_RESOURCES:
            if count >= 2 and resource.name not in resources and held[resource] >= 1:
                return {"resources": {**resources, name: count - 1, resource.name: True}}
    pytest.fail("fixture hand has no room for a bool-count bundle")
