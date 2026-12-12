from collections import Counter
from copy import deepcopy
from dataclasses import fields, replace
from functools import lru_cache
from random import Random

import pytest

from catan_engine.actions import Action, ActionType, Phase
from catan_engine.board import Board, Port, create_standard_board, standard_geometry
from catan_engine.chance import SeededChance, outcome_from_dict
from catan_engine.dev_cards import DevCard
from catan_engine.observation import OBSERVATION_SCHEMA, create_observation, determinize
from catan_engine.resources import Resource
from catan_engine.rules import apply_action, get_legal_actions, maritime_trade_ratio, pending_chance
from catan_engine.robber import eligible_steal_targets
from catan_engine.scoring import calculate_longest_road, total_vp, update_awards, visible_vp
from catan_engine.state import GameConfig, GameState, initialize_game
from catan_ml._validation import validate_record
from catan_ml.dataset import TrainingDataset
from catan_ml.schema import TRAINING_DATA_VERSION, canonical_action_id
from catan_ml.symmetry import (
    IDENTITY,
    SYMMETRIES,
    augment_records,
    compose,
    inverse,
    symmetric_records,
    transform_action,
    transform_action_id,
    transform_board,
    transform_observation,
    transform_record,
    transform_state,
)

ROTATE_60 = SYMMETRIES[1]
MIRROR = SYMMETRIES[6]
STATES_PER_PHASE = 15
STATES_PER_ACTION_TYPE = 4
CONFIGS = (
    GameConfig(),
    GameConfig(target_vp=8, discard_limit=5, friendly_robber=False),
    GameConfig(target_vp=10, discard_limit=7, balanced_dice=True, starting_player=1),
    GameConfig(target_vp=6, friendly_robber=False, starting_player=1),
)
_WEIGHTS = {
    ActionType.BUILD_SETTLEMENT: 60,
    ActionType.BUILD_CITY: 60,
    ActionType.BUILD_ROAD: 12,
    ActionType.BUY_DEV_CARD: 20,
    ActionType.PLAY_KNIGHT: 20,
    ActionType.PLAY_ROAD_BUILDING: 20,
    ActionType.PLAY_YEAR_OF_PLENTY: 20,
    ActionType.PLAY_MONOPOLY: 20,
    ActionType.MARITIME_TRADE: 6,
    ActionType.END_TURN: 8,
}


def _choose(actions: list[Action], rng: Random) -> Action:
    # Weight by type, so the many variants of one type do not crowd out the rest.
    counts = Counter(action.type for action in actions)
    weights = [_WEIGHTS.get(action.type, 1) / counts[action.type] for action in actions]
    return rng.choices(actions, weights=weights, k=1)[0]


def _trajectory(seed: int) -> list[GameState]:
    state = initialize_game(deepcopy(CONFIGS[seed % len(CONFIGS)]), seed=seed)
    chance, rng = SeededChance(seed), Random(seed)
    states = [state]
    for _ in range(900):
        actions = get_legal_actions(state)
        if not actions:
            break
        action = _choose(actions, rng)
        state = apply_action(state, action, **({"chance": chance} if pending_chance(state, action) else {}))
        states.append(state)
    return states


def _road_building_states(states: list[GameState]) -> list[GameState]:
    """The engine places both roads at once; cover the free-road counter too."""
    result = []
    for state in states:
        for pending in (1, 2):
            variant = state.clone()
            variant.pending_road_building = pending
            result.append(variant)
    return result


@lru_cache(maxsize=1)
def _sample() -> tuple[GameState, ...]:
    by_phase: dict[Phase, list[GameState]] = {phase: [] for phase in Phase}
    by_main_action: dict[ActionType, list[GameState]] = {}
    for seed in range(24):
        for state in _trajectory(seed):
            by_phase[state.phase].append(state)
            if state.phase == Phase.MAIN:
                for action_type in {action.type for action in get_legal_actions(state)}:
                    by_main_action.setdefault(action_type, []).append(state)
    rng = Random(0)
    sample: list[GameState] = []
    for phase in Phase:
        pool = by_phase[phase]
        sample.extend(rng.sample(pool, min(STATES_PER_PHASE, len(pool))))
    for action_type in sorted(by_main_action):
        pool = by_main_action[action_type]
        sample.extend(rng.sample(pool, min(STATES_PER_ACTION_TYPE, len(pool))))
    sample.extend(_road_building_states(rng.sample(by_phase[Phase.MAIN], 10)))
    return tuple(sample)


def _ids(actions) -> set[str]:
    return {canonical_action_id(action) for action in actions}


def _representative(actions: list[Action], rng: Random) -> list[Action]:
    """One action of every type present, the longest road pair, and a few more."""
    by_type: dict[ActionType, list[Action]] = {}
    for action in actions:
        by_type.setdefault(action.type, []).append(action)
    chosen = [rng.choice(group) for group in by_type.values()]
    pairs = [a for a in by_type.get(ActionType.PLAY_ROAD_BUILDING, []) if len(a.payload["edge_ids"]) == 2]
    if pairs:
        chosen.append(rng.choice(pairs))
    chosen.extend(rng.sample(actions, min(2, len(actions))))
    return chosen


def _outcome(state: GameState, action: Action):
    pending = pending_chance(state, action)
    if pending is None:
        return None
    kind, ordinal, inputs = pending
    return getattr(SeededChance(991), kind.value)(ordinal, inputs)


# --- the permutations and the group ---


def _assert_automorphism(symmetry, board: Board) -> None:
    hex_map, node_map, edge_map = symmetry.hex_map, symmetry.node_map, symmetry.edge_map
    assert sorted(hex_map) == list(range(19))
    assert sorted(node_map) == list(range(54))
    assert sorted(edge_map) == list(range(72))
    for hex_id, tile in board.hexes.items():
        assert {node_map[n] for n in tile.node_ids} == set(board.hexes[hex_map[hex_id]].node_ids)
    for node_id, node in board.nodes.items():
        image = board.nodes[node_map[node_id]]
        assert {hex_map[h] for h in node.hex_ids} == set(image.hex_ids)
        assert {edge_map[e] for e in node.edge_ids} == set(image.edge_ids)
        assert {node_map[n] for n in board.get_adjacent_nodes(node_id)} == set(board.get_adjacent_nodes(node_map[node_id]))
    for edge_id, edge in board.edges.items():
        image = board.edges[edge_map[edge_id]]
        assert {node_map[edge.node_a], node_map[edge.node_b]} == {image.node_a, image.node_b}
        assert {hex_map[h] for h in edge.hex_ids} == set(image.hex_ids)


def test_twelve_distinct_automorphisms():
    board = create_standard_board(seed=3)
    assert len(SYMMETRIES) == 12
    assert [s.index for s in SYMMETRIES] == list(range(12))
    assert len({s.node_map for s in SYMMETRIES}) == 12
    assert len({s.edge_map for s in SYMMETRIES}) == 12
    assert len({s.hex_map for s in SYMMETRIES}) == 12
    for symmetry in SYMMETRIES:
        _assert_automorphism(symmetry, board)


def test_permutations_are_the_stated_isometries():
    centers, corners = standard_geometry()
    half_root_three = 3**0.5 / 2
    for symmetry in SYMMETRIES:
        cos, sin = ((1, 0), (0.5, half_root_three), (-0.5, half_root_three), (-1, 0),
                    (-0.5, -half_root_three), (0.5, -half_root_three))[symmetry.rotation]
        for positions, mapping in ((centers, symmetry.hex_map), (corners, symmetry.node_map)):
            for old, (x, y) in enumerate(positions):
                y = -y if symmetry.reflected else y
                assert positions[mapping[old]] == pytest.approx((x * cos - y * sin, x * sin + y * cos), abs=1e-5)


def test_standard_geometry_matches_board_topology():
    centers, corners = standard_geometry()
    for tile in create_standard_board().hexes.values():
        cx, cy = centers[tile.id]
        for node_id in tile.node_ids:
            x, y = corners[node_id]
            assert (x - cx) ** 2 + (y - cy) ** 2 == pytest.approx(1, abs=1e-5)


def _power(symmetry, count):
    result = IDENTITY
    for _ in range(count):
        result = compose(symmetry, result)
    return result


def test_group_laws():
    assert IDENTITY.node_map == tuple(range(54))
    assert IDENTITY.edge_map == tuple(range(72))
    assert IDENTITY.hex_map == tuple(range(19))
    for g in SYMMETRIES:
        assert compose(IDENTITY, g) == g == compose(g, IDENTITY)
        assert compose(g, inverse(g)) == IDENTITY == compose(inverse(g), g)
        for h in SYMMETRIES:
            product = compose(g, h)
            assert product in SYMMETRIES
            assert product.reflected == (g.reflected != h.reflected)
            for name in ("hex_map", "node_map", "edge_map"):
                outer, inner = getattr(g, name), getattr(h, name)
                assert getattr(product, name) == tuple(outer[item] for item in inner)
            for k in SYMMETRIES:
                assert compose(compose(g, h), k) == compose(g, compose(h, k))
    assert [_power(ROTATE_60, n) for n in range(6)] == list(SYMMETRIES[:6])
    assert _power(ROTATE_60, 6) == IDENTITY
    for mirror in SYMMETRIES[6:]:
        assert mirror != IDENTITY and compose(mirror, mirror) == IDENTITY
    assert compose(MIRROR, ROTATE_60) == compose(inverse(ROTATE_60), MIRROR)


# --- hand-checked fixture ---


def test_hand_checked_ports_robber_and_tokens():
    """Fixed board. Hexes 0, 2, 11, 18, 16 and 7 are its six corner tiles."""
    state = initialize_game(GameConfig(), seed=0)
    state.board = create_standard_board()
    state.board.robber_hex_id = 0
    state.players[0].settlements = {6}
    state.pending_setup_node = 6
    lumber_port = Port("resource", Resource.LUMBER, 2)
    assert state.board.nodes[6].port == state.board.nodes[7].port == lumber_port
    tile = state.board.hexes[0]

    # One step takes corner tile 0 to 2, and its port nodes (6, 7) to (36, 30).
    rotated = transform_state(state, ROTATE_60)
    assert [ROTATE_60.hex_map[h] for h in (0, 2, 11, 18, 16, 7, 9)] == [2, 11, 18, 16, 7, 0, 9]
    assert rotated.board.robber_hex_id == 2
    assert rotated.board.nodes[36].port == rotated.board.nodes[30].port == lumber_port
    assert (rotated.board.hexes[2].hex_type, rotated.board.hexes[2].number_token) == (tile.hex_type, tile.number_token)
    assert rotated.players[0].settlements == {36}
    assert rotated.pending_setup_node == 36

    # The mirror swaps corner tiles 0 and 16, and sends nodes (6, 7) to (11, 10).
    mirrored = transform_state(state, MIRROR)
    assert [MIRROR.hex_map[h] for h in (0, 2, 11, 18, 16, 7, 9)] == [16, 18, 11, 2, 0, 7, 9]
    assert mirrored.board.robber_hex_id == 16
    assert mirrored.board.nodes[11].port == mirrored.board.nodes[10].port == lumber_port
    assert mirrored.players[0].settlements == {11}
    assert maritime_trade_ratio(mirrored, 0, Resource.LUMBER) == 2
    assert maritime_trade_ratio(mirrored, 0, Resource.ORE) == 4
    # The source state is untouched.
    assert state.board.robber_hex_id == 0 and state.players[0].settlements == {6}


@pytest.mark.parametrize("seed", range(20))
def test_randomized_board_contents_move_with_their_locations(seed):
    board = create_standard_board(seed=seed)
    for g in SYMMETRIES:
        image = transform_board(board, g)
        image.validate()
        for hex_id, tile in board.hexes.items():
            moved = image.hexes[g.hex_map[hex_id]]
            assert (moved.hex_type, moved.number_token) == (tile.hex_type, tile.number_token)
        for node_id, node in board.nodes.items():
            assert image.nodes[g.node_map[node_id]].port == node.port
            assert Counter(image.starting_resources(g.node_map[node_id])) == Counter(board.starting_resources(node_id))
        assert image.edges == board.edges
        assert image.robber_hex_id == g.hex_map[board.robber_hex_id]
        assert transform_board(image, inverse(g)) == board


def test_rejects_a_non_standard_topology():
    board = create_standard_board()
    hexes = dict(board.hexes)
    hexes[0] = replace(hexes[0], node_ids=hexes[0].node_ids[::-1])
    with pytest.raises(ValueError, match="standard board topology"):
        transform_board(Board(hexes, board.nodes, board.edges, 4), IDENTITY)
    observation = create_observation(initialize_game(seed=1), 0)
    observation["board"]["hexes"]["0"]["node_ids"].reverse()
    with pytest.raises(ValueError, match="standard board topology"):
        transform_observation(observation, IDENTITY)


# --- states ---


def test_sample_covers_the_pending_positions():
    sample = _sample()
    phases = Counter(state.phase for state in sample)
    assert all(phases[phase] >= 10 for phase in Phase), phases
    assert any(state.pending_setup_node is not None for state in sample)
    assert any(state.legal_steal_targets for state in sample)
    assert any(state.pending_discards for state in sample)
    assert any(state.pending_road_building for state in sample)
    assert any(state.longest_road_owner is not None for state in sample)
    assert any(state.largest_army_owner is not None for state in sample)
    legal = [action for state in sample for action in get_legal_actions(state)]
    assert {action.type for action in legal} == set(ActionType)
    assert {"target_player" in a.payload for a in legal if a.type == ActionType.PLAY_KNIGHT} == {True, False}
    assert any(a.type == ActionType.MARITIME_TRADE and a.payload["give_count"] < 4 for a in legal)


def test_state_fields_are_all_accounted_for():
    """A new GameState field must be classified as positional or invariant."""
    positional = {"board", "players", "pending_setup_node", "action_log"}
    invariant = {
        "config", "current_player", "phase", "turn_number", "setup_step", "dice_roll", "pending_discards",
        "pending_robber_player", "legal_steal_targets", "longest_road_owner", "largest_army_owner", "winner",
        "dev_card_deck", "rng_seed", "pending_road_building", "seven_roll_history", "chance_counters",
    }
    assert {field.name for field in fields(GameState)} == positional | invariant
    for state in _sample()[::9]:
        for g in SYMMETRIES:
            image = transform_state(state, g)
            for name in invariant:
                assert getattr(image, name) == getattr(state, name), name


def test_state_transform_is_a_group_action_and_detached():
    for state in _sample()[::29]:
        before = state.to_dict()
        assert transform_state(state, IDENTITY).to_dict() == before
        for g in SYMMETRIES:
            image = transform_state(state, g)
            assert transform_state(image, inverse(g)).to_dict() == before
            for h in SYMMETRIES:
                assert transform_state(image, h).to_dict() == transform_state(state, compose(h, g)).to_dict()
        assert state.to_dict() == before


def test_legal_actions_commute():
    for state in _sample():
        actions = get_legal_actions(state)
        for g in SYMMETRIES:
            image = get_legal_actions(transform_state(state, g))
            expected = _ids(transform_action(action, g) for action in actions)
            assert _ids(image) == expected
            assert len(image) == len(actions) == len(expected)
            assert {transform_action_id(canonical_action_id(a), g) for a in actions} == expected


def test_apply_commutes_with_the_same_chance_outcome():
    rng = Random(7)
    applied: Counter = Counter()
    for state in _sample():
        actions = get_legal_actions(state)
        if not actions:
            continue
        images = [transform_state(state, g) for g in SYMMETRIES]
        for action in _representative(actions, rng):
            outcome = _outcome(state, action)
            successor = apply_action(state, action, outcome=outcome)
            applied[action.type] += 1
            for g, image in zip(SYMMETRIES, images, strict=True):
                left = apply_action(image, transform_action(action, g), outcome=outcome)
                right = transform_state(successor, g)
                assert left.to_dict() == right.to_dict()
                assert left == right
    assert set(applied) == set(ActionType)


def test_whole_games_commute():
    """Replay complete games on the transformed board with the logged chance."""
    for seed in (1, 3):
        trajectory = _trajectory(seed)
        assert trajectory[-1].phase == Phase.GAME_OVER
        for g in SYMMETRIES[1:]:
            state = transform_state(trajectory[0], g)
            for after in trajectory[1:]:
                entry = after.action_log[-1]
                recorded = entry.get("chance") or entry.get("_private", {}).get("chance")
                outcome = outcome_from_dict(recorded) if recorded else None
                state = apply_action(state, transform_action(Action.from_dict(entry), g), outcome=outcome)
            assert state.to_dict() == transform_state(trajectory[-1], g).to_dict()


def _assert_scores_invariant(state: GameState, image: GameState, g) -> None:
    for seat in (0, 1):
        assert calculate_longest_road(image.board, image, seat) == calculate_longest_road(state.board, state, seat)
        assert visible_vp(image, seat) == visible_vp(state, seat)
        assert total_vp(image, seat) == total_vp(state, seat)
        for resource in Resource:
            assert maritime_trade_ratio(image, seat, resource) == maritime_trade_ratio(state, seat, resource)
        for hex_id in state.board.hex_ids:
            assert eligible_steal_targets(image, g.hex_map[hex_id], seat) == eligible_steal_targets(state, hex_id, seat)


def test_longest_road_and_vp_are_invariant():
    for state in _sample()[::3]:
        for g in SYMMETRIES:
            _assert_scores_invariant(state, transform_state(state, g), g)


def test_longest_road_is_invariant_with_loops_and_blockers():
    rng = Random(11)
    lengths = set()
    for seed in range(60):
        state = initialize_game(seed=seed)
        edges = rng.sample(range(72), 40)
        state.players[0].roads = set(edges[:rng.randint(5, 15)])
        state.players[1].roads = set(edges[20:20 + rng.randint(5, 15)])
        nodes = rng.sample(range(54), 8)
        state.players[0].settlements = set(nodes[:4])
        state.players[1].settlements = set(nodes[4:])
        update_awards(state)
        lengths.add(calculate_longest_road(state.board, state, 0))
        for g in SYMMETRIES:
            image = transform_state(state, g)
            _assert_scores_invariant(state, image, g)
            update_awards(image)
            assert image.longest_road_owner == state.longest_road_owner
    assert max(lengths) >= 5


# --- observations ---


def test_observation_fields_are_all_accounted_for():
    """A new observation field must be classified as positional or invariant."""
    positional = {"board", "robber_hex_id", "pending_setup_node", "own_settlements", "own_cities", "own_roads",
                  "public_players"}
    invariant = {
        "observation_version", "rules_version", "config", "player_id", "phase", "current_player", "chooser",
        "turn_owner", "turn_number", "setup_step", "pending_discards", "pending_robber_player",
        "legal_steal_targets", "pending_road_building", "dice_roll", "seven_roll_history", "own_resources",
        "own_dev_cards", "own_new_dev_cards", "own_total_vp", "opponent_resources", "opponent_resource_count",
        "opponent_dev_card_count", "opponent_old_dev_card_count", "opponent_new_dev_card_count",
        "opponent_visible_vp", "bank_counts", "unseen_dev_card_pool", "dev_cards_remaining", "longest_road_owner",
        "largest_army_owner", "winner",
    }
    assert set(OBSERVATION_SCHEMA["properties"]) == positional | invariant
    assert set(OBSERVATION_SCHEMA["properties"]["public_players"]["items"]["properties"]) == {
        "player_id", "resources", "resource_count", "settlements", "cities", "roads", "roads_remaining",
        "settlements_remaining", "cities_remaining", "played_knights", "played_dev_cards",
        "played_dev_card_this_turn", "old_dev_card_count", "new_dev_card_count", "dev_card_count", "visible_vp",
    }


def test_observation_commutes():
    for state in _sample():
        images = [transform_state(state, g) for g in SYMMETRIES]
        for seat in (0, 1):
            observation = create_observation(state, seat)
            before = deepcopy(observation)
            for g, image in zip(SYMMETRIES, images, strict=True):
                assert transform_observation(observation, g) == create_observation(image, seat)
            assert observation == before


def test_determinization_commutes():
    for index, state in enumerate(_sample()[::11]):
        observation = create_observation(state, state.current_player)
        for g in SYMMETRIES:
            left = determinize(transform_observation(observation, g), Random(index))
            right = transform_state(determinize(observation, Random(index)), g)
            assert left.to_dict() == right.to_dict()


def test_observation_rejects_other_versions():
    observation = create_observation(initialize_game(seed=1), 0)
    observation["observation_version"] -= 1
    with pytest.raises(ValueError, match="observation_version"):
        transform_observation(observation, ROTATE_60)


def test_observation_rejects_private_runner_state():
    state = initialize_game(seed=1)
    observation = create_observation(state, state.current_player)
    observation["_state"] = state
    with pytest.raises(ValueError, match="observation has missing or unexpected fields"):
        transform_observation(observation, ROTATE_60)


def test_observation_rejects_unexpected_nested_fields():
    observation = create_observation(initialize_game(seed=1), 0)
    observation["board"]["hexes"]["0"]["private"] = 1
    with pytest.raises(ValueError, match=r"observation\.board\.hexes\.0 has missing or unexpected fields"):
        transform_observation(observation, ROTATE_60)


# --- actions and records ---


def test_road_pair_order_is_preserved():
    action = Action(ActionType.PLAY_ROAD_BUILDING, 0, {"edge_ids": [5, 1]})
    image = transform_action(action, ROTATE_60)
    assert image.payload["edge_ids"] == [ROTATE_60.edge_map[5], ROTATE_60.edge_map[1]]
    assert action.payload == {"edge_ids": [5, 1]}


@pytest.mark.parametrize(
    "payload",
    [{"spot": 3}, {"node_id": -1}, {"node_id": 54}, {"edge_id": 72}, {"hex_id": 19}, {"edge_ids": [0, "1"]}],
)
def test_action_transform_rejects_unknown_or_invalid_positions(payload):
    with pytest.raises(ValueError):
        transform_action(Action(ActionType.BUILD_ROAD, 0, payload), ROTATE_60)


def test_action_id_transform_rejects_non_canonical_input():
    with pytest.raises(ValueError, match="canonical"):
        transform_action_id('["BUILD_ROAD", 0, [["edge_id", 3]]]', ROTATE_60)


_SHARD_GAME = {"game_id": "sym", "seeds": {"runner_seed": 1, "board_seed": 2}, "board_suite": "dev"}


def _record(state: GameState, ply: int, teacher: str, rng: Random) -> dict:
    seat = state.current_player
    mask = sorted(_ids(get_legal_actions(state)))
    visited = rng.sample(mask, min(5, len(mask)))
    return {
        "version": TRAINING_DATA_VERSION,
        "game": dict(_SHARD_GAME),
        "ply": ply,
        "seat": seat,
        "observation": create_observation(state, seat),
        "action_id": rng.choice(mask),
        "legal_mask": mask,
        "visit_counts": {item: rng.randint(1, 99) for item in visited} if teacher == "search_visits" else {},
        "teacher_action_id": rng.choice(mask) if teacher == "heuristic_imitation" else None,
        "provenance": {
            "teacher_type": teacher,
            "teacher_observation": "fair",
            "agent_spec": "test",
            "agent_digest": None,
            "budget": {"iterations": 4},
        },
        "outcome": None,
        "value_mask": False,
        "truncated": True,
    }


def _records() -> list[dict]:
    rng = Random(5)
    states = [state for state in _sample()[::5] if state.phase != Phase.GAME_OVER and not state.pending_road_building]
    teachers = ("search_visits", "heuristic_imitation", "value_only")
    return [_record(state, ply, teachers[ply % 3], rng) for ply, state in enumerate(states)]


def test_records_transform_validate_and_round_trip():
    shard = {
        "version": TRAINING_DATA_VERSION, "game": _SHARD_GAME, "written_at_ns": 1,
        "record_count": 1, "winner": None, "truncated": True,
    }
    for record in _records():
        before = deepcopy(record)
        validate_record(record, shard, after_ply=-1)
        identity = dict(record, symmetry=IDENTITY.index)
        assert transform_record(record, IDENTITY) == identity
        for g in SYMMETRIES:
            image = transform_record(record, g)
            assert image["symmetry"] == g.index
            assert transform_record(image, inverse(g)) == identity
            assert image["legal_mask"] == sorted(transform_action_id(i, g) for i in record["legal_mask"])
            assert image["action_id"] == transform_action_id(record["action_id"], g)
            for action_id, count in record["visit_counts"].items():
                assert image["visit_counts"][transform_action_id(action_id, g)] == count
            assert sum(image["visit_counts"].values()) == sum(record["visit_counts"].values())
            if record["teacher_action_id"] is not None:
                assert image["teacher_action_id"] == transform_action_id(record["teacher_action_id"], g)
            # The moved targets are legal in a world built from the moved observation.
            world = determinize(image["observation"], Random(0))
            assert _ids(get_legal_actions(world)) == set(image["legal_mask"])
            image["game"]["game_id"] = "changed"
            image["provenance"]["budget"]["iterations"] = 0
        assert record == before


@pytest.mark.parametrize("symmetry", [IDENTITY, ROTATE_60], ids=["identity", "rotation"])
def test_dataset_rejects_augmented_rows_without_overwriting_source(tmp_path, symmetry):
    state = initialize_game(seed=_SHARD_GAME["seeds"]["board_seed"])
    record = _record(state, 0, "value_only", Random(0))
    dataset = TrainingDataset(tmp_path)
    shard = dataset.append_game(record["game"], [record], winner=None, truncated=True)
    original = shard.read_bytes()

    image = transform_record(record, symmetry)
    with pytest.raises(ValueError, match="symmetry-augmented records are for in-memory training only"):
        dataset.append_game(record["game"], [image], winner=None, truncated=True)

    assert shard.read_bytes() == original
    assert dataset.read().records == (record,)


def test_record_transform_rejects_other_versions():
    record = _records()[0]
    record["version"] = TRAINING_DATA_VERSION + 1
    with pytest.raises(ValueError, match="training data version"):
        transform_record(record, ROTATE_60)


def test_record_transform_rejects_unknown_and_missing_fields():
    record = _records()[0]
    with pytest.raises(ValueError, match="unknown=\['_state'\]"):
        transform_record(dict(record, _state=object()), ROTATE_60)
    partial = dict(record)
    del partial["outcome"]
    with pytest.raises(ValueError, match="missing=\['outcome'\]"):
        transform_record(partial, ROTATE_60)


@pytest.mark.parametrize("bad", [-1, 12, True, 1.0, "1", None])
def test_record_transform_rejects_bad_previous_symmetry(bad):
    record = dict(_records()[0], symmetry=bad)
    with pytest.raises(ValueError, match="symmetry index"):
        transform_record(record, ROTATE_60)


def test_augmentation_is_off_by_default():
    records = _records()[:3]
    assert list(augment_records(records)) == records
    assert list(augment_records(records, symmetry=False)) == records
    augmented = list(augment_records(records, symmetry=True))
    assert len(augmented) == 36
    assert augmented[:12] == list(symmetric_records(records[0]))
    assert augmented[0] == dict(records[0], symmetry=IDENTITY.index)
    assert augmented[1] == transform_record(records[0], SYMMETRIES[1])


def test_symmetric_records_keep_dev_card_privacy():
    state = initialize_game(seed=4)
    state.players[1 - state.current_player].dev_cards[DevCard.VICTORY_POINT] = 1
    state.dev_card_deck.remove(DevCard.VICTORY_POINT)
    record = _record(state, 0, "value_only", Random(0))
    for image in symmetric_records(record):
        assert image["observation"]["unseen_dev_card_pool"] == record["observation"]["unseen_dev_card_pool"]
        assert image["observation"]["own_dev_cards"] == record["observation"]["own_dev_cards"]
