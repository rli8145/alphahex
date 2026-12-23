"""The unit half of the bridge suite runs without the GPL environment."""

from collections import Counter
from dataclasses import replace
import json
import os
from random import Random
import sys
from time import perf_counter

import pytest

from catan_engine.actions import Action, ActionType as K, Phase, action_key
from catan_engine.chance import SeededChance
from catan_engine.dev_cards import DevCard
from catan_engine.observation import create_observation
from catan_engine.replay import reconstruct
from catan_engine.resources import Resource
from catan_engine.robber import can_place_robber_on_hex
from catan_engine.rules import apply_action, get_legal_actions
from catan_engine.state import initialize_game
from catan_eval.agents import create_agent
from catan_eval.bridge import EDGES, NODES, RESOURCE, TILES, decode, position, resolve, robber_targets
from catan_eval.runner import play_game

external = pytest.mark.skipif(not os.getenv("CATANATRON_PYTHON"), reason="requires external Catanatron venv")
ALPHA = "catanatron:player=alphabeta"


@pytest.fixture(scope="module")
def initial():
    return initialize_game(seed=25102)


def view(state):
    return create_observation(state, state.current_player)


def after_setup(initial):
    s = initial
    for _ in range(8):
        s = apply_action(s, get_legal_actions(s)[0])
    return s


def native_keys(bot, state):
    data = position(view(state), Random(1))
    native = bot.pipe.request({"inspect": True, "position": data})["moves"]
    return {action_key(decode(a, state.current_player, state.phase.name)) for a in native}


def test_geometry_and_port_bijection(initial):
    assert len(set(TILES)) == len(TILES) == 19
    assert all(sum(t) == 0 and max(map(abs, t)) <= 2 for t in TILES)
    assert sorted(NODES) == list(range(54))
    assert len(set(EDGES)) == len(EDGES) == 72
    board = initial.board
    for i, e in board.edges.items():
        assert EDGES[i] == tuple(sorted((NODES[e.node_a], NODES[e.node_b])))
    data = position(view(initial), Random(1))
    ports = {node: resource for edge, resource in data["ports"] for node in edge}
    assert len(ports) == 18
    assert ports == {
        NODES[n.id]: RESOURCE[n.port.resource.name] if n.port.resource else None
        for n in board.nodes.values() if n.port
    }
    for coord, resource, number, nodes in data["tiles"]:
        tile = board.hexes[TILES.index(coord)]
        assert [NODES.index(n) for n in nodes] == list(tile.node_ids)
        assert (resource, number) == (RESOURCE.get(tile.hex_type.name), tile.number_token)


def test_action_round_trips():
    # Project engine ids into native arguments, through an actual JSON round trip.
    def check(kind, payload, native, value, phase="MAIN"):
        wire = json.loads(json.dumps([native, value]))
        assert decode(wire, 1, phase) == Action(kind, 1, payload)

    for n, node in enumerate(NODES):
        check(K.PLACE_SETTLEMENT, {"node_id": n}, "BUILD_SETTLEMENT", node, "SETUP_SETTLEMENT")
        check(K.BUILD_SETTLEMENT, {"node_id": n}, "BUILD_SETTLEMENT", node)
        check(K.BUILD_CITY, {"node_id": n}, "BUILD_CITY", node)
    for i, edge in enumerate(EDGES):
        check(K.PLACE_ROAD, {"edge_id": i}, "BUILD_ROAD", edge, "SETUP_ROAD")
        check(K.BUILD_ROAD, {"edge_id": i}, "BUILD_ROAD", edge[::-1])
        check(K.PLAY_ROAD_BUILDING, {"edge_ids": [i, 71-i]}, "PLAY_ROAD_BUILDING", [edge, EDGES[71-i]])
    for i, coord in enumerate(TILES):
        check(K.MOVE_ROBBER, {"hex_id": i}, "MOVE_ROBBER", coord, "MOVE_ROBBER")
        check(K.PLAY_KNIGHT, {"robber_hex_id": i, "target_player": 0}, "PLAY_KNIGHT_CARD", [coord, 0])
    for r, external_name in RESOURCE.items():
        check(K.PLAY_MONOPOLY, {"resource": r}, "PLAY_MONOPOLY", external_name)
        check(K.DISCARD, {"resources": {r: 5}}, "DISCARD", {external_name: 5}, "DISCARD")
    for ratio in (2, 3, 4):
        check(K.MARITIME_TRADE, {"give": "LUMBER", "give_count": ratio, "receive": "WOOL"},
              "MARITIME_TRADE", ["WOOD"] * ratio + [None] * (4-ratio) + ["SHEEP"])
    check(K.PLAY_YEAR_OF_PLENTY, {"resources": ["WOOL", "GRAIN"]}, "PLAY_YEAR_OF_PLENTY", ["WHEAT", "SHEEP"])
    check(K.BUY_DEV_CARD, {}, "BUY_DEVELOPMENT_CARD", None)
    check(K.END_TURN, {}, "END_TURN", None)
    check(K.ROLL_DICE, {}, "ROLL", None, "ROLL")


def test_friendly_robber_substitution(initial):
    s = after_setup(initial)
    s.phase = Phase.MOVE_ROBBER
    legal = get_legal_actions(s)
    protected = next(h for h in s.board.hex_ids if h != s.board.robber_hex_id
                     and set(s.board.hexes[h].node_ids) & s.players[1-s.current_player].settlements)
    choice = Action(K.MOVE_ROBBER, s.current_player, {"hex_id": protected})
    assert choice not in legal
    replacement, reason = resolve(choice, list(reversed(legal)))
    assert reason == "robber_restricted"
    assert replacement in legal and (replacement, reason) == resolve(choice, legal)
    assert resolve(replacement, legal) == (replacement, None)


def test_robber_targets_follow_referee_legality(initial):
    s = after_setup(initial)
    assert robber_targets(get_legal_actions(s)) is None
    s.phase = Phase.MOVE_ROBBER
    legal = get_legal_actions(s)
    assert robber_targets(legal) == sorted(TILES[a.payload["hex_id"]] for a in legal)
    assert len(robber_targets(legal)) < len(TILES) - 1


def winning_knight(initial):
    """Seat to move holds an old Knight; a third Knight takes Largest Army and wins at 4 VP."""
    s = after_setup(initial)
    s.config = replace(s.config, target_vp=4)
    s.phase, s.dice_roll = Phase.MAIN, 8
    p = s.players[s.current_player]
    p.resources = {r: 0 for r in Resource}
    for _ in range(3):
        s.dev_card_deck.remove(DevCard.KNIGHT)
    p.played_knights = 2
    p.dev_cards[DevCard.KNIGHT] = 1
    return s


def test_sample_never_depends_on_true_deck_or_opponent_cards(initial):
    s = after_setup(initial)
    other = s.players[1-s.current_player]
    for hand in (other.dev_cards, other.new_dev_cards):
        hand[s.dev_card_deck.pop()] += 1
    before = position(view(s), Random(42))
    old = next(d for d, count in other.dev_cards.items() if count)
    replacement = next(d for d in s.dev_card_deck if d != old)
    other.dev_cards[old] -= 1
    other.dev_cards[replacement] += 1
    s.dev_card_deck.remove(replacement)
    s.dev_card_deck.append(old)
    s.dev_card_deck.reverse()
    obs = view(s)
    assert position(obs, Random(42)) == before
    sampled = before["players"][1-s.current_player]
    assert sum(sampled["old"].values()) == sum(sampled["new"].values()) == 1
    assert Counter(sampled["old"]) + Counter(sampled["new"]) + Counter(before["deck"]) == Counter(obs["unseen_dev_card_pool"])
    assert position(obs, Random(43))["deck"] != before["deck"]


def test_local_only_and_versioned(monkeypatch):
    monkeypatch.delenv("CATANATRON_PYTHON", raising=False)
    with pytest.raises(ValueError, match="CATANATRON_PYTHON"):
        create_agent(ALPHA, allow_local_checkpoints=True)
    monkeypatch.setenv("CATANATRON_PYTHON", sys.executable)
    with pytest.raises(ValueError, match="unknown agent"):
        create_agent(ALPHA)
    for bad in ("player=value,depth=2", "player=alphabeta,depth=0", "player=unknown", "player=value,x=y"):
        with pytest.raises(ValueError):
            create_agent("catanatron:" + bad, allow_local_checkpoints=True)
    cfg = create_agent(ALPHA, allow_local_checkpoints=True).describe()["config"]
    assert cfg["bridge_version"] == cfg["protocol_version"] == 1
    assert cfg["depth"] == 2 and cfg["catanatron"] == "3.2.1"


def test_fallback_telemetry(initial, monkeypatch):
    monkeypatch.setenv("CATANATRON_PYTHON", sys.executable)
    agent = create_agent(ALPHA, allow_local_checkpoints=True)
    legal = get_legal_actions(initial)
    assert agent.choose_action(view(initial), legal, Random(0), deadline=perf_counter()) == legal[0]
    assert agent.last_decision_info()["bridge_reason"] == "deadline"
    bad = view(initial)
    bad["unseen_dev_card_pool"]["KNIGHT"] += 1
    assert agent.choose_action(bad, legal, Random(0)) == legal[0]
    info = agent.last_decision_info()
    assert info["bridge_substitution"] and "inconsistent" in info["bridge_error"]


def test_timeout_retires_pipe_and_rejects_wrong_protocol(initial, monkeypatch, tmp_path):
    from catan_eval import external as client

    shim = tmp_path / "fake.py"
    monkeypatch.setattr(client, "SHIM", shim)
    monkeypatch.setenv("CATANATRON_PYTHON", sys.executable)
    hello = json.dumps(dict(protocol=1, core="3.2.1", features="3.2.1", players=client.PLAYER_DIGEST))
    script = f"import time\nprint({hello!r})\ninput()\n"
    shim.write_text(script + "time.sleep(30)\n")
    bot = create_agent(ALPHA, allow_local_checkpoints=True)
    legal = get_legal_actions(initial)
    try:
        bot.reset(0)
        start = perf_counter()
        assert bot.choose_action(view(initial), legal, Random(1), deadline=start + .1) == legal[0]
        assert perf_counter() - start < 2
        assert bot.last_decision_info()["bridge_reason"] == "deadline"
        shim.write_text(script + "print('{\"protocol\": 2}')\n")
        assert bot.choose_action(view(initial), legal, Random(1)) == legal[0]
        assert "unsupported shim response" in bot.last_decision_info()["bridge_error"]
        # A spent native search budget is a deadline, not a translation failure.
        spent = json.dumps({"protocol": 1, "error": "TimeoutError: search budget exhausted"})
        shim.write_text(script + f"print({spent!r})\n")
        assert bot.choose_action(view(initial), legal, Random(1)) == legal[0]
        info = bot.last_decision_info()
        assert (info["bridge_reason"], info["stopped_by_deadline"]) == ("deadline", True)
    finally:
        bot.close()


@external
def test_native_legality_and_value_player(initial):
    bot = create_agent("catanatron:player=value", allow_local_checkpoints=True)
    try:
        bot.reset(0)

        def compare(s, *, omit_single_roads=False):
            ours = {action_key(a) for a in get_legal_actions(s)
                    if not (omit_single_roads and a.type == K.PLAY_ROAD_BUILDING and len(a.payload["edge_ids"]) == 1)}
            assert native_keys(bot, s) == ours

        s = initial
        for _ in range(8):
            compare(s)
            s = apply_action(s, get_legal_actions(s)[0])
        compare(s)
        # Check actual post-roll positions and both seats without changing the referee.
        chance = SeededChance(25102)
        for _ in range(8):
            s = apply_action(s, get_legal_actions(s)[0], chance=chance)
            if s.phase == Phase.MAIN:
                compare(s)
                s = apply_action(s, get_legal_actions(s)[-1])
        s = after_setup(initial)
        s.phase, s.dice_roll = Phase.MAIN, 8
        p = s.players[s.current_player]
        p.resources = {r: 4 for r in Resource}
        for d in (DevCard.KNIGHT, DevCard.MONOPOLY, DevCard.YEAR_OF_PLENTY, DevCard.ROAD_BUILDING):
            s.dev_card_deck.remove(d)
            p.new_dev_cards[d] = 1
        compare(s)
        for player in s.players:
            node = player.settlements.pop()
            player.cities.add(node)
            player.cities_remaining -= 1
            player.settlements_remaining += 1
        p.dev_cards, p.new_dev_cards = p.new_dev_cards, p.dev_cards
        compare(s, omit_single_roads=True)
        s.phase = Phase.MOVE_ROBBER
        compare(s)
        s.phase, s.pending_road_building = Phase.MAIN, 1
        compare(s)
        p.resources[Resource.LUMBER] = 0
        legal = get_legal_actions(s)
        assert bot.choose_action(view(s), legal, Random(1)) == legal[0]
        assert bot.last_decision_info()["bridge_reason"] == "no_native_road"
        s.phase, s.pending_road_building = Phase.DISCARD, 0
        s.pending_discards, s.pending_robber_player = {s.current_player}, 1-s.current_player
        legal = get_legal_actions(s)
        assert bot.choose_action(view(s), legal, Random(1)) in legal
        assert not bot.last_decision_info()["bridge_substitution"]
        assert bot.choose_action(view(initial), get_legal_actions(initial), Random(1)) in get_legal_actions(initial)
        assert not bot.last_decision_info()["bridge_substitution"]
    finally:
        bot.close()


@external
def test_full_alphabeta_game():
    bot = create_agent(ALPHA, allow_local_checkpoints=True)
    try:
        result = play_game([bot, "greedy"], seed=25102, record_replay=True, deadline_s=1.5)
        assert result.failure is None and result.recorder_failure is None
        assert result.winner in (0, 1) and max(result.final_score) >= 15
        assert result.agent_observation_only == (True, True)
        infos = [e.telemetry["agent"] for e in result.replay.events if e.actor == 0]
        assert all(i and "bridge_error" not in i for i in infos)
        assert any(not i["bridge_substitution"] for i in infos)
        # Audit real mid-game states separately from the decision budget. Check
        # each differing payload, not just a whitelist of entire action types.
        for s in reconstruct(result.replay):
            if s.current_player != 0 or s.phase not in (Phase.MAIN, Phase.MOVE_ROBBER):
                continue
            ours = {action_key(a) for a in get_legal_actions(s)}
            theirs = native_keys(bot, s)
            for kind, _, payload in theirs - ours:
                if kind == "PLAY_YEAR_OF_PLENTY":
                    assert len(dict(payload)["resources"]) == 1 and min(s.bank_counts().values()) < 2
                else:
                    assert kind in ("MOVE_ROBBER", "PLAY_KNIGHT")
                    key = "hex_id" if kind == "MOVE_ROBBER" else "robber_hex_id"
                    assert not can_place_robber_on_hex(s, dict(payload)[key], 0)
            for kind, _, payload in ours - theirs:
                assert kind == "PLAY_ROAD_BUILDING"
                hand = s.players[0].resources
                assert len(dict(payload)["edge_ids"]) == 1 or not (hand[Resource.LUMBER] and hand[Resource.BRICK])
    finally:
        bot.close()


@external
def test_winning_knight_is_kept(initial):
    # Upstream search returns None on the robber prompt once the Knight has won.
    s = winning_knight(initial)
    bot = create_agent(ALPHA, allow_local_checkpoints=True)
    try:
        bot.reset(s.current_player)
        legal = get_legal_actions(s)
        assert {a.type for a in legal} >= {K.PLAY_KNIGHT}
        choice = bot.choose_action(view(s), legal, Random(1))
        info = bot.last_decision_info()
        assert not info["bridge_substitution"], info
        assert choice.type == K.PLAY_KNIGHT
        assert apply_action(s, choice).winner == s.current_player
    finally:
        bot.close()


@external
def test_friendly_robber_filtered_before_search(initial):
    s = after_setup(initial)
    s.phase = Phase.MOVE_ROBBER
    legal = get_legal_actions(s)
    bot = create_agent(ALPHA, allow_local_checkpoints=True)
    try:
        bot.reset(s.current_player)
        for seed in range(3):
            assert bot.choose_action(view(s), legal, Random(seed)) in legal
            assert not bot.last_decision_info()["bridge_substitution"]
    finally:
        bot.close()


@external
def test_bridge_games_repeat_across_processes():
    # Each game starts a fresh shim process. Hash randomization would reorder native actions.
    runs = []
    for _ in range(2):
        bot = create_agent(ALPHA, allow_local_checkpoints=True)
        try:
            result = play_game([bot, "greedy"], seed=25104, record_replay=True)
        finally:
            bot.close()
        # Identical fallback games would also repeat, so require clean bridge play.
        assert result.failure is None and result.recorder_failure is None and result.winner in (0, 1)
        infos = [e.telemetry["agent"] for e in result.replay.events if e.actor == 0]
        assert all(i and not i["bridge_substitution"] for i in infos)
        runs.append([action_key(e.action) for e in result.replay.events])
    assert runs[0] == runs[1]
