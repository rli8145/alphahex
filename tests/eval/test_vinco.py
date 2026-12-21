"""VINCO client: topology, board, hand belief, event tracking and move translation. No network."""

import json
import random
from pathlib import Path

import pytest

from catan_engine.actions import Action, ActionType as K
from catan_engine.board import create_standard_board
from catan_engine.observation import create_observation, determinize
from catan_engine.resources import HexType, Resource
from catan_engine.rules import get_legal_actions
from catan_eval import vinco

FIXTURE = Path(__file__).with_name("fixtures") / "vinco_setup_view.json"


@pytest.fixture
def view():
    return json.loads(FIXTURE.read_text())["view"]


def test_topology_is_a_bijection_with_matching_incidence(view):
    topo = vinco.Topology.from_board(view["board"])
    assert sorted(topo.hexes) == list(range(19))
    assert sorted(topo.nodes) == list(range(54))
    assert sorted(topo.edges) == list(range(72))
    standard = create_standard_board()
    for site_edge, (a, b) in enumerate(view["board"]["edge_nodes"]):
        edge = standard.edges[topo.edges[site_edge]]
        assert {edge.node_a, edge.node_b} == {topo.nodes[a], topo.nodes[b]}


def test_board_tiles_numbers_ports_and_robber(view):
    topo = vinco.Topology.from_board(view["board"])
    board = vinco.build_board(view["board"], topo)
    site = view["board"]
    for i, resource in enumerate(site["resources"]):
        tile = board.hexes[topo.hexes[i]]
        assert tile.hex_type == vinco.HEX_TYPES[resource]
        assert tile.number_token == (None if resource is None else site["numbers"][i])
    assert board.robber_hex_id == topo.hexes[site["robber"]]
    for port in site["ports"]:
        for n in port["nodes"]:
            node = board.nodes[topo.nodes[n]]
            assert node.port.ratio == port["ratio"]
            assert node.port.resource == (None if port["resource"] is None else vinco.RESOURCES[port["resource"]])


def test_board_rejects_nonstandard_tiles(view):
    topo = vinco.Topology.from_board(view["board"])
    bad = dict(view["board"], resources=[0] * 18 + [None])
    with pytest.raises(vinco.BridgeError):
        vinco.build_board(bad, topo)


def test_belief_tracks_visible_and_hidden_changes():
    b = vinco.HandBelief()
    b.add([1, 1, 0, 0, 0])
    assert b.hands == {(1, 1, 0, 0, 0): 1.}
    b.gain_unknown(2)
    assert b.total == 4 and len(b.hands) == 15
    # Spending two ore is only possible if Year of Plenty gave both.
    b.add([0, 0, 0, 0, -2])
    assert b.hands == {(1, 1, 0, 0, 0): 1.}
    b.lose_unknown(1)
    assert set(b.hands) == {(0, 1, 0, 0, 0), (1, 0, 0, 0, 0)}
    with pytest.raises(vinco.BridgeError):
        b.add([-1, -1, 0, 0, 0])


def _event(rev, seat, kind, args=(), deltas=((0,) * 5, (0,) * 5)):
    return {"revision": rev, "seat": seat, "kind": kind, "args": list(args),
            "deltas": None if deltas is None else [None if d is None else list(d) for d in deltas]}


def _view(human_hand, vinco_total, human=1):
    players = [{"resources": vinco_total}, {"resources": sum(human_hand)}]
    players[human]["resource_hand"] = list(human_hand)
    players[1 - human] = {"resources": vinco_total}
    return {"players": players}


def test_tracker_assigns_steals_from_our_hand():
    t = vinco.Tracker(human=1)
    t.absorb(_view((0, 0, 1, 0, 0), 2), [
        _event(1, 0, "roll", deltas=((1, 1, 0, 0, 0), (0, 0, 1, 0, 0)))])
    assert t.belief.hands == {(1, 1, 0, 0, 0): 1.}
    # VINCO steals our sheep: our hand loses it, VINCO's total rises.
    t.absorb(_view((0, 0, 0, 0, 0), 3), [_event(2, 0, "move_robber", [3], deltas=None)])
    assert t.belief.hands == {(1, 1, 1, 0, 0): 1.}
    # We steal back: one of VINCO's three cards; our hand says which.
    t.absorb(_view((0, 1, 0, 0, 0), 2), [_event(3, 1, "move_robber", [4], deltas=None)])
    assert t.belief.hands == {(1, 0, 1, 0, 0): 1.}


def test_tracker_hidden_year_of_plenty_and_discard():
    t = vinco.Tracker(human=1)
    t.absorb(_view((0,) * 5, 12), [_event(1, 0, "roll", deltas=((2, 2, 2, 2, 2), (0,) * 5)),
                                  _event(2, 0, "play_year_of_plenty", deltas=(None, (0,) * 5))])
    assert t.belief.total == 12 and t.played[0]["play_year_of_plenty"] == 1
    t.absorb(_view((0,) * 5, 6), [_event(3, 0, "discard", deltas=(None, (0,) * 5))])
    assert t.belief.total == 6


def test_tracker_detects_event_gaps():
    t = vinco.Tracker(human=1)
    with pytest.raises(vinco.BridgeError, match="gap"):
        t.absorb(_view((0,) * 5, 0), [_event(2, 0, "end_turn")])


def test_unexplained_hand_change_is_an_error():
    t = vinco.Tracker(human=1)
    with pytest.raises(vinco.BridgeError, match="unexplained"):
        t.absorb(_view((1, 0, 0, 0, 0), 0), [_event(1, 0, "end_turn")])


def test_snapshot_of_setup_matches_site_legal_moves(view):
    topo = vinco.Topology.from_board(view["board"])
    tracker = vinco.Tracker(human=view["human"])
    tracker.absorb(view, view["log"])
    state = vinco.fix_setup_node(vinco.snapshot(view, tracker, topo, random.Random(0)), view, tracker, topo)
    assert vinco.legality_diff(state, view, topo) == {}
    determinize(create_observation(state, tracker.human), random.Random(1))


def test_site_steps_cover_every_action_type(view):
    topo = vinco.Topology.from_board(view["board"])
    node, edge, tile = topo.nodes.index(7), topo.edges.index(9), topo.hexes.index(4)
    cases = [
        Action(K.PLACE_SETTLEMENT, 1, {"node_id": 7}), [("build_settlement", [node])],
        Action(K.BUILD_CITY, 1, {"node_id": 7}), [("build_city", [node])],
        Action(K.BUILD_ROAD, 1, {"edge_id": 9}), [("build_road", [edge])],
        Action(K.MOVE_ROBBER, 1, {"hex_id": 4}), [("move_robber", [tile])],
        Action(K.PLAY_KNIGHT, 1, {"robber_hex_id": 4, "target_player": 0}), [("play_knight", []),
                                                                             ("move_robber", [tile])],
        Action(K.PLAY_ROAD_BUILDING, 1, {"edge_ids": [9]}), [("play_road_building", []), ("build_road", [edge])],
        Action(K.MARITIME_TRADE, 1, {"give": "WOOL", "give_count": 4, "receive": "BRICK"}), [("bank_trade", [2, 0])],
        Action(K.DISCARD, 1, {"resources": {"ORE": 2, "BRICK": 1}}), [("discard", [1, 0, 0, 0, 2])],
        Action(K.PLAY_MONOPOLY, 1, {"resource": "GRAIN"}), [("play_monopoly", [3])],
        Action(K.PLAY_YEAR_OF_PLENTY, 1, {"resources": ["ORE", "LUMBER"]}), [("play_year_of_plenty", [1, 4])],
        Action(K.ROLL_DICE, 1, {}), [("roll", [])],
        Action(K.END_TURN, 1, {}), [("end_turn", [])],
        Action(K.BUY_DEV_CARD, 1, {}), [("buy_dev", [])],
    ]
    for action, steps in zip(cases[::2], cases[1::2]):
        assert vinco.site_steps(action, topo) == steps


def test_match_remote_treats_year_of_plenty_as_a_multiset():
    actions = [{"kind": "play_year_of_plenty", "args": [4, 1]}, {"kind": "roll", "args": []}]
    assert vinco.match_remote("play_year_of_plenty", [1, 4], actions)["args"] == [4, 1]
    assert vinco.match_remote("build_road", [3], actions) is None


def test_hex_types_cover_all_site_codes():
    assert set(vinco.HEX_TYPES.values()) == set(HexType)
    assert vinco.RESOURCES == (Resource.BRICK, Resource.LUMBER, Resource.WOOL, Resource.GRAIN, Resource.ORE)


def test_budget_counter_never_exceeds_the_agreement(tmp_path):
    for n in range(1, vinco.GAME_BUDGET + 1):
        assert vinco.claim_game(tmp_path) == n
    with pytest.raises(vinco.BridgeError, match="budget"):
        vinco.claim_game(tmp_path)
