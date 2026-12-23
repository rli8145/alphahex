"""VINCO client: topology, board, hand belief, event tracking and move translation. No network."""

import json
import random
from collections import Counter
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


def test_two_vinco_steals_in_one_batch_in_any_order():
    t = vinco.Tracker(human=1)
    t.absorb(_view((1, 0, 0, 0, 1), 0), [_event(1, 1, "roll", deltas=((0,) * 5, (1, 0, 0, 0, 1)))])
    # VINCO steals our ore, spends it, then steals our brick with a Knight.
    t.absorb(_view((0, 0, 0, 0, 0), 1), [
        _event(2, 0, "move_robber", [3], deltas=None),
        _event(3, 0, "bank_trade", deltas=((0, 0, 0, 0, -1), (0,) * 5)),
        _event(4, 0, "play_knight"),
        _event(5, 0, "move_robber", [4], deltas=None)])
    assert t.belief.total == 1 and t.belief.best() == (1, 0, 0, 0, 0)


def test_our_steal_weights_hands_by_count():
    b = vinco.HandBelief(hands={(2, 0, 0, 0, 0): .5, (1, 1, 0, 0, 0): .5})
    b.take(0)
    assert b.hands == pytest.approx({(1, 0, 0, 0, 0): 2 / 3, (0, 1, 0, 0, 0): 1 / 3})


def test_snapshot_when_we_move_first(view):
    first = dict(view, log=[], board=dict(view["board"], buildings=[-1] * 54, roads=[-1] * 72))
    first["players"] = [dict(p, public_vp=0, vp=0, road_length=0) for p in view["players"]]
    topo = vinco.Topology.from_board(first["board"])
    tracker = vinco.Tracker(human=first["human"])
    tracker.absorb(first, [])
    state = vinco.snapshot(first, tracker, topo, random.Random(0))
    assert state.config.starting_player == first["human"]
    determinize(create_observation(state, tracker.human), random.Random(1))


def test_free_road_snapshot_allows_only_the_free_road(view):
    topo = vinco.Topology.from_board(view["board"])
    tracker = vinco.Tracker(human=view["human"])
    tracker.absorb(view, view["log"])
    tracker.free_roads = 1
    buildings, levels = list(view["board"]["buildings"]), list(view["board"]["levels"])
    buildings[0], levels[0] = view["human"], 1
    board = dict(view["board"], buildings=buildings, levels=levels)
    state = vinco.snapshot(dict(view, phase="free_road", last_roll=8, board=board), tracker, topo, random.Random(0))
    assert state.pending_road_building == 1
    legal = get_legal_actions(state)
    assert legal and all(a.type == K.BUILD_ROAD for a in legal)


class FakeClient:
    def __init__(self, first, script):
        self.match, self.script, self.sent = first, list(script), []

    def session(self):
        return {}

    def create(self):
        return self.match

    def get(self, game_id):
        return self.match

    def act(self, game_id, revision, kind, args):
        self.sent.append((revision, kind, list(args)))
        self.match = self.script.pop(0)
        return self.match


class FixedAgent:
    def __init__(self, action):
        self.action = action

    def reset(self, seat):
        pass

    def describe(self):
        return {"name": "fixed"}

    def choose_action(self, observation, legal, rng, *, deadline=None):
        return self.action

    def last_decision_info(self):
        return None


def _main_view(view):
    v = json.loads(json.dumps(view))
    v.update(phase="main", last_roll=8, dev_old=[1, 0, 0, 0, 0],
             actions=[{"kind": "play_knight", "args": [], "label": "Knight"},
                      {"kind": "end_turn", "args": [], "label": "End turn"}])
    return v


def test_a_winning_knight_ends_the_game_cleanly(view, tmp_path):
    start = _main_view(view)
    over = json.loads(json.dumps(start))
    over.update(phase="terminal", winner=start["human"], actions=[], revision=3)
    knight = {"revision": 3, "seat": start["human"], "kind": "play_knight", "args": [],
              "deltas": [[0] * 5, [0] * 5]}
    over["log"] = start["log"] + [knight]
    end = {"id": "g", "view": over, "status": "victory",
           "events": [knight, {"event": "result", "won": True, "reason": "victory"}]}
    client = FakeClient({"id": "g", "view": start, "status": "active", "events": []}, [end])
    action = Action(K.PLAY_KNIGHT, start["human"], {"robber_hex_id": 3, "target_player": 1 - start["human"]})
    summary = vinco.play(client, FixedAgent(action), deadline_s=1, seed=0, record=tmp_path / "g.jsonl")
    assert client.sent == [(2, "play_knight", [])]
    assert summary["winner"] == start["human"] and summary["stats"]["followup_skipped_game_over"] == 1


def test_untranslatable_moves_are_never_substituted(view, tmp_path):
    start = _main_view(view)
    client = FakeClient({"id": "g", "view": start, "status": "active", "events": []}, [])
    action = Action(K.BUILD_CITY, start["human"], {"node_id": 0})
    with pytest.raises(vinco.BridgeError, match="does not offer"):
        vinco.play(client, FixedAgent(action), deadline_s=1, seed=0, record=tmp_path / "g.jsonl")
    assert client.sent == []
    assert any(json.loads(l)["kind"] == "untranslatable" for l in (tmp_path / "g.jsonl").open())


def test_rule_change_stops_before_any_move(view, tmp_path):
    start = dict(view, rules=dict(view["rules"], victory_points=10))
    client = FakeClient({"id": "g", "view": start, "status": "active", "events": []}, [])
    with pytest.raises(vinco.BridgeError, match="rules"):
        vinco.play(client, FixedAgent(None), deadline_s=1, seed=0, record=tmp_path / "g.jsonl")


def test_run_lock_is_exclusive(tmp_path):
    with vinco.RunLock(tmp_path):
        with pytest.raises(vinco.BridgeError, match="another"):
            vinco.RunLock(tmp_path).__enter__()
    with vinco.RunLock(tmp_path):
        pass


def test_probe_game_replays_with_matching_legal_moves():
    """A full recorded site game (98 distinct revisions): tracker, snapshots and legal-move parity."""
    import gzip

    frames = json.loads(gzip.decompress((FIXTURE.parent / "vinco_probe_trace.json.gz").read_bytes()))
    topo = vinco.Topology.from_board(frames[0]["view"]["board"])
    tracker = vinco.Tracker(human=frames[0]["view"]["human"])
    rng = random.Random(0)
    compared = Counter()
    for frame in frames:
        view = frame["view"]
        tracker.absorb(view, frame["events"] + view["log"])
        if vinco.our_turn(view):
            state = vinco.fix_setup_node(vinco.snapshot(view, tracker, topo, rng), view, tracker, topo)
            assert vinco.legality_diff(state, view, topo) == {}, view["revision"]
            compared[view["phase"]] += 1
    assert tracker.belief.resets == 0
    assert tracker.belief.total == frames[-1]["view"]["players"][tracker.vinco]["resources"]
    assert compared["main"] >= 20 and compared["pre_roll"] >= 20 and compared["robber"] >= 3


def test_legal_trades_reveal_an_empty_bank_pile():
    t = vinco.Tracker(human=1, hand=(4, 0, 0, 0, 3))
    t.belief = vinco.HandBelief(hands={(0, 0, 1, 0, 16): .1, (0, 0, 2, 0, 15): .9})
    view = {"actions": [{"kind": "bank_trade", "args": [0, r]} for r in (1, 2, 3)]}
    t.observe_bank(view)   # ore is not offered, so its pile is empty
    assert t.belief.hands == {(0, 0, 1, 0, 16): 1.}
    t.observe_bank({"actions": [{"kind": "end_turn", "args": []}]})
    assert t.belief.total == 17
