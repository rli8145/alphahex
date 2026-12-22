"""Mirror games between the external simulator and native/duel.cpp (isolated interpreter only).

`parity` plays random games in both engines and compares everything after each move.
"""

import random
import sys

import numpy as np

import cppanatron as cpp
from catan_eval import vinco
from catan_ml import duel
from openbots_host import SETUP, Table

A = cpp.ActionType
# External resource order is wood, brick, sheep, wheat, ore: the same as ours.
KINDS = list(cpp.Resource)
CARDS = [cpp.DevelopmentCard.KNIGHT, cpp.DevelopmentCard.VICTORY_POINT, cpp.DevelopmentCard.ROAD_BUILDING,
         cpp.DevelopmentCard.YEAR_OF_PLENTY, cpp.DevelopmentCard.MONOPOLY]
CARD_AT = [list(cpp.DevelopmentCard).index(c) for c in CARDS]
PAIR = {p: i for i, p in enumerate(duel.PAIRS)}


class Mirror:
    """One external game and our copy of it."""

    def __init__(self, seed):
        table = Table(None, seed, 0, 0)
        self.theirs, self.table = table.game, table
        self.topo = vinco.Topology.from_board(table.view()["board"])
        self.edge_of = {e: self.topo.edges[i] for i, e in enumerate(table.edges)}
        self.tile_of = {t: self.topo.hexes[i] for i, t in enumerate(table.tiles)}
        self.ours = duel.new_games([seed])
        g, b = self.ours[0], self.theirs.board
        for t, ours in self.tile_of.items():
            tile = b.map.tile_at(t)
            g["tres"][ours] = -1 if tile.resource is None else KINDS.index(tile.resource)
            g["tnum"][ours] = tile.number or 0
        g["robber"] = self.tile_of[tuple(b.robber_coordinate)]
        g["port"][:] = 0
        for port in table.view()["board"]["ports"]:
            kind = 6 if port["resource"] is None else (1, 0, 2, 3, 4)[port["resource"]] + 1   # site order to ours
            for n in port["nodes"]:
                g["port"][self.topo.nodes[n]] = kind
        g["first"] = g["cur"] = g["turn_seat"] = self.theirs.current_player_index
        self.ours[0] = g

    def index(self, a):
        """An external action as our action index."""
        k, v = a.action_type, a.value
        if k == A.BUILD_SETTLEMENT:
            return duel.SETTLE + self.topo.nodes[v]
        if k == A.BUILD_CITY:
            return duel.CITY + self.topo.nodes[v]
        if k == A.BUILD_ROAD:
            return duel.ROAD + self.edge_of[tuple(sorted(v))]
        if k == A.MOVE_ROBBER:
            return duel.ROBBER + self.tile_of[tuple(v[0])]
        if k == A.MARITIME_TRADE:
            give, take = KINDS.index(v[0]), KINDS.index(v[-1])
            return duel.TRADE + 4 * give + take - (take > give)
        if k == A.PLAY_YEAR_OF_PLENTY:
            return duel.PLENTY + PAIR[tuple(sorted(KINDS.index(r) for r in v))]
        if k == A.PLAY_MONOPOLY:
            return duel.MONOPOLY + KINDS.index(v)
        if k == A.DISCARD_RESOURCE:
            return duel.DISCARD + KINDS.index(v)
        return {A.ROLL: duel.ROLL, A.END_TURN: duel.END, A.BUY_DEVELOPMENT_CARD: duel.BUY,
                A.PLAY_KNIGHT_CARD: duel.KNIGHT, A.PLAY_ROAD_BUILDING: duel.ROADS}[k]

    def moves(self):
        """Our index -> external action. A robber move steals whenever it can."""
        out = {}
        for a in self.theirs.playable_actions:
            i = self.index(a)
            if a.action_type == A.MOVE_ROBBER and i in out and a.value[1] is None:
                continue
            out[i] = a
        return out

    def play(self, index, action, rng):
        g = self.theirs
        seat = g.current_player_index
        chance = -1
        if index == duel.ROLL:
            chance = rng.choices(range(2, 13), weights=list(g.roll_probabilities()))[0]
            first = max(1, chance - 6)
            g.execute(action, dice=(first, chance - first))
        else:
            cards, hand = g.player(seat).development_cards, g.player(seat).resources
            g.execute(action)
            if index == duel.BUY:
                diff = [b - a for a, b in zip(cards, g.player(seat).development_cards)]
                chance = CARD_AT.index(diff.index(1))
            elif duel.ROBBER <= index < duel.ROLL:
                diff = [b - a for a, b in zip(hand, g.player(seat).resources)]
                chance = diff.index(1) if 1 in diff else -1
        duel.step(self.ours, [index], [chance])

    def compare(self):
        t, o = self.theirs, self.ours[0]
        winner = t.winning_player_index
        assert (-1 if winner is None else winner) == o["winner"], f"winner {winner} {o['winner']} {duel.info(self.ours)[0]} turn seat {o['turn_seat']}"
        for s in (0, 1):
            p = t.player(s)
            assert list(p.resources) == o["res"][s].tolist(), f"hand {s}"
            assert [p.development_cards[i] for i in CARD_AT] == (o["held"][s] + o["fresh"][s]).tolist(), "cards"
            assert p.longest_road_length == o["road_len"][s], f"road length {p.longest_road_length} {o['road_len'][s]}"
            assert p.has_road == (o["lr"] == s) and p.has_army == (o["la"] == s), "awards"
            facts = duel.info(self.ours)[0]
            assert (p.victory_points, p.actual_victory_points) == (facts[4 + s], facts[6 + s]), "points"
        if winner is None:
            assert t.current_player_index == o["cur"], "seat to move"
            mine = set(np.flatnonzero(duel.legal(self.ours)[0]).tolist())
            theirs = set(self.moves())
            assert mine == theirs, f"legal phase {duel.PHASES[o['phase']]}: ours {sorted(mine - theirs)} theirs {sorted(theirs - mine)}"
            if duel.PHASES[o["phase"]] == "pre_roll":
                assert np.allclose(duel.odds(self.ours, int(o["cur"])), t.roll_probabilities(), atol=1e-9),                     f"dice {t.dice_deck} ours {o['sevens']} {o['recent']} {o['streak_seat']} {o['streak_len']} {o['dice_cards']}"


def parity(games, start=0):
    steps = 0
    for seed in range(start, start + games):
        rng, m = random.Random(seed), Mirror(seed)
        m.compare()
        while m.theirs.winning_player_index is None and steps < 10**9:
            options = m.moves()
            # Lean toward building so games finish and reach every kind of move.
            weights = [6 if i < duel.ROBBER else 3 if i in (duel.BUY, duel.KNIGHT) else 1 for i in options]
            i = rng.choices(list(options), weights)[0]
            m.play(i, options[i], rng)
            steps += 1
            try:
                m.compare()
            except AssertionError as exc:
                sys.exit(f"seed {seed} step {steps} after {i}: {exc}")
    print(f"parity: {games} games, {steps} moves, no differences")


if __name__ == "__main__":
    parity(int(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 0)
