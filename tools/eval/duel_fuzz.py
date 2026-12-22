"""Random games in our engine mirrored into the external fast engine, comparing legal moves throughout."""

import sys

import numpy as np

from catan_ml import duel
from duel_teacher import Bridge


def fuzz(games, start):
    from qatan.spaces import build_spaces

    bridge, moves = Bridge(build_spaces()), 0
    weight = np.ones(duel.ACTIONS)
    weight[:duel.ROBBER], weight[[duel.BUY, duel.ROADS]] = 6, 5
    for seed in range(start, start + games):
        rng, g = np.random.default_rng(seed), duel.new_games([seed])
        duel.printed_ports(g)
        fast, first = bridge.mirror(g[0], seed)
        g["first"] = g["cur"] = g["turn_seat"] = first
        past = []
        while g["winner"][0] < 0 and g["turn"][0] < 399:
            mine = duel.legal(g)[0]
            slots = np.zeros(len(bridge.flat), bool)
            slots[[int(s) for s in fast.legal_flat()]] = True
            theirs = np.zeros(duel.ACTIONS, np.uint8)
            theirs[bridge.flat[slots]] = 1
            if not np.array_equal(mine, theirs):
                print(f"seed {seed}: {duel.PHASES[g['phase'][0]]}, ours only {np.flatnonzero(mine > theirs)}, theirs only "
                      f"{np.flatnonzero(theirs > mine)}, last moves {past[-7:]}, their phase {fast.phase}, "
                      f"held {g['held'][0].tolist()} dev_used {g['dev_used'][0]} road_left {g['road_left'][0].tolist()} "
                      f"vp {duel.info(g)[0].tolist()} over {fast.over}")
                return
            p = mine * weight
            a = int(rng.choice(duel.ACTIONS, p=p / p.sum()))
            past.append(a)
            before = g.copy()
            duel.step(g, [a])
            bridge.follow(fast, g, 0, before[0], a, slots)
            moves += 1
        assert bool(fast.over) == bool(g["winner"][0] >= 0) or g["turn"][0] >= 399, f"seed {seed}: end differs"
    print(f"fuzz: {games} games, {moves} moves, no differences")


if __name__ == "__main__":
    fuzz(int(sys.argv[1]), int(sys.argv[2]))
