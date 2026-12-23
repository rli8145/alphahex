"""Seat-swapped games between a duel network and an open-source network.

Every board is played twice, once from each seat. The open-source network
plays its top move. Ours does too, unless --futures adds the search.
"""

import argparse
import math
import time

import numpy as np
import torch

import cppanatron as cpp
from catan_ml import duel, duel_net, duel_search
from duel_teacher import Bridge, load_teacher


@torch.no_grad()
def match(net, teacher, pairs, seed, batch=256, device="cuda", threads=2, search=None):
    from qatan.spaces import ObsBuffers, obs_version

    spaces, (main_net, opener) = load_teacher(teacher, device)
    version, bridge = obs_version(main_net), Bridge(spaces)
    flat = np.where(bridge.flat < 0, duel.ACTIONS, bridge.flat)
    queue = [(seed + k, seat) for k in range(pairs) for seat in (0, 1)]
    wins, margins, rng = {}, [], np.random.default_rng(seed)
    size = min(batch, len(queue))
    games, theirs, keys = np.zeros(size, duel.GAME), [None] * size, [None] * size

    def deal(i):
        keys[i] = queue.pop(0)
        g = duel.new_games([keys[i][0]])
        duel.printed_ports(g)
        fast, first = bridge.mirror(g[0], keys[i][0])
        g["first"] = g["cur"] = g["turn_seat"] = first
        games[i], theirs[i] = g[0], fast

    for i in range(size):
        deal(i)
    live = np.ones(size, bool)
    ours, buf = duel.Buffers(size), ObsBuffers(size, spaces.size, version)
    while live.any():
        rows = np.flatnonzero(live)
        mover = np.array([games[i]["cur"] == keys[i][1] for i in rows])
        actions = np.zeros(size, np.int32)
        if mover.any():
            r = rows[mover]
        if mover.any() and search is not None:
            actions[r] = [a for a, _, _ in search.choose_many(games[r], rng)]
        elif mover.any():
            x = [torch.as_tensor(a, device=device) for a in ours.encode(games[r], threads=threads)]
            mask = torch.as_tensor(duel.legal(games[r]), device=device).bool()
            actions[r] = net(*x)[0].masked_fill(~mask, -1e9).argmax(-1).cpu().numpy()
        cpp.encode_fast_batch([theirs[i] for i in rows], games["cur"][rows].astype(np.int64).tolist(), buf.tiles, buf.nodes,
                              buf.edges, buf.players, buf.glob, buf.mask, None, threads, version)
        masks = np.zeros((size, spaces.size), np.uint8)
        masks[rows] = buf.mask[:len(rows)]
        if (~mover).any():
            k = np.flatnonzero(~mover)
            x = {n: torch.as_tensor(getattr(buf, n)[k], device=device) for n in ("tiles", "nodes", "edges", "players", "glob")}
            m = torch.as_tensor(buf.mask[k], device=device).bool()
            logits = main_net(**x, mask=m)[0]
            setup = torch.as_tensor(games["phase"][rows[k]] < 2, device=device)
            if setup.any():
                logits[setup] = opener(**{n: v[setup] for n, v in x.items()}, mask=m[setup])[0]
            actions[rows[k]] = flat[logits.masked_fill(~m, -1e9).argmax(-1).cpu().numpy()]
        before = games.copy()
        duel.step(games, np.where(live, actions, -1))
        for i in rows:
            bridge.follow(theirs[i], games, i, before[i], int(actions[i]), masks[i])
            if games[i]["winner"] >= 0 or games[i]["turn"] >= 399:
                w, me = games[i]["winner"], keys[i][1]
                wins[keys[i]] = .5 if w < 0 else float(w == me)
                vp = duel.info(games[i:i + 1])[0]
                margins.append(vp[6 + me] - vp[7 - me])
                if queue:
                    deal(i)
                else:
                    live[i] = False
    scores = np.array([(wins[seed + k, 0] + wins[seed + k, 1]) / 2 for k in range(pairs)])
    return scores, float(np.mean(margins))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--net", required=True)
    parser.add_argument("--bot", choices=("clairo", "qatan"), default="clairo")
    parser.add_argument("--pairs", type=int, default=200)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--futures", type=int, default=0, help="first-round playouts per candidate, 0 for no search")
    args = parser.parse_args()
    net, data = duel_net.load(args.net, "cuda")
    search = None
    if args.futures:      # moves of all games share a clock, so the limit is lifted
        search = duel_search.Searcher(net, duel_search.SearchConfig(futures=args.futures, seconds=1e9), threads=2)
    t = time.time()
    scores, margin = match(net, args.bot, args.pairs, args.seed, search=search)
    half = 1.96 * scores.std(ddof=1) / math.sqrt(len(scores))
    print(f"{args.net} ({data.get('provenance')}) {f'with {args.futures}-future search ' if search else ''}vs {args.bot} network: {scores.mean():.3f} +- {half:.3f} over "
          f"{2 * len(scores)} games, mean VP margin {margin:+.2f}, {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
