"""Label our own games with moves improved by short playouts (P6.8).

The network plays itself on all ten port layouts. At every open decision its
candidates are played forward on shared futures, and the move distribution is
tilted toward those that did better. `duel_train imitate --start` then fits a
network to these labels, so it learns what the search found out.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from . import duel, duel_net, duel_search
from .duel_train import SHARD_VERSION


def improved(logp, wins, tau):
    """Move probabilities after tilting `logp` by the playouts' win chances: p * exp(win / tau), renormalized.

    `wins` maps tried moves to win chances. Moves not tried count as average
    ones, so together they neither gain nor lose from the comparison.
    """
    tried = np.fromiter(wins, int)
    win = np.fromiter(wins.values(), float)
    weight = np.exp(logp[tried] - logp[tried].max())
    tilt = np.zeros(len(logp))
    tilt[tried] = (win - (weight * win).sum() / weight.sum()) / tau
    p = np.where(logp > -1e8, logp + tilt, -np.inf)
    p = np.exp(p - p.max())
    return p / p.sum()


def label(searcher, out: Path, positions, seed, tau, games=256, shard=100_000, teacher="search", first_shard=0):
    """Write shards for `imitate`. The state is saved before the move, the value is the searched win chance."""
    rng, serial = np.random.default_rng((seed, first_shard)), seed * 10**9 + first_shard * 10**7
    board = duel.new_games(np.arange(serial, serial + games))
    ids, serial = np.arange(games), serial + games
    next_id, results, store, made, clock = games, {}, [], 0, time.time()
    stats = dict(decisions=0, searched=0, changed=0)
    while made < positions:
        duel.advance(board, threads=searcher.threads)
        over = np.flatnonzero((board["winner"] >= 0) | (board["turn"] > 400))
        if len(over):
            results.update((ids[i], board["winner"][i]) for i in over if board["winner"][i] >= 0)
            board[over] = duel.new_games(np.arange(serial, serial + len(over)))
            ids[over], serial, next_id = np.arange(next_id, next_id + len(over)), serial + len(over), next_id + len(over)
            continue
        logp = searcher.evaluate(board)[0].cpu().numpy().astype(float)
        picks = searcher.choose_many(board, rng)
        policy = np.stack([improved(q, d["wins"], tau) if "wins" in d else np.exp(q) for q, (_, _, d) in zip(logp, picks)])
        value = np.array([w for _, w, _ in picks], np.float32)
        store.append((board.copy(), policy.astype(np.float16), value, ids.copy()))
        stats["decisions"] += games
        stats["searched"] += sum("wins" in d for _, _, d in picks)
        stats["changed"] += int((policy.argmax(1) != logp.argmax(1)).sum())
        made += games
        # Sampling keeps the games varied; the labels do not depend on which move is played.
        pick = (policy.cumsum(1) > rng.random((games, 1)) * policy.sum(1, keepdims=True)).argmax(1)
        duel.step(board, pick, threads=searcher.threads)
        if len(store) * games >= shard or made >= positions:
            state, policy, value, gid = (np.concatenate(x) for x in zip(*store))
            won = np.array([results.get(g, -1) for g in gid], np.int8)
            path = out / f"search-{seed}-{first_shard:03d}.npz"
            with open(path.with_suffix(".tmp"), "wb") as f:      # renamed when whole, so a crash leaves no broken shard
                np.savez(f, version=SHARD_VERSION, teacher=teacher, engine=duel.DUEL_VERSION,
                         state=state.view(np.uint8).reshape(len(state), -1), policy=policy, value=value, winner=won, game=gid)
            path.with_suffix(".tmp").replace(path)
            store, first_shard = [], first_shard + 1
            print(f"{made:,} positions, {len(results):,} finished games, {stats}, {made / (time.time() - clock):,.1f}/s", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--net", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--positions", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--tau", type=float, default=.1, help="win-chance gap that multiplies a move's odds by e")
    parser.add_argument("--candidates", type=int, default=4)
    parser.add_argument("--futures", type=int, default=16)
    parser.add_argument("--turns", type=int, default=4)
    parser.add_argument("--games", type=int, default=256)
    parser.add_argument("--shard", type=int, default=100_000)
    parser.add_argument("--chunk", type=int, default=2048)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    net, data = duel_net.load(args.net, args.device)
    # One round, so every candidate is judged on the same futures, and no bonus for the network's own move.
    config = duel_search.SearchConfig(candidates=args.candidates, futures=args.futures, turns=args.turns, rounds=1, prior=0,
                                      seconds=1e9)
    searcher = duel_search.Searcher(net, config, args.device, args.threads, args.chunk)
    args.out.mkdir(parents=True, exist_ok=True)
    done = sorted(args.out.glob(f"search-{args.seed}-*.npz"))
    left = args.positions - len(done) * args.shard
    print(f"{config}, tau {args.tau}, {len(done)} shards already there", flush=True)
    if left > 0:
        label(searcher, args.out, left, args.seed, args.tau, args.games, args.shard,
              f"search over ({data.get('provenance')})", len(done))
    print("done", flush=True)


if __name__ == "__main__":
    main()
