"""A win estimate learned from the results of many games of our own (P6.8).

`play` lets a network play itself on all ten port layouts and keeps a share of
the positions with who won. `fit` trains a copy of the network to predict the
winner. The search reads this copy where its playouts stop.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import duel, duel_net, duel_search
from .duel_train import Symmetry, to_device

RESULT_VERSION = 1


def play(searcher, out: Path, positions, seed, games=2048, wander=.15, keep=.25, cap=400, shard=250_000, player="", first_shard=0):
    """Write shards of positions from finished games: `state`, `winner`, `margin` (seat 0's final points minus seat 1's).

    The top move is played, except that a share `wander` of moves is drawn from
    the network's distribution, so other plausible moves are seen too. A game at
    the turn cap goes to a seat the network gives over 90%, and is dropped otherwise.
    """
    rng, serial = np.random.default_rng((seed, first_shard)), seed * 10**9 + first_shard * 10**7
    board, ids = duel.new_games(np.arange(serial, serial + games)), np.arange(games)
    serial, next_id, results, store, waiting, made, clock = serial + games, games, {}, [], 0, 0, time.time()
    finished = capped = 0
    look = shard      # positions to have before looking for a shard's worth from finished games
    while made < positions:
        duel.advance(board, cap=cap, threads=searcher.threads)
        late = np.flatnonzero((board["winner"] < 0) & (board["turn"] > cap))
        winner = board["winner"].astype(int)
        if len(late):
            win = searcher.evaluate(board[late])[1]
            sure = np.maximum(win, 1 - win) > .9
            winner[late] = np.where(sure, np.where(win > .5, board["cur"][late], 1 - board["cur"][late]), -1)
            capped += len(late)
        over = np.flatnonzero((board["winner"] >= 0) | (board["turn"] > cap))
        if len(over):
            points = duel.info(board[over])[:, 6:8].astype(int)
            results.update({ids[i]: (winner[i], a - b) for i, (a, b) in zip(over, points)})
            finished += len(over)
            board[over] = duel.new_games(np.arange(serial, serial + len(over)))
            ids[over] = np.arange(next_id, next_id + len(over))
            serial, next_id = serial + len(over), next_id + len(over)
            continue
        p = searcher.evaluate(board)[0].exp().cpu().numpy()
        drawn = (p.cumsum(1) > rng.random((games, 1)) * p.sum(1, keepdims=True)).argmax(1)
        kept = np.flatnonzero(rng.random(games) < keep)
        store.append((board[kept], ids[kept]))
        waiting += len(kept)
        duel.step(board, np.where(rng.random(games) < wander, drawn, p.argmax(1)), threads=searcher.threads)
        if waiting >= look:
            state, gid = (np.concatenate(x) for x in zip(*store))
            known = np.isin(gid, np.fromiter(results, int))
            if known.sum() < shard:
                store, look = [(state, gid)], waiting + max(games, shard - int(known.sum()))
                continue
            won, margin = np.array([results[g] for g in gid[known]]).T
            use = won >= 0
            store, waiting = [(state[~known], gid[~known])], int((~known).sum())      # running games go in a later shard
            results, look = {}, waiting + shard
            state = state[known][use]
            path = out / f"games-{seed}-{first_shard:03d}.npz"
            with open(path.with_suffix(".tmp"), "wb") as f:
                np.savez(f, version=RESULT_VERSION, engine=duel.DUEL_VERSION, player=player, winner=won[use].astype(np.int8),
                         margin=margin[use].astype(np.int8), state=state.view(np.uint8).reshape(len(state), -1), game=gid[known][use])
            path.with_suffix(".tmp").replace(path)
            first_shard, made = first_shard + 1, made + len(state)
            print(f"{made:,} positions, {finished:,} games, {capped:,} at the turn cap, {finished / (time.time() - clock):.1f} games/s",
                  flush=True)


def load(path):
    z = np.load(path)
    if int(z["version"]) != RESULT_VERSION or int(z["engine"]) != duel.DUEL_VERSION:
        raise ValueError("shard written for another version")
    return np.ascontiguousarray(z["state"]).view(duel.GAME)[:, 0], z["winner"], z["margin"], str(z["player"])


def fit(args):
    """Train `--start` to predict winners. Prints the held-out log loss next to the starting network's."""
    device = torch.device(args.device)
    files = sorted(args.data.glob("games-*.npz"))
    held, files = files[-1], files[:-1]
    net, data = duel_net.load(args.start, device)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    turn, buf, clock = Symmetry(device), duel.Buffers(args.batch), time.time()

    def batch(shard, index):
        games = shard[0][index]
        seat0 = games["cur"] == 0
        won = torch.as_tensor(shard[1][index] == games["cur"], device=device).float()
        margin = torch.as_tensor(np.where(seat0, 1, -1) * shard[2][index] / 15, device=device).float()
        return to_device(buf.encode(games, threads=args.threads), device), won, margin

    test = load(held)

    @torch.no_grad()
    def check():
        net.eval()
        rows = np.arange(0, len(test[0]) - args.batch + 1, args.batch)[:args.checks]
        loss = torch.cat([F.binary_cross_entropy_with_logits(net(*x)[1].float(), won, reduction="none")
                          for x, won, _ in (batch(test, np.arange(i, i + args.batch)) for i in rows)]).cpu().numpy()
        turns = test[0]["turn"][:len(loss)]
        net.train()
        parts = [f"{loss[(turns >= a) & (turns < b)].mean():.4f}" for a, b in ((0, 20), (20, 50), (50, 999)) if ((turns >= a) & (turns < b)).any()]
        return f"{loss.mean():.4f} (turns 0-19, 20-49, 50+: {', '.join(parts)})"

    print(f"{len(files)} shards; held-out log loss at the start {check()}", flush=True)
    order = [f for epoch in range(args.epochs) for f in np.random.default_rng(epoch).permutation(files)]
    total, step = sum(len(np.load(f)["winner"]) // args.batch for f in files) * args.epochs, 0
    for k, path in enumerate(order):
        shard = load(path)
        rows = np.random.default_rng(k).permutation(len(shard[0]))
        for i in range(0, len(rows) - args.batch + 1, args.batch):
            for group in opt.param_groups:
                group["lr"] = args.lr * min(1, (step + 1) / 200) * (.02 + .98 * .5 * (1 + math.cos(math.pi * min(1, step / total))))
            x, won, margin = batch(shard, np.sort(rows[i:i + args.batch]))
            x, _ = turn(x)
            _, win, points = net(*x)
            loss = F.binary_cross_entropy_with_logits(win.float(), won) + args.margin * F.mse_loss(points.float(), margin)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            step += 1
        if (k + 1) % args.every == 0 or k + 1 == len(order):
            print(f"shard {k + 1}/{len(order)}: held-out log loss {check()}, {step * args.batch / (time.time() - clock):,.0f}/s", flush=True)
            duel_net.save(args.out, net, provenance=f"{data['provenance']} + win estimate from games of ({shard[3]})", use="win estimate only")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("play")
    p.add_argument("--net", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--positions", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--games", type=int, default=2048)
    p.add_argument("--keep", type=float, default=.25, help="share of positions kept; neighbours say nearly the same")
    p.add_argument("--shard", type=int, default=250_000)
    q = sub.add_parser("fit")
    q.add_argument("--data", type=Path, required=True)
    q.add_argument("--start", type=Path, required=True)
    q.add_argument("--out", type=Path, required=True)
    q.add_argument("--epochs", type=int, default=1)
    q.add_argument("--batch", type=int, default=1024)
    q.add_argument("--lr", type=float, default=5e-4)
    q.add_argument("--margin", type=float, default=.5, help="weight of predicting the final points")
    q.add_argument("--checks", type=int, default=100, help="held-out batches per report")
    q.add_argument("--every", type=int, default=4, help="shards between reports")
    for x in (p, q):
        x.add_argument("--threads", type=int, default=4)
        x.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    if args.mode == "fit":
        return fit(args)
    net, data = duel_net.load(args.net, args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    done = [len(np.load(f)["winner"]) for f in sorted(args.out.glob(f"games-{args.seed}-*.npz"))]
    if sum(done) < args.positions:
        play(duel_search.Searcher(net, device=args.device, threads=args.threads, chunk=2048), args.out, args.positions - sum(done),
             args.seed, args.games, keep=args.keep, shard=args.shard, player=data["provenance"], first_shard=len(done))
    print("done", flush=True)


if __name__ == "__main__":
    main()
