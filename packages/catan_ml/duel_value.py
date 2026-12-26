"""A win estimate learned from the results of many games of our own (P6.8).

`play` lets a network play itself on all ten port layouts and keeps a share of
the positions with how the game went on. `fit` trains a copy of the network to
predict that. The search reads this copy where its playouts stop.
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

RESULT_VERSION = 2


def smoothed(wins, end, lam):
    """Lambda returns for one game: each decision's target blends all later estimates `wins[t + 1:]` and the `end`."""
    out, later = np.empty(len(wins), np.float32), end
    for t in range(len(wins) - 1, -1, -1):
        out[t] = later
        later = (1 - lam) * wins[t] + lam * later
    return out


def play(searcher, out: Path, positions, seed, games=2048, wander=.15, keep=.08, sure=.98, lam=.97, cap=400, shard=250_000,
         player="", first_shard=0):
    """Write shards of positions with `target` (seat 0's win chance from what followed) and `winner` (-1 if stopped early).

    The top move is played, except that a share `wander` of moves is drawn from
    the network's distribution, so other plausible moves are seen too. A game
    stops once the network is `sure` of the winner, since such games can drag on
    for a hundred turns, and its last estimate stands in for the result.
    """
    rng, serial = np.random.default_rng((seed, first_shard)), seed * 10**9 + first_shard * 10**7
    board, ids = duel.new_games(np.arange(serial, serial + games)), np.arange(games)
    serial, next_id, store, ready, waiting, made, clock = serial + games, games, [], [], 0, 0, time.time()
    path, finished, stopped = [[] for _ in range(games)], 0, 0      # seat 0's estimates since each game began
    kept = [[] for _ in range(games)]                               # (decision, position) pairs
    while made < positions:
        duel.advance(board, cap=cap, threads=searcher.threads)
        logp, win = searcher.evaluate(board)      # meaningless for finished games, which are replaced below
        win = np.where(board["cur"] == 0, win, 1 - win)
        done = board["winner"] >= 0
        over = done | (board["turn"] > cap) | (np.maximum(win, 1 - win) > sure)
        for i in np.flatnonzero(over):
            if kept[i]:
                target = smoothed(np.array(path[i]), float(board["winner"][i] == 0) if done[i] else win[i], lam)
                at, states = zip(*kept[i])
                ready.append((np.stack(states), target[list(at)], np.full(len(at), board["winner"][i], np.int8), np.full(len(at), ids[i])))
                waiting += len(at)
            path[i], kept[i] = [], []
        finished, stopped = finished + int(over.sum()), stopped + int((over & ~done).sum())
        if over.any():
            n = int(over.sum())
            board[over], ids[over] = duel.new_games(np.arange(serial, serial + n)), np.arange(next_id, next_id + n)
            serial, next_id = serial + n, next_id + n
        live = np.flatnonzero(~over)
        p = logp.exp().cpu().numpy()[live]
        drawn = (p.cumsum(1) > rng.random((len(live), 1)) * p.sum(1, keepdims=True)).argmax(1)
        for i in live[rng.random(len(live)) < keep]:
            kept[i].append((len(path[i]), board[i].copy()))
        for i in live:
            path[i].append(win[i])
        action = np.full(games, -1, np.int32)      # new games start on the next round
        action[live] = np.where(rng.random(len(live)) < wander, drawn, p.argmax(1))
        duel.step(board, action, threads=searcher.threads)
        if waiting >= shard:
            state, target, winner, game = (np.concatenate(x) for x in zip(*ready))
            name = out / f"games-{seed}-{first_shard:03d}.npz"
            with open(name.with_suffix(".tmp"), "wb") as f:
                np.savez(f, version=RESULT_VERSION, engine=duel.DUEL_VERSION, player=player, winner=winner, target=target,
                         state=state.view(np.uint8).reshape(len(state), -1), game=game)
            name.with_suffix(".tmp").replace(name)
            first_shard, made, ready, waiting = first_shard + 1, made + len(state), [], 0
            print(f"{made:,} positions, {finished:,} games, {stopped:,} stopped early, {finished / (time.time() - clock):.1f} games/s",
                  flush=True)


def load(path):
    z = np.load(path)
    if int(z["version"]) != RESULT_VERSION or int(z["engine"]) != duel.DUEL_VERSION:
        raise ValueError("shard written for another version")
    return np.ascontiguousarray(z["state"]).view(duel.GAME)[:, 0], z["target"], z["winner"], str(z["player"])


def fit(args):
    """Train `--start` on the targets. Reports the held-out log loss on them."""
    device = torch.device(args.device)
    files = sorted(args.data.glob("games-*.npz"))
    held, files = files[-1], files[:-1]
    net, data = duel_net.load(args.start, device)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    turn, buf, clock = Symmetry(device), duel.Buffers(args.batch), time.time()

    def batch(shard, index):
        games = shard[0][index]
        target = np.where(games["cur"] == 0, shard[1][index], 1 - shard[1][index])
        return to_device(buf.encode(games, threads=args.threads), device), torch.as_tensor(target, device=device).float()

    test = load(held)

    @torch.no_grad()
    def check():
        net.eval()
        rows = np.arange(0, len(test[0]) - args.batch + 1, args.batch)[:args.checks]
        loss = torch.cat([F.binary_cross_entropy_with_logits(net(*x)[1].float(), y, reduction="none")
                          for x, y in (batch(test, np.arange(i, i + args.batch)) for i in rows)]).cpu().numpy()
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
            x, y = batch(shard, np.sort(rows[i:i + args.batch]))
            x, _ = turn(x)
            loss = F.binary_cross_entropy_with_logits(net(*x)[1].float(), y)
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
    p.add_argument("--keep", type=float, default=.08, help="share of positions kept; many from one game invite memorizing")
    p.add_argument("--sure", type=float, default=.98, help="stop a game above this win chance")
    p.add_argument("--lam", type=float, default=.97, help="weight of later estimates, per decision")
    p.add_argument("--shard", type=int, default=250_000)
    q = sub.add_parser("fit")
    q.add_argument("--data", type=Path, required=True)
    q.add_argument("--start", type=Path, required=True)
    q.add_argument("--out", type=Path, required=True)
    q.add_argument("--epochs", type=int, default=1)
    q.add_argument("--batch", type=int, default=1024)
    q.add_argument("--lr", type=float, default=2e-4)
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
             args.seed, args.games, keep=args.keep, sure=args.sure, lam=args.lam, shard=args.shard, player=data["provenance"], first_shard=len(done))
    print("done", flush=True)


if __name__ == "__main__":
    main()
