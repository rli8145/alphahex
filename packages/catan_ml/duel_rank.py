"""Teach the win estimate to tell apart different ways of finishing the same turn (P6.8).

`label` stops our own games at main-phase positions, lists several whole turns
for the seat to move and plays each on from its end over the same futures. The
average result is a far quieter target than who won one game, and differences
within a group are quieter still. `fit` trains on both: the values themselves,
and the gaps between ends of the same turn, which are what a search compares.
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

RANK_VERSION = 1


def label(searcher, out: Path, groups, seed, games=256, every=12, turns=12, futures=32, shard=2000, player="", first_shard=0):
    """Write shards of groups: `state` at each turn's end, its `value` for the seat that ended the turn, and `group`."""
    c = searcher.config
    rng, serial = np.random.default_rng((seed, first_shard)), seed * 10**9 + first_shard * 10**7
    board, serial = duel.new_games(np.arange(serial, serial + games)), serial + games
    ready, made, waiting, clock = [], 0, 0, time.time()
    while made < groups:
        duel.advance(board, threads=searcher.threads)
        logp, win = searcher.evaluate(board)
        over = (board["winner"] >= 0) | (board["turn"] > 400) | (np.abs(win - .5) > .48)      # decided games teach no gaps
        if over.any():
            n = int(over.sum())
            board[over], serial = duel.new_games(np.arange(serial, serial + n)), serial + n
        p = logp.exp().cpu().numpy()
        rows = np.flatnonzero(~over & (board["phase"] == 3) & (p.max(1) < c.sure) & (rng.random(games) < 1 / every))
        if len(rows):
            ends, limits, seats, sizes = [], [], [], []
            for i, found in zip(rows, searcher.list_turns(board[rows], rng, c)):
                found = [m for m, _ in found if m[-1] == duel.END]      # an end without luck, so one position stands for it
                if len(found) < 2:
                    continue
                for m in found:
                    end = board[i:i + 1].copy()
                    for a in m:
                        duel.step(end, [a])
                    ends.append(end)
                sizes.append(len(found))
                limits += [int(board["turn"][i]) + turns] * len(found)
                seats += [int(board["cur"][i])] * len(found)
            if sizes:
                ends, seats, limits = np.concatenate(ends), np.array(seats), np.array(limits)
                worlds = np.repeat(ends, futures)
                at = 0
                for size in sizes:      # one group shares its futures: the same hidden cards and random streams
                    one = np.repeat(ends[at:at + 1], futures)
                    duel_search.deal_hidden(one, int(seats[at]), rng)
                    stream = rng.integers(0, 2**63, futures, dtype=np.uint64)
                    for k in range(at, at + size):
                        part = worlds[k * futures:(k + 1) * futures]
                        for name in ("held", "fresh"):
                            part[name][:, 1 - seats[at]] = one[name][:, 1 - seats[at]]
                        part["deck"], part["rng"] = one["deck"], stream
                    at += size
                value = searcher.playout(worlds, np.repeat(seats, futures), np.repeat(limits, futures)).reshape(-1, futures)
                group = np.repeat(np.arange(len(sizes)), sizes) + made + waiting
                ready.append((ends, value.mean(1).astype(np.float32), seats.astype(np.int8), group))
                waiting += len(sizes)
        live = np.flatnonzero(~over)
        action = np.full(games, -1, np.int32)      # sampled play, for variety
        q = p[live]
        action[live] = (q.cumsum(1) > rng.random((len(live), 1)) * q.sum(1, keepdims=True)).argmax(1)
        duel.step(board, action, threads=searcher.threads)
        if waiting >= shard:
            state, value, seat, group = (np.concatenate(x) for x in zip(*ready))
            name = out / f"rank-{seed}-{first_shard:03d}.npz"
            with open(name.with_suffix(".tmp"), "wb") as f:
                np.savez(f, version=RANK_VERSION, engine=duel.DUEL_VERSION, player=player, value=value, seat=seat, group=group,
                         state=state.view(np.uint8).reshape(len(state), -1))
            name.with_suffix(".tmp").replace(name)
            first_shard, made, ready, waiting = first_shard + 1, made + waiting, [], 0
            print(f"{made:,} groups, {made / (time.time() - clock):.2f}/s", flush=True)


def load(path):
    z = np.load(path)
    if int(z["version"]) != RANK_VERSION or int(z["engine"]) != duel.DUEL_VERSION:
        raise ValueError("shard written for another version")
    return np.ascontiguousarray(z["state"]).view(duel.GAME)[:, 0], z["value"], z["seat"].astype(int), z["group"], str(z["player"])


def centred(x, group, n):
    """`x` less its group's mean, for groups numbered 0..n-1."""
    count = torch.zeros(n, device=x.device).index_add_(0, group, torch.ones_like(x))
    return x - (torch.zeros(n, device=x.device).index_add_(0, group, x) / count)[group]


def fit(args):
    device = torch.device(args.device)
    files = sorted(args.data.glob("rank-*.npz"))
    parts = [load(f) for f in files]
    net, data = duel_net.load(args.start, device)
    start, _ = duel_net.load(args.start, device)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    turn, rng, clock = Symmetry(device), np.random.default_rng(0), time.time()
    held, parts = parts[-args.held:], parts[:-args.held]

    def merge(shards):
        state, value, seat = (np.concatenate([s[k] for s in shards]) for k in range(3))
        cuts = np.concatenate([np.flatnonzero(np.diff(s[3], prepend=s[3][0] - 1)) + off
                               for s, off in zip(shards, np.cumsum([0] + [len(s[0]) for s in shards]))])
        return state, value, seat, cuts, np.append(cuts[1:], len(state))

    def batch(shard, groups):
        state, value, seat, first, last = shard
        rows = np.concatenate([np.arange(first[g], last[g]) for g in groups])
        group = np.repeat(np.arange(len(groups)), last[groups] - first[groups])
        games = state[rows].copy()
        duel_search.deal_hidden(games, seat[rows], rng)      # the label is an average over the hidden cards
        x = to_device(duel.Buffers(len(games)).encode(games, threads=args.threads), device)
        sign = torch.as_tensor(np.where(games["cur"] == seat[rows], 1, -1), device=device).float()
        return x, sign, torch.as_tensor(value[rows], device=device), torch.as_tensor(group, device=device)

    test, train = merge(held), merge(parts)

    @torch.no_grad()
    def check(model):
        model.eval()
        rows = []
        for g in np.array_split(np.arange(len(test[3])), max(1, len(test[3]) // 200)):
            total = 0
            for _ in range(4):
                x, sign, y, group = batch(test, g)
                total = total + torch.sigmoid(model(*x)[1].float() * sign) / 4
            n = len(g)
            rows.append(torch.stack((total, y, centred(total, group, n), centred(y, group, n))))
        model.train()
        a, b, da, db = torch.cat(rows, 1).cpu().numpy()
        return f"value error {np.sqrt(np.mean((a - b) ** 2)):.4f}, gap correlation {np.corrcoef(da, db)[0, 1]:.3f}, gap slope {np.polyfit(da, db, 1)[0]:.2f}"

    print(f"{len(train[3]):,} training groups, {len(test[3]):,} held out; before: {check(start)}", flush=True)
    steps, step = args.epochs * (len(train[3]) // args.groups), 0
    for epoch in range(args.epochs):
        order = np.random.default_rng(epoch).permutation(len(train[3]))
        for i in range(0, len(order) - args.groups + 1, args.groups):
            for g in opt.param_groups:
                g["lr"] = args.lr * min(1, (step + 1) / 100) * (.02 + .98 * .5 * (1 + math.cos(math.pi * min(1, step / steps))))
            x, sign, y, group = batch(train, order[i:i + args.groups])
            x, _ = turn(x)
            logit = net(*x)[1].float() * sign
            gap = centred(torch.sigmoid(logit), group, args.groups) - centred(y, group, args.groups)
            loss = F.binary_cross_entropy_with_logits(logit, y) + args.gap * gap.square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            step += 1
        print(f"epoch {epoch + 1}: {check(net)}, {time.time() - clock:.0f}s", flush=True)
        duel_net.save(args.out, net, provenance=f"{data['provenance']} + turn ends ranked by playouts of ({held[0][4]})", use="win estimate only")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("label")
    p.add_argument("--net", required=True, help="network that proposes turns and plays them out")
    p.add_argument("--judge", help="network that scores the ends of playouts")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--groups", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--games", type=int, default=256)
    p.add_argument("--every", type=int, default=12, help="label about one in this many main-phase decisions")
    p.add_argument("--plans", type=int, default=6)
    p.add_argument("--futures", type=int, default=32)
    p.add_argument("--turns", type=int, default=12)
    p.add_argument("--shard", type=int, default=2000)
    q = sub.add_parser("fit")
    q.add_argument("--data", type=Path, required=True)
    q.add_argument("--start", type=Path, required=True)
    q.add_argument("--out", type=Path, required=True)
    q.add_argument("--held", type=int, default=1, help="shards held out")
    q.add_argument("--epochs", type=int, default=4)
    q.add_argument("--groups", type=int, default=128, help="groups per step")
    q.add_argument("--lr", type=float, default=2e-4)
    q.add_argument("--gap", type=float, default=30., help="weight of the squared gap error")
    for x in (p, q):
        x.add_argument("--threads", type=int, default=4)
        x.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    if args.mode == "fit":
        return fit(args)
    net, data = duel_net.load(args.net, args.device)
    judge = duel_net.load(args.judge, args.device)[0] if args.judge else None
    config = duel_search.SearchConfig(plans=args.plans)
    args.out.mkdir(parents=True, exist_ok=True)
    done = len(list(args.out.glob(f"rank-{args.seed}-*.npz")))
    if done * args.shard < args.groups:
        label(duel_search.Searcher(net, config, args.device, args.threads, 2048, judge), args.out, args.groups - done * args.shard, args.seed,
              args.games, args.every, args.turns, args.futures, args.shard, data["provenance"], done)
    print("done", flush=True)


if __name__ == "__main__":
    main()
