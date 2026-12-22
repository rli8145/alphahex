"""Train the duel network (P6.3).

`imitate` fits labelled positions; `selfplay` then improves the network by
playing itself with PPO, rewarded only for winning. Both apply a random board
symmetry to every sample.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import duel, duel_net

SHARD_VERSION = 1


class Symmetry:
    """Permute a batch of features and per-move targets by random board symmetries, on the device."""

    def __init__(self, device):
        nodes, edges, tiles = duel.symmetries()
        # x_new[image[i]] = x[i], so gather with the inverse permutation.
        inv = [np.argsort(x, 1) for x in (nodes, edges, tiles)]
        moves = np.concatenate([inv[0], 54 + inv[0], 108 + inv[1], 180 + inv[2],
                                np.tile(np.arange(199, duel.ACTIONS), (12, 1))], 1)
        self.n, self.e, self.t, self.m = (torch.as_tensor(x, device=device) for x in (*inv, moves))
        self.image = torch.as_tensor(np.argsort(moves, 1), device=device)

    def __call__(self, features, *per_move, action=None):
        nodes, edges, tiles, players, glob = features
        k = torch.randint(12, (len(nodes),), device=nodes.device)

        def turn(x, table):
            index = table[k]
            return x.gather(1, index.unsqueeze(-1).expand(-1, -1, x.shape[-1])) if x.dim() == 3 else x.gather(1, index)

        out = (turn(nodes, self.n), turn(edges, self.e), turn(tiles, self.t), players, glob)
        rest = tuple(turn(x, self.m) for x in per_move)
        if action is not None:
            rest += (self.image[k].gather(1, action[:, None])[:, 0],)
        return out, rest


def to_device(arrays, device):
    return tuple(torch.as_tensor(a).to(device, non_blocking=True) for a in arrays)


def masked(logits, mask):
    return logits.float().masked_fill(~mask, -1e9)


def imitate(args):
    device = torch.device("cuda")
    files = sorted(args.data.glob("*.npz"))
    held, files = files[-1:], files[:-1]
    net = duel_net.load(args.start, device)[0].train() if args.start else duel_net.DuelNet(args.hidden, args.blocks).to(device)
    print(f"{sum(p.numel() for p in net.parameters()):,} parameters, {len(files)} training shards", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    turn, buf, rng = Symmetry(device), duel.Buffers(args.batch), np.random.default_rng(0)
    teacher, step, start = None, 0, time.time()

    def shard(path):
        nonlocal teacher
        z = np.load(path)
        if int(z["version"]) != SHARD_VERSION or int(z["engine"]) != duel.DUEL_VERSION:
            raise ValueError("shard written for another version")
        teacher = str(z["teacher"])
        return np.ascontiguousarray(z["state"]).view(duel.GAME)[:, 0], z["policy"], z["value"], z["winner"]

    def batch(data, index):
        games = data[0][index]
        x = to_device(buf.encode(games, threads=args.threads), device)
        mask = torch.as_tensor(duel.legal(games, args.threads), device=device).bool()
        policy, value = (torch.as_tensor(d[index], device=device).float() for d in data[1:3])
        won = torch.as_tensor(data[3][index], device=device)
        result = torch.where(won < 0, value, (won == torch.as_tensor(games["cur"], device=device)).float())
        return x, mask, policy, value, result

    def loss(x, mask, policy, value, result):
        logits, win, _ = net(*x)
        logp = masked(logits, mask).log_softmax(-1)
        entropy = -(policy * policy.clamp_min(1e-9).log()).sum(-1)
        kl = (-(policy * logp).sum(-1) - entropy).mean()
        target = args.teacher_value * value + (1 - args.teacher_value) * result
        return kl, F.binary_cross_entropy_with_logits(win, target), logp, win

    test = shard(held[0])
    total = args.epochs * sum(np.load(f)["value"].shape[0] for f in files) // args.batch
    for epoch in range(args.epochs):
        for path in rng.permutation(files):
            data = shard(path)
            order = rng.permutation(len(data[0]))
            for i in range(0, len(order) - args.batch + 1, args.batch):
                for group in opt.param_groups:
                    group["lr"] = args.lr * min(1, (step + 1) / 500) * (.02 + .98 * .5 * (1 + math.cos(math.pi * min(1, step / total))))
                x, mask, policy, value, result = batch(data, np.sort(order[i:i + args.batch]))
                x, (mask, policy) = turn(x, mask, policy)
                kl, bce, _, _ = loss(x, mask, policy, value, result)
                opt.zero_grad(set_to_none=True)
                (kl + args.value_weight * bce).backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                step += 1
            net.eval()
            with torch.no_grad():
                rows = []
                for i in range(0, min(len(test[0]), 40 * args.batch) - args.batch + 1, args.batch):
                    x, mask, policy, value, result = batch(test, np.arange(i, i + args.batch))
                    kl, bce, logp, win = loss(x, mask, policy, value, result)
                    rows.append([kl.item(), (logp.argmax(-1) == policy.argmax(-1)).float().mean().item(),
                                 (torch.sigmoid(win) - value).abs().mean().item()])
            net.train()
            kl, top1, gap = np.mean(rows, 0)
            print(f"epoch {epoch} step {step}/{total}: held-out KL {kl:.4f}, same top move {top1:.3f}, "
                  f"win estimate gap {gap:.3f}, {step * args.batch / (time.time() - start):,.0f}/s", flush=True)
            duel_net.save(args.out, net, provenance=f"imitation of {teacher} network outputs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("imitate")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--start", type=Path)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--blocks", type=int, default=4)
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--teacher-value", type=float, default=.7)
    p.add_argument("--value-weight", type=float, default=1.0)
    p.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    imitate(args)


if __name__ == "__main__":
    main()
