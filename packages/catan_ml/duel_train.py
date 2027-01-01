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
RESUME_VERSION = 2
SURE = math.log(.985)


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
    """Fit labelled positions. An interrupted run continues from its last finished shard when started again."""
    device = torch.device(args.device)
    files = [f for folder in args.data for f in sorted(folder.glob("*.npz"))]
    held, files = files[-1:], files[:-1]
    if args.start:
        net, before = duel_net.load(args.start, device)
        net.train()
        origin = f"{before['provenance']} + "
    else:
        net, origin = duel_net.DuelNet(args.hidden, args.blocks).to(device), ""
    print(f"{sum(p.numel() for p in net.parameters()):,} parameters, {len(files)} training shards", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    turn, buf = Symmetry(device), duel.Buffers(args.batch)
    teachers = sorted({str(np.load(f)["teacher"]) for f in files})
    step, done, start = 0, 0, time.time()
    resume = args.out.with_suffix(".resume")
    plan = dict(version=RESUME_VERSION, files=[f"{f.parent.name}/{f.name}" for f in files], start=str(args.start or ""),
                held=f"{held[0].parent.name}/{held[0].name}", config=net.config,
                batch=args.batch, epochs=args.epochs, lr=args.lr, teacher_value=args.teacher_value, value_weight=args.value_weight)
    if resume.exists():
        saved = torch.load(resume, map_location=device, weights_only=True)
        if saved["plan"] != plan:
            raise ValueError(f"{resume} belongs to a run with other data or settings")
        net.load_state_dict(saved["net"])
        opt.load_state_dict(saved["opt"])
        step, done = saved["step"], saved["done"]
        print(f"resumed after {done} shards at step {step}", flush=True)
    began = step

    def shard(path):
        z = np.load(path)
        if int(z["version"]) != SHARD_VERSION or int(z["engine"]) != duel.DUEL_VERSION:
            raise ValueError("shard written for another version")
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
        for k, path in enumerate(np.random.default_rng(epoch).permutation(files), epoch * len(files)):
            if k < done:
                continue
            data = shard(path)
            order = np.random.default_rng((epoch, k)).permutation(len(data[0]))
            torch.manual_seed(k)      # board symmetries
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
                  f"win estimate gap {gap:.3f}, {(step - began) * args.batch / (time.time() - start):,.0f}/s", flush=True)
            duel_net.save(args.out, net, provenance=f"{origin}imitation of {', '.join(teachers)} network outputs")
            fresh = resume.with_suffix(".tmp")      # replaced in one move, so a crash cannot leave half a file
            torch.save(dict(plan=plan, net=net.state_dict(), opt=opt.state_dict(), step=step, done=k + 1), fresh)
            fresh.replace(resume)


def lambda_gains(values, outcome, done, lam):
    """Generalized advantages along a (steps, games) grid, all from seat 0's side.

    `values` has one more row than the rest. A finished game's return is its
    outcome, and nothing carries over into the game that replaces it.
    """
    gain, out = torch.zeros_like(values[0]), torch.empty_like(outcome)
    for t in reversed(range(len(outcome))):
        after = torch.where(done[t] > 0, outcome[t], values[t + 1])
        gain = after - values[t] + lam * (1 - done[t]) * gain
        out[t] = gain
    return out


def own_view_gains(values, outcome, done, seat, lam):
    """Like `lambda_gains`, but each seat's decisions are linked only to that seat's later ones.

    A position's value is given from its mover's view, and the two players
    know different cards. Linking every decision to the next one therefore counts the
    change of view as if the move had caused it, mostly when a turn ends.
    `seat` has one row per row of `values`. Also returns which decisions have
    a later one of the same seat, or the game's end, to be judged by. The rest gain 0.
    """
    steps, n = outcome.shape
    at = torch.arange(n, device=values.device)
    after, gain = torch.zeros((2, n), device=values.device), torch.zeros((2, n), device=values.device)
    known = torch.zeros((2, n), dtype=torch.bool, device=values.device)
    out, valid = torch.zeros_like(outcome), torch.zeros_like(outcome, dtype=torch.bool)
    after[seat[steps], at], known[seat[steps], at] = values[steps], True
    for t in reversed(range(steps)):
        over = done[t] > 0
        after, gain, known = torch.where(over, outcome[t], after), torch.where(over, 0., gain), known | over
        s = seat[t]
        valid[t] = known[s, at]
        out[t] = torch.where(valid[t], after[s, at] - values[t] + lam * gain[s, at], 0.)
        after[s, at], gain[s, at], known[s, at] = values[t], out[t], True
    return out, valid


@torch.no_grad()
def head_to_head(a, b, pairs, seed, device, threads=4):
    """Score of network a against b on seat-swapped boards, both playing their top move.

    Returns the score, its 95% half-width and the share of games that reached
    the turn cap, which count as draws.
    """
    games = np.repeat(duel.new_games(np.arange(seed, seed + pairs)), 2)
    seat_a, buf = np.tile([0, 1], pairs), duel.Buffers(2 * pairs)
    while True:
        duel.advance(games, threads=threads)
        live = (games["winner"] < 0) & (games["turn"] <= 400)
        if not live.any():
            break
        actions = np.full(len(games), -1, np.int32)
        for net, mine in ((a, seat_a), (b, 1 - seat_a)):
            rows = np.flatnonzero(live & (games["cur"] == mine))
            if len(rows):
                x = to_device(buf.encode(games[rows], threads=threads), device)
                mask = torch.as_tensor(duel.legal(games[rows], threads), device=device).bool()
                actions[rows] = masked(net(*x)[0], mask).argmax(-1).cpu().numpy()
        duel.step(games, actions, threads=threads)
    won = np.where(games["winner"] < 0, .5, games["winner"] == seat_a).reshape(-1, 2).mean(1)
    return won.mean(), 1.96 * won.std(ddof=1) / math.sqrt(pairs), (games["winner"] < 0).mean()


def selfplay(args):
    """PPO on both seats of the same games. The value is zero-sum, so one return serves both players."""
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    resume = args.out / "latest.pt"
    net, data = duel_net.load(resume if resume.exists() else args.start, device)
    origin = data["provenance"].split(" + ")[0]
    if not resume.exists():
        duel_net.sharpen(net, args.sharpen)
    net.train()
    ema, _ = duel_net.load(resume.with_name("ema.pt") if resume.exists() else args.start, device)
    if not resume.exists():
        duel_net.sharpen(ema, args.sharpen)
    past, _ = duel_net.load(args.start, device)
    anchor, _ = duel_net.load(args.start, device)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.0, eps=1e-5)
    # A second network can judge positions, so learning moves cannot disturb the estimates they are judged by.
    critic = critic_opt = None
    if args.critic != "shared":
        judge = args.out / "critic.pt"
        critic, _ = duel_net.load(judge if judge.exists() else args.start, device)
    if args.critic == "separate":
        critic_opt = torch.optim.AdamW(critic.parameters(), lr=args.lr, weight_decay=0.0, eps=1e-5)
        if resume.exists():
            critic_opt.load_state_dict(torch.load(args.out / "critic-optimizer.pt", map_location=device, weights_only=True))
    update = int(data.get("update", 0))
    if resume.exists():
        opt.load_state_dict(torch.load(args.out / "optimizer.pt", map_location=device, weights_only=True))
    pool = sorted(args.out.glob("past-*.pt")) or [args.start]
    n, steps, turn = args.envs, args.steps, Symmetry(device)
    serial = (args.seed + 1) * 10**10 + update * 10**6
    games = duel.new_games(np.arange(serial, serial + n))
    serial += n
    buf = duel.Buffers(n)
    # In a share of games one seat is an earlier network, so old weaknesses stay punished.
    guest = np.where(rng.random(n) < args.past, rng.integers(0, 2, n), -1)
    shape = [(steps, n, *a.shape[1:]) for a in (buf.nodes, buf.edges, buf.tiles, buf.players, buf.glob)]
    store = [torch.empty(s, dtype=torch.float16) for s in shape]
    masks = torch.empty((steps, n, duel.ACTIONS), dtype=torch.bool)
    finished = started = 0
    with torch.no_grad():      # spread the games over every stage before learning from them
        for _ in range(args.warm):
            duel.advance(games, threads=args.threads)
            f = to_device(buf.encode(games, threads=args.threads), device)
            m = torch.as_tensor(duel.legal(games, args.threads), device=device).bool()
            a = torch.multinomial(masked(net(*f)[0], m).softmax(-1), 1)[:, 0]
            duel.step(games, a.cpu().numpy(), threads=args.threads)
            rows = np.flatnonzero((games["winner"] >= 0) | (games["turn"] > 400))
            if len(rows):
                games[rows] = duel.new_games(np.arange(serial, serial + len(rows)))
                serial += len(rows)
    clock = time.time()
    log = (args.out / "log.jsonl").open("a")
    while update < args.updates:
        acts, logps, values = (torch.zeros((steps + (k == 2), n), device=device) for k in range(3))
        acts = acts.long()
        sign, learn = np.empty((steps + 1, n), np.float32), np.empty((steps, n), bool)
        done, outcome = np.zeros((steps, n), bool), np.zeros((steps, n), np.float32)
        net.eval()
        duel.advance(games, threads=args.threads)
        for t in range(steps + 1):
            x = buf.encode(games, threads=args.threads)
            seat = games["cur"].copy()
            sign[t] = 1 - 2 * seat
            with torch.no_grad():
                f = to_device(x, device)
                logits, win, _ = net(*f)
                if critic is not None:
                    win = critic(*f)[1]
                values[t] = torch.tanh(win.float() / 2)      # 2p - 1 for the seat to move
                if t == steps:
                    break
                mask = duel.legal(games, args.threads)
                m = torch.as_tensor(mask, device=device).bool()
                logp = masked(logits, m).log_softmax(-1)
                old = np.flatnonzero(guest == seat)
                if len(old):
                    k = torch.as_tensor(old, device=device)
                    logp[k] = masked(past(*(a[k] for a in f))[0], m[k]).log_softmax(-1)
                a = torch.multinomial(logp.exp(), 1)[:, 0]
                acts[t], logps[t] = a, logp.gather(1, a[:, None])[:, 0]
            for s, a_ in zip(store, x):
                s[t] = torch.as_tensor(a_)
            masks[t], learn[t] = torch.as_tensor(mask).bool(), guest != seat
            if args.sure_share < 1:      # moves the network is already sure of carry almost no signal for the policy
                sure = (logp.amax(1) > SURE).cpu().numpy()
                learn[t] &= ~sure | (rng.random(n) < args.sure_share)
            duel.step(games, a.cpu().numpy(), threads=args.threads)
            duel.advance(games, threads=args.threads)
            over = (games["winner"] >= 0) | (games["turn"] > 400)
            if over.any():
                rows = np.flatnonzero(over)
                done[t, rows] = True
                w = games["winner"][rows]
                outcome[t, rows] = np.where(w < 0, 0, 1 - 2 * w)
                games[rows] = duel.new_games(np.arange(serial, serial + len(rows)))
                serial += len(rows)
                guest[rows] = np.where(rng.random(len(rows)) < args.past, rng.integers(0, 2, len(rows)), -1)
                finished += len(rows)
        # Advantages from seat 0's side, then turned to each mover's.
        sg, dn, oc = (torch.as_tensor(v, device=device).float() for v in (sign, done, outcome))
        v0 = values * sg
        if args.credit == "own":
            mover = (sg < 0).long()
            gains, valid = own_view_gains(v0, oc, dn, mover, args.lam)
            value_gains, _ = own_view_gains(v0, oc, dn, mover, args.value_lam)
            # Dropping only the moves without a later one would hide long turns of the other player, which are bad
            # news, and make the win estimate too hopeful. So the last moves are dropped whatever happened in them.
            learn &= valid.cpu().numpy()
            learn[steps - args.tail:] = False
        else:
            gains, value_gains = (lambda_gains(v0, oc, dn, k) for k in (args.lam, args.value_lam))
        returns = ((value_gains + v0[:-1]) * sg[:-1]).clamp(-1, 1)
        adv = gains * sg[:-1]
        rows = np.flatnonzero(learn.ravel())
        a_mean, a_std = adv.view(-1)[rows].mean(), adv.view(-1)[rows].std()
        flat = [s.view(steps * n, *s.shape[2:]) for s in store]
        fa, fl, fv, fr = (v[:steps].reshape(-1) for v in (acts, logps, values, returns))
        fadv = ((adv - a_mean) / (a_std + 1e-6)).view(-1)
        net.train()
        for group in opt.param_groups:
            group["lr"] = args.lr * max(.1, 1 - update / (args.decay or args.updates))
        if critic_opt is not None:
            for group in critic_opt.param_groups:
                group["lr"] = opt.param_groups[0]["lr"]
        sums, count, stop = torch.zeros(5, device=device), 0, False
        for _ in range(args.epochs):
            order = rng.permutation(rows)
            size = args.batch * args.accum
            for i in range(0, len(order) - size + 1, size):
                opt.zero_grad(set_to_none=True)
                if critic_opt is not None:
                    critic_opt.zero_grad(set_to_none=True)
                step_kl = 0
                for k in range(i, i + size, args.batch):
                    b = torch.as_tensor(order[k:k + args.batch])
                    g = b.to(device)
                    f = tuple(s[b].to(device).float() for s in flat)
                    f, (m, a) = turn(f, masks.view(-1, duel.ACTIONS)[b].to(device), action=fa[g])
                    logits, win, _ = net(*f)
                    if critic is not None:
                        with torch.set_grad_enabled(critic_opt is not None):
                            win = critic(*f)[1]
                    logp = masked(logits, m).log_softmax(-1)
                    new = logp.gather(1, a[:, None])[:, 0]
                    ratio = (new - fl[g]).exp()
                    policy = -torch.min(ratio * fadv[g], ratio.clamp(1 - args.clip, 1 + args.clip) * fadv[g]).mean()
                    entropy = -(logp.exp() * logp.clamp_min(-50)).sum(-1).mean()
                    value = F.binary_cross_entropy_with_logits(win.float(), (fr[g] + 1) / 2)
                    ((args.policy_weight * (policy - args.entropy * entropy) + args.value_weight * value) / args.accum).backward()
                    with torch.no_grad():
                        kl = (fl[g] - new + ratio - 1).mean()
                        step_kl += kl / args.accum
                        sums += torch.stack((policy, value, entropy, kl, ((ratio - 1).abs() > args.clip).float().mean()))
                        count += 1
                if step_kl > args.kl:      # this step's data is already too far from the network that played it
                    stop = True
                    break
                norm = torch.nn.utils.clip_grad_norm_(net.parameters(), .5)
                if torch.isfinite(norm):
                    opt.step()
                if critic_opt is not None and torch.isfinite(torch.nn.utils.clip_grad_norm_(critic.parameters(), .5)):
                    critic_opt.step()
                with torch.no_grad():
                    for p, q in zip(ema.parameters(), net.parameters()):
                        p.lerp_(q, 1 - args.ema)
            if stop:
                break
        update += 1
        started += len(rows)
        if update % 10 == 0:
            m = (sums / count).tolist()
            var = 1 - ((fr - fv)[rows].var() / fr[rows].var()).item()
            row = dict(update=update, games=finished, samples=started, policy=m[0], value=m[1], entropy=m[2], kl=m[3],
                       clipped=m[4], explained=var, early_stop=stop, rate=started / (time.time() - clock))
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(" ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()), flush=True)
        if update % args.save_every == 0 or update == args.updates:
            label = f"{origin} + PPO self-play"
            duel_net.save(resume, net, provenance=label, update=update)
            duel_net.save(args.out / "ema.pt", ema, provenance=label, update=update)
            torch.save(opt.state_dict(), args.out / "optimizer.pt")
            if critic is not None:
                duel_net.save(args.out / "critic.pt", critic, provenance=label, update=update)
            if critic_opt is not None:
                torch.save(critic_opt.state_dict(), args.out / "critic-optimizer.pt")
            keep = args.out / f"past-{update:06d}.pt"
            duel_net.save(keep, ema, provenance=label, update=update)
            pool.append(keep)
            past, _ = duel_net.load(pool[rng.integers(len(pool))], device)
            score, half, drawn = head_to_head(ema.eval(), anchor, args.check_pairs, 7_000_000, device, args.threads)
            print(f"== update {update}: averaged network vs start {score:.3f} +- {half:.3f}, "
                  f"unfinished {drawn:.3f}", flush=True)
            log.write(json.dumps(dict(update=update, vs_start=score, half=half, unfinished=drawn)) + "\n")
            log.flush()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("imitate")
    p.add_argument("--data", type=Path, nargs="+", required=True, help="shard folders; the last shard is held out")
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
    p.add_argument("--device", default="cuda")
    q = sub.add_parser("selfplay")
    q.add_argument("--start", type=Path, required=True)
    q.add_argument("--out", type=Path, required=True)
    q.add_argument("--updates", type=int, default=2000)
    q.add_argument("--decay", type=int, help="updates over which the learning rate falls (default: --updates)")
    q.add_argument("--envs", type=int, default=1024)
    q.add_argument("--steps", type=int, default=48)
    q.add_argument("--tail", type=int, default=16, help="last moves of every rollout that only judge earlier ones (--credit own)")
    q.add_argument("--batch", type=int, default=1536)
    q.add_argument("--epochs", type=int, default=2)
    q.add_argument("--lr", type=float, default=2e-4)
    q.add_argument("--clip", type=float, default=.15)
    q.add_argument("--kl", type=float, default=.02, help="stop an update once its samples drift this far")
    # At .97 a gradient needs about 1.26M samples before signal matches noise. At .8 it needs 233k and points
    # almost the same way (cosine .92), measured on the first imitation network.
    q.add_argument("--lam", type=float, default=.8)
    q.add_argument("--value-lam", type=float, default=.95)
    q.add_argument("--credit", choices=("own", "every"), default="own",
                   help="judge a move by the same player's later win estimates, or by every later one (all runs before P6.15)")
    q.add_argument("--accum", type=int, default=8, help="batches per optimizer step")
    # PPO improves the network as it samples, which can leave its top move no better. Sharpening alone did not fix that.
    q.add_argument("--sharpen", type=float, default=2.0, help="scale the starting network's move logits")
    q.add_argument("--warm", type=int, default=300, help="moves played in every game before learning starts")
    q.add_argument("--entropy", type=float, default=.004)
    q.add_argument("--value-weight", type=float, default=1.0)
    q.add_argument("--critic", choices=("shared", "separate", "frozen"), default="shared",
                   help="judge positions with the same network, a second one, or the unchanged start")
    q.add_argument("--policy-weight", type=float, default=1.0, help="0 trains only the win estimate")
    q.add_argument("--ema", type=float, default=.99)
    q.add_argument("--past", type=float, default=.2)
    q.add_argument("--sure-share", type=float, default=1.0, help="share to learn from of moves played with over 98.5%% certainty")
    q.add_argument("--save-every", type=int, default=50)
    q.add_argument("--check-pairs", type=int, default=400)
    q.add_argument("--threads", type=int, default=4)
    q.add_argument("--seed", type=int, default=0)
    q.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    dict(imitate=imitate, selfplay=selfplay)[args.mode](args)


if __name__ == "__main__":
    main()
