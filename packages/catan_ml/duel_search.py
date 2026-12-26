"""Choose a move by playing the network's best candidates forward (P6.5).

Every candidate gets the same futures: the same hidden cards and the same
random stream. The network plays both seats for a few turns, then its win
estimate scores the position. Candidates are dropped in rounds, so the
budget goes to the close ones. The opponent's unseen development cards are
dealt afresh from the public pool in every future.
"""

from __future__ import annotations

import argparse
import time
from collections import Counter
from dataclasses import dataclass, fields, replace

import numpy as np
import torch

from . import duel

SEARCH_VERSION = 2


@dataclass(frozen=True)
class SearchConfig:
    candidates: int = 6
    keep: float = .01          # ignore moves the network plays less often than this
    futures: int = 32          # per candidate in the first round, doubled each round
    rounds: int = 3
    turns: int = 6             # turns played before the win estimate is read
    prior: float = .02         # win-chance bonus for the network's own top move
    sure: float = .985         # play the network's move at once above this probability
    seconds: float = 12.0
    # Moves differ about 3.6 times as much in turns 1-20 as after turn 50, so early ones can get longer playouts.
    early: int = 0             # turns that count as early, 0 for none
    early_futures: int = 48
    early_turns: int = 16


def deal_hidden(games, me, rng) -> None:
    """Redraw the unseen cards of the seat facing `me` (one per game) and the deck from the public pool, in place."""
    rows = np.arange(len(games))
    opponent = np.broadcast_to(1 - np.asarray(me), len(games))
    unseen = games["held"][rows, opponent].astype(int) + games["fresh"][rows, opponent]
    pool, count = games["deck"] + unseen, unseen.sum(1)
    room = 14 - duel.info(games)[rows, 4 + opponent]      # it would have won already with more hidden points
    for i, (them, cards, k, most) in enumerate(zip(opponent, pool, count, room)):
        if k:
            deck = np.repeat(np.arange(5), cards)
            for _ in range(20):
                hand = np.bincount(rng.choice(deck, k, replace=False), minlength=5)
                if hand[1] <= most:
                    break
            games["held"][i, them], games["fresh"][i, them] = hand, 0
            games["deck"][i] = cards - hand


class Searcher:
    def __init__(self, net, config=SearchConfig(), device="cuda", threads=4, chunk=1024, judge=None, player=None):
        """`net` proposes the moves. `player` (default `net`) plays them out, and `judge` (default `player`) scores the ends."""
        self.net, self.config, self.device, self.threads = net, config, device, threads
        self.player, self.judge = player or net, judge or player or net
        self.buf, self.chunk, self.evaluations = duel.Buffers(chunk), chunk, 0

    @torch.no_grad()
    def evaluate(self, games, net=None):
        """Masked log-probabilities and the win chance of the seat to move."""
        net = net or self.net
        logps, wins = [], []
        for i in range(0, len(games), self.chunk):
            part = games[i:i + self.chunk]
            x = [torch.as_tensor(a, device=self.device) for a in self.buf.encode(part, threads=self.threads)]
            mask = torch.as_tensor(duel.legal(part, self.threads), device=self.device).bool()
            logits, win, _ = net(*x)
            logps.append(logits.float().masked_fill(~mask, -1e9).log_softmax(-1))
            wins.append(torch.sigmoid(win.float()))
        self.evaluations += len(games)
        return torch.cat(logps), torch.cat(wins).cpu().numpy()

    def playout(self, games, me, turns):
        """Win chance of seat `me` (one per game) after both seats follow the network for `turns` turns."""
        limit = games["turn"] + turns
        me = np.broadcast_to(me, len(games))
        value, live = np.empty(len(games)), np.ones(len(games), bool)
        while live.any():
            rows = np.flatnonzero(live)
            sub = games[rows]
            duel.advance(sub, cap=30000, threads=self.threads)
            over = sub["winner"] >= 0
            value[rows[over]] = sub["winner"][over] == me[rows[over]]
            live[rows[over]] = False
            games[rows] = sub
            rows, sub = rows[~over], sub[~over]
            if not len(rows):
                break
            done = sub["turn"] >= limit[rows]
            if self.judge is self.player:
                logp, win = self.evaluate(sub, self.player)
            else:      # each position needs one network: the judge at the end, the player before
                logp, win = [None] * len(sub), np.empty(len(sub))
                if done.any():
                    win[done] = self.evaluate(sub[done], self.judge)[1]
                if not done.all():
                    moves = self.evaluate(sub[~done], self.player)[0]
                    logp = moves.new_empty((len(sub), moves.shape[1]))
                    logp[torch.as_tensor(np.flatnonzero(~done), device=self.device)] = moves
            value[rows[done]] = np.where(sub["cur"][done] == me[rows[done]], win[done], 1 - win[done])
            live[rows[done]] = False
            go = np.flatnonzero(~done)
            if len(go):
                pick = logp[torch.as_tensor(go, device=self.device)].argmax(-1).cpu().numpy()
                moving = sub[go]
                duel.step(moving, pick, threads=self.threads)
                games[rows[go]] = moving
        return value

    def choose(self, game, rng) -> tuple[int, float, dict]:
        """(move, estimated win chance, details) for the seat to move in a one-game array."""
        return self.choose_many(game, rng)[0]

    def choose_many(self, games, rng) -> list[tuple[int, float, dict]]:
        """`choose` for independent games at once. The time limit covers the whole batch."""
        c = self.config
        if not c.early:
            return self._choose(games, rng, c)
        out, soon = [None] * len(games), games["turn"] < c.early
        for rows, config in ((soon, replace(c, futures=c.early_futures, turns=c.early_turns)), (~soon, c)):
            if rows.any():
                for i, pick in zip(np.flatnonzero(rows), self._choose(games[rows], rng, config)):
                    out[i] = pick
        return out

    def _choose(self, games, rng, c):
        start = time.perf_counter()
        logp, win = self.evaluate(games)
        p = logp.exp().cpu().numpy()
        out, moves, total, mean = [None] * len(games), {}, {}, {}
        for i, q in enumerate(p):
            order = np.argsort(-q)[:c.candidates]
            keep = [int(a) for a in order if q[a] >= c.keep] or [int(order[0])]
            if len(keep) == 1 or q[keep[0]] >= c.sure:
                out[i] = keep[0], float(win[i]), dict(how="network", p=float(q[keep[0]]))
            else:
                moves[i], total[i] = keep, {a: [] for a in keep}
        top, live, futures, count = {i: m[0] for i, m in moves.items()}, list(moves), c.futures, 0
        for r in range(c.rounds):
            if not live:
                break
            began, batch, tried, seats = time.perf_counter(), [], [], []
            for i in live:
                me = int(games["cur"][i])
                worlds = np.repeat(games[i:i + 1], futures)
                deal_hidden(worlds, me, rng)
                worlds["rng"] = rng.integers(0, 2**63, futures, dtype=np.uint64)
                batch.append(np.tile(worlds, len(moves[i])))
                tried.append(np.repeat(moves[i], futures))
                seats.append(np.full(len(tried[-1]), me))
            batch = np.concatenate(batch)
            duel.step(batch, np.concatenate(tried), threads=self.threads)
            value = self.playout(batch, np.concatenate(seats), c.turns)
            count, at, still = count + futures, 0, []
            for i in live:
                for a in moves[i]:
                    total[i][a].append(value[at:at + futures])
                    at += futures
                mean[i] = {a: float(np.concatenate(total[i][a]).mean()) + c.prior * (a == top[i]) for a in moves[i]}
                moves[i].sort(key=mean[i].get, reverse=True)
                first, second = moves[i][:2]
                gap = np.concatenate(total[i][first]) - np.concatenate(total[i][second])
                clear = mean[i][first] - mean[i][second] > 3 * gap.std() / np.sqrt(count)
                if clear or r + 1 == c.rounds:
                    out[i] = self.result(moves[i][0], top[i], mean[i], count, start)
                else:
                    still.append(i)
            now = time.perf_counter()
            # Half the candidates on twice the futures: the next round costs about as much as this one.
            if now - start + 1.5 * (now - began) > c.seconds:
                for i in still:
                    out[i] = self.result(moves[i][0], top[i], mean[i], count, start)
                break
            live, futures = still, 2 * futures
            for i in live:
                moves[i] = moves[i][:max(2, (len(moves[i]) + 1) // 2)]
        return out

    def result(self, best, top, mean, count, start):
        return best, mean[best] - self.config.prior * (best == top), dict(
            how="search", changed=best != top, futures=count, seconds=round(time.perf_counter() - start, 3),
            wins={a: round(mean[a] - self.config.prior * (a == top), 5) for a in mean})


def versus(searcher, net, pairs, seed, cap=400):
    """Seat-swapped games of the search against a network's top move. Returns pair scores and search counts."""
    rival = Searcher(net, searcher.config, searcher.device, searcher.threads, searcher.chunk)
    games, seat = np.repeat(duel.new_games(np.arange(seed, seed + pairs)), 2), np.tile([0, 1], pairs)
    rng, stats = np.random.default_rng(seed), dict(decisions=0, searched=0, changed=0)
    while True:
        duel.advance(games, cap=cap, threads=searcher.threads)
        live = (games["winner"] < 0) & (games["turn"] <= cap)
        if not live.any():
            break
        actions = np.full(len(games), -1, np.int32)
        ours, theirs = (np.flatnonzero(live & (games["cur"] == s)) for s in (seat, 1 - seat))
        if len(theirs):
            actions[theirs] = rival.evaluate(games[theirs])[0].argmax(-1).cpu().numpy()
        if len(ours):
            picks = searcher.choose_many(games[ours], rng)
            actions[ours] = [a for a, _, _ in picks]
            stats["decisions"] += len(picks)
            stats["searched"] += sum(d["how"] == "search" for _, _, d in picks)
            stats["changed"] += sum(d.get("changed", False) for _, _, d in picks)
        duel.step(games, actions, threads=searcher.threads)
    return np.where(games["winner"] < 0, .5, games["winner"] == seat).reshape(-1, 2).mean(1), stats


def main(argv=None):
    from . import duel_net

    parser = argparse.ArgumentParser(description="Search against the same or another network's top move.")
    parser.add_argument("--net", required=True)
    parser.add_argument("--against", help="network to face (default: the same one)")
    parser.add_argument("--pairs", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--block", type=int, default=10, help="pairs played side by side between reports")
    parser.add_argument("--device", default="cuda")
    for f in fields(SearchConfig):
        parser.add_argument("--" + f.name, type=type(f.default), default=f.default)
    args = parser.parse_args(argv)
    # The batch shares one clock, so set --seconds well above a single move's limit here.
    config = SearchConfig(**{f.name: getattr(args, f.name) for f in fields(SearchConfig)})
    net, _ = duel_net.load(args.net, args.device)
    rival = duel_net.load(args.against, args.device)[0] if args.against else net
    searcher, clock = Searcher(net, config, args.device), time.time()
    print(f"{config} vs {args.against or 'its own network'}", flush=True)
    scores, total = [], Counter()
    for first in range(0, args.pairs, args.block):      # report as it goes, so a stopped run still counts
        part, stats = versus(searcher, rival, min(args.block, args.pairs - first), args.seed + first)
        scores.extend(part)
        total.update(stats)
        half = 1.96 * np.std(scores, ddof=1) / np.sqrt(len(scores)) if len(scores) > 1 else float("nan")
        print(f"{np.mean(scores):.3f} +- {half:.3f} over {2 * len(scores)} games, {dict(total)}, "
              f"{searcher.evaluations:,} evaluations, {time.time() - clock:.0f}s", flush=True)


if __name__ == "__main__":
    main()
