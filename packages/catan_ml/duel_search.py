"""Choose a move by playing the network's best candidates forward (P6.5).

Every candidate gets the same futures: the same hidden cards and the same
random stream. The network plays both seats for a few turns, then its win
estimate scores the position. Candidates are dropped in rounds, so the
budget goes to the close ones. The opponent's unseen development cards are
dealt afresh from the public pool in every future.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch

from . import duel

SEARCH_VERSION = 1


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


def deal_hidden(games, me, rng) -> None:
    """Redraw the other seat's unseen cards and the deck from the public pool, in place."""
    them = 1 - me
    pool = games["deck"].astype(int) + games["held"][:, them] + games["fresh"][:, them]
    count = (games["held"][:, them] + games["fresh"][:, them]).sum(1)
    room = 14 - duel.info(games)[:, 4 + them]      # it would have won already with more hidden points
    for i, (cards, k, most) in enumerate(zip(pool, count, room)):
        if k:
            deck = np.repeat(np.arange(5), cards)
            for _ in range(20):
                hand = np.bincount(rng.choice(deck, k, replace=False), minlength=5)
                if hand[1] <= most:
                    break
            games["held"][i, them], games["fresh"][i, them] = hand, 0
            games["deck"][i] = cards - hand


class Searcher:
    def __init__(self, net, config=SearchConfig(), device="cuda", threads=4, chunk=1024):
        self.net, self.config, self.device, self.threads = net, config, device, threads
        self.buf, self.chunk, self.evaluations = duel.Buffers(chunk), chunk, 0

    @torch.no_grad()
    def evaluate(self, games):
        """Masked log-probabilities and the win chance of the seat to move."""
        logps, wins = [], []
        for i in range(0, len(games), self.chunk):
            part = games[i:i + self.chunk]
            x = [torch.as_tensor(a, device=self.device) for a in self.buf.encode(part, threads=self.threads)]
            mask = torch.as_tensor(duel.legal(part, self.threads), device=self.device).bool()
            logits, win, _ = self.net(*x)
            logps.append(logits.float().masked_fill(~mask, -1e9).log_softmax(-1))
            wins.append(torch.sigmoid(win.float()))
        self.evaluations += len(games)
        return torch.cat(logps), torch.cat(wins).cpu().numpy()

    def playout(self, games, me, turns):
        """Win chance of seat `me` after both seats follow the network for `turns` turns."""
        limit = games["turn"] + turns
        value, live = np.empty(len(games)), np.ones(len(games), bool)
        while live.any():
            rows = np.flatnonzero(live)
            sub = games[rows]
            duel.advance(sub, cap=30000, threads=self.threads)
            over = sub["winner"] >= 0
            value[rows[over]] = sub["winner"][over] == me
            live[rows[over]] = False
            games[rows] = sub
            rows, sub = rows[~over], sub[~over]
            if not len(rows):
                break
            logp, win = self.evaluate(sub)
            done = sub["turn"] >= limit[rows]
            value[rows[done]] = np.where(sub["cur"][done] == me, win[done], 1 - win[done])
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
        c, start = self.config, time.perf_counter()
        logp, win = self.evaluate(game)
        p = logp[0].exp().cpu().numpy()
        order = np.argsort(-p)[:c.candidates]
        moves = [int(a) for a in order if p[a] >= c.keep] or [int(order[0])]
        me = int(game["cur"][0])
        if len(moves) == 1 or p[moves[0]] >= c.sure:
            return moves[0], float(win[0]), dict(how="network", p=float(p[moves[0]]))
        total, count, futures = {a: [] for a in moves}, 0, c.futures
        top = moves[0]
        for _ in range(c.rounds):
            worlds = np.repeat(game, futures)
            deal_hidden(worlds, me, rng)
            worlds["rng"] = rng.integers(0, 2**63, futures, dtype=np.uint64)
            batch = np.tile(worlds, len(moves))
            duel.step(batch, np.repeat(moves, futures), threads=self.threads)
            value = self.playout(batch, me, c.turns).reshape(len(moves), futures)
            for a, v in zip(moves, value):
                total[a].append(v)
            count += futures
            mean = {a: float(np.concatenate(total[a]).mean()) + c.prior * (a == top) for a in moves}
            moves.sort(key=mean.get, reverse=True)
            spent = time.perf_counter() - start
            if len(moves) == 1 or spent * 3 > c.seconds:
                break
            gap = np.concatenate(total[moves[0]]) - np.concatenate(total[moves[1]])
            if gap.mean() > 3 * gap.std() / np.sqrt(count) + c.prior:
                break
            moves = moves[:max(2, (len(moves) + 1) // 2)]
            futures *= 2
        best = moves[0]
        return best, mean[best] - c.prior * (best == top), dict(
            how="search", changed=best != top, futures=count, seconds=round(time.perf_counter() - start, 3))
