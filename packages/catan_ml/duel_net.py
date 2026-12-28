"""Policy and value network over the board graph for the fast 1v1 engine (P6.3).

Tokens are the 54 nodes, 72 edges, 19 tiles, both seats and one position
token. Each round passes messages along the board, then a position summary
goes back to every token. Moves are scored where they happen: settlements and
cities on nodes, roads on edges, the robber on tiles, the rest from the
summary. The value is the chance that the observing seat wins.
"""

from __future__ import annotations

import torch
from torch import nn

from . import duel

NET_VERSION = 1


def _pool(x):
    return torch.cat((x.mean(1), x.amax(1)), -1)


class Block(nn.Module):
    def __init__(self, h, tiles, edges):
        super().__init__()
        n_e, n_t, n_n = torch.zeros(54, 72), torch.zeros(54, 19), torch.zeros(54, 54)
        for e, (a, b) in enumerate(edges):
            n_e[a, e] = n_e[b, e] = 1
            n_n[a, b] = n_n[b, a] = 1
        for t, nodes in enumerate(tiles):
            n_t[nodes, t] = 1
        self.register_buffer("n_e", n_e / n_e.sum(1, keepdim=True), persistent=False)
        self.register_buffer("n_t", n_t / 3, persistent=False)
        self.register_buffer("n_n", n_n / n_n.sum(1, keepdim=True), persistent=False)
        self.register_buffer("e_n", (n_e.T / 2), persistent=False)
        self.register_buffer("t_n", (n_t.T / 6), persistent=False)
        self.ln, self.le, self.lt, self.lg = (nn.LayerNorm(h) for _ in range(4))
        self.fn, self.fe, self.ft = nn.Linear(5 * h, 2 * h), nn.Linear(3 * h, 2 * h), nn.Linear(3 * h, 2 * h)
        self.on, self.oe, self.ot = nn.Linear(2 * h, h), nn.Linear(2 * h, h), nn.Linear(2 * h, h)
        self.fg, self.og = nn.Linear(7 * h, 2 * h), nn.Linear(2 * h, h)
        for out in (self.on, self.oe, self.ot, self.og):
            nn.init.zeros_(out.weight)
            nn.init.zeros_(out.bias)

    def forward(self, n, e, t, g):
        a, b, c, d = self.ln(n), self.le(e), self.lt(t), self.lg(g)
        d1 = d.unsqueeze(1)
        act = nn.functional.silu
        n = n + self.on(act(self.fn(torch.cat((a, self.n_n @ a, self.n_e @ b, self.n_t @ c, d1.expand(-1, 54, -1)), -1))))
        e = e + self.oe(act(self.fe(torch.cat((b, self.e_n @ a, d1.expand(-1, 72, -1)), -1))))
        t = t + self.ot(act(self.ft(torch.cat((c, self.t_n @ a, d1.expand(-1, 19, -1)), -1))))
        g = g + self.og(act(self.fg(torch.cat((d, _pool(a), _pool(b), _pool(c)), -1))))
        return n, e, t, g


class DuelNet(nn.Module):
    def __init__(self, hidden=96, blocks=5):
        super().__init__()
        fn, fe, ft, fp, fg, _ = duel.widths()
        tiles, edges, _ = duel.topology()
        h = hidden
        self.config = dict(hidden=hidden, blocks=blocks)
        self.n_in, self.e_in, self.t_in = nn.Linear(fn, h), nn.Linear(fe, h), nn.Linear(ft, h)
        self.g_in = nn.Sequential(nn.Linear(2 * fp + fg, 3 * h), nn.SiLU(), nn.Linear(3 * h, h))
        self.blocks = nn.ModuleList(Block(h, tiles, edges) for _ in range(blocks))
        self.n_out, self.e_out, self.t_out = nn.Linear(2 * h, 2), nn.Linear(2 * h, 1), nn.Linear(2 * h, 1)
        self.norm = nn.LayerNorm(7 * h)
        wide = 7 * h + 2 * fp + fg
        self.plain = nn.Sequential(nn.Linear(wide, 3 * h), nn.SiLU(), nn.Linear(3 * h, 50))
        self.value = nn.Sequential(nn.Linear(wide, 3 * h), nn.SiLU(), nn.Linear(3 * h, 1))
        self.margin = nn.Sequential(nn.Linear(wide, h), nn.SiLU(), nn.Linear(h, 1))

    def forward(self, nodes, edges, tiles, players, glob):
        """Move logits (unmasked), the win logit and the expected final VP margin / 15."""
        raw = torch.cat((players.flatten(1), glob), -1)
        n, e, t, g = self.n_in(nodes), self.e_in(edges), self.t_in(tiles), self.g_in(raw)
        for block in self.blocks:
            n, e, t, g = block(n, e, t, g)
        top = torch.cat((self.norm(torch.cat((g, _pool(n), _pool(e), _pool(t)), -1)), raw), -1)
        g1 = g.unsqueeze(1)
        spots = self.n_out(torch.cat((n, g1.expand(-1, 54, -1)), -1))
        logits = torch.cat((spots[..., 0], spots[..., 1], self.e_out(torch.cat((e, g1.expand(-1, 72, -1)), -1))[..., 0],
                            self.t_out(torch.cat((t, g1.expand(-1, 19, -1)), -1))[..., 0], self.plain(top)), -1)
        return logits, self.value(top)[:, 0], self.margin(top)[:, 0]


@torch.no_grad()
def sharpen(net, k):
    """Multiply every move logit by `k`. The top move and the value stay the same."""
    for layer in (net.n_out, net.e_out, net.t_out, net.plain[-1]):
        layer.weight.mul_(k)
        layer.bias.mul_(k)


def save(path, net, **extra):
    torch.save(dict(net_version=NET_VERSION, engine_version=duel.DUEL_VERSION, widths=duel.widths(),
                    config=net.config, state=net.state_dict(), **extra), path)


def load(path, device="cpu"):
    data = torch.load(path, map_location=device, weights_only=True)
    if (data["net_version"], data["engine_version"], tuple(data["widths"])) != (
            NET_VERSION, duel.DUEL_VERSION, duel.widths()):
        raise ValueError("checkpoint was written for another network or engine version")
    net = DuelNet(**data["config"]).to(device)
    net.load_state_dict(data["state"])
    return net.eval(), data
