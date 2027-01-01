"""Credit by each player's own later estimates (P6.15)."""

import pytest

torch = pytest.importorskip("torch")

from catan_ml.duel_train import lambda_gains, own_view_gains  # noqa: E402


def slow(values, outcome, done, seat, lam):
    """The definition, one game and one decision at a time."""
    steps, n = outcome.shape
    out, valid = torch.zeros(steps, n), torch.zeros(steps, n, dtype=torch.bool)
    for g in range(n):
        for t in range(steps):
            total, weight, here = 0.0, 1.0, values[t, g]
            for u in range(t, steps):
                if done[u, g]:
                    total, valid[t, g] = total + weight * (outcome[u, g] - here), True
                    break
                if seat[u + 1, g] == seat[t, g]:
                    total, valid[t, g] = total + weight * (values[u + 1, g] - here), True
                    weight, here = weight * lam, values[u + 1, g]
            out[t, g] = total
    return out, valid


def test_matches_the_definition():
    torch.manual_seed(0)
    steps, n = 40, 60
    values, outcome = torch.rand(steps + 1, n) * 2 - 1, torch.rand(steps, n).round() * 2 - 1
    done, seat = (torch.rand(steps, n) < 0.06).float(), (torch.rand(steps + 1, n) < 0.5).long()
    outcome = outcome * done
    for lam in (0.0, 0.8, 1.0):
        fast, ok = own_view_gains(values, outcome, done, seat, lam)
        want, known = slow(values, outcome, done, seat, lam)
        assert torch.equal(ok, known)
        assert torch.allclose(fast, want, atol=1e-5)
    assert not ok.all()      # a seat's last decision before the cut has nothing to be judged by


def test_one_player_alone_is_the_ordinary_rule():
    torch.manual_seed(1)
    values, done = torch.rand(21, 5), (torch.rand(20, 5) < 0.1).float()
    outcome = done * (torch.rand(20, 5).round() * 2 - 1)
    got, valid = own_view_gains(values, outcome, done, torch.zeros(21, 5, dtype=torch.long), 0.9)
    assert valid.all()
    assert torch.allclose(got, lambda_gains(values, outcome, done, 0.9), atol=1e-6)


def test_a_change_of_view_is_not_credited_to_the_move():
    # Seat 0 always sees .5 and seat 1, who knows less, always sees 0. Nobody's move changed anything.
    seat = torch.tensor([0, 1, 0, 1, 0])[:, None]
    values = torch.where(seat == 0, 0.5, 0.0)
    nothing = torch.zeros(4, 1)
    assert lambda_gains(values, nothing, nothing, 0.5).abs().max() > 0.1
    gains, _ = own_view_gains(values, nothing, nothing, seat, 0.5)
    assert gains.abs().max() == 0
