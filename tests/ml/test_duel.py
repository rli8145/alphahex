"""The fast engine's wrapper, board symmetries and network. Skipped without a C++ compiler."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from catan_ml import duel  # noqa: E402

try:
    duel.library()
except (RuntimeError, OSError) as exc:
    pytest.skip(f"native engine unavailable: {exc}", allow_module_level=True)

from catan_ml import duel_net, duel_train  # noqa: E402


def played(n, moves, seed=0):
    rng, games = np.random.default_rng(seed), duel.new_games(range(seed, seed + n))
    for _ in range(moves):
        mask = duel.legal(games)
        duel.step(games, [rng.choice(np.flatnonzero(m)) if m.any() else -1 for m in mask])
    return games


def test_random_games_finish_with_conserved_cards():
    assert duel.random_play(7, 200) > 0      # negative means a bad hand, bank or empty move list
    games = played(32, 400)
    cards = games["deck"] + (games["held"] + games["fresh"] + games["played"]).sum(1)
    assert (cards == [14, 5, 2, 2, 2]).all()
    assert (games["settle_left"] + games["city_left"] + (games["owner"] == [[[0]], [[1]]]).sum(-1).T == 9).all()


def test_opponent_cards_never_reach_the_features():
    games = played(64, 300, 3)
    games = games[(games["held"] + games["fresh"]).sum((1, 2)) > 0]
    swapped, seats = games.copy(), games["cur"]
    for g, s in zip(swapped, seats):
        o = 1 - s
        for kind in range(5):          # trade the opponent's cards for others from the deck, keeping counts
            for other in range(5):
                if g["held"][o][kind] and g["deck"][other] and other != kind:
                    g["held"][o][kind] -= 1; g["deck"][kind] += 1
                    g["held"][o][other] += 1; g["deck"][other] -= 1
                    break
    assert (swapped["held"] != games["held"]).any()
    for a, b in zip(duel.Buffers(len(games)).encode(games), duel.Buffers(len(games)).encode(swapped)):
        np.testing.assert_array_equal(a, b)


def test_symmetries_commute_with_the_engine():
    """Turning the board, then encoding, equals encoding, then turning the features and moves."""
    nodes, edges, tiles = duel.symmetries()
    games = played(8, 250, 5)
    turned = games.copy()
    k = 7
    for name, image in (("port", nodes), ("owner", nodes), ("level", nodes), ("road", edges), ("tres", tiles), ("tnum", tiles)):
        turned[name][:, image[k]] = games[name]
    turned["robber"] = tiles[k][games["robber"]]
    turned["setup_node"] = nodes[k][games["setup_node"]]
    a, b = duel.Buffers(8).encode(games), duel.Buffers(8).encode(turned)
    for x, y, image in zip(a, b, (nodes, edges, tiles)):
        np.testing.assert_allclose(y[:, image[k]], x)
    np.testing.assert_allclose(a[3], b[3]), np.testing.assert_allclose(a[4], b[4])
    turn = duel_train.Symmetry("cpu")
    np.testing.assert_array_equal(duel.legal(turned)[:, turn.image[k].numpy()], duel.legal(games))


def test_network_is_equivariant_and_checkpoints_round_trip(tmp_path):
    net = duel_net.DuelNet(16, 2)
    for p in net.parameters():
        torch.nn.init.normal_(p, std=.05)
    x = tuple(torch.as_tensor(a) for a in duel.Buffers(4).encode(played(4, 200)))
    turn = duel_train.Symmetry("cpu")
    logits, win, _ = net.eval()(*x)
    y, (moved,) = turn(x, logits)
    logits2, win2, _ = net(*y)
    assert torch.allclose(win, win2, atol=1e-4) and torch.allclose(moved, logits2, atol=1e-4)
    duel_net.save(tmp_path / "a.pt", net, provenance="test")
    again, data = duel_net.load(tmp_path / "a.pt")
    assert data["provenance"] == "test" and torch.equal(again(*x)[0], logits)


def test_port_layouts_and_dice_odds():
    games = duel.new_games(range(500))
    assert len({tuple(np.flatnonzero(p)) for p in games["port"]}) == 10
    duel.printed_ports(games)
    assert len({tuple(np.flatnonzero(p)) for p in games["port"]}) == 1
    assert duel.odds(games[:1], 0)[5] == pytest.approx(1 / 6)
