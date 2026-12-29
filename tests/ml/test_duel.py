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


def test_follow_plays_like_step_and_lists_every_outcome():
    rng = np.random.default_rng(4)
    a = duel.new_games(range(64))
    b, kinds = a.copy(), set()
    for _ in range(250):
        mask = duel.legal(a)
        actions = np.array([rng.choice(np.flatnonzero(m)) if m.any() else -1 for m in mask], np.int32)
        before = a.copy()
        duel.step(b, actions)
        duel.advance(b)
        positions, owner, weight = duel.follow(a, actions)
        assert all((a[n] == b[n]).all() for n in duel.GAME.names)
        total = np.bincount(owner, weight, 64)
        np.testing.assert_allclose(total, 0, atol=1e-9)       # one outcome happened, and the odds sum to one
        for i in np.flatnonzero(np.bincount(owner, minlength=64)):
            kinds.add("roll" if actions[i] == duel.ROLL else "card" if actions[i] == duel.BUY else
                      "theft" if duel.ROBBER <= actions[i] < duel.ROLL else "forced")
            if actions[i] == duel.ROLL:
                odds = duel.odds(before[i:i + 1], before["cur"][i])
                first = np.flatnonzero(owner == i)[:(odds > 0).sum()]
                np.testing.assert_array_equal(positions["last_roll"][first], np.flatnonzero(odds) + 2)
                happened = weight[first] + odds[odds > 0]
                np.testing.assert_allclose(np.sort(happened), [0] * (len(first) - 1) + [1], atol=1e-9)
    assert kinds == {"roll", "card", "theft", "forced"}


def test_luck_averages_to_zero_for_any_estimate():
    """Replay one position many times: hands after a roll vary, luck-adjusted hands do not."""
    games = played(200, 150, 9)
    games = games[(games["phase"] == 2) & (duel.legal(games).sum(1) > 1)][:1]
    many = np.repeat(games, 4000)
    many["rng"] = np.arange(4000) * 7919 + 1
    positions, owner, weight = duel.follow(many, np.full(4000, duel.ROLL))
    first = np.concatenate([[True], owner[1:] != owner[:-1]])
    assert len(positions) and first.sum() == 4000
    estimate = positions["res"].sum((1, 2)).astype(float)
    luck = np.bincount(owner, weight * estimate, 4000)
    assert luck.std() > .3 and abs(luck.mean()) < 4 * luck.std() / 4000 ** .5


def test_lambda_gains_stop_at_the_end_of_a_game():
    values = torch.tensor([[.1], [.3], [-.2], [.5]])
    outcome, done = torch.tensor([[0.], [1.], [0.]]), torch.tensor([[0.], [1.], [0.]])
    gains = duel_train.lambda_gains(values, outcome, done, .5)[:, 0]
    np.testing.assert_allclose(gains, [.2 + .5 * .7, .7, .7], atol=1e-6)
    full = duel_train.lambda_gains(values, outcome, done, 1.)[:, 0]
    np.testing.assert_allclose(full + values[:3, 0], [1, 1, .5], atol=1e-6)
    grid = duel_train.lambda_gains(values, outcome, done, torch.tensor([[1.], [.5], [.5]]))[:, 0]      # no turn passed at first
    np.testing.assert_allclose(grid, [.2 + .7, .7, .7], atol=1e-6)


def test_sharpening_keeps_the_top_move_and_the_value():
    torch.manual_seed(0)
    net, games = duel_net.DuelNet(16, 1).eval(), played(16, 200, 2)
    x = [torch.as_tensor(a) for a in duel.Buffers(16).encode(games)]
    with torch.no_grad():
        logits, win, _ = net(*x)
        duel_net.sharpen(net, 2)
        sharp, same, _ = net(*x)
    torch.testing.assert_close(sharp, 2 * logits)
    torch.testing.assert_close(same, win)


def test_interrupted_imitation_ends_like_an_uninterrupted_one(tmp_path, monkeypatch):
    for k in range(4):
        games = played(40, 100, 100 * k)
        games = games[(games["winner"] < 0) & duel.legal(games).any(1)][:32]
        mask = duel.legal(games).astype(np.float32)
        (tmp_path / "data").mkdir(exist_ok=True)
        np.savez(tmp_path / "data" / f"{k}.npz", version=duel_train.SHARD_VERSION, engine=duel.DUEL_VERSION, teacher="test",
                 state=games.view(np.uint8).reshape(len(games), -1), policy=mask / mask.sum(1, keepdims=True),
                 value=np.full(len(games), .5, np.float32), winner=np.zeros(len(games), np.int8))

    def run(name, *more):
        torch.manual_seed(0)
        duel_train.main(["imitate", "--data", str(tmp_path / "data"), "--out", str(tmp_path / name), "--hidden", "16", "--blocks", "1",
                         "--batch", "8", "--epochs", "2", "--threads", "1", "--device", "cpu", *more])
        return duel_net.load(tmp_path / name)[0].state_dict()

    whole, save, calls = run("whole.pt"), duel_net.save, []

    def crash(*a, **k):
        calls.append(1)
        if len(calls) == 5:      # the second shard of the second epoch
            raise KeyboardInterrupt
        save(*a, **k)

    monkeypatch.setattr(duel_net, "save", crash)
    with pytest.raises(KeyboardInterrupt):
        run("parts.pt")
    parts = run("parts.pt")
    assert len(calls) == 5 + 2      # only the last two of six shards were left
    for name, x in whole.items():
        torch.testing.assert_close(parts[name], x)
    with pytest.raises(ValueError, match="other data or settings"):
        run("parts.pt", "--lr", "0.5")


def test_self_play_resumes_and_can_skip_moves_it_is_sure_of(tmp_path):
    import json

    torch.manual_seed(0)
    net = duel_net.DuelNet(16, 1)
    duel_net.sharpen(net, 200)      # nearly every move is certain
    duel_net.save(tmp_path / "start.pt", net, provenance="random weights")

    def run(out, updates, share):
        duel_train.main(["selfplay", "--start", str(tmp_path / "start.pt"), "--out", str(tmp_path / out), "--updates", str(updates), "--envs", "16",
                         "--steps", "16", "--batch", "16", "--accum", "2", "--warm", "5", "--epochs", "1", "--sharpen", "1", "--past", "0",
                         "--save-every", "10", "--check-pairs", "2", "--threads", "1", "--device", "cpu", "--sure-share", str(share), "--per-turn"])
        return [json.loads(x) for x in (tmp_path / out / "log.jsonl").read_text().splitlines()]

    rows = [r for r in run("all", 10, 1) if "samples" in r]
    assert rows[-1]["samples"] == 10 * 16 * 16
    assert [r for r in run("some", 10, .25) if "samples" in r][-1]["samples"] < .7 * 10 * 16 * 16
    assert [r["update"] for r in run("all", 20, 1) if "samples" in r] == [10, 20]
    assert duel_net.load(tmp_path / "all" / "ema.pt")[1]["provenance"] == "random weights + PPO self-play"
