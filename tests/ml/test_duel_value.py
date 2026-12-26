"""Win estimates from our own games. Skipped without a C++ compiler."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from catan_ml import duel  # noqa: E402

try:
    duel.library()
except (RuntimeError, OSError) as exc:
    pytest.skip(f"native engine unavailable: {exc}", allow_module_level=True)

from catan_ml import duel_net, duel_search, duel_value  # noqa: E402


def test_smoothing_blends_later_estimates_only():
    wins = np.array([.5, .6, .4])
    np.testing.assert_allclose(duel_value.smoothed(wins, 1., 1.), [1, 1, 1])
    np.testing.assert_allclose(duel_value.smoothed(wins, 1., 0.), [.6, .4, 1])
    np.testing.assert_allclose(duel_value.smoothed(wins, 1., .5), [.3 + .5 * (.2 + .5), .2 + .5, 1])


def test_recorded_games_follow_the_leader_and_train_an_estimate(tmp_path, capsys):
    torch.manual_seed(0)
    duel_net.save(tmp_path / "net.pt", duel_net.DuelNet(16, 1), provenance="test")
    run = ["play", "--net", str(tmp_path / "net.pt"), "--out", str(tmp_path / "games"), "--seed", "3", "--games", "256",
           "--shard", "3000", "--keep", "0.2", "--sure", "1", "--lam", "1", "--device", "cpu", "--threads", "1"]
    duel_value.main([*run, "--positions", "3000"])
    one = len(list((tmp_path / "games").glob("*.npz")))
    duel_value.main([*run, "--positions", "9000"])
    files = sorted((tmp_path / "games").glob("*"))
    assert len(files) > one and all(f.suffix == ".npz" for f in files)
    lead, won = [], []
    for f in files:
        games, target, winner, player = duel_value.load(f)
        assert player == "test" and (games["winner"] < 0).all() and ((target >= 0) & (target <= 1)).all()
        np.testing.assert_array_equal(target[winner >= 0], winner[winner >= 0] == 0)      # seat 0's view, undiscounted
        ids, points = np.load(f)["game"], duel.info(games)[:, 6:8].astype(int)
        for g in np.unique(ids[winner >= 0]):
            k = np.flatnonzero(ids == g)
            k = k[games["moves"][k].argmax()]
            if points[k].max() >= 13:
                lead.append(points[k].argmax())
                won.append(winner[k])
    assert len(won) > 20 and np.mean(np.array(lead) == won) > .85
    duel_value.main(["fit", "--data", str(tmp_path / "games"), "--start", str(tmp_path / "net.pt"), "--out", str(tmp_path / "judge.pt"),
                     "--epochs", "1", "--batch", "64", "--lr", "1e-3", "--every", "1", "--device", "cpu", "--threads", "1"])
    lines = [x for x in capsys.readouterr().out.splitlines() if "held-out log loss" in x]
    loss = [float(x.split("log loss ")[1].split("at the start ")[-1].split()[0]) for x in lines]
    assert loss[-1] < loss[0] - .02
    assert "win estimate from games of (test)" in duel_net.load(tmp_path / "judge.pt")[1]["provenance"]


def test_the_judge_scores_ends_and_the_player_makes_the_moves():
    torch.manual_seed(0)
    net, games = duel_net.DuelNet(16, 1).eval(), duel.new_games(range(12))
    config = duel_search.SearchConfig(futures=3, rounds=1, turns=1, candidates=3, keep=0, seconds=60)
    plain = duel_search.Searcher(net, config, "cpu", threads=1).choose_many(games, np.random.default_rng(0))
    same = duel_search.Searcher(net, config, "cpu", threads=1, judge=net).choose_many(games, np.random.default_rng(0))
    assert [a for a, _, _ in plain] == [a for a, _, _ in same]
    np.testing.assert_allclose([w for _, w, _ in plain], [w for _, w, _ in same], atol=1e-5)

    def sure(*x):      # certain that the seat to move wins
        n = len(x[0])
        return torch.zeros(n, duel.ACTIONS), torch.full((n,), 50.), torch.zeros(n)

    picks = duel_search.Searcher(net, config, "cpu", threads=1, judge=sure).choose_many(games, np.random.default_rng(0))
    ends = [w for _, _, d in picks for w in d["wins"].values()]
    np.testing.assert_allclose(np.array(ends) * 3, np.round(np.array(ends) * 3), atol=1e-4)      # every end counts 0 or 1


def test_early_turns_get_their_own_budget_and_a_second_network_plays_the_futures():
    torch.manual_seed(0)
    net, games = duel_net.DuelNet(16, 1).eval(), duel.new_games(range(6))
    games["turn"][3:] = 50
    config = duel_search.SearchConfig(futures=2, rounds=1, turns=1, candidates=3, keep=0, seconds=60, early=40, early_futures=5, early_turns=1)
    calls = []

    def player(*x):
        calls.append(len(x[0]))
        return net(*x)

    picks = duel_search.Searcher(net, config, "cpu", threads=1, player=player).choose_many(games, np.random.default_rng(0))
    assert [d["futures"] for _, _, d in picks] == [5] * 3 + [2] * 3
    assert calls and calls[0] == 3 * 3 * 5      # candidates x futures of the early games, and never the root
