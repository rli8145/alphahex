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


def test_recorded_results_match_the_games_and_train_an_estimate(tmp_path, capsys):
    torch.manual_seed(0)
    duel_net.save(tmp_path / "net.pt", duel_net.DuelNet(16, 1), provenance="test")
    run = ["play", "--net", str(tmp_path / "net.pt"), "--out", str(tmp_path / "games"), "--seed", "3", "--games", "64",
           "--shard", "3000", "--keep", "0.5", "--device", "cpu", "--threads", "1"]
    duel_value.main([*run, "--positions", "3000"])
    one = len(list((tmp_path / "games").glob("*.npz")))
    duel_value.main([*run, "--positions", "9000"])
    files = sorted((tmp_path / "games").glob("*"))
    assert len(files) > one and all(f.suffix == ".npz" for f in files)
    last, final = [], []
    for f in files:
        games, winner, margin, player = duel_value.load(f)
        assert player == "test" and set(winner) <= {0, 1} and (games["winner"] < 0).all()
        ids = np.load(f)["game"]
        points = duel.info(games)[:, 6:8].astype(int)
        for g in np.unique(ids):      # one result per game, close to the points in its last position
            k = np.flatnonzero(ids == g)
            assert len(set(zip(winner[k], margin[k]))) == 1
            k = k[games["moves"][k].argmax()]
            last.append(points[k, 0] - points[k, 1])
            final.append(margin[k])
    assert np.corrcoef(last, final)[0, 1] > .9
    duel_value.main(["fit", "--data", str(tmp_path / "games"), "--start", str(tmp_path / "net.pt"), "--out", str(tmp_path / "judge.pt"),
                     "--epochs", "3", "--batch", "64", "--lr", "3e-3", "--every", "1", "--device", "cpu", "--threads", "1"])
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
