"""Ranking different ends of the same turn. Skipped without a C++ compiler."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from catan_ml import duel  # noqa: E402

try:
    duel.library()
except (RuntimeError, OSError) as exc:
    pytest.skip(f"native engine unavailable: {exc}", allow_module_level=True)

from catan_ml import duel_net, duel_rank  # noqa: E402


def test_groups_are_ends_of_one_turn_and_train_a_judge(tmp_path, capsys):
    torch.manual_seed(0)
    duel_net.save(tmp_path / "net.pt", duel_net.DuelNet(16, 1), provenance="test")
    run = ["label", "--net", str(tmp_path / "net.pt"), "--out", str(tmp_path / "rank"), "--seed", "4", "--games", "32", "--every", "3",
           "--plans", "4", "--futures", "3", "--turns", "2", "--shard", "40", "--device", "cpu", "--threads", "1"]
    duel_rank.main([*run, "--groups", "40"])
    duel_rank.main([*run, "--groups", "120"])
    files = sorted((tmp_path / "rank").glob("*"))
    assert len(files) >= 3 and all(f.suffix == ".npz" for f in files)
    for f in files:
        games, value, seat, group, player = duel_rank.load(f)
        assert player == "test" and ((value >= 0) & (value <= 1)).all()
        assert (games["cur"] == 1 - seat).all() and (games["phase"] == 2).all()      # the turn has just passed
        for g in np.unique(group):
            one = games[group == g]
            assert len(one) >= 2
            for name in ("tres", "turn"):
                assert (one[name] == one[name][0]).all()
            assert len({(x["owner"].tobytes(), x["level"].tobytes(), x["road"].tobytes(), x["res"].tobytes(), x["played"].tobytes(),
                         x["deck"].tobytes()) for x in one}) == len(one)
    duel_rank.main(["fit", "--data", str(tmp_path / "rank"), "--start", str(tmp_path / "net.pt"), "--out", str(tmp_path / "judge.pt"),
                    "--epochs", "2", "--groups", "8", "--device", "cpu", "--threads", "1"])
    assert "gap correlation" in capsys.readouterr().out
    assert "ranked by playouts of (test)" in duel_net.load(tmp_path / "judge.pt")[1]["provenance"]


def test_centring_removes_each_groups_mean():
    x = duel_rank.centred(torch.tensor([1., 3., 5., 5., 8.]), torch.tensor([0, 0, 1, 1, 1]), 2)
    torch.testing.assert_close(x, torch.tensor([-1., 1., -1., -1., 2.]))
