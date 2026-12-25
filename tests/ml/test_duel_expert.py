"""Labels from short playouts. Skipped without a C++ compiler."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from catan_ml import duel  # noqa: E402

try:
    duel.library()
except (RuntimeError, OSError) as exc:
    pytest.skip(f"native engine unavailable: {exc}", allow_module_level=True)

from catan_ml import duel_expert, duel_net, duel_train  # noqa: E402


def test_tilt_favours_better_moves_and_ignores_equal_ones():
    p = np.array([.6, .3, .1, 0])
    logp = np.where(p > 0, np.log(np.maximum(p, 1e-30)), -1e9)
    np.testing.assert_allclose(duel_expert.improved(logp, {0: .5, 1: .5}, .1), p, atol=1e-12)
    q = duel_expert.improved(logp, {0: .5, 1: .6}, .1)
    assert q[3] == 0 and q.sum() == pytest.approx(1)
    assert q[1] / q[0] == pytest.approx(.5 * np.e)      # a gap of tau multiplies the odds by e
    assert q[0] < p[0] and q[1] > p[1]
    logp[2] = -900                                       # hopeless but legal moves must not overflow
    assert np.isfinite(duel_expert.improved(logp, {0: .1, 1: .9}, .01)).all()


def test_labels_continue_after_a_restart_and_train_a_network(tmp_path):
    torch.manual_seed(0)
    duel_net.save(tmp_path / "net.pt", duel_net.DuelNet(16, 1), provenance="test start")
    run = ["--net", str(tmp_path / "net.pt"), "--out", str(tmp_path / "labels"), "--seed", "5", "--futures", "2", "--turns", "1",
           "--candidates", "3", "--games", "8", "--shard", "32", "--device", "cpu", "--threads", "1"]
    duel_expert.main([*run, "--positions", "32"])
    first = (tmp_path / "labels" / "search-5-000.npz").read_bytes()
    duel_expert.main([*run, "--positions", "96"])
    files = sorted((tmp_path / "labels").glob("*"))
    assert [f.name for f in files] == [f"search-5-00{k}.npz" for k in range(3)] and files[0].read_bytes() == first
    boards = []
    for f in files:
        z = np.load(f)
        games = np.ascontiguousarray(z["state"]).view(duel.GAME)[:, 0]
        mask = duel.legal(games).astype(bool)
        np.testing.assert_allclose(z["policy"].astype(float).sum(1), 1, atol=.01)
        assert not z["policy"][~mask].any() and ((z["value"] >= 0) & (z["value"] <= 1)).all()
        assert (mask.sum(1) > 1).all()
        boards.append(games["tres"][0].tobytes())
    assert boards[0] != boards[1] == boards[2]      # a restart deals new boards, a run carries on its games
    duel_train.main(["imitate", "--data", str(tmp_path / "labels"), "--start", str(tmp_path / "net.pt"), "--out",
                     str(tmp_path / "next.pt"), "--batch", "8", "--epochs", "1", "--threads", "1", "--device", "cpu"])
    assert duel_net.load(tmp_path / "next.pt")[1]["provenance"] == \
        "test start + imitation of search over (test start) network outputs"
