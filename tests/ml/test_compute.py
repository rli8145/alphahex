import multiprocessing as mp
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from catan_engine.actions import Phase
from catan_eval.runner import Decision
from catan_ml import compute, compute_inference
from catan_ml.compute_contract import InferenceRequest
from catan_ml.compute_fit import _fit
from catan_ml.compute_inference import RemoteHead, forward
from catan_ml.observation_value import ObservationValueNetwork
from catan_ml.policy_model import PolicyNetwork


@pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
def test_batched_heads_keep_actor_boundaries(device):
    policy = PolicyNetwork("scorer", 64)
    value = ObservationValueNetwork(32)
    for head, model, width, counts in (
        ("policy", policy, policy.first.in_features, [2, 5]),
        ("value", value, value.hidden.in_features, [1, 1]),
    ):
        inputs = [torch.randn(n, width) for n in counts]
        if head == "value":
            inputs = [x.squeeze(0) for x in inputs]
        expected = [model(x).detach() for x in inputs]
        pipes = [mp.Pipe() for _ in counts]
        with ThreadPoolExecutor(2) as pool:
            pending = [pool.submit(RemoteHead(a, head), x) for (a, b), x in zip(pipes, inputs)]
            requests = [b.recv() for a, b in pipes]
            replies = forward({head: model.to(device)}, requests, device)
            for (a, b), logits in zip(pipes, replies):
                b.send(logits)
            for future, target in zip(pending, expected):
                torch.testing.assert_close(future.result(), target, rtol=1e-5, atol=1e-6)
        for a, b in pipes:
            a.close()
            b.close()


def test_inference_rejects_bad_input():
    x = np.ones((1, 3), dtype=np.float32)
    for requests in ([InferenceRequest("policy", x, version=0)],
                     [InferenceRequest("value", x), InferenceRequest("policy", x)],
                     [InferenceRequest("value", x.T)]):
        with pytest.raises(ValueError, match="incompatible"):
            forward({}, requests, "cpu")


def test_server_groups_heads_and_respects_cap(monkeypatch):
    # Queue all five requests before draining to avoid timing assumptions.
    pipes = [mp.Pipe() for _ in range(5)]
    actors, servers = zip(*pipes)
    for i, actor in enumerate(actors):
        head = "policy" if i < 2 else "value"
        actor.send(InferenceRequest(head, np.full((1, 1), i, dtype=np.float32)))
    monkeypatch.setattr(compute_inference, "forward",
                        lambda models, requests, device: [r.rows.flatten() for r in requests])
    with ThreadPoolExecutor(5) as pool:
        futures = [pool.submit(actor.poll, 5) for actor in actors]
        batches = compute_inference.serve(servers, futures, {"policy": None, "value": None}, 2, .5)
        assert batches == {"policy": {2: 1}, "value": {2: 1, 1: 1}}
        for i, (actor, server) in enumerate(pipes):
            assert actor.poll(1) and actor.recv().item() == i
            actor.close()
            server.close()


def test_deadlines_count_late_wins_separately_and_keep_zero_iterations():
    rows = [(Decision(0, Phase.MAIN, 1.4), 12, .5, False),
            (Decision(0, Phase.MAIN, 1.5, deadline_fallback=True), 0, None, True),
            (Decision(0, Phase.MAIN, 1.6, late_proven_win=True), 0, None, False)]
    result = compute._timing(rows)
    assert result["overruns"] == 2
    assert result["substitutions"] == result["late_wins"] == result["determinize_fallbacks"] == 1
    assert result["p99_ms"] == result["max_ms"] == 1600
    assert result["iterations"] == 4 and result["root_coverage"] == .5 and result["trees"] == 1


def test_profile_seeds_and_inference_guards(tmp_path):
    for extra in (["--first", "63999"], ["--first", "64979"], ["--games", "0"],
                  ["--batch", "2"], ["--gather-ms", "1"], ["--manifest", "x", "--batch", "7"]):
        with pytest.raises(SystemExit):
            compute.parse(["games", "--output", str(tmp_path), *extra])
    with pytest.raises(ValueError, match="outside"):
        compute._recorder(65000)


def test_profile_rejects_mutated_recorder_metadata_before_write(tmp_path, monkeypatch):
    collect = compute._collect

    def corrupt_game_id(recorder, actors, turns):
        recorder.game["game_id"] = "wrong-game"
        return collect(recorder, actors, turns)

    monkeypatch.setattr(compute, "_collect", corrupt_game_id)
    with pytest.raises(ValueError, match="mismatched game"):
        compute._game((tmp_path, 64999, {}, 1))
    assert not (tmp_path / "64999.json.gz").exists()


def test_profile_shard_and_neural_provenance(tmp_path, monkeypatch):
    job = tmp_path, 64999, {}, 1
    capped, seconds = compute._game(job)
    assert capped and seconds
    reference = compute.read_reference(tmp_path, 64999)
    assert next(compute._probes(reference))["phase"] == "SETUP_SETTLEMENT"
    monkeypatch.setattr(compute, "_hooks", dict(leaf_value=lambda obs: .5,
                                               root_policy=lambda obs, actions: [1.] * len(actions)))
    compute._game(job)
    with pytest.raises(ValueError, match="rejected rows"):
        compute.read_reference(tmp_path, 64999)


def test_value_profile_trains_reproducibly():
    data = torch.randn(17, 4), torch.rand(17), []
    first = _fit(data, "value", "cpu", 8, 2)
    assert first["loss"] == _fit(data, "value", "cpu", 8, 2)["loss"]
    assert first["rows"] == 17 and first["seconds"] > 0
