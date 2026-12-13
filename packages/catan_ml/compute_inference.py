"""Single-device microbatching for the local profiler. No serving integration."""

from collections import Counter
from multiprocessing.connection import wait
from time import sleep

import numpy as np
import torch

from .compute_contract import INFERENCE_VERSION, InferenceRequest


class RemoteHead:
    """Drop-in forward call for leaf.score and the existing policy scorer."""

    kind = "scorer"

    def __init__(self, pipe, head):
        self.pipe, self.head = pipe, head

    def __call__(self, inputs):
        self.pipe.send(InferenceRequest(self.head, inputs.reshape(-1, inputs.shape[-1]).numpy()))
        if not self.pipe.poll(30):
            raise TimeoutError("profiling inference server stalled")
        result = torch.from_numpy(self.pipe.recv())
        return result.reshape(()) if self.head == "value" else result[:, None]


@torch.inference_mode()
def forward(models, requests, device):
    """Concatenate same-head rows. Split logits before any actor softmax."""
    head = requests[0].head
    for request in requests:
        if (type(request.version) is not int or request.version != INFERENCE_VERSION
                or request.head != head or head not in ("policy", "value")
                or request.rows.ndim != 2 or request.rows.dtype != np.float32
                or not len(request.rows) or (head == "value" and len(request.rows) != 1)):
            raise ValueError("incompatible inference request")
    rows = np.concatenate([r.rows for r in requests])
    output = models[head](torch.from_numpy(rows).to(device)).reshape(-1).cpu().numpy()
    if len(output) != len(rows) or not np.isfinite(output).all():
        raise ValueError("invalid inference output")
    return np.split(output, np.cumsum([len(r.rows) for r in requests[:-1]]))


def serve(pipes, futures, models, cap, gather_ms):
    """Drain ready actors, optionally waiting once to coalesce pending requests.

    Only the parent owns CUDA. Let failures propagate to the caller. A worker's
    bounded poll also prevents executor shutdown hanging if the parent fails.
    """
    batches = {key: Counter() for key in models}
    while any(not f.done() for f in futures):
        ready = wait(pipes, timeout=.01)
        if ready and gather_ms and len(ready) < cap:
            sleep(gather_ms / 1000)
            ready = wait(pipes, timeout=0)
        groups = {key: [] for key in models}
        for pipe in ready:
            request = pipe.recv()
            groups[request.head].append((pipe, request))
        for head, group in groups.items():
            for start in range(0, len(group), cap):
                clients, requests = zip(*group[start:start + cap])
                results = forward(models, requests, "cuda")
                batches[head][len(requests)] += 1
                for pipe, logits in zip(clients, results, strict=True):
                    pipe.send(logits)
    return batches
