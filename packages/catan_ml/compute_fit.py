"""Fixed-work learner timings on real profile game targets. No checkpoint output."""

from math import isfinite
from time import perf_counter

import torch
from torch.nn.functional import binary_cross_entropy_with_logits

from .leaf import features
from .observation_value import ObservationValueNetwork
from .policy_model import PolicyNetwork, scorer_losses
from .policy_samples import policy_sample


def _samples(games):
    inputs, outcomes, policy = [], [], []
    for game in games:
        for pos in game["positions"]:
            row = pos["chooser"]
            if not row["value_mask"]:
                continue
            for obs in (row["observation"], pos["other"]):
                inputs.append(features(obs))
                outcomes.append(float(obs["player_id"] == game["header"]["winner"]))
            if (sample := policy_sample(row)) is not None:
                policy.append(sample)
    if not inputs or not policy:
        raise ValueError("fit needs both outcomes and search targets")
    return torch.tensor(inputs, dtype=torch.float32), torch.tensor(outcomes), policy


def _fit(data, head, device, batch, epochs):
    """Time transfers, model/optimizer creation and training through final sync."""
    inputs, outcomes, policy = data
    start = perf_counter()
    torch.random.default_generator.manual_seed(0)
    shuffle = torch.Generator().manual_seed(0)
    if head == "value":
        model = ObservationValueNetwork(32, inputs.shape[1]).to(device)
        x, y = inputs.to(device), outcomes.to(device)
        count, lr = len(y), .01

        def loss(indices):
            indices = indices.to(device)
            return binary_cross_entropy_with_logits(model(x[indices]), y[indices])
    else:
        model = PolicyNetwork("scorer", 64).to(device)
        count, lr = len(policy), .003

        def loss(indices):
            # Preserve T4.7's CPU candidate assembly and masking. Autograd
            # copies gradients back across this same boundary on CUDA.
            def predict(rows):
                return model(rows.to(device)).cpu()

            return scorer_losses(predict, [policy[i] for i in indices.tolist()]).mean()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.0001)
    for _ in range(epochs):
        total = 0.
        for indices in torch.randperm(count, generator=shuffle).split(batch):
            optimizer.zero_grad()
            objective = loss(indices)
            objective.backward()
            optimizer.step()
            total += objective.detach() * len(indices)
    final = total.item() / count
    if device == "cuda":
        torch.cuda.synchronize()
    if not isfinite(final):
        raise ValueError("nonfinite training loss")
    return dict(seconds=perf_counter() - start, rows=count, epochs=epochs, loss=final)


def profile_fit(games, report, start):
    data = _samples(games)
    report["startup_s"] = perf_counter() - start
    devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
    settings = [(head, device, batch) for device in devices
                for head, sizes in (("value", (256, 1024)), ("policy", (64, 256))) for batch in sizes]
    for i in range(report["settings"]["repeats"] + 1):
        row = {}
        for head, device, batch in settings:
            row[f"{head}-{device}-{batch}"] = _fit(data, head, device, batch, 3 if i else 1)
        print(row, flush=True)
        if i:
            report["repeats"].append(row)
        else:
            report["warmup"] = row
        settings.reverse()
