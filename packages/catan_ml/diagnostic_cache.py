"""Encode validated self-play once, keeping the scorer's sparse inputs compact."""

import hashlib
import io
from bisect import bisect_right
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from itertools import accumulate, chain, islice

import numpy as np
import torch

from ._validation import load_json
from .action_features import decode_action_id, scorer_action_schema, scorer_feature_schema
from .diagnostic_contract import CHUNK_VERSION, EncodedChunk
from .diagnostic_games import config, folder, read_corpus
from .leaf import digest, features, schema
from .observation_value import ValueSamples
from .policy_samples import PolicySample, policy_sample
from .scale_data import ScaleActor, read_game, seeds
from .self_play import atomic, encode

CHUNK = 12  # Divides every nested prefix and both fixed splits.
VALUE_FIELDS = {"values", "outcomes", "value_seeds", "ends"}


def array_hash(arrays):
    result = hashlib.sha256()
    for key, array in sorted(arrays.items()):
        result.update(encode([key, array.dtype.str, array.shape]))
        result.update(array.tobytes())
    return result.hexdigest()


def compress(games, source):
    xs, ys, ids, ends, samples, sample_ids = [], [], [], [], [], []
    capped = 0
    count_games = 0
    for seed, game in games:
        count_games += 1
        capped += game["header"]["truncated"]
        positions = game["positions"]
        for i, position in enumerate(positions):
            row = position["chooser"]
            sample = policy_sample(row)
            if sample is not None:
                if sample.discard is not None or sample.candidates.shape[1] != 2:
                    raise ValueError("unsupported policy target for phase 2")
                samples.append(sample)
                sample_ids.append(seed)
            if not row["value_mask"]:
                continue
            if (i + 1 < len(positions) and row["observation"]["phase"] == "MAIN"
                    and decode_action_id(row["action_id"]).action_type.name == "END_TURN"):
                following = positions[i + 1]["other"]
                if (following["phase"] == "ROLL" and following["player_id"] == row["seat"]
                        and following["turn_owner"] != row["seat"]):
                    ends.append(len(xs))
            for obs in (row["observation"], position["other"]):
                xs.append(features(obs))
                ys.append(int(obs["player_id"] == game["header"]["winner"]))
                ids.append(seed)
    # Float32 entries repeat heavily (mostly zeros). Dictionary coding is
    # lossless and lets us train without paging several GB of dense inputs.
    if not samples:
        raise ValueError('no policy targets in chunk')
    raw = np.concatenate([s.components for s in samples])
    dictionary, codes = np.unique(raw, return_inverse=True)
    dtype = np.min_scalar_type(len(dictionary) - 1)
    arrays = dict(
        values=np.asarray(xs, dtype=np.float32).reshape(-1, len(schema()["names"])),
        outcomes=np.asarray(ys, dtype=np.float32), value_seeds=np.asarray(ids, dtype=np.int32),
        ends=np.asarray(ends, dtype=np.int64), dictionary=dictionary, codes=codes.reshape(raw.shape).astype(dtype),
        contexts=np.stack([s.context for s in samples]), policy_seeds=np.asarray(sample_ids, dtype=np.int32),
        components=np.cumsum([0] + [len(s.components) for s in samples]),
        offsets=np.cumsum([0] + [len(s.candidates) for s in samples]),
        candidates=np.concatenate([s.candidates for s in samples]), labels=np.concatenate([s.labels for s in samples]),
        target=np.concatenate([s.target for s in samples]),
    )
    meta = EncodedChunk(version=CHUNK_VERSION, source_sha256=source, arrays_sha256=array_hash(arrays),
                        games=count_games, capped=capped, values=len(xs), policies=len(samples))
    buffer = io.BytesIO()
    np.savez_compressed(buffer, metadata=np.frombuffer(encode(meta), dtype=np.uint8), **arrays)
    return buffer.getvalue()


def unpack(path, source):
    with np.load(path, allow_pickle=False) as archive:
        meta = load_json(archive["metadata"].tobytes())
        if (meta.keys() != EncodedChunk.__required_keys__ or type(meta["version"]) is not int
                or meta["version"] != CHUNK_VERSION or meta["source_sha256"] != source):
            raise ValueError("unsupported or mismatched encoded chunk")
        arrays = {key: archive[key] for key in archive.files if key != "metadata"}
    if array_hash(arrays) != meta["arrays_sha256"]:
        raise ValueError("encoded arrays changed")
    return meta, arrays


def jobs(name, split, corpus):
    plan = config(name)
    block = seeds(plan, split)
    schemas = [schema()["digest"], scorer_feature_schema()["digest"], scorer_action_schema()["digest"]]
    for offset in range(0, len(block), CHUNK):
        chunk = block[offset:offset + CHUNK]
        pins = [corpus["games"][str(seed)] for seed in chunk]
        source = hashlib.sha256(encode([CHUNK_VERSION, schemas, plan, split, chunk.start, pins])).hexdigest()
        yield folder(name) / "chunks" / f"{chunk.start}.npz", source, name, split, chunk, pins


def _encode(job):
    path, source, name, split, chunk, pins = job
    plan, root = config(name), folder(name)
    if path.exists():
        return unpack(path, source)[0]
    identity = ScaleActor(plan["teacher"]).describe()

    def stream():
        for seed, pin in zip(chunk, pins, strict=True):
            if digest(root / "games" / f"{seed}.json.gz") != pin:
                raise ValueError("corpus shard changed")
            yield seed, read_game(root, split, seed, plan=plan, identity=identity)

    atomic(path, compress(stream(), source))
    return unpack(path, source)[0]


def prepare(names, workers=6):
    tasks = []
    for name in names:
        corpus = read_corpus(name)
        for split in config(name)["blocks"]:
            tasks.extend(jobs(name, split, corpus))
    with ProcessPoolExecutor(workers) as pool:
        for index, _ in enumerate(pool.map(_encode, tasks), 1):
            if index % 25 == 0 or index == len(tasks):
                print("encoded", index, "/", len(tasks), flush=True)


def blocks(split, count):
    if count % CHUNK:
        raise ValueError("prefix does not end at a chunk boundary")
    names = ["scale", "extra"] if count > 6000 else ["scale"]
    # Earlier fits may start as soon as their entire prefix and fixed splits
    # are sealed, without waiting for unrelated later games.
    schedule = chain.from_iterable(jobs(name, split, read_corpus(name, complete=False)) for name in names)
    selected = [job[:2] for job in islice(schedule, count // CHUNK)]
    if len(selected) * CHUNK != count:
        raise ValueError("short split")
    return selected


def value_data(schedule):
    xs, ys, ids, ends = [], [], [], []
    total = 0
    for path, source in schedule:
        meta, arrays = unpack(path, source)
        xs.append(torch.from_numpy(arrays["values"]))
        ys.append(torch.from_numpy(arrays["outcomes"]))
        # Hold only one id string per game, even with millions of rows.
        for seed, count in zip(*np.unique(arrays["value_seeds"], return_counts=True), strict=True):
            ids.extend([str(seed)] * int(count))
        ends.extend((arrays["ends"] + total).tolist())
        total += meta["values"]
    return ValueSamples(torch.cat(xs), torch.cat(ys), tuple(ids), None), np.asarray(ends, dtype=np.int64)


class ScorerData(Sequence):
    """Decode only the legal scorer fields needed by the current CPU batch."""

    def __init__(self, schedule):
        self.chunks = []
        for path, source in schedule:
            _, arrays = unpack(path, source)
            self.chunks.append({k: v for k, v in arrays.items() if k not in VALUE_FIELDS})
        self.stops = list(accumulate(len(c["contexts"]) for c in self.chunks))

    def __len__(self):
        return self.stops[-1]

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        if not 0 <= index < len(self):
            raise IndexError(index)
        j = bisect_right(self.stops, index)
        c = self.chunks[j]
        i = index - (self.stops[j - 1] if j else 0)
        actions = slice(*c["offsets"][i:i+2])
        parts = slice(*c["components"][i:i+2])
        return PolicySample(game_id=str(c["policy_seeds"][i]), ply=0, phase="", target_type="",
                            size=actions.stop - actions.start, context=c["contexts"][i],
                            components=c["dictionary"][c["codes"][parts]], flat=np.empty(0),
                            candidates=c["candidates"][actions], labels=c["labels"][actions],
                            target=c["target"][actions])


def follow_generation():
    """Encode sealed chunks alongside generation. Leave any backlog to prepare()."""
    import time

    torch.set_num_threads(1)
    done = set()
    while True:
        doc = read_corpus("scale", complete=False)
        if len(doc["games"]) >= 6400:
            return  # keep the cost comparisons uncontended
        available = len(doc["games"])
        for split in config("scale")["blocks"]:
            size = min(available, len(seeds(config("scale"), split)))
            for job in islice(jobs("scale", split, doc), size // CHUNK):
                if job[0] not in done:
                    _encode(job)
                    done.add(job[0])
                    if len(done) % 20 == 0:
                        print("cached", len(done) * CHUNK, flush=True)
                    if len(read_corpus("scale", complete=False)["games"]) >= 6400:
                        return
            available -= size
        time.sleep(15)


if __name__ == "__main__":
    follow_generation()
