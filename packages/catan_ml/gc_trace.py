"""Observe GC in a single pair worker. No collection or threshold changes."""

import gc
import math
from time import perf_counter

from .scale_contract import CollectionTrace, GC_TRACE_VERSION


class DecisionCollections:
    """Match completed collections to the exact clock windows used for substitutions."""

    def __init__(self):
        self.events = []
        self.rows = []
        self.start = None

    def __enter__(self):
        gc.callbacks.append(self.observe)
        return self

    def __exit__(self, *exc):
        gc.callbacks.remove(self.observe)

    def observe(self, phase, info):
        now = perf_counter()
        if phase == "start":
            self.start = now
        elif self.start is not None:
            self.events.append((info["generation"], self.start, now))
            self.start = None

    def window(self, start, end):
        recent, self.events = self.events, []
        events = [[gen, a-start, b-a] for gen, a, b in recent if start <= a <= b <= end]
        self.rows.append(CollectionTrace(version=GC_TRACE_VERSION, count=len(events),
                                         seconds=sum((e[2] for e in events), 0.), events=events))

    def attach(self, pair):
        decisions = (d for game in pair for d in game["decisions"])
        for decision, row in zip(decisions, self.rows, strict=True):
            decision["gc"] = row


def summarize(games):
    """Validate every decision, including shortcuts. Keep individual events in the journal."""
    count = decisions = full = 0
    seconds = longest = 0.
    misses = []
    for game in games:
        for ply, decision in enumerate(game["decisions"]):
            row = decision.get("gc", {})
            elapsed = decision["latency_s"]
            if (row.keys() != CollectionTrace.__required_keys__ or row["version"] != GC_TRACE_VERSION
                    or row["count"] != len(row["events"])
                    or row["seconds"] != sum((e[2] for e in row["events"]), 0.)):
                raise ValueError("missing or corrupt collection telemetry")
            decisions += 1
            count += row["count"]
            seconds += row["seconds"]
            for gen, offset, duration in row["events"]:
                if (gen not in (0, 1, 2) or not math.isfinite(duration) or not math.isfinite(offset)
                        or min(offset, duration) < 0 or offset + duration > elapsed + 1e-9):
                    raise ValueError("collection outside decision window")
                full += int(gen == 2)
                longest = max(longest, duration)
            if decision["deadline_fallback"] or decision["late_proven_win"]:
                misses.append(dict(seed=game["seed"], a_seat=game["a_seat"], ply=ply,
                                   seat=decision["seat"], phase=decision["phase"], latency_s=elapsed, gc=row))
    return dict(version=GC_TRACE_VERSION, decisions=decisions, count=count, full=full,
                seconds=seconds, longest_s=longest, misses=misses)
