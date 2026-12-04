"""Paid developmental allocation between observation and structural generalization."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from math import log, sqrt
from pathlib import Path
from random import Random
from time import process_time_ns

from fkc004.lineage import dump
from fkc006.observations import Observations, instance, restore

from .preflight import family_bindings
from .source import PHASE, WORLD, parents


REG = PHASE / "registry/E2_DIRECTION.json"
OBSERVE, GENERALIZE = "OBSERVE", "GENERALIZE"
FIXED = {"BALANCED": (OBSERVE, GENERALIZE),
         "TEST_FIRST": (GENERALIZE,),
         "OBSERVE_HEAVY": (OBSERVE, OBSERVE, OBSERVE, GENERALIZE),
         "GENERALIZE_HEAVY": (OBSERVE, GENERALIZE, GENERALIZE, GENERALIZE)}


class Book:
    def __init__(self, agent, cfg):
        self.agent = agent
        self.cfg = cfg
        self.stream = Observations(agent, cfg["arity"], cfg["max_size"], cfg["relation_cap"])
        self.records = {}
        self.trials = []
        self.closed = {}
        self.entries = 0
        self.skip = set()

    def sync(self, initial=False):
        facts = list(self.stream.facts.values())
        for fact in facts[self.entries:]:
            shape, binding = fact["family"], fact["binding"]
            if shape in self.skip:
                continue
            family = self.records.get(shape)
            if family is None:
                domain = set(family_bindings(self.agent, shape))
                if len(domain) < self.cfg["min_bindings"]:
                    self.skip.add(shape)
                    continue
                family = {"remaining": domain, "observed": set(), "tested": set(),
                          "failed": False, "baseline_complete": False}
                self.records[shape] = family
            family["observed"].add(binding)
            family["remaining"].discard(binding)
            if initial and not family["remaining"]:
                family["baseline_complete"] = True
            self.close(shape, family)
        self.entries = len(facts)

    def close(self, shape, row):
        if not (row["failed"] or row["remaining"] or row["baseline_complete"] or shape in self.closed):
            self.closed[shape] = {"family": shape, "observed": sorted(row["observed"]),
                                  "tested": sorted(row["tested"])}

    def pending_count(self):
        return sum(bool(r["remaining"]) and not r["failed"] for r in self.records.values())

    def test(self):
        options = ((s, q) for s, q in self.records.items() if q["remaining"] and not q["failed"])
        chosen = min(options, key=lambda x: (len(x[1]["remaining"]), -len(x[1]["observed"]), x[0]),
                     default=None)
        if chosen is None:
            return False
        shape, row = chosen
        binding = min(row["remaining"])
        l, r = instance(self.agent.bank, shape, binding)
        result = self.agent.valid(l, r)
        row["remaining"].remove(binding)
        if result is True:
            row["tested"].add(binding)
        else:
            row["failed"] = True
        self.trials.append({"family": shape, "binding": binding, "result": result,
                            "equation": [self.agent.bank.to_nested(t) for t in (l, r)]})
        self.close(shape, row)
        return True


def selection(arm, phase, backlog, history, rng, cfg):
    if arm != "ADAPT":
        cycle = FIXED[arm]
        return cycle[phase % len(cycle)]
    section = int(backlog >= cfg["busy_backlog"])
    scores = history[section]
    count = sum(scores[z, "blocks"] for z in (OBSERVE, GENERALIZE))

    def value(z):
        n = scores[z, "blocks"]
        return scores[z, "reward"] / n + sqrt(2.0 * log(count + 1) / n) if n else float("inf")

    return max(rng.sample([OBSERVE, GENERALIZE], k=2), key=value)


def episode(state, seed, arm, cfg):
    start = process_time_ns()
    a = restore(WORLD, state, seed, cfg)
    book = Book(a, cfg)
    book.stream.collect(cfg["initial_proposals"])
    book.sync(initial=True)
    initial = process_time_ns()
    rng = Random(seed+5000)
    history = [Counter(), Counter()]
    blocks = []
    for index in range(cfg["blocks"]):
        entry = process_time_ns()
        backlog = book.pending_count()
        action = selection(arm, index, backlog, history, rng, cfg)
        horizon = initial + ((index + 1) * cfg["blocks_cpu_ns"] // cfg["blocks"])
        actual = action if backlog or action == OBSERVE else OBSERVE
        prior = len(book.closed)
        p0, t0 = len(book.stream.raw), len(book.trials)
        while process_time_ns() < horizon:
            if actual == GENERALIZE:
                if not book.test():
                    break
            else:
                book.stream.collect(cfg["observe_batch"])
                book.sync()
        before_wait = process_time_ns()
        # If all pending families were discharged early, preserve the paid episode
        # through ordinary exploration rather than sleeping or gifting extra trial slots.
        if actual == GENERALIZE:
            while process_time_ns() < horizon:
                book.stream.collect(cfg["observe_batch"])
                book.sync()
        done = process_time_ns()
        reward = len(book.closed) - prior
        bin_id = int(backlog >= cfg["busy_backlog"])
        history[bin_id][action, "reward"] += reward
        history[bin_id][action, "blocks"] += 1
        blocks.append({"requested": action, "primary": actual, "backlog": backlog, "reward": reward,
                       "proposals": len(book.stream.raw)-p0, "trials": len(book.trials)-t0,
                       "cpu_ns": done-entry, "observe_tail_ns": done-before_wait if actual == GENERALIZE else 0})
    elapsed = process_time_ns() - start
    return {"arm": arm, "blocks": blocks, "actual_cpu_ns": elapsed,
            "startup_cpu_ns": initial - start, "observations": list(book.stream.facts.values()),
            "trials": book.trials, "closed": list(book.closed.values()), "counts": book.stream.counts()}


def lineage(i, parent, paid, cfg):
    modes = cfg["arms"][i:] + cfg["arms"][:i]
    return {"seed_id": i, "inherited_cpu_ns": paid,
            "arms": {arm: episode(parent, cfg["seed"]+i, arm, cfg) for arm in modes}}


def run(cfg):
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(lineage, i, p, paid, cfg) for i, p, _, paid, _ in parents()]
        return {"rows": [job.result() for job in jobs]}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--registry", type=Path, default=REG)
    a = p.parse_args()
    dump(a.out, run(json.loads(a.registry.read_bytes())["learning"]))
