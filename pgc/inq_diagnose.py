"""Representation-vs-search diagnostic of the parsel pilot (INQ-001 design, section 10g).

PROVENANCE: EVALUATOR_ONLY. Runs the Core's own enumerator over raw {S, K} with its construction limits
(no world, no observations, no lifetime) and checks every new element against the pilot phenomena's full
observable tables with the Core's read-out. Found cases are compared with each pilot world's completed
enumeration size and the screening read-out. A table not matched up to the completed size R is
undetermined beyond R: the search covers only terms the Core can construct.

    python -m pgc.inq_diagnose pgc/results/inq001_pilot --seeds 9901-9904 --save pgc/results/inq001_diagnosis.json
"""

import argparse
import json
import os
import time

from .core import Core, CoreConfig
from .world import WIDE_DOMAIN, WIDE_EXTRA, World, WorldInterface

CPU_CAP_SEC = 5400
MAX_SIZE = 16


class _Stop(Exception):
    pass


class _Iface:
    """Two pseudo phenomena so the Core holds both arities; nothing is ever observed."""
    n = 2

    def arity(self, pid):
        return pid + 1

    def domain(self, pid):
        return WIDE_DOMAIN[pid + 1]


class Search(Core):
    """Core.enumerate with screening replaced by an exactness check against target tables."""

    def __init__(self, targets, cap_sec=CPU_CAP_SEC, max_size=MAX_SIZE):
        super().__init__(_Iface(), CoreConfig(seed=0, max_size=max_size))
        self.cap_sec = cap_sec
        self.cpu0 = time.process_time()
        self.cost_in_progress = 1
        self.by_size = {}
        self.found = {}
        self.open = {a: [t for t in targets if t["arity"] == a] for a in (1, 2)}
        self.first_input = {}
        self.index = {}
        for a in (1, 2):
            dom = WIDE_DOMAIN[a]
            spread = [len({t["table"][i] for t in self.open[a]}) for i in range(len(dom))]
            first = spread.index(max(spread)) if self.open[a] else 0
            self.first_input[a] = first
            self._reindex(a)

    def _reindex(self, a):
        idx = {}
        for t in self.open[a]:
            if t["key"] not in self.found:
                idx.setdefault(t["table"][self.first_input[a]], []).append(t)
        self.index[a] = idx

    def value(self, e, arity, inp):
        """The Core's prediction: a value resolved under the construction limits is final, else the
        numeric read-out."""
        out = self.out_u if arity == 1 else self.out_b
        v = out(e, inp, numeric=False)
        return v if v is not None else out(e, inp, numeric=True)

    def screen(self, e):
        self.screened.add(e)
        c = self.size_now[e]
        self.cost_in_progress = c
        self.by_size[c] = self.by_size.get(c, 0) + 1
        if time.process_time() - self.cpu0 > self.cap_sec:
            raise _Stop
        for a in (1, 2):
            dom = WIDE_DOMAIN[a]
            first = self.first_input[a]
            cands = self.index[a].get(self.value(e, a, dom[first]))
            if not cands:
                continue
            for i, inp in enumerate(dom):
                if i == first:
                    continue
                v = self.value(e, a, inp)
                cands = [t for t in cands if t["table"][i] == v]
                if not cands:
                    break
            for t in cands:
                extra = [self.value(e, a, x) for x in WIDE_EXTRA[a]]
                self.found[t["key"]] = {"cost": c, "element": e, "tree": self.tree(e),
                                        "exact_on_extra": extra == list(t["extra"])}
            if cands:
                self._reindex(a)
        if not self.index[1] and not self.index[2]:
            raise _Stop

    def search(self):
        """(largest completed size, stopped at the CPU cap)."""
        try:
            return self.enumerate(10 ** 18)[0], False
        except _Stop:
            return self.cost_in_progress - 1, bool(self.index[1] or self.index[2])


def targets_from(out_dir, seeds):
    targets, worlds = [], {}
    for s in seeds:
        with open(os.path.join(out_dir, f"{s}_full.json"), encoding="utf-8") as fh:
            rec = json.load(fh)["core"]
        world = World(s, family="parsel")
        battery = Core(WorldInterface(world), CoreConfig(seed=s)).battery
        logs = rec["period_logs"]
        worlds[s] = {"full": max(lg["full_cost"] for lg in logs), "started": max(lg["started_cost"] for lg in logs),
                     "battery_first": {a: battery[a][0] for a in (1, 2)},
                     "library": rec["library_order"]}
        for p in world.phenomena:
            dom, extra = WIDE_DOMAIN[p.arity], WIDE_EXTRA[p.arity]
            truth = (lambda x: p.truth(x)) if p.arity == 1 else (lambda x: p.truth(*x))
            targets.append({"key": (s, p.pid), "arity": p.arity, "table": tuple(truth(x) for x in dom),
                            "extra": tuple(truth(x) for x in extra)})
    return targets, worlds


def analyze(out_dir, seeds, cap_sec=CPU_CAP_SEC):
    targets, worlds = targets_from(out_dir, seeds)
    arity_of = {t["key"]: t["arity"] for t in targets}
    search = Search(targets, cap_sec)
    reach, stopped_at_cap = search.search()
    cases = []
    for (s, pid), f in sorted(search.found.items()):
        w = worlds[s]
        a = arity_of[(s, pid)]
        if f["cost"] > w["full"]:
            verdict = "not generated" + (" (partial reach)" if f["cost"] <= w["started"] else "")
        elif (search.out_u if a == 1 else search.out_b)(f["element"], w["battery_first"][a], numeric=False) is None:
            verdict = "generated, excluded at screening"
        else:
            verdict = "generated and screenable: contradicts the record"
        cases.append({"world": s, "pid": pid, "arity": a, "cost": f["cost"], "pilot_full": w["full"],
                      "pilot_started": w["started"], "exact_on_extra": f["exact_on_extra"],
                      "tree": f["tree"], "verdict": verdict})
    n = {a: sum(1 for t in targets if t["arity"] == a) for a in (1, 2)}
    found_n = {a: sum(1 for c in cases if c["arity"] == a) for a in (1, 2)}
    bottleneck = sorted({c["verdict"] for c in cases if not c["verdict"].startswith("generated and")})
    if cases:
        reading = "exact representations found: " + "; ".join(bottleneck or ["none classified as a bottleneck"])
    elif reach >= MAX_SIZE:
        reading = f"no Core-constructible exact term up to size {MAX_SIZE} (complete search)"
    else:
        reading = f"undetermined: no Core-constructible exact term up to size {reach}"
    return {"design": "INQ-001 section 10g", "seeds": list(seeds), "targets": n, "found": found_n,
            "completed_size": reach, "stopped_at_cpu_cap": stopped_at_cap,
            "elements_by_size": {str(k): v for k, v in sorted(search.by_size.items())},
            "pilot_worlds": {str(s): {k: v for k, v in w.items() if k != "battery_first"} for s, w in worlds.items()},
            "cases": cases, "reading": reading,
            "cpu_sec": round(time.process_time() - search.cpu0, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--seeds", required=True, help="a-b range")
    ap.add_argument("--save", required=True)
    args = ap.parse_args()
    a, b = args.seeds.split("-")
    res = analyze(args.out_dir, range(int(a), int(b) + 1))
    with open(args.save, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps({k: res[k] for k in ("targets", "found", "completed_size", "stopped_at_cpu_cap",
                                          "elements_by_size", "reading", "cpu_sec")}, indent=1))


if __name__ == "__main__":
    main()
