"""Use randomized coverage to test unchanged, experience-derived candidates."""
import json
import math
from pathlib import Path
import sys
import time

if __package__:
    from inquiry_012.policy import Session as BaseSession, priorities
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from prior012 import Session as BaseSession, priorities


def plan(grids, sampler, order, lottery, c):
    scores = priorities(grids, "RIVAL_GAP", order)
    ranked = sorted(order, key=scores.get, reverse=True)
    n = c["screen"]
    if sampler != "STRATIFIED":
        selection = ranked if sampler == "TOP_GAP" else lottery
        return {"priority": scores, "conditions": {"screen": selection[:n], "verify": selection[n:n+c["verify"]]},
                "high": [], "high_fraction": None}
    high = set(ranked[:len(ranked)//2])
    groups = ([x for x in lottery if x in high], [x for x in lottery if x not in high])
    screen, verify = [], []
    for i, group in enumerate(groups):
        k, m = (c["strata_quotas"][phase][i] for phase in ("screen", "verify"))
        screen.extend(group[:k])
        verify.extend(group[k:k+m])
    return {"priority": scores, "conditions": {"screen": screen, "verify": verify},
            "high": sorted(high), "high_fraction": len(high)/len(order)}


def gains_from_trial(grids, observed, high, high_fraction):
    xs, ys = zip(*observed)
    groups = [list(range(len(xs)))]
    fractions = [1.]
    if high_fraction is not None:
        groups = [[i for i,x in enumerate(xs) if x in high], [i for i,x in enumerate(xs) if x not in high]]
        fractions = [high_fraction, 1-high_fraction]
    raw = grids["RAW"]
    def prob(p, i):
        return p[xs[i]] if ys[i] else 1-p[xs[i]]
    return {r: sum(frac * sum(math.log(prob(p, i)) - math.log(prob(raw, i)) for i in subset)/len(subset)
                   for frac, subset in zip(fractions, groups))
            for r, p in grids.items() if r != "RAW"}


def best_route(gains, floor):
    if not gains:
        return "RAW"
    best = max(gains, key=gains.get)
    return best if gains[best] >= floor else "RAW"


def verify(route, gains, c):
    if route == "RAW" or gains[route] < c["verify_margin"]:
        return "RAW"
    if any(gains[route] - estimate < c["competitor_margin"] for r, estimate in gains.items() if r != route):
        return "RAW"
    return route


class Session(BaseSession):
    def __init__(self, live, config):
        super().__init__(live, config)
        self.trials = {}
        self.evidence = {}
        self.validations = {}

    def select(self, action, sampler, order, lottery):
        if len(order) != len(self.fit.live) or set(order) != set(self.fit.live) or sorted(order) != sorted(lottery):
            raise ValueError("invalid conditions")
        spec = plan(self.grids[action], sampler, order, lottery, self.c)
        self.trials[action, sampler] = spec
        return spec

    def inspect(self, action, sampler, block, outcomes):
        spec = self.trials[action, sampler]
        xs = spec["conditions"][block]
        if len(xs) != len(outcomes) or not set(outcomes) <= {0, 1}:
            raise ValueError("invalid observations")
        records = list(zip(xs, outcomes))
        values = {"UNWEIGHTED": gains_from_trial(self.grids[action], records, set(), None)}
        fraction = spec["high_fraction"]
        if fraction is not None:
            values["WEIGHTED"] = gains_from_trial(self.grids[action], records, set(spec["high"]), fraction)
        self.evidence[action, sampler, block] = values
        return {"gains": values}

    def mark(self, action, sampler):
        screen = self.evidence[action, sampler, "screen"]
        confirm = self.evidence[action, sampler, "verify"]
        chosen = {}
        for evidence, scores in confirm.items():
            provisional = best_route(screen[evidence], self.c["screen_margin"])
            chosen[evidence] = {"screen_choice": provisional, "SCREEN": verify(provisional, scores, self.c),
                                "ALL": verify(best_route(scores, self.c["verify_margin"]), scores, self.c)}
        self.validations[action, sampler] = chosen
        return chosen

    def final(self, conditions):
        self.sealed = True
        return {a: {"predictions": {r: [p[x] for x in conditions] for r, p in g.items()},
                    "choices": {s: choice for (act, s), choice in self.validations.items() if act == a}}
                for a, g in self.grids.items()}


def worker():
    start = time.process_time()
    core = None
    for line in sys.stdin:
        args = json.loads(line)
        op = args.pop("op")
        if op == "finish":
            print(json.dumps({"cpu_seconds": time.process_time()-start}), flush=True)
            return
        if core is not None and core.sealed:
            raise ValueError("readout is sealed")
        if op == "init":
            core = Session(**args)
            result = {"concepts": 0}
        elif op in ("save", "candidate_lock", "select", "inspect", "mark", "final"):
            result = getattr(core, op)(**args)
        elif op in ("begin", "batch", "observe", "freeze", "close"):
            result = getattr(core.fit, op)(**args)
        else:
            raise ValueError(op)
        print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    worker()
