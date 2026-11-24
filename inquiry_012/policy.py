"""Choose discriminative conditions given learned predictions and an opaque order."""
import json
from pathlib import Path
import sys
import time

if __package__:
    from inquiry_011.policy import Session as BaseSession, outcome_gain
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from prior_policy import Session as BaseSession, outcome_gain


def priorities(grids, sampler, order):
    alternatives = [p for key, p in grids.items() if key != "RAW"]
    if sampler == "RANDOM" or not alternatives:
        return dict.fromkeys(order, 0.0)
    if sampler == "RIVAL_GAP" and len(alternatives) == 2:
        left, right = alternatives
        return {x: abs(left[x] - right[x]) for x in order}
    return {x: max(abs(p[x] - grids["RAW"][x]) for p in alternatives) for x in order}


class Session(BaseSession):
    def __init__(self, live, config):
        super().__init__(live, config)
        self.plans = {}
        self.screens = {}
        self.routes = {}

    def design(self, action, sampler, order):
        if set(order) != set(self.fit.live) or len(set(order)) != len(order):
            raise ValueError("design requires the full reachable set")
        values = priorities(self.grids[action], sampler, order)
        selected = sorted(order, key=values.get, reverse=True)
        self.plans[action, sampler] = {
            "screen": selected[:self.c["screen"]],
            "verify": selected[self.c["screen"]:self.c["screen"] + self.c["verify"]]
        }
        return {"conditions": self.plans[action, sampler], "priority": values}

    def decide(self, action, sampler, block, bits):
        xs = self.plans[action, sampler][block]
        if len(xs) != len(bits) or not set(bits) <= {0, 1}:
            raise ValueError("outcomes do not match locked design")
        grids = self.grids[action]
        gains = {r: outcome_gain(p, grids["RAW"], xs, bits) for r, p in grids.items() if r != "RAW"}
        key = action, sampler
        if block == "screen":
            best = max(gains, key=gains.get) if gains else "RAW"
            self.screens[key] = best if gains.get(best, 0.0) >= self.c["screen_margin"] else "RAW"
            return {"screen_choice": self.screens[key], "gain_over_raw": gains}
        best = self.screens[key]
        raw_pass = best != "RAW" and gains[best] >= self.c["verify_margin"]
        pair_pass = raw_pass and all(gains[best] - g >= self.c["competitor_margin"]
                                     for route, g in gains.items() if route != best)
        chosen = {"RAW_ONLY": best if raw_pass else "RAW", "PAIRWISE": best if pair_pass else "RAW"}
        self.routes[key] = chosen
        return {"screen_choice": best, "gain_over_raw": gains, "choices": chosen}

    def terminal(self, contexts):
        self.sealed = True
        return {a: {"candidates": {k: [g[x] for x in contexts] for k, g in choices.items()},
                    "selected": {s: routes for (act, s), routes in self.routes.items() if act == a}}
                for a, choices in self.grids.items()}


def worker():
    session = None
    started = time.process_time()
    for line in sys.stdin:
        args = json.loads(line)
        op = args.pop("op")
        if op == "finish":
            print(json.dumps({"cpu_seconds": time.process_time() - started}), flush=True)
            return
        if session is not None and session.sealed:
            raise ValueError("readout closed the wire")
        if op == "init":
            session = Session(**args)
            result = {"concepts": 0}
        elif op in ("save", "candidate_lock", "design", "decide", "terminal"):
            result = getattr(session, op)(**args)
        elif op in ("begin", "batch", "observe", "freeze", "close"):
            result = getattr(session.fit, op)(**args)
        else:
            raise ValueError(op)
        print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    worker()
