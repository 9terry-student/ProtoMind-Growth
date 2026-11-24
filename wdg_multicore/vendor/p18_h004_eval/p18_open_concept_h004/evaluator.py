"""Private simulator in its own process. Pipe messages carry no unchosen outcomes."""
import json
import sys
from pathlib import Path

import numpy as np

from .wire import digest, file_hash
from .world import World


class Session:
    def __init__(self, request):
        self.cfg = request["config"]
        self.world = World(request["seed"], request["family"], request["variant"], self.cfg)
        self.mode = request["mode"]
        if self.mode not in ("paid", "ideal", "tune"):
            raise ValueError("unknown accounting mode")
        self.out = Path(request["dir"]).resolve()
        self.remaining = self.cfg["budget"]
        self.history = []
        self.open_menu = False
        self.stage = "train"
        self.sensor_reads = self.moves = self.samples = 0

    def welcome(self):
        return {"rows": self.world.train_rows(), "diagnostic_x": self.world.sensors(self.world.holdout).tolist()}

    def costs(self):
        step = len(self.history)
        distance = 1 + step % 3
        free = self.mode == "ideal"
        return {"scan_cost": 0 if free else self.cfg["candidates"], "distance_each_way": 0 if free else distance,
                "sample_cost": 1}

    def menu(self):
        if self.stage != "train" or self.open_menu:
            raise ValueError("invalid scan state")
        cost = self.costs()
        total = cost["scan_cost"] + 2 * cost["distance_each_way"] + cost["sample_cost"]
        step = len(self.history)
        if step >= self.cfg["menus"] or total > self.remaining:
            return None
        self.open_menu = True
        self.sensor_reads += self.cfg["candidates"]
        self.remaining -= cost["scan_cost"]
        return {"observations": self.world.sensors(self.world.pools[step]).tolist(),
                **cost, "remaining_after_scan": self.remaining}

    def act(self, request):
        if self.stage != "train" or not self.open_menu:
            raise ValueError("query without an open menu")
        value = request["lock"]
        step = len(self.history)
        path = self.out / f"q{step:02d}.lock.json"
        if file_hash(path) != request["sha256"] or digest(value) != request["sha256"]:
            raise ValueError("uncommitted query")
        if value["step"] != step or value["prior_trace"] != digest(self.history):
            raise ValueError("query trace mismatch")
        index, action = value["selected"]
        if not 0 <= index < self.cfg["candidates"] or action not in (0, 1):
            raise ValueError("query outside reachable menu")
        cost = self.costs()
        distance = cost["distance_each_way"]
        # Every trajectory consumes one primitive move per unit along its private spoke.
        position = 0
        route = []
        for delta in [1] * distance:
            position += delta
            route.append(position)
        if position != distance:
            raise ValueError("candidate not reached")
        outcome = self.world.query(step, index, action)
        for delta in [-1] * distance:
            position += delta
            route.append(position)
        self.moves += len(route)
        self.samples += 1
        self.remaining -= len(route) + 1
        trace = [step, index, action]
        self.history.append(trace)
        self.open_menu = False
        return {"y": outcome, "route_positions": route, "remaining": self.remaining,
                "query_sha256": request["sha256"]}

    def routing(self):
        if self.stage != "train" or self.open_menu:
            raise ValueError("invalid validation request")
        self.stage = "route"
        return self.world.sensors(self.world.route).tolist()

    def route_results(self, receipt):
        if self.stage != "route" or file_hash(self.out / "route.lock.json") != receipt:
            raise ValueError("routing prediction not locked")
        self.stage = "final"
        return self.world.route_y().tolist()

    def goal_inputs(self):
        if self.stage != "final" or self.mode == "tune":
            raise ValueError("invalid goal request")
        return {"contexts": self.world.goal_observations().tolist(), "threshold": 0.20}

    def finish(self, receipt):
        path = self.out / "prediction.lock.json"
        if self.stage != "final" or file_hash(path) != receipt:
            raise ValueError("final prediction not locked")
        lock = json.loads(path.read_bytes())
        if lock["trace_sha256"] != digest(self.history) or lock["threshold"] != 0.20:
            raise ValueError("evaluation trace or target changed")
        w = self.world
        truth = w.mean_obs_order(w.holdout)
        high = w.in_high(w.holdout)

        def errors(p):
            err = (np.asarray(p) - truth) ** 2
            if err.shape != truth.shape:
                raise ValueError("prediction shape mismatch")
            return {"mse": float(err.mean()), "clean_mse": float(err[~high].mean()),
                    "high_mse": float(err[high].mean()) if high.any() else None}

        noise_floor = w.sigma(w.holdout) ** 2
        curves = [{label: errors(p) for label, p in s.items()} for s in lock["learning_curve"]]
        probe_high, disambiguates = w.probe_tags(self.history)
        evaluated_goals = {name: w.goal_outcomes(plan, 0.20) for name, plan in lock["plans"].items()}
        self.stage = "scored"
        return {"lock_sha256": receipt, "metrics": {label: errors(p) for label, p in lock["predictions"].items()},
                "goals": evaluated_goals, "learning_curve": curves,
                "continuation_without_sample": {step: {key: errors(p) for key, p in entry.items()}
                                                for step, entry in lock["continuation_without_sample"].items()},
                "holdout_truth": truth.tolist(), "holdout_high_mask": high.tolist(),
                "noise_floor_high": float(noise_floor[high].mean()) if high.any() else None,
                "truth_variance_high": float(np.mean(np.var(truth[high], axis=0))) if high.any() else None,
                "query_high": probe_high, "query_discriminating": disambiguates,
                "account": {"sensor_reads": self.sensor_reads, "steering_moves": self.moves, "query_samples": self.samples,
                            "unused_budget": self.remaining, "charged_units": self.cfg["budget"] - self.remaining}}


def main():
    session = None
    for raw in sys.stdin.buffer:
        request = json.loads(raw)
        cmd = request["op"]
        if cmd == "open":
            session = Session(request)
            result = session.welcome()
        elif cmd == "quit":
            return
        else:
            if session is None:
                raise ValueError("session missing")
            operations = {"menu": session.menu, "act": session.act, "route": session.routing,
                          "route_results": session.route_results, "goals": session.goal_inputs,
                          "finish": session.finish}
            result = operations[cmd](*request.get("args", []))
        print(json.dumps(result, allow_nan=False, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
