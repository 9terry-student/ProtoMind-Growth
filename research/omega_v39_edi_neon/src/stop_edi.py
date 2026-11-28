"""Phase E: target-reaching with actual termination. The Core interacts until its own stop rule fires
(or the 192-row cap), then interaction ends and the stop-time model is deployed and frozen.
Usage: python stop_edi.py <stage> <run> [roots]"""
from concurrent.futures import ProcessPoolExecutor
import json
import sys
import time

from common_edi import dump, roots, run_path, sha
import numpy as np

from battery_edi import PRE_N, PROBLEMS, build
from core_edi import TARGET_OWN, TAU, Core, Env
from core_mdi import features
from learn_akt import centred
from world_akt import Laws, PANEL

CAP = 192
RESELECT = (16, 24, 32, 48, 64, 96, 128, 160)
ARMS = {"PassiveOwn": ("Passive", "own", True), "PassiveEDIStop": ("Passive", "edi", True), "EDIOwn": ("EDIA", "own", True),
        "EDIStop": ("EDIA", "edi", True), "UniformOwn": ("Uniform", "own", True), "EDIStop_NoParent": ("EDIA", "edi", False)}
TARGET_PANEL = .004


class Runner:
    """Operational loop state (Core + prequential record + stop state); serialisable for resume checks."""

    def __init__(self, core, kind, rule):
        self.core, self.kind, self.rule = core, kind, rule
        self.preq, self.centre, self.centres, self.stopped, self.cpu = [], 0, [], None, 0

    def state(self):
        st = self.core.to_state()
        st["runner"] = json.dumps({"kind": self.kind, "rule": self.rule, "preq": self.preq, "centre": self.centre,
                                   "centres": self.centres, "stopped": self.stopped, "cpu": self.cpu})
        return st

    @classmethod
    def restore(cls, st):
        r = cls.__new__(cls)
        r.core = Core.from_state(st)
        m = json.loads(st["runner"])
        r.kind, r.rule, r.preq, r.centre, r.centres, r.stopped, r.cpu = m["kind"], m["rule"], m["preq"], m["centre"], m["centres"], m["stopped"], m["cpu"]
        return r

    def w(self):
        return self.core.model(self.centre)

    def step(self, env, t):
        core = self.core
        s = env.sensors(t); a0 = env.default(t)
        tk = time.process_time_ns()
        pred = float(np.clip(features(np.array([[a0, s[0], s[1]]], float))[0] @ self.w(), -1, 1)) if core.n else 0.
        if core.n >= 16 and self.kind != "Passive":
            a, asked = core.choose(self.kind, s, a0, core.asks, 10 ** 6)
        else:
            a, asked = a0, False
        if a != a0:   # the issued prediction is for the action actually taken
            pred = float(np.clip(features(np.array([[a, s[0], s[1]]], float))[0] @ self.w(), -1, 1)) if core.n else 0.
        y = env.act(t, a)                                   # outcome observed after prediction and action
        core.observe(t, a, s, y, asked); core.asks += asked
        self.preq.append((y - pred) ** 2)
        if core.n in RESELECT and len(core.C) > 1:
            self.centre = core.probe_select()
        self.centres.append(self.centre)
        if core.n >= 16 and np.mean(self.preq[-16:]) <= TARGET_OWN:
            ok = True
            if self.rule == "edi":
                ok = core.epistemic()["R"] <= TAU
            if ok:
                if len(core.C) > 1:
                    self.centre = core.probe_select()
                    self.centres[-1] = self.centre
                self.stopped = core.n
        self.cpu += time.process_time_ns() - tk
        return self.stopped is not None


def job(stage, root, out):
    laws = Laws(root, tag="edi-laws")
    res = {"root": root, "stage": stage, "problems": {}}
    arrays = {}
    for problem in PROBLEMS:
        new, bank, pre, policy, interface = build(root, problem, laws)
        cands = [None] + [e["fit"] for e in bank]
        roles = ["none"] + [e["role"] for e in bank]
        P = features(PANEL[np.isin(PANEL[:, 0], interface)])
        mse = lambda w: float(np.mean((np.clip(P @ w, -1, 1) - P @ new) ** 2))
        out_p = {}
        for arm, (kind, rule, parent) in ARMS.items():
            env = Env(("edi-stop", root, problem), PRE_N + CAP, lambda t: new, policy, interface)
            core = Core(cands if parent else [None], interface, (root, problem, "stop", arm))
            run = Runner(core, kind, rule)
            resume_ok = None
            for t in range(PRE_N, PRE_N + CAP):
                if arm == "EDIStop" and core.n == 20 and resume_ok is None:   # operational checkpoint / resume check
                    snap = run.state()
                    blob = {"arrays": {k: np.array(v) for k, v in snap["arrays"].items()}, "meta": snap["meta"], "runner": snap["runner"]}
                    shadow = Runner.restore(blob)
                    env2 = Env(("edi-stop", root, problem), PRE_N + CAP, lambda t: new, policy, interface)
                    for t2 in range(t, PRE_N + CAP):
                        if shadow.step(env2, t2):
                            break
                    resume_ok = "pending"
                if run.step(env, t):
                    break
            if resume_ok == "pending":
                resume_ok = shadow.core.rows == run.core.rows and shadow.stopped == run.stopped and shadow.centre == run.centre
            n = run.core.n
            # deployed (frozen) model at stop; evaluator trajectory of the model in force every 8 rows (post hoc)
            dep = run.w()
            traj = []
            for k in range(8, n + 1, 8):
                sub = Core.__new__(Core); sub.C = run.core.C; sub.lam = run.core.lam; sub.rows = run.core.rows[:k]
                traj.append(mse(sub.model(run.centres[k - 1])))
            pm = mse(dep)
            out_p[arm] = {"stopped": run.stopped, "experience": n, "env_interactions": env.n_acts, "panel_at_stop": pm,
                          "met": bool(run.stopped is not None and pm <= TARGET_PANEL), "asks": run.core.asks,
                          "centre_role": roles[run.centre] if parent else "none", "panel_traj8": traj,
                          "first_panel_ok": next((8 * (i + 1) for i, x in enumerate(traj) if x <= TARGET_PANEL), None),
                          "cpu_ns": run.cpu, "resume_equivalent": resume_ok,
                          "R_at_stop": float(run.core.epistemic()["R"])}
            if arm == "EDIStop":
                st = run.state()
                for k, a in st["arrays"].items():
                    arrays[f"{problem}/EDIStop_state/{k}"] = a
                arrays[f"{problem}/EDIStop_state/meta"] = np.frombuffer(st["meta"].encode(), np.uint8)
                arrays[f"{problem}/EDIStop_state/runner"] = np.frombuffer(st["runner"].encode(), np.uint8)
        res["problems"][problem] = out_p
    ck = out / f"root_{root}.npz"
    np.savez_compressed(ck, **arrays)
    res["checkpoint"] = {"file": ck.name, "sha256": sha(ck.read_bytes()), "content": "operational EDIStop state at stop (no evaluator arrays)"}
    dump(out / f"root_{root}.json", res)
    return root


if __name__ == "__main__":
    stage, run_id = sys.argv[1], sys.argv[2]
    rr = [int(v) for v in sys.argv[3].split(",")] if len(sys.argv) > 3 else list(roots(stage))
    out = run_path(run_id, f"EDI actual stopping ({stage})", ["common_edi.py", "core_edi.py", "battery_edi.py", "stop_edi.py"])
    t = time.perf_counter()
    with ProcessPoolExecutor(2) as ex:
        done = list(ex.map(job, [stage] * len(rr), rr, [out] * len(rr)))
    dump(out / "completion.json", {"roots": done, "elapsed": time.perf_counter() - t})
