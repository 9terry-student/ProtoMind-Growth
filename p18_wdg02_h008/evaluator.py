"""Separate-process private Evaluator for P18 H008.

Information boundary guarantees:
- NEVER exposes world family name, hidden physics, shared subsets, or shift times to learner/planner.
- goal_start returns ONLY public numeric spec: {x, horizon, reward_weights, target}.
- Enforces prospective SHA-256 prediction seals before acting and before post-seal oracle diagnostics.
"""
import json
import sys
from pathlib import Path

import numpy as np

from p18_open_concept_h004.wire import file_hash, raw
from .world import World


class Session:
    def __init__(self, spec):
        self.path = Path(spec["path"])
        self.seed = int(spec["seed"])
        self.family = spec["family"]
        self.stage = spec["stage"]
        self.d_regime = spec.get("d_regime")
        self.cfg = spec["config"]
        self.world = World(self.seed, self.family, self.stage, self.cfg, d_regime=self.d_regime)
        self.step = 0
        self.seals = {}
        self.probes = {}
        self.goals = {}
        self.active_goal = None
        if self.stage == "C":
            self.required_stages = [0, 12, 24, self.world.n_steps]
        elif self.stage == "D":
            self.required_stages = [0, 8, 16, self.world.n_steps]
        else:
            self.required_stages = []

    def entry(self):
        # Strictly public holdout coordinates only (ZERO family or hidden metadata!)
        return {"holdout": self.world.encode(self.world.holdout).tolist()}

    def seal(self, n, sha):
        n = int(n)
        if n != self.step:
            raise ValueError(f"seal step mismatch: {n} != {self.step}")
        p = self.path / "PREDICTION_LOCKS" / f"{self.stage}_{n:03d}.json"
        if not p.exists() or file_hash(p) != sha:
            raise ValueError("forecast lock missing or hash mismatch")
        self.seals[n] = (p, sha)
        return sha

    def menu(self):
        if self.step in self.required_stages and self.step not in self.seals:
            raise ValueError(f"missing forecast seal at step {self.step}")
        if self.step >= self.world.n_steps:
            raise ValueError("budget exhausted")
        return self.world.encode(self.world.menus[self.step]).tolist()

    def act(self, sha):
        p = self.path / "queries" / f"{self.stage}_{self.step:03d}.json"
        if not p.exists() or file_hash(p) != sha:
            raise ValueError("query lock missing or hash mismatch")
        sel = json.loads(p.read_bytes())["selected"]
        i, a = int(sel[0]), int(sel[1])
        x = self.world.menus[self.step, i]
        phys_a = int(self.world.actions[a])
        y = self.world.mean(x, step=self.step)[a] + self.world.noise[self.step, i, phys_a]
        nx = self.world.step_dynamics(x, a, y)
        self.step += 1
        return {"y": y.tolist(), "nx": self.world.encode(nx).tolist()}

    def probe_start(self, idx):
        idx = int(idx)
        return {"x0": self.world.encode(self.world.probe_starts[idx]).tolist()}

    def probe_exec(self, idx, sha):
        idx = int(idx)
        p = self.path / "probes" / f"probe_{idx:02d}.json"
        if not p.exists() or file_hash(p) != sha:
            raise ValueError("probe lock missing or hash mismatch")
        rec = json.loads(p.read_bytes())
        a1, a2 = int(rec["actions"][0]), int(rec["actions"][1])
        out = self.world.execute_2step_probe(idx, a1, a2, step=self.step)
        y2 = np.asarray(out["y2"], dtype=float)
        ps = np.asarray(rec["pred_struct_y2"], dtype=float)
        pb = np.asarray(rec["pred_static_y2"], dtype=float)
        self.probes[idx] = {
            "step": self.step,
            "actions": [a1, a2],
            "struct_sq_err": float(np.mean((ps - y2) ** 2)),
            "static_sq_err": float(np.mean((pb - y2) ** 2)),
            "pred_disagreement": float(np.mean((ps - pb) ** 2)),
            "origin": rec.get("origin"),
        }
        return out

    def goal_start(self, view_name, goal_idx):
        goal_idx = int(goal_idx)
        x0 = self.world.goals[goal_idx].copy()
        self.active_goal = {
            "view": view_name,
            "idx": goal_idx,
            "x": x0,
            "t": 0,
            "gain": 0.0,
            "actions": 0,
            "done": False,
        }
        # PUBLIC numeric specification ONLY — ZERO family name!
        return {
            "x": self.world.encode(x0).tolist(),
            "horizon": self.cfg["goal_horizon"],
            "reward_weights": self.world.goal_reward_weights(goal_idx).tolist(),
            "target": 0.85,
        }

    def goal_act(self, sha):
        g = self.active_goal
        p = self.path / "goals" / f"{g['view']}_{g['idx']:02d}_{g['t']:02d}.json"
        if not p.exists() or file_hash(p) != sha:
            raise ValueError("goal lock missing or hash mismatch")
        a = int(json.loads(p.read_bytes())["action"])
        y, nx, rew = self.world.potential_goal(g["idx"], g["t"], g["x"], a)
        g["gain"] += rew
        g["actions"] += 1
        g["t"] += 1
        g["x"] = nx
        if g["gain"] >= 0.85 or g["t"] >= self.cfg["goal_horizon"]:
            g["done"] = True
            orc_ret = self.world.goal_oracle(g["idx"])
            grd_ret, grd_succ = self.world.goal_greedy_oracle(g["idx"])
            self.goals.setdefault(g["view"], []).append({
                "goal": g["idx"],
                "gain": g["gain"],
                "success": bool(g["gain"] >= 0.85),
                "actions": g["actions"],
                "oracle_return": orc_ret,
                "oracle_success": bool(orc_ret >= 0.85),
                "greedy_oracle_return": grd_ret,
                "greedy_oracle_success": grd_succ,
            })
        return {"x": self.world.encode(nx).tolist(), "reward": rew, "done": g["done"]}

    def score(self, ret_hash=None):
        if self.world.n_steps not in self.seals:
            raise ValueError("final stage not sealed before score")
        scores = {}
        for n, (p, _) in sorted(self.seals.items()):
            preds = json.loads(p.read_bytes())["predictions"]
            # Per-stage exact step-n true law scoring (H006 2.4 fix preserved!)
            truth = self.world.mean(self.world.holdout, step=n)
            scores[str(n)] = {}
            for k, arr in preds.items():
                pred = np.asarray(arr, dtype=float)
                sq = (pred - truth) ** 2
                scores[str(n)][k] = {
                    "mse": float(np.mean(sq)),
                    "channels": [float(np.mean(sq[..., c])) for c in range(4)],
                }

        retention = {}
        if ret_hash is not None:
            rp = self.path / "PREDICTION_LOCKS" / "retention.json"
            if not rp.exists() or file_hash(rp) != ret_hash:
                raise ValueError("retention lock mismatch")
            rpreds = json.loads(rp.read_bytes())["predictions"]
            for ph in ("A", "B"):
                if ph in rpreds:
                    w_ph = World(self.seed, self.family, ph, self.cfg)
                    truth_ph = w_ph.mean(w_ph.holdout, step=w_ph.n_steps)
                    pred_ph = np.asarray(rpreds[ph], dtype=float)
                    retention[ph] = {
                        "mse": float(np.mean((pred_ph - truth_ph) ** 2)),
                        "channels": [float(np.mean((pred_ph[..., c] - truth_ph[..., c]) ** 2)) for c in range(4)],
                    }

        w_a = World(self.seed, self.family, "A", self.cfg)
        return {
            "scores": scores,
            "probes": self.probes,
            "goals": self.goals,
            "retention": retention,
            "true_metadata": self.world.true_metadata_to(w_a),
        }

    def oracle_structure_diagnose(self):
        if self.world.n_steps not in self.seals:
            raise ValueError("oracle_structure_diagnose forbidden before final seal")
        w_a = World(self.seed, self.family, "A", self.cfg)
        o3 = [self.world.goal_oracle(i) for i in range(self.cfg["goal_count"])]
        g1 = [self.world.goal_greedy_oracle(i) for i in range(self.cfg["goal_count"])]
        return {
            "scope": "EVALUATOR_ONLY_ORACLE_STRUCTURE",
            "true_metadata": self.world.true_metadata_to(w_a),
            "goal_headroom": {
                "oracle_3step_success": float(np.mean([v >= 0.85 for v in o3])),
                "oracle_1step_greedy_success": float(np.mean([s for _, s in g1])),
                "non_greedy_headroom_pp": float((np.mean([v >= 0.85 for v in o3]) - np.mean([s for _, s in g1])) * 100.0),
            },
        }


def main():
    sess = None
    for line in sys.stdin:
        msg = json.loads(line)
        op = msg["op"]
        if op == "quit":
            break
        if op == "open":
            sess = Session(msg)
            res = sess.entry()
        elif op == "seal":
            res = sess.seal(*msg["args"])
        elif op == "menu":
            res = sess.menu()
        elif op == "act":
            res = sess.act(*msg["args"])
        elif op == "probe_start":
            res = sess.probe_start(*msg["args"])
        elif op == "probe_exec":
            res = sess.probe_exec(*msg["args"])
        elif op == "goal_start":
            res = sess.goal_start(*msg["args"])
        elif op == "goal_act":
            res = sess.goal_act(*msg["args"])
        elif op == "score":
            res = sess.score(*msg["args"])
        elif op == "oracle_structure_diagnose":
            res = sess.oracle_structure_diagnose()
        else:
            raise ValueError(f"unknown op: {op}")
        sys.stdout.write(raw(res).decode("utf-8") + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
