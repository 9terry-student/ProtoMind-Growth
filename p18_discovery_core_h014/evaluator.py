"""Evaluator-only subprocess server for P18 H014.

World metadata, hidden rotations, family names, ground-truth means, noise models,
and realized oracle query values never leave this process.
"""
from itertools import product
import json
import sys
import time
import numpy as np


FAMILIES = (
    "W14_A_SUFFICIENT",
    "W14_B_NEW_REL",
    "W14_C_NOISE_TRAP",
    "W14_D_LOCAL_COUNTEREX",
    "W14_E_COEXIST",
    "W14_F_INTERV_IDENT",
    "W14_G_STRUCT_NONIDENT",
    "W14_H_FALSE_REUSE",
)


class World:
    def __init__(self, family: str, seed: int):
        assert family in FAMILIES, f"Unknown family {family}"
        self.family = family
        self.seed = int(seed)
        r = self.rng(1)
        self.rot = np.linalg.qr(r.normal(size=(2, 2)))[0]
        self.sign = 1 if r.random() > 0.5 else -1
        self.style = self.seed % 2
        # For W14_G_STRUCT_NONIDENT: world-fixed hidden causal mechanism z_hidden
        self.z_hidden = 1 if r.random() > 0.5 else -1
        self.force = np.array([[-0.33, 0.13], [0.0, -0.22], [0.35, 0.14]]) @ self.rot
        self.shocks = np.array([[-0.13, 0.07], [0.0, 0.0], [0.13, -0.07]])

    def rng(self, *keys):
        return np.random.default_rng(np.random.SeedSequence([self.seed, *keys]))

    def base_law(self, x, a):
        u, v = np.asarray(x, dtype=float) @ self.rot
        if self.style:
            h = np.tanh(2.4 * u + 0.25 * a)
            j = np.sin(2.8 * v - 0.44 * a)
        else:
            h = np.sin(2.3 * u + 0.18 * a)
            j = np.tanh(2.9 * v - 0.44 * a)
        return np.array([0.65 * h + 0.35 * h * j + 0.12 * (a - 1), 0.54 * j - 0.24 * h * j])

    def truth(self, x, a, phase: str):
        x = np.asarray(x, dtype=float)
        u, v = x @ self.rot
        q_a = self.base_law(x, a)
        q = q_a.copy()
        # Stage B/C law shift for COEXIST and FALSE_REUSE so Stage A archived != Stage C current
        if self.family in ("W14_E_COEXIST", "W14_H_FALSE_REUSE") and phase in ("B", "C"):
            q[0] = -0.70 * q_a[0] + 0.15 * v
        if phase != "D":
            return q

        if self.family == "W14_A_SUFFICIENT":
            return q
        if self.family == "W14_B_NEW_REL":
            q[0] = 0.50 * q_a[0] + 0.85 * q_a[1] * (a - 1) + 0.55 * self.sign * np.tanh(2.5 * u * v)
            return q
        if self.family == "W14_C_NOISE_TRAP":
            return q
        if self.family == "W14_D_LOCAL_COUNTEREX":
            if u > 0.15 and a == 2:
                q[0] += 0.95 * self.sign * np.tanh(2.5 * (v + 0.20))
            return q
        if self.family == "W14_E_COEXIST":
            # Stage A law returns for x[0] <= 0.65 (slightly broader than Stage A's <=0.44 training box);
            # Stage C law persists for x[0] > 0.65.
            if x[0] <= 0.65:
                return q_a
            q[0] = -0.70 * q_a[0] + 0.15 * v
            return q
        if self.family == "W14_F_INTERV_IDENT":
            # Agrees with Stage C on a==1 and |u|<=0.35; diverges strongly under targeted interventions
            if a == 2 and u > 0.30:
                q[0] += 0.95 * self.sign * (u - 0.15)
            elif a == 0 and u < -0.30:
                q[0] += 0.85 * self.sign * np.tanh(2.5 * v)
            return q
        if self.family == "W14_G_STRUCT_NONIDENT":
            # Two stable causal mechanisms (z_hidden=+1 vs -1) produce observationally IDENTICAL
            # marginal distributions under all allowed observations & actions because hidden
            # confounder flips sign symmetrically around the conditional mean q.
            return q
        if self.family == "W14_H_FALSE_REUSE":
            # Actively inverted relative to Stage A archived law
            q[0] = -0.85 * q_a[0] + 0.35 * self.sign * np.sin(2.4 * u)
            return q
        raise ValueError(self.family)

    def noise(self, x, a, phase: str):
        u, v = np.asarray(x, dtype=float) @ self.rot
        if phase == "D" and self.family == "W14_C_NOISE_TRAP" and abs(v) > 0.35:
            return np.array([0.75, 0.38])
        if phase == "D" and self.family == "W14_G_STRUCT_NONIDENT":
            # Structural non-identifiable irreducible uncertainty across all actions
            return np.array([0.62, 0.22]) if a != 1 else np.array([0.48, 0.18])
        return np.array([0.060, 0.050])

    def observation(self, x, a, phase: str, rng):
        sig = self.noise(x, a, phase)
        mu = self.truth(x, a, phase)
        if phase == "D" and self.family == "W14_G_STRUCT_NONIDENT":
            # Symmetric two-mode mixture modulated by world-fixed z_hidden * random_flip:
            # distribution of y|x,a is identical whether z_hidden=+1 or z_hidden=-1!
            mode = self.z_hidden * rng.choice([-1.0, 1.0])
            return mu + mode * sig + rng.normal(0.0, 0.04, size=2)
        return mu + rng.normal(0.0, sig)

    def step(self, x, a, shock):
        x = np.asarray(x, dtype=float)
        return np.clip(0.68 * x + self.force[a] + 0.09 * np.sin(2.0 * x) + shock, -1.25, 1.25)

    def row(self, x, a, phase: str, rng):
        return {
            "x": np.asarray(x, dtype=float).tolist(),
            "a": int(a),
            "y": self.observation(x, a, phase, rng).tolist(),
            "x_next": self.step(x, a, self.shocks[int(rng.integers(3))]).tolist(),
        }

    def warm(self, stage: str, n: int):
        k = {"A": 30, "B": 31, "C": 32}[stage]
        r = self.rng(k)
        rows = []
        while len(rows) < n:
            x = r.uniform(-1.0, 1.0, 2)
            a = int(r.integers(3))
            if stage == "A" and (x[0] > 0.44 or a == 2):
                continue
            if stage == "B" and x[0] < -0.44:
                continue
            rows.append(self.row(x, a, stage, r))
        return rows

    def d_probe(self, n: int):
        r = self.rng(44)
        rows = []
        for i in range(n):
            if self.family == "W14_F_INTERV_IDENT" and i < n // 2:
                # Half of initial probes sit in ambiguous region so interventions still matter
                x = r.uniform(-0.30, 0.30, 2)
                a = 1
            else:
                x = r.uniform(-0.95, 0.95, 2)
                a = int(i % 3)
            rows.append(self.row(x, a, "D", r))
        return rows

    def menu(self):
        rng = self.rng(87)
        xs = rng.uniform(-1.0, 1.0, (15, 2))
        return [{"id": i * 3 + a, "x": v.tolist(), "a": a} for i, v in enumerate(xs) for a in range(3)]

    def hold(self, n: int):
        rng = self.rng(92)
        xs = rng.uniform(-1.1, 1.1, (n, 2))
        return [{"x": v.tolist(), "a": i % 3} for i, v in enumerate(xs)]

    def goal(self, i: int):
        g = self.rng(138, i)
        return g.uniform(-0.85, 0.85, 2), float(g.choice([-0.55, -0.20, 0.20, 0.55])), g.integers(3, size=3).tolist()

    def actual_cost(self, x, a, target, goal, t):
        y = self.observation(x, a, "D", self.rng(419, goal, t, a))
        return float((y[0] - target) ** 2 + 0.02 * (a != 1)), y.tolist()

    def feasible_act(self, x, target, h):
        costs = []
        for a in range(3):
            local = (self.truth(x, a, "D")[0] - target) ** 2 + self.noise(x, a, "D")[0] ** 2 + 0.02 * (a != 1)
            child = 0.0 if h == 1 else float(np.mean([self.feasible_act(self.step(x, a, z), target, h - 1)[0] for z in self.shocks]))
            costs.append(local + child)
        a = int(np.argmin(costs))
        return float(costs[a]), a

    def oracles(self, i: int):
        x, target, shocks = self.goal(i)

        def actual(seq):
            cur = x
            tot = 0.0
            for j, a in enumerate(seq):
                tot += self.actual_cost(cur, a, target, i, j)[0]
                cur = self.step(cur, a, self.shocks[shocks[j]])
            return tot

        cur = x
        valid = []
        for j in range(3):
            _, a = self.feasible_act(cur, target, 3 - j)
            valid.append(a)
            cur = self.step(cur, a, self.shocks[shocks[j]])
        return actual(valid), min(actual(seq) for seq in product(range(3), repeat=3))


class Server:
    def __init__(self):
        self.world = None
        self.active = {}
        self.oracles = {}
        self.holdout = []
        self.counts = {"purchased_queries": 0, "repeat_queries": 0, "calibration": 0, "d_probe": 0, "actions": 0}

    def dispatch(self, r):
        op = r["op"]
        if op == "open":
            self.world = World(r["family"], r["seed"])
            return {"observations": 2, "actions": [0, 1, 2], "outputs": 2}
        w = self.world
        if op == "warm":
            return {"rows": w.warm(r["stage"], r["n"])}
        if op == "d_probe":
            rows = w.d_probe(r["n"])
            self.counts["d_probe"] += len(rows)
            return {"rows": rows}
        if op == "calibration":
            cells = w.menu()[::5][: r["n"]]
            rows = []
            for v in cells:
                for j in range(r["repeats"]):
                    obs = w.row(v["x"], v["a"], "D", w.rng(231, v["id"], j))
                    rows.append(obs | {"id": v["id"], "repeat": j})
            self.counts["calibration"] += len(rows)
            return {"rows": rows}
        if op == "menu":
            return {"conditions": w.menu(), "reset_cost": 1}
        if op == "query":
            v = w.menu()[r["id"]]
            rep = int(r.get("repeat", 0))
            self.counts["purchased_queries"] += 1
            if rep > 0:
                self.counts["repeat_queries"] += 1
            return {
                "observation": w.row(v["x"], v["a"], "D", w.rng(393, v["id"], rep)),
                "id": v["id"],
                "repeat": rep,
                "reset_cost": 1,
            }
        if op == "hold":
            self.holdout = w.hold(r["n"])
            return {"inputs": self.holdout}
        if op == "score":
            p = np.asarray(r["predict"], dtype=float)
            truth = np.asarray([w.truth(s["x"], s["a"], "D") for s in self.holdout])
            noise = np.asarray([w.noise(s["x"], s["a"], "D") for s in self.holdout])
            obs = np.asarray([w.observation(s["x"], s["a"], "D", w.rng(521, i)) for i, s in enumerate(self.holdout)])
            assert p.shape == truth.shape
            sq = (p - truth) ** 2
            ans = {
                "mse": float(sq.mean()),
                "per_output": sq.mean(0).tolist(),
                "observed_mse": float(((p - obs) ** 2).mean()),
                "true_noise_by_output": noise.mean(0).tolist(),
            }
            if "abstain" in r:
                ab = np.asarray(r["abstain"], dtype=bool)
                ans["abstain_rate"] = float(ab.mean())
                if (~ab).any():
                    ans["selective_mse"] = float(sq[~ab].mean())
                else:
                    ans["selective_mse"] = None
            if "mean_sd" in r:
                ms = np.asarray(r["mean_sd"], dtype=float)
                os_sd = np.asarray(r["observation_sd"], dtype=float)
                ans["plug_in_mean_interval90"] = (np.abs(p - truth) < 1.645 * ms).mean(0).tolist()
                ans["observation_interval90"] = (np.abs(p - obs) < 1.645 * os_sd).mean(0).tolist()
            # Scope-region diagnostic for W14_E_COEXIST / W14_D_LOCAL_COUNTEREX (evaluator-only!)
            if w.family == "W14_E_COEXIST":
                in_a = np.asarray([s["x"][0] <= 0.44 and s["a"] != 2 for s in self.holdout])
                ext_a = np.asarray([0.44 < s["x"][0] <= 0.65 for s in self.holdout])
                in_c = np.asarray([s["x"][0] > 0.65 for s in self.holdout])
                ans["coexist_regions_mse"] = {
                    "stage_a_observed_box": float(sq[in_a].mean()) if in_a.any() else None,
                    "stage_a_generalized_extension": float(sq[ext_a].mean()) if ext_a.any() else None,
                    "stage_c_region": float(sq[in_c].mean()) if in_c.any() else None,
                }
            elif w.family == "W14_D_LOCAL_COUNTEREX":
                loc = np.asarray([(np.asarray(s["x"]) @ w.rot)[0] > 0.15 and s["a"] == 2 for s in self.holdout])
                ans["local_counterex_mse"] = {
                    "counterexample_region": float(sq[loc].mean()) if loc.any() else None,
                    "normal_region": float(sq[~loc].mean()) if (~loc).any() else None,
                }
            return ans
        if op == "oracle_menu_truth":
            # Strictly evaluator-only post-episode diagnostic (never called before inquiry ends!)
            menu = w.menu()
            return {
                "menu_truth": [w.truth(m["x"], m["a"], "D").tolist() for m in menu],
                "menu_obs0": [w.observation(m["x"], m["a"], "D", w.rng(393, m["id"], 0)).tolist() for m in menu],
                "hold_truth": [w.truth(s["x"], s["a"], "D").tolist() for s in self.holdout],
            }
        if op == "audit_design":
            checks = w.hold(180)
            delta = [float(np.linalg.norm(w.truth(c["x"], c["a"], "D") - w.truth(c["x"], c["a"], "C"))) for c in checks]
            return {
                "mean_relation_delta": float(np.mean(delta)),
                "fraction_delta_gt_0_15": float(np.mean(np.array(delta) > 0.15)),
                "available_reset_conditions": 45,
                "structurally_nonidentifiable": w.family == "W14_G_STRUCT_NONIDENT",
                "mechanism": w.style,
            }
        if op == "goal_start":
            x, target, shocks = w.goal(r["i"])
            self.active[r["id"]] = [x, target, shocks, r["i"], 0, 0.0]
            return {"x": x.tolist(), "target": target}
        if op == "act":
            x, target, shocks, i, t, total = self.active[r["id"]]
            a = int(r["a"])
            cost, y = w.actual_cost(x, a, target, i, t)
            nx = w.step(x, a, w.shocks[shocks[t]])
            self.active[r["id"]] = [nx, target, shocks, i, t + 1, total + cost]
            self.counts["actions"] += 1
            return {"x": nx.tolist(), "y": y, "cost": cost}
        if op == "goal_end":
            x, target, shocks, i, t, cost = self.active.pop(r["id"])
            assert t == 3
            if i not in self.oracles:
                self.oracles[i] = w.oracles(i)
            feas, clair = self.oracles[i]
            return {
                "cost": cost,
                "success": cost / 3.0 <= 0.28,
                "info_regret": cost - feas,
                "clairvoyant_regret": cost - clair,
                "info_policy_cost": feas,
                "clairvoyant_cost": clair,
            }
        if op == "cost":
            return self.counts | {"evaluator_cpu_s": time.process_time()}
        raise ValueError(f"Unknown op {op}")


def main():
    srv = Server()
    for line in sys.stdin:
        try:
            ans = {"ok": True, "data": srv.dispatch(json.loads(line))}
        except Exception as e:
            ans = {"ok": False, "error": repr(e)}
        print(json.dumps(ans, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
