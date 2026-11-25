"""OS-isolated subprocess evaluator for P18 H015 temporal latent-state worlds (T1-T7) + aux scope.

True latent states, delays, hidden dynamics, family names, and oracle diagnostics
never leave this process.
"""
from itertools import product
import json
import sys
import time
import numpy as np


TEMPORAL_FAMILIES = (
    "T1_MARKOV_NULL",
    "T2_DELAYED_EFFECT",
    "T3_HYSTERESIS_PATH",
    "T4_PARTIAL_OBS_DYN",
    "T5_SWITCHING_OSCILLATOR",
    "T6_UNIDENTIFIABLE_LATENT",
)
T7_SUBCONDITIONS = (
    "SHARED_FULL",
    "SHARED_PARTIAL",
    "SHIFTED_INTERFACE",
    "UNRELATED_NO_SHARE",
)


class TemporalWorld:
    def __init__(self, family: str, seed: int, subcondition: str = None, role: str = "A"):
        self.family = family
        self.seed = int(seed)
        self.subcondition = subcondition
        self.role = role
        r = self.rng(1)
        self.rot = np.linalg.qr(r.normal(size=(2, 2)))[0]
        self.sign = 1 if r.random() > 0.5 else -1
        self.delay = int(r.choice([2, 3]))
        self.z_hidden = 1 if r.random() > 0.5 else -1
        self.force = np.array([[-0.32, 0.14], [0.0, -0.20], [0.34, 0.12]]) @ self.rot
        # 2D damped rotation matrix for T4 / T7 latent dynamics
        theta = float(r.uniform(0.45, 0.85)) * self.sign
        rad = float(r.uniform(0.84, 0.92))
        self.A_lat = rad * np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        self.B_lat = r.uniform(-0.45, 0.45, size=(2, 3))
        self.B_lat[:, 1] *= 0.25
        self.c_obs = self.rot[0]
        self.d_hid = self.rot[1]

        # For T7 World B: construct dynamics according to subcondition
        if family == "T7_CROSS_WORLD_REUSE" and role == "B":
            rb = self.rng(77)
            self.w_b = rb.uniform(-0.9, 0.9, size=3)
            self.rot_b = np.linalg.qr(rb.normal(size=(2, 2)))[0]
            if subcondition == "SHARED_FULL":
                pass  # exact same A_lat, B_lat, c_obs, d_hid; new readout w_b!
            elif subcondition == "SHARED_PARTIAL":
                # Keep mode 0 dynamics, replace mode 1 with independent damping + drive
                self.A_lat = self.A_lat.copy()
                self.A_lat[1, 0] = 0.0
                self.A_lat[1, 1] = float(rb.uniform(-0.85, -0.55))
                self.B_lat = self.B_lat.copy()
                self.B_lat[1] = rb.uniform(-0.5, 0.5, size=3)
            elif subcondition == "SHIFTED_INTERFACE":
                # Same latent dynamics, rotated & rescaled sensor projection
                self.c_obs = self.rot_b[0] * 1.15
                self.d_hid = self.rot_b[1]
            elif subcondition == "UNRELATED_NO_SHARE":
                tb = float(rb.uniform(0.55, 1.10)) * (-self.sign)
                self.A_lat = 0.86 * np.array([[np.cos(tb), -np.sin(tb)], [np.sin(tb), np.cos(tb)]])
                self.B_lat = rb.uniform(-0.5, 0.5, size=(2, 3))
                self.c_obs = self.rot_b[0]
                self.d_hid = self.rot_b[1]
            else:
                raise ValueError(f"Unknown T7 subcondition {subcondition}")
        else:
            self.w_b = np.array([0.85, 0.45, 0.20])

    def rng(self, *keys):
        return np.random.default_rng(np.random.SeedSequence([self.seed, *keys]))

    def init_episode(self, ep_rng):
        o0 = ep_rng.uniform(-0.7, 0.7, size=2)
        u0 = ep_rng.uniform(-0.6, 0.6, size=2)
        latch0 = float(self.sign if ep_rng.random() > 0.5 else -self.sign)
        ep_flip = float(self.z_hidden * ep_rng.choice([-1.0, 1.0]))
        return {
            "t": 0,
            "o": o0,
            "u": u0,
            "latch": latch0,
            "energy": 0.15,
            "phase": float(ep_rng.uniform(-0.5, 0.5)),
            "amp": float(ep_rng.uniform(0.5, 0.9)),
            "act_hist": [1, 1, 1, 1],
            "ep_flip": ep_flip,
            "prev_a": 1,
        }

    def observe_and_true(self, st: dict, ep_rng):
        """Return (obs_2d, true_latent_4d_for_oracle)."""
        fam = self.family
        if fam in ("T1_MARKOV_NULL", "T2_DELAYED_EFFECT", "T3_HYSTERESIS_PATH"):
            o = st["o"].copy()
            if fam == "T1_MARKOV_NULL":
                lat = np.array([o[0], o[1], 0.0, 0.0])
            elif fam == "T2_DELAYED_EFFECT":
                lat = np.array([o[0], o[1], float(st["act_hist"][-self.delay] - 1), float(st["act_hist"][-1] - 1)])
            else:
                lat = np.array([o[0], o[1], st["latch"], 0.0])
            return o, lat
        if fam in ("T4_PARTIAL_OBS_DYN", "T7_CROSS_WORLD_REUSE"):
            u = st["u"]
            proj = float(self.c_obs @ u)
            o = np.array([proj, 0.50 * proj + 0.35 * (st["prev_a"] - 1)]) + ep_rng.normal(0.0, 0.045, size=2)
            lat = np.array([u[0], u[1], float(self.c_obs @ u), float(self.d_hid @ u)])
            return o, lat
        if fam == "T5_SWITCHING_OSCILLATOR":
            p = st["amp"] * np.sin(st["phase"])
            q = st["amp"] * np.cos(st["phase"])
            reg = -1.0 if st["energy"] > 0.72 else 1.0
            o = np.array([p, 0.45 * p + 0.30 * (st["prev_a"] - 1)]) + ep_rng.normal(0.0, 0.045, size=2)
            lat = np.array([p, q, st["energy"], reg])
            return o, lat
        if fam == "T6_UNIDENTIFIABLE_LATENT":
            o = st["o"].copy()
            lat = np.array([o[0], o[1], st["ep_flip"], 0.0])
            return o, lat
        raise ValueError(fam)

    def step_env(self, st: dict, a: int, ep_rng):
        """Advance environment by one real step and return (y_obs, y_true, next_obs, next_true_lat, next_st)."""
        a = int(a)
        o_cur, lat_cur = self.observe_and_true(st, ep_rng)
        u_obs, v_obs = o_cur @ self.rot
        fam = self.family
        ns = {
            "t": st["t"] + 1,
            "o": st["o"].copy(),
            "u": st["u"].copy(),
            "latch": st["latch"],
            "energy": st["energy"],
            "phase": st["phase"],
            "amp": st["amp"],
            "act_hist": list(st["act_hist"]) + [a],
            "ep_flip": st["ep_flip"],
            "prev_a": a,
        }

        if fam == "T1_MARKOV_NULL":
            y_true = float(0.70 * np.sin(2.2 * u_obs) + 0.45 * np.tanh(2.0 * v_obs) + 0.25 * (a - 1))
            y_obs = y_true + float(ep_rng.normal(0.0, 0.06))
            ns["o"] = np.clip(0.65 * st["o"] + self.force[a] + ep_rng.normal(0.0, 0.07, size=2), -1.2, 1.2)
        elif fam == "T2_DELAYED_EFFECT":
            a_del = st["act_hist"][-self.delay]
            y_true = float(0.40 * np.sin(2.0 * u_obs) + 0.85 * self.sign * (a_del - 1) + 0.45 * (a_del - 1) * np.tanh(2.0 * v_obs))
            y_obs = y_true + float(ep_rng.normal(0.0, 0.06))
            ns["o"] = np.clip(0.65 * st["o"] + self.force[a] + ep_rng.normal(0.0, 0.07, size=2), -1.2, 1.2)
        elif fam == "T3_HYSTERESIS_PATH":
            latch = st["latch"]
            if a == 2 and u_obs > 0.20:
                latch = 1.0
            elif a == 0 and u_obs < -0.20:
                latch = -1.0
            ns["latch"] = latch
            y_true = float(0.35 * o_cur[0] + 0.90 * latch * np.tanh(1.8 * o_cur[1] + 0.40 * (a - 1)))
            y_obs = y_true + float(ep_rng.normal(0.0, 0.06))
            ns["o"] = np.clip(0.62 * st["o"] + self.force[a] + ep_rng.normal(0.0, 0.08, size=2), -1.2, 1.2)
        elif fam in ("T4_PARTIAL_OBS_DYN", "T7_CROSS_WORLD_REUSE"):
            u = st["u"]
            c_val = float(self.c_obs @ u)
            d_val = float(self.d_hid @ u)
            if fam == "T7_CROSS_WORLD_REUSE" and self.role == "B":
                y_true = float(self.w_b[0] * d_val + self.w_b[1] * np.tanh(2.0 * c_val * d_val) + self.w_b[2] * (a - 1))
            else:
                y_true = float(0.85 * d_val + 0.45 * c_val * d_val + 0.20 * (a - 1))
            y_obs = y_true + float(ep_rng.normal(0.0, 0.06))
            u_next = np.tanh(self.A_lat @ u + self.B_lat[:, a]) + 0.14 * u + ep_rng.normal(0.0, 0.04, size=2)
            ns["u"] = np.clip(u_next, -1.5, 1.5)
        elif fam == "T5_SWITCHING_OSCILLATOR":
            p = st["amp"] * np.sin(st["phase"])
            q = st["amp"] * np.cos(st["phase"])
            reg = -1.0 if st["energy"] > 0.72 else 1.0
            y_true = float(0.85 * reg * q + 0.40 * p * (a - 1))
            y_obs = y_true + float(ep_rng.normal(0.0, 0.06))
            omega = 0.95 if reg < 0 else 0.35
            ns["phase"] = st["phase"] + omega + 0.22 * (a - 1)
            ns["amp"] = float(np.clip(0.92 * st["amp"] + 0.12 * (a == 2) - 0.06 * (a == 0) + 0.05, 0.35, 1.15))
            ns["energy"] = float(np.clip(0.86 * st["energy"] + 0.34 * (a != 1), 0.0, 1.5))
        elif fam == "T6_UNIDENTIFIABLE_LATENT":
            # Conditional mean depends ONLY on o_cur, a; symmetric trajectory-level hidden flip
            # produces identical marginal trajectory distribution across all action sequences
            mu = float(0.55 * np.sin(2.0 * u_obs) + 0.20 * (a - 1))
            y_true = mu
            y_obs = mu + st["ep_flip"] * 0.55 + float(ep_rng.normal(0.0, 0.05))
            ns["o"] = np.clip(0.65 * st["o"] + self.force[a] + ep_rng.normal(0.0, 0.07, size=2), -1.2, 1.2)
        else:
            raise ValueError(fam)

        o_next, lat_next = self.observe_and_true(ns, ep_rng)
        return y_obs, y_true, o_next, lat_next, ns

    def generate_episode(self, ep_id: int, length: int, actions=None):
        ep_rng = self.rng(200 if self.role == "A" else 300, ep_id)
        st = self.init_episode(ep_rng)
        o_cur, lat_cur = self.observe_and_true(st, ep_rng)
        steps = []
        true_y = []
        true_lat = []
        for t in range(length):
            if actions is None:
                # Diverse action regime including bursts/holds so hysteresis & oscillators are exercised
                if t % 4 == 0:
                    a = int(ep_rng.integers(3))
                elif ep_rng.random() < 0.45:
                    a = st["prev_a"]
                else:
                    a = int(ep_rng.integers(3))
            else:
                a = int(actions[t])
            y_obs, y_t, o_next, lat_next, st = self.step_env(st, a, ep_rng)
            steps.append({"t": t, "o": o_cur.tolist(), "prev_a": int(st["act_hist"][-2]), "a": a, "y": float(y_obs), "o_next": o_next.tolist()})
            true_y.append(float(y_t))
            true_lat.append(lat_cur.tolist())
            o_cur, lat_cur = o_next, lat_next
        return steps, true_y, true_lat


class AuxScopeWorld:
    """Self-contained auxiliary scope & active boundary probing world (Section 11)."""

    def __init__(self, seed: int):
        self.seed = int(seed)
        r = np.random.default_rng(np.random.SeedSequence([self.seed, 901]))
        self.rot = np.linalg.qr(r.normal(size=(2, 2)))[0]
        self.sign = 1 if r.random() > 0.5 else -1
        # True Stage-A expansion boundary in D is randomly either 0.65 (expanded) or 0.25 (shrunk)
        self.true_bound = float(r.choice([0.65, 0.25]))

    def law_a(self, x, a):
        u, v = np.asarray(x) @ self.rot
        return float(0.70 * np.tanh(2.2 * u + 0.25 * a) + 0.35 * np.sin(2.5 * v))

    def law_c(self, x, a):
        u, v = np.asarray(x) @ self.rot
        return float(-0.72 * self.law_a(x, a) + 0.25 * self.sign * v)

    def truth_d(self, x, a):
        return self.law_a(x, a) if x[0] <= self.true_bound else self.law_c(x, a)

    def sample_stage_a(self, n: int):
        r = np.random.default_rng(np.random.SeedSequence([self.seed, 902]))
        rows = []
        while len(rows) < n:
            x = r.uniform(-1.0, 1.0, 2)
            a = int(r.integers(3))
            if x[0] > 0.44 or a == 2:
                continue
            rows.append({"x": x.tolist(), "a": a, "y": float(self.law_a(x, a) + r.normal(0.0, 0.06))})
        return rows

    def sample_stage_c(self, n: int):
        r = np.random.default_rng(np.random.SeedSequence([self.seed, 903]))
        rows = []
        for _ in range(n):
            x = r.uniform(-1.0, 1.0, 2)
            a = int(r.integers(3))
            rows.append({"x": x.tolist(), "a": a, "y": float(self.law_c(x, a) + r.normal(0.0, 0.06))})
        return rows

    def menu_d(self):
        r = np.random.default_rng(np.random.SeedSequence([self.seed, 904]))
        xs = r.uniform(-1.0, 1.0, (45, 2))
        return [{"id": i, "x": xs[i].tolist(), "a": int(i % 3)} for i in range(45)]

    def query_d(self, q_id: int):
        m = self.menu_d()[q_id]
        r = np.random.default_rng(np.random.SeedSequence([self.seed, 905, q_id]))
        return {"x": m["x"], "a": m["a"], "y": float(self.truth_d(m["x"], m["a"]) + r.normal(0.0, 0.06))}

    def hold_d(self, n: int = 120):
        r = np.random.default_rng(np.random.SeedSequence([self.seed, 906]))
        xs = r.uniform(-1.05, 1.05, (n, 2))
        return [{"x": xs[i].tolist(), "a": int(i % 3)} for i in range(n)]


class Server:
    def __init__(self):
        self.world = None
        self.world_b = None
        self.aux = None
        self.hold_eps = []
        self.hold_true_y = []
        self.hold_true_lat = []
        self.train_true_lat = []
        self.active_ep = {}
        self.counts = {"episodes_generated": 0, "interactive_steps": 0, "scores": 0, "aux_queries": 0}

    def _get_w(self, role="A"):
        return self.world_b if role == "B" else self.world

    def dispatch(self, r):
        op = r["op"]
        if op == "open_temporal":
            fam = r["family"]
            seed = int(r["seed"])
            sub = r.get("subcondition")
            self.world = TemporalWorld(fam, seed, subcondition=sub, role="A")
            if fam == "T7_CROSS_WORLD_REUSE":
                self.world_b = TemporalWorld(fam, seed, subcondition=sub, role="B")
            else:
                self.world_b = None
            return {"obs_dim": 2, "actions": [0, 1, 2], "output_dim": 1}

        if op == "open_aux":
            self.aux = AuxScopeWorld(int(r["seed"]))
            return {"obs_dim": 2, "actions": [0, 1, 2]}

        if op == "aux_init":
            return {
                "stage_a": self.aux.sample_stage_a(r["n_a"]),
                "stage_c": self.aux.sample_stage_c(r["n_c"]),
                "menu": self.aux.menu_d(),
                "hold": self.aux.hold_d(r.get("n_hold", 120)),
            }
        if op == "aux_query":
            self.counts["aux_queries"] += 1
            return {"row": self.aux.query_d(int(r["id"]))}
        if op == "aux_score":
            self.counts["scores"] += 1
            hold = self.aux.hold_d(len(r["predict"]))
            truth = np.asarray([self.aux.truth_d(h["x"], h["a"]) for h in hold], dtype=float)
            p = np.asarray(r["predict"], dtype=float)
            sq = (p - truth) ** 2
            in_a = np.asarray([h["x"][0] <= 0.44 and h["a"] != 2 for h in hold])
            bnd = np.asarray([0.20 <= h["x"][0] <= 0.70 for h in hold])
            out_c = np.asarray([h["x"][0] > 0.70 for h in hold])
            return {
                "mse": float(sq.mean()),
                "in_a_mse": float(sq[in_a].mean()) if in_a.any() else None,
                "boundary_zone_mse": float(sq[bnd].mean()) if bnd.any() else None,
                "outer_c_mse": float(sq[out_c].mean()) if out_c.any() else None,
            }

        w = self._get_w(r.get("role", "A"))
        if op == "passive_episodes":
            eps = []
            self.train_true_lat = []
            for k in range(r["n_episodes"]):
                ep, _, lats = w.generate_episode(r.get("offset", 0) + k, r["length"])
                eps.append(ep)
                self.train_true_lat.append(lats)
                self.counts["episodes_generated"] += 1
            return {"episodes": eps}

        if op == "holdout_episodes":
            eps = []
            self.hold_eps = []
            self.hold_true_y = []
            self.hold_true_lat = []
            for k in range(r["n_episodes"]):
                ep, ty, tl = w.generate_episode(1000 + k, r["length"])
                # Strip y from inputs given to learner; keep o, prev_a, a for roll-forward prediction!
                inp = [{"t": s["t"], "o": s["o"], "prev_a": s["prev_a"], "a": s["a"]} for s in ep]
                eps.append(inp)
                self.hold_eps.append(ep)
                self.hold_true_y.append(ty)
                self.hold_true_lat.append(tl)
            return {"episodes": eps}

        if op == "score_temporal":
            self.counts["scores"] += 1
            pred = np.asarray(r["predict"], dtype=float)  # shape (n_ep, T)
            truth = np.asarray(self.hold_true_y, dtype=float)
            assert pred.shape == truth.shape
            sq = (pred - truth) ** 2
            # Also split early (t<4) vs late (t>=4) steps where latent history accumulates
            return {
                "mse": float(sq.mean()),
                "early_mse": float(sq[:, :4].mean()),
                "late_mse": float(sq[:, 4:].mean()),
                "per_episode_mse": sq.mean(axis=1).tolist(),
            }

        if op == "oracle_state_diagnostic":
            # Evaluator-only diagnostic: Ridge regression on true hidden latent state + action
            X_tr, y_tr = [], []
            for k in range(r["n_train"]):
                ep, _, lats = w.generate_episode(r.get("offset", 0) + k, r["length"])
                for s, lt in zip(ep, lats):
                    ah = np.eye(3)[s["a"]]
                    f = np.concatenate([[1.0], lt, ah, np.outer(lt, ah).ravel(), np.tanh(2.0 * np.asarray(lt))])
                    X_tr.append(f)
                    y_tr.append(s["y"])
            X_tr = np.asarray(X_tr, dtype=float)
            y_tr = np.asarray(y_tr, dtype=float)
            coef = np.linalg.solve(X_tr.T @ X_tr + np.eye(X_tr.shape[1]) * 0.25, X_tr.T @ y_tr)
            preds = []
            for ep, lats in zip(self.hold_eps, self.hold_true_lat):
                ep_p = []
                for s, lt in zip(ep, lats):
                    ah = np.eye(3)[s["a"]]
                    f = np.concatenate([[1.0], lt, ah, np.outer(lt, ah).ravel(), np.tanh(2.0 * np.asarray(lt))])
                    ep_p.append(float(f @ coef))
                preds.append(ep_p)
            sq = (np.asarray(preds) - np.asarray(self.hold_true_y)) ** 2
            return {"mse": float(sq.mean()), "late_mse": float(sq[:, 4:].mean()), "evaluator_only": True}

        if op == "ep_start":
            eid = r["id"]
            ep_rng = w.rng(500 + int(r.get("stream", 0)), int(r["ep_idx"]))
            st = w.init_episode(ep_rng)
            o0, _ = w.observe_and_true(st, ep_rng)
            self.active_ep[eid] = [st, ep_rng, o0, 0]
            return {"o": o0.tolist(), "prev_a": 1}

        if op == "ep_step":
            eid = r["id"]
            st, ep_rng, o_cur, step_i = self.active_ep[eid]
            a = int(r["a"])
            y_obs, y_t, o_next, _, ns = w.step_env(st, a, ep_rng)
            self.active_ep[eid] = [ns, ep_rng, o_next, step_i + 1]
            self.counts["interactive_steps"] += 1
            return {"y": float(y_obs), "o_next": o_next.tolist(), "a": a, "t": step_i}

        if op == "ep_end":
            self.active_ep.pop(r["id"])
            return {"closed": True}

        if op == "plan_eval":
            # Evaluate closed-loop action sequence on fixed goal targets y_target in continuous rollout
            g_idx = int(r["goal_idx"])
            target = float([-0.60, -0.20, 0.20, 0.60][g_idx % 4])
            acts = [int(a) for a in r["actions"]]
            # Run chosen sequence
            ep_rng = w.rng(800, g_idx)
            st = w.init_episode(ep_rng)
            cost = 0.0
            for a in acts:
                y_obs, _, _, _, st = w.step_env(st, a, ep_rng)
                cost += (y_obs - target) ** 2 + 0.02 * (a != 1)
            # Compute oracle best action sequence of length H on same initial seed
            best_c = np.inf
            for seq in product(range(3), repeat=len(acts)):
                rr = w.rng(800, g_idx)
                s2 = w.init_episode(rr)
                c2 = 0.0
                for a in seq:
                    yo, _, _, _, s2 = w.step_env(s2, a, rr)
                    c2 += (yo - target) ** 2 + 0.02 * (a != 1)
                if c2 < best_c:
                    best_c = c2
            return {"cost": float(cost), "oracle_cost": float(best_c), "regret": float(cost - best_c), "target": target}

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
