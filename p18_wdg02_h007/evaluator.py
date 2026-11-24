"""Private separate-process evaluator for H007 / WDG-02.

Enforces prospective hash-bound prediction locks, 2-step composed probe sealing,
per-stage scoring against the TRUE law active at step n (fixing H006 audit item 2.4!),
non-greedy multi-step goal execution, and EVALUATOR-ONLY ORACLE_STRUCTURE diagnostics.
"""
import json
import sys
from pathlib import Path

import numpy as np

from p18_open_concept_h004.wire import file_hash
from .world import World


class Session:
    def __init__(self, args):
        self.cfg = args["config"]
        self.world = World(args["seed"], args["family"], args["stage"], self.cfg)
        self.directory = Path(args["path"]).resolve()
        self.stage = args["stage"]
        self.step = 0
        self.menus = 0
        self.probes_done = 0
        self.book = {}
        self.probe_book = {}
        self.goals = {}
        self.running_goal = None

    def entry(self):
        return {"holdout": self.world.encode(self.world.holdout).tolist()}

    def attest(self, name, expected):
        p = self.directory / name
        if file_hash(p) != expected:
            raise ValueError(f"commitment hash mismatch for {name}")
        return json.loads(p.read_bytes())

    def seal(self, n, expected):
        if n != self.step or n in self.book:
            raise ValueError("cannot backdate or duplicate forecast seal")
        payload = self.attest(f"PREDICTION_LOCKS/{self.stage}_{n:03d}.json", expected)
        if payload["n"] != n or payload["phase"] != self.stage:
            raise ValueError("prediction contract mismatch")
        self.book[n] = expected
        return expected

    def menu(self):
        if self.stage == "C" and self.step in (0, 12, 24) and self.step not in self.book:
            raise ValueError(f"missing forecast seal at step {self.step}")
        if self.step >= self.world.n_steps or self.menus != self.step:
            raise ValueError("menu already issued or budget exhausted")
        self.menus += 1
        return self.world.encode(self.world.menus[self.step]).tolist()

    def act(self, receipt):
        if self.menus != self.step + 1:
            raise ValueError("action requires an issued menu")
        payload = self.attest(f"queries/{self.stage}_{self.step:03d}.json", receipt)
        i, a = payload["selected"]
        if not 0 <= i < self.cfg["menu"] or a not in (0, 1, 2):
            raise ValueError("invalid menu action")
        w = self.world
        raw_x = w.menus[self.step, i]
        phys = int(w.actions[a])
        y = w.mean(raw_x, step=self.step)[a] + w.noise[self.step, i, phys]
        nx = w.step_dynamics(raw_x, a, y)
        self.step += 1
        return {"y": y.tolist(), "nx": w.encode(nx).tolist(), "receipt": receipt}

    def probe_start(self, probe_idx):
        if self.stage != "C" or probe_idx != self.probes_done or probe_idx >= self.cfg["composed_probes"]:
            raise ValueError("invalid composed probe index")
        return {"x0": self.world.encode(self.world.probe_starts[probe_idx]).tolist()}

    def probe_exec(self, probe_idx, receipt):
        if self.stage != "C" or probe_idx != self.probes_done:
            raise ValueError("probe sequence mismatch")
        payload = self.attest(f"probes/probe_{probe_idx:02d}.json", receipt)
        a1, a2 = payload["actions"]
        if a1 not in (0, 1, 2) or a2 not in (0, 1, 2):
            raise ValueError("invalid composed probe actions")
        out = self.world.execute_2step_probe(probe_idx, a1, a2, step=self.step)
        # Score locked competing predictions BEFORE returning outcome!
        y2 = np.asarray(out["y2"], dtype=float)
        p_struct = np.asarray(payload["pred_struct_y2"], dtype=float)
        p_static = np.asarray(payload["pred_static_y2"], dtype=float)
        self.probe_book[probe_idx] = {
            "actions": [a1, a2],
            "origin": payload.get("origin"),
            "struct_sq_err": float(np.mean((p_struct - y2) ** 2)),
            "static_sq_err": float(np.mean((p_static - y2) ** 2)),
            "pred_disagreement": float(np.mean((p_struct - p_static) ** 2)),
            "receipt": receipt,
        }
        self.probes_done += 1
        out["receipt"] = receipt
        return out

    def goal_start(self, view, index):
        if self.stage != "C" or self.cfg["target_C"] not in self.book or self.running_goal is not None:
            raise ValueError("goal requires sealed final C checkpoint")
        key = (view, index)
        if key in self.goals or not 0 <= index < self.cfg["goal_count"]:
            raise ValueError("repeated or invalid goal")
        self.running_goal = (key, self.world.goals[index].copy(), 0, 0.0, [])
        return {
            "x": self.world.encode(self.world.goals[index]).tolist(),
            "goal": index,
            "target": 0.85,
            "horizon": self.cfg["goal_horizon"],
        }

    def goal_act(self, expected):
        if self.running_goal is None:
            raise ValueError("no goal running")
        (view, index), x, t, total, trace = self.running_goal
        p = self.attest(f"goals/{view}_{index:02d}_{t:02d}.json", expected)
        action = int(p["action"])
        if action not in (0, 1, 2):
            raise ValueError("invalid goal action")
        w = self.world
        y, nx, rew = w.potential_goal(index, t, x, action)
        pot = max(w.potential_goal(index, t, x, a)[2] for a in range(3))
        trace.append({
            "action": action,
            "reward": rew,
            "one_step_regret": pot - rew,
            "commit_sha256": expected,
        })
        total += rew
        done = (total >= 0.85) or (t + 1 >= self.cfg["goal_horizon"])
        if done:
            orac = w.goal_oracle(index)
            g_ret, g_succ = w.goal_greedy_oracle(index)
            self.goals[view, index] = {
                "success": bool(total >= 0.85),
                "actions": t + 1,
                "gain": total,
                "oracle_return": orac,
                "oracle_success": bool(orac >= 0.85),
                "greedy_oracle_return": g_ret,
                "greedy_oracle_success": g_succ,
                "steps": trace,
            }
            self.running_goal = None
        else:
            self.running_goal = ((view, index), nx, t + 1, total, trace)
        return {"done": done, "reward": rew, "x": w.encode(nx).tolist(), "action_receipt": expected}

    def oracle_structure_diagnose(self):
        """EVALUATOR-ONLY diagnostic: true structural Bayes floor & lookahead vs 1-step greedy headroom.

        Strictly forbidden before target C episode is completely sealed!
        """
        if self.stage != "C" or self.step != self.world.n_steps or self.world.n_steps not in self.book or self.running_goal is not None:
            raise ValueError("oracle_structure_diagnose forbidden before target episode is sealed")
        w = self.world
        # Per-stage true oracle MSE (0.0 for fully observable exact structure; irreducible floor for W5_D!)
        stage_floors = {}
        for st in sorted(self.book):
            truth_n = w.mean(w.holdout, step=st)
            if w.family == "W5_D":
                # Best possible prediction knowing exact law on observable (z0, z1) with E[z2]=0
                z_zero2 = w.holdout.copy()
                z_zero2[:, 2] = 0.0
                oracle_pred = w.mean(z_zero2, step=st)
            else:
                oracle_pred = truth_n
            sq = (oracle_pred - truth_n) ** 2
            stage_floors[str(st)] = {
                "mse": float(sq.mean()),
                "channels": sq.mean(axis=(0, 1)).tolist(),
            }

        # Goal headroom diagnostic: 3-step exact oracle vs 1-step greedy exact oracle
        orac_succ, greedy_succ, orac_ret, greedy_ret = [], [], [], []
        for g_idx in range(self.cfg["goal_count"]):
            o_r = w.goal_oracle(g_idx)
            g_r, g_s = w.goal_greedy_oracle(g_idx)
            orac_ret.append(o_r)
            orac_succ.append(1.0 if o_r >= 0.85 else 0.0)
            greedy_ret.append(g_r)
            greedy_succ.append(1.0 if g_s else 0.0)

        a_world = World(w.seed, w.family, "A", self.cfg)
        return {
            "scope": "EVALUATOR_ONLY_ORACLE_STRUCTURE",
            "true_metadata": w.true_metadata_to(a_world),
            "stage_bayes_floors": stage_floors,
            "goal_headroom": {
                "oracle_3step_success": float(np.mean(orac_succ)),
                "oracle_1step_greedy_success": float(np.mean(greedy_succ)),
                "non_greedy_headroom_pp": float((np.mean(orac_succ) - np.mean(greedy_succ)) * 100.0),
                "oracle_3step_return": float(np.mean(orac_ret)),
                "oracle_1step_greedy_return": float(np.mean(greedy_ret)),
            },
        }

    def score(self, retained=None):
        if self.step != self.world.n_steps or self.step not in self.book or self.running_goal is not None:
            raise ValueError("outcomes require completed evaluation locks")
        w = self.world

        def metrics(pred, truth):
            arr = np.asarray(pred, dtype=float)
            sq = (arr - truth) ** 2
            return {"mse": float(sq.mean()), "channels": sq.mean(axis=(0, 1)).tolist()}

        scored = {}
        for n, receipt in self.book.items():
            payload = self.attest(f"PREDICTION_LOCKS/{self.stage}_{n:03d}.json", receipt)
            # ALWAYS score stage n against the TRUE law active at step n (H006 audit 2.4 fix!)
            truth_n = w.mean(w.holdout, step=n)
            scored[str(n)] = {k: metrics(v, truth_n) for k, v in payload["predictions"].items()}

        kept = {}
        if retained:
            p = self.attest("PREDICTION_LOCKS/retention.json", retained)
            for st_name, pred in p["predictions"].items():
                old = World(w.seed, w.family, st_name, self.cfg)
                kept[st_name] = metrics(pred, old.mean(old.holdout, step=old.n_steps))

        a_world = World(w.seed, w.family, "A", self.cfg)
        return {
            "scope": "EVALUATOR_ONLY",
            "scores": scored,
            "retention": kept,
            "probes": self.probe_book,
            "true_metadata": w.true_metadata_to(a_world),
            "goals": {v: [x for (k, _), x in self.goals.items() if k == v] for v in sorted({v for v, _ in self.goals})},
        }


def main():
    s = None
    for line in sys.stdin.buffer:
        msg = json.loads(line)
        cmd = msg.pop("op")
        if cmd == "open":
            s = Session(msg)
            out = s.entry()
        elif cmd == "quit":
            return
        else:
            handlers = {
                "seal": s.seal,
                "menu": s.menu,
                "act": s.act,
                "probe_start": s.probe_start,
                "probe_exec": s.probe_exec,
                "goal_start": s.goal_start,
                "goal_act": s.goal_act,
                "score": s.score,
                "oracle_structure_diagnose": s.oracle_structure_diagnose,
            }
            out = handlers[cmd](*msg.get("args", []))
        print(json.dumps(out, allow_nan=False, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
