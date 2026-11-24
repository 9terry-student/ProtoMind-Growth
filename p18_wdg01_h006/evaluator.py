"""Private environment, hash-bound scorer, and EVALUATOR-ONLY oracle diagnostic engine.

True mappings (M*, alpha*) NEVER leave this process until after Core has sealed all predictions
and executed all goals. ORACLE_MAP_FULL / ORACLE_MAP_BLOCK / ORACLE_SENSOR_ONLY /
ORACLE_ACTION_ONLY run strictly inside this process on frozen Core snapshots.
"""
import json
import sys
from pathlib import Path

import numpy as np

from p18_open_concept_h004.wire import file_hash
from .world import World


def _rff_features(x, weights, bias):
    x = np.asarray(x, dtype=float)
    scale = np.sqrt(2.0 / len(bias))
    wave = np.cos(x @ weights + bias) * scale
    return np.concatenate((np.ones(x.shape[:-1] + (1,)), 0.66 * x, wave), axis=-1)


def _ridge_predict(x, feat_weights, feat_bias, ridge_weights):
    phi = _rff_features(x, feat_weights, feat_bias)
    return np.einsum("...d,cad->...ac", phi, ridge_weights, optimize=True)


class Session:
    def __init__(self, args):
        self.cfg = args["config"]
        self.world = World(args["seed"], args["family"], args["stage"], self.cfg, args["source_kind"])
        self.source_kind = args["source_kind"]
        self.directory = Path(args["path"]).resolve()
        self.stage = args["stage"]
        self.step = 0
        self.menus = 0
        self.book = {}
        self.trace = []
        self.goals = {}
        self.running_goal = None

    def entry(self):
        return {"holdout": self.world.encode(self.world.holdout).tolist()}

    def attest(self, name, expected):
        p = self.directory / name
        if file_hash(p) != expected:
            raise ValueError(f"prediction commitment failed for {name}")
        return json.loads(p.read_bytes())

    def seal(self, n, expected):
        if n != self.step or n in self.book:
            raise ValueError("cannot backdate a forecast")
        payload = self.attest(f"PREDICTION_LOCKS/{self.stage}_{n:03d}.json", expected)
        if payload["n"] != n or payload["phase"] != self.stage:
            raise ValueError("prediction contract mismatch")
        self.book[n] = expected
        return expected

    def passive(self):
        if self.stage != "C" or 0 not in self.book or self.step:
            raise ValueError("passive observation before first forecast")
        w = self.world
        return {"x": w.encode(w.passive).tolist(), "observations": w.passive_noise.tolist()}

    def menu(self):
        if self.stage == "C" and self.step in (0, 12, 18) and self.step not in self.book:
            raise ValueError(f"missing forecast at required target boundary step={self.step}")
        if self.step >= self.cfg[self.stage] or self.menus != self.step:
            raise ValueError("menu already issued or budget exhausted")
        self.menus += 1
        return self.world.encode(self.world.menus[self.step]).tolist()

    def act(self, receipt):
        if self.menus != self.step + 1:
            raise ValueError("action requires an issued menu")
        payload = self.attest(f"queries/{self.stage}_{self.step:03d}.json", receipt)
        i, a = payload["selected"]
        if not 0 <= i < self.cfg["menu"] or a not in (0, 1, 2):
            raise ValueError("invalid action")
        w = self.world
        raw = w.menus[self.step, i]
        # Noise indexed by effective physical action
        if w.stage == "C" and w.cond_alias is not None and a == w.cond_alias["aliased_local"]:
            eff_a = w.cond_alias["partner_local"] if raw[0] <= w.cond_alias["threshold_z0"] else a
        else:
            eff_a = a
        phys = int(w.actions[eff_a])
        observed = w.mean(raw, self.step)[a] + w.noise[self.step, i, phys]
        self.trace.append([self.step, i, a])
        self.step += 1
        return {"y": observed.tolist(), "receipt": receipt}

    def goal_start(self, view, index):
        if self.stage != "C" or self.cfg["C"] not in self.book or self.running_goal is not None:
            raise ValueError("goal requires a sealed target checkpoint")
        key = (view, index)
        if key in self.goals or not 0 <= index < self.cfg["goal_count"]:
            raise ValueError("repeated or invalid goal")
        self.running_goal = (key, self.world.goals[index], 0, 0.0, [])
        return {
            "x": self.world.encode(self.world.goals[index]).tolist(),
            "channel": index % 2,
            "target": 0.82,
            "horizon": self.cfg["goal_horizon"],
        }

    def goal_act(self, expected):
        if self.running_goal is None:
            raise ValueError("no goal is running")
        (view, index), x, t, total, trace = self.running_goal
        p = self.attest(f"goals/{view}_{index:02d}_{t:02d}.json", expected)
        if p["goal"] != index or p["stage_step"] != t or p["x"] != self.world.encode(x).tolist():
            raise ValueError("goal state mismatch")
        action = p["action"]
        if action not in (0, 1, 2):
            raise ValueError("invalid goal action")
        w, c = self.world, index % 2
        y, nx = w.potential_goal(index, t, x, action)
        realized = float(y[c])
        potential = max(float(w.potential_goal(index, t, x, a)[0][c]) for a in range(3))
        trace.append({
            "action": action,
            "gain": realized,
            "regret_one_step": potential - realized,
            "wrong_action": bool(potential - realized > 1e-10),
            "commit_sha256": expected,
        })
        total += realized
        done = total >= 0.82 or t + 1 >= self.cfg["goal_horizon"]
        if done:
            self.goals[view, index] = {
                "success": bool(total >= 0.82),
                "actions": t + 1,
                "gain": total,
                "oracle_return": w.goal_oracle(index, c),
                "channel": c,
                "steps": trace,
            }
            self.running_goal = None
        else:
            self.running_goal = ((view, index), nx, t + 1, total, trace)
        return {"done": done, "gain": realized, "x": w.encode(nx).tolist(), "action_receipt": expected}

    def _run_internal_goals(self, predict_fn):
        """Run exact 16 multi-step replanning goals inside Evaluator for oracle diagnostics."""
        w = self.world
        results = []
        for index in range(self.cfg["goal_count"]):
            x = w.goals[index].copy()
            c = index % 2
            total = 0.0
            trace = []
            for t in range(self.cfg["goal_horizon"]):
                x_enc = w.encode(x)
                pred = predict_fn(x_enc[None, :])[0]  # (3, 2)
                action = int(np.argmax(pred[:, c]))
                y, nx = w.potential_goal(index, t, x, action)
                realized = float(y[c])
                potential = max(float(w.potential_goal(index, t, x, a)[0][c]) for a in range(3))
                trace.append({
                    "action": action,
                    "gain": realized,
                    "regret_one_step": potential - realized,
                    "wrong_action": bool(potential - realized > 1e-10),
                })
                total += realized
                if total >= 0.82 or t + 1 >= self.cfg["goal_horizon"]:
                    results.append({
                        "success": bool(total >= 0.82),
                        "actions": t + 1,
                        "gain": total,
                        "oracle_return": w.goal_oracle(index, c),
                        "channel": c,
                        "steps": trace,
                    })
                    break
                x = nx
        return results

    def oracle_diagnose(self, snapshots_by_stage):
        """EVALUATOR-ONLY diagnostic upper bound (Section 5 & 6).

        Can ONLY be called after target C episode and all Core seals are complete.
        Evaluates:
          - ORACLE_MAP_FULL: true sensor M* + true action alpha* + Core's A/B capsule + Core's C local
          - ORACLE_MAP_BLOCK: same diagnostic with A/B knowledge strictly blocked (local C only)
          - ORACLE_SENSOR_ONLY: true sensor M* + Core's learned action alpha_hat
          - ORACLE_ACTION_ONLY: Core's learned sensor M_hat + true action alpha*
          - ORACLE_RAW_CAPSULE_ONLY: pure A/B capsule via true map (zero local C blending)
        """
        if self.stage != "C" or self.step != self.cfg["C"] or self.cfg["C"] not in self.book or self.running_goal is not None:
            raise ValueError("oracle_diagnose forbidden before target episode is completely sealed")

        w = self.world
        a_world = World(w.seed, w.family, "A", self.cfg, self.source_kind)
        tmap = w.true_map_to(a_world)
        M_true = np.asarray(tmap["sensor"], dtype=float)
        alpha_true = np.asarray(tmap["actions"], dtype=int)
        x_hold_enc = w.encode(w.holdout)
        truth_final = w.mean(w.holdout, self.cfg["C"])

        def score_arr(pred):
            sq = (pred - truth_final) ** 2
            return {"mse": float(sq.mean()), "channels": sq.mean(axis=(0, 1)).tolist()}

        stage_scores = {}
        final_goals = {}
        mapping_errors = {}

        for stage_str, snap in snapshots_by_stage.items():
            n = int(stage_str)
            fw = np.asarray(snap["features"]["weights"], dtype=float)
            fb = np.asarray(snap["features"]["bias"], dtype=float)
            w_cap = np.asarray(snap["capsule"]["weights"], dtype=float)
            w_loc = np.asarray(snap["local_C"]["weights"], dtype=float)
            blend = max(0.66, 1.0 - n * 0.013)

            learned = snap.get("learned_map")
            M_hat = np.asarray(learned["sensor"], dtype=float) if learned else np.eye(3)
            alpha_hat = np.asarray(learned["actions"], dtype=int) if learned else np.array([0, 1, 2])

            def pred_combo(x_enc, M, alpha, use_source=True):
                loc = _ridge_predict(x_enc, fw, fb, w_loc)
                if not use_source:
                    return loc
                src = _ridge_predict(x_enc @ M, fw, fb, w_cap)[:, alpha, :]
                return loc + blend * (src - loc)

            def pred_pure_src(x_enc, M, alpha):
                return _ridge_predict(x_enc @ M, fw, fb, w_cap)[:, alpha, :]

            # Functional equivalence error between learned map and true map on holdout
            p_true_src = pred_pure_src(x_hold_enc, M_true, alpha_true)
            p_hat_src = pred_pure_src(x_hold_enc, M_hat, alpha_hat)
            func_equiv_mse = float(np.mean((p_hat_src - p_true_src) ** 2))
            sensor_frob_err = float(np.linalg.norm(M_hat - M_true))
            # On masked sensors, measure Frobenius error only on active sensor rows!
            if w.partial_mode == "recoverable_rank2":
                active_sensor_frob = float(np.linalg.norm(M_hat[:2, :] - M_true[:2, :]))
            elif w.partial_mode == "unrecoverable_rank1":
                active_sensor_frob = float(np.linalg.norm(M_hat[:1, :] - M_true[:1, :]))
            else:
                active_sensor_frob = sensor_frob_err

            mapping_errors[stage_str] = {
                "sensor_frob_error": sensor_frob_err,
                "active_sensor_frob_error": active_sensor_frob,
                "action_exact_match": bool(np.array_equal(alpha_hat, alpha_true)),
                "action_hamming_matches": int(np.sum(alpha_hat == alpha_true)),
                "functional_equivalence_mse": func_equiv_mse,
                "min_dist_true_to_signed_perms": tmap["min_dist_to_signed_perms"],
            }

            stage_scores[stage_str] = {
                "ORACLE_MAP_FULL": score_arr(pred_combo(x_hold_enc, M_true, alpha_true, use_source=True)),
                "ORACLE_MAP_BLOCK": score_arr(pred_combo(x_hold_enc, M_true, alpha_true, use_source=False)),
                "ORACLE_SENSOR_ONLY": score_arr(pred_combo(x_hold_enc, M_true, alpha_hat, use_source=True)),
                "ORACLE_ACTION_ONLY": score_arr(pred_combo(x_hold_enc, M_hat, alpha_true, use_source=True)),
                "ORACLE_PURE_SOURCE": score_arr(p_true_src),
            }

            if n == self.cfg["C"]:
                final_goals["ORACLE_MAP_FULL"] = self._run_internal_goals(
                    lambda xe, _M=M_true, _a=alpha_true: pred_combo(xe, _M, _a, use_source=True)
                )
                final_goals["ORACLE_MAP_BLOCK"] = self._run_internal_goals(
                    lambda xe, _M=M_true, _a=alpha_true: pred_combo(xe, _M, _a, use_source=False)
                )
                final_goals["ORACLE_SENSOR_ONLY"] = self._run_internal_goals(
                    lambda xe, _M=M_true, _a=alpha_hat: pred_combo(xe, _M, _a, use_source=True)
                )
                final_goals["ORACLE_ACTION_ONLY"] = self._run_internal_goals(
                    lambda xe, _M=M_hat, _a=alpha_true: pred_combo(xe, _M, _a, use_source=True)
                )

        return {
            "scope": "EVALUATOR_ONLY_ORACLE_DIAGNOSTIC",
            "true_mapping_to_A": tmap,
            "scores": stage_scores,
            "goals": final_goals,
            "mapping_errors": mapping_errors,
        }

    def score(self, retained=None):
        if self.step != self.cfg[self.stage] or self.step not in self.book or self.running_goal is not None:
            raise ValueError("outcomes require completed evaluation locks")
        w = self.world

        def metrics(pred, truth):
            arr = np.asarray(pred, dtype=float)
            if arr.shape != truth.shape:
                raise ValueError("unexpected forecast shape")
            sq = (arr - truth) ** 2
            return {"mse": float(sq.mean()), "channels": sq.mean(axis=(0, 1)).tolist()}

        scored = {}
        truths = {}
        for n, receipt in self.book.items():
            payload = self.attest(f"PREDICTION_LOCKS/{self.stage}_{n:03d}.json", receipt)
            eval_step = n
            if self.stage == "C" and w.family == "W4_shift":
                # Score stage n against the law active at step n
                eval_step = n
            truth = w.mean(w.holdout, eval_step)
            truths[str(n)] = truth.tolist()
            scored[str(n)] = {k: metrics(v, truth) for k, v in payload["predictions"].items()}

        kept = {}
        if retained:
            p = self.attest("PREDICTION_LOCKS/retention.json", retained)
            for stage, pred in p["predictions"].items():
                old = World(w.seed, w.family, stage, self.cfg, self.source_kind)
                kept[stage] = metrics(pred, old.mean(old.holdout))

        a_world = World(w.seed, w.family, "A", self.cfg, self.source_kind)
        b_world = World(w.seed, w.family, "B", self.cfg, self.source_kind)
        return {
            "scope": "EVALUATOR_ONLY",
            "scores": scored,
            "truth": truths,
            "retention": kept,
            "mapping_to_A": w.true_map_to(a_world),
            "mapping_to_B": w.true_map_to(b_world),
            "structural_family": w.family,
            "goals": {v: [x for (k, _), x in self.goals.items() if k == v] for v in sorted({v for v, _ in self.goals})},
            "meter": {
                "query_samples": self.step,
                "menu_reads": self.menus * self.cfg["menu"],
                "cascade_goal_actions": sum(g["actions"] for g in self.goals.values()),
            },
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
                "passive": s.passive,
                "menu": s.menu,
                "act": s.act,
                "goal_start": s.goal_start,
                "goal_act": s.goal_act,
                "score": s.score,
                "oracle_diagnose": s.oracle_diagnose,
            }
            out = handlers[cmd](*msg.get("args", []))
        print(json.dumps(out, allow_nan=False, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
