"""Separate-Process Private Evaluator for P18 H009.

Runs as a child subprocess communicating strictly via stdin/stdout JSON-RPC.
Guarantees:
  - Core and Rivals NEVER receive `family`, ground-truth parameters, or world objects.
  - Goal specifications expose ONLY numeric `x0`, `reward_weights`, `target`, `horizon`.
  - Pre-evaluation prediction locks are hashed before ground truth MSE is computed.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from p18_wdg02_h009.world import (
    CompositionalWorldFamily,
    FailureMemoryContentWorld,
    HighFanoutSharedWorld,
)


def _sha256(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _fit_oracle_ridge(world: CompositionalWorldFamily, stage: str, rows: List[Dict[str, Any]], reg: float = 1e-3):
    X = np.array([world.oracle_features(stage, np.array(r["x"], dtype=float), int(r["a"])) for r in rows])
    Y = np.array([r["y"] for r in rows], dtype=float)
    d = X.shape[1]
    W = np.linalg.solve(X.T @ X + reg * np.eye(d), X.T @ Y)
    return W


class _EvaluatorServer:
    """In-subprocess evaluator state holding private world instances."""

    def __init__(self) -> None:
        self.sessions: Dict[str, Any] = {}
        self.session_meta: Dict[str, Dict[str, Any]] = {}
        self.counter = 0

    def handle(self, req: Dict[str, Any]) -> Dict[str, Any]:
        op = req["op"]

        if op == "ping":
            return {"ok": True, "protocol": "h009_private_eval_v1"}

        if op == "open_comp":
            self.counter += 1
            sid = f"comp_{self.counter}"
            seed = int(req["seed"])
            family = str(req["family"])
            w = CompositionalWorldFamily(seed, family)
            self.sessions[sid] = w
            self.session_meta[sid] = {"kind": "comp", "seed": seed, "family": family, "rngs": {}, "stage_rows": {}}
            return {"ok": True, "sid": sid, "dim": w.dim, "n_actions": w.n_actions, "out_dim": w.out_dim}

        if op == "comp_sample_stage":
            sid = req["sid"]
            stage = str(req["stage"])
            n_steps = int(req["n_steps"])
            w: CompositionalWorldFamily = self.sessions[sid]
            meta = self.session_meta[sid]
            rng = np.random.default_rng(w.seed * 41 + ord(stage) * 23)
            rows = []
            for t in range(n_steps):
                x = w.sample_stage_x(stage, t, rng)
                a = int(t % w.n_actions)
                y_obs, x_next = w.observe(stage, x, a, rng)
                rows.append({"t": t, "x": x.tolist(), "a": a, "y": y_obs.tolist(), "x_next": x_next.tolist()})
            meta["stage_rows"][stage] = rows
            return {"ok": True, "rows": rows}

        if op == "comp_get_holdout_inputs":
            sid = req["sid"]
            stage = str(req["stage"])
            n = int(req.get("n", 160))
            unseen_only = bool(req.get("unseen_quadrant_only", False))
            w: CompositionalWorldFamily = self.sessions[sid]
            ho = w.generate_holdout(stage, n=n, unseen_quadrant_only=unseen_only)
            key = f"{stage}_{'unseen' if unseen_only else 'all'}"
            self.session_meta[sid].setdefault("holdouts", {})[key] = ho
            # Public inputs ONLY (no y_true, no is_unident, no c1_true/c2_true!)
            pub = [{"x": r["x"], "a": r["a"]} for r in ho]
            return {"ok": True, "holdout_key": key, "inputs": pub}

        if op == "comp_score_holdout":
            sid = req["sid"]
            key = str(req["holdout_key"])
            preds = np.array(req["preds"], dtype=float)
            holds = req.get("holds", [False] * len(preds))
            ho = self.session_meta[sid]["holdouts"][key]
            y_true = np.array([r["y_true"] for r in ho], dtype=float)
            is_unident = np.array([r["is_unident"] for r in ho], dtype=bool)
            in_unseen = np.array([r["in_unseen_quadrant"] for r in ho], dtype=bool)
            holds_arr = np.array(holds, dtype=bool)

            sq_err = (preds - y_true) ** 2
            overall_mse = float(np.mean(sq_err))
            per_channel_mse = [float(np.mean(sq_err[:, k])) for k in range(y_true.shape[1])]
            ident_mask = ~is_unident
            ident_mse = float(np.mean(sq_err[ident_mask])) if np.any(ident_mask) else overall_mse
            unident_hold_rate = float(np.mean(holds_arr[is_unident])) if np.any(is_unident) else 0.0
            ident_hold_rate = float(np.mean(holds_arr[ident_mask])) if np.any(ident_mask) else 0.0
            unseen_mse = float(np.mean(sq_err[in_unseen])) if np.any(in_unseen) else None
            seen_mse = float(np.mean(sq_err[~in_unseen])) if np.any(~in_unseen) else None

            lock_digest = _sha256({"key": key, "preds": np.round(preds, 6).tolist(), "holds": [bool(h) for h in holds]})
            return {
                "ok": True,
                "mse": overall_mse,
                "ident_mse": ident_mse,
                "per_channel_mse": per_channel_mse,
                "unseen_quadrant_mse": unseen_mse,
                "seen_quadrant_mse": seen_mse,
                "hold_rate_all": float(np.mean(holds_arr)),
                "hold_rate_unident": unident_hold_rate,
                "hold_rate_ident": ident_hold_rate,
                "prediction_lock_sha256": lock_digest,
            }

        if op == "comp_oracle_eval":
            sid = req["sid"]
            stage = str(req["stage"])
            key = str(req["holdout_key"])
            w: CompositionalWorldFamily = self.sessions[sid]
            rows = self.session_meta[sid]["stage_rows"][stage]
            ho = self.session_meta[sid]["holdouts"][key]
            W = _fit_oracle_ridge(w, stage, rows)
            X_ho = np.array([w.oracle_features(stage, np.array(r["x"], dtype=float), int(r["a"])) for r in ho])
            preds = X_ho @ W
            y_true = np.array([r["y_true"] for r in ho], dtype=float)
            sq_err = (preds - y_true) ** 2
            is_unident = np.array([r["is_unident"] for r in ho], dtype=bool)
            in_unseen = np.array([r["in_unseen_quadrant"] for r in ho], dtype=bool)
            return {
                "ok": True,
                "mse": float(np.mean(sq_err)),
                "ident_mse": float(np.mean(sq_err[~is_unident])) if np.any(~is_unident) else float(np.mean(sq_err)),
                "per_channel_mse": [float(np.mean(sq_err[:, k])) for k in range(y_true.shape[1])],
                "unseen_quadrant_mse": float(np.mean(sq_err[in_unseen])) if np.any(in_unseen) else None,
                "param_count": int(W.size),
            }

        if op == "comp_get_goals":
            sid = req["sid"]
            stage = str(req["stage"])
            n_goals = int(req.get("n_goals", 8))
            horizon = int(req.get("horizon", 3))
            w: CompositionalWorldFamily = self.sessions[sid]
            goals = w.generate_goals(stage, n_goals=n_goals, horizon=horizon)
            self.session_meta[sid].setdefault("goals", {})[stage] = goals
            # Public numeric specs ONLY (NO family, NO oracle seq!)
            pub = [
                {
                    "goal_id": g["goal_id"],
                    "x0": g["x0"],
                    "reward_weights": g["reward_weights"],
                    "target": g["target"],
                    "horizon": g["horizon"],
                }
                for g in goals
            ]
            return {"ok": True, "goals": pub}

        if op == "comp_score_goals":
            sid = req["sid"]
            stage = str(req["stage"])
            seqs = req["action_seqs"]
            w: CompositionalWorldFamily = self.sessions[sid]
            goals = self.session_meta[sid]["goals"][stage]
            regrets = []
            returns = []
            if len(seqs) != len(goals):
                raise ValueError("One action sequence is required per goal")
            traces = []
            for g, seq in zip(goals, seqs):
                trace = []
                ret = w.eval_goal_sequence(
                    stage,
                    np.array(g["x0"], dtype=float),
                    [int(a) for a in seq],
                    np.array(g["reward_weights"], dtype=float),
                    float(g["target"]),
                    trace,
                )
                traces.append(trace)
                returns.append(ret)
                regrets.append(float(g["_oracle_best_return"] - ret))
            return {
                "ok": True,
                "mean_return": float(np.mean(returns)),
                "mean_regret": float(np.mean(regrets)),
                "per_goal_regret": regrets,
                "per_goal_return": returns,
                "trajectories": traces,
            }

        # --- Phase 2: High-Fanout Shared World ---
        if op == "open_fanout":
            self.counter += 1
            sid = f"fan_{self.counter}"
            seed = int(req["seed"])
            family = str(req["family"])
            K = int(req["K"])
            w = HighFanoutSharedWorld(seed, family, K)
            ds = w.generate_dataset(
                n_pre=int(req.get("n_pre", 42)),
                max_n_post=int(req.get("max_n_post", 24)),
                holdout_n=int(req.get("holdout_n", 120)),
            )
            self.sessions[sid] = w
            self.session_meta[sid] = {"kind": "fanout", "ds": ds}
            pub_ho = [{"x": r["x"], "a": r["a"]} for r in ds["holdout_rows"]]
            return {
                "ok": True,
                "sid": sid,
                "K": K,
                "pre_rows": ds["pre_rows"],
                "post_rows": ds["post_rows"],
                "holdout_inputs": pub_ho,
            }

        if op == "fanout_score":
            sid = req["sid"]
            preds = np.array(req["preds"], dtype=float)
            ds = self.session_meta[sid]["ds"]
            y_true = np.array([r["y_true"] for r in ds["holdout_rows"]], dtype=float)
            pmask = np.array(ds["private_mask"], dtype=bool)
            sq = (preds - y_true) ** 2
            overall = float(np.mean(sq))
            shifted_mse = float(np.mean(sq[:, pmask])) if np.any(pmask) else overall
            invariant_mse = float(np.mean(sq[:, ~pmask])) if np.any(~pmask) else overall
            lock = _sha256({"sid": sid, "preds": np.round(preds, 5).tolist()})
            return {
                "ok": True,
                "mse": overall,
                "private_subset_mse": shifted_mse,
                "invariant_subset_mse": invariant_mse,
                "prediction_lock_sha256": lock,
            }

        # --- Phase 3: Failure Memory Content World ---
        if op == "open_fm":
            self.counter += 1
            sid = f"fm_{self.counter}"
            seed = int(req["seed"])
            family = str(req["family"])
            w = FailureMemoryContentWorld(seed, family)
            rows_A = w.generate_stage_rows("A", int(req.get("A_steps", 36)))
            rows_C = w.generate_stage_rows("C", int(req.get("C_steps", 36)))
            menu_D = w.generate_d_menu(int(req.get("D_menu_size", 24)))
            ho_D = w.generate_d_holdout(int(req.get("holdout_n", 140)))
            rng_d = np.random.default_rng(seed * 313 + 7)
            responses_d = [w.observe("D", np.asarray(m["x"]), int(m["a"]), rng_d).tolist() for m in menu_D]
            self.sessions[sid] = w
            self.session_meta[sid] = {
                "kind": "fm",
                "menu_D": menu_D,
                "ho_D": ho_D,
                "responses_D": responses_d,
            }
            pub_menu = [{"menu_id": m["menu_id"], "x": m["x"], "a": m["a"]} for m in menu_D]
            pub_ho = [{"x": r["x"], "a": r["a"]} for r in ho_D]
            return {
                "ok": True,
                "sid": sid,
                "rows_A": rows_A,
                "rows_C": rows_C,
                "menu_D": pub_menu,
                "holdout_inputs": pub_ho,
            }

        if op == "fm_query_d":
            sid = req["sid"]
            menu_id = int(req["menu_id"])
            meta = self.session_meta[sid]
            m = meta["menu_D"][menu_id]
            y_obs = meta["responses_D"][menu_id]
            return {"ok": True, "menu_id": menu_id, "x": m["x"], "a": m["a"], "y": y_obs}

        if op == "fm_score_d":
            sid = req["sid"]
            preds = np.array(req["preds"], dtype=float)
            queried_ids = [int(i) for i in req.get("queried_ids", [])]
            meta = self.session_meta[sid]
            ho_D = meta["ho_D"]
            menu_D = meta["menu_D"]
            y_true = np.array([r["y_true"] for r in ho_D], dtype=float)
            mse = float(np.mean((preds - y_true) ** 2))
            ref_hits = sum(1 for mid in queried_ids if menu_D[mid]["_is_ref_dir"])
            distractor_hits = sum(1 for mid in queried_ids if menu_D[mid]["_group"] == "v3_distractor")
            n_q = max(1, len(queried_ids))
            lock = _sha256({"sid": sid, "preds": np.round(preds, 6).tolist(), "q": queried_ids})
            return {
                "ok": True,
                "mse": mse,
                "ref_dir_query_rate": float(ref_hits / n_q),
                "distractor_query_rate": float(distractor_hits / n_q),
                "prediction_lock_sha256": lock,
            }

        if op == "close_session":
            sid = req["sid"]
            self.sessions.pop(sid, None)
            self.session_meta.pop(sid, None)
            return {"ok": True}

        if op == "shutdown":
            return {"ok": True, "shutdown": True}

        return {"ok": False, "error": f"Unknown op: {op}"}


def _serve_stdio() -> None:
    srv = _EvaluatorServer()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        resp = srv.handle(req)
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()
        if resp.get("shutdown"):
            break


class PrivateEvaluatorClient:
    """Context-managed client talking to evaluator.py in a separate OS process."""

    def __init__(self) -> None:
        repo_root = str(Path(__file__).resolve().parent.parent)
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "p18_wdg02_h009.evaluator", "--serve"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=repo_root,
        )
        resp = self.call({"op": "ping"})
        if not resp.get("ok"):
            raise RuntimeError(f"PrivateEvaluatorClient failed to start: {resp}")

    def call(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"Evaluator subprocess terminated unexpectedly: {err}")
        resp = json.loads(line)
        if not resp.get("ok"):
            raise RuntimeError(f"Evaluator error: {resp}")
        return resp

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                self.call({"op": "shutdown"})
            except Exception:
                pass
            self.proc.wait(timeout=5)

    def __enter__(self) -> "PrivateEvaluatorClient":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


if __name__ == "__main__":
    if "--serve" in sys.argv:
        _serve_stdio()
