"""Separate-Process Private Evaluator for P18 H011 (Adaptive Concept Core).

Runs in a child OS subprocess via stdin/stdout JSON-RPC with append-only SHA-256 lock journal.
NEVER exposes world family, ground-truth parameters, shift times, or hidden confounders to learners.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from p18_adaptive_core_h011.world import (
    Phase1World,
    Phase2World,
    Phase3World,
    Phase4World,
    Phase5World,
)


def canonical(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode("utf-8")


def digest(obj: Any) -> str:
    return hashlib.sha256(canonical(obj)).hexdigest()


class _H011Server:
    def __init__(self) -> None:
        self.sessions: Dict[str, Any] = {}
        self.meta: Dict[str, Dict[str, Any]] = {}
        self.goals: Dict[str, Any] = {}
        self.counter = 0

    def handle(self, req: Dict[str, Any]) -> Dict[str, Any]:
        op = req["op"]
        if op == "ping":
            return {"protocol": "h011_private_eval_v1"}

        # --- Phase 1 ---
        if op == "open_p1":
            self.counter += 1
            sid = f"p1_{self.counter}"
            w = Phase1World(req["seed"], req["family"])
            self.sessions[sid] = w
            self.meta[sid] = {"holdouts": {}}
            return {"sid": sid}

        if op == "p1_stage":
            w: Phase1World = self.sessions[req["sid"]]
            rows = w.generate(req["stage"], int(req["n"]), int(req["key"]), holdout=False)
            return {"rows": rows}

        if op == "p1_holdout":
            w: Phase1World = self.sessions[req["sid"]]
            unseen = bool(req.get("unseen_interv", False))
            rows = w.generate(req["stage"], int(req["n"]), int(req["key"]), holdout=True, unseen_interv=unseen)
            hkey = f"{req['stage']}_{'interv' if unseen else 'std'}"
            self.meta[req["sid"]]["holdouts"][hkey] = rows
            return {"hkey": hkey, "inputs": [{"x": r["x"], "a": r["a"]} for r in rows]}

        if op == "p1_score":
            rows = self.meta[req["sid"]]["holdouts"][req["hkey"]]
            y_true = np.asarray([r["y"] for r in rows], dtype=float)
            xn_true = np.asarray([r["x_next"] for r in rows], dtype=float)
            y_pred = np.asarray(req["y_pred"], dtype=float)
            out_mse = float(np.mean((y_pred - y_true) ** 2))
            y0_mse = float(np.mean((y_pred[:, 0] - y_true[:, 0]) ** 2))
            trans_mse = None
            if req.get("xn_pred") is not None:
                xn_pred = np.asarray(req["xn_pred"], dtype=float)
                trans_mse = float(np.mean((xn_pred - xn_true) ** 2))
            return {"mse": out_mse, "y0_mse": y0_mse, "trans_mse": trans_mse, "n": len(rows)}

        # --- Phase 2 ---
        if op == "open_p2":
            self.counter += 1
            sid = f"p2_{self.counter}"
            w = Phase2World(req["seed"], req["family"])
            self.sessions[sid] = w
            self.meta[sid] = {"holdouts": {}}
            return {"sid": sid}

        if op == "p2_stage":
            w: Phase2World = self.sessions[req["sid"]]
            rows = w.generate(req["stage"], int(req["n"]), int(req["key"]), holdout=False)
            return {"rows": rows}

        if op == "p2_holdout":
            w: Phase2World = self.sessions[req["sid"]]
            rows = w.generate(req["stage"], int(req["n"]), int(req["key"]), holdout=True)
            hkey = str(req["stage"])
            self.meta[req["sid"]]["holdouts"][hkey] = rows
            return {"hkey": hkey, "inputs": [{"x": r["x"], "a": r["a"]} for r in rows]}

        if op == "p2_score":
            rows = self.meta[req["sid"]]["holdouts"][req["hkey"]]
            y_true = np.asarray([r["y"] for r in rows], dtype=float)
            y_pred = np.asarray(req["y_pred"], dtype=float)
            sq = (y_pred - y_true) ** 2
            return {
                "mse": float(np.mean(sq)),
                "y0_mse": float(np.mean(sq[:, 0])),
                "y1_mse": float(np.mean(sq[:, 1])),
                "n": len(rows),
            }

        # --- Phase 3 ---
        if op == "open_p3":
            self.counter += 1
            sid = f"p3_{self.counter}"
            w = Phase3World(req["seed"], req["family"])
            self.sessions[sid] = w
            self.meta[sid] = {"holdouts": {}}
            return {"sid": sid}

        if op == "p3_stage":
            w: Phase3World = self.sessions[req["sid"]]
            rows = w.generate(req["phase"], int(req["n"]), int(req["key"]), holdout=False)
            return {"rows": rows}

        if op == "p3_holdout":
            w: Phase3World = self.sessions[req["sid"]]
            rows = w.generate(req["phase"], int(req["n"]), int(req["key"]), holdout=True)
            hkey = str(req["phase"])
            self.meta[req["sid"]]["holdouts"][hkey] = rows
            return {"hkey": hkey, "inputs": [{"x": r["x"], "a": r["a"]} for r in rows]}

        if op == "p3_oracle_mask":
            # EVALUATOR_ONLY diagnostic endpoint (used strictly for ORACLE_DEP_DIAGNOSTIC comparator!)
            w: Phase3World = self.sessions[req["sid"]]
            return {"invariant_mask": w.invariant_output_mask()}

        if op == "p3_score":
            w: Phase3World = self.sessions[req["sid"]]
            rows = self.meta[req["sid"]]["holdouts"][req["hkey"]]
            y_true = np.asarray([r["y"] for r in rows], dtype=float)
            y_pred = np.asarray(req["y_pred"], dtype=float)
            sq = (y_pred - y_true) ** 2
            per_ch = [float(np.mean(sq[:, c])) for c in range(3)]
            inv_mask = np.asarray(w.invariant_output_mask(), dtype=bool)
            chg_mask = ~inv_mask
            inv_mse = float(np.mean(sq[:, inv_mask])) if np.any(inv_mask) else float(np.mean(sq))
            chg_mse = float(np.mean(sq[:, chg_mask])) if np.any(chg_mask) else float(np.mean(sq))
            return {
                "mse": float(np.mean(sq)),
                "per_channel_mse": per_ch,
                "invariant_mse": inv_mse,
                "changed_mse": chg_mse,
                "n": len(rows),
            }

        if op == "p3_goal_start":
            w: Phase3World = self.sessions[req["sid"]]
            x0, target, ch, innovs = w.goal_spec(int(req["goal_idx"]))
            gid = str(req["gid"])
            self.goals[gid] = {
                "kind": "p3", "sid": req["sid"], "x": x0, "target": target,
                "channel": ch, "innovs": innovs, "t": 0, "cost": 0.0, "phase": req["phase"]
            }
            return {"x": x0.tolist(), "target": target, "channel": ch, "horizon": 3, "action_cost": 0.025}

        if op == "p3_goal_act":
            g = self.goals[req["gid"]]
            w: Phase3World = self.sessions[g["sid"]]
            t = g["t"]
            a = int(req["a"])
            y = w.truth(g["x"], a, phase=g["phase"])
            loss = float((float(y[g["channel"]]) - g["target"]) ** 2 + 0.025 * (a != 1))
            nx = w.next_x_goal(g["x"], a, g["innovs"][t])
            g["x"] = nx
            g["t"] = t + 1
            g["cost"] += loss
            return {"x": nx.tolist(), "y": y.tolist(), "step_loss": loss, "done": g["t"] == 3}

        if op == "p3_goal_finish":
            g = self.goals.pop(req["gid"])
            return {"cost": g["cost"], "success": bool(g["cost"] / 3.0 <= 0.42)}

        # --- Phase 4 ---
        if op == "open_p4":
            self.counter += 1
            sid = f"p4_{self.counter}"
            w = Phase4World(req["seed"], req["family"])
            init_rows = w.generate_init(int(req.get("init_rows", 72)))
            menu = w.generate_menu(int(req.get("menu_size", 36)))
            ho = w.generate_holdout(int(req.get("holdout_n", 120)))
            self.sessions[sid] = w
            self.meta[sid] = {"menu": menu, "ho": ho, "q_rng": np.random.default_rng(req["seed"] * 99 + 7)}
            return {
                "sid": sid,
                "init_rows": init_rows,
                "menu": menu,
                "holdout_inputs": [{"x": r["x"], "a": r["a"]} for r in ho],
            }

        if op == "p4_query":
            w: Phase4World = self.sessions[req["sid"]]
            m = self.meta[req["sid"]]["menu"][int(req["menu_id"])]
            y = w.observe(
                np.asarray(m["x"], dtype=float),
                int(m["a"]),
                self.meta[req["sid"]]["q_rng"],
                post_shift=(w.family == "P4_NEWLY_REFUTED"),
            )
            return {"menu_id": m["menu_id"], "x": m["x"], "a": m["a"], "y": y.tolist()}

        if op == "p4_score":
            ho = self.meta[req["sid"]]["ho"]
            y_true = np.asarray([r["y_true"] for r in ho], dtype=float)
            is_unid = np.asarray([r["is_unident"] for r in ho], dtype=bool)
            y_pred = np.asarray(req["y_pred"], dtype=float)
            tot_std = np.asarray(req["total_std"], dtype=float)
            ale_std = np.asarray(req["ale_std"], dtype=float)
            epi_std = np.asarray(req["epi_std"], dtype=float)
            held = np.asarray(req["held"], dtype=bool)

            sq = np.mean((y_pred - y_true) ** 2, axis=1)
            mse_all = float(np.mean(sq))
            mse_ident = float(np.mean(sq[~is_unid])) if np.any(~is_unid) else mse_all
            mse_covered = float(np.mean(sq[~held])) if np.any(~held) else mse_all
            hold_unid = float(np.mean(held[is_unid])) if np.any(is_unid) else None
            hold_ident = float(np.mean(held[~is_unid])) if np.any(~is_unid) else 0.0

            # 90% PI coverage on identifiable points (z = 1.645)
            z_err = np.abs(y_pred[:, 0] - y_true[:, 0]) <= (1.645 * np.maximum(tot_std, 1e-4))
            cov90_ident = float(np.mean(z_err[~is_unid])) if np.any(~is_unid) else float(np.mean(z_err))

            # Risk-Coverage AUC (sort by total uncertainty ascending)
            order = np.argsort(tot_std)
            cum_risks = np.cumsum(sq[order]) / np.arange(1, len(sq) + 1)
            rc_auc = float(np.mean(cum_risks))

            return {
                "mse_all": mse_all,
                "mse_ident": mse_ident,
                "mse_covered": mse_covered,
                "hold_rate_all": float(np.mean(held)),
                "hold_rate_unident": hold_unid,
                "hold_rate_ident": hold_ident,
                "pi90_coverage_ident": cov90_ident,
                "risk_coverage_auc": rc_auc,
                "mean_ale_unident": float(np.mean(ale_std[is_unid])) if np.any(is_unid) else None,
                "mean_ale_ident": float(np.mean(ale_std[~is_unid])) if np.any(~is_unid) else float(np.mean(ale_std)),
                "mean_epi_all": float(np.mean(epi_std)),
            }

        # --- Phase 5 ---
        if op == "open_p5":
            self.counter += 1
            sid = f"p5_{self.counter}"
            w = Phase5World(req["seed"], req["family"])
            tr = w.generate(int(req.get("train_rows", 80)), 501, holdout=False)
            ho = w.generate(int(req.get("holdout_n", 100)), 502, holdout=True)
            self.sessions[sid] = w
            self.meta[sid] = {"ho": ho}
            return {
                "sid": sid,
                "train_rows": tr,
                "holdout_inputs": [{"x": r["x"], "a": r["a"]} for r in ho],
            }

        if op == "p5_score_holdout":
            ho = self.meta[req["sid"]]["ho"]
            y_true = np.asarray([r["y"] for r in ho], dtype=float)
            xn_true = np.asarray([r["x_next"] for r in ho], dtype=float)
            y_pred = np.asarray(req["y_pred"], dtype=float)
            xn_pred = np.asarray(req["xn_pred"], dtype=float)
            return {
                "pred_mse": float(np.mean((y_pred - y_true) ** 2)),
                "y0_mse": float(np.mean((y_pred[:, 0] - y_true[:, 0]) ** 2)),
                "trans_mse": float(np.mean((xn_pred - xn_true) ** 2)),
            }

        if op == "p5_goal_start":
            w: Phase5World = self.sessions[req["sid"]]
            idx = int(req["goal_idx"])
            x0, target, innovs = w.goal_spec(idx)
            gid = str(req["gid"])
            self.goals[gid] = {
                "kind": "p5", "sid": req["sid"], "idx": idx, "x": x0,
                "target": target, "innovs": innovs, "t": 0, "cost": 0.0
            }
            return {"x": x0.tolist(), "target": target, "horizon": w.HORIZON, "action_cost": w.ACTION_COST}

        if op == "p5_goal_act":
            g = self.goals[req["gid"]]
            w: Phase5World = self.sessions[g["sid"]]
            t = g["t"]
            a = int(req["a"])
            y = w.truth_y(g["x"], a)
            loss = w.step_loss(y, g["target"], a)
            nx = np.clip(w.next_x_det(g["x"], a) + g["innovs"][t], -1.6, 1.6)
            g["x"] = nx
            g["t"] = t + 1
            g["cost"] += loss
            return {"x": nx.tolist(), "y": y.tolist(), "step_loss": loss, "done": g["t"] == w.HORIZON}

        if op == "p5_goal_finish":
            g = self.goals.pop(req["gid"])
            w: Phase5World = self.sessions[g["sid"]]
            orcs = w.oracles(g["idx"])
            return {
                "cost": float(g["cost"]),
                "success": bool(g["cost"] / w.HORIZON <= w.SUCCESS_MEAN_COST),
                "clairvoyant_regret": float(g["cost"] - orcs["clairvoyant_cost"]),
                "info_feasible_regret": float(g["cost"] - orcs["info_feasible_cost"]),
                "clairvoyant_success": bool(orcs["clairvoyant_success"]),
                "info_feasible_success": bool(orcs["info_feasible_success"]),
            }

        if op == "p5_true_eval_step":
            # EVALUATOR_ONLY diagnostic: used strictly for post-hoc error decomposition (pred vs trans error)
            w: Phase5World = self.sessions[req["sid"]]
            x = np.asarray(req["x"], dtype=float)
            a = int(req["a"])
            return {"y_true": w.truth_y(x, a).tolist(), "x_next_det": w.next_x_det(x, a).tolist()}

        if op == "close_session":
            sid = req["sid"]
            self.sessions.pop(sid, None)
            self.meta.pop(sid, None)
            return {"closed": sid}

        if op == "shutdown":
            return {"shutdown": True}

        raise ValueError(f"Unknown op: {op}")


def _serve() -> None:
    srv = _H011Server()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            resp = {"ok": True, "data": srv.handle(json.loads(line))}
        except Exception as e:
            resp = {"ok": False, "error": repr(e)}
        sys.stdout.write(json.dumps(resp, allow_nan=False) + "\n")
        sys.stdout.flush()
        if resp.get("ok") and resp["data"].get("shutdown"):
            break


class PrivateEvalClient:
    """Context-managed client talking to evaluator.py in an isolated subprocess with lock journal."""

    def __init__(self, journal_path: Path | None = None):
        repo_root = str(Path(__file__).resolve().parent.parent)
        self.log = journal_path.open("ab") if journal_path is not None else None
        self.seq = 0
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "p18_adaptive_core_h011.evaluator", "--serve"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=repo_root,
            encoding="utf-8",
        )
        self.call("ping")

    def event(self, kind: str, data: Any, fsync: bool = False) -> None:
        if self.log is None:
            return
        self.log.write(canonical({"event": kind, "data": data}) + b"\n")
        self.log.flush()
        if fsync:
            os.fsync(self.log.fileno())

    def call(self, op: str, **kwargs: Any) -> Dict[str, Any]:
        req = {"op": op, **kwargs}
        self.seq += 1
        is_lock = ("score" in op) or ("goal_act" in op) or (op == "p4_query")
        self.event("lock" if is_lock else "request", {"seq": self.seq, "sha256": digest(req), "request": req}, fsync=is_lock)
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps(req, allow_nan=False) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"Evaluator subprocess exited: {err}")
        resp = json.loads(line)
        self.event("response", {"seq": self.seq, "response": resp})
        if not resp.get("ok"):
            raise RuntimeError(f"Evaluator error: {resp}")
        return resp["data"]

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                self.call("shutdown")
            except Exception:
                pass
            self.proc.wait(timeout=5)
        if self.log is not None:
            self.log.close()

    def __enter__(self) -> "PrivateEvalClient":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


if __name__ == "__main__":
    if "--serve" in sys.argv:
        _serve()
