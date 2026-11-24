"""Separate-process Learner & Evaluator role workers with strict path & import isolation.

Learner role subprocesses receive ONLY the learner-side vendored tree (no evaluator or
world-law modules exist on sys.path). Evaluator role subprocesses hold the private
world laws and HMAC signing key, and sign evaluation receipts only after receiving
a pre-prediction lock digest.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import numpy as np
import psutil

PACKAGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_ROOT.parent
VENDOR_ROOT = PACKAGE_ROOT / "vendor"


def encode(value: Any) -> bytes:
    """Canonical ASCII JSON bytes identical to wdg01a.common.encode."""
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("ascii")


class RoleProcess:
    """Bounded JSONL IPC handle for an isolated role subprocess."""

    def __init__(self, proc: subprocess.Popen[bytes]) -> None:
        self.proc = proc
        self.pid = proc.pid

    def call(self, op: str, **payload: Any) -> dict[str, Any]:
        req = {"op": op, **payload}
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(encode(req) + b"\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            err = ""
            if self.proc.stderr is not None:
                err = self.proc.stderr.read().decode("utf-8", errors="replace")[:1600]
            raise RuntimeError(f"Role subprocess exited unexpectedly during op={op!r}: {err}")
        resp = json.loads(line)
        if not resp.get("ok"):
            raise RuntimeError(f"Role error ({resp.get('error_type')}): {resp.get('error')}")
        return resp["result"]


@contextmanager
def launch_role_worker(role: str, *, extra_env: dict[str, str] | None = None):
    """Launch an isolated Python subprocess for a specific role.

    Allowed roles:
      - p18_learner
      - p18_evaluator
      - track_b_learner
      - track_b_evaluator
    """
    if role not in ("p18_learner", "p18_evaluator", "track_b_learner", "track_b_evaluator"):
        raise ValueError(f"Unknown role: {role!r}")

    env = {
        "SYSTEMROOT": os.environ.get("SYSTEMROOT", r"C:\Windows"),
        "WINDIR": os.environ.get("WINDIR", r"C:\Windows"),
        "TEMP": os.environ.get("TEMP", r"C:\Temp"),
        "TMP": os.environ.get("TMP", r"C:\Temp"),
        "USERNAME": os.environ.get("USERNAME", "isolated_worker"),
        "USERPROFILE": os.environ.get("USERPROFILE", r"C:\Temp"),
        "PATH": os.environ.get("PATH", ""),
        "PYTHONHASHSEED": "0",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    }
    if extra_env:
        env.update(extra_env)

    script = str(PACKAGE_ROOT / "role_workers.py")
    # -I = isolated mode (ignores user site & PYTHONPATH); -B = no .pyc writes; -u = unbuffered
    proc = subprocess.Popen(
        [sys.executable, "-IBu", script, role],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        cwd=str(PACKAGE_ROOT),
    )
    try:
        yield RoleProcess(proc)
    finally:
        if proc.stdin is not None and not proc.stdin.closed:
            try:
                proc.stdin.write(encode({"op": "quit"}) + b"\n")
                proc.stdin.flush()
                proc.stdin.close()
            except Exception:
                pass
        try:
            proc.wait(timeout=4)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        if proc.stdout is not None:
            proc.stdout.close()
        if proc.stderr is not None:
            proc.stderr.close()


def _role_metrics() -> dict[str, Any]:
    return {
        "pid": os.getpid(),
        "cpu_seconds": time.process_time(),
        "rss_bytes": int(psutil.Process().memory_info().rss),
    }


def _run_p18_learner_loop() -> None:
    # Restrict sys.path strictly to REPO_ROOT (for wdg_multicore/wdg01a) and P18 learner vendor ONLY.
    # NEVER add p18_h004_eval!
    sys.path.insert(0, str(REPO_ROOT))
    sys.path.insert(0, str(VENDOR_ROOT / "p18_h004"))

    from wdg_multicore.contract import ObservationEnvelope
    from wdg_multicore.isolation import assert_learner_process_isolated, install_learner_import_guard
    from wdg_multicore.p18_adapter import P18H004Adapter, default_p18_prior_manifest

    install_learner_import_guard()
    isolation_report = assert_learner_process_isolated()
    adapter: P18H004Adapter | None = None

    for raw in sys.stdin.buffer:
        req = json.loads(raw)
        op = req.pop("op")
        if op == "quit":
            return
        try:
            if op == "audit_isolation":
                res = assert_learner_process_isolated()
            elif op == "probe_forbidden_import":
                import importlib
                importlib.import_module(req["module"])
                res = {"imported": True}
            elif op == "init":
                arm = req["arm"]
                recipe = req.get("recipe")
                adapter = P18H004Adapter(arm=arm, recipe=recipe)
                manifest = default_p18_prior_manifest(arm=arm, recipe=recipe)
                res = {
                    **adapter.initialize(manifest, int(req["seed"])),
                    "isolation": isolation_report,
                    "role_metrics": _role_metrics(),
                }
            elif op == "observe":
                assert adapter is not None
                env = ObservationEnvelope(step=int(req["step"]), payload=req["payload"])
                res = adapter.observe(env)
            elif op == "propose_question":
                assert adapter is not None
                res = adapter.propose_question(req.get("context"))
            elif op == "choose_intervention":
                assert adapter is not None
                res = adapter.choose_intervention(req.get("context", {}), int(req.get("action_budget", 1)))
            elif op == "predict":
                assert adapter is not None
                res = adapter.predict_before_observation(req["context"])
            elif op == "update":
                assert adapter is not None
                res = adapter.update_from_evidence(req["feedback"])
            elif op == "knowledge":
                assert adapter is not None
                res = adapter.export_knowledge_revision()
            elif op == "provenance":
                assert adapter is not None
                res = adapter.export_provenance_trace()
            elif op == "save_checkpoint":
                assert adapter is not None
                res = adapter.save_checkpoint(Path(req["path"]), mode=req.get("mode", "adapter_full"))
            elif op == "load_checkpoint":
                assert adapter is not None
                res = adapter.load_checkpoint(Path(req["path"]), mode=req.get("mode", "adapter_full"))
            elif op == "receipt":
                assert adapter is not None
                res = {**adapter.resource_receipt(), "role_metrics": _role_metrics()}
            else:
                raise ValueError(f"Unknown p18_learner op: {op!r}")
            # Re-verify isolation after every operation
            assert_learner_process_isolated()
            sys.stdout.buffer.write(encode({"ok": True, "result": res}) + b"\n")
            sys.stdout.buffer.flush()
        except Exception as exc:
            sys.stdout.buffer.write(
                encode({"ok": False, "error_type": type(exc).__name__, "error": str(exc)}) + b"\n"
            )
            sys.stdout.buffer.flush()


def _run_p18_evaluator_loop() -> None:
    sys.path.insert(0, str(REPO_ROOT))
    sys.path.insert(0, str(VENDOR_ROOT / "p18_h004_eval"))

    from p18_open_concept_h004.world import World
    from wdg_multicore.contract import canonical_digest, file_sha256
    from wdg_multicore.isolation import sign_evaluator_receipt, utc_now_iso

    eval_files = {
        "world.py": file_sha256(VENDOR_ROOT / "p18_h004_eval/p18_open_concept_h004/world.py"),
        "evaluator.py": file_sha256(VENDOR_ROOT / "p18_h004_eval/p18_open_concept_h004/evaluator.py"),
        "role_workers.py": file_sha256(PACKAGE_ROOT / "role_workers.py"),
    }
    evaluator_sha = canonical_digest(eval_files)
    key_hex = os.environ.get("WDG_EVAL_HMAC_KEY_HEX", "")
    receipt_key = bytes.fromhex(key_hex) if key_hex else b""

    world = None
    world_seal = None
    cfg = None
    step = 0
    trace: list[list[int]] = []

    for raw in sys.stdin.buffer:
        req = json.loads(raw)
        op = req.pop("op")
        if op == "quit":
            return
        try:
            if op == "open":
                cfg = dict(req["config"])
                world = World(int(req["seed"]), str(req["family"]), str(req["variant"]), cfg)
                world_seal = canonical_digest({
                    "track": "P18_H004",
                    "seed": int(req["seed"]),
                    "family": str(req["family"]),
                    "variant": str(req["variant"]),
                    "config": cfg,
                })
                step = 0
                trace = []
                res = {
                    "world_seal": world_seal,
                    "evaluator_sha256": evaluator_sha,
                    "evaluator_pid": os.getpid(),
                    "initial_rows": world.train_rows(),
                    "holdout_x": world.sensors(world.holdout).tolist(),
                    "goal_contexts": world.goal_observations().tolist(),
                    "goal_threshold": 0.20,
                }
            elif op == "menu":
                assert world is not None and cfg is not None
                if step >= cfg["menus"]:
                    res = None
                else:
                    res = {
                        "step": step,
                        "observations": world.sensors(world.pools[step]).tolist(),
                    }
            elif op == "act":
                assert world is not None and cfg is not None
                idx = int(req["candidate_idx"])
                act = int(req["action"])
                if not (0 <= idx < cfg["candidates"]) or act not in (0, 1):
                    raise ValueError("Invalid P18 action or candidate index")
                y = world.query(step, idx, act)
                trace.append([step, idx, act])
                step += 1
                res = {"y": float(y), "step": step - 1, "trace_sha256": canonical_digest(trace)}
            elif op == "score":
                assert world is not None and world_seal is not None
                lock = req["lock"]
                lock_sha = req["lock_sha256"]
                attempt = req["attempt"]
                preds = lock["prediction"]["predictions"]
                truth = world.mean_obs_order(world.holdout)
                high = world.in_high(world.holdout)
                metrics = {}
                for label, arr in preds["holdout"].items():
                    err = (np.asarray(arr, dtype=np.float64) - truth) ** 2
                    metrics[label] = {
                        "mse": float(err.mean()),
                        "clean_mse": float(err[~high].mean()),
                        "high_mse": float(err[high].mean()) if high.any() else None,
                    }
                goal_eval = {}
                for label, plan in preds.get("goal_plans", {}).items():
                    g = world.goal_outcomes(plan, 0.20)
                    goal_eval[label] = {
                        "success_rate": float(np.mean(g["success"])),
                        "mean_regret": float(g["mean_regret"]),
                    }
                result_body = {
                    "lock_sha256": lock_sha,
                    "attempt": attempt,
                    "world_seal": world_seal,
                    "evaluator_sha256": evaluator_sha,
                    "evaluator_pid": os.getpid(),
                    "evaluated_at": utc_now_iso(),
                    "metrics": metrics,
                    "goals": goal_eval,
                    "trace_sha256": canonical_digest(trace),
                    "role_metrics": _role_metrics(),
                }
                res = sign_evaluator_receipt(result_body, receipt_key)
            else:
                raise ValueError(f"Unknown p18_evaluator op: {op!r}")
            sys.stdout.buffer.write(encode({"ok": True, "result": res}) + b"\n")
            sys.stdout.buffer.flush()
        except Exception as exc:
            sys.stdout.buffer.write(
                encode({"ok": False, "error_type": type(exc).__name__, "error": str(exc)}) + b"\n"
            )
            sys.stdout.buffer.flush()


def _run_track_b_learner_loop() -> None:
    sys.path.insert(0, str(REPO_ROOT))
    sys.path.insert(0, str(VENDOR_ROOT / "track_b_v1010"))

    from wdg_multicore.contract import ObservationEnvelope
    from wdg_multicore.isolation import assert_learner_process_isolated, install_learner_import_guard
    from wdg_multicore.track_b_adapter import TrackBV1010Adapter, default_track_b_prior_manifest

    install_learner_import_guard()
    isolation_report = assert_learner_process_isolated()
    adapter: TrackBV1010Adapter | None = None

    for raw in sys.stdin.buffer:
        req = json.loads(raw)
        op = req.pop("op")
        if op == "quit":
            return
        try:
            if op == "audit_isolation":
                res = assert_learner_process_isolated()
            elif op == "probe_forbidden_import":
                import importlib
                importlib.import_module(req["module"])
                res = {"imported": True}
            elif op == "init":
                kind = req.get("learner_kind", "v101_learner")
                cond = req.get("condition", "growth")
                adapter = TrackBV1010Adapter(learner_kind=kind, condition=cond)
                manifest = default_track_b_prior_manifest(learner_kind=kind, condition=cond)
                res = {
                    **adapter.initialize(manifest, int(req["seed"])),
                    "isolation": isolation_report,
                    "role_metrics": _role_metrics(),
                }
            elif op == "observe":
                assert adapter is not None
                env = ObservationEnvelope(step=int(req["step"]), payload=req["payload"])
                res = adapter.observe(env)
            elif op == "propose_question":
                assert adapter is not None
                res = adapter.propose_question(req.get("context"))
            elif op == "choose_intervention":
                assert adapter is not None
                res = adapter.choose_intervention(req["context"], int(req.get("action_budget", 1)))
            elif op == "predict":
                assert adapter is not None
                res = adapter.predict_before_observation(req["context"])
            elif op == "snapshot":
                assert adapter is not None
                res = adapter.take_native_snapshot(req.get("step"))
            elif op == "knowledge":
                assert adapter is not None
                res = adapter.export_knowledge_revision()
            elif op == "provenance":
                assert adapter is not None
                res = adapter.export_provenance_trace()
            elif op == "save_checkpoint":
                assert adapter is not None
                res = adapter.save_checkpoint(Path(req["path"]), mode=req.get("mode", "adapter_full"))
            elif op == "load_checkpoint":
                assert adapter is not None
                res = adapter.load_checkpoint(Path(req["path"]), mode=req.get("mode", "adapter_full"))
            elif op == "receipt":
                assert adapter is not None
                res = {**adapter.resource_receipt(), "role_metrics": _role_metrics()}
            else:
                raise ValueError(f"Unknown track_b_learner op: {op!r}")
            assert_learner_process_isolated()
            sys.stdout.buffer.write(encode({"ok": True, "result": res}) + b"\n")
            sys.stdout.buffer.flush()
        except Exception as exc:
            sys.stdout.buffer.write(
                encode({"ok": False, "error_type": type(exc).__name__, "error": str(exc)}) + b"\n"
            )
            sys.stdout.buffer.flush()


def _run_track_b_evaluator_loop() -> None:
    sys.path.insert(0, str(REPO_ROOT))
    sys.path.insert(0, str(VENDOR_ROOT / "track_b_v1010_eval"))

    from track_b_v101.worlds import BlindWorld, BlindWorldSpec
    from tools.v1010_world import CrossAxisDynamicsSpec, CrossAxisDynamicsWorld
    from wdg_multicore.contract import canonical_digest, file_sha256
    from wdg_multicore.isolation import sign_evaluator_receipt, utc_now_iso

    eval_files = {
        "worlds.py": file_sha256(VENDOR_ROOT / "track_b_v1010_eval/track_b_v101/worlds.py"),
        "v1010_world.py": file_sha256(VENDOR_ROOT / "track_b_v1010_eval/tools/v1010_world.py"),
        "role_workers.py": file_sha256(PACKAGE_ROOT / "role_workers.py"),
    }
    evaluator_sha = canonical_digest(eval_files)
    key_hex = os.environ.get("WDG_EVAL_HMAC_KEY_HEX", "")
    receipt_key = bytes.fromhex(key_hex) if key_hex else b""

    spec = None
    world_type = "blind"
    null_world = False
    world_seal = None
    holdout_cases: list[dict[str, Any]] = []

    def _make_world(kind: str, seed: int):
        if world_type == "cross_axis":
            return CrossAxisDynamicsWorld(kind, seed, spec=spec, null_world=null_world)
        return BlindWorld(kind, seed, spec=spec)

    for raw in sys.stdin.buffer:
        req = json.loads(raw)
        op = req.pop("op")
        if op == "quit":
            return
        try:
            if op == "open":
                world_type = str(req.get("world_type", "blind"))
                null_world = bool(req.get("null_world", False))
                seed = int(req["seed"])
                if world_type == "cross_axis":
                    strength = str(req.get("strength", "E2"))
                    spec = CrossAxisDynamicsSpec(seed, regime=strength)
                else:
                    spec = BlindWorldSpec(seed)
                world_seal = canonical_digest({
                    "track": "TRACK_B_V0_10_10",
                    "world_type": world_type,
                    "null_world": null_world,
                    "seed": seed,
                    "strength": req.get("strength"),
                })
                # Generate deterministic holdout rollout cases (never revealed truth before scoring)
                rng = np.random.default_rng(seed + 50501)
                holdout_cases = []
                for idx in range(int(req.get("holdout_count", 8))):
                    w = _make_world(str(req.get("holdout_kind", "ABC")), seed + 7000 + idx)
                    start = w.reset()
                    horizon = int(req.get("holdout_horizon", 3))
                    seq = rng.integers(5, size=horizon).tolist()
                    cur = start.copy()
                    for a in seq:
                        cur = w.step(int(a))
                    holdout_cases.append({
                        "case_id": f"h{idx:02d}",
                        "start_obs": start.tolist(),
                        "sequence": seq,
                        "true_terminal": cur.tolist(),
                    })
                res = {
                    "world_seal": world_seal,
                    "evaluator_sha256": evaluator_sha,
                    "evaluator_pid": os.getpid(),
                    "holdout_public": [
                        {"case_id": c["case_id"], "start_obs": c["start_obs"], "sequence": c["sequence"]}
                        for c in holdout_cases
                    ],
                }
            elif op == "collect_episode":
                assert spec is not None
                kind = str(req["kind"])
                ep_seed = int(req["ep_seed"])
                ep_idx = int(req["index"])
                length = int(req.get("length", 12))
                w = _make_world(kind, ep_seed)
                start = w.reset()
                rng = np.random.default_rng(ep_seed + 97)
                actions = rng.integers(5, size=length).tolist()
                outcomes = [w.step(int(a)).tolist() for a in actions]
                res = {
                    "identity": f"ep/{ep_idx:04d}",
                    "start_obs": start.tolist(),
                    "actions": actions,
                    "outcomes": outcomes,
                }
            elif op == "execute_plan":
                assert spec is not None
                kind = str(req.get("kind", "ABC"))
                reset_seed = int(req["reset_seed"])
                actions = [int(a) for a in req["actions"]]
                axis = int(req["axis"])
                goal = float(req["goal"])
                tol = float(req.get("tolerance", 0.12))
                w = _make_world(kind, reset_seed)
                start = w.reset()
                traj = [w.step(a).tolist() for a in actions]
                err = float(abs(traj[-1][axis] - goal))
                res = {
                    "start_obs": start.tolist(),
                    "actions": actions,
                    "trajectory": traj,
                    "terminal_state": traj[-1],
                    "terminal_goal_error": err,
                    "success": bool(err <= tol),
                }
            elif op == "score":
                assert spec is not None and world_seal is not None
                lock = req["lock"]
                lock_sha = req["lock_sha256"]
                attempt = req["attempt"]
                preds = lock["prediction"]["predictions"]
                pred_map = preds["holdout_terminals"]
                sq_errs = []
                for case in holdout_cases:
                    cid = case["case_id"]
                    p_vec = np.asarray(pred_map[cid], dtype=np.float64)
                    t_vec = np.asarray(case["true_terminal"], dtype=np.float64)
                    sq_errs.append(float(np.mean((p_vec - t_vec) ** 2)))
                result_body = {
                    "lock_sha256": lock_sha,
                    "attempt": attempt,
                    "world_seal": world_seal,
                    "evaluator_sha256": evaluator_sha,
                    "evaluator_pid": os.getpid(),
                    "evaluated_at": utc_now_iso(),
                    "holdout_mse": float(np.mean(sq_errs)),
                    "per_case_mse": {c["case_id"]: e for c, e in zip(holdout_cases, sq_errs)},
                    "true_active_relation_slots": sorted(int(r["slot"]) for r in spec.relations.values()) if not null_world else [],
                    "role_metrics": _role_metrics(),
                }
                res = sign_evaluator_receipt(result_body, receipt_key)
            else:
                raise ValueError(f"Unknown track_b_evaluator op: {op!r}")
            sys.stdout.buffer.write(encode({"ok": True, "result": res}) + b"\n")
            sys.stdout.buffer.flush()
        except Exception as exc:
            sys.stdout.buffer.write(
                encode({"ok": False, "error_type": type(exc).__name__, "error": str(exc)}) + b"\n"
            )
            sys.stdout.buffer.flush()


if __name__ == "__main__":
    role_arg = sys.argv[1]
    if role_arg == "p18_learner":
        _run_p18_learner_loop()
    elif role_arg == "p18_evaluator":
        _run_p18_evaluator_loop()
    elif role_arg == "track_b_learner":
        _run_track_b_learner_loop()
    elif role_arg == "track_b_evaluator":
        _run_track_b_evaluator_loop()
    else:
        raise SystemExit(f"Unknown role: {role_arg!r}")
