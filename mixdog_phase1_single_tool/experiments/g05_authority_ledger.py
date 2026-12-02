"""Persistent cumulative execution authority ledger and cost controller for G-MIXDOG-05.

Enforces hard invariants across process restarts, crashes, duplicate runs, and concurrent invocations:
- Single authoritative on-disk JSON ledger + OS-level exclusive lockfile (O_CREAT | O_EXCL).
- Authorizes and atomically persists step reservations BEFORE optimizer.step() executes.
- Counts ALL smoke, DEV, failed, and unreconciled crash steps against hard cap 320,000 steps.
- Enforces hard cumulative CPU-hour cap 0.85 CPU-h via time.process_time().
- Permanently locks path upon completion (COMPLETED_LOCKED_DO_NOT_REEXECUTE).
- Explicitly documents that 5,000 headroom steps CANNOT cover a full root rerun (12,600 steps)
  and MUST NEVER be used for hyperparameter search or exploration.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Tuple


STATE_LOCKED_PENDING = "LOCKED_PENDING_AUDIT_AND_FREEZE"
STATE_AUTHORIZED_ACTIVE = "AUTHORIZED_ACTIVE"
STATE_COMPLETED_LOCKED = "COMPLETED_LOCKED_DO_NOT_REEXECUTE"

DEFAULT_LEDGER_PATH = (
    Path(__file__).resolve().parent.parent / "records" / "G_MIXDOG_05_AUTHORITY_LEDGER.json"
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(raw)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def create_initial_locked_ledger(
    baseline_preapproval_commit: str = "69006411165115daf7498a5fdb3d02bc6838f3c4",
) -> Dict[str, Any]:
    return {
        "schema_version": "g05_authority_ledger_v1",
        "study_code": "P1ST-001",
        "path_id": "G-MIXDOG-05",
        "state": STATE_LOCKED_PENDING,
        "updated_utc": _utc_now(),
        "baseline_preapproval_commit": baseline_preapproval_commit,
        "freeze_commit_sha": None,
        "pre_execution_audit_verdict": "PENDING",
        "pre_execution_audit_note": None,
        "conditional_approval_recorded": True,
        "budget_contract": {
            "planned_smoke_steps": 12600,
            "planned_dev_steps": 302400,
            "planned_total_steps": 315000,
            "hard_total_steps_cap": 320000,
            "headroom_steps": 5000,
            "full_root_rerun_steps": 12600,
            "hard_cpu_hours_cap": 0.85,
            "torch_num_threads": 1,
            "gpu_allowed": False,
            "paid_api_allowed": False,
            "protected_seeds_allowed": False,
            "official_confirmation_allowed": False,
            "recovery_policy": (
                "All smoke, DEV, failed, aborted, and crash-unreconciled steps count against the "
                "320,000-step / 0.85 CPU-h hard cap. The 5,000-step headroom MUST NEVER be used for "
                "hyperparameter search or tuning and CANNOT cover a full 12,600-step root rerun."
            ),
        },
        "smoke_gate": {
            "smoke_seed": 1102025,
            "smoke_passed": False,
            "smoke_completed_utc": None,
            "smoke_result_sha256": None,
            "smoke_criteria_summary": None,
        },
        "cumulative_executed_steps": 0,
        "cumulative_failed_or_aborted_steps": 0,
        "cumulative_unreconciled_crash_steps": 0,
        "cumulative_cpu_hours": 0.0,
        "cumulative_nongrad_ref_cpu_hours": 0.0,
        "in_flight": {},
        "completed_runs": {},
        "failed_or_aborted_events": [],
        "completion_record": None,
    }


class AuthorityLedgerLock:
    """Exclusive OS-level lockfile preventing concurrent or overlapping G-MIXDOG-05 processes."""

    def __init__(self, ledger_path: Path) -> None:
        self.lock_path = ledger_path.with_suffix(ledger_path.suffix + ".lock")
        self._acquired = False

    def __enter__(self) -> "AuthorityLedgerLock":
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(str(self.lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError as exc:
            raise RuntimeError(
                f"Concurrent or unclean G-MIXDOG-05 execution detected: lockfile exists at {self.lock_path}"
            ) from exc
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(json.dumps({"pid": os.getpid(), "acquired_utc": _utc_now()}) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
            self._acquired = True
        except Exception:
            if self.lock_path.exists():
                self.lock_path.unlink()
            raise
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._acquired and self.lock_path.exists():
            self.lock_path.unlink()
        self._acquired = False


class G05AuthorityLedger:
    """Persistent cumulative authority & budget controller for G-MIXDOG-05."""

    def __init__(self, path: Path = DEFAULT_LEDGER_PATH) -> None:
        self.path = Path(path)

    def load(self) -> Dict[str, Any]:
        if not self.path.exists():
            raise FileNotFoundError(f"Authority ledger not found: {self.path}")
        return json.loads(self.path.read_text(encoding="utf-8"))

    def save(self, data: Dict[str, Any]) -> None:
        data["updated_utc"] = _utc_now()
        _atomic_write_json(self.path, data)

    def initialize_locked(self, overwrite: bool = False) -> Dict[str, Any]:
        if self.path.exists() and not overwrite:
            raise FileExistsError(f"Refusing to overwrite existing ledger: {self.path}")
        data = create_initial_locked_ledger()
        self.save(data)
        return data

    def activate_after_freeze_and_audit(
        self,
        freeze_commit_sha: str,
        audit_note: str,
    ) -> Dict[str, Any]:
        """Transitions LOCKED_PENDING_AUDIT_AND_FREEZE -> AUTHORIZED_ACTIVE once freeze & audit PASS exist."""
        sha = freeze_commit_sha.strip()
        if len(sha) != 40 or any(c not in "0123456789abcdef" for c in sha.lower()):
            raise ValueError(f"freeze_commit_sha must be a 40-char lowercase hex SHA, got {freeze_commit_sha!r}")
        with AuthorityLedgerLock(self.path):
            data = self.load()
            if data["state"] == STATE_COMPLETED_LOCKED:
                raise PermissionError("G-MIXDOG-05 is COMPLETED_LOCKED_DO_NOT_REEXECUTE; cannot reactivate.")
            if data["state"] != STATE_LOCKED_PENDING:
                raise RuntimeError(f"Unexpected ledger state for activation: {data['state']}")
            data["freeze_commit_sha"] = sha.lower()
            data["pre_execution_audit_verdict"] = "PASS"
            data["pre_execution_audit_note"] = str(audit_note)
            data["state"] = STATE_AUTHORIZED_ACTIVE
            self.save(data)
            return data

    def reconcile_stale_in_flight_locked(self, data: Dict[str, Any]) -> int:
        """Converts any leftover in_flight reservations from a prior crash into permanent budget usage."""
        in_flight: Dict[str, Any] = data.get("in_flight", {})
        if not in_flight:
            return 0
        reconciled_steps = 0
        for run_key, rec in list(in_flight.items()):
            req = int(rec.get("reserved_steps", 0))
            reconciled_steps += req
            data["cumulative_unreconciled_crash_steps"] = int(data["cumulative_unreconciled_crash_steps"]) + req
            data["failed_or_aborted_events"].append(
                {
                    "run_key": run_key,
                    "event": "unreconciled_crash_reservation_charged",
                    "charged_steps": req,
                    "mode": rec.get("mode"),
                    "root_seed": rec.get("root_seed"),
                    "world_key": rec.get("world_key"),
                    "arm": rec.get("arm"),
                    "recorded_utc": _utc_now(),
                }
            )
            del in_flight[run_key]
        self.save(data)
        return reconciled_steps

    @staticmethod
    def total_charged_steps(data: Dict[str, Any]) -> int:
        in_flight_sum = sum(int(r.get("reserved_steps", 0)) for r in data.get("in_flight", {}).values())
        return (
            int(data["cumulative_executed_steps"])
            + int(data["cumulative_failed_or_aborted_steps"])
            + int(data["cumulative_unreconciled_crash_steps"])
            + in_flight_sum
        )

    @staticmethod
    def total_cpu_hours(data: Dict[str, Any]) -> float:
        return float(data["cumulative_cpu_hours"]) + float(data.get("cumulative_nongrad_ref_cpu_hours", 0.0))

    def assert_authorized_for_mode(self, data: Dict[str, Any], mode: str) -> None:
        if data["state"] != STATE_AUTHORIZED_ACTIVE:
            raise PermissionError(
                f"G-MIXDOG-05 authority is not active (state={data['state']}). Execution forbidden."
            )
        if data.get("pre_execution_audit_verdict") != "PASS":
            raise PermissionError("G-MIXDOG-05 pre-execution audit PASS is not recorded.")
        sha = str(data.get("freeze_commit_sha") or "")
        if len(sha) != 40:
            raise PermissionError("G-MIXDOG-05 freeze_commit_sha is missing.")
        if mode == "dev" and not bool(data["smoke_gate"].get("smoke_passed", False)):
            raise PermissionError(
                "G-MIXDOG-05 DEV execution is forbidden before smoke seed 1102025 passes preregistered criteria."
            )
        if mode not in ("smoke", "dev"):
            raise ValueError(f"Unsupported mode: {mode}")

    def begin_run(
        self,
        data: Dict[str, Any],
        *,
        run_key: str,
        mode: str,
        root_seed: int,
        world_key: str,
        arm: str,
        requested_steps: int,
        is_lock_active_fn: Callable[[], bool],
    ) -> Tuple[Callable[[], None], Dict[str, Any]]:
        """Atomically reserves step budget on disk BEFORE training and returns a pre-step guard."""
        self.assert_authorized_for_mode(data, mode)
        if run_key in data["completed_runs"]:
            raise RuntimeError(f"Duplicate execution blocked: run_key={run_key} already completed.")
        if run_key in data["in_flight"]:
            raise RuntimeError(f"Duplicate in-flight execution blocked: run_key={run_key}.")

        cap_steps = int(data["budget_contract"]["hard_total_steps_cap"])
        cap_cpu = float(data["budget_contract"]["hard_cpu_hours_cap"])
        charged = self.total_charged_steps(data)
        if charged + int(requested_steps) > cap_steps:
            raise RuntimeError(
                f"G-MIXDOG-05 step cap exceeded before start: charged={charged}, "
                f"requested={requested_steps}, cap={cap_steps}"
            )
        used_cpu = self.total_cpu_hours(data)
        if used_cpu >= cap_cpu:
            raise RuntimeError(
                f"G-MIXDOG-05 CPU-h cap exceeded before start: used={used_cpu:.6f}, cap={cap_cpu:.6f}"
            )

        data["in_flight"][run_key] = {
            "mode": mode,
            "root_seed": int(root_seed),
            "world_key": world_key,
            "arm": arm,
            "reserved_steps": int(requested_steps),
            "started_utc": _utc_now(),
        }
        self.save(data)

        run_cpu_t0 = time.process_time()
        state_box: Dict[str, Any] = {
            "consumed_steps": 0,
            "reserved_steps": int(requested_steps),
            "cpu_t0": run_cpu_t0,
        }

        def pre_step_guard() -> None:
            if is_lock_active_fn():
                raise PermissionError("G-MIXDOG-05 lock became active; halting before optimizer.step().")
            if state_box["consumed_steps"] + 1 > state_box["reserved_steps"]:
                raise RuntimeError(
                    f"Pre-step guard blocked over-reservation on {run_key}: "
                    f"consumed={state_box['consumed_steps']}, reserved={state_box['reserved_steps']}"
                )
            elapsed_cpu_h = (time.process_time() - run_cpu_t0) / 3600.0
            if used_cpu + elapsed_cpu_h >= cap_cpu:
                raise RuntimeError(
                    f"Pre-step guard blocked CPU-h cap breach on {run_key}: "
                    f"{used_cpu + elapsed_cpu_h:.6f} >= {cap_cpu:.6f}"
                )
            state_box["consumed_steps"] += 1

        return pre_step_guard, state_box

    def finish_run(
        self,
        data: Dict[str, Any],
        *,
        run_key: str,
        state_box: Dict[str, Any],
        succeeded: bool,
        status_label: str,
        checkpoint_path: Optional[str],
        checkpoint_sha256: Optional[str],
        error: Optional[str] = None,
    ) -> float:
        """Reconciles actual consumed steps & CPU-h atomically after a run ends or fails."""
        rec = data["in_flight"].pop(run_key, None)
        delta_cpu_h = max(0.0, (time.process_time() - float(state_box["cpu_t0"])) / 3600.0)
        consumed = int(state_box["consumed_steps"])
        data["cumulative_cpu_hours"] = float(data["cumulative_cpu_hours"]) + delta_cpu_h

        if succeeded:
            data["cumulative_executed_steps"] = int(data["cumulative_executed_steps"]) + consumed
            data["completed_runs"][run_key] = {
                "mode": rec["mode"] if rec else None,
                "root_seed": rec["root_seed"] if rec else None,
                "world_key": rec["world_key"] if rec else None,
                "arm": rec["arm"] if rec else None,
                "executed_steps": consumed,
                "cpu_hours": round(delta_cpu_h, 8),
                "status_label": status_label,
                "checkpoint_path": checkpoint_path,
                "checkpoint_sha256": checkpoint_sha256,
                "completed_utc": _utc_now(),
            }
        else:
            data["cumulative_failed_or_aborted_steps"] = int(data["cumulative_failed_or_aborted_steps"]) + consumed
            data["failed_or_aborted_events"].append(
                {
                    "run_key": run_key,
                    "event": "run_failed_or_aborted",
                    "consumed_steps": consumed,
                    "cpu_hours": round(delta_cpu_h, 8),
                    "error": str(error),
                    "recorded_utc": _utc_now(),
                }
            )
        self.save(data)
        return delta_cpu_h

    def record_nongrad_ref_cpu(
        self,
        data: Dict[str, Any],
        delta_cpu_h: float,
        *,
        enforce_cap: bool = True,
    ) -> None:
        cap_cpu = float(data["budget_contract"]["hard_cpu_hours_cap"])
        new_total = self.total_cpu_hours(data) + max(0.0, float(delta_cpu_h))
        if enforce_cap and new_total > cap_cpu:
            raise RuntimeError(
                f"G-MIXDOG-05 total CPU-h cap exceeded during non-grad reference: {new_total:.6f} > {cap_cpu:.6f}"
            )
        data["cumulative_nongrad_ref_cpu_hours"] = float(data.get("cumulative_nongrad_ref_cpu_hours", 0.0)) + max(
            0.0, float(delta_cpu_h)
        )
        self.save(data)

    def record_smoke_gate_result(
        self,
        data: Dict[str, Any],
        *,
        passed: bool,
        result_path: Path,
        criteria_summary: Dict[str, Any],
    ) -> None:
        sha = hashlib.sha256(result_path.read_bytes()).hexdigest()
        data["smoke_gate"] = {
            "smoke_seed": 1102025,
            "smoke_passed": bool(passed),
            "smoke_completed_utc": _utc_now(),
            "smoke_result_sha256": sha,
            "smoke_criteria_summary": criteria_summary,
        }
        self.save(data)

    def finalize_and_relock(
        self,
        data: Dict[str, Any],
        *,
        dev_result_path: Path,
        summary_note: str,
    ) -> None:
        """Permanently transitions G-MIXDOG-05 to COMPLETED_LOCKED_DO_NOT_REEXECUTE."""
        if data.get("in_flight"):
            raise RuntimeError(f"Cannot finalize ledger with active in_flight entries: {list(data['in_flight'])}")
        sha = hashlib.sha256(dev_result_path.read_bytes()).hexdigest()
        data["state"] = STATE_COMPLETED_LOCKED
        data["completion_record"] = {
            "completed_utc": _utc_now(),
            "dev_result_path": str(dev_result_path),
            "dev_result_sha256": sha,
            "total_charged_steps": self.total_charged_steps(data),
            "total_cpu_hours": round(self.total_cpu_hours(data), 8),
            "summary_note": summary_note,
        }
        self.save(data)


def verify_ledger_against_results(
    ledger_data: Dict[str, Any],
    results_payload: Dict[str, Any],
    mode: str,
    repo_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Cross-checks result file steps, checkpoint hashes, and budget bounds against the authority ledger."""
    completed_for_mode = {
        k: v for k, v in ledger_data.get("completed_runs", {}).items() if v.get("mode") == mode
    }
    ledger_steps = sum(int(v["executed_steps"]) for v in completed_for_mode.values())
    result_runs: List[Dict[str, Any]] = []
    for root_rec in results_payload.get("roots", []):
        for wkey, wrec in root_rec.get("worlds", {}).items():
            for arm_name, arec in wrec.get("neural_arms", {}).items():
                result_runs.append(
                    {
                        "run_key": f"{mode}:root_{root_rec['root_seed']}:{wkey}:{arm_name}",
                        "executed_steps": int(arec.get("executed_steps", 0)),
                        "checkpoint_sha256": arec.get("checkpoint_sha256"),
                        "checkpoint_path": arec.get("checkpoint_path"),
                    }
                )
    result_steps = sum(r["executed_steps"] for r in result_runs)
    mismatches: List[str] = []
    if len(result_runs) != len(completed_for_mode):
        mismatches.append(f"run_count_mismatch: results={len(result_runs)} vs ledger={len(completed_for_mode)}")
    if result_steps != ledger_steps:
        mismatches.append(f"step_sum_mismatch: results={result_steps} vs ledger={ledger_steps}")
    for rr in result_runs:
        rk = rr["run_key"]
        lrec = completed_for_mode.get(rk)
        if lrec is None:
            mismatches.append(f"missing_in_ledger:{rk}")
            continue
        if int(lrec["executed_steps"]) != rr["executed_steps"]:
            mismatches.append(f"step_mismatch:{rk}")
        if lrec.get("checkpoint_sha256") != rr["checkpoint_sha256"]:
            mismatches.append(f"ckpt_sha_mismatch:{rk}")
        if repo_root is not None and rr["checkpoint_path"]:
            p = repo_root / rr["checkpoint_path"]
            if not p.exists():
                mismatches.append(f"ckpt_missing_on_disk:{rk}")
            else:
                actual_sha = hashlib.sha256(p.read_bytes()).hexdigest()
                if actual_sha != rr["checkpoint_sha256"]:
                    mismatches.append(f"ckpt_disk_sha_mismatch:{rk}")

    total_charged = G05AuthorityLedger.total_charged_steps(ledger_data)
    total_cpu = G05AuthorityLedger.total_cpu_hours(ledger_data)
    cap_steps = int(ledger_data["budget_contract"]["hard_total_steps_cap"])
    cap_cpu = float(ledger_data["budget_contract"]["hard_cpu_hours_cap"])
    if total_charged > cap_steps:
        mismatches.append(f"total_steps_exceeded_cap:{total_charged}>{cap_steps}")
    if total_cpu > cap_cpu:
        mismatches.append(f"total_cpu_exceeded_cap:{total_cpu:.6f}>{cap_cpu:.6f}")

    return {
        "consistent": len(mismatches) == 0,
        "mode": mode,
        "n_runs_checked": len(result_runs),
        "mode_steps": result_steps,
        "total_charged_steps": total_charged,
        "total_cpu_hours": round(total_cpu, 8),
        "mismatches": mismatches,
    }
