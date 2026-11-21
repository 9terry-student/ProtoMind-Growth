"""Planner-only autonomous research wake orchestrator.

Strictly isolated from the official experiment executor and official research root.
Connects:
- Read-only verified ResearchMemory Rev.23 snapshot exporter (optional per wake)
- Separate read-only inbox/ (Exporter-written basis.json) vs Planner-writable staging-inbox/
  (staged verified basis.json + answer.json for verbatim Path-A run.sh)
- Verbatim Path-A isolated WSL bwrap+seccomp+prlimit Planner runtime
- Narrow Windows Job-bounded Codex role courier
- Hash-chained local usage/call observation gate
- Tamper-evident operational audit chain + external custody checkpoint reconciliation
  (supports `reconcile-only` mode for least-privilege ProtoMindPlanner accounts where
  only ProtoMindEvidence may write external checkpoints)
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
from typing import Callable

from .codex_courier import CourierConfig, MAX_STREAM_BYTES, execute_codex_role
from .custody import (
    AuditChain,
    load_verified_planner_history,
    reconcile_external_checkpoint,
    verify_role_records,
    write_external_checkpoint,
)
from .exporter import export_basis_to_inbox
from .runtime_pins import (
    RUNTIME_DIR,
    assert_disjoint_from_official,
    assert_mutually_disjoint,
    assert_no_reparse_ancestors,
    assert_regular_single_link,
    atomic_write_bytes,
    atomic_write_json,
    canonical_json,
    verify_planner_runtime_pins,
    windows_to_wsl_path,
)
from .usage_gate import UsageLedger, UsageLimits, inspect_provider_limits
from .windows_job import JobLimits


@dataclass(frozen=True)
class PlannerOpsLayout:
    root_dir: Path
    inbox_dir: Path
    staging_inbox_dir: Path
    state_dir: Path
    audit_dir: Path
    records_dir: Path
    external_checkpoint_path: Path | None = None
    runtime_dir: Path = RUNTIME_DIR
    wsl_distro: str = "Ubuntu"

    @classmethod
    def from_root(
        cls,
        root_dir: Path,
        *,
        external_checkpoint_path: Path | None = None,
        runtime_dir: Path = RUNTIME_DIR,
        wsl_distro: str = "Ubuntu",
    ) -> "PlannerOpsLayout":
        root = root_dir.resolve()
        return cls(
            root_dir=root,
            inbox_dir=root / "inbox",
            staging_inbox_dir=root / "staging-inbox",
            state_dir=root / "state",
            audit_dir=root / "audit",
            records_dir=root / "role-records",
            external_checkpoint_path=external_checkpoint_path.resolve() if external_checkpoint_path else None,
            runtime_dir=runtime_dir.resolve(),
            wsl_distro=wsl_distro,
        )

    @property
    def stop_paths(self) -> tuple[Path, Path]:
        return (self.state_dir / "STOP", self.audit_dir / "STOP")

    @property
    def lock_path(self) -> Path:
        return self.audit_dir / "planner_wake.lock"

    @property
    def audit_chain_path(self) -> Path:
        return self.audit_dir / "audit_chain.jsonl"

    @property
    def usage_ledger_path(self) -> Path:
        return self.audit_dir / "usage_ledger.json"

    def validate_boundaries(self) -> None:
        for d in (
            self.root_dir,
            self.inbox_dir,
            self.staging_inbox_dir,
            self.state_dir,
            self.audit_dir,
            self.records_dir,
        ):
            assert_disjoint_from_official(d)
        if self.external_checkpoint_path is not None:
            assert_disjoint_from_official(self.external_checkpoint_path.parent)
        assert_mutually_disjoint(
            self.inbox_dir,
            self.staging_inbox_dir,
            self.state_dir,
            self.audit_dir,
            self.records_dir,
            self.runtime_dir,
        )

    def ensure_dirs(self, *, create_inbox: bool = False) -> None:
        self.validate_boundaries()
        writable_dirs = [
            self.staging_inbox_dir,
            self.state_dir,
            self.audit_dir,
            self.records_dir,
        ]
        if create_inbox:
            writable_dirs.insert(0, self.inbox_dir)
        if not self.root_dir.exists():
            self.root_dir.mkdir(parents=True, exist_ok=True)
        assert_no_reparse_ancestors(self.root_dir)
        for d in writable_dirs:
            d.mkdir(parents=True, exist_ok=True)
            assert_no_reparse_ancestors(d)
        if self.inbox_dir.exists():
            assert_no_reparse_ancestors(self.inbox_dir)


def _stage_verified_basis(layout: PlannerOpsLayout) -> None:
    """Copy Exporter-written inbox/basis.json (read-only) into Planner-writable staging-inbox/."""
    src = layout.inbox_dir / "basis.json"
    raw = assert_regular_single_link(src, max_bytes=96_000)
    dst = layout.staging_inbox_dir / "basis.json"
    if not dst.is_file() or dst.read_bytes() != raw:
        atomic_write_bytes(dst, raw)


@contextmanager
def acquire_wake_lock(lock_path: Path):
    """Non-blocking exclusive OS lock preventing concurrent Planner wakes."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    assert_no_reparse_ancestors(lock_path.parent)
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    acquired = False
    try:
        if os.name == "nt":
            import msvcrt
            os.lseek(fd, 0, os.SEEK_SET)
            try:
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                acquired = True
            except OSError:
                yield False
                return
        else:
            import fcntl
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                acquired = True
            except OSError:
                yield False
                return
        os.lseek(fd, 0, os.SEEK_SET)
        os.write(fd, f"{os.getpid()}\n".encode("ascii"))
        yield True
    finally:
        if acquired:
            if os.name == "nt":
                import msvcrt
                os.lseek(fd, 0, os.SEEK_SET)
                try:
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                except OSError:
                    pass
            else:
                import fcntl
                try:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                except OSError:
                    pass
        os.close(fd)


def invoke_isolated_planner(layout: PlannerOpsLayout, action: str, *, timeout: float = 20.0) -> dict:
    """Invoke the verbatim Path-A isolated WSL Planner runtime (bwrap + seccomp + prlimit)."""
    if action not in {"tick", "request", "submit", "status", "stop"}:
        raise ValueError(f"unsupported Planner action: {action}")
    if action != "stop":
        _stage_verified_basis(layout)
    if os.name == "nt":
        cmd = [
            "wsl.exe", "-d", layout.wsl_distro, "--cd", "/tmp", "--exec",
            "/bin/sh",
            windows_to_wsl_path(layout.runtime_dir / "run.sh"),
            windows_to_wsl_path(layout.staging_inbox_dir),
            windows_to_wsl_path(layout.state_dir),
            action,
        ]
        creationflags = subprocess.CREATE_NO_WINDOW
    else:
        cmd = [
            "/bin/sh",
            str(layout.runtime_dir / "run.sh"),
            str(layout.staging_inbox_dir),
            str(layout.state_dir),
            action,
        ]
        creationflags = 0

    proc = subprocess.run(cmd, capture_output=True, timeout=timeout, check=False, creationflags=creationflags)
    stdout = proc.stdout.decode("utf-8", errors="replace").strip()
    if not stdout:
        stderr = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"PLANNER_NO_OUTPUT: rc={proc.returncode} stderr={stderr[:400]}")
    payload = json.loads(stdout.splitlines()[-1])
    if proc.returncode != 0:
        raise RuntimeError(f"PLANNER_REJECTED: {canonical_json(payload)}")
    return payload


def request_stop(layout: PlannerOpsLayout) -> dict:
    """Cooperatively stop both active Windows Jobs (immediate) and isolated Planner (locked).

    Writes audit/STOP FIRST so any running Windows Job Object terminates within 5ms,
    then calls locked WSL planner.py stop, then logs STOP_REQUESTED under audit_chain.lock.
    Never writes external_checkpoint_path concurrently with an active wake.
    """
    layout.ensure_dirs()
    pins = verify_planner_runtime_pins(layout.runtime_dir)

    # 1. Immediate operational STOP marker -> 5ms Windows Job cancellation
    op_stop = layout.audit_dir / "STOP"
    if not (op_stop.exists() or op_stop.is_symlink()):
        atomic_write_bytes(op_stop, f"STOPPED_AT={datetime.now(timezone.utc).isoformat()}\n".encode("utf-8"))

    # 2. Locked isolated Planner STOP marker
    planner_out = invoke_isolated_planner(layout, "stop")

    # 3. Serialized append to audit_chain.jsonl (locked reload-before-append)
    audit_chain = AuditChain(layout.audit_chain_path)
    audit_chain.append("STOP_REQUESTED", {"planner": planner_out, "runtime_pins": pins})

    return {
        "artifact_type": "RESEARCH_DESIGN_PROPOSAL",
        "execution_authorized": False,
        "status": "STOPPED",
        "planner": planner_out,
    }


def _has_zero_call_replay(records_dir: Path, task_id: str) -> bool:
    """True if task_id already has a sealed answer OR a completed unsealed job.json (0 new calls)."""
    run_dir = records_dir / task_id
    if not run_dir.is_dir() or run_dir.is_symlink():
        return False
    answer_path = run_dir / "answer.json"
    obs_path = run_dir / "observation.json"
    if (answer_path.exists() and not answer_path.is_symlink()) and (
        obs_path.exists() and not obs_path.is_symlink()
    ):
        return True
    job_path = run_dir / "job.json"
    if job_path.is_file() and not job_path.is_symlink():
        try:
            job = json.loads(job_path.read_bytes())
            if (
                job.get("returncode") == 0
                and job.get("active_processes") == 0
                and job.get("reason") in {"COMPLETED", "DESCENDANTS_AFTER_PARENT_EXIT"}
            ):
                return True
        except (OSError, ValueError):
            pass
    return False


def run_wake(
    layout: PlannerOpsLayout,
    *,
    usage_limits: UsageLimits = UsageLimits(),
    courier_config: CourierConfig | None = None,
    refresh_basis: bool = False,
    include_archive_summary: bool = False,
    checkpoint_mode: str = "read-write",
    role_executor: Callable | None = None,
    day_utc: str | None = None,
) -> dict:
    """Execute one bounded operational wake of the isolated Planner.

    checkpoint_mode:
      - "reconcile-only": read & verify external checkpoint only (production ProtoMindPlanner ACLs)
      - "read-write": reconcile before wake AND write updated checkpoint after wake (staging/dev)
    """
    if checkpoint_mode not in {"reconcile-only", "read-write"}:
        raise ValueError(f"unsupported checkpoint_mode: {checkpoint_mode}")
    layout.ensure_dirs(create_inbox=refresh_basis)

    with acquire_wake_lock(layout.lock_path) as got_lock:
        if not got_lock:
            return {
                "artifact_type": "RESEARCH_DESIGN_PROPOSAL",
                "execution_authorized": False,
                "status": "LOCK_BUSY",
                "reason": "another Planner wake currently holds planner_wake.lock",
            }

        pins = verify_planner_runtime_pins(layout.runtime_dir)
        provider_limits = inspect_provider_limits()
        audit_chain = AuditChain(layout.audit_chain_path)
        usage_ledger = UsageLedger(layout.usage_ledger_path)
        history_before = load_verified_planner_history(layout.state_dir)

        # Always verify role records (cross-checked against audit_chain & history)
        # AND reconcile external checkpoint lineage BEFORE any action!
        record_check = verify_role_records(
            layout.records_dir, audit_chain=audit_chain, history_events=history_before,
        )
        custody_before = reconcile_external_checkpoint(
            state_dir=layout.state_dir,
            audit_chain=audit_chain,
            usage_ledger=usage_ledger,
            external_checkpoint_path=layout.external_checkpoint_path,
            runtime_pins=pins,
        )

        # Fast-fail on STOP before exporting or ticking.
        if any(p.exists() or p.is_symlink() for p in layout.stop_paths):
            audit_chain.append("WAKE_STOPPED", {"reason": "stop_marker_present"})
            cp_stopped = None
            if layout.external_checkpoint_path is not None and checkpoint_mode == "read-write":
                cp_stopped = write_external_checkpoint(
                    state_dir=layout.state_dir,
                    audit_chain=audit_chain,
                    usage_ledger=usage_ledger,
                    external_checkpoint_path=layout.external_checkpoint_path,
                    runtime_pins=pins,
                )
            return {
                "artifact_type": "RESEARCH_DESIGN_PROPOSAL",
                "execution_authorized": False,
                "status": "STOPPED",
                "runtime_pins": pins,
                "custody": custody_before,
                "external_checkpoint": cp_stopped,
                "usage": usage_ledger.summary(day_utc=day_utc),
                "provider_limits": provider_limits,
            }

        export_info = None
        if refresh_basis:
            export_info = export_basis_to_inbox(
                layout.inbox_dir, include_archive_summary=include_archive_summary,
            )

        if courier_config is None:
            courier_config = CourierConfig(
                records_dir=layout.records_dir,
                stop_paths=layout.stop_paths,
            )

        executor = role_executor or execute_codex_role
        steps: list[dict] = []
        calls_dispatched = 0
        final_status = "READY"
        wait_reason: str | None = None

        max_iterations = max(1, usage_limits.max_calls_per_wake + 2)
        for _ in range(max_iterations):
            if any(p.exists() or p.is_symlink() for p in layout.stop_paths):
                final_status = "STOPPED"
                wait_reason = "stop_marker_present"
                break

            pre_status = invoke_isolated_planner(layout, "status")
            if pre_status["status"] == "STOPPED":
                final_status = "STOPPED"
                wait_reason = "planner_stopped"
                break

            active_task = pre_status.get("active")
            is_cached_replay = False
            if active_task is not None and active_task.get("basis") == pre_status.get("basis"):
                is_cached_replay = _has_zero_call_replay(layout.records_dir, active_task["id"])

            # Check whether this wake already completed work and hit per-wake call cap.
            if not is_cached_replay and calls_dispatched >= usage_limits.max_calls_per_wake and calls_dispatched > 0:
                if pre_status.get("remaining", 0) > 0 or active_task is not None:
                    wait_reason = f"per_wake_call_limit_reached ({calls_dispatched}/{usage_limits.max_calls_per_wake})"
                break

            # Enforce per-wake(including 0)/daily/total/token observation gate BEFORE issuing a new DISPATCH
            # so USAGE_LIMIT_WAIT never mutates history.json unnecessarily.
            if not is_cached_replay:
                allowed, reason, _stats = usage_ledger.check_dispatch_allowed(
                    usage_limits, calls_this_wake=calls_dispatched, day_utc=day_utc,
                )
                if not allowed:
                    events_now = load_verified_planner_history(layout.state_dir)
                    basis_now = pre_status.get("basis")
                    basis_generated = any(
                        e["body"]["stage"] == "RESPONSE"
                        and e["body"]["task"]["role"] == "director"
                        and e["body"]["task"]["basis"] == basis_now
                        for e in events_now
                    )
                    if basis_generated and active_task is None and pre_status.get("remaining", 0) == 0:
                        tick_out = invoke_isolated_planner(layout, "tick")
                        final_status = tick_out["status"]
                        wait_reason = tick_out.get("reason")
                        steps.append({"tick": tick_out})
                        break
                    final_status = "USAGE_LIMIT_WAIT"
                    wait_reason = reason
                    steps.append({"gate_wait": reason, "active": active_task})
                    audit_chain.append("USAGE_LIMIT_WAIT", {"reason": reason, "active": active_task})
                    break

            tick_out = invoke_isolated_planner(layout, "tick")
            tick_status = tick_out["status"]
            if tick_status == "STOPPED":
                final_status = "STOPPED"
                wait_reason = "planner_stopped"
                steps.append({"tick": tick_out})
                break
            if tick_status == "NO_NEW_INFORMATION":
                final_status = "NO_NEW_INFORMATION"
                wait_reason = tick_out.get("reason")
                steps.append({"tick": tick_out})
                break
            if tick_status not in {"ROLE_REQUESTED", "RECOVERED_PENDING"}:
                raise RuntimeError(f"UNEXPECTED_TICK_STATUS: {tick_out}")

            task = tick_out["task"]
            req_out = invoke_isolated_planner(layout, "request")
            try:
                response, observation, invoked_new = executor(
                    req_out,
                    config=courier_config,
                    usage_ledger=usage_ledger,
                    usage_limits=usage_limits,
                    day_utc=day_utc,
                )
            except (RuntimeError, ValueError, KeyError) as exc:
                msg = str(exc)
                if msg.startswith("STOPPED:"):
                    final_status = "STOPPED"
                    wait_reason = msg
                    steps.append({"tick": tick_out, "stopped": msg})
                    audit_chain.append("ROLE_STOPPED", {"task_id": task["id"], "reason": msg})
                    break
                if msg.startswith("PROVIDER_QUOTA_WAIT:"):
                    final_status = "PROVIDER_QUOTA_WAIT"
                    wait_reason = msg
                    steps.append({"tick": tick_out, "provider_quota_wait": msg})
                    audit_chain.append("PROVIDER_QUOTA_WAIT", {"task_id": task["id"], "reason": msg})
                    break
                audit_chain.append("ROLE_ERROR", {"task_id": task["id"], "error": msg})
                if layout.external_checkpoint_path is not None and checkpoint_mode == "read-write":
                    write_external_checkpoint(
                        state_dir=layout.state_dir,
                        audit_chain=audit_chain,
                        usage_ledger=usage_ledger,
                        external_checkpoint_path=layout.external_checkpoint_path,
                        runtime_pins=pins,
                    )
                raise

            if invoked_new:
                calls_dispatched += 1

            # Re-check STOP right before writing staging-inbox/answer.json and calling Planner submit.
            if any(p.exists() or p.is_symlink() for p in layout.stop_paths):
                final_status = "STOPPED"
                wait_reason = "stop_marker_before_submit"
                steps.append({"tick": tick_out, "stopped_before_submit": True})
                audit_chain.append("STOPPED_BEFORE_SUBMIT", {"task_id": task["id"]})
                break

            atomic_write_json(layout.staging_inbox_dir / "answer.json", response, indent=2)
            submit_out = invoke_isolated_planner(layout, "submit")
            final_status = submit_out["status"]
            step_record = {
                "tick": tick_out,
                "invoked_new_call": invoked_new,
                "observation": {
                    "thread_id": observation.get("thread_id"),
                    "usage": observation.get("usage"),
                    "events_sha256": observation.get("events_sha256"),
                    "answer_sha256": observation.get("answer_sha256"),
                },
                "submit": submit_out,
            }
            steps.append(step_record)
            audit_chain.append(
                "STEP_SUBMITTED",
                {
                    "task_id": task["id"],
                    "role": task["role"],
                    "candidate_id": task.get("candidate_id"),
                    "submit_status": submit_out["status"],
                    "history_head": submit_out.get("head"),
                    "invoked_new_call": invoked_new,
                    "events_sha256": observation.get("events_sha256"),
                    "answer_sha256": observation.get("answer_sha256"),
                },
            )

        planner_status = invoke_isolated_planner(layout, "status")
        history_events = load_verified_planner_history(layout.state_dir)
        wake_summary = {
            "artifact_type": "RESEARCH_DESIGN_PROPOSAL",
            "execution_authorized": False,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "status": final_status,
            "wait_reason": wait_reason,
            "calls_dispatched_this_wake": calls_dispatched,
            "steps": steps,
            "planner_status": planner_status,
            "history_events": len(history_events),
            "export": export_info,
            "runtime_pins": pins,
            "record_verification": record_check,
            "checkpoint_mode": checkpoint_mode,
            "usage": usage_ledger.summary(day_utc=day_utc),
            "usage_limits": usage_ledger.limits_dict(usage_limits),
            "provider_limits": provider_limits,
        }
        audit_chain.append(
            "WAKE_COMPLETED",
            {
                "status": final_status,
                "wait_reason": wait_reason,
                "calls_dispatched": calls_dispatched,
                "history_events": len(history_events),
                "planner_head": planner_status.get("head"),
            },
        )
        checkpoint = None
        if layout.external_checkpoint_path is not None and checkpoint_mode == "read-write":
            checkpoint = write_external_checkpoint(
                state_dir=layout.state_dir,
                audit_chain=audit_chain,
                usage_ledger=usage_ledger,
                external_checkpoint_path=layout.external_checkpoint_path,
                runtime_pins=pins,
            )
        wake_summary["external_checkpoint"] = checkpoint
        atomic_write_json(layout.audit_dir / "LATEST_WAKE.json", wake_summary, indent=2)
        return wake_summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ProtoMind Planner-only autonomous research wake orchestrator")
    parser.add_argument("--root", required=True, type=Path, help="Isolated Planner operational root directory")
    parser.add_argument("--external-checkpoint", type=Path, default=None, help="External custody checkpoint JSON path")
    parser.add_argument(
        "--checkpoint-mode",
        choices=("reconcile-only", "read-write"),
        default="reconcile-only",
        help="reconcile-only (production ProtoMindPlanner ACL) or read-write (dev/staging)",
    )
    parser.add_argument("--action", choices=("wake", "status", "stop", "export"), default="wake")
    parser.add_argument("--refresh-basis", action="store_true", help="Refresh basis.json from official Rev.23 read-only")
    parser.add_argument("--include-archive-summary", action="store_true", help="Include audited E0 Phase 4 aggregate")
    parser.add_argument("--max-calls-per-wake", type=int, default=2)
    parser.add_argument("--max-calls-per-day", type=int, default=8)
    parser.add_argument("--max-total-calls", type=int, default=40)
    parser.add_argument("--max-total-tokens-per-day", type=int, default=250_000)
    parser.add_argument("--codex-path", type=Path, default=None)
    parser.add_argument("--wall-seconds", type=float, default=130.0)
    parser.add_argument("--cpu-seconds", type=float, default=35.0)
    parser.add_argument("--memory-mib", type=int, default=768)
    args = parser.parse_args(argv)

    layout = PlannerOpsLayout.from_root(
        args.root,
        external_checkpoint_path=args.external_checkpoint,
    )
    try:
        if args.action == "stop":
            out = request_stop(layout)
        elif args.action == "export":
            layout.ensure_dirs(create_inbox=True)
            out = {
                "artifact_type": "RESEARCH_DESIGN_PROPOSAL",
                "execution_authorized": False,
                "status": "EXPORTED",
                "export": export_basis_to_inbox(
                    layout.inbox_dir, include_archive_summary=args.include_archive_summary,
                ),
            }
        elif args.action == "status":
            layout.ensure_dirs()
            pins = verify_planner_runtime_pins(layout.runtime_dir)
            audit_chain = AuditChain(layout.audit_chain_path)
            usage_ledger = UsageLedger(layout.usage_ledger_path)
            events = load_verified_planner_history(layout.state_dir)
            rec = verify_role_records(layout.records_dir, audit_chain=audit_chain, history_events=events)
            cust = reconcile_external_checkpoint(
                state_dir=layout.state_dir,
                audit_chain=audit_chain,
                usage_ledger=usage_ledger,
                external_checkpoint_path=layout.external_checkpoint_path,
                runtime_pins=pins,
            )
            p_status = invoke_isolated_planner(layout, "status")
            out = {
                "artifact_type": "RESEARCH_DESIGN_PROPOSAL",
                "execution_authorized": False,
                "status": p_status["status"],
                "planner_status": p_status,
                "runtime_pins": pins,
                "record_verification": rec,
                "custody": cust,
                "usage": usage_ledger.summary(),
                "provider_limits": inspect_provider_limits(),
            }
        else:
            limits = UsageLimits(
                max_calls_per_wake=args.max_calls_per_wake,
                max_calls_per_day=args.max_calls_per_day,
                max_total_calls=args.max_total_calls,
                max_total_tokens_per_day=args.max_total_tokens_per_day,
            )
            courier_cfg = CourierConfig(
                records_dir=layout.records_dir,
                stop_paths=layout.stop_paths,
                codex_path=args.codex_path,
                job_limits=JobLimits(
                    cpu_seconds=args.cpu_seconds,
                    wall_seconds=args.wall_seconds,
                    memory_bytes=args.memory_mib * 1024 * 1024,
                    max_stream_bytes=MAX_STREAM_BYTES,
                ),
            )
            out = run_wake(
                layout,
                usage_limits=limits,
                courier_config=courier_cfg,
                refresh_basis=args.refresh_basis,
                include_archive_summary=args.include_archive_summary,
                checkpoint_mode=args.checkpoint_mode,
            )
        print(canonical_json(out), flush=True)
        return 0
    except Exception as exc:
        err = {
            "artifact_type": "RESEARCH_DESIGN_PROPOSAL",
            "execution_authorized": False,
            "status": "ERROR",
            "error": str(exc),
        }
        print(canonical_json(err), flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
