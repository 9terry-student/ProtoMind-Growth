"""Continuous Execution Supervisor & Cross-Session Auto-Resume for Antigravity.

Supports:
1. Within-VM continuous daemon execution (`--daemon`) honoring stop signals,
   quota reset timestamps, transient backoff, and max-cycle bounds.
2. Cross-session durable state synchronization (`--sync-drive` / `--restore-drive`)
   into Antigravity's dedicated Drive namespace (`TaskQueue/antigravity/`,
   `AntigravityContinuous/`) without altering Codex's live `TaskQueue/continuous/` files.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import getpass
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Any, Dict, Optional

from .adapters import get_platform_adapter
from .core import Ledger, ResearchMemoryManager, RuntimePaths, atomic_write_json, check_scientific_hold, digest, load_json, utc_now_iso
from .engine import AntigravityResearchEngine, bootstrap_workspace, upgrade_workspace_authority
from .restore import restore_workspace_from_snapshot, save_recovery_pointer
from .roles import AntigravityAutonomousBackend, AntigravitySubagentBackend, CodexSlotBackend
from .slots import AwaitingAgentTurn, RoleSlotLedger, submit_slot_response_file
from .succession import inspect_prereg_rejection, require_continuous_authority


def default_runtime_paths() -> RuntimePaths:
    home = Path.home()
    if os.name == "nt" and not (home / "pm_ag_workspace").exists():
        win_base = Path(r"C:\pm-ag-workspace")
        win_baseline = Path(r"C:\pm-research-workspaces\baselines\v101-a5c9713")
        return RuntimePaths(
            research_root=win_base / "research",
            broker_root=win_base / "broker",
            workspaces_root=win_base / "workspaces",
            baseline_root=win_baseline,
            repo_root=win_base / "ProtoMind-Growth-worktree",
        )
    return RuntimePaths(
        research_root=home / "pm_ag_workspace/research",
        broker_root=home / "pm_ag_workspace/broker",
        workspaces_root=home / "pm_ag_workspace/workspaces",
        baseline_root=home / "pm_workspace/baselines/v101-a5c9713",
        repo_root=home / "ProtoMind-Growth-worktree",
    )


def _write_daemon_state(paths: RuntimePaths, payload: Dict[str, Any]) -> None:
    atomic_write_json(paths.research_root / "state/DAEMON_STATUS.json", payload)


def run_continuous_loop(
    engine: AntigravityResearchEngine,
    *,
    max_cycles: Optional[int] = None,
    poll_interval_seconds: float = 5.0,
    transient_backoff_seconds: float = 10.0,
    max_transient_failures: Optional[int] = None,
) -> Dict[str, Any]:
    paths = engine.paths
    stop_flag = False

    def _on_sig(signum: int, _frame: Any) -> None:
        nonlocal stop_flag
        stop_flag = True
        # A process interruption pauses the current run. The watchdog can recover
        # the saved boundary without overwriting an independent operator request.

    old_term = signal.signal(signal.SIGTERM, _on_sig)
    old_int = signal.signal(signal.SIGINT, _on_sig)

    completed_this_run = 0
    consecutive_transient = 0
    last_record: Optional[Dict[str, Any]] = None
    _write_daemon_state(
        paths,
        {"running": True, "started_at": utc_now_iso(), "completed_this_run": 0, "status": "RUNNING"},
    )
    try:
        while not stop_flag:
            if (paths.research_root / "state/STOP_REQUEST.json").exists():
                _write_daemon_state(
                    paths,
                    {
                        "running": False,
                        "stopped_at": utc_now_iso(),
                        "completed_this_run": completed_this_run,
                        "status": "STOPPED",
                    },
                )
                return {"status": "STOPPED", "completed_this_run": completed_this_run, "last_record": last_record}

            try:
                last_record = engine.run_single_cycle()
                completed_this_run += 1
                consecutive_transient = 0
                _write_daemon_state(
                    paths,
                    {
                        "running": True,
                        "updated_at": utc_now_iso(),
                        "completed_this_run": completed_this_run,
                        "last_cycle_id": last_record.get("cycle_id"),
                        "status": "RUNNING",
                    },
                )
            except AwaitingAgentTurn as exc:
                _write_daemon_state(
                    paths,
                    {
                        "running": False,
                        "updated_at": utc_now_iso(),
                        "completed_this_run": completed_this_run,
                        "status": "AWAITING_AGENT_TURN",
                        "pending_slot": {
                            "slot_id": exc.slot_id,
                            "role": exc.role,
                            "slot_dir": str(exc.slot_dir),
                            "cycle_id": exc.cycle_id,
                        },
                    },
                )
                return {
                    "status": "AWAITING_AGENT_TURN",
                    "completed_this_run": completed_this_run,
                    "pending_slot": {
                        "slot_id": exc.slot_id,
                        "role": exc.role,
                        "slot_dir": str(exc.slot_dir),
                        "cycle_id": exc.cycle_id,
                    },
                }
            except RuntimeError as exc:
                msg = str(exc)
                cat = msg.split(":", 1)[0]
                if cat in (
                    "STOPPED", "INTEGRITY_FAILURE", "UNKNOWN_OUTCOME", "ORDINARY_USAGE_DENIED", "PAID_GATE_BLOCKED",
                    "SCIENTIFIC_HOLD", "WAIT_PROTOCOL",
                ) or msg.startswith("TRANSIENT_FAILURE:RESEARCH_TOTAL_WALL_CEILING:"):
                    _write_daemon_state(
                        paths,
                        {
                            "running": False,
                            "updated_at": utc_now_iso(),
                            "completed_this_run": completed_this_run,
                            "status": cat,
                            "reason": msg,
                        },
                    )
                    return {"status": cat, "reason": msg, "completed_this_run": completed_this_run}
                if cat == "WAIT_AUTHORITY":
                    _write_daemon_state(
                        paths,
                        {
                            "running": False,
                            "updated_at": utc_now_iso(),
                            "completed_this_run": completed_this_run,
                            "status": "WAIT_AUTHORITY_IDLE",
                            "reason": msg,
                        },
                    )
                    return {
                        "status": "WAIT_AUTHORITY_IDLE",
                        "reason": msg,
                        "completed_this_run": completed_this_run,
                        "last_record": last_record,
                    }
                if cat == "CODEX_QUOTA":
                    st_file = paths.research_root / "state/STATUS.json"
                    st = load_json(st_file) if st_file.exists() else {}
                    plan = st.get("auto_resume") or {}
                    nb = plan.get("not_before_unix")
                    if isinstance(nb, (int, float)) and nb > time.time():
                        sleep_for = max(1.0, float(nb) - time.time())
                        _write_daemon_state(
                            paths,
                            {
                                "running": True,
                                "updated_at": utc_now_iso(),
                                "completed_this_run": completed_this_run,
                                "status": "WAIT_RESET",
                                "not_before_unix": nb,
                            },
                        )
                        time.sleep(min(sleep_for, 60.0))
                        continue
                    _write_daemon_state(
                        paths,
                        {
                            "running": False,
                            "updated_at": utc_now_iso(),
                            "completed_this_run": completed_this_run,
                            "status": "CODEX_QUOTA_NO_RESET_PLAN",
                            "reason": msg,
                        },
                    )
                    return {"status": "CODEX_QUOTA", "reason": msg, "completed_this_run": completed_this_run}
                consecutive_transient += 1
                if max_transient_failures is not None and consecutive_transient >= max_transient_failures:
                    _write_daemon_state(
                        paths,
                        {
                            "running": False,
                            "updated_at": utc_now_iso(),
                            "completed_this_run": completed_this_run,
                            "status": cat,
                            "reason": msg,
                        },
                    )
                    return {"status": cat, "reason": msg, "completed_this_run": completed_this_run}
                time.sleep(transient_backoff_seconds)
                continue

            if max_cycles is not None and completed_this_run >= max_cycles:
                _write_daemon_state(
                    paths,
                    {
                        "running": False,
                        "updated_at": utc_now_iso(),
                        "completed_this_run": completed_this_run,
                        "status": "COMPLETED_MAX_CYCLES",
                    },
                )
                return {
                    "status": "COMPLETED_MAX_CYCLES",
                    "completed_this_run": completed_this_run,
                    "last_record": last_record,
                }
            time.sleep(poll_interval_seconds)
    finally:
        signal.signal(signal.SIGTERM, old_term)
        signal.signal(signal.SIGINT, old_int)

    return {"status": "STOPPED", "completed_this_run": completed_this_run, "last_record": last_record}


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Antigravity Continuous Autonomous Research Supervisor")
    parser.add_argument("--bootstrap", action="store_true", help="Initialize isolated Antigravity workspace")
    parser.add_argument("--upgrade-authority", action="store_true", help="Update Scientific Authority to ongoing continuous autonomous scope")
    parser.add_argument("--readjudicate", action="store_true", help="Re-evaluate parked WAIT_AUTHORITY candidates under current authority")
    parser.add_argument("--once", action="store_true", help="Run a single autonomous research cycle")
    parser.add_argument("--daemon", action="store_true", help="Run continuous autonomous loop until stopped/WAIT_AUTHORITY")
    parser.add_argument("--mode", choices=("deterministic", "subagent", "codex-slots"), default="deterministic")
    parser.add_argument("--continuous-codex", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--successor-of", help="Journal a fresh Director cycle from the pinned held cycle")
    parser.add_argument("--inspect-prereg-rejection", metavar="CYCLE",
                        help="Read frozen evidence and compute the objective preregistration hold digest")
    parser.add_argument("--prereg-rejection-sha256", metavar="SHA256",
                        help="Authorize one fresh successor from the inspected objective rejection evidence")
    parser.add_argument("--auto-sync-drive", action="store_true", default=True, help="Sync state to Drive on stage/cycle completion (default: enabled)")
    parser.add_argument("--no-auto-sync-drive", action="store_false", dest="auto_sync_drive", help="Disable automatic Drive sync")
    parser.add_argument("--auto-git-backup", action="store_true", default=True, help="Mirror snapshots & push Git branch on stage/cycle completion (default: enabled)")
    parser.add_argument("--no-auto-git-backup", action="store_false", dest="auto_git_backup", help="Disable automatic Git snapshot commit/push")
    parser.add_argument("--backup-now", action="store_true", help="Immediately perform full Drive + GitHub SHA-256 verified backup and update recovery pointer")
    parser.add_argument("--stage-label", default=None, help="Optional stage label for --backup-now")
    parser.add_argument("--max-cycles", type=int, default=None, help="Maximum cycles before clean exit")
    parser.add_argument("--poll-interval", type=float, default=2.0, help="Sleep seconds between cycles")
    parser.add_argument("--inquiry-report", action="store_true", help="Include verified inquiry metrics in --status")
    parser.add_argument("--stop", action="store_true", help="Write STOP_REQUEST.json for clean checkpoint stop")
    parser.add_argument("--clear-stop", action="store_true", help="Clear STOP_REQUEST.json before resuming")
    parser.add_argument("--release-legacy-stop", nargs=2, metavar=("EVIDENCE_DIR", "APPROVAL_SHA256"),
                        help="Apply an explicitly pinned approval and verified backup to the active legacy stop")
    parser.add_argument("--status", action="store_true", help="Print current controller and ledger status")
    parser.add_argument("--submit-slot", nargs=2, metavar=("SLOT_DIR", "RESPONSE_JSON"), help="Commit verified subagent response JSON into pending slot")
    parser.add_argument("--subagent-id", default=None, help="Subagent conversation ID recorded alongside --submit-slot")
    parser.add_argument("--save-pointer", action="store_true", help="Save recovery pointer under ~/.gemini/jetski/pm_ag_recovery/")
    parser.add_argument("--restore", action="store_true", help="Restore & verify events.sqlite + memory lineage from snapshot")
    parser.add_argument("--snapshot-jsonl", type=Path, help="Verified JSONL input for --restore")
    parser.add_argument("--snapshot-sha256", help="Expected SHA-256 of the JSONL input for --restore")
    parser.add_argument("--research-root", type=Path, default=None)
    parser.add_argument("--baseline-root", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.release_legacy_stop and any((
        args.successor_of, args.inspect_prereg_rejection, args.bootstrap, args.upgrade_authority, args.readjudicate,
        args.backup_now, args.restore, args.stop, args.clear_stop, args.once, args.daemon, args.submit_slot,
        args.status, args.save_pointer,
    )):
        parser.error("--release-legacy-stop is a separate operation and does not dispatch roles")
    if args.prereg_rejection_sha256 and not args.successor_of:
        parser.error("--prereg-rejection-sha256 requires --successor-of")
    if args.inspect_prereg_rejection and any((
        args.successor_of, args.bootstrap, args.upgrade_authority, args.readjudicate, args.backup_now, args.restore,
        args.stop, args.clear_stop, args.once, args.daemon, args.submit_slot, args.status, args.save_pointer,
    )):
        parser.error("--inspect-prereg-rejection is a separate read-only operation")
    if args.inquiry_report and not args.status:
        parser.error("--inquiry-report requires --status")
    if (args.continuous_codex or args.successor_of) and args.mode != "codex-slots":
        parser.error("continuous Codex and scientific succession require --mode codex-slots")
    if args.successor_of and any((
        args.bootstrap, args.upgrade_authority, args.readjudicate, args.backup_now, args.restore,
        args.stop, args.clear_stop, args.once, args.daemon, args.submit_slot, args.status, args.save_pointer,
    )):
        parser.error("--successor-of is a separate transition and does not dispatch roles")

    paths = default_runtime_paths()
    alternate_root = args.research_root and args.research_root.resolve() != paths.research_root.resolve()
    if alternate_root and args.research_root.resolve().parent == paths.research_root.resolve().parent:
        parser.error("an alternate research root must have a separate parent for broker and workspaces")
    if alternate_root and args.backup_now:
        parser.error("--backup-now requires the configured research root")
    if (
        alternate_root and (args.once or args.daemon)
        and (args.auto_sync_drive or args.auto_git_backup)
    ):
        parser.error("an alternate research root requires --no-auto-sync-drive and --no-auto-git-backup")
    if args.research_root or args.baseline_root:
        paths = RuntimePaths(
            research_root=args.research_root or paths.research_root,
            broker_root=(args.research_root.parent / "broker") if args.research_root else paths.broker_root,
            workspaces_root=(args.research_root.parent / "workspaces") if args.research_root else paths.workspaces_root,
            baseline_root=args.baseline_root or paths.baseline_root,
            repo_root=paths.repo_root,
        )

    if args.release_legacy_stop:
        from .program_supervisor import release_legacy_stop

        directory, expected_sha256 = args.release_legacy_stop
        print(release_legacy_stop(paths, Path(directory).resolve(), expected_sha256))
        return 0

    if args.inspect_prereg_rejection:
        with get_platform_adapter().host_lock(paths.research_root / "state/controller.lock"):
            require_continuous_authority(paths)
            ledger_path = paths.research_root / "registry/events.sqlite"
            if not ledger_path.is_file():
                raise RuntimeError("INTEGRITY_FAILURE:verified live ledger required for preregistration inspection")
            ledger = Ledger(ledger_path)
            try:
                hold = inspect_prereg_rejection(paths, args.inspect_prereg_rejection, ledger)
            finally:
                ledger.close()
        print(json.dumps({"hold_digest": digest(hold), "hold": hold}))
        return 0

    if args.bootstrap:
        bootstrap_workspace(paths)
        print(f"Bootstrapped Antigravity workspace at {paths.research_root}")

    if args.upgrade_authority:
        upgrade_workspace_authority(paths)
        print(f"Upgraded Scientific Authority at {paths.research_root}")

    if args.readjudicate:
        eng_ra = AntigravityResearchEngine(paths, adapter=get_platform_adapter())
        decisions = eng_ra.re_adjudicate_awaiting_authority()
        print(decisions)
        if not (args.once or args.daemon):
            return 0

    if args.submit_slot:
        if args.mode == "codex-slots" and not args.subagent_id:
            parser.error("--mode codex-slots --submit-slot requires --subagent-id")
        slot_dir = Path(args.submit_slot[0]).resolve()
        if (args.mode == "codex-slots" or args.research_root) and slot_dir.parent != (
            paths.research_root / "slots"
        ).resolve():
            raise RuntimeError("INTEGRITY_FAILURE:slot is outside the selected research root")
        payload = load_json(Path(args.submit_slot[1]))
        slot_root = slot_dir.parent.parent
        provenance = AntigravitySubagentBackend.execution_provenance
        with get_platform_adapter().host_lock(slot_root / "state/controller.lock"):
            ledger = RoleSlotLedger(slot_root)
            job = ledger.verify_slot_binding(slot_dir)
            check_scientific_hold(slot_root, job["cycle_id"])
            if args.mode == "codex-slots":
                status = load_json(slot_root / "state/STATUS.json")
                pending = status.get("pending_slot") or {}
                if (
                    status.get("status") != "AWAITING_AGENT_TURN"
                    or pending.get("slot_id") != slot_dir.name
                    or Path(pending.get("slot_dir", "")).resolve() != slot_dir
                    or pending.get("cycle_id") != job["cycle_id"]
                    or pending.get("role") != job["role"]
                ):
                    raise RuntimeError("INTEGRITY_FAILURE:slot is no longer the current pending turn")
                provenance = CodexSlotBackend.execution_provenance
                if (slot_dir / "RESULT_CAPSULE.json").exists():
                    prior = ledger.load_verified_result(slot_dir)
                    if (
                        prior.get("execution_provenance") != provenance
                        or prior.get("subagent_conversation_id") != args.subagent_id
                    ):
                        raise RuntimeError("INTEGRITY_FAILURE:slot already submitted by a different session")
                elif (slot_dir / "FAILURE.json").exists():
                    raise RuntimeError("INTEGRITY_FAILURE:slot already has a failure record")
                roles_dir = slot_root / "experiments" / job["cycle_id"] / "roles"
                for path in roles_dir.glob("*/*-SLOT_RECEIPT.json"):
                    receipt = load_json(path)
                    if receipt.get("slot_id") != slot_dir.name and receipt.get("subagent_conversation_id") == args.subagent_id:
                        raise RuntimeError("INTEGRITY_FAILURE:slot session already used by another role turn")
            cap = submit_slot_response_file(
                slot_dir,
                payload,
                execution_provenance=provenance,
                subagent_conversation_id=args.subagent_id,
            )
        print(f"Committed slot capsule {cap['slot_id']} (role={cap['role']}, sha256={cap['response_sha256']})")
        return 0

    if args.backup_now:
        from .drive_sync import backup_all_external
        adapter = get_platform_adapter()
        state_dir = paths.research_root / "state"
        with adapter.host_lock(state_dir / "codex-orchestrator.lock"), adapter.host_lock(state_dir / "controller.lock"):
            res = backup_all_external(
                paths,
                stage_label=args.stage_label or "MANUAL_BACKUP",
                sync_drive=args.auto_sync_drive,
                sync_git=args.auto_git_backup,
            )
        print(json.dumps(res, indent=2))
        return 0

    if args.restore:
        adapter = get_platform_adapter()
        state_dir = paths.research_root / "state"
        with adapter.host_lock(state_dir / "codex-orchestrator.lock"), adapter.host_lock(state_dir / "controller.lock"):
            res = restore_workspace_from_snapshot(
                paths, snapshot_jsonl=args.snapshot_jsonl, expected_snapshot_sha256=args.snapshot_sha256,
            )
        print(res)
        return 0

    if args.save_pointer:
        p = save_recovery_pointer(
            paths, pointer_path=(paths.research_root / "state/RECOVERY_POINTER.json") if alternate_root else None,
        )
        print(f"Saved recovery pointer at {p}")
        return 0

    stop_file = paths.research_root / "state/STOP_REQUEST.json"
    if args.stop:
        from .core import once_write_json

        lock = stop_file.with_name("operator-stop.lock")
        adapter = get_platform_adapter()
        deadline = time.monotonic() + 5.0
        with ExitStack() as acquired:
            while True:
                try:
                    acquired.enter_context(adapter.host_lock(lock))
                    break
                except RuntimeError as exc:
                    if str(exc) != "ALREADY_RUNNING" or time.monotonic() >= deadline:
                        raise
                    time.sleep(0.05)
            if not stop_file.exists():
                once_write_json(stop_file, {
                    "schema": "pm_operator_stop_v1", "requested_at": utc_now_iso(),
                    "operator": getpass.getuser(), "reason": "CLI_STOP",
                })
        print("Wrote STOP_REQUEST.json")
        return 0
    if args.clear_stop and stop_file.exists():
        from .program_supervisor import stop_state

        from .core import once_write_json, sha_file

        with get_platform_adapter().host_lock(stop_file.with_name("operator-stop.lock")):
            requested = load_json(stop_file)
            state, evidence = stop_state(stop_file)
            if state != "PROGRAM_STOPPED_BY_USER" or requested["operator"] != getpass.getuser():
                raise RuntimeError("WAIT_AUTHORITY:stop provenance or operator release is unverified")
            stop_sha = evidence["stop_sha256"]
            once_write_json(stop_file.parent / "operator-stops" / f"{stop_sha}.json", {
                "request": requested, "request_sha256": stop_sha, "release_operator": getpass.getuser(),
            })
            if sha_file(stop_file) != stop_sha:
                raise RuntimeError("INTEGRITY_FAILURE:stop request changed before release")
            stop_file.unlink()

    if args.status:
        st_file = paths.research_root / "state/STATUS.json"
        status = load_json(st_file) if st_file.exists() else {"status": "UNINITIALIZED"}
        observed_status = dict(status)
        if status.get("cycle_path"):
            try:
                check_scientific_hold(paths.research_root, Path(status["cycle_path"]).name)
            except RuntimeError as exc:
                category = str(exc).split(":", 1)[0]
                status.update(stored_status=status["status"], status=category, reason=str(exc))
        if args.inquiry_report:
            from .inquiry import inquiry_summary

            root = paths.research_root
            with get_platform_adapter().host_lock(root / "state/controller.lock"):
                if not st_file.is_file() or load_json(st_file) != observed_status:
                    raise RuntimeError("STATUS_CHANGED:retry inquiry report at a checkpoint")
                if not (root / "registry/events.sqlite").is_file():
                    raise RuntimeError("INTEGRITY_FAILURE:inquiry report requires the live ledger")
                report_ledger = Ledger(root / "registry/events.sqlite")
                try:
                    report_ledger.verify()
                    memory = ResearchMemoryManager(root)
                    memory.verify_lineage()
                    status["scientific_inquiry"] = inquiry_summary(
                        report_ledger.records("CYCLE_COMPLETED"), memory.load(),
                        report_ledger.records("FAILURE_REVISION"),
                    )
                finally:
                    report_ledger.close()
        print(json.dumps(status))
        return 0

    if args.mode == "codex-slots":
        backend = CodexSlotBackend(paths.research_root)
    elif args.mode == "subagent":
        backend = AntigravitySubagentBackend(paths.research_root)
    else:
        backend = AntigravityAutonomousBackend()
    engine = AntigravityResearchEngine(
        paths,
        adapter=get_platform_adapter(),
        backend=backend,
        auto_drive_sync=args.auto_sync_drive,
        auto_git_backup=args.auto_git_backup,
        enforce_preregistered_budget=args.mode == "codex-slots",
        continuous_codex=args.continuous_codex,
    )
    if args.successor_of:
        with engine.adapter.host_lock(paths.research_root / "state/codex-orchestrator.lock"):
            transition = engine.activate_scientific_successor(
                args.successor_of, prereg_rejection_sha256=args.prereg_rejection_sha256,
            )
        print(json.dumps(transition))
        return 0
    if args.once:
        res = run_continuous_loop(
            engine,
            max_cycles=1,
            poll_interval_seconds=0.0,
            max_transient_failures=1,
        )
        print(res)
        return 0
    if args.daemon:
        res = run_continuous_loop(
            engine,
            max_cycles=args.max_cycles,
            poll_interval_seconds=args.poll_interval,
            max_transient_failures=5,
        )
        print(res)
        return 0

    if not (args.bootstrap or args.upgrade_authority or args.readjudicate):
        parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

