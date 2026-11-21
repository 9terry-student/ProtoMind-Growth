r"""Post-install acceptance checklist & gate verifier for ProtoMind Autonomous Planner.

Run ONLY AFTER the administrator approves and executes:
  1. install_planner_account_and_acls.ps1 -RegisterDisabledTasks
  2. bootstrap_planner_account.ps1 (ProtoMindPlanner WSL Ubuntu + Codex login)
  3. Exporter basis.json -> C:\ProgramData\ProtoMindPlanner\inbox\basis.json
  4. ProtoMindEvidence genesis checkpoint
  5. verify_cross_account_denial.ps1

Aggregates all 8 post-install gates required before enabling the disabled
\ProtoMind Autonomous Planner and \ProtoMind Evidence Checkpoint tasks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

PACKAGE_PARENT = Path(__file__).resolve().parent.parent.parent
if str(PACKAGE_PARENT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_PARENT))

from planner_ops.admin_setup.verify_install_boundary import verify_install_boundary
from planner_ops.admin_setup.verify_runtime_dependencies import verify_all_runtime_dependencies
from planner_ops.custody import (
    AuditChain,
    load_verified_planner_history,
    reconcile_external_checkpoint,
    verify_role_records,
)
from planner_ops.runtime_pins import verify_planner_runtime_pins
from planner_ops.usage_gate import UsageLedger


def check_official_immutability(before_manifest: Path) -> dict:
    entries = json.loads(before_manifest.read_bytes())
    changed, missing = [], []
    for item in entries:
        p = Path(item["Path"])
        if not p.is_file():
            missing.append(item["Path"])
            continue
        actual = hashlib.sha256(p.read_bytes()).hexdigest().upper()
        if actual != item["Hash"].upper():
            changed.append(item["Path"])
    return {
        "status": "PASS" if (not changed and not missing) else "FAIL",
        "checked": len(entries),
        "changed_count": len(changed),
        "missing_count": len(missing),
    }


def evaluate_post_install(
    *,
    install_root: Path = Path(r"C:\ProgramData\ProtoMindPlanner"),
    checkpoint_path: Path = Path(r"C:\ProgramData\ProtoMindEvidence\checkpoints\planner_checkpoint.json"),
    denial_receipt_path: Path = Path(r"C:\pm-planner-ops-evidence\cross-account-denial-receipt.json"),
    official_before_path: Path = Path(r"C:\pm-planner-ops-evidence\official-before.json"),
    stop_receipt_path: Path | None = None,
    usage_wait_receipt_path: Path | None = None,
) -> dict:
    gates: dict[str, dict] = {}

    # Gate 1: OS Installation Boundary
    boundary = verify_install_boundary()
    gates["1_install_boundary"] = {
        "status": "PASS" if boundary["verdict"] == "PASS" else "FAIL",
        "verdict": boundary["verdict"],
    }

    # Gate 2: Machine-wide runtime & WSL dependency pins (zero bypass)
    installed_runtime = install_root / "runtime" / "planner_ops" / "runtime"
    if installed_runtime.is_dir():
        deps = verify_all_runtime_dependencies(
            runtime_dir=installed_runtime,
            require_machine_wide_paths=True,
        )
        gates["2_pinned_dependencies"] = {"status": deps["verdict"], "details": deps}
    else:
        gates["2_pinned_dependencies"] = {"status": "FAIL", "reason": "installed runtime directory missing"}

    # Gate 3: Live cross-account official data denial receipt
    if denial_receipt_path.is_file():
        denial = json.loads(denial_receipt_path.read_bytes())
        gates["3_cross_account_denial"] = {
            "status": "PASS" if denial.get("verdict") == "PASS" else "FAIL",
            "receipt_sha256": hashlib.sha256(denial_receipt_path.read_bytes()).hexdigest(),
            "home1_preserved": denial.get("home1_official_access_preserved"),
        }
    else:
        gates["3_cross_account_denial"] = {"status": "FAIL", "reason": f"missing {denial_receipt_path}"}

    # Gate 4: External checkpoint reconciliation + role-record cross-check
    if not installed_runtime.is_dir():
        gates["4_live_codex_and_external_checkpoint"] = {
            "status": "FAIL",
            "reason": f"installed runtime directory missing: {installed_runtime}",
        }
    else:
        try:
            pins = verify_planner_runtime_pins(installed_runtime)
            state_dir = install_root / "state"
            audit_dir = install_root / "audit"
            records_dir = install_root / "role-records"
            chain = AuditChain(audit_dir / "audit_chain.jsonl")
            ledger = UsageLedger(audit_dir / "usage_ledger.json")
            events = load_verified_planner_history(state_dir)
            rec = verify_role_records(records_dir, audit_chain=chain, history_events=events)
            cust = reconcile_external_checkpoint(
                state_dir=state_dir,
                audit_chain=chain,
                usage_ledger=ledger,
                external_checkpoint_path=checkpoint_path,
                runtime_pins=pins,
            )
            has_live_progress = len(events) >= 4 and rec["audit_cross_checked"] >= 2 and cust["checkpoint_present"]
            gates["4_live_codex_and_external_checkpoint"] = {
                "status": "PASS" if has_live_progress else "PENDING_LIVE_WAKE",
                "history_events": len(events),
                "records_cross_checked": rec["audit_cross_checked"],
                "checkpoint_present": cust["checkpoint_present"],
            }
        except Exception as exc:
            gates["4_live_codex_and_external_checkpoint"] = {"status": "FAIL", "error": str(exc)}

    # Gate 5: Post-install STOP cancellation receipt (must use installed bin\codex.exe, never Home1 staging)
    expected_installed_codex = str((install_root / "bin" / "codex.exe").resolve()).lower()
    if stop_receipt_path and stop_receipt_path.is_file():
        sr = json.loads(stop_receipt_path.read_bytes())
        codex_used = str(sr.get("codex_pin", {}).get("codex_path", "")).lower()
        ok_stop = (
            sr.get("receipt", {}).get("reason") == "STOPPED"
            and sr.get("receipt", {}).get("active_processes") == 0
            and codex_used == expected_installed_codex
        )
        gates["5_stop_cancellation"] = {
            "status": "PASS" if ok_stop else "FAIL",
            "codex_path_matches_installed": codex_used == expected_installed_codex,
            "receipt": sr.get("receipt"),
        }
    else:
        gates["5_stop_cancellation"] = {"status": "PENDING_EVIDENCE", "reason": "supply --stop-receipt from installed ProtoMindPlanner"}

    # Gate 6: Post-install constrained usage wait receipt (must use installed runtime, never Home1 staging)
    expected_installed_rt = str(installed_runtime.resolve()).lower()
    if usage_wait_receipt_path and usage_wait_receipt_path.is_file():
        uw = json.loads(usage_wait_receipt_path.read_bytes())
        rt_used = str(uw.get("runtime_pins", {}).get("runtime_dir", "")).lower()
        ok_uw = (
            uw.get("status") == "USAGE_LIMIT_WAIT"
            and uw.get("calls_dispatched_this_wake") == 0
            and rt_used == expected_installed_rt
        )
        gates["6_usage_limit_wait"] = {
            "status": "PASS" if ok_uw else "FAIL",
            "runtime_dir_matches_installed": rt_used == expected_installed_rt,
            "wait_reason": uw.get("wait_reason"),
        }
    else:
        gates["6_usage_limit_wait"] = {"status": "PENDING_EVIDENCE", "reason": "supply --usage-wait-receipt from installed ProtoMindPlanner"}

    # Gate 7: Official 1,340-file immutability & official scheduled task preservation
    if official_before_path.is_file():
        imm = check_official_immutability(official_before_path)
        task_ok = boundary["checks"]["official_scheduler_non_collision"]["status"] == "PASS"
        gates["7_official_immutability"] = {
            "status": "PASS" if (imm["status"] == "PASS" and task_ok) else "FAIL",
            "files": imm,
            "official_task_intact": task_ok,
        }
    else:
        gates["7_official_immutability"] = {"status": "FAIL", "reason": f"missing {official_before_path}"}

    # Gate 8: Disabled-until-verified scheduler state check
    p_state = boundary["checks"]["official_scheduler_non_collision"].get("planner_task_state")
    e_state = boundary["checks"]["official_scheduler_non_collision"].get("evidence_task_state")
    gates["8_scheduler_separation"] = {
        "status": "PASS" if (p_state in {"Disabled", "Ready"} and e_state in {"Disabled", "Ready"}) else "PENDING_TASK_REGISTRATION",
        "planner_task_state": p_state,
        "evidence_task_state": e_state,
    }

    all_pass = all(g["status"] == "PASS" for g in gates.values())
    prod_active = all_pass and p_state == "Ready" and e_state == "Ready"
    return {
        "verdict": "PASS" if all_pass else "HOLD",
        "stage_flags": {
            "READY_FOR_ADMIN_APPROVAL": True,
            "INSTALLATION_VERIFIED": all_pass,
            "PRODUCTION_ACTIVE": prod_active,
        },
        "authorize_task_activation": all_pass,
        "gates": gates,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Post-install acceptance verifier for ProtoMind Planner")
    parser.add_argument("--install-root", type=Path, default=Path(r"C:\ProgramData\ProtoMindPlanner"))
    parser.add_argument("--checkpoint", type=Path, default=Path(r"C:\ProgramData\ProtoMindEvidence\checkpoints\planner_checkpoint.json"))
    parser.add_argument("--denial-receipt", type=Path, default=Path(r"C:\pm-planner-ops-evidence\cross-account-denial-receipt.json"))
    parser.add_argument("--official-before", type=Path, default=Path(r"C:\pm-planner-ops-evidence\official-before.json"))
    parser.add_argument("--stop-receipt", type=Path, default=None)
    parser.add_argument("--usage-wait-receipt", type=Path, default=None)
    args = parser.parse_args(argv)

    result = evaluate_post_install(
        install_root=args.install_root,
        checkpoint_path=args.checkpoint,
        denial_receipt_path=args.denial_receipt,
        official_before_path=args.official_before,
        stop_receipt_path=args.stop_receipt,
        usage_wait_receipt_path=args.usage_wait_receipt,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["verdict"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
