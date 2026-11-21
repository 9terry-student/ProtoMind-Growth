"""Verify OS-level installation trust boundary for ProtoMind Autonomous Planner.

Read-only verification script. Does NOT create accounts, alter ACLs, or modify
Windows Scheduled Tasks. Reports PASS only if all OS-level isolation requirements
are actually installed and verified; otherwise reports NEEDS_ADMIN_INSTALL with
the exact list of administrator-required setup items.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

PACKAGE_PARENT = Path(__file__).resolve().parent.parent.parent
if str(PACKAGE_PARENT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_PARENT))

from planner_ops.runtime_pins import verify_planner_runtime_pins
from planner_ops.usage_gate import inspect_provider_limits


def _ps_json(script: str) -> object:
    proc = subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
        capture_output=True, text=True, timeout=20, check=False,
    )
    out = proc.stdout.strip()
    if proc.returncode != 0 or not out:
        return {"error": proc.stderr.strip() or f"rc={proc.returncode}"}
    return json.loads(out)


def verify_install_boundary() -> dict:
    policy_path = Path(__file__).resolve().parent / "acl_policy.json"
    policy = json.loads(policy_path.read_bytes())

    runtime_pins = verify_planner_runtime_pins()
    provider_limits = inspect_provider_limits()

    sys_info = _ps_json(r"""
$id = [Security.Principal.WindowsIdentity]::GetCurrent()
$principal = New-Object Security.Principal.WindowsPrincipal($id)
$isAdmin = $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
$plannerUser = Get-LocalUser -Name 'ProtoMindPlanner' -ErrorAction SilentlyContinue
$evidenceUser = Get-LocalUser -Name 'ProtoMindEvidence' -ErrorAction SilentlyContinue
$officialTask = Get-ScheduledTask -TaskName 'ProtoMind Codex Autonomous Research' -ErrorAction SilentlyContinue
$plannerTask = Get-ScheduledTask -TaskName 'ProtoMind Autonomous Planner' -ErrorAction SilentlyContinue
@{
    current_user = $id.Name
    is_administrator = $isAdmin
    planner_account_exists = ($null -ne $plannerUser)
    planner_account_enabled = if ($plannerUser) { $plannerUser.Enabled } else { $false }
    evidence_account_exists = ($null -ne $evidenceUser)
    official_task_present = ($null -ne $officialTask)
    official_task_state = if ($officialTask) { "$($officialTask.State)" } else { $null }
    official_task_user = if ($officialTask) { "$($officialTask.Principal.UserId)" } else { $null }
    official_task_wd = if ($officialTask -and $officialTask.Actions) { "$($officialTask.Actions[0].WorkingDirectory)" } else { $null }
    planner_task_present = ($null -ne $plannerTask)
    planner_task_state = if ($plannerTask) { "$($plannerTask.State)" } else { $null }
} | ConvertTo-Json -Depth 4
""")

    install_root = Path(policy["install_root"])
    evidence_root = Path(policy["evidence_root"])
    runtime_installed = (install_root / "runtime" / "planner_ops" / "runtime" / "planner.py").is_file()
    evidence_dir_installed = (evidence_root / "checkpoints").is_dir()

    admin_required_items: list[str] = []
    checks: dict[str, dict] = {}

    # 1. Dedicated Windows account
    acct_ok = bool(isinstance(sys_info, dict) and sys_info.get("planner_account_exists"))
    checks["dedicated_windows_account"] = {
        "status": "PASS" if acct_ok else "NEEDS_ADMIN_INSTALL",
        "account": policy["dedicated_account"],
        "observed": acct_ok,
    }
    if not acct_ok:
        admin_required_items.append(
            f"전용 비관리자 Windows 계정 '{policy['dedicated_account']}' 생성 (install_planner_account_and_acls.ps1)"
        )

    # 2. Protected runtime installation under C:\ProgramData\ProtoMindPlanner\runtime
    checks["protected_runtime_install"] = {
        "status": "PASS" if runtime_installed else "NEEDS_ADMIN_INSTALL",
        "path": str(install_root / "runtime"),
        "observed": runtime_installed,
    }
    if not runtime_installed:
        admin_required_items.append(
            f"Administrators 소유 읽기 전용 런타임 디렉터리 '{install_root}\\runtime' 설치 및 ACL 잠금"
        )

    # 3. Official research roots explicit Deny ACL for dedicated account
    acl_ok = False
    acl_details: dict[str, str] = {}
    if acct_ok:
        all_denied = True
        for root_str in policy["deny_official_roots"]:
            if Path(root_str).exists():
                proc = subprocess.run(
                    ["icacls.exe", root_str], capture_output=True, text=True, timeout=15, check=False,
                )
                has_deny = f"{policy['dedicated_account']}:(OI)(CI)(DENY)" in proc.stdout or (
                    policy["dedicated_account"] in proc.stdout and "(DENY)" in proc.stdout
                )
                acl_details[root_str] = "DENY_PRESENT" if has_deny else "DENY_MISSING"
                if not has_deny:
                    all_denied = False
        acl_ok = all_denied
    checks["official_roots_deny_acl"] = {
        "status": "PASS" if acl_ok else "NEEDS_ADMIN_INSTALL",
        "details": acl_details if acl_details else "dedicated account not created",
    }
    if not acl_ok:
        admin_required_items.append(
            "공식 연구 루트(C:\\pm-ag-workspace\\research, ProtoMind-Growth-worktree, pm-autonomous-research, pm-e0-development)에 대한 전용 계정 Explicit Deny NTFS ACL 적용 및 실제 계정 접근 거부 시험"
        )

    # 4. Separate external evidence custody principal / protected checkpoint directory
    ev_acct_ok = bool(isinstance(sys_info, dict) and sys_info.get("evidence_account_exists") and evidence_dir_installed)
    checks["external_evidence_principal"] = {
        "status": "PASS" if ev_acct_ok else "NEEDS_ADMIN_INSTALL",
        "account": policy["evidence_account"],
        "checkpoint_dir": str(evidence_root / "checkpoints"),
        "observed": ev_acct_ok,
    }
    if not ev_acct_ok:
        admin_required_items.append(
            f"별도 외부 증거 기록 계정 '{policy['evidence_account']}' 및 보호 체크포인트 디렉터리 '{evidence_root}\\checkpoints' 구성"
        )

    # 5. Scheduled task non-collision check
    official_preserved = bool(
        isinstance(sys_info, dict)
        and sys_info.get("official_task_present")
        and sys_info.get("official_task_wd") == r"C:\pm-ag-workspace\ProtoMind-Growth-worktree"
    )
    checks["official_scheduler_non_collision"] = {
        "status": "PASS" if official_preserved else "FAIL",
        "official_task_name": policy["official_task_name"],
        "official_task_state": sys_info.get("official_task_state") if isinstance(sys_info, dict) else None,
        "planner_task_registered": sys_info.get("planner_task_present") if isinstance(sys_info, dict) else None,
    }

    # 6. Provider billing hard-cap transparency
    checks["provider_usage_limit_transparency"] = {
        "status": "PASS_WITH_LIMITATION",
        "provider_limits": provider_limits,
    }
    admin_required_items.append(
        "외부 모델 공급자 측 지출 상한(API 프로젝트 하드 캡 또는 별도 추론 프록시 한도) 확인 — ChatGPT 구독 인증에서는 로컬에서 달러 상한을 강제·증명할 수 없음"
    )

    # 7. Dedicated scheduled task registration (only after items 1-4 pass)
    if not (acct_ok and runtime_installed and acl_ok):
        admin_required_items.append(
            "위 관리자 설치 항목 적용 및 재감사 PASS 이후, 전용 계정(ProtoMindPlanner)으로 Windows 예약 작업 '\\ProtoMind Autonomous Planner' 등록 (ProtoMind_Planner_Task.xml)"
        )

    install_ready = acct_ok and runtime_installed and acl_ok and ev_acct_ok and official_preserved
    return {
        "verdict": "PASS" if install_ready else "NEEDS_ADMIN_INSTALL",
        "production_scheduler_eligible": install_ready,
        "system_observation": sys_info,
        "runtime_pins": runtime_pins,
        "checks": checks,
        "admin_required_items": admin_required_items,
    }


if __name__ == "__main__":
    print(json.dumps(verify_install_boundary(), ensure_ascii=False, indent=2))
