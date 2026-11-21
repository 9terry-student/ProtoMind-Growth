"""Verify OS-level installation trust boundary for ProtoMind Autonomous Planner.

Read-only verification script. Does NOT create accounts, alter ACLs, or modify
Windows Scheduled Tasks. Inspects:
- Dedicated non-admin accounts (ProtoMindPlanner, ProtoMindEvidence) & Administrators exclusion
- Protected Administrators-owned runtime install & minimal file layout (no tests/admin_setup)
- Per-line NTFS ACE verification on every policy directory (inbox, staging-inbox, state, audit, etc.)
- Per-line explicit DENY ACE verification on every official research/executor root
- Machine-wide Python/Codex provisioning visibility for ProtoMindPlanner
- Official Task Scheduler non-collision
- Provider billing cap honesty
"""

from __future__ import annotations

import json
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


def _icacls_lines(path_str: str) -> list[str]:
    proc = subprocess.run(
        ["icacls.exe", path_str], capture_output=True, text=True, timeout=15, check=False,
    )
    if proc.returncode != 0:
        return []
    return [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]


def _has_principal_ace(lines: list[str], principal: str, token: str) -> bool:
    """Strictly check on a single ACE line that `principal` has `token` (no cross-line false positives)."""
    needle = principal.lower()
    tok = token.lower()
    for ln in lines:
        low = ln.lower()
        # ACE lines have format: [path ]DOMAIN\Principal:(...)(...)
        if f"\\{needle}:" in low or low.startswith(f"{needle}:") or f" {needle}:" in low:
            after_colon = low.split(":", 1)[1] if ":" in low else ""
            if tok in after_colon:
                return True
    return False


def _owner_is_administrators(path_str: str) -> bool:
    res = _ps_json(
        f"$acl = Get-Acl -LiteralPath '{path_str}' -ErrorAction SilentlyContinue; "
        f"if ($acl) {{ @{{ owner = $acl.Owner }} | ConvertTo-Json }} else {{ '{{}}' }}"
    )
    if not isinstance(res, dict):
        return False
    owner = str(res.get("owner", "")).lower()
    return owner.endswith("\\administrators") or owner == "administrators"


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
$adminMembers = @(Get-LocalGroupMember -Group 'Administrators' -ErrorAction SilentlyContinue | ForEach-Object { $_.Name.ToLower() })
$officialTask = Get-ScheduledTask -TaskName 'ProtoMind Codex Autonomous Research' -ErrorAction SilentlyContinue
$plannerTask = Get-ScheduledTask -TaskName 'ProtoMind Autonomous Planner' -ErrorAction SilentlyContinue
@{
    current_user = $id.Name
    is_administrator = $isAdmin
    planner_account_exists = ($null -ne $plannerUser)
    planner_account_enabled = if ($plannerUser) { $plannerUser.Enabled } else { $false }
    planner_in_administrators = ($adminMembers -match '\\protomindplanner$').Count -gt 0
    evidence_account_exists = ($null -ne $evidenceUser)
    evidence_in_administrators = ($adminMembers -match '\\protomindevidence$').Count -gt 0
    machine_python_exists = (Test-Path -LiteralPath 'C:\Program Files\Python313\python.exe')
    machine_codex_exists = (Test-Path -LiteralPath 'C:\ProgramData\ProtoMindPlanner\bin\codex.exe')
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
    runtime_pkg = install_root / "runtime" / "planner_ops"
    runtime_installed = (
        (runtime_pkg / "runtime" / "planner.py").is_file()
        and (runtime_pkg / "runtime" / "run.sh").is_file()
        and not (runtime_pkg / "tests").exists()
        and not (runtime_pkg / "admin_setup").exists()
    )
    evidence_dir_installed = (evidence_root / "checkpoints").is_dir()

    admin_required_items: list[str] = []
    checks: dict[str, dict] = {}

    # 1. Dedicated non-admin Windows accounts (both Planner and Evidence)
    acct_ok = bool(
        isinstance(sys_info, dict)
        and sys_info.get("planner_account_exists")
        and not sys_info.get("planner_in_administrators")
    )
    ev_acct_ok = bool(
        isinstance(sys_info, dict)
        and sys_info.get("evidence_account_exists")
        and not sys_info.get("evidence_in_administrators")
    )
    checks["dedicated_windows_accounts"] = {
        "status": "PASS" if (acct_ok and ev_acct_ok) else "NEEDS_ADMIN_INSTALL",
        "planner_account": {"name": policy["dedicated_account"], "exists_non_admin": acct_ok},
        "evidence_account": {"name": policy["evidence_account"], "exists_non_admin": ev_acct_ok},
    }
    if not (acct_ok and ev_acct_ok):
        admin_required_items.append(
            f"전용 비관리자 Windows 계정 '{policy['dedicated_account']}' 및 '{policy['evidence_account']}' 생성 (Administrators 그룹 제외)"
        )

    # 2. Protected Administrators-owned runtime & directory ACL verification
    dir_acl_results: dict[str, dict] = {}
    all_dir_acls_ok = runtime_installed and evidence_dir_installed
    for dir_str, expected in policy["directory_acls"].items():
        p = Path(dir_str)
        if not p.is_dir():
            dir_acl_results[dir_str] = {"exists": False, "ok": False}
            all_dir_acls_ok = False
            continue
        lines = _icacls_lines(dir_str)
        owner_ok = _owner_is_administrators(dir_str)
        planner_perm = expected.get(policy["dedicated_account"])
        evidence_perm = expected.get(policy["evidence_account"])
        p_ok = _has_principal_ace(lines, policy["dedicated_account"], f"({planner_perm})") if planner_perm else True
        e_ok = _has_principal_ace(lines, policy["evidence_account"], f"({evidence_perm})") if evidence_perm else True
        # Ensure ProtoMindPlanner does NOT have Modify/Full on read-only dirs (runtime, inbox, checkpoints)
        no_extra_write = True
        if planner_perm in {"R", "RX"}:
            if _has_principal_ace(lines, policy["dedicated_account"], "(m)") or _has_principal_ace(
                lines, policy["dedicated_account"], "(f)"
            ):
                no_extra_write = False
        ok = owner_ok and p_ok and e_ok and no_extra_write
        dir_acl_results[dir_str] = {
            "exists": True,
            "owner_administrators": owner_ok,
            "planner_ace_ok": p_ok,
            "evidence_ace_ok": e_ok,
            "no_unauthorized_write": no_extra_write,
            "ok": ok,
        }
        if not ok:
            all_dir_acls_ok = False

    checks["protected_runtime_and_directory_acls"] = {
        "status": "PASS" if all_dir_acls_ok else "NEEDS_ADMIN_INSTALL",
        "runtime_minimal_installed": runtime_installed,
        "directories": dir_acl_results,
    }
    if not all_dir_acls_ok:
        admin_required_items.append(
            f"Administrators 소유 보호 디렉터리 설치 및 NTFS ACL 잠금 ({install_root}\\runtime, inbox[R], staging-inbox[M], state[M], audit[M], role-records[M], logs[M], {evidence_root}\\checkpoints[Planner:R/Evidence:M])"
        )

    # 3. Official research roots per-line explicit DENY ACL for dedicated account
    acl_deny_ok = False
    acl_details: dict[str, str] = {}
    if acct_ok:
        all_denied = True
        for root_str in policy["deny_official_roots"]:
            if Path(root_str).exists():
                lines = _icacls_lines(root_str)
                has_deny = _has_principal_ace(lines, policy["dedicated_account"], "(deny)")
                acl_details[root_str] = "DENY_PRESENT" if has_deny else "DENY_MISSING"
                if not has_deny:
                    all_denied = False
        acl_deny_ok = all_denied
    checks["official_roots_deny_acl"] = {
        "status": "PASS" if acl_deny_ok else "NEEDS_ADMIN_INSTALL",
        "details": acl_details if acl_details else "dedicated account not created",
    }
    if not acl_deny_ok:
        admin_required_items.append(
            "공식 연구 루트(C:\\pm-ag-workspace\\research, ProtoMind-Growth-worktree, pm-autonomous-research, pm-e0-development, pm-codex-orchestrator)에 대한 전용 계정 Explicit Deny NTFS ACL 적용 및 실제 계정 접근 거부 시험"
        )

    # 4. Machine-wide Python & Codex provisioning for dedicated account
    machine_deps_ok = bool(
        isinstance(sys_info, dict)
        and sys_info.get("machine_python_exists")
        and sys_info.get("machine_codex_exists")
    )
    checks["dedicated_account_runtime_dependencies"] = {
        "status": "PASS" if machine_deps_ok else "NEEDS_ADMIN_INSTALL",
        "machine_python_313": bool(isinstance(sys_info, dict) and sys_info.get("machine_python_exists")),
        "machine_codex_bin": bool(isinstance(sys_info, dict) and sys_info.get("machine_codex_exists")),
        "note": "Dedicated account also requires its own WSL Ubuntu distro & Codex auth provisioning.",
    }
    if not machine_deps_ok:
        admin_required_items.append(
            "전용 계정(ProtoMindPlanner)에서 실행 가능한 시스템 공용 Python 3.13(C:\\Program Files\\Python313\\python.exe), 고정 codex.exe(C:\\ProgramData\\ProtoMindPlanner\\bin\\codex.exe) 및 전용 WSL Ubuntu 배포판·Codex 인증 프로비저닝"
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

    install_ready = acct_ok and ev_acct_ok and all_dir_acls_ok and acl_deny_ok and machine_deps_ok and official_preserved
    if not install_ready:
        admin_required_items.append(
            "위 관리자 설치 항목 적용, 실제 계정 접근 거부 시험 및 재감사 PASS 이후, 전용 계정(ProtoMindPlanner)으로 '\\ProtoMind Autonomous Planner' 예약 작업(reconcile-only) 및 ProtoMindEvidence 체크포인트 작업 등록"
        )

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
