"""Verify OS-level installation trust boundary for ProtoMind Autonomous Planner.

Read-only verification script. Does NOT create accounts, alter ACLs, or modify
Windows Scheduled Tasks. Explicitly distinguishes:
- READY_FOR_ADMIN_APPROVAL: code/design ready, awaiting UAC admin installation
- INSTALLATION_VERIFIED: dedicated accounts, ACLs, pinned binaries, cross-account
  denial, and disabled tasks verified (not yet active in production schedule)
- PRODUCTION_ACTIVE: installed, verified, AND scheduled tasks enabled & active
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys

PACKAGE_PARENT = Path(__file__).resolve().parent.parent.parent
if str(PACKAGE_PARENT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_PARENT))

from planner_ops.runtime_pins import load_manifest, verify_planner_runtime_pins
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
    """Strictly check on a single ACE line after `<principal>:` that `token` is present."""
    needle = principal.lower()
    tok = token.lower()
    for ln in lines:
        low = ln.lower()
        marker = f"{needle}:"
        idx = low.find(marker)
        if idx == -1:
            continue
        # Ensure principal token starts at line start, space, or domain backslash
        if idx > 0 and low[idx - 1] not in {" ", "\\", "\t"}:
            continue
        after_principal = low[idx + len(marker) :]
        if tok in after_principal:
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


def _file_matches_sha(path: Path, expected_sha: str) -> tuple[bool, str | None]:
    if not path.is_file():
        return False, None
    actual = hashlib.sha256(path.read_bytes()).hexdigest().lower()
    return actual == expected_sha.lower(), actual


def verify_install_boundary() -> dict:
    policy_path = Path(__file__).resolve().parent / "acl_policy.json"
    policy = json.loads(policy_path.read_bytes())
    manifest = load_manifest()
    runtime_pins = verify_planner_runtime_pins()
    provider_limits = inspect_provider_limits()

    expected_py_sha = manifest["windows_runtime_environment"]["python_sha256"].lower()
    expected_codex_sha = manifest["windows_runtime_environment"]["codex_sha256"].lower()

    sys_info = _ps_json(r"""
$id = [Security.Principal.WindowsIdentity]::GetCurrent()
$principal = New-Object Security.Principal.WindowsPrincipal($id)
$isAdmin = $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
$plannerUser = Get-LocalUser -Name 'ProtoMindPlanner' -ErrorAction SilentlyContinue
$evidenceUser = Get-LocalUser -Name 'ProtoMindEvidence' -ErrorAction SilentlyContinue
$adminMembers = @(Get-LocalGroupMember -Group 'Administrators' -ErrorAction SilentlyContinue | ForEach-Object { $_.Name.ToLower() })
$officialTask = Get-ScheduledTask -TaskName 'ProtoMind Codex Autonomous Research' -ErrorAction SilentlyContinue
$plannerTask = Get-ScheduledTask -TaskName 'ProtoMind Autonomous Planner' -ErrorAction SilentlyContinue
$evidenceTask = Get-ScheduledTask -TaskName 'ProtoMind Evidence Checkpoint' -ErrorAction SilentlyContinue
@{
    current_user = $id.Name
    is_administrator = $isAdmin
    planner_account_exists = ($null -ne $plannerUser)
    planner_account_enabled = if ($plannerUser) { $plannerUser.Enabled } else { $false }
    planner_in_administrators = ($adminMembers -match '\\protomindplanner$').Count -gt 0
    evidence_account_exists = ($null -ne $evidenceUser)
    evidence_account_enabled = if ($evidenceUser) { $evidenceUser.Enabled } else { $false }
    evidence_in_administrators = ($adminMembers -match '\\protomindevidence$').Count -gt 0
    official_task_present = ($null -ne $officialTask)
    official_task_state = if ($officialTask) { "$($officialTask.State)" } else { $null }
    official_task_user = if ($officialTask) { "$($officialTask.Principal.UserId)" } else { $null }
    official_task_wd = if ($officialTask -and $officialTask.Actions) { "$($officialTask.Actions[0].WorkingDirectory)" } else { $null }
    planner_task_present = ($null -ne $plannerTask)
    planner_task_state = if ($plannerTask) { "$($plannerTask.State)" } else { $null }
    evidence_task_present = ($null -ne $evidenceTask)
    evidence_task_state = if ($evidenceTask) { "$($evidenceTask.State)" } else { $null }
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
    evidence_dir_installed = (evidence_root / "checkpoints").is_dir() and (evidence_root / "logs").is_dir()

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
            f"전용 비관리자 Windows 계정 '{policy['dedicated_account']}' 및 '{policy['evidence_account']}' 생성 (대화형 SecureString 비밀번호, Administrators 제외)"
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
        # Strictly verify read-only dirs have NO (W), (M), or (F) grant for ProtoMindPlanner
        no_extra_write = True
        if planner_perm in {"R", "RX"}:
            for forbidden_tok in ("(w)", "(m)", "(f)"):
                if _has_principal_ace(lines, policy["dedicated_account"], forbidden_tok):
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
            f"Administrators 소유 보호 디렉터리 12개 설치 및 NTFS ACL 잠금 ({install_root}\\runtime[RX], bin[RX], inbox[R], staging-inbox[M], state[M], audit[M], role-records[M], logs[M], {evidence_root}\\checkpoints[Planner:R/Evidence:M], logs[Evidence:M])"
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
            "사전 백업(backup_before_install.ps1) 후 공식 연구 루트 5곳에 ProtoMindPlanner 전용 Explicit Deny NTFS ACL 적용(Home1 권한 불변) 및 verify_cross_account_denial.ps1 실행"
        )

    # 4. Machine-wide pinned Python 3.13.2 & standalone codex.exe SHA-256 verification (zero bypass!)
    machine_py_path = Path(r"C:\Program Files\Python313\python.exe")
    machine_codex_path = Path(r"C:\ProgramData\ProtoMindPlanner\bin\codex.exe")
    py_match, py_actual = _file_matches_sha(machine_py_path, expected_py_sha)
    codex_match, codex_actual = _file_matches_sha(machine_codex_path, expected_codex_sha)
    machine_deps_ok = py_match and codex_match
    checks["dedicated_account_runtime_dependencies"] = {
        "status": "PASS" if machine_deps_ok else "NEEDS_ADMIN_INSTALL",
        "machine_python_313": {
            "path": str(machine_py_path),
            "expected_sha256": expected_py_sha,
            "actual_sha256": py_actual,
            "pin_match": py_match,
        },
        "machine_codex_bin": {
            "path": str(machine_codex_path),
            "expected_sha256": expected_codex_sha,
            "actual_sha256": codex_actual,
            "pin_match": codex_match,
        },
        "note": "ProtoMindPlanner also requires its own WSL Ubuntu 26.04 distro (5 pinned hashes) and isolated Codex login via bootstrap_planner_account.ps1.",
    }
    if not machine_deps_ok:
        admin_required_items.append(
            "시스템 공용 Python 3.13.2(C:\\Program Files\\Python313\\python.exe, SHA-256 핀 일치) 설치, 고정 codex.exe(C:\\ProgramData\\ProtoMindPlanner\\bin\\codex.exe) 배치, 및 ProtoMindPlanner 전용 WSL Ubuntu·Codex 로그인 초기화"
        )

    # 5. Scheduled task non-collision check
    official_preserved = bool(
        isinstance(sys_info, dict)
        and sys_info.get("official_task_present")
        and sys_info.get("official_task_wd") == r"C:\pm-ag-workspace\ProtoMind-Growth-worktree"
    )
    planner_task_state = sys_info.get("planner_task_state") if isinstance(sys_info, dict) else None
    evidence_task_state = sys_info.get("evidence_task_state") if isinstance(sys_info, dict) else None
    checks["official_scheduler_non_collision"] = {
        "status": "PASS" if official_preserved else "FAIL",
        "official_task_name": policy["official_task_name"],
        "official_task_state": sys_info.get("official_task_state") if isinstance(sys_info, dict) else None,
        "planner_task_registered": bool(isinstance(sys_info, dict) and sys_info.get("planner_task_present")),
        "planner_task_state": planner_task_state,
        "evidence_task_registered": bool(isinstance(sys_info, dict) and sys_info.get("evidence_task_present")),
        "evidence_task_state": evidence_task_state,
    }

    # 6. Provider billing hard-cap transparency
    checks["provider_usage_limit_transparency"] = {
        "status": "PASS_WITH_LIMITATION",
        "provider_limits": provider_limits,
    }

    install_ready = acct_ok and ev_acct_ok and all_dir_acls_ok and acl_deny_ok and machine_deps_ok and official_preserved
    tasks_enabled = (planner_task_state == "Ready" and evidence_task_state == "Ready")

    if install_ready and tasks_enabled:
        lifecycle_stage = "PRODUCTION_ACTIVE"
    elif install_ready:
        lifecycle_stage = "INSTALLATION_VERIFIED"
    else:
        lifecycle_stage = "READY_FOR_ADMIN_APPROVAL"

    if not install_ready:
        admin_required_items.append(
            "위 관리자 설치 적용 후 post_install_acceptance.py 및 사후 독립 감사 PASS 확인 시에만 '\\ProtoMind Autonomous Planner' 및 '\\ProtoMind Evidence Checkpoint' 활성화"
        )

    return {
        "verdict": "PASS" if install_ready else "NEEDS_ADMIN_INSTALL",
        "lifecycle_stage": lifecycle_stage,
        "stage_flags": {
            "READY_FOR_ADMIN_APPROVAL": True,
            "INSTALLATION_VERIFIED": install_ready,
            "PRODUCTION_ACTIVE": bool(install_ready and tasks_enabled),
        },
        "production_scheduler_eligible": install_ready,
        "system_observation": sys_info,
        "runtime_pins": runtime_pins,
        "checks": checks,
        "admin_required_items": admin_required_items,
    }


if __name__ == "__main__":
    print(json.dumps(verify_install_boundary(), ensure_ascii=False, indent=2))
