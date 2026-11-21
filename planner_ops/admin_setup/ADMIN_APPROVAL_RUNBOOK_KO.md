# ProtoMind Planner — 관리자 승인 및 운영 설치 절차서

## 1. 운영 단계 정의 (명확한 상태 구분)

| 단계 | 의미 | 현재 상태 |
|---|---|---|
| **`READY_FOR_ADMIN_APPROVAL`** | 코드·샌드박스 감사 PASS, 무평문 비밀번호 인증 경로, 사전 백업·롤백 스크립트, 핀 검증기, 비활성 예약 작업 정의 및 사후 수용 시험 준비 완료. **실제 계정/ACL/예약 작업 변경 0건.** | **YES (현재 단계)** |
| **`INSTALLATION_VERIFIED`** | 관리자 승인 하에 계정·ACL·공용 Python/Codex/WSL 설치 완료 + 독립 설치 감사 PASS + 공식 데이터 접근 거부·실제 Codex 기동·STOP·사용량 대기·외부 체크포인트·중단 복구·재기동 후속 선택 검증 통과. (예약 작업은 아직 비활성) | **NO (관리자 승인 대기)** |
| **`PRODUCTION_ACTIVE`** | `INSTALLATION_VERIFIED` 통과 후 `\ProtoMind Autonomous Planner` 및 `\ProtoMind Evidence Checkpoint`가 활성화되어 기존 5분 공식 작업과 비충돌 병행 운영 중. | **NO (보류)** |

---

## 2. 관리자 승인이 필요한 예상 변경 목록

### A. 신규 비관리자 Windows 계정 (2개, `Administrators` 제외)
- `ProtoMindPlanner` — Planner 오케스트레이터·WSL 격리 Planner·Codex 역할 쿠리어 전용
- `ProtoMindEvidence` — 외부 체크포인트(`C:\ProgramData\ProtoMindEvidence\checkpoints\planner_checkpoint.json`) 기록 전용
- **인증 보안 원칙:** 비밀번호는 `Read-Host -AsSecureString`으로 메모리 내에서만 입력받으며, **절대 콘솔 출력·로그·파일·프로세스 인자에 평문으로 남기지 않는다.**

### B. 신규 디렉터리 및 NTFS ACL (12개, 소유자 `Administrators`)
- `C:\ProgramData\ProtoMindPlanner` (`RX`), `\runtime` (`RX`, 최소 운영 파일만 배치), `\bin` (`RX`, 고정 `codex.exe`)
- `C:\ProgramData\ProtoMindPlanner\inbox` (`ProtoMindPlanner: R`, `Home1: M`)
- `C:\ProgramData\ProtoMindPlanner\{staging-inbox, state, audit, role-records, logs}` (`ProtoMindPlanner: M`, `ProtoMindEvidence: R`, `Home1: R`)
- `C:\ProgramData\ProtoMindEvidence` (`RX`), `\checkpoints` (`ProtoMindEvidence: M`, `ProtoMindPlanner: R`), `\logs` (`ProtoMindEvidence: M`, `ProtoMindPlanner: R`)
- `C:\ProgramData\ProtoMindBackup\pre-install-<UTC>` (`Administrators/SYSTEM` 전용, 사전 ACL·SDDL·보안 정책·공식 작업 XML 백업)

### C. 공식 루트 Explicit Deny ACL (5개 — `Home1` 권한 불변)
- `C:\pm-ag-workspace\research`
- `C:\pm-ag-workspace\ProtoMind-Growth-worktree`
- `C:\pm-autonomous-research`
- `C:\pm-e0-development`
- `C:\pm-codex-orchestrator`
- 위 5개 루트에 **`ProtoMindPlanner` SID에 대한 Explicit Deny(F) ACE만 추가**한다. `Home1`의 기존 ACE는 단 1건도 수정·삭제하지 않는다.

### D. 로컬 보안 정책 & 시스템 공용 런타임
- `SeBatchLogonRight` ("일괄 작업으로 로그온")에 `ProtoMindPlanner`, `ProtoMindEvidence` 추가 (`secpol_before.cfg` 사전 백업).
- 시스템 공용 Python 3.13.2 (`C:\Program Files\Python313\python.exe`, SHA-256 `7d96a4ed35d6e596cd9dd8933feafc66349cc21f75be3b15c89fd336e50140c1`).
- 고정 `codex.exe` 복사 (`C:\ProgramData\ProtoMindPlanner\bin\codex.exe`, SHA-256 `4069acdd8d101830f63ea5e2775883bfecf8a152ae87ee1b0ef9f14204f850f9`).

### E. 신규 Windows 예약 작업 (2개, **초기 등록 시 `Disabled` 상태 유지**)
- `\ProtoMind Autonomous Planner` (`ProtoMindPlanner`, 30분 주기 `:00/:30`, `PT10M` 상한, `IgnoreNew`, `wscript.exe` 무창 실행, `-CheckpointMode reconcile-only`)
- `\ProtoMind Evidence Checkpoint` (`ProtoMindEvidence`, 30분 주기 `:10/:40` +10분 오프셋, `PT5M` 상한, `IgnoreNew`, `wscript.exe` 무창 실행, `-Action write-checkpoint`)
- **기존 `\ProtoMind Codex Autonomous Research` (5분 주기, `Home1`)는 변경하지 않는다.**

---

## 3. 관리자 승인 후 실행 명령 (순서대로 실행)

### 단계 3-1. 시스템 공용 Python 3.13.2 설치 (관리자 PowerShell)
공식 Python 3.13.2 64-bit 설치 파일(`python-3.13.2-amd64.exe`)로 시스템 공용 경로에 설치(해시 핀 우회 금지):
```powershell
.\python-3.13.2-amd64.exe /quiet InstallAllUsers=1 TargetDir="C:\Program Files\Python313" PrependPath=0 Include_test=0
(Get-FileHash "C:\Program Files\Python313\python.exe" -Algorithm SHA256).Hash.ToLower()
# 기대값: 7d96a4ed35d6e596cd9dd8933feafc66349cc21f75be3b15c89fd336e50140c1
```

### 단계 3-2. Dry-Run 사전 점검 (`-WhatIf`, 변경 없음)
```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "C:\pm-planner-ops-repo\planner_ops\admin_setup\install_planner_account_and_acls.ps1" -RegisterDisabledTasks -WhatIf
```

### 단계 3-3. 실제 설치 실행 (관리자 PowerShell — 백업·계정·ACL·비활성 작업 등록)
```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "C:\pm-planner-ops-repo\planner_ops\admin_setup\install_planner_account_and_acls.ps1" -RegisterDisabledTasks
```
*(실행 중 `ProtoMindPlanner`, `ProtoMindEvidence` 비밀번호를 화면 비표시 `Read-Host -AsSecureString`으로만 입력받는다.)*

### 단계 3-4. `ProtoMindPlanner` 전용 WSL Ubuntu 26.04 및 Codex 인증 초기화 (대화형)
```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "C:\pm-planner-ops-repo\planner_ops\admin_setup\bootstrap_planner_account.ps1"
```
열린 `ProtoMindPlanner` 전용 창에서:
1. 전용 WSL2 Ubuntu 26.04 배포판 설치/임포트 (`Home1` 홈 파일 복사 금지) 및 고정 패키지 설치 (`bubblewrap=0.11.1-1`, `libseccomp2=2.6.0-2ubuntu5`, `python3.14=3.14.4-1`, `util-linux=2.41.3-3ubuntu2`, `rust-coreutils=0.8.0-0ubuntu3`)
2. `"C:\Program Files\Python313\python.exe" "C:\pm-planner-ops-repo\planner_ops\admin_setup\verify_runtime_dependencies.py" --machine-wide` 실행 -> `verdict: PASS` 확인 (해시 불일치 시 우회 금지, 원인 조사)
3. `"C:\ProgramData\ProtoMindPlanner\bin\codex.exe" login` 완료 및 `codex.exe login status` 확인

### 단계 3-5. 승인된 `basis.json` 내보내기 (`Home1`) 및 제네시스 체크포인트 생성 (`ProtoMindEvidence`)
*(Windows 작업 스케줄러는 `Disabled` 작업에 대한 `Start-ScheduledTask`를 `0x80070422`로 거부하므로, 활성화 전 사전 검증은 예약 작업을 `Disabled`로 유지한 채 전용 계정으로 설치된 동일 숨김 VBS 런처를 실행하는 `invoke_preactivation_check.ps1`을 사용한다.)*
```powershell
# 1) Home1 계정으로 Rev.23 검증 요약 내보내기
$env:PYTHONPATH = "C:\ProgramData\ProtoMindPlanner\runtime"
& "C:\Program Files\Python313\python.exe" -B -m planner_ops.orchestrator --root "C:\ProgramData\ProtoMindPlanner" --action export

# 2) ProtoMindEvidence 계정으로 제네시스 체크포인트 생성 (예약 작업은 계속 Disabled 유지)
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "C:\pm-planner-ops-repo\planner_ops\admin_setup\invoke_preactivation_check.ps1" -Mode evidence-checkpoint
```

---

## 4. 설치 후 사후 검증 및 독립 감사 (`INSTALLATION_VERIFIED` 게이트)

예약 작업이 **비활성(`Disabled`)** 인 상태에서 다음 검증을 모두 수행하고 독립 감사를 통과해야 한다:
```powershell
# 1) 실제 ProtoMindPlanner 계정으로 공식 루트 5곳 + 보호 쓰기 접근 거부 시험 (UnauthorizedAccessException 엄격 확인)
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "C:\pm-planner-ops-repo\planner_ops\admin_setup\verify_cross_account_denial.ps1"

# 2) OS 설치 경계 및 고정 바이너리/WSL 핀 검증 (설치된 C:\ProgramData\ProtoMindPlanner\runtime & bin 대상)
& "C:\Program Files\Python313\python.exe" "C:\pm-planner-ops-repo\planner_ops\admin_setup\verify_install_boundary.py"
& "C:\Program Files\Python313\python.exe" "C:\pm-planner-ops-repo\planner_ops\admin_setup\verify_runtime_dependencies.py" --machine-wide

# 3) 설치된 숨김 VBS 런처로 ProtoMindPlanner 2회 기동 + 사용량 대기 검증 + ProtoMindEvidence 체크포인트 갱신
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "C:\pm-planner-ops-repo\planner_ops\admin_setup\invoke_preactivation_check.ps1" -Mode planner-wake
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "C:\pm-planner-ops-repo\planner_ops\admin_setup\invoke_preactivation_check.ps1" -Mode evidence-checkpoint
# 제한 사용량 정상 대기 영수증 생성 (MaxCallsPerWake=0 -> USAGE_LIMIT_WAIT, 0호출, history 불변)
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "C:\pm-planner-ops-repo\planner_ops\admin_setup\invoke_preactivation_check.ps1" -Mode planner-usage-wait
Copy-Item "C:\ProgramData\ProtoMindPlanner\audit\LATEST_WAKE.json" "C:\pm-planner-ops-evidence\post-install-usage-wait.json" -Force
# 재기동 후속 가설 선택 및 체크포인트 갱신
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "C:\pm-planner-ops-repo\planner_ops\admin_setup\invoke_preactivation_check.ps1" -Mode planner-wake
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "C:\pm-planner-ops-repo\planner_ops\admin_setup\invoke_preactivation_check.ps1" -Mode evidence-checkpoint

# 4) 설치된 bin\codex.exe 대상 사후 STOP 트리 종료 영수증 생성(ProtoMindPlanner 세션에서 실행) 후 종합 게이트 판정
#    (Home1 사전 스테이징 영수증 재사용은 post_install_acceptance.py가 거부함)
& "C:\Program Files\Python313\python.exe" "C:\pm-planner-ops-repo\planner_ops\admin_setup\post_install_acceptance.py" `
    --stop-receipt "C:\pm-planner-ops-evidence\post-install-stop-receipt.json" `
    --usage-wait-receipt "C:\pm-planner-ops-evidence\post-install-usage-wait.json"
```

---

## 5. 운영 활성화 (`PRODUCTION_ACTIVE` — 사후 독립 감사 `PASS` 이후에만 실행)

```powershell
Enable-ScheduledTask -TaskName "ProtoMind Autonomous Planner"
Enable-ScheduledTask -TaskName "ProtoMind Evidence Checkpoint"
# 기존 공식 5분 작업 무변경 확인
Get-ScheduledTask -TaskName "ProtoMind Codex Autonomous Research", "ProtoMind Autonomous Planner", "ProtoMind Evidence Checkpoint" | Format-Table TaskName, State -AutoSize
```

---

## 6. 비상 복구 / 전체 롤백 명령 (관리자 PowerShell)

설치 중 문제 발생 시 `Home1` 권한과 공식 예약 작업을 전혀 손상시키지 않고 원상 복구한다:
```powershell
# Dry-Run 먼저 확인
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "C:\pm-planner-ops-repo\planner_ops\admin_setup\rollback_planner_install.ps1" `
    -BackupDir "C:\ProgramData\ProtoMindBackup\pre-install-<TIMESTAMP>" -RemoveDirectories -RemoveAccounts -WhatIf

# 실제 롤백 실행
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "C:\pm-planner-ops-repo\planner_ops\admin_setup\rollback_planner_install.ps1" `
    -BackupDir "C:\ProgramData\ProtoMindBackup\pre-install-<TIMESTAMP>" -RemoveDirectories -RemoveAccounts
```
