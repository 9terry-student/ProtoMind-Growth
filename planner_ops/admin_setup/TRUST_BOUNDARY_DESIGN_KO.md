# ProtoMind-Growth Planner 전용 운영 신뢰 경계 설계

## 1. 목적 및 분리 원칙

이 문서는 자율 연구 Planner(`planner_ops`)를 공식 실험 실행기 및 공식 연구 기록(`C:\pm-ag-workspace\research`, `C:\pm-autonomous-research`, `ProtoMind Codex Autonomous Research`)과 OS 수준에서 분리하기 위한 운영 신뢰 경계를 정의한다.

**중요 원칙:**
- 관리자 권한이 필요한 모든 계정 생성, NTFS ACL 변경, 보호 디렉터리 설치, 예약 작업 등록은 **실제 사용자의 명시적 승인 및 관리자 승격(UAC)** 없이 수행하지 않는다.
- 현재 비관리자(`Home\Home1`) 환경에서는 이 설계와 스크립트, 검증 도구만 준비되며, 실제 운영 예약 작업 연결은 관리자 설치 및 설치 감사 PASS 이후로 보류한다.

## 2. 전용 OS 주체(Windows 계정) 분리

| OS 주체 | 용도 | 권한 범위 |
|---|---|---|
| `Administrators` / `SYSTEM` | 설치·업그레이드·해시 고정 | `C:\ProgramData\ProtoMindPlanner\runtime` 및 런처 소유·쓰기 |
| `Home1` (기존 사용자) | 공식 연구 실행기 및 승인된 Exporter 실행 | 공식 연구 루트 접근, 승인된 `inbox\basis.json` 내보내기 |
| `ProtoMindPlanner` (신규 비관리자 전용 계정) | Planner 오케스트레이터·WSL 격리 Planner·Codex 역할 쿠리어 실행 | **공식 연구 루트·원장·Executor·승인 파일·정식 시드 전면 거부(Deny)**; `inbox`·`runtime`·외부 체크포인트 읽기 전용; `staging-inbox`, `state`, `audit`, `role-records`, `logs`만 수정 가능 |
| `ProtoMindEvidence` (신규 비관리자 별도 증거 계정) | 외부 체크포인트·감사 영수증 인증 및 원격(Drive/GitHub) 보관 | `ProtoMindPlanner`의 쓰기 권한이 없는 `C:\ProgramData\ProtoMindEvidence\checkpoints`에 `python -m planner_ops.custody --action write-checkpoint`로 단조 체크포인트 기록 |

## 3. NTFS 파일·디렉터리 ACL 매트릭스

| 경로 | 소유자 | `ProtoMindPlanner` | `ProtoMindEvidence` | `Home1` (Exporter) | 비고 |
|---|---|---|---|---|---|
| `C:\pm-ag-workspace\research` | 기존 유지 | **Explicit Deny (F)** | 접근 불필요 | 기존 유지 | 공식 연구 루트·원장(`events.sqlite`)·승인·정식 시드 보호 |
| `C:\pm-ag-workspace\ProtoMind-Growth-worktree` | 기존 유지 | **Explicit Deny (F)** | 접근 불필요 | 기존 유지 | 공식 실험 실행기 보호 |
| `C:\pm-autonomous-research` | 기존 유지 | **Explicit Deny (F)** | 접근 불필요 | 기존 유지 | 기존 공식 자율 연구 루트 보호 |
| `C:\pm-e0-development` | 기존 유지 | **Explicit Deny (F)** | 접근 불필요 | 기존 유지 | 공식 E0 개발 자료 보호 |
| `C:\pm-codex-orchestrator` | 기존 유지 | **Explicit Deny (F)** | 접근 불필요 | 기존 유지 | 기존 오케스트레이터 보호 |
| `C:\ProgramData\ProtoMindPlanner\runtime` | `Administrators` | **RX** | **RX** | **RX** | 최소 운영 파일만 설치(`tests/`, `admin_setup/` 제외), 코드 교체 차단 |
| `C:\ProgramData\ProtoMindPlanner\inbox` | `Administrators` | **R** | **R** | **M** | 승인된 `basis.json`은 Exporter만 쓰기 가능 |
| `C:\ProgramData\ProtoMindPlanner\staging-inbox` | `Administrators` | **M** | **R** | **R** | `orchestrator.py`가 검증된 `basis.json` 복사본 + `answer.json`을 스테이징해 원본 `run.sh`에 전달 |
| `C:\ProgramData\ProtoMindPlanner\state` | `Administrators` | **M** | **R** | **R** | Planner `/state` (`history.json`, `lock`, `STOP`) |
| `C:\ProgramData\ProtoMindPlanner\audit` | `Administrators` | **M** | **R** | **R** | `audit_chain.jsonl`, `audit_chain.lock`, `usage_ledger.json`, `planner_wake.lock`, `LATEST_WAKE.json` |
| `C:\ProgramData\ProtoMindPlanner\role-records` | `Administrators` | **M** | **R** | **R** | Codex 역할별 `prompt.json`, `events.jsonl`, `job.json`, `observation.json`, `answer.json` |
| `C:\ProgramData\ProtoMindPlanner\logs` | `Administrators` | **M** | **R** | **R** | 숨김 런처 일일 로그 |
| `C:\ProgramData\ProtoMindEvidence\checkpoints` | `Administrators` | **R** | **M** | **R** | Planner는 `-CheckpointMode reconcile-only`로 대조만 수행; `ProtoMindEvidence`만 체크포인트 쓰기 |

## 4. 보호된 실행 환경 및 전용 계정 런타임 프로비저닝

1. **Planner 본체 (WSL Ubuntu 격리 계층)**
   - 원본 `runtime/run.sh` + `runtime/planner.py` 무수정 재사용 (SHA-256 핀 검증, `.gitattributes` `eol=lf` 고정).
   - `bubblewrap` (`--unshare-all --unshare-user --disable-userns --die-with-parent --new-session --clearenv`), `libseccomp` (`clone/fork/execve/socket/mount/unshare/setns/ptrace/io_uring` `EPERM`), `prlimit` (192 MiB, CPU 2s/3s, 파일 7 MB, FD 128), `timeout` 10s.
2. **Codex 호출 예외 경계 (Windows Job Object)**
   - `codex.exe` SHA-256 검증 + `CreateFileW(FILE_SHARE_READ)` 핸들 고정.
   - `-a never`, 10개 도구/셸/MCP/플러그인/훅/스킬 비활성화, `web_search="disabled"`, `--ephemeral --ignore-user-config --ignore-rules --sandbox read-only`, 빈 작업 디렉터리, 허용 환경변수 목록.
   - 독립 `-I -S -B` 감독자, `PROC_THREAD_ATTRIBUTE_JOB_LIST` + `CREATE_SUSPENDED` + `CREATE_NO_WINDOW`, `KILL_ON_JOB_CLOSE`, `ACTIVE_PROCESS_LIMIT=16`, `MEMORY=768 MiB`, `CPU=35s`(user+kernel 감시), `WALL=130s`, `STREAM=512 KB`(`GetFileSizeEx` 실시간 크기 검사), `STOP` 5ms 폴링, 컨트롤러 사망 시 즉시 트리 종료, `active_processes == 0` 영수증 확인.
3. **전용 계정 런타임 프로비저닝 (관리자 설치 시 필수)**
   - 현재 `Home1`의 Python 3.13(`%LOCALAPPDATA%`), `OpenAI.Codex` AppxPackage, WSL Ubuntu 배포판은 사용자별(per-user) 설치이므로, `ProtoMindPlanner` 계정으로 운영하려면 관리자가 시스템 공용 Python 3.13(`C:\Program Files\Python313\python.exe`), 고정 `codex.exe`(`C:\ProgramData\ProtoMindPlanner\bin\codex.exe`), `ProtoMindPlanner` 전용 WSL Ubuntu 배포판 및 Codex 인증을 프로비저닝해야 한다.

## 5. 외부 증거 보관 및 변조 검출

- 매 기동 시작 시 로컬 `history.json`, `audit_chain.jsonl`, `usage_ledger.json` 해시 체인과 `role-records/*/observation.json` 및 원시 `prompt.json`/`events.jsonl`/`job.json`/`answer.json` 해시를 `audit_chain.jsonl`의 `STEP_SUBMITTED` 기록과 교차 검증한다.
- 외부 체크포인트(`planner_checkpoint.json`)가 설정된 상태에서 로컬 기록이 비어있지 않은데 체크포인트 파일이 삭제되거나, 로컬 기록이 체크포인트보다 절단·롤백·분기되거나, `history_file_sha256` 또는 `runtime_pins`가 불일치하면 `CUSTODY_MISMATCH`로 즉시 실패-폐쇄한다.
- 운영 환경에서는 `ProtoMindPlanner`가 `-CheckpointMode reconcile-only`로 대조만 수행하고, 별도 계정 `ProtoMindEvidence`가 `python -m planner_ops.custody --action write-checkpoint`로 체크포인트를 갱신해 동일 계정 재작성 위험을 차단한다.

## 6. 모델 사용량 제한 경계 (공급자 제한 vs 로컬 관측 게이트)

- 현재 `codex.exe` 인증 상태: `auth_mode = chatgpt` (`OPENAI_API_KEY` 미사용).
- ChatGPT 구독 인증은 OpenAI 서버 측 롤링 사용량 제한을 강제한다(실제 시험 중 2026-11-21 16:04 KST 서버 측 usage limit 발생 및 17:54 KST 리셋 안내 관측). 그러나 로컬 호스트에서 검증 가능한 명시적 달러 지출 상한은 제공하지 않는다.
- `planner_ops/usage_gate.py`는 작업별(`max_calls_per_wake`), 일별(`max_calls_per_day`, `max_total_tokens_per_day`), 누적(`max_total_calls`), 단건 토큰(`max_input_tokens_per_call`, `max_output_tokens_per_call`) 관측 게이트를 구현해 초과 시 `USAGE_LIMIT_WAIT`로 정상 대기하며, 공급자 쿨다운 거부(`PROVIDER_QUOTA_WAIT`)는 별도 카운터로 감사 기록하되 생산 호출 한도를 불필요하게 소진하지 않는다.
- **명시적 고지:** 소프트웨어 내부의 사용량 계산(`usage_gate.py`)만으로 외부 모델 공급자의 지출 상한을 보장한다고 주장하지 않는다.
