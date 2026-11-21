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
| `Home1` (기존 사용자) | 공식 연구 실행기 및 승인된 Exporter 실행 | 공식 연구 루트 접근, 승인된 `basis.json` 내보내기 |
| `ProtoMindPlanner` (신규 비관리자 전용 계정) | Planner 오케스트레이터·WSL 격리 Planner·Codex 역할 쿠리어 실행 | **공식 연구 루트·원장·Executor·승인 파일·정식 시드 전면 거부(Deny)**; 전용 `state`, `audit`, `role-records`, `logs`만 수정 가능 |
| `ProtoMindEvidence` (권장 별도 증거 보관 계정) | 외부 체크포인트·감사 영수증 인증 및 원격(Drive/GitHub) 보관 | Planner 쓰기 권한 없음; 외부 체크포인트 쓰기 및 변조 대조 전용 |

## 3. NTFS 파일·디렉터리 ACL 매트릭스

| 경로 | 소유자 | `ProtoMindPlanner` 권한 | `Home1` (Exporter) 권한 | 비고 |
|---|---|---|---|---|
| `C:\pm-ag-workspace\research` | 기존 유지 | **Explicit Deny (F)** | 기존 유지 | 공식 연구 루트·원장(`events.sqlite`)·승인·정식 시드 보호 |
| `C:\pm-ag-workspace\ProtoMind-Growth-worktree` | 기존 유지 | **Explicit Deny (F)** | 기존 유지 | 공식 실험 실행기 보호 |
| `C:\pm-autonomous-research` | 기존 유지 | **Explicit Deny (F)** | 기존 유지 | 기존 공식 자율 연구 루트 보호 |
| `C:\pm-e0-development` | 기존 유지 | **Explicit Deny (F)** | 기존 유지 | 공식 E0 개발 자료 보호 |
| `C:\ProgramData\ProtoMindPlanner\runtime` | `Administrators` | **Read & Execute (RX)** | **Read & Execute (RX)** | `planner.py`, `run.sh`, `planner_ops`, 런처 스크립트 (런타임 코드 교체 차단) |
| `C:\ProgramData\ProtoMindPlanner\inbox` | `Administrators` | **Read (R)** (`answer.json` 제출 경로는 별도 `submit-inbox`로 분리 가능) | **Modify (M)** | 승인된 `basis.json`은 Exporter만 쓰기 가능 |
| `C:\ProgramData\ProtoMindPlanner\state` | `Administrators` | **Modify (M)** | **Read (R)** | Planner `/state` (`history.json`, `lock`, `STOP`) |
| `C:\ProgramData\ProtoMindPlanner\audit` | `Administrators` | **Modify (M)** | **Read (R)** | `audit_chain.jsonl`, `usage_ledger.json`, `planner_wake.lock`, `LATEST_WAKE.json` |
| `C:\ProgramData\ProtoMindPlanner\role-records` | `Administrators` | **Modify (M)** | **Read (R)** | Codex 역할별 `prompt.json`, `events.jsonl`, `job.json`, `observation.json`, `answer.json` |
| `C:\ProgramData\ProtoMindPlanner\logs` | `Administrators` | **Modify (M)** | **Read (R)** | 숨김 런처 일일 로그 |
| `C:\ProgramData\ProtoMindEvidence\checkpoints` | `Administrators` | **Read (R)** | **Read (R)** | `ProtoMindEvidence`만 쓰기; Planner 삭제·롤백·재작성 검출 |

## 4. 보호된 실행 환경

1. **Planner 본체 (WSL Ubuntu 격리 계층)**
   - 원본 `runtime/run.sh` + `runtime/planner.py` 무수정 재사용 (SHA-256 핀 검증).
   - `bubblewrap` (`--unshare-all --unshare-user --disable-userns --die-with-parent --new-session --clearenv`)으로 네트워크 네임스페이스·호스트 `/mnt/c`·`/proc`·셸 제거.
   - `libseccomp`로 `clone`, `clone3`, `fork`, `vfork`, `execve`, `execveat`, `socket`, `socketpair`, `ptrace`, `mount`, `unshare`, `setns` 등 전면 `EPERM` 차단.
   - `prlimit` + `timeout`으로 메모리 192 MiB, CPU 2s(soft)/3s(hard), 파일 크기 7 MB, FD 128, 벽시계 10s 강제.
2. **Codex 호출 예외 경계 (Windows Job Object)**
   - `codex.exe` SHA-256 검증 + 실행 중 `CreateFileW(FILE_SHARE_READ)` 핸들 고정(TOCTOU 교체 차단).
   - `-a never`, 모든 도구/셸/MCP/플러그인/훅/웹검색/스킬 비활성화, `--ephemeral --ignore-user-config --ignore-rules --sandbox read-only`, 빈 작업 디렉터리, 최소 환경변수 허용 목록.
   - 독립 `-I -S -B` 감독자 프로세스가 `PROC_THREAD_ATTRIBUTE_JOB_LIST` + `CREATE_SUSPENDED` + `CREATE_NO_WINDOW`로 원자적 Job 배정.
   - `KILL_ON_JOB_CLOSE`, `ACTIVE_PROCESS_LIMIT=16`, `MEMORY=768 MiB`, `CPU=35s`(user+kernel 감시), `WALL=130s`, `STREAM=512 KB`, `STOP` 폴링 및 컨트롤러 사망 시 즉시 트리 종료, `active_processes == 0` 영수증 확인.
   - 권장 추가 관리자 조치: `ProtoMindPlanner` 계정에 대한 Windows Firewall 아웃바운드 화이트리스트(OpenAI API/ChatGPT 추론 엔드포인트 외 모든 아웃바운드 차단).

## 5. 외부 증거 보관 및 변조 검출

- 매 기동 시작 시 로컬 `history.json`, `audit_chain.jsonl`, `usage_ledger.json` 및 모든 `role-records/*/observation.json`의 해시 체인과 원시 파일 해시를 검증한다.
- 외부 체크포인트(`planner_checkpoint.json` — Google Drive / 별도 `ProtoMindEvidence` 보관 영역)와 대조해 로컬 기록의 **삭제·절단·롤백·분기 재작성**이 감지되면 `CUSTODY_MISMATCH`로 즉시 실패-폐쇄(fail-closed)한다.
- 동일 계정(`Home1`) 환경에서는 로컬 프로세스가 외부 경로에도 접근 가능할 수 있으므로, 진정한 비부인성(non-repudiation)은 `ProtoMindEvidence` 별도 계정과 Google Drive/GitHub 원격 영수증 대조를 통해 확보한다.

## 6. 모델 사용량 제한 경계 (공급자 제한 vs 로컬 관측 게이트)

- 현재 `codex.exe` 인증 상태: `auth_mode = chatgpt` (`OPENAI_API_KEY` 미사용).
- ChatGPT 구독 인증은 OpenAI 서버 측 롤링 사용량 제한(rate-limit window)을 적용하지만, **로컬 호스트에서 암호학적으로 검증 가능한 명시적 달러 지출 상한(hard spend cap)은 제공하지 않는다.**
- `planner_ops/usage_gate.py`는 작업별(`max_calls_per_wake`), 일별(`max_calls_per_day`, `max_total_tokens_per_day`), 누적(`max_total_calls`), 단건 토큰(`max_input_tokens_per_call`, `max_output_tokens_per_call`) 관측 게이트를 구현해 초과 시 `USAGE_LIMIT_WAIT`로 정상 대기한다.
- **명시적 고지:** 소프트웨어 내부의 사용량 계산(`usage_gate.py`)만으로 외부 모델 공급자의 지출 상한을 보장한다고 주장하지 않는다.

## 7. Windows 예약 작업 비충돌 설계

- 기존 공식 작업: `\ProtoMind Codex Autonomous Research` (변경 금지, 작업 디렉터리 `C:\pm-ag-workspace\ProtoMind-Growth-worktree`, 잠금 `C:\pm-ag-workspace\research\...`).
- 신규 Planner 작업(관리자 설치·감사 PASS 후 등록): `\ProtoMind Autonomous Planner`
  - 실행 계정: `ProtoMindPlanner` (비대화형 전용 계정)
  - 실행 방식: `wscript.exe "C:\ProgramData\ProtoMindPlanner\runtime\planner_ops\launcher\run_planner_hidden.vbs"` (CMD 창 미표시 유지)
  - 작업 디렉터리: `C:\ProgramData\ProtoMindPlanner`
  - 동시성 정책: `MultipleInstancesPolicy = IgnoreNew` + 전용 OS 파일 잠금 `C:\ProgramData\ProtoMindPlanner\audit\planner_wake.lock`
  - 실행 시간 상한: `PT10M`
