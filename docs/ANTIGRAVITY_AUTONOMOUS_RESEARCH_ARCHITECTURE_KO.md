# ProtoMind Antigravity 연속 자율 연구 시스템 아키텍처 및 검증 보고서

- 기준 과학 커밋: `a5c971381e0a0c7b96fd01cae72beb06d9ac5efa` (Track B Origin v0.10.1 Blind Compositional Generalization)
- Antigravity 전용 브랜치: `research/antigravity-autonomous`
- 기존 `main`, `track_b_v101/`, `results/v101_confirmation/`, Codex `TaskQueue/continuous/`, ContraMamba: **무변경 보존**

---

## 1. 시스템 구축 방향 및 Codex 시스템과의 병렬 공존 구조

본 시스템은 Windows/Codex 시스템의 보조 도구가 아니라, 동일한 과학적 헌장(P01~P17), `AuthorityGate`, Gradient Ownership, 데이터 분리 규약을 공유하면서 **Linux 원격 환경에서 독립적으로 동작하는 Antigravity 전용 연속 자율 연구 시스템(`pm_autonomous/`)**이다.

| 구분 | Codex 시스템 (Windows) | Antigravity 시스템 (Remote Linux VM) | 충돌 방지 규약 |
| :--- | :--- | :--- | :--- |
| 실행 엔진 | `C:\pm-autonomous-research\continuous.py` | `pm_autonomous/engine.py` (`AntigravityResearchEngine`) | 서로 다른 호스트·런타임 경로 (`/home/antigravity/pm_ag_workspace`) |
| Git 브랜치 | `pm/<cycle_id>` | `research/antigravity-autonomous` | `ParallelCoordinator`가 `main` 및 `pm/*` 브랜치 사용 차단 |
| 체크포인트 네임스페이스 | `checkpoints/<cycle>` | `checkpoints/antigravity/<cycle>` | 에이전트별 분리 |
| Kaggle 슬러그 접두사 | `pm-*` | `pm-ag-*` | `PMKaggleAdapter`가 타 에이전트 슬러그 차단 |
| Google Drive 상태 동기화 | `TaskQueue/continuous/` | `TaskQueue/antigravity/` & `AntigravityContinuous/` | Codex 상태 파일(`TaskQueue/continuous/STATUS.json`) 읽기 전용 참조만 허용 |
| 가설/포트 중복 방지 | `CYCLE_COMPLETED` | `CLAIMS.json` `(hypothesis_id, port_identity)` 분산 클레임 | 동일 `(hypothesis_id, port_identity)` 또는 Codex `RUNNING` 가설 회피 |

---

## 2. 플랫폼 독립 코어와 OS 어댑터 분리 (`pm_autonomous/`)

1. **`adapters/` ([base.py](../pm_autonomous/adapters/base.py), [linux.py](../pm_autonomous/adapters/linux.py), [windows.py](../pm_autonomous/adapters/windows.py))**
   - `PlatformAdapter` 추상 인터페이스로 호스트 잠금, 프로세스 트리 스냅샷, CPU/RAM 관측, Node 탐색, 격리 서브프로세스 환경 변수를 분리.
   - `LinuxAdapter`: `fcntl.flock(LOCK_EX | LOCK_NB)`, `/proc/<pid>/stat`의 불변 탄생 시각(`starttime`), `/proc/stat` + `/proc/meminfo` 실측 사용.
   - `WindowsAdapter`: 기존 `msvcrt.locking`, PowerShell `Win32_Process` / `Win32_Processor` / `FreePhysicalMemory` 보존(Linux 환경에서는 mock 단위 테스트만 수행).

2. **내구 제어 & 무결성 코어 ([core.py](../pm_autonomous/core.py))**
   - `canonical` / `digest` / `atomic_write_json` / `once_write_json` (불변 파일 충돌 시 즉시 `INTEGRITY_FAILURE`).
   - `Ledger`: SQLite WAL + `UPDATE`/`DELETE` 차단 트리거 + 해시 체인 `verify()` + 세션 간 이식성을 위한 `export_jsonl()` / `restore_from_jsonl()`.
   - `AuthorityGate`: `PM-USER-20261116-DIAGNOSTIC` 범위 및 P01~P17 강제. `training`, `oracle_to_model`, `new_gradient`, `external_data`, `gpu` 중 하나라도 `False`가 아니거나 승인 외 `operation`이면 예외 없이 `WAIT_AUTHORITY`로 차단하고 가설 스펙을 `hypotheses/awaiting_authority/`에 영구 보존.
   - `ResearchMemoryManager` / `CheckpointManager`.

3. **할당량 판정 및 실패 분류 ([quota.py](../pm_autonomous/quota.py))**
   - `classify_codex_admission()`은 `rateLimits.primary/secondary`의 `usedPercent >= 100`을 `ordinaryUsageAllowed`보다 먼저 검사하여 실제 100% 소진을 `CODEX_QUOTA:EXHAUSTED`(+ `resetsAt` 기반 자동 재개 시각)로 분류.
   - `usedPercent < 100`이면서 `ordinaryUsageAllowed is False`인 경우에만 `ORDINARY_USAGE_DENIED`로 분리(자동 재개 예약 금지).
   - `spendControlReached` (`PAID_GATE_BLOCKED`), `STALE_PROVIDER_RECEIPT`, `UNKNOWN_OUTCOME` (`no_resend=True`), `TRANSIENT_FAILURE`를 엄격히 구분. 유료 우회/API 키 fallback 없음.

4. **병렬 자원 브로커 ([broker.py](../pm_autonomous/broker.py))**
   - `cpu`, `codex`, `kaggle` 자원별 독립 관리, `ContraMamba 30 : ProtoMind 70` 가중 공정 배분 + 유휴 자원 대여(`IDLE_BORROWED`) + 비대여 예약 하한(`RESERVED_CAPACITY_HELD`).
   - `UNKNOWN` (`None`) 사용량/수요는 절대 `0`으로 변환하지 않음(`UNKNOWN_TELEMETRY`).
   - `telemetry_mode` (`OBSERVED` vs `SIMULATED`) 데이터베이스 컬럼 수준 분리.
   - 소유 프로세스 종료 복구 시 자식/후손 프로세스가 남아 있으면(`descendants - {pid}`) 절대 해제하지 않음.
   - `remote_intents` 테이블 및 `SUBMISSION_INTENT.json`으로 원격 작업 중복 제출 차단.

5. **독립 역할 격리 & 격리 CPU 실행 ([isolation.py](../pm_autonomous/isolation.py), [roles.py](../pm_autonomous/roles.py))**
   - Executor 코드는 AST 정적 검증(`inspect_source`) 후 `python -I -S -X utf8` + `sys.addaudithook`(읽기 전용 단일 입력 파일 외 open 차단, 파일 쓰기/네트워크/서브프로세스 차단) + `CUDA_VISIBLE_DEVICES=-1`로 실행.
   - **Independent Reviewer**는 Executor의 출력 수치/결과를 일절 받지 않고(`proposal`, `contract`, `executor_source`만 수신) 독립적으로 구조화된 재계산 스크립트를 작성·실행하며, `reviewer_result == executor_result` 및 `verdict == VERIFIED_DIAGNOSTIC`가 정확히 일치할 때만 사이클 승인.

6. **연속 실행 및 세션 간 자동 재개 ([supervisor.py](../pm_autonomous/supervisor.py), [drive_sync.py](../pm_autonomous/drive_sync.py))**
   - **동일 VM 내 연속 실행**: `--daemon` 루프(단계별 체크포인트, `STOP_REQUEST.json` 정상 정지, SIGINT/SIGTERM 안전 종료, 일시 오류 백오프, `WAIT_AUTHORITY_IDLE` 전환).
   - **에페메랄 VM/세션 종료 이후 복구**: 원격 VM 세션이 종료되면 OS 데몬은 VM 수명과 함께 중단되지만, 매 사이클마다 `STATUS.json`, `ResearchMemory/LATEST.json`, `events_snapshot.jsonl`, `CLAIMS.json`, `hypotheses/awaiting_authority/`를 GitHub 브랜치 및 Google Drive(`TaskQueue/antigravity/`, `AntigravityContinuous/`)에 영구 동기화하므로, 새 세션(또는 `/goal`)에서 SQLite가 없더라도 JSONL 원장 복원 후 중단 지점부터 중복 없이 이어서 실행 가능.

---

## 3. 원격 환경에서 실제 수행한 v0.10.1 과학 연구 결과

승인 범위(`PM-USER-20261116-DIAGNOSTIC`, 학습·신규 gradient 없음, frozen commit `a5c971381e0a0c7b96fd01cae72beb06d9ac5efa` 확인자료 50개 run 및 raw `.npz` 경험 데이터) 내에서 3개 연속 진단 사이클과 1개 후속 아키텍처 제안(`WAIT_AUTHORITY`)을 실제 실행 및 독립 검증하였다.

### Cycle 1 (`v101_event_summary_v1` / H02-EVENT-SUMMARY)
- 전체 확인 실행: **50 runs** (10 conditions × 5 seeds), `growth` 5 runs.
- `growth` 적격 과제 성공률: **0 / 9** (`eligible=9`, `successes=0`).
- ep <= 112 게이트 시도 **1,544건** 중 **1,433건 (92.8%)이 `spec=None`으로 hinge 적합 단계에서 즉시 탈락**, 승인 34건은 모두 `old` 4개 관계의 반복 재승인.

### Cycle 2 (`v101_regime_interference_v1` / H03-REGIME-INTERFERENCE) — 핵심 원인 규명
- `growth` 5개 시드의 35개 참 관계(`old` 5 + 비-`old` A/B/C 계열 30)에 대해 fit-only Gaussian RBF 노드 잔차 정리(oracle 차단) 후 동일한 1D hinge `80% MSE 감소` 기준을 비교:
  - **전체 구간 혼합(`fit` 0..111 풀링)**: `5 / 35` 통과 (`old` 5/5, **비-`old` 0 / 30**), 평균 추정 기울기 비율 `mean_pooled_slope_ratio = 0.330427`, **중앙값 상대 기울기 오차 `median_pooled_abs_slope_rel_err = 0.763213` (76.3%)**.
  - **동일 관계의 활성 국면만 분리(`in_active_phase == True`)**: `30 / 35` 통과 (**비-`old` 25 / 30**), 평균 추정 기울기 비율 `mean_active_regime_slope_ratio = 0.962911`, **중앙값 상대 기울기 오차 `median_active_regime_abs_slope_rel_err = 0.008745` (0.87%)**.
- **과학적 해석**: `track_b_v101/learner.py`의 `grow_v101()`이 과거 모든 국면(`old`/`A`/`B`/`C`)의 `self.fit`을 혼합함으로써, 비활성 국면(`y_rel = 0`)에서 슬롯 입력 `u > th`가 발생할 때마다 기울기가 희석되고(중앙값 오차 76.3%) 잔차 MSE가 증가해 `0/30` 참 A/B/C 관계가 발견되지 못함. 국면 분리만으로 25/30이 0.87% 오차로 복원되며, 나머지 약 5~6건은 아래 Cycle 3의 상위 관계 비활성으로 인한 활성 표본 고갈 때문임.

> 참고 (P13 실험 정직성): 본 원격 VM에서는 외부 Codex/LLM 앱 서버 할당량이 없으므로, Cycle 1~3은 `AntigravityAutonomousBackend` (`backend_mode="ANTIGRAVITY_DETERMINISTIC_DIAGNOSTIC_BACKEND"`)가 생성한 결정론적 제안과 독립 Executor / 독립 Reviewer 순수 Python 스크립트를 실제 격리 샌드박스(`python -I -S` + `sys.addaudithook`)에서 실행·교차 재계산하고, 추가로 별도 세션 `research` 서브에이전트의 독립 감사를 수행하였다.

### Cycle 3 (`v101_support_planning_v1` / H01-H05-H06-SUPPORT-PLANNING) — 2차 병목 및 계획 갭 규명
- 국면을 분리하더라도 활성 국면 내 표본 기준(`active >= 3`, `inactive >= 2`, `spread >= 0.15`):
  - `fit_reg_support_ok`: **21 / 35** (6개 관계는 활성 구간 표본이 **0건** — `zero_active_fit_reg = 6`: 예컨대 국면 `C`에서 상위 `B_mid`가 꺼져 있어 `C`의 입력 `u2`가 임계치를 넘지 못함).
  - `hold_reg_support_ok`: **4 / 35** (32개 에피소드 중 1/4=8개 `hold` 에피소드만 단일 국면에 배정되어 검증 표본이 심각하게 부족).
- 평가기 Oracle 대비 학습기 계획 오차:
  - `eligible_plans = 9 / 40`, `oracle_eligible_successes = 9 / 9`, `learner_eligible_successes = 0 / 9`, 평균 오차 갭 `mean_eligible_oracle_gap = 1.635495`.

### Cycle 4 (`H-V011-REGIME-CHANGEPOINT-ARCH`) — 미승인 신규 아키텍처 제안 & `WAIT_AUTHORITY` 보존
- Cycle 1~3 결과를 토대로 다음 가설인 **국면 일관성 기반 변화점/슬라이딩 잔차 게이팅 + 경계 활성 능동 탐색(`H-V011-REGIME-CHANGEPOINT-ARCH`)**을 생성.
- `training=True`, `new_gradient=True`이므로 `AuthorityGate`가 `WAIT_AUTHORITY:operation:candidate_v011_regime_architecture`로 실행을 차단하고 설계 스펙·반증 조건·gradient ownership 계약을 `hypotheses/awaiting_authority/H-V011-REGIME-CHANGEPOINT-ARCH.json`에 보존함.

---

## 4. 검증 구분 (실제 수행 vs 시뮬레이션 테스트 vs Windows 전용 확인)

1. **원격 Linux VM에서 실제 수행 완료**:
   - Frozen baseline v0.10.1 복원 검증 (`track_b_v101/tests/test_blind.py` 25/25 통과, `tools.v101_verify --confirmation` 50 runs / 150 checkpoints / 990 replayed plans 검증 완료).
   - `pm_autonomous` 단위·통합 회귀 테스트 22/22 통과 (`fcntl`, `/proc`, 브로커 30:70·유휴대여·자식프로세스 검사, 원격 중복 의도 차단, `AuthorityGate`, `Ledger` 변조·JSONL 복원, 병렬 충돌 방지, 결함 1~7 회귀 테스트).
   - Antigravity 3개 실데이터 과학 진단 사이클(독립 Executor + 독립 Reviewer 교차 재계산 비트 일치) 및 Cycle 4 `WAIT_AUTHORITY` 차단 실측 완료.
   - 별도 컨텍스트의 `research` 서브에이전트 독립 감사 수행.
2. **시뮬레이션 테스트 더블 사용 범위 (실제 외부 호출로 보고하지 않음)**:
   - `SimulatedTestProviderBackend` 및 `SimulatedKaggleTransport`(`telemetry_mode="SIMULATED"` 명시): 원격 VM에 ChatGPT Plus Codex 앱 서버/Kaggle 인증이 부재한 상태에서 quota 소진, `UNKNOWN_OUTCOME` 재전송 금지, 리뷰 불일치 거부, Kaggle 중복 제출 방지 상태 머신을 검증하기 위한 결정론적 테스트 더블로만 사용됨.
3. **Windows 호스트에서만 최종 실측 가능한 항목**:
   - `WindowsAdapter`의 실제 `msvcrt.locking` / PowerShell `Win32_Process` / `C:\pm-autonomous-research` 및 `C:\Users\Home1\AppData\Local\ContraMamba` 실파일 해시 대조는 원격 Linux VM에서는 mock으로만 검증되었으며 Windows 로컬에서 확인해야 함.
