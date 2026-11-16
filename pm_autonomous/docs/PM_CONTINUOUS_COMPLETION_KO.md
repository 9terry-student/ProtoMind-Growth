# ProtoMind Antigravity 연속 자율 연구 시스템 구축 완료 보고서

- **브랜치**: `research/antigravity-autonomous` (기준 과학 커밋 `a5c971381e0a0c7b96fd01cae72beb06d9ac5efa` 및 기존 `main`, Codex `TaskQueue/continuous/`, ContraMamba 원본 **무변경 보존**)
- **목표 달성 요약**: ContraMamba Mechanism의 검증된 연속 자율 연구 인프라(`continuous_slots`, `continuous_quota`, `continuous_kaggle`, `continuous_loop`, `continuous_memory`, `continuous_runtime`)를 수정 없이 독립 복제·이식하여 Antigravity 전용 연속 연구 엔진(`pm_autonomous/`)을 완성하고, 실제 Live Antigravity AI 서브에이전트 기반 **Cycle 4(`ag-ceb017526e634a5b`)**를 끝까지 완주·검증하였다.

---

## 1. 실행 출처(Provenance) 및 검증 범위 엄격 구분

P13 과학 정직성 원칙에 따라 실제 AI 실행, 결정론적 진단 실행, 테스트 더블 시뮬레이션, 그리고 원격 VM 미보유 자원을 엄격히 분리 보고한다.

| 구분 | Provenance 태그 | 검증 대상 및 실측 결과 | 비고 |
| :--- | :--- | :--- | :--- |
| **Live AI 서브에이전트 연구 (Cycle 4)** | `LIVE_ANTIGRAVITY_AI_SUBAGENT` | `ag-ceb017526e634a5b` (`v101_unlabeled_trace_diagnostic_v1`): `pm-ag-director` → `pm-ag-executor` → `pm-ag-reviewer` (+ 실제 `reviewer-repair` 슬롯 동작 확인) → `pm-ag-critic` 완주 | Oracle-free 입력 검증, `POSTHOC_EVALUATION.json` (`F1=0.0`, `FALSIFIED` 정직 판정), `research/memory/revision-000005.json` 저장 |
| **결정론적 진단 (Cycles 1~3)** | `DETERMINISTIC_SCRIPTED_BACKEND` | `ag-e3615165f9b14785` (Cycle 1), `ag-1528eb40fa3d4a7a` (Cycle 2), `ag-f39315869a994758` (Cycle 3) | 원격 Linux CPU 격리 샌드박스(`python -I -S -X utf8` + `sys.addaudithook`)에서 실측 보존 |
| **선형화 분산 락 라이브 테스트** | `LIVE_GITHUB_REF_CAS` | `GhCliRefTransport`로 `9terry-student/ProtoMind-Growth`에 `refs/heads/ag-claims/smoke-test-*` 생성 → 중복 `422 Conflict` → stale `expected_sha` 거부 → fast-forward CAS 갱신 → `delete_claim_ref()` 완전 정리 (`[]`) | 실 GitHub API 검증 완료 |
| **단위/통합/경쟁 조건 시뮬레이션** | `SIMULATED_TEST_ONLY` | `pytest pm_autonomous/tests` 37/37 통과, `track_b_v101/tests/test_blind.py` 25/25 통과 | `InMemoryRefCasTransport` (8스레드 CAS 경합), `SimulatedKaggleTransport`, `SimulatedTestProviderBackend` 포함 |
| **VM 미보유 자원 (미실행 명시)** | `UNAVAILABLE_ON_VM` | 로컬 GPU(`0개`), Kaggle API 인증 키, 쉘 Codex App-Server API, Windows 로컬 호스트(`msvcrt` 실파일) | 유료 우회/가짜 크리덴셜 없음; Kaggle 컨트롤러는 `SIMULATED` 테스트로만 검증 |

---

## 2. ContraMamba 복원 및 결함 해결 내역

1. **누락 파일 출처 정직성**: 기존 Drive 백업에 `providers/sdk.mjs`가 누락되어 있었고 ContraMamba의 `continuous_contracts.py`와 ProtoMind 슬롯 계약이 달랐다. 이를 기존 복구본으로 위장하지 않고 [sdk_portable.mjs](file:///home/antigravity/ProtoMind-Growth-worktree/pm_autonomous/providers/sdk_portable.mjs) 및 [slots.py](file:///home/antigravity/ProtoMind-Growth-worktree/pm_autonomous/slots.py)로 독립 교체/이식 구현하였다.
2. **슬롯 원장 및 단일 재시도 수리**: `RoleSlotLedger` (`REQUEST.json` 읽기 전용 보호 `chmod 0444`, SQLite `slot/dispatch.sqlite`, `INTENT.json`, `RESULT_CAPSULE.json`, `SLOT_ALREADY_CONSUMED`, `FAILURE_CLASSIFICATION_V2.json`)와 `executor-repair` / `reviewer-repair` 유한 1회 수리 슬롯을 구축하고, Cycle 4 실제 실행 중 `reviewer-repair`까지 실전 검증하였다.
3. **선형화 분산 락 (`CLAIMS.json` 한계 보완)**: 로컬 `CLAIMS.json` fallback에는 `lock_scope = "LOCAL_SINGLE_HOST_ONLY"`를 명시하고, 다중 호스트 경쟁은 GitHub Git Refs Compare-And-Swap (`GhCliRefTransport`)으로 해결하였다.
4. **에페메랄 VM 영구 복구 포인터**: [restore.py](file:///home/antigravity/ProtoMind-Growth-worktree/pm_autonomous/restore.py)가 `/home/antigravity/.gemini/jetski/pm_ag_recovery/LATEST_POINTER.json`에 Drive 폴더/원장 해시/메모리 리비전을 영구 기록하며, `--restore`로 `events_snapshot.jsonl`에서 SQLite 원장을 재구축하고 `ResearchMemoryManager.verify_lineage()` 단조 접두사 무결성을 검증한다.
5. **실행 중 발견·수정한 버그 2건**:
   - [isolation.py](file:///home/antigravity/ProtoMind-Growth-worktree/pm_autonomous/isolation.py) `BUILTINS`에 `__build_class__`, `object`, `super`를 추가하여 Reviewer의 순수 Python 클래스 기반 독립 재구현(`CausalRLSFilter` 등)이 AST/audit-hook 격리를 유지한 채 정상 동작하도록 수정.
   - [supervisor.py](file:///home/antigravity/ProtoMind-Growth-worktree/pm_autonomous/supervisor.py)의 `run_continuous_loop()`에 `max_transient_failures`를 도입(`--once` 시 `1`)하여 결정론적 `TRANSIENT_FAILURE` 발생 시 무한 루프를 방지.

---

## 3. 생성·수정된 핵심 파일

- 엔진·코어: [engine.py](file:///home/antigravity/ProtoMind-Growth-worktree/pm_autonomous/engine.py), [core.py](file:///home/antigravity/ProtoMind-Growth-worktree/pm_autonomous/core.py), [slots.py](file:///home/antigravity/ProtoMind-Growth-worktree/pm_autonomous/slots.py), [roles.py](file:///home/antigravity/ProtoMind-Growth-worktree/pm_autonomous/roles.py), [supervisor.py](file:///home/antigravity/ProtoMind-Growth-worktree/pm_autonomous/supervisor.py), [isolation.py](file:///home/antigravity/ProtoMind-Growth-worktree/pm_autonomous/isolation.py)
- 조정·복구·공급자: [coordination.py](file:///home/antigravity/ProtoMind-Growth-worktree/pm_autonomous/coordination.py), [restore.py](file:///home/antigravity/ProtoMind-Growth-worktree/pm_autonomous/restore.py), [drive_sync.py](file:///home/antigravity/ProtoMind-Growth-worktree/pm_autonomous/drive_sync.py), [continuous_kaggle.py](file:///home/antigravity/ProtoMind-Growth-worktree/pm_autonomous/providers/continuous_kaggle.py), [base.py](file:///home/antigravity/ProtoMind-Growth-worktree/pm_autonomous/adapters/base.py)
- 연구 포트 및 감사: [v101_diagnostics.py](file:///home/antigravity/ProtoMind-Growth-worktree/pm_autonomous/ports/v101_diagnostics.py), [CONTRAMAMBA_EQUIVALENCE_AUDIT.json](file:///home/antigravity/ProtoMind-Growth-worktree/pm_autonomous/docs/CONTRAMAMBA_EQUIVALENCE_AUDIT.json)
