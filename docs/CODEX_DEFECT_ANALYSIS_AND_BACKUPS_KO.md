# Drive 백업 포렌식 및 기존 Codex 자동화 7대 결함 분석·수정 명세 (읽기 전용 참조)

> 주의: 본 문서는 기존 Windows Codex 및 ContraMamba 시스템을 직접 변경하지 않고, 원격 Linux 환경에서 확보한 Drive 백업과 소스 코드를 감사하여 Antigravity 시스템(`pm_autonomous/`)에 반영한 수정 내용 및 Codex 참고용 패치 명세를 기록한다.

---

## 1. Google Drive 백업 포렌식 비교

1. **`PM_installation_in_progress.zip`** (`1lQOxJS0NvYzhI7cgmi6ig8GcAeDeC0Jh`, 수정시각 `2026-11-16T12:59:43.661Z`)
   - 파일 수: 27개
   - **누락 파일 (총 53개)**: `code/providers/sdk.mjs`, `code/executor/diagnostic.py`, `code/baseline_validation.py`, `code/write_reports.py`, `research/evidence/*`, `research/hypotheses/*`, `research/memory/*`, `research/state/*` 전체 누락.
2. **`PM_resume_local_latest_20261116T143609Z.zip`** (`1ptUw7TU6qlvVNvRN-R0RZMyvGtA4KLVw`, 수정시각 `2026-11-16T14:36:40.346Z`)
   - 파일 수: 80개
   - **`code/providers/sdk.mjs` 실제 확보**: 크기 8,151 bytes, SHA-256 `e0f5c9a14a090c2872be95ada5bab050d92b2fa50934ac05f8dff54185525fd8` (`research/state/PM_SDK_SOURCE_PINS.json` 핀과 일치).
   - **타임라인 정합성**: `PM_installation_in_progress.zip`은 초기 중간 백업이며, 이후 완성된 로컬 상태(`continuous.py`, `core.py`, `providers/sdk.mjs`, `RECEIPT.json`, `TaskQueue/continuous/STATUS.json`)가 `PM_resume_local_latest_20261116T143609Z.zip`에 백업되었음이 확인됨.

---

## 2. 확인된 7대 결함 원인 분석 및 `pm_autonomous` 수정 반영 내역

| # | 확인된 문제 | 실측 근본 원인 | `pm_autonomous` 해결 방식 |
| :---: | :--- | :--- | :--- |
| **1** | `providers/sdk.mjs` 기존 중간 백업 누락 | 초기 `PM_installation_in_progress.zip` 이후에 작성됨. `PM_resume_local_latest_20261116T143609Z.zip`에서 원본 복원 확인. | 원본을 복구 아카이브로 보존하고, Linux/Windows 공용 대체 후보로 [sdk_portable.mjs](../pm_autonomous/providers/sdk_portable.mjs)를 별도 구현(원본 위장 없음). |
| **2** | `kaggle_adapter.py`가 ContraMamba `runner.py` 직접 import | `C:\cm-b1-isolated\lightweight_b1\runner.py` 경로 및 단일 해시에 강결합. | [kaggle_adapter.py](../pm_autonomous/providers/kaggle_adapter.py)에서 추상 `KaggleTransport`로 분리, `pm-ag-*` 네임스페이스 강제 및 미승인 GPU submit `WAIT_AUTHORITY` 차단. |
| **3** | ContraMamba 변경에 따른 해시 핀 불안정성 | 원본 `sdk.mjs:35`가 CM 디렉터리의 모든 `*.mjs`(`test_*.mjs`, `fixture_sdk.mjs` 포함)를 일괄 glob 고정. 이미 `continuous_sdk.mjs` 해시 불일치 존재(`703a72bd` vs `64671b4a`). | [source_pins.py](../pm_autonomous/providers/source_pins.py) 및 `sdk_portable.mjs`에서 PM 어댑터 파일 + 명시적 계약 파일만 핀 고정. |
| **4** | Director 단계 실행 중단 | `TaskQueue/continuous/STATUS.json` (`2026-11-16T13:15:54Z`)에서 `CODEX_QUOTA` 예외 발생 시 즉시 정지. 실제로는 직후 결함 #5 오분류와 맞물려 발생. | [engine.py](../pm_autonomous/engine.py)에서 상태별 단계 재개 및 역할 실패/재시도 분리. |
| **5** | `CODEX_QUOTA:ORDINARY_USAGE_NOT_EXPLICITLY_ALLOWED` 오분류 | `RECEIPT.json` 실측 결과 `primary.usedPercent == 100`, `rateLimitReachedType == "rate_limit_reached"` 상황에서 공급자가 `ordinaryUsageAllowed: false`를 동시에 반환함. 기존 `core.py:117`이 `usedPercent`보다 `ordinaryUsageAllowed`를 먼저 검사해 실제 100% 소진을 `ORDINARY_USAGE_NOT_EXPLICITLY_ALLOWED`로 오분류. | [quota.py](../pm_autonomous/quota.py)에서 검사 순서를 `spendControlReached` -> `usedPercent >= 100 (EXHAUSTED + reset_plan)` -> `ordinaryUsageAllowed is False (ORDINARY_USAGE_DENIED, no auto-resume)`로 교정. |
| **6** | 전체 자율 연구 사이클 미검증 | Codex 측이 `completed_cycles: 0`에서 quota 소진으로 중단되어 E2E 사이클 미완료. | Antigravity 환경에서 실제 v0.10.1 데이터 기반 3개 사이클 + Cycle 4 `WAIT_AUTHORITY` + 결함 주입 테스트까지 전체 순환 검증 완료. |
| **7** | 공통 브로커 30:70 강제 배분 미연결 | CM이 공통 브로커를 사용하지 않아 PM 단독 관측(`usage=None`)만 기록됨. | CM 무변경 원칙을 지키면서 [broker.py](../pm_autonomous/broker.py)에 관측 기반 30:70 공정 배분·유휴 자원 대여·예약 하한·`OBSERVED` vs `SIMULATED` 분리를 구현·검증. |
