# P1ST-001 연구 인계서 (`RESUME_HANDOFF`)

- **연구 ID**: `P1ST-001` (`NOUS-JEPA-PHASE1-SINGLE-TOOL-001`)
- **브랜치**: `research/nous-jepa-phase1-single-tool-001` (UFR-003 `81cedf3` 불변, Phase 1A 동결 `e4b7419` / 최종 `cc4c8e0` 불변 보존)
- **작성 시각(UTC)**: `2026-12-02T10:15Z`
- **인계 시점**: **G-MIXDOG-05 사전등록 실행 코드 동결 완료 (독립 사전 감사 `g05-pre-audit` PASS, `pytest` 19/19 PASS, P2 7건 보강 완료; 동결 시점 신규 gradient step `0`, 원장 `LOCKED_PENDING_AUDIT_AND_FREEZE` 유지)**

## 권위 있는 산출물 위치
- Phase 1A 동결 자산(`cc4c8e0` 불변, diff 0건 검증): `docs/01`–`02`, `core/co_jepa_acor.py`, `core/types.py`, `eval/baselines_nongrad.py`, `eval/metrics.py`, `eval/scalar_worlds.py`, `experiments/run_p1st001_nongrad_suite.py`, `tests/test_p1st001_contracts.py`, `results/p1st001_dev_nongrad_results.json` (`8/10 SUPPORTED`, H8·H10 `NOT_SUPPORTED`).
- Phase 1B 사전승인 기준 커밋(`6900641` 보존): `docs/03`–`06`, `results/p1st001_h8_h10_diagnostics_nonreporting.json`, `results/p1st001_deh_math_probes_nonreporting.json`.
- G-MIXDOG-05 사전등록 동결 실행 계약 및 코드:
  - `mixdog_phase1_single_tool/docs/07_G_MIXDOG_05_PREREGISTRATION_AND_EXECUTION_CONTRACT_KO.md`
  - `mixdog_phase1_single_tool/experiments/g05_authority_ledger.py` 및 `records/G_MIXDOG_05_AUTHORITY_LEDGER.json`
  - `mixdog_phase1_single_tool/eval/g05_eval_and_adjudicator.py`
  - `mixdog_phase1_single_tool/experiments/run_g_mixdog_05.py`
  - `mixdog_phase1_single_tool/core/neural_co_jepa_g5.py`, `eval/baselines_neural_g5.py`
  - `mixdog_phase1_single_tool/tests/test_p1st001_phase1b_neural_contracts.py` 및 `tests/test_p1st001_g05_execution_contracts.py` (`19/19 PASS`)

## 다음 실행 단계
1. 본 사전등록 동결 커밋 푸시 및 `git ls-remote` 일치·Drive 중간 스냅샷 보존.
2. `records/G_MIXDOG_05_AUTHORITY_LEDGER.json`을 `freeze_commit_sha`로 활성화(`AUTHORIZED_ACTIVE`).
3. 비보고 스모크 `1102025`(`12,600` steps) 실행 및 8개 스모크 게이트 검증.
4. 스모크 PASS 시 추가 승인 없이 DEV 24-루트(`1102001-1102024`, `302,400` steps) 단일 동결 실행 및 영구 잠금 복구(`COMPLETED_LOCKED_DO_NOT_REEXECUTE`).
5. 독립 사후 감사(0 gradient steps, 체크포인트 재적재 재평가 포함) → 최종 보고서·`SHA256SUMS.txt`·GitHub 푸시·Drive/ZIP(`P1ST001_DEH_COJEPA_G05_FINAL.zip`) 보존.
