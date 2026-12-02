# P1ST-001 연구 인계서 (`RESUME_HANDOFF`)

- **연구 ID**: `P1ST-001` (`NOUS-JEPA-PHASE1-SINGLE-TOOL-001`)
- **브랜치**: `research/nous-jepa-phase1-single-tool-001` (UFR-003 `81cedf3` 불변 보존, 사전등록 동결 커밋 `e4b7419`)
- **작성 시각(UTC)**: `2026-12-02T07:28Z`
- **인계 시점**: **Phase 1A 비경사 24-루트 DEV 완료 (`8/10 SUPPORTED`, H8·H10 `NOT_SUPPORTED`, 0 gradient steps) — `G-MIXDOG-05` 사용자 승인 대기**

## 권위 있는 산출물 위치
- 수학·선정·승인안 문서:
  - `mixdog_phase1_single_tool/docs/01_SINGLE_TOOL_SELECTION_AND_RATIONALE_KO.md`
  - `mixdog_phase1_single_tool/docs/02_CO_JEPA_MATHEMATICAL_FOUNDATIONS_KO.md`
  - `mixdog_phase1_single_tool/docs/03_G_MIXDOG_05_PROPOSAL_PENDING_APPROVAL_KO.md` (**승인 대기, 잠금·0 step**)
- 핵심 구현(동결 커밋 `e4b7419` 불변): `mixdog_phase1_single_tool/core/co_jepa_acor.py`, `core/neural_co_jepa_g5.py`, `eval/{scalar_worlds,baselines_nongrad,metrics}.py`, `experiments/{run_p1st001_nongrad_suite,run_g_mixdog_05}.py`, `tests/test_p1st001_contracts.py` (9/9 PASS)
- 공식 DEV 결과(1회 실행, 덮어쓰기 금지): `mixdog_phase1_single_tool/results/p1st001_dev_nongrad_results.json`
- 공식 기록: `mixdog_phase1_single_tool/records/{RESEARCH_PLAN,HYPOTHESES_AND_VERDICTS,DESIGN_LOG,FAILURE_AND_COST_LOG,CPU_GPU_LEDGER,EXECUTION_STATE,RESUME_HANDOFF}.md`, `SEED_REGISTRY.json`, `GRADIENT_REGISTRATION.json`

## Phase 1A 핵심 결과 요약 (사후 완화 없음)
- **충족 (8/10)**: H1(SOW-1 24/24, `|corr|=0.9993`, `slope_mae=0.0106`), H2(방해변수 `+0.848`, `-92.2%`), H3(행동 메아리 `+0.369`, `-43.6%`), H4(8-step 롤아웃 vs Direct `-99.5%`, vs 비제약 `-90.2%`), H5(대수 법칙 `macro_f1=0.927`, `u_rmse=0.0163`), H6(2-pair 전이 `-90.9%`, 계획 `100%`), H7(SOW-2 `log s` 24/24, `|corr|=0.9735`, `slope_mae=0.0369`), H9(SOW-4 자기 반증 24/24 `ABSTAIN`, 오승인 0, 양성 세계 커버리지 72/72 = `100%`).
- **미충족 (2/10, F-006)**:
  - **H8 (SOW-3 `atanh s`)**: 24/24 승인·`|corr|=0.9512`이나 `slope_mae = 0.0937 > 0.08`.
  - **H10 (고잡음 $\sigma=0.08$)**: $\sigma=0.00$ 충족 및 18/24 루트 중앙값 `-71.3%` 우세이나 소수 이상치(`1101401`, `1101413`, `scale_ratio ~ 1.35–1.38`)로 `ci_hi = +0.1690 > 0`.
- **단조성·자원**: 루트 120/120(100%), 적합 264/264(100%), 누적 `0.079700 CPU-h`, GPU `0`, gradient step `0`.

## 다음 세션/사용자 의사결정 대기 사항
1. **사용자(테리) 승인 대기**: `docs/03_G_MIXDOG_05_PROPOSAL_PENDING_APPROVAL_KO.md`의 Phase 1B 신경 CO-JEPA(`G-MIXDOG-05`, 시드 `1102001–1102024`, 총 60,000 steps / `0.90 CPU-h` 상한, 보호 시드 미사용) 승인 여부. 승인 전 실행 금지.
2. **비경사 후속 선택지(승인 불필요)**: H8 경계 거리별 오차 분해 및 H10 Schur 영공간 잡음 에너지 진단(비보고 시드 `1100101–1100199`만 사용)을 통해 두 미검증 기전 가설을 직접 계측·검증 가능.
