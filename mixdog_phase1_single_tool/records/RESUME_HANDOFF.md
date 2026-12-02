# P1ST-001 연구 인계서 (`RESUME_HANDOFF`)

- **연구 ID**: `P1ST-001` (`NOUS-JEPA-PHASE1-SINGLE-TOOL-001`)
- **브랜치**: `research/nous-jepa-phase1-single-tool-001` (UFR-003 `81cedf3` 불변 보존)
- **작성 시각(UTC)**: `2026-12-02T07:17Z`
- **인계 시점**: **사전등록 동결 완료 (독립 수학 검토 P1 0건 + 독립 사전 코드·누설 감사 PASS) — DEV 1회 실행 직전**

## 권위 있는 산출물 위치
- 수학·선정 문서: `mixdog_phase1_single_tool/docs/01_SINGLE_TOOL_SELECTION_AND_RATIONALE_KO.md`, `docs/02_CO_JEPA_MATHEMATICAL_FOUNDATIONS_KO.md`
- 핵심 구현: `mixdog_phase1_single_tool/core/co_jepa_acor.py` (ACOR-V3 Schur 보완, `eval/` 및 레거시 import 0건)
- 잠금 신경 경로: `mixdog_phase1_single_tool/core/neural_co_jepa_g5.py`, `experiments/run_g_mixdog_05.py` (`G-MIXDOG-05`, 0 step 잠금)
- 평가기·비경사 스위트: `mixdog_phase1_single_tool/eval/{scalar_worlds,baselines_nongrad,metrics}.py`, `experiments/run_p1st001_nongrad_suite.py`
- 계약 테스트: `mixdog_phase1_single_tool/tests/test_p1st001_contracts.py` (9/9 PASS)
- 공식 기록: `mixdog_phase1_single_tool/records/{RESEARCH_PLAN,HYPOTHESES_AND_VERDICTS,DESIGN_LOG,FAILURE_AND_COST_LOG,CPU_GPU_LEDGER,EXECUTION_STATE,RESUME_HANDOFF}.md`, `SEED_REGISTRY.json`, `GRADIENT_REGISTRATION.json`

## 즉시 이어갈 다음 작업
1. 동결 커밋(`git -c maintenance.auto=false`) → 원격 푸시 → `git ls-remote` 일치 확인.
2. `$env:OMP_NUM_THREADS=4`로 `py -m mixdog_phase1_single_tool.experiments.run_p1st001_nongrad_suite --mode dev --out mixdog_phase1_single_tool/results/p1st001_dev_nongrad_results.json` 1회 실행(재실행·덮어쓰기 금지).
3. DEV 결과를 `HYPOTHESES_AND_VERDICTS.md`, `CPU_GPU_LEDGER.md`, `EXECUTION_STATE.md`, `RESUME_HANDOFF.md`에 기록(사전등록 임계치 완화 금지).
4. 신규 독립 리뷰어로 DEV 결과 사후 감사 수행 및 `G-MIXDOG-05` 승인 대기 등록안 작성(실행 금지).
5. 최종 커밋·푸시·`git ls-remote` 검증 + Google Drive 신규 Phase 1 폴더 업로드(중간 스냅샷/최종본 분리, 덮어쓰기 금지) + `SHA256SUMS.txt` 무결성 확인.
