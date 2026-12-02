# P1ST-001 연구 인계서 (`RESUME_HANDOFF`)

- **연구 ID**: `P1ST-001` (`NOUS-JEPA-PHASE1-SINGLE-TOOL-001`)
- **브랜치**: `research/nous-jepa-phase1-single-tool-001` (UFR-003 `81cedf3` 불변, Phase 1A 동결 `e4b7419` / 최종 `cc4c8e0` 불변 보존)
- **작성 시각(UTC)**: `2026-12-02T10:51Z`
- **인계 시점**: **P1ST-001 Phase 1B `G-MIXDOG-05` 완료·영구 재잠금·독립 사후 감사 PASS·GitHub(`2666fb3`) 및 로컬/원격 Drive 최종 보존 검증 완료 (`315,000` steps, `0.291124 CPU-h`, 실행 무결성 `PASS`, 과학 판정 `2/5 SUPPORTED` — `H4·H5 SUPPORTED`, `H1·H2·H3 NOT_SUPPORTED`, `COMPLETED_LOCKED_DO_NOT_REEXECUTE`)**

## 권위 있는 산출물 위치
- Phase 1A 동결 자산(`cc4c8e0` 불변, diff `0`건 검증): `docs/01`–`02`, `core/co_jepa_acor.py`, `core/types.py`, `eval/baselines_nongrad.py`, `eval/metrics.py`, `eval/scalar_worlds.py`, `experiments/run_p1st001_nongrad_suite.py`, `tests/test_p1st001_contracts.py`, `results/p1st001_dev_nongrad_results.json` (`8/10 SUPPORTED`, H8·H10 `NOT_SUPPORTED`).
- Phase 1B 사전승인(`6900641`) 및 사전등록 동결(`806422b`) 자산: `docs/03`–`07`, `core/neural_co_jepa_g5.py`, `eval/baselines_neural_g5.py`, `eval/g05_eval_and_adjudicator.py`, `experiments/g05_authority_ledger.py`, `experiments/run_g_mixdog_05.py`.
- `G-MIXDOG-05` 최종 실행 산출물·보고서·감사 기록:
  - 한국어 최종 연구 보고서 및 사전·사후 감사 기록: `mixdog_phase1_single_tool/docs/08_G_MIXDOG_05_FINAL_REPORT_AND_AUDITS_KO.md`
  - 영구 재잠금 권한 원장: `mixdog_phase1_single_tool/records/G_MIXDOG_05_AUTHORITY_LEDGER.json` (`COMPLETED_LOCKED_DO_NOT_REEXECUTE`)
  - 비보고 스모크 원시 결과(`1102025`): `mixdog_phase1_single_tool/results/p1st001_g05_smoke_nonreporting.json` + `results/g05_checkpoints_smoke/` (18 `.pt`)
  - DEV 24-루트 원시 결과(`1102001–1102024`): `mixdog_phase1_single_tool/results/p1st001_g05_dev_results.json` + `results/g05_checkpoints_dev/` (432 `.pt`, 450/450 무경사 재적재 최대 오차 `6.2e-15`)
  - GitHub 결과·체크포인트 기준 커밋: `2666fb3a9f4edb40068a000090171c0b0e40faba` (`research/nous-jepa-phase1-single-tool-001`, `ls-remote` 일치)
  - Drive 로컬 미러 스냅샷 및 ZIP: `G:\내 드라이브\Claude outputs\MIXDOG\NOUS_JEPA_PHASE1_SINGLE_TOOL_001\FINAL\P1ST001_DEH_COJEPA_G05_FINAL_2666fb3` (496파일 SHA 일치), `P1ST001_DEH_COJEPA_G05_FINAL.zip` (5.44 MB, SHA-256 `3b31947696ee59d36608e23eb3c34b9eeb79dcc01ae1c426f83bdcf6ff87baf3`, 496파일 SHA 일치)
  - 원격 Google Drive API 업로드·재읽기 검증 완료 (계정 `qazwdx2929@gmail.com`, 폴더 `1sw7zjAhl20UvIJ8Bs4uDtTaSG2pQish6`):
    - `P1ST-001_G05_FINAL_2666fb3_MANIFEST.json`: `fileId = 1xjGJeP4hCJAIH8lPfSTttaIoKh-nYa1r`
    - `P1ST-001_G05_FINAL_2666fb3_08_FINAL_REPORT_AND_AUDITS_KO.md`: `fileId = 12PwubjxjlIaGQgMMAOge9Zu4oVz_3N3b`

## 핵심 과학적 결론 및 후속 연구 인계
1. **실행 무결성 `PASS` / 과학 판정 `2/5 SUPPORTED`**: `DEH-CO-JEPA`는 `SIGReg`의 정적 방해변수 붕괴(`|corr| 0.08–0.16`, `nuis_st 0.99`)와 `IDM`의 방해변수 누설(`0.37–0.69`)을 압도하고 `SOW-4`를 `24/24` 기권(`H4`)하며 단조 정렬(Spearman `|ρ| 0.93–0.98`)을 학습했으나, `H1·H2·H3`에서 `NOT_SUPPORTED`였다.
2. **규명된 실패 기전**: 350-step AdamW 미수렴(300→350 스텝에서도 손실 `15%–40%` 추가 하락) + 비정규화 예측오차와 활성 힌지 평형(`72/72` 양성 루트 `e_null < 1.0`)이 유발한 포화형 비선형 곡률 왜곡(Spearman `0.98` vs Pearson `0.88–0.91`, 이동 부호별 체계적 기울기 편향, `slope_mae ≈ 0.176`). 비경사 `ACOR-V3`·`B2`(척도 불변 Rayleigh 몫)가 모든 양성 세계에서 압도적 우위 유지.
3. **다음 단계 (별도 연구·별도 승인 필요, `G-MIXDOG-05` 재실행 금지)**: 현재 가산형 이중 여기 힌지를 최종 원리로 간주하지 않고, 척도 불변(정규화) 연산자 일관성 목적함수·곡률 억제·최적화 수렴 개선을 비경사/수학 분석 우선으로 독립 연구한 뒤 신규 경로(`G-MIXDOG-06` 등)로 별도 등록·승인한다.
