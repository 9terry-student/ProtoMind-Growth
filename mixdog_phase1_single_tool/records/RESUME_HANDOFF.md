# P1ST-001 연구 인계서 (`RESUME_HANDOFF`)

- **연구 ID**: `P1ST-001` (`NOUS-JEPA-PHASE1-SINGLE-TOOL-001`)
- **브랜치**: `research/nous-jepa-phase1-single-tool-001` (UFR-003 `81cedf3` 불변, Phase 1A 동결 `e4b7419` / 최종 `cc4c8e0` 불변 보존)
- **작성 시각(UTC)**: `2026-12-02T08:50Z`
- **인계 시점**: **Phase 1B 사전 준비 중간 체크포인트 — H8·H10 비경사 기전 진단, 선행 문헌 검토, DEH-CO-JEPA 수학 원리 정립 및 2차 독립 감사 보완 완료 (`0.114505 CPU-h`, 신규 gradient step `0`, `G-MIXDOG-05` 잠금 유지)**

## 권위 있는 산출물 위치
- Phase 1A 동결 자산(`cc4c8e0` 불변): `docs/01`–`02`, `core/co_jepa_acor.py`, `eval/*`, `experiments/run_p1st001_nongrad_suite.py`, `results/p1st001_dev_nongrad_results.json` (`8/10 SUPPORTED`, H8·H10 `NOT_SUPPORTED`).
- Phase 1B 진단·문헌·수학 산출물(신규, 0 gradient steps):
  - `mixdog_phase1_single_tool/docs/04_EXISTING_JEPA_COLLAPSE_LITERATURE_REVIEW_KO.md`
  - `mixdog_phase1_single_tool/docs/05_H8_H10_MECHANISM_DIAGNOSIS_KO.md`
  - `mixdog_phase1_single_tool/docs/06_NEURAL_CO_JEPA_MATHEMATICAL_THEORY_KO.md`
  - `mixdog_phase1_single_tool/experiments/run_p1st001_h8_h10_diagnostics.py` → `results/p1st001_h8_h10_diagnostics_nonreporting.json`
  - `mixdog_phase1_single_tool/experiments/run_p1st001_deh_math_probes.py` → `results/p1st001_deh_math_probes_nonreporting.json`
- 잠금 신경 경로 및 승인 대기안(갱신 예정): `core/neural_co_jepa_g5.py`, `experiments/run_g_mixdog_05.py`, `docs/03_G_MIXDOG_05_PROPOSAL_PENDING_APPROVAL_KO.md`, `records/GRADIENT_REGISTRATION.json`.

## Phase 1B 사전 진단·수학 핵심 결과
- **H10($\sigma=0.08$)**: 당초 Schur 영공간 붕괴 가설 반증(Stage 1 단독 `B2` 16/16 평균 `|corr|=0.9886`, `slope_mae=0.0287`, Direct `-88.9%`, 이상치 `0/16`); 실제 원인은 Stage 2 비제약 1D RBF 차트의 잡음 회피 볼록·지수 왜곡(`scale_ratio 1.46-1.75`, `nonlin_r2_gap 0.42-0.59`).
- **H8(SOW-3 `atanh s`)**: 양(+) 드리프트 경계 평탄화(`shift_p -0.140`, `shift_m +0.142`); 10D 등방 RBF 비도구 채널 제거 시 `-47.3%`, 무잡음 시 `-23.6%`, 동시 제거 시 `-67.7%`(비가법적).
- **DEH-CO-JEPA 수학 원리**: 구 손실의 M1(상수 붕괴 `L=0`)과 M2($\eta$-누설 정적 방해변수 `L=0` 및 $\epsilon\to 0$ 단조 붕괴)를 제거하고 이중 여기 제곱 힌지 + 첨도 상한 힌지($\kappa_{\max}=6.5, \varepsilon_{\text{var}}=10^{-6}$)를 정식화(L1, N1–N3). 2차 독립 적대적 감사로 N1e/N1f 정확화, 반례 N-C3($\sigma=0.08$ 1차 메아리 편향), N-C2(유한표본 암기 경계), N2 첨도 초과 확률(`0.66%/1.64%` per root)을 모두 정직하게 확증.

## 다음 실행 단계 (`G-MIXDOG-05` 승인 전 0 step 엄수)
1. 실행 가능한 신경 모델(`DEH-CO-JEPA` + `SIGReg-JEPA` + `IDM-JEPA` + `Direct Neural MLP` + `No-Dual-Hinge` 비교군)과 잠금 러너·계약 테스트 구현(승인 전 0 optimizer steps).
2. 붕괴·경계·경사 소유권·유한차분 경사 독립 사전 코드 감사 **PASS**.
3. `docs/03` 및 `GRADIENT_REGISTRATION.json`을 DEH-CO-JEPA 기준으로 갱신하고 최종 커밋·푸시·Drive·ZIP·보고서 완성.
