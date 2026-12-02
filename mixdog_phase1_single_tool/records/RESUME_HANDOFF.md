# P1ST-001 연구 인계서 (`RESUME_HANDOFF`)

- **연구 ID**: `P1ST-001` (`NOUS-JEPA-PHASE1-SINGLE-TOOL-001`)
- **브랜치**: `research/nous-jepa-phase1-single-tool-001` (UFR-003 `81cedf3` 불변, Phase 1A 동결 `e4b7419` / 최종 `cc4c8e0` 불변 보존)
- **작성 시각(UTC)**: `2026-12-02T09:28Z`
- **인계 시점**: **Phase 1B 사전 준비·신경 구현·2차 코드 감사 반영·`G-MIXDOG-05` 등록안 완성 (`0.114505 CPU-h` 계측 + 단위 테스트 약 `0.004 CPU-h`, 신규 gradient step `0`, `G-MIXDOG-05` 잠금 유지, 사용자 승인 대기)**

## 권위 있는 산출물 위치
- Phase 1A 동결 자산(`cc4c8e0` 불변, diff 0건 검증): `docs/01`–`02`, `core/co_jepa_acor.py`, `core/types.py`, `eval/baselines_nongrad.py`, `eval/metrics.py`, `eval/scalar_worlds.py`, `experiments/run_p1st001_nongrad_suite.py`, `tests/test_p1st001_contracts.py`, `results/p1st001_dev_nongrad_results.json` (`8/10 SUPPORTED`, H8·H10 `NOT_SUPPORTED`).
- Phase 1B 진단·문헌·수학 산출물(`382d00a` 보존, 0 gradient steps):
  - `mixdog_phase1_single_tool/docs/04_EXISTING_JEPA_COLLAPSE_LITERATURE_REVIEW_KO.md`
  - `mixdog_phase1_single_tool/docs/05_H8_H10_MECHANISM_DIAGNOSIS_KO.md`
  - `mixdog_phase1_single_tool/docs/06_NEURAL_CO_JEPA_MATHEMATICAL_THEORY_KO.md`
  - `mixdog_phase1_single_tool/experiments/run_p1st001_h8_h10_diagnostics.py` → `results/p1st001_h8_h10_diagnostics_nonreporting.json`
  - `mixdog_phase1_single_tool/experiments/run_p1st001_deh_math_probes.py` → `results/p1st001_deh_math_probes_nonreporting.json`
- Phase 1B 실행 가능 신경 구현·비교군·계약·제안서(`G-MIXDOG-05` 하드락, 0 gradient steps):
  - `mixdog_phase1_single_tool/core/neural_co_jepa_g5.py`: DEH-CO-JEPA (`ResidualSiLUEncoder`, `Aff+(1)`, 정확한 릿지 Danskin 포락선, 첨도 상한 $\kappa_{\max}=6.5$, 스케일·이동 불변 관찰 가능 인증 게이트, `StepBudgetTracker` 및 런타임 `320,000` 스텝 상한).
  - `mixdog_phase1_single_tool/eval/baselines_neural_g5.py`: 동등 예산 경쟁군 3종(`NeuralSIGRegJEPA`, `NeuralIDMJEPA`, `NeuralDirectMLP`) + `NEURAL_DEH_NO_KURT` 절제.
  - `mixdog_phase1_single_tool/experiments/run_g_mixdog_05.py`: 잠금 러너 (`G5_PREREGISTERED_PLAN`, `torch.set_num_threads(1)`, `--check-lock --dry-run` `12.01 ms`).
  - `mixdog_phase1_single_tool/tests/test_p1st001_phase1b_neural_contracts.py`: 전체 스위트 `pytest` **14/14 PASS**.
  - `mixdog_phase1_single_tool/docs/03_G_MIXDOG_05_PROPOSAL_PENDING_APPROVAL_KO.md` 및 `records/GRADIENT_REGISTRATION.json`: 최신 설계·예산(`315,000 / 320,000` steps, `0.22 / 0.85 CPU-h`) 1:1 동기화.

## Phase 1B 사전 진단·수학·코드 감사 핵심 결과
- **H10($\sigma=0.08$)**: 당초 Schur 영공간 붕괴 가설 반증(Stage 1 단독 `B2` 16/16 평균 `|corr|=0.9886`, `slope_mae=0.0287`, Direct `-88.9%`, 이상치 `0/16`); 실제 원인은 Stage 2 비제약 1D RBF 차트의 잡음 회피 볼록·지수 왜곡(`scale_ratio 1.46-1.75`, `nonlin_r2_gap 0.42-0.59`).
- **H8(SOW-3 `atanh s`)**: 양(+) 드리프트 경계 평탄화(`shift_p -0.140`, `shift_m +0.142`); 10D 등방 RBF 비도구 채널 제거 시 `-47.3%`, 무잡음 시 `-23.6%`, 동시 제거 시 `-67.7%`(비가법적).
- **DEH-CO-JEPA 수학 및 코드 검증**: 구 손실의 M1(상수 붕괴 `L=0`)과 M2($\eta$-누설 정적 방해변수 `L=0` 및 $\epsilon\to 0$ 단조 붕괴)를 제거하고 이중 여기 제곱 힌지 + 첨도 상한 힌지를 정식화·구현. 독립 코드 1·2차 감사 지적(C7 `nu2+eps*u` 36-에피소드 오승인, 스텝 예산 연동, 단일 스레드 CPU-h 준수, 5개 arm 전수 `UNAVAILABLE`·구상태 차단)을 모두 해소해 24/24 SOW-1 루트에서 중심화 C7(`0/24`)·메아리(`0/24`) 차단과 `SOW-1(0.08)` 정상 리드아웃 승인(`24/24`)을 회귀 테스트로 확인.

## 다음 실행 단계 (사용자 `G-MIXDOG-05` 승인 이후)
1. 사용자의 `G-MIXDOG-05` 실행 승인(DEV `1102001-1102024`, 스모크 `1102025`, 총 상한 `320,000` steps / `0.85 CPU-h`, 보호 시드 금지) 수령.
2. `P1ST-G5-H1..H5` DEV 실행 엔트리포인트 추가 후 사전등록 동결 커밋·푸시·`ls-remote` 일치 확인.
3. 비보고 스모크 `1102025`(`12,600` steps)로 실제 경사 전파·파라미터 갱신·단일 스레드 CPU-h 검증 → DEV 24-루트(`302,400` steps) 1회 실행 및 사후 독립 감사.
