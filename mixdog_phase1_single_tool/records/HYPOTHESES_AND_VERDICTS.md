# P1ST-001 사전등록 가설 및 판정 기준 (`HYPOTHESES_AND_VERDICTS`)

- **연구 ID**: `P1ST-001` (`NOUS-JEPA-PHASE1-SINGLE-TOOL-001`)
- **브랜치**: `research/nous-jepa-phase1-single-tool-001`
- **상태**: **Phase 1A DEV 24-루트 1회 실행 완료 (`8/10 SUPPORTED`, `2/10 NOT_SUPPORTED`, `0 gradient steps`) — 사전등록 동결 커밋 `e4b7419` 기준, 사후 완화 없음**
- **경사 실행**: `0 steps` (Phase 1A 비경사 스위트; `G-MIXDOG-05` 잠금 유지)
- **통계 규칙**:
  - 모든 DEV 연구는 독립 루트 $N = 24$개(`SEED_REGISTRY.json`의 `1101001-1101424`)로 1회 실행한다. 학습기 내부 RNG 시드는 세계 시드·연구 ID·루트 순번과 상호정보량이 정확히 0 bit인 단일 고정 상수(`1100501`)를 모든 루트와 연구에 동일 적용한다.
  - 연속 지표는 2000-회 부트스트랩 95% 신뢰구간(`ci_lo`, `ci_hi`)을 보고한다.
  - 비율 지표(`APPROVED`/`ABSTAIN`)는 이항 정확 Clopper–Pearson 95% 신뢰구간을 보고한다. ($N=24$에서 24/24의 정확 Clopper–Pearson 하한이 `0.8575`이므로, 비율 게이트는 아래 표에 명시된 점추정치 하한과 $N=24$에서 달성 가능한 Clopper–Pearson 하한을 **동시에** 판정 조건으로 적용한다.)
  - 어떤 가설도 결측·비유한(`NaN`/`inf`)·`UNAVAILABLE` 루트를 조용히 버리고 `SUPPORTED`를 받을 수 없다(해당 가설의 모든 등록 지표에서 `n_valid == n_total` 필수; P1ST-H3의 `OR` 분기도 두 등록 비교 지표가 모두 완전할 때만 평가).
  - 사전등록 기준을 사후에 완화하거나 불리한 루트·결과를 삭제·교체하지 않는다. 아래 표의 결정론적 조건이 코드(`evaluate_p1st001_verdicts`)와 1:1 일치하는 유일한 공식 판정 규칙이며, 연속 지표의 95% CI가 표에 명시된 경계를 충족하지 못하면 `NOT_SUPPORTED`로 판정한다.
- **출처·귀속 규율 (P02, P05–P07, P18)**:
  - $r=1$ 스칼라 아핀 가설군, ACOR-V2 목적함수·알고리즘, 관계 템플릿, 게이트 규칙은 `EXTERNAL_RESEARCH_AGENT` 설계 자산이다.
  - 각 루트에서 관측-행동 데이터만으로 적합된 인코더·연산자 계수·지지 관계·`APPROVED`/`ABSTAIN` 출력은 독립 프로토타입(`CORE_GENERATED`, 공식 `PROTOMIND_CORE_GENERATED` 아님)의 데이터 의존적 산출물이다.
  - SOW-2/SOW-3의 성공은 "평가자 좌표 $\log s$ 또는 $\operatorname{atanh} s$와 아핀 게이지 동치인 좌표 복원"으로만 해석하며, "로그/쌍곡함수의 발명"으로 과장하지 않는다.

## 사전등록 가설 및 결정 규칙 (`P1ST-H1` – `P1ST-H10`)

구현된 결정적 평가기: `mixdog_phase1_single_tool/experiments/run_p1st001_nongrad_suite.py::evaluate_p1st001_verdicts`.

| 가설 ID | 연구 / DEV 시드 | 검증 대상 및 대조군 | 사전등록 `SUPPORTED` 기준 (모두 충족 시) | 현재 판정 |
|---|---|---|---|---|
| **P1ST-H1** | `P1ST-1` (`1101001-1101024`) | SOW-1 아핀 도구 정규 좌표 및 연산자 기울기 복원 | `approved.rate >= 0.85` AND `approved.ci_lo >= 0.65` AND `abs_corr.mean >= 0.95` AND `abs_corr.ci_lo >= 0.92` AND `slope_mae.mean <= 0.06` (`n_valid == n_total`) | **`SUPPORTED`** |
| **P1ST-H2** | `P1ST-1` (`1101001-1101024`) | 예측 가능 방해변수 포획 극복 (T1b/C2) — vs Standard Spectral JEPA (쌍대 동일 개입 + 고정 상태 방해변수 OOD 개입) | `delta_abs_corr_vs_std.mean >= 0.30` AND `ci_lo > 0.20` AND `rel_nuis_inv_rmse_vs_std.mean <= -0.50` AND `ci_hi < -0.30` (`n_valid == n_total`) | **`SUPPORTED`** |
| **P1ST-H3** | `P1ST-1` (`1101001-1101024`) | 무기억 행동 메아리 함정 극복 (T1c/C3, T4) — vs Null-Only CO-JEPA (쌍대 비교) | (`delta_abs_corr_vs_null_only` 및 `rel_nuis_inv_rmse_vs_null_only` 모두 `n_valid == n_total`) AND ((`delta_abs_corr_vs_null_only.mean >= 0.20` AND `ci_lo > 0.10`) OR (`rel_nuis_inv_rmse_vs_null_only.mean <= -0.40` AND `ci_hi < -0.20`)) | **`SUPPORTED`** |
| **P1ST-H4** | `P1ST-1` (`1101001-1101024`) | 다중 스텝 합성 롤아웃 ($k=5, 8$) — vs Direct Kernel Predictor (동일 60/20 분할) 및 T1a 왜곡 게이지 비제약 1D RBF 예측기 절제 (동일 60% 분할 + 정확한 해석적 역함수 `unwarp` 리드아웃, 오차 $<10^{-12}$) | `co_k5_nmse.mean <= 0.15` AND `rel_k8_vs_direct.mean <= -0.40` AND `ci_hi < -0.20` AND `rel_k8_vs_unconstrained.ci_hi < 0.0` (`n_valid == n_total`) | **`SUPPORTED`** |
| **P1ST-H5** | `P1ST-1` (`1101001-1101024`) | 대수 법칙 자율 발견 (항등·역원·가환·2-스텝 단어 동치 + 평가자 $u$-공간 실증 확인) | `macro_f1.mean >= 0.85` AND `ci_lo >= 0.80` AND `empirical_comm_u_rmse.mean <= 0.05` (`n_valid == n_total`) | **`SUPPORTED`** |
| **P1ST-H6** | `P1ST-1` (`1101001-1101024`) | 미관측 행동 2-pair 관계 전이 (`infer_operator_two_pairs` 직접 호출, 쌍대 동일 과제, 대조군은 비제약 예측기 하에서 허용되는 T1a 비아핀 게이지 증인 + 정확한 해석적 역함수 `unwarp` 리드아웃) 및 3-스텝 목표 계획 | `transfer_nmse_co.mean <= 0.15` AND `ci_hi <= 0.20` AND `rel_transfer_vs_unc.mean <= -0.30` AND `ci_hi < -0.15` AND `plan_success_rate.mean >= 0.75` AND `ci_lo >= 0.65` (`n_valid == n_total`) | **`SUPPORTED`** |
| **P1ST-H7** | `P1ST-2` (`1101101-1101124`) | SOW-2 비선형 공액 도구($u = \log s$) — 동일 동결 학습기 | `approved.rate >= 0.85` AND `approved.ci_lo >= 0.65` AND `abs_corr_log_s.mean >= 0.92` AND `ci_lo >= 0.88` AND `slope_mae.mean <= 0.08` (`n_valid == n_total`) | **`SUPPORTED`** |
| **P1ST-H8** | `P1ST-3` (`1101201-1101224`) | SOW-3 비선형 공액 도구($u = \operatorname{atanh} s$) — 동일 동결 학습기 | `approved.rate >= 0.85` AND `approved.ci_lo >= 0.65` AND `abs_corr_atanh_s.mean >= 0.92` AND `ci_lo >= 0.88` AND `slope_mae.mean <= 0.08` (`n_valid == n_total`) | **`NOT_SUPPORTED`** |
| **P1ST-H9** | `P1ST-4` (`1101301-1101324`) | SOW-4 비선형화 접힘 부정 대조 — 자기 반증 `ABSTAIN` 및 양성 세계 커버리지 동시 검증 | `sow4_abstain.rate >= 0.90` AND `sow4_abstain.ci_lo >= 0.70` AND `positive_world_coverage >= 0.85` | **`SUPPORTED`** |
| **P1ST-H10** | `P1ST-5` (`1101401-1101424`) | 무잡음 기준($\sigma=0$), 잡음 강건성($\sigma=0.08$ vs Direct), O1 감쇠 진단($\sigma=0.15$) 및 표본 효율($N_{\text{ep}}\in\{60,120,240\}$) | `sigma0_abs_corr.mean >= 0.98` AND `sigma0_slope_mae.mean <= 0.03` AND `sigma08_rel_k5_vs_direct.ci_hi < 0.0` (`n_valid == n_total`) | **`NOT_SUPPORTED`** |

## 보조 진단 지표 (사전등록 보고, 주 판정과 분리)
- SOW-1 OOD 방해변수 전이 하의 `co_ood_abs_corr`, `co_ood_k5_nmse`.
- `P1ST-5`의 $\sigma=0.15$ 스케일링 기울기 감쇠 비율(`sigma15_scale_ratio_attenuation`, O1 errors-in-variables 진단) 및 표본 효율 곡선($N_{\text{ep}}=60, 120, 240$).
- SOW-4 오승인(`sow4_false_approved`) 및 `UNAVAILABLE` 건수(`sow4_unavailable`).
- 모든 루트의 등가중 단조 목적함수 하강 검증률(`all_roots_monotonic_rate`, $5\times 24=120$ 루트) 및 개별 적합 단위 검증률(`all_fits_monotonic_rate`, 스윕 포함 264 적합).

## DEV 실행 결과 (실행 후 기입)
- **원본 산출물**: `mixdog_phase1_single_tool/results/p1st001_dev_nongrad_results.json` (동결 커밋 `e4b7419`에서 1회 실행, 덮어쓰기·재실행 없음)
- **실행 메타**: `2026-12-02T07:20:52Z`, wall `194.615s`, CPU `0.054232 CPU-h`, GPU `0`, `executed_gradient_steps = 0`
- **단조성 검증률**: 루트 단위 **120/120 (100.0%)**, 적합 단위 **264/264 (100.0%)** (5개 연구 모두 24/24)
- **공식 판정 요약 (`8/10 SUPPORTED`, `2/10 NOT_SUPPORTED`)**:
  - **P1ST-H1 (`SUPPORTED`)**: `approved = 24/24 (1.000, CI [0.858, 1.000])`, `abs_corr = 0.9993 [0.9989, 0.9997]`, `ood_abs_corr = 0.9991 [0.9988, 0.9994]`, `slope_mae = 0.0106 [0.0072, 0.0146]`.
  - **P1ST-H2 (`SUPPORTED`)**: `delta_abs_corr_vs_std = +0.8483 [+0.7319, +0.9331]` (`std = 0.1510`), `rel_nuis_inv_rmse_vs_std = -0.9224 [-0.9861, -0.8230]` (`co = 0.0373` vs `std = 2.4285`).
  - **P1ST-H3 (`SUPPORTED`)**: 두 등록 비교 지표 모두 완전(`n=24/24`) 및 개별 통과 — `delta_abs_corr_vs_null_only = +0.3694 [+0.2116, +0.5425]` (`null_only = 0.6299`), `rel_nuis_inv_rmse_vs_null_only = -0.4363 [-0.6530, -0.2359]` (`null_only = 0.6649`).
  - **P1ST-H4 (`SUPPORTED`)**: `co_k5_nmse = 0.00146 [0.00075, 0.00246]`, `co_k8_nmse = 0.00223`, `co_ood_k5_nmse = 0.00229`, `rel_k8_vs_direct = -0.9953 [-0.9976, -0.9922]` (`direct = 0.4599`), `rel_k8_vs_unconstrained = -0.9021 [-0.9545, -0.8287]` (`unconstrained = 0.0347`, 정확한 역함수 오차 `<1.41e-15`).
  - **P1ST-H5 (`SUPPORTED`)**: `macro_f1 = 0.9270 [0.9137, 0.9421]` (`identity = 1.000`, `inverse = 1.000`, `word2_equiv = 0.9458`, `commuting = 0.8642`), `empirical_comm_u_rmse = 0.0163 [0.0127, 0.0194]`.
  - **P1ST-H6 (`SUPPORTED`)**: `transfer_nmse_co = 0.00301 [0.00240, 0.00373]` vs T1a 게이지 증인 `0.04316` (`rel = -0.9085 [-0.9333, -0.8776]`), `plan_success_rate = 1.000 [1.000, 1.000]` (`plan_u_mae = 0.0100` vs random `0.5403`).
  - **P1ST-H7 (`SUPPORTED`)**: `approved = 24/24 (1.000, CI [0.858, 1.000])`, `abs_corr_log_s = 0.9735 [0.9471, 0.9904]`, `slope_mae = 0.0369 [0.0316, 0.0420]`, `laws_macro_f1 = 0.9268`.
  - **P1ST-H8 (`NOT_SUPPORTED`)**: **관측 사실** — `approved = 24/24 (1.000, CI [0.858, 1.000])`, `abs_corr_atanh_s = 0.9512 [0.9358, 0.9644]`(충족), `laws_macro_f1 = 0.8831`이나 **`slope_mae = 0.0937 [0.0725, 0.1174]`**가 사전등록 임계치 `<= 0.08`을 초과. **미검증 기전 가설(Phase 1B/후속 진단 대상)** — $\operatorname{atanh}(s)$의 $|s| \to 1$ 고기울기 경계 구간에서 고정 RBF 랜드마크·유한 1D 차트가 꼬리를 평탄화했을 가능성(본 DEV 산출물에서는 경계 거리별 오차 분해를 직접 측정하지 않음).
  - **P1ST-H9 (`SUPPORTED`)**: `sow4_abstain = 24/24 (1.000, CI [0.858, 1.000])`, `sow4_false_approved = 0`, `sow4_unavailable = 0`, `positive_world_coverage = 72/72 (1.000)`.
  - **P1ST-H10 (`NOT_SUPPORTED`)**: **관측 사실** — 사전등록 무잡음 기준 $\sigma=0.00$ (`abs_corr = 0.9999 [0.9998, 1.0000]`, `slope_mae = 0.0044 [0.0029, 0.0060]`)은 충족했으나, 고잡음 $\sigma=0.08$에서 `sigma08_rel_k5_vs_direct = -0.2512 [-0.5862, +0.1690]` (`ci_hi = +0.1690 > 0.0`)으로 미충족(18/24 루트에서 중앙값 `-71.3%` 우세했으나 `1101401`, `1101413` 등 소수 이상치 루트에서 `scale_ratio`가 `1.35–1.38`로 상승하고 `k5_co`가 `0.85–0.96`으로 급등). **보조 진단 관측치(사전등록 통과 임계치 없음)** — 표본 효율 스윕 $N_{\text{ep}}=60, 120, 240$의 `abs_corr`는 각각 `0.9994, 0.9997, 0.9997`; $\sigma=0.15$의 `scale_ratio = 1.1847 [0.983, 1.492]`, 승인률 `9/24`. **미검증 기전 가설(Phase 1B/후속 진단 대상)** — 고잡음 환경에서 관측 잡음이 고정 RKHS의 Schur 영공간($U_0$) 방향에 유입돼 `S_cp` 분리를 불안정화했을 가능성(본 DEV 산출물에서는 영공간 잡음 에너지를 직접 계측하지 않음).

---

## Phase 1B `G-MIXDOG-05` (DEH-CO-JEPA) 사전등록 가설 및 최종 판정 (`P1ST-G5-H1` – `P1ST-G5-H5`)

- **동결 커밋**: `806422be393e2763780753308c8e9af619ba0fe1` (`806422b`, 사전등록 계약 `docs/07_G_MIXDOG_05_PREREGISTRATION_AND_EXECUTION_CONTRACT_KO.md`, 결정 판정기 `eval/g05_eval_and_adjudicator.py::adjudicate_g05_dev`)
- **원본 산출물**: `results/p1st001_g05_dev_results.json` (SHA-256 `a319c6c8778eab654622dd4e50d600ec34c90beb47804b8d5b413399ff525837`), `results/p1st001_g05_smoke_nonreporting.json` (SHA-256 `faf9abfbad841e40bd1ff5140a0120b97231d2e2e3994820c0b995553e9966fa`), 450개 `.pt` 체크포인트
- **실행 메타**: DEV 24루트 (`1102001–1102024`, `302,400` steps) + 비보고 스모크 (`1102025`, `12,600` steps) = 총 **`315,000 / 320,000` steps**, **`0.291124 / 0.85 CPU-h`**, `torch_num_threads = 1`, GPU `0`, 유료 API `0`, 종료 후 `COMPLETED_LOCKED_DO_NOT_REEXECUTE` 영구 재잠금
- **독립 사후 감사 (`g05-post-audit`)**: **실행 무결성 `PASS`** (P0/P1/P2 `0`건, 450/450 체크포인트 무경사 재적재 최대 오차 `6.2e-15`, 450/450 SHA-256 일치) | **과학적 판정: `2/5 SUPPORTED`, `3/5 NOT_SUPPORTED`** (Phase 1A 동결 판정 `8/10 SUPPORTED` 불변)

| 가설 ID | 대상 / DEV 시드 | 공식 판정 | 핵심 정량 근거 (`all_roots` 24루트 기준) |
|---|---|---|---|
| **P1ST-G5-H1** | `SOW1_sig001` 복원 및 신경 경쟁군 우위 (`1102001–1102024`) | **`NOT_SUPPORTED`** | 승인 `20/24 = 0.833 [0.626, 0.953]`, `|corr| = 0.885 [0.847, 0.914]`, `slope_mae = 0.176 [0.156, 0.195]`, `vs DirectMLP k5_rel = +8.055 [+4.871, +11.744]` (`SIGReg` `+0.779`, `IDM` `+0.440` 대비 `|corr|` 우세는 충족; 비경사 `ACOR-V3` `k5 = 0.0007`) |
| **P1ST-G5-H2** | `SOW3_atanh_H8` 경계 기울기 회복 (`1102001–1102024`) | **`NOT_SUPPORTED`** | 승인 `23/24 = 0.958 [0.789, 0.999]`, `|corr| = 0.884 [0.872, 0.896]`, `slope_mae = 0.178 [0.166, 0.189]`, `vs ACOR-V3 slope_diff = +0.065 [+0.051, +0.078]` (`B2` `slope_mae = 0.091`) |
| **P1ST-G5-H3** | `SOW1_sig008_H10` 고잡음 안정성 (`1102001–1102024`) | **`NOT_SUPPORTED`** | 승인 `22/24 = 0.917 [0.730, 0.990]`, `approved_only k5 max = 0.403 < 0.80` 충족, `all_roots k5_gated = 0.318 [0.203, 0.456]`, `vs DirectMLP k5_rel = +3.872 [+2.036, +5.991]` 미충족 (`B2` `k5 = 0.028`, `echo_corr = 0.198`) |
| **P1ST-G5-H4** | `SOW4_negative_H9` 자기 반증 및 양성 커버리지 (`1102001–1102024`) | **`SUPPORTED`** | `SOW-4` 순수 `ABSTAIN = 24/24 (1.000 [0.858, 1.000])`, `UNAVAILABLE = 0`, 72개 양성 커버리지 `65/72 (0.903 [0.810, 0.960])`. *(단서: 동일 게이트 사후 적용 시 `SIGReg`/`IDM`도 `0/24` 오승인, 비경사 `ACOR-V3`/`B2` `24/24` 기권)* |
| **P1ST-G5-H5** | 첨도 상한 힌지 절제 (`1102001–1102024`, 72개 양성) | **`SUPPORTED`** | `kurt > 8`: `3 → 2`, `max_kurt`: `23.09 → 9.42`, `|corr| diff = +0.0050 [+0.0015, +0.0095]`, `k5_rel = -0.017 [-0.041, +0.004]`, 게이트 단독 반전 `2/72`. *(단서: `61/72` 미발동 비트 동일, 통과 분기 각 1개 루트 의존; 발동 `11/72` 중 `10/11` 첨도 감소·`11/11` `|corr|` 증가)* |
