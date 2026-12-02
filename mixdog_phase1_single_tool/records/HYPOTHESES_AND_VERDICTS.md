# P1ST-001 사전등록 가설 및 판정 기준 (`HYPOTHESES_AND_VERDICTS`)

- **연구 ID**: `P1ST-001` (`NOUS-JEPA-PHASE1-SINGLE-TOOL-001`)
- **브랜치**: `research/nous-jepa-phase1-single-tool-001`
- **상태**: **사전등록 동결 완료 (독립 수학 검토 P1 0건 + 독립 사전 코드·누설 감사 PASS) — DEV 1회 실행 직전**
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
| **P1ST-H1** | `P1ST-1` (`1101001-1101024`) | SOW-1 아핀 도구 정규 좌표 및 연산자 기울기 복원 | `approved.rate >= 0.85` AND `approved.ci_lo >= 0.65` AND `abs_corr.mean >= 0.95` AND `abs_corr.ci_lo >= 0.92` AND `slope_mae.mean <= 0.06` (`n_valid == n_total`) | `PENDING_DEV` |
| **P1ST-H2** | `P1ST-1` (`1101001-1101024`) | 예측 가능 방해변수 포획 극복 (T1b/C2) — vs Standard Spectral JEPA (쌍대 동일 개입 + 고정 상태 방해변수 OOD 개입) | `delta_abs_corr_vs_std.mean >= 0.30` AND `ci_lo > 0.20` AND `rel_nuis_inv_rmse_vs_std.mean <= -0.50` AND `ci_hi < -0.30` (`n_valid == n_total`) | `PENDING_DEV` |
| **P1ST-H3** | `P1ST-1` (`1101001-1101024`) | 무기억 행동 메아리 함정 극복 (T1c/C3, T4) — vs Null-Only CO-JEPA (쌍대 비교) | (`delta_abs_corr_vs_null_only` 및 `rel_nuis_inv_rmse_vs_null_only` 모두 `n_valid == n_total`) AND ((`delta_abs_corr_vs_null_only.mean >= 0.20` AND `ci_lo > 0.10`) OR (`rel_nuis_inv_rmse_vs_null_only.mean <= -0.40` AND `ci_hi < -0.20`)) | `PENDING_DEV` |
| **P1ST-H4** | `P1ST-1` (`1101001-1101024`) | 다중 스텝 합성 롤아웃 ($k=5, 8$) — vs Direct Kernel Predictor (동일 60/20 분할) 및 T1a 왜곡 게이지 비제약 1D RBF 예측기 절제 (동일 60% 분할 + 정확한 해석적 역함수 `unwarp` 리드아웃, 오차 $<10^{-12}$) | `co_k5_nmse.mean <= 0.15` AND `rel_k8_vs_direct.mean <= -0.40` AND `ci_hi < -0.20` AND `rel_k8_vs_unconstrained.ci_hi < 0.0` (`n_valid == n_total`) | `PENDING_DEV` |
| **P1ST-H5** | `P1ST-1` (`1101001-1101024`) | 대수 법칙 자율 발견 (항등·역원·가환·2-스텝 단어 동치 + 평가자 $u$-공간 실증 확인) | `macro_f1.mean >= 0.85` AND `ci_lo >= 0.80` AND `empirical_comm_u_rmse.mean <= 0.05` (`n_valid == n_total`) | `PENDING_DEV` |
| **P1ST-H6** | `P1ST-1` (`1101001-1101024`) | 미관측 행동 2-pair 관계 전이 (`infer_operator_two_pairs` 직접 호출, 쌍대 동일 과제, 대조군은 비제약 예측기 하에서 허용되는 T1a 비아핀 게이지 증인 + 정확한 해석적 역함수 `unwarp` 리드아웃) 및 3-스텝 목표 계획 | `transfer_nmse_co.mean <= 0.15` AND `ci_hi <= 0.20` AND `rel_transfer_vs_unc.mean <= -0.30` AND `ci_hi < -0.15` AND `plan_success_rate.mean >= 0.75` AND `ci_lo >= 0.65` (`n_valid == n_total`) | `PENDING_DEV` |
| **P1ST-H7** | `P1ST-2` (`1101101-1101124`) | SOW-2 비선형 공액 도구($u = \log s$) — 동일 동결 학습기 | `approved.rate >= 0.85` AND `approved.ci_lo >= 0.65` AND `abs_corr_log_s.mean >= 0.92` AND `ci_lo >= 0.88` AND `slope_mae.mean <= 0.08` (`n_valid == n_total`) | `PENDING_DEV` |
| **P1ST-H8** | `P1ST-3` (`1101201-1101224`) | SOW-3 비선형 공액 도구($u = \operatorname{atanh} s$) — 동일 동결 학습기 | `approved.rate >= 0.85` AND `approved.ci_lo >= 0.65` AND `abs_corr_atanh_s.mean >= 0.92` AND `ci_lo >= 0.88` AND `slope_mae.mean <= 0.08` (`n_valid == n_total`) | `PENDING_DEV` |
| **P1ST-H9** | `P1ST-4` (`1101301-1101324`) | SOW-4 비선형화 접힘 부정 대조 — 자기 반증 `ABSTAIN` 및 양성 세계 커버리지 동시 검증 | `sow4_abstain.rate >= 0.90` AND `sow4_abstain.ci_lo >= 0.70` AND `positive_world_coverage >= 0.85` | `PENDING_DEV` |
| **P1ST-H10** | `P1ST-5` (`1101401-1101424`) | 무잡음 기준($\sigma=0$), 잡음 강건성($\sigma=0.08$ vs Direct), O1 감쇠 진단($\sigma=0.15$) 및 표본 효율($N_{\text{ep}}\in\{60,120,240\}$) | `sigma0_abs_corr.mean >= 0.98` AND `sigma0_slope_mae.mean <= 0.03` AND `sigma08_rel_k5_vs_direct.ci_hi < 0.0` (`n_valid == n_total`) | `PENDING_DEV` |

## 보조 진단 지표 (사전등록 보고, 주 판정과 분리)
- SOW-1 OOD 방해변수 전이 하의 `co_ood_abs_corr`, `co_ood_k5_nmse`.
- `P1ST-5`의 $\sigma=0.15$ 스케일링 기울기 감쇠 비율(`sigma15_scale_ratio_attenuation`, O1 errors-in-variables 진단) 및 표본 효율 곡선($N_{\text{ep}}=60, 120, 240$).
- SOW-4 오승인(`sow4_false_approved`) 및 `UNAVAILABLE` 건수(`sow4_unavailable`).
- 모든 루트의 등가중 단조 목적함수 하강 검증률(`all_roots_monotonic_rate`, $5\times 24=120$ 루트) 및 개별 적합 단위 검증률(`all_fits_monotonic_rate`, 스윕 포함 264 적합).

## DEV 실행 결과 (실행 후 기입)
- *미실행.*
