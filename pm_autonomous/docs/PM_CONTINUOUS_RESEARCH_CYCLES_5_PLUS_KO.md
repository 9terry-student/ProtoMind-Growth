# ProtoMind Antigravity 완전 자율 과학 연구 보고서 (Cycles 5~7+)

- **승인 권한 체계**: `PM-USER-20261116-CONTINUOUS-AUTONOMOUS` (헌장 P01~P17 준수, ContraMamba Mechanism 동등 지속적 완전 자율 연구 승인; 기존 `PM-USER-20261116-DIAGNOSTIC` 읽기 전용 진단 권한 별도 보존)
- **기준 과학 커밋**: `a5c971381e0a0c7b96fd01cae72beb06d9ac5efa` (원본 `/home/antigravity/9terry-student/ProtoMind-Growth` `main` 및 Cycles 1~4 역사적 기록 **무변경 보존**)
- **격리 및 무결성 원칙**:
  - `oracle_to_model == False`, `oracle_to_policy == False` (`BlindEnvSession` 비공개 `_spec` 캡슐화, 학습·탐지·계획 단계에 정답/국면/경계/임계값/기울기 일체 비노출)
  - 모든 신규 개발·학습은 `FROZEN_V101_CONFIRMATION_SEEDS`와 엄격히 분리된 암호학적 난수 `dev_seeds >= 10^12`에서만 수행
  - 각 연구 후보별 `gradient_ownership_contract` 사전 명세 및 독립 Reviewer(P6) 사후 SHA-256/`max_abs_delta` 실측 검증

---

## 1. 자율 연구 권한 전환 및 `WAIT_AUTHORITY` 재심사 (`upgrade-authority` & `readjudicate`)

1. `pm_autonomous/core.py`, `pm_autonomous/engine.py`, `pm_autonomous/supervisor.py`에 `PM-USER-20261116-CONTINUOUS-AUTONOMOUS` 권한 게이트(`normal_max_cycles = null`, `max_versions = null`, `fixed_final_architecture = null`), `BlindEnvSession` (`pm_autonomous/blind_env.py`), 및 PyTorch/NumPy 격리 실행·Gradient Ownership 감사기(`pm_autonomous/research_runner.py`)를 구축하였다.
2. 기존 `WAIT_AUTHORITY` 상태로 보류되어 있던 `H-V011-REGIME-CHANGEPOINT-ARCH`를 새 승인 범위로 재심사(`ELIGIBLE_PROMOTED`)하여 Cycle 5(`H-V011-REGIME-CHANGEPOINT-ARCH-V1`)로 즉시 재개하고, 이후 모든 사이클을 Live AI 서브에이전트(`pm-ag-director` → `pm-ag-executor` → `pm-ag-reviewer` [P6 격리] → `pm-ag-critic` → `ResearchMemory`) 순환으로 연속 실행하였다.

---

## 2. Cycle 5 (`ag-6d14e854d274437b`, `H-V011-REGIME-CHANGEPOINT-ARCH-V1`) 실측 결과

- **Provenance**: `LIVE_ANTIGRAVITY_AI_SUBAGENT` (`v011_tail_regime_active_probe_v1`)
- **개발 시드 (`3`개, 확인 시드와 완전 분리)**: `[3322173342869865023, 6087218804764565110, 4040384180915251492]`
- **Gradient Ownership 계약**: `trainable_modules = ["sgd_head", "regime_gate_params", "discovered_hinge_blocks"]`, `frozen_modules = ["v09_sparse_backbone"]` (`max_abs_delta == 0.0`, SHA-256 불변 검증 완료)

| Arm | `mean_recall` | `mean_non_old_recall` | `mean_false_slot_approval_rate` | `mean_eligible_success_rate` | `mean_eligible_error` | `mean_eval_mse` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `v101_growth_baseline` | `0.095267` | `0.0` | `0.0` | `0.0` | `1.662644` | `0.006148` |
| `v011_active_probe_only` | `0.047633` | `0.0` | `0.0813` | `0.0` | `1.662644` | `0.007382` |
| `v011_no_preserve` | `0.0` | `0.0` | `0.0` | `0.0` | `1.534246` | `0.00337` |
| `v011_tail_regime_only` | `0.285733` | `0.2222` | `0.0` | `0.0` | `1.662644` | `0.0032` |
| `v011_no_gate` | `0.5238` | `0.6111` | `0.1171` | `0.0` | `1.72586` | `0.00427` |
| **`v011_full`** | **`0.619067`** | **`0.666667`** | `0.0127` | **`0.0`** | `1.708385` | `0.00599` |

- **판정 (`Reviewer`: `VERIFIED_RESEARCH` / `Critic`: `FALSIFIED`)**:
  - 꼬리-놀람도 국면 분할 + 경계 탐색 프로빙(`v011_full`)은 관계 발견 재현율을 `0.095267 → 0.619067` (`+0.5238`, 비-`old` `0.0 → 0.666667`)로 도약시켰으나, 미관측 조합 계획 성공률은 여전히 **`0.0`**(`eligible_success_rate < 0.20`)으로 사전 등록 반증 기준에 의해 `FALSIFIED` 판정되었다.
  - **핵심 과학적 규명 (Discovery-to-Planning Chasm)**: 관계 발견만으로는 다단계 계획이 전혀 작동하지 않으며, rollout 폐루프 피드백(`advance(h, a, pred_comp)` 및 `x[:, 6:]`), `(regime_id, slot)` 기억 라우팅, 그리고 `k`-step 일관성 학습 결손이 원인임을 규명하였다.

---

## 3. Cycle 6 (`ag-19b2f57524e242d8`, `H-V012-ROLLOUT-FEEDBACK-AND-MULTI-HOP-PLANNING`) 실측 결과

- **Provenance**: `LIVE_ANTIGRAVITY_AI_SUBAGENT` (`v012_rollout_feedback_multihop_v1`, 실행 시간 `187.1728s`, `executor-repair` 1회 수리 후 `Reviewer` P6 일치 검증 1회 통과)
- **개발 시드 (`5`개, 완전 분리)**: `[6713389698850722750, 1230868854863987617, 3015276371989848402, 8665832234439673968, 2299786046934405251]`
- **Gradient Ownership 계약 및 실측 감사**:
  - 주 후보 `v012_hybrid_multihop_full` (`contract_satisfied: true`): `v09_sparse_backbone` 완전 동결 (`max_abs_delta = 0.0`, `pre == post == 0e462e6934bdb76d...`), 학습 모듈 5종 전부 비영(non-zero) 갱신 실측 (`sgd_head` `0.4088`, `regime_gate_params` `7.6873`, `discovered_hinge_blocks` `1.4628`, `neural_residual_transition_head` `0.2019`, `regime_slot_memory` `2.2289`), `forward_usage_perturbation_all_passed = true`.
  - 분리 대조군 `v012_unlocked_backbone_control`: `v09_sparse_backbone` 명시적 잠금 해제 감사(`updated: true`, `max_abs_delta: 0.3284028769`).

| Arm | `mean_recall` | `mean_A_recall` | `mean_precision` | `false_slot_rate` | `eligible_success_rate` | `mean_eligible_error` | `mean_eval_mse` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `cycle5_v011_baseline` | `0.4857` | `0.60` | `0.73668` | `0.00572` | `0.06666` | `1.067271` | `0.00247` |
| `v012_rollout_feedback_wired` (A) | **`0.51428`** | `0.40` | `0.85334` | `0.0` | `0.33334` | `0.432412` | `0.001798` |
| `v012_per_regime_memory_unrolled` (A+B+C) | `0.45714` | `0.40` | `0.78668` | `0.0` | **`0.36666`** | `0.548997` | **`0.001266`** |
| **`v012_hybrid_multihop_full` (A+B+C+D)** | `0.45714` | `0.60` | **`0.86666`** | **`0.0`** | **`0.33334`** | **`0.351126`** | `0.00157` |
| `v012_unlocked_backbone_control` | `0.4857` | `0.60` | `0.84666` | `0.0` | `0.26666` | `0.342878` | `0.013832` (8.8x 드리프트) |
| `all_pairs` (부정 대조군) | `0.28572` | `0.40` | `0.10` | `0.65182` (`5518` FP) | `0.20` | `1.180758` | `0.002443` |
| `no_plan_use` (계획 개입 대조군) | `0.45714` | `0.60` | `0.86666` | `0.0` | **`0.0`** | `1.39226` | `0.00157` |

- **인과 개입 검증 (`v012_hybrid_multihop_full`)**:
  - `remove_discovered_hinges`: `eligible_success_rate = 0.0`, `mean_eligible_error = 1.39226` (`~3.97x` 악화)
  - `shuffle_discovered_hinges`: `eligible_success_rate = 0.0`, `mean_eligible_error = 1.39226`
  - 경쟁 가설 **H3 (가산 힌지 무력성)** 및 **H2 (무작위 백본 해제 필수성)** **반증(Deprecated)**: 발견된 힌지가 폐루프 계획 이득(`0.0 -> 0.33334/0.36666`)의 유일한 인과적 동인이며, 무작위 `v09_sparse_backbone`을 통째로 해제하면 1-step `eval_mse`가 `8.8x` 악화(`0.00157 -> 0.013832`)되고 계획 성공률도 하락(`0.33334 -> 0.26666`)함을 입증하였다.
- **판정 (`Reviewer`: `VERIFIED_RESEARCH` / `Critic`: `FALSIFIED`) 및 Cycle 7 도출 원인**:
  - `eligible_success_rate` 5배 상승(`0.06666 -> 0.33334`)으로 `0.20` 하한을 통과하고 인과 요건을 완승했으나, 사전 등록 이중 목표(`mean_recall > 0.75` AND `mean_eligible_success_rate > 0.50`) 미달로 엄격히 `FALSIFIED` 판정.
  - **Independent Reviewer + Critic이 규명한 Cycle 7 4대 개선 목표**:
    1. 짧은 조합 국면 창에서 이전 국면 통계가 폐기되는 병목을 제거하는 **교차-국면 조합 관계 라이브러리(Cross-Regime Composable Relation Library + BH-FDR 게이팅)**
    2. Seed `3015276371989848402` 회귀(`0.5714 -> 0.1429`)를 방지하는 **정보이득(D-최적) 다중 홉 능동 탐색**
    3. `finalize_for_eval()`의 `slot_scale.fill_(0.0)` 초기화 제거, `RegimeGateParams.regime_prior` 순전파 연결, `_lut_lookup_torch` 대체 vs 직접 `v09_sparse_backbone.net` 비교 및 저학습률 L2-고정 어댑터 검증
    4. `eval_seed = seed + 100003` 교차-월드 롤아웃 MSE 혼란을 제거한 **동일-월드 홀드아웃 궤적(`episode_seed_offset=500000`) 감사**

---

## 4. Cycle 7 (`ag-07dd5b43d1894ebe`, `H-V013-CROSS-REGIME-LIBRARY-AND-SAME-WORLD-ROLLOUT`) 실측 결과

- **Provenance**: `LIVE_ANTIGRAVITY_AI_SUBAGENT` (`v013_cross_regime_library_direct_v1`, Executor 총 실행 `223.2573s`, 타임아웃 수정·학습 조건 완화 **없음**)
- **개발 시드 (`5`개, 완전 분리)**: `[7292163868629388953, 9214384728957201726, 3201769424732240686, 5297918460448023304, 8747793560828157953]` (주의: Seed `8747793560828157953`은 `eligible_plans = 0`으로 확인되어 분모 왜곡 보고됨)
- **Gradient Ownership 계약 및 실측 감사 (`contract_satisfied: true` 전 6개 arm 통과)**:
  - `v09_sparse_backbone` 전 arm 완전 동결 (`max_abs_delta = 0.0`, `111f34ba436694f3...`)
  - `backbone_adapter`는 `v013_low_lr_backbone_adapter`에서만 갱신(`updated: true`, `max_abs_delta = 0.0173205286`), 나머지 5개 arm 동결(`0.0`)
  - 런타임 불변식 전수 통과: `forward_usage_perturbation_all_passed = true`, `regime_prior_alters_forward_all_passed = true`, `slot_scale_nonzero_after_finalize_all_passed = true`

| Arm | `mean_recall` | `mean_A_recall` | `mean_chain_recall` | `mean_precision` | `false_slot_rate` | `eligible_success_rate` | `mean_eligible_error` | `mean_eval_mse` | `k_step_rollout_mse` (`k=1 / k=5`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `cycle5_v011_baseline` | **`0.45714`** | `0.20` | **`0.40`** | `0.75002` | `0.0` | **`0.20`** | **`0.619941`** | `0.006400` | `0.005363` / `0.008940` |
| `v013_cross_regime_full_direct` (주 후보) | `0.40002` | **`0.40`** | `0.30` | `0.90286` | `0.0` | `0.10` | `0.718699` | `0.017127` | `0.019559` / `0.041498` |
| `v013_cross_regime_library_only` | `0.25716` | `0.0` | `0.133333` | `0.75334` | `0.09362` | `0.0` | `0.995353` | `0.015937` | `0.018930` / `0.034301` |
| `v013_low_lr_backbone_adapter` | `0.40002` | **`0.40`** | `0.30` | `0.90286` | `0.0` | `0.10` | `0.718699` | `0.017160` | `0.019647` / `0.041805` |
| **`v013_lut_backbone_ablation`** | **`0.45716`** | **`0.40`** | `0.366667` | **`0.93808`** | `0.00896` | `0.10` | `0.716508` | **`0.003188`** | **`0.004442` / `0.008592`** |
| `all_pairs` (부정 대조군) | `0.28572` | `0.20` | `0.20` | `0.10` | `0.64684` (`4047` FP) | `0.0` | `0.934281` | `0.016219` | `0.020548` / `0.038698` |
| `no_plan_use` (보정 비활성 대조군) | `0.40002` | `0.40` | `0.30` | `0.90286` | `0.0` | `0.0` | `1.292726` | `0.017127` | `0.090541` / `0.387812` |

- **판정 (`Reviewer`: `VERIFIED_RESEARCH` [P6 완전 일치] / `Critic`: `FALSIFIED`)**:
  - **반증 사유**: 주 후보 `v013_cross_regime_full_direct`가 사전 등록 기준(`mean_recall > 0.75`, `mean_A_recall >= 0.80`, `mean_eligible_success_rate > 0.60`)에 크게 미달했고, `cycle5_v011_baseline` 대비 동일-월드 `k`-step 롤아웃 MSE가 `3.65x~4.64x` 악화(`0.019559..0.041498` vs `0.005363..0.008940`)되었으며, 베이스라인이 100% 해결한 Seed `3201769424732240686`(`recall=1.0`, `2/2`, `err=0.034026`)에서 모든 `v013` 변형이 후퇴하였다.
  - **코드/실험 교란 요인 및 과학적 규명 (Cycle 8 피벗 근거)**:
    1. **잔차 스케일 교란**: `v013_lut_backbone_ablation`이 `_lut_lookup_torch` 전환과 동시에 `NeuralResidualTransitionHead(direct_mode=False)`를 통해 잔차 출력 스케일을 `2.5 -> 0.14`(`17.9x` 축소)로 낮추면서 `eval_mse`가 `5.37x` 개선(`0.017127 -> 0.003188`)되었다. 직접 통과 대 잔차 스케일 분리 진단(`2x2`)이 필요하다.
    2. **통계적 MSE vs 인과적 계획 3중 분리**: `v013_lut_backbone_ablation`이 최저 `eval_mse`(`0.003188`)와 `k`-step 롤아웃 MSE(`0.004442..0.008592`)를 달성하고도 `eligible_success_rate = 0.10`에 머물러, 단순 롤아웃 MSE 저하만으로는 상류 root(`A`)·허브(`B`)의 이산 임계 메커니즘 발견 및 조합 계획 성공이 보장되지 않음을 실증하였다.
    3. **과잉 필터링 및 캐시 잔차**: `CrossRegimeRelationLibrary`의 `active_ep_frac >= 0.40` 컷오프·다중 임계치·기록 시점 `cand_lut` 캐싱과 `no_plan_use`의 전체 `apply_corrections=False` 비활성화가 개선 대상으로 도출되었다.

---

## 5. Cycle 8 이후 연속 자율 연구 — 진행 중

*(Cycle 8: Critic 피벗 권고에 따른 `2x2` 백본·잔차 스케일 교란 분리 및 활성 임계치 횡단 탐색/신경-기호 잠재 슬롯 전이 모델 연구 실행 중)*

