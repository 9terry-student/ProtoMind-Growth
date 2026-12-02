# Phase 1B 경사 경로 등록안: `G-MIXDOG-05` — DEH-CO-JEPA (사용자 승인 대기 — 미실행·잠금 상태)

- **연구 ID**: `P1ST-001` (`NOUS-JEPA-PHASE1-SINGLE-TOOL-001`)
- **경로 ID**: `G-MIXDOG-05` (기존 `G-MIXDOG-01/02/03` 영구 잠금, `G-MIXDOG-04` 잠금; **이전 경사 권한·예산 미승계**)
- **현재 상태**: **`PROPOSED_PENDING_USER_APPROVAL` — `lock_enforced = true`, `executed_gradient_steps = 0`**
- **구현 위치**:
  - 코어: `mixdog_phase1_single_tool/core/neural_co_jepa_g5.py` (`NeuralCOJEPAG5`, `ResidualSiLUEncoder`, `StepBudgetTracker`)
  - 경쟁군: `mixdog_phase1_single_tool/eval/baselines_neural_g5.py` (`NeuralSIGRegJEPA`, `NeuralIDMJEPA`, `NeuralDirectMLP`)
  - 잠금 러너: `mixdog_phase1_single_tool/experiments/run_g_mixdog_05.py` (`G5_PREREGISTERED_PLAN`, `torch.set_num_threads(1)`)
  - 계약·경사 테스트: `mixdog_phase1_single_tool/tests/test_p1st001_phase1b_neural_contracts.py` (전체 스위트 14/14 PASS)
- **수학·진단 근거 문서**: `docs/04` (선행 JEPA 문헌), `docs/05` (H8·H10 비경사 기전 진단), `docs/06` (DEH-CO-JEPA 정리 L1·N1–N3 및 반례 N-C1–N-C3)
- **등록 레지스트리**: `mixdog_phase1_single_tool/records/GRADIENT_REGISTRATION.json`

## 1. Phase 1A 실증 결과 및 Phase 1B 비경사 기전 진단 요약

1. **Phase 1A 비경사 24-루트 결과 (`cc4c8e0` 불변, `8/10 SUPPORTED`)**:
   - `H1–H7`, `H9` 충족; `H8`(SOW-3 `atanh s`, `slope_mae = 0.0937 > 0.08`)과 `H10`(고잡음 $\sigma=0.08$, 18/24 우세이나 소수 이상치로 `ci_hi = +0.1690 > 0`) 2건 `NOT_SUPPORTED`.
2. **비보고 시드 기전 진단 (`docs/05`, `0.034032 CPU-h`, 0 grad steps)**:
   - **H10 당초 가설 반증 (`1100151–1100166`, $N=16$)**: Schur 영공간 붕괴 가설은 반증됐다. Stage 1 단독(`B2`)은 16/16 전 루트에서 `|corr|=0.9886`, `slope_mae=0.0287`, Direct 대비 `-88.9% (CI 상한 -87.6%)`, 이상치 `0/16`을 유지했다. 실제 이상치(4/16, `scale_ratio=1.16–1.75`)는 **Stage 2 비제약 1D RBF 차트의 잡음 회피 볼록·지수 왜곡(`nonlin_r2_gap=0.42–0.59`)**이었다.
   - **H8 3요인 비가법적 분해 (`1100121–1100136`, $N=16$)**: 양(+) 평균 드리프트 구간 경계 평탄화(`shift_p=-0.140`, `shift_m=+0.142`)가 관측됐고, 주원인은 **10D 등방 RBF의 비도구 채널 거리 희석(`-47.3%`)**이며, $\frac{\sigma}{1-s^2}$ 잡음 증폭(`-23.6%`, 동시 제거 `-67.7%`)과 유한 랜드마크 꼬리 근사(`0.0258`)가 뒤를 잇는다.
3. **구 신경 손실 반례 및 신규 DEH-CO-JEPA 원리 (`docs/04`, `docs/06`)**:
   - 구 `neural_co_jepa_g5.py`의 상수 붕괴(M1: `L=0`)와 곱셈형 $\eta$-분모의 **$\eta$-누설 함정(M2: 정적 방해변수 $z=\nu_2$가 `L=0` 전역 최솟값이며 모든 $\epsilon>0$에서 도구 상태를 능동 삭제)**을 확증했다.
   - 선행 문헌의 분포 정합(LeJEPA/SIGReg)은 가우시안 방해변수(T1b)에서 붕괴하고, 역동역학(EP-IDM)은 행동 메아리(T1c)에서 붕괴한다.
   - 이에 곱셈형 분모와 배치 표준편차 나눗셈을 완전 제거한 **Dual-Excitation Hinge CO-JEPA(DEH-CO-JEPA)**(잔차 선형 스킵 + 2층 `SiLU` 인코더, 정확한 릿지 Danskin 포락선 $\tilde{E}_{\text{null}}$ 및 $E_{\text{no-state}}$ 이중 제곱 힌지, 아핀 불변 첨도 상한 힌지 $\kappa_{\max}=6.5, \varepsilon_{\text{var}}=10^{-6}$)를 정립하고 2차 독립 적대적 수학 감사 및 유한차분 경사 검증(`float64` `< 1e-4`, 첨도 활성·비활성 모두 통과)을 마쳤다.

## 2. 정직한 수학적 한계 및 사전 등록 검증 대상

`docs/06`의 적대적 감사에서 확인된 한계 4건을 숨기지 않고 `G-MIXDOG-05` DEV에서 직접 실증 검증한다:
- **반례 N-C3 ($\sigma=0.08$ 1차 메아리 정렬 편향)**: 고잡음에서 $z = u + \beta e_t$가 순수 $u$보다 DEH 목적함수를 소폭 낮출 수 있음(`0.1872 -> 0.1760`) — `SOW1_sig008_H10`에서 메아리 누설과 롤아웃 오차를 동시 계측.
- **반례 N-C2 (유한 표본 암기 경계)**: `N_ep=180` 유한 표본에서 `D_train` 암기 가능성 — `D_select`/`D_cert` 분리 선택·인증으로 차단 여부를 검증.
- **열린 문제 N-O1 (비볼록 최적화 국소 최소)**: 정적 방해변수 근방 국소 최소($\nu_2 + \epsilon u$, C7)나 메아리 지배 표현($e_t + \epsilon u$)에 안착하더라도 스케일·이동 불변 관찰 가능 인증 게이트(`frac_action_var = E_null / Var(z_1) >= 0.08`, `frac_state_var = E_no_state / Var(z_1) >= 0.25`, `r_null <= 0.30`, `r_no_state <= 0.30`, `r_comp3_null = E_comp3 / E_null_3 <= 0.25`, `r2_1step >= 0.70`, `r2_comp3 >= 0.50`, `kurt_z <= 8.0`)가 24/24 SOW-1 루트에서 중심화 C7($\epsilon \le 1.0$) 및 메아리 지배($\epsilon \le 0.5$) 표현을 0/24 전수 차단하면서 고잡음 $\sigma=0.08$ 정상 리드아웃은 24/24 승인함을 회귀 테스트로 검증했으며, 실제 학습 도달률을 DEV에서 계측한다.
- **정리 N2 첨도 상한 발동 확률**: 참값 $u$의 표본 첨도가 $\kappa_{\max}=6.5$를 초과할 확률이 루트당 `0.66%–1.64%`(24루트 `14.6%–32.7%`) 존재하므로 `NEURAL_DEH_NO_KURT` 절제군과 직접 대조한다.

## 3. 경사 소유권·정보 경계·안전 계약

- **경사 소유권 (`opt_cojepa`)**: 신경 인코더 `ResidualSiLUEncoder`와 `Aff+(1)` 연산자 파라미터(`raw_slopes`, `intercepts`)만 단일 `AdamW` 옵티마이저가 소유·갱신한다.
- **정보 경계**: 관측 벡터 $x_t$와 비구문 행동 인덱스 $a_t$만 입력하며, 평가자 참값 $(s_t, u_t, \nu_t, \gamma_a, \delta_a)$, 보호 시드, 미래 평가 지표를 일절 노출하지 않는다. `core/`는 `eval/`과 레거시 모듈을 import하지 않는다.
- **잠금·예산·구상태 가드**:
  - `core.neural_co_jepa_g5.GRADIENT_LOCK_G_MIXDOG_05 = True`를 모든 arm과 러너가 동적 참조하며, 승인 전 `--execute` 및 `fit_episodes`/`train_step` 호출 시 즉시 `PermissionError`를 발생시킨다(`executed_gradient_steps = 0`).
  - `StepBudgetTracker`가 `G5_PREREGISTERED_PLAN`의 `total_steps_cap = 320,000`을 코드 수준에서 강제하고, `torch.set_num_threads(1)`로 OpenMP 스레드 CPU-h 부풀림을 방지한다.
  - 5개 arm 모두 적합 실패·비유한 손실 시 `UNAVAILABLE`을 반환하고 파라미터를 결정론적으로 초기화하며, 미적합 상태의 추론·연산자 추출·롤아웃 호출을 `RuntimeError`로 차단한다.

## 4. 제안 비교군·세계 행렬·예산 상한 (코드 `G5_PREREGISTERED_PLAN` 1:1 일치)

| 항목 | 제안 값 | 비고 |
|---|---|---|
| DEV 시드 블록 | `1102001–1102024` ($N=24$ 독립 루트) | Phase 1A(`1101001–1101424`) 및 보호 시드와 완전 분리 |
| 비보고 스모크 시드 | `1102025` (1회) | 승인 후 DEV 직전 경로·경사 전파 검증용 |
| 학습기 내부 RNG 시드 | 단일 고정 상수 `1100501` | 세계 시드·루트 순번과 0 bit 상호정보량 |
| 데이터 규격·분할 | 세계당 `N_ep=180`, `horizon=5`, 60/20/20 (`108/36/36`) | 전 arm 동일 분할·동일 스텝 예산 |
| 비교군 (5개 arm) | `NEURAL_DEH_CO_JEPA` (1,464p), `NEURAL_DEH_NO_KURT` (1,464p, `lam_kurt=0`, `cert_max_kurt=inf`), `NEURAL_SIGREG_JEPA` (1,464p), `NEURAL_IDM_JEPA` (1,956p, IDM 헤드 포함), `NEURAL_DIRECT_MLP` (1,930p, 관측공간 1·2-step 잔차 MLP) | 동일 `ResidualSiLUEncoder` 백본(DEH·SIGReg·IDM) 및 동일 스텝 예산(`2 starts × 350 steps = 700 steps/run`) |
| 세계 행렬 (18 runs/root) | `SOW1_sig001`(5), `SOW1_sig008_H10`(5), `SOW3_atanh_H8`(5), `SOW4_negative_H9`(3: DEH, SIGReg, IDM) | 총 `18 × 24 = 432` DEV runs + `18` smoke runs |
| 총 스텝 예산 | DEV `302,400` + smoke `12,600` = **`315,000` steps** (하드 상한 **`320,000` steps**, 여유 `5,000`) | `StepBudgetTracker` 강제 |
| CPU-h 예산 상한 | `torch.set_num_threads(1)` 기준 예상 **`0.22 CPU-h`** (하드 상한 **`0.85 CPU-h`**) | 로컬 CPU 전용, GPU `0`, 유료 API `0` |
| 보호 시드·공식 확정 전환 | **금지 (`false`)** | DEV 탐색 검증 전용 |

### 기권(`ABSTAIN`/`UNAVAILABLE`) 공정 평가 규약
경쟁군(`SIGReg`, `IDM`, `DirectMLP`)은 자체 인증 기권 게이트가 없으므로:
1. 양성 세계(`SOW-1`, `SOW-3`)에서 `DEH`가 `ABSTAIN`/`UNAVAILABLE`을 반환하면 커버리지 실패로 계상하고, 롤아웃·전이 지표는 Phase 1A와 동일하게 훈련 사전 상수(`decode(0.0)`) 폴백 또는 `n_valid == n_total` 엄격 집계로 숨김 없이 보고한다.
2. 부정 대조(`SOW-4`)에서는 `DEH` 자체 기권률과 함께, `SIGReg`/`IDM`의 학습된 잠재 표현에도 동일한 사후 관찰 가능 인증 함수(`evaluate_observable_metrics`)를 적용해 동일 기준 오승인률을 공정 대조한다.

## 5. 사전등록 예정 Phase 1B 가설 (`P1ST-G5-H1..H5`, 승인 시 동결)

1. **`P1ST-G5-H1` (SOW-1 $\sigma=0.01$ 복원 및 경쟁군 우위)**: `NEURAL_DEH_CO_JEPA`가 `SIGReg`(T1b 방해변수), `IDM`(T1c 메아리), `DirectMLP`(장기 5-step 롤아웃) 대비 유의하게 우세하고 24루트 승인·복원 기준을 충족하는가.
2. **`P1ST-G5-H2` (H8 재검증 — SOW-3 `atanh s`)**: 신경 인코더가 Phase 1A 고정 10D RBF의 방해변수 희석과 경계 평탄화(`slope_mae = 0.0937`)를 극복해 `slope_mae <= 0.08`을 달성하는가.
3. **`P1ST-G5-H3` (H10 재검증 — $\sigma=0.08$ 안정성 및 N-C3 실측)**: Stage 2 비제약 차트 없이 엔드투엔드 DEH-CO-JEPA가 $\sigma=0.08$ 이상치 붕괴를 해소하고 Direct 대비 5-step 롤아웃 우위(`ci_hi < 0`)를 달성하는가, 그리고 반례 N-C3 메아리 편향의 실제 크기는 얼마인가.
4. **`P1ST-G5-H4` (SOW-4 부정 대조 자기 반증)**: DEH 관찰 가능 인증 게이트가 SOW-4에서 높은 기권률(`ABSTAIN`)을 유지하면서 양성 세계 커버리지를 훼손하지 않는가.
5. **`P1ST-G5-H5` (첨도 상한 힌지 절제)**: `NEURAL_DEH_CO_JEPA` 대 `NEURAL_DEH_NO_KURT` 비교를 통해 스파이크·지수 왜곡 방지 이득과 정리 N2 발동 비용의 실증 균형을 확인한다.

## 6. 승인 시 수행 절차

사용자(테리)가 `G-MIXDOG-05`를 승인하는 경우에도 즉시 본 실행에 들어가지 않고 아래 순서를 준수한다:
1. `P1ST-G5-H1..H5` 및 DEV 실행 러너 완성 후 사전등록 동결 커밋·푸시·`git ls-remote` 일치 확인.
2. 비보고 시드 `1102025` 1회 스모크(`12,600` steps)로 실제 경사 전파·파라미터 갱신·단일 스레드 CPU-h 실측 검증(원장 기록).
3. `1102001–1102024` DEV 1회 실행(`302,400` steps) 및 사후 독립 적대적 감사.

