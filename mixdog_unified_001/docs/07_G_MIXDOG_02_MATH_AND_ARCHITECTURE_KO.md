# G-MIXDOG-02 독립 수학 연구 및 아키텍처 설계서

- **연구 과제**: PROJECT PROTOMIND — NOUS-JEPA — MIXDOG UNIFIED FOUNDATIONAL RESEARCH 001
- **경로 ID**: `G-MIXDOG-02` (신규 독립 DEV 신경 연구, `G-MIXDOG-01` 종결 후속)
- **작성일 (KST)**: 2026-12-02
- **현재 실행 상태**: `PENDING_USER_APPROVAL` (실제 `optimizer.step()` 누적 **0 steps** 유지)
- **연구 기준 스냅샷**:
  - 비경사 기준 커밋: `2be813b94a852040c6a647cf82c345359f848477` (무변동 보존)
  - G-MIXDOG-01 최종 커밋: `46ecb36949a5f62911314a07e2b309c9c65bc210` (종결·위반 기록 보존)

---

## 1. G-MIXDOG-01 실패 메커니즘과 반례 정리 (Empirical Counterexamples)

`G-MIXDOG-01`의 Run 1–4 실측 결과와 독립 적대적 감사(`records/INDEPENDENT_NEURAL_AUDIT_G_MIXDOG_01.md`, **REJECT**)는 기존 신경 OPERA 프로토타입에서 다음 5가지 구조적 반례 및 실험 교란을 실증했다.

1. **출력 에너지 붕괴 및 실효 손실 스케일 교란 (P1-3)**:
   - `RandomOp` 대조군의 가중치 치환이 출력 RMS를 `Full` 대비 ~5% 수준으로 붕괴시키면서 `Full`과 `RandomOp`의 혁신 타깃 평균제곱에너지가 ~10배 차이 났다.
   - 따라서 `lambda_tilt`를 동일하게 두어도 `Full`과 `RandomOp`가 받는 실효 기울기 크기가 달랐고, 지식 내용의 인과적 기여와 손실 에너지 차이를 분리할 수 없었다.
2. **소표본 판독기 분산 병목과 차원·사전 교란 (Directive §4)**:
   - `n_few = 24` 표본에서 4차원 혁신 헤드 단독 `y2_novel` MSE는 `Full 0.203 vs Rand 0.279 vs Pass 0.287`이었으나, 14차원 전체 헤드 단독은 `Full 0.325`로 최악이었다 (`p/n = 15/24`).
   - 점근적 BIC 및 LOO-PRESS 이산 선택은 소표본 분산이 커져 지식 내용 효과, 차원 축소(4D vs 14D), 정규화 사전 효과를 뒤섞었다.
3. **배경 과정잡음 증폭 및 좌표 사영 소거 반례 (Run 2→3→4)**:
   - 표본 공분산 역제곱근 백색화를 조건수 상한 없이 적용할 때 배경 과정잡음이 증폭되었다.
   - 또한 행동 차이 좌표 `base(h, a) - base(h, a_mean)`가 `a = a_mean` 근방에서 제어 상태 `s1`을 소거하는 구조적 결함이 확인되었고, 평균 R² 집계는 개별 원천(`s3_new_law`)의 억압(CI 하한 −0.035/−0.043)을 은폐했다.
4. **평가 경계 비대칭 및 핸디캡 기준선 (P2-5, P2-6)**:
   - G-01에서는 JEPA에만 `context_ids`가 전달되어 `(O_t, A_t)` 대칭 경계가 깨졌고, `MatchedFreshGRU`의 `code_proj`는 미래 예측 경로와 분리되어 무작위 초기화 투영으로 남아 있었다.
5. **완료 기록 기반 스텝 집계 취약성 (P1-1, Directive §6)**:
   - 사후 `ROOT_END` 기록 합산만으로는 `optimizer.step()` 직후 프로세스 강제 종료나 다중 프로세스 동시 실행 시 초과 실행을 구조적으로 차단하지 못한다.

---

## 2. 수학적 정식화 (Definitions, Assumptions, Propositions, Proofs & Open Problems)

### 2.1 출처(Provenance) 명시

| 구성 요소 | 출처 분류 | 설명 |
|---|---|---|
| `NonlinearWorldG2`, `y2_novel`, `y_bg_control`, `evaluate_linear_source_probes_g2` | `EVALUATOR_ONLY` | 평가 전용 비선형 4원천·6시대 세계 및 잠재원천 선형 프로브. `core/`에서 import 금지(P0). |
| `EnergyMatchedOperatorBank`, `ExactMarginalLikelihoodSlabReadout`, `NeuralOperaG2`, `GradientAuthorityLedger` | `HUMAN_SPECIFIED_PRIOR` / `EXTERNAL_RESEARCH_AGENT` | Mixdog 연구팀이 설계한 비경사·신경 학습 원시 연산 및 실행 권한 원장. |
| 학습된 인코더 표현 `h`, 이중+혁신 좌표 `(z_act, z_pass, z_innov)`, `Exact-ML` 사후 가중치 `(tau_slab^2, tau_innov^2)` | `CORE_GENERATED` | 관측 스트림 `(O_t, A_t)`와 소표본 `n_few` 관측으로부터 코어가 자율 학습한 파라미터·표현. |

> **적용 범위 한계 명시**: `G-MIXDOG-02`는 고정된 4원천 비선형 DEV 세계(`NonlinearWorldG2`)에서의 **인과적 요인 분해(지식 내용 vs 차원 vs 사전 vs 에너지)**를 검증하는 개발 실험이다. 본 실험은 개방형 세계의 무한 신규 구조 생성이나 공식 확증(protected confirmation)을 입증하지 않으며, 달성 수준은 **신규 파라미터 학습 및 무라벨 연산자 은행 기반 표현·사전 적응**으로 엄격히 제한해 보고한다.

---

### 2.2 정의 (Definitions)

- **Definition 1 (Observable-Only Boundary)**:
  학습 시점의 모든 비교군은 평가기 잠재 상태 $s_t$, 숨겨진 체제 라벨 `context_ids`, 미래 타깃 `y2_novel`/`y_bg_control`에 일절 접근하지 않고 순수 관측-행동 스트림만 입력받는다. 구체적으로 3개 JEPA 암(`OPERA-G2-Full`, `OPERA-G2-RandomOp-Matched`, `Passive-JEPA-G2`)은 동일한 단일 스텝 $(O_t, A_t, O_{t+1:t+H})$를 입력받으며, 순차 기준선 `MatchedStrongGRU`는 더 유리한 4-스텝 관측 창 $(O_{t-3:t}, A_{t-3:t}, O_{t+1:t+H})$를 입력받아 기준선에 핸디캡이 없도록 설계한다.
- **Definition 2 (Prior-Era-Only Shrinkage-Whitened Unit-Energy Innovation)**:
  이전 시대(Era 1–4) 홀드아웃 검증 집합 $\mathcal{D}_{\text{prior-val}}$에서만 연산자 은행 $\mathcal{O}$의 게이팅(`ThreeZonePredictiveGate`), BMA 가중치, 잔차 평균 $\mu_{\mathcal{O}}$, 축소 백색화 행렬 $W_{\mathcal{O}}$를 보정한다.
  잔차 공분산 $\Sigma = U \operatorname{diag}(\lambda_1,\dots,\lambda_d) U^\top$에 대해 조건수 상한 $\kappa_{\max} = 10$을 보장하는 최소 등방 축소량 $\delta \ge 0$을
  $$\delta = \max\!\left(0,\; \frac{\lambda_{\max} - \kappa_{\max}\lambda_{\min}}{\kappa_{\max} - 1},\; 10^{-4}\frac{\operatorname{tr}(\Sigma)}{d}\right)$$
  로 정의하고 $W_{\mathcal{O}} = U (\Lambda + \delta I)^{-1/2} U^\top$를 둔다.
  임의의 학습 관측 스트림 $\mathcal{D}_{\text{tr}}$에서 단위 에너지 혁신 타깃은 stop-gradient 하에서 다음과 같이 정의한다:
  $$\tilde{r}_{\mathcal{O}}(x) = \frac{\big(\phi(O_{t+1:t+H}) - \operatorname{sg}(\mathcal{O}(O_t, A_t)) - \mu_{\mathcal{O}}\big) W_{\mathcal{O}}}{\sqrt{\frac{1}{|\mathcal{D}_{\text{tr}}| d}\sum_{x' \in \mathcal{D}_{\text{tr}}} \left\|\big(\phi(O'_{t+1:t+H}) - \operatorname{sg}(\mathcal{O}(O'_t, A'_t)) - \mu_{\mathcal{O}}\big) W_{\mathcal{O}}\right\|_2^2}}.$$
  `Passive-JEPA-G2`는 $\mathcal{O} \equiv 0$인 동일 연산을 동일한 $\mathcal{D}_{\text{prior-val}}$ 타깃에 적용하여 $\tilde{r}_{\text{pass}}$를 생성한다.
- **Definition 3 (Ensemble Output-RMS Matched Orthogonal Random Operator Clone)**:
  `Full` 은행의 각 연산자 $W_k \in \mathbb{R}^{p \times d}$에 대해 독립 직교 행렬 $Q_f \in O(p-1)$, $Q_o \in O(d)$를 적용해 특이값 스펙트럼을 보존하면서 의미적 입출력 대응을 파괴한 뒤, 개별 RMS 1차 정합 후 강제 대조(`enforce_gate=False`) 앙상블 출력 RMS가 $\mathcal{D}_{\text{prior-val}}$에서 `Full` 앙상블과 상대오차 $10^{-6}$ 이내로 일치하도록 최종 스칼라 재조정한다. (주의: 무작위 결정적 함수 $R(O_t, A_t)$ 차감은 총 에너지를 1로 정합하되 학습 불가능한 방해자(distractor) 신호를 주입할 수 있으므로, 지식 내용의 인과적 기여는 `RandomOp-Matched` 단독이 아니라 **방해자가 0인 `Passive-JEPA-G2`까지 동시에 이기는 삼각 검증**으로만 판정한다.)
- **Definition 4 (Exact Finite-Sample Bayesian Type-II ML Readouts: Slab+Innov & Symmetric Isotropic)**:
  고정된 14차원 이중+혁신 코드 $z = [z_{\text{base}} \in \mathbb{R}^{10};\; z_{\text{innov}} \in \mathbb{R}^{4}]$에 대해 선형 가중치 사전분포를 블록 등방 가우시안
  $$w_{\text{base}} \sim \mathcal{N}(0, \tau_{\text{slab}}^2 I_{10}), \qquad w_{\text{innov}} \sim \mathcal{N}(0, \tau_{\text{innov}}^2 I_{4}), \qquad y \mid z, w \sim \mathcal{N}(z^\top w + b,\; \sigma^2)$$
  로 두고, 중심화된 소표본 자료 $(Z_{\text{base}}, Z_{\text{innov}}, y_c)$ ($n = 24$)에서 14개 가중치를 해석적으로 적분 소거한 **정확 유한표본 로그 주변우도**를 최대화한다:
  $$\log p(y_c \mid Z, \tau_{\text{slab}}^2, \tau_{\text{innov}}^2, \sigma^2) = -\frac{n}{2}\log(2\pi) - \frac{1}{2}\log\det K - \frac{1}{2} y_c^\top K^{-1} y_c,$$
  $$K = \sigma^2 I_n + \tau_{\text{slab}}^2 Z_{\text{base}} Z_{\text{base}}^\top + \tau_{\text{innov}}^2 Z_{\text{innov}} Z_{\text{innov}}^\top.$$
  단일 블록 표현을 갖는 `MatchedStrongGRU`(`code_14d` 및 `hidden_44d`)와의 판독기 비대칭을 제거하기 위해, GRU 특징 역시 관측 학습 분할 통계로 동일하게 표준화한 뒤 동일한 $(\tau^2, \sigma^2)$ 격자에서 $\tau_{\text{slab}}^2 = \tau_{\text{innov}}^2 = \tau^2$인 **대칭 등방 정확 주변우도 판독기(`ExactMarginalLikelihoodSlabReadout.fit_isotropic`)**를 적용한다. 또한 JEPA 자체에도 등방 `Exact-ML`과 고정 Ridge(14D/4D)를 병행 보고하여 사전 구조 효과와 표현 품질 효과를 완전히 분리한다.

---

### 2.3 가정 (Assumptions)

- **Assumption A1**: `NonlinearWorldG2`의 이전 시대(Era 1–4)와 목표 시대(Era 5, Era 6)는 공유 배경 동역학 $(s_0, s_1, s_2)$를 유지하면서 미지의 신규 동역학 $s_3$가 시대 5·6에서 활성화된다.
- **Assumption A2**: 소표본 지도 타깃 `y2_novel` 및 `y_bg_control`은 표현 학습 종료 후 $n_{\text{few}} = 24$개만 공개되며, 이 라벨은 인코더 역전파에 절대 사용되지 않는다.
- **Assumption A3**: `GradientAuthorityLedger`가 사용하는 OS 파일시스템은 `O_CREAT | O_EXCL` 배타 생성과 `os.fsync()` 지속성을 지원한다.

---

### 2.4 정리 및 증명 (Propositions & Proofs)

- **Proposition 1 (Exact Condition-Number Bound & Cross-Arm Unit Innovation Energy)**:
  Definition 2의 축소 백색화 및 정규화를 적용하면, 모든 비교군(`Full`, `RandomOp-Matched`, `Passive`)에 대해 (i) $\kappa(W_{\mathcal{O}}^\top W_{\mathcal{O}}) \le \kappa_{\max} = 10$이 항상 성립하며, (ii) 학습 스트림 $\mathcal{D}_{\text{tr}}$에서 $\frac{1}{|\mathcal{D}_{\text{tr}}| d}\sum \|\tilde{r}\|_2^2 = 1$이 정확히 성립한다.
  - **Proof**: (i) $\lambda_{\max}/\lambda_{\min} \le \kappa_{\max}$이면 $\delta \ge 0$에 의해 $(\lambda_{\max}+\delta)/(\lambda_{\min}+\delta) \le \lambda_{\max}/\lambda_{\min} \le \kappa_{\max}$이다. $\lambda_{\max}/\lambda_{\min} > \kappa_{\max}$이면 $\delta \ge (\lambda_{\max} - \kappa_{\max}\lambda_{\min})/(\kappa_{\max}-1)$이므로 $(\lambda_{\max}+\delta)/(\lambda_{\min}+\delta) \le \kappa_{\max}$이다. (ii) 정규화 분모가 정확히 $L_2$ RMS이므로 단위 평균제곱에너지가 항등적으로 1이다. (단, 0-gradient 검증에서 `1.0000001 / 1.0 / 1.0`, 조건수 `10.0 / 10.0 / 10.0` 실측 확인.) $\blacksquare$
- **Proposition 2 (Exact Block-Orthogonal Invariance & Zero Asymptotic Overfit of Slab+Innov Marginal Likelihood)**:
  Definition 4의 주변우도 $\log p(y_c \mid Z, \tau_{\text{slab}}^2, \tau_{\text{innov}}^2, \sigma^2)$는 임의의 블록 직교 회전 $Q_b \in O(d_{\text{base}})$, $Q_i \in O(d_{\text{innov}})$에 대해 정확히 불변이며, 14개 선형 가중치를 적분 소거함으로써 유효 탐색 자유도를 3개 스칼라$(\tau_{\text{slab}}^2, \tau_{\text{innov}}^2, \sigma^2)$로 축소한다.
  - **Proof**: $(Z_{\text{base}} Q_b)(Z_{\text{base}} Q_b)^\top = Z_{\text{base}} Z_{\text{base}}^\top$이고 $(Z_{\text{innov}} Q_i)(Z_{\text{innov}} Q_i)^\top = Z_{\text{innov}} Z_{\text{innov}}^\top$이므로 커널 $K$가 불변이다. 가중치 $w$가 점추정되지 않고 가우시안 적분으로 주변화되므로, $p/n = 14/24$ 소표본에서 BIC의 $O(\log n)$ 점근 오차 없이 블록 차원 불일치(10D vs 4D)에 대한 정확한 베이지안 오컴 페널티 $\frac{1}{2}\log\det K$를 부여한다. $\blacksquare$
- **Proposition 3 (Conservative Monotonicity of Pre-Commit Lease Authority)**:
  `GradientAuthorityLedger`에서 모든 실행이 `RESERVE`(fsync + 단조 앵커 갱신) → `consume_step()`(스텝·모델당 상한·중간 CPU 상한 동시 검사) → 사전검증된 `COMMIT`/`ABORT` 순서를 따르고, 미종결 `OPEN` 리스를 100% 차감하며, 등록 상한 불일치·원장 절단/삭제(앵커 대조)·중복 ROOT 실행 시 fail-closed 중단할 때, 프로세스 강제 종료(`SIGKILL`) 및 다중 프로세스 동시 실행 하에서도 실제 실행된 누적 `optimizer.step()` 총합은 등록 상한 $S_{\max}$를, 커밋 CPU 사용량은 상한 $C_{\max}$를 초과할 수 없다. *(신뢰 경계 명시: 원장 JSONL과 별도 앵커 사이드카 `.anchor.json`을 호스트 외부에서 동시에 삭제하는 OS 수준 전체 초기화는 단일 호스트 프로세스 거버넌스 범위 밖이며, GitHub 및 Google Drive 이중 동기화로 운영 보완한다.)*
  - **Proof**: 배타적 락(`O_CREAT | O_EXCL`) 하에서 임의의 시점 $t$에 허가된 모든 리스 $L_1, \dots, L_m$에 대해 $\sum_{j \in \text{COMMIT}} a_j + \sum_{j \in \text{ABORT}} c_j + \sum_{j \in \text{OPEN}} r_j \le S_{\max}$가 불변량으로 유지된다. 각 리스 $j$는 $0 \le \text{executed}_j \le r_j$와 $\text{elapsed\_cpu}_j \le \min(r_{\text{cpu},j}, C_{\text{rem}})$를 `consume_step()`에서 매 스텝 검사하며, `COMMIT` 시 잔여 CPU 상한을 재검증하고, 비검증 `ABORT` 시 $\max(\text{actual\_cpu}, r_{\text{cpu}})$와 $r_j$를 보수 차감하며, 모든 종료 기록은 유효한 `OPEN` 상태 검증 후에만 기록되고 앵커 `(record_count, tip_sha256)`를 원자 갱신하므로 절단·누락·초과가 차단된다. $\blacksquare$

---

### 2.5 경험적 가설 및 요인 분해 (Empirical Hypotheses & Factored Attribution)

Directive §4에 따라 G-MIXDOG-02는 단일 MSE 비교 대신 다음 6개 요인을 명시적으로 분리한다.

| 분리 대상 요인 | 비교 조합 | 해석 기준 |
|---|---|---|
| 1. 기존 지식 내용 + 무방해자 삼각 검증 | `OPERA-G2-Full` vs `OPERA-G2-RandomOp-Matched` **AND** vs `Passive-JEPA-G2` (동일 14D, 동일 Exact-ML 사전, 동일 단위 에너지 1.000) | `RandomOp-Matched`(동일 에너지 오지식)와 `Passive`(방해자 0)를 **동시에** 유의하게 앞설 때만 지식 내용의 인과적 기여 인정 |
| 2. 표현 차원 축소 효과 | `Probe A (Fixed-Ridge 14D)` vs `Probe B (Fixed-Ridge 4D)` | 4D 혁신 공간 차원 축소만의 이득을 지식 내용과 분리 보고 |
| 3. 정규화·학습 사전 효과 | `Exact-ML Slab+Innov` vs `Exact-ML Isotropic 14D` vs `Fixed-Ridge 14D` | Slab+Innov 블록 사전과 등방 Type-II ML 사전의 이득을 분리 보고 |
| 4. 배경 정보 보존 및 안전성 | 개별 원천 R²(`s0, s1, s2, s3` 전부 개별 CI) + `y_bg_control` (`Exact-ML` vs `Ridge-14D`) | 신규 법칙 학습을 위해 기존 배경 원천이나 `y_bg_control`을 파괴하지 않음을 검증 |
| 5. 비핸디캡 순차 기준선 대비 능력 | `OPERA-G2-Full` (`Exact-ML Slab+Innov` 및 등방 `Exact-ML Isotropic 14D` 직접 비교 병행) vs `MatchedStrongGRU` (표준화된 `code_14d` 및 `hidden_44d` `Exact-ML Isotropic`, 파라미터 8,951 vs 8,970) | 동일 Type-II 주변우도 체계(JEPA 2블록 / GRU 등방, 및 14D·44D 등방 직접 비교 병행)·4-스텝 순차 입력 기준선 대비 우위 여부 판정 |
| 6. 표본수 정합 다중시대 전이 | 미지 Era 6에서 `bank_4era`(Era 1–4 × 480 = 1,920) vs `bank_1era_matched`(Era 1 4분할 × 480 = 1,920) | 단순 표본수 증가 효과를 배제하고 다중시대 다양성 자체의 전이 이득 분리 |

---

### 2.6 근사 알고리즘 및 열린 문제 (Approximation Algorithms & Open Problems)

- **근사 알고리즘**:
  - `ExactMarginalLikelihoodSlabReadout`의 초모수 $(\tau_{\text{slab}}^2, \tau_{\text{innov}}^2, \sigma^2)$는 연속 최적화 대신 사전 고정된 $6 \times 6 \times 5 = 180$개 이산 격자에서 전역 탐색한다(로컬 미니멈 제거, 재현성 100%).
  - `EnergyMatchedOperatorBank`는 64차원 RFF + 선형 특징의 2-fold 교차검증 Ridge로 근사한다.
- **열린 문제 (Open Problems)**:
  1. `ExactMarginalLikelihoodSlabReadout`의 격자 사전이 실제 신경 표현의 스케일 변동에 민감할 가능성(본실행에서 `ml_innov_prior_share`와 `Probe A/B`를 병행 보고하여 진단).
  2. `NonlinearWorldG2`는 고정된 4원천·6시대 구조이므로, 향후 Phase V에서는 시대마다 새로운 잠재 원천 차원과 공통 메타 구조 자체가 증식하는 개방형 세계로 확장해야 함.
  3. 0.3x/0.5x RMS 수준의 미세 섭동 오염(`poison_subtle_03/05`)은 최상 건전 동료 대비 MSE 열화가 25% 미만일 때 격리 대신 BMA 저가중치로 억제되므로, 더 미세한 은닉 오염의 통계적 검정력 한계는 별도 이론 과제로 남음.
