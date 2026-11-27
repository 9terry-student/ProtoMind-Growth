# PM-ASTRA-NEXT 최종 평가 계약 보완서 (Rev 2.1 Addendum)

- **문서 ID**: `PM_ASTRA_NEXT_EVAL_CONTRACT_ADDENDUM_REV2_1_KO.md`
- **선행 동결본 (무변경 보존)**:
  - `PM_ASTRA_NEXT_ARCHITECTURE_SPEC_REV2.md` (`5e6d5bf4`)
  - `PM_ASTRA_NEXT_EXPERIMENT_CONTRACT_REV2.md` (`5e6d5bf4`)
- **응답 대상 감사**: `PM_ASTRA_NEXT_REV2_INDEPENDENT_AUDIT_20261127_KO.md` (`01df0c02`) 및 Drive `PM_ASTRA_NEXT_REV2_INDEPENDENT_AUDIT.zip` (SHA-256 `3e459b8359c4004f3907d62751f858b912cdaacb4a578a830d35716aa994cf78`)
- **최소 신규 검증 번들**: `PROTOMIND_ASTRA_NEXT_REV2_1_CPU_VALIDATION.zip` (`exp10_rev21_eval_contract_validation.py`, SHA-256 `826342a4f6798c9562fcedeee92e94074e730d4b1afe8502774fd355f904e183`)
- **연구 책임자**: `EXTERNAL_RESEARCH_AGENT (Codex Neon)`
- **판정 및 상태**: `EVAL_CONTRACT_FROZEN_REV2_1` · `MECHANISM_PASS_REV2_1` · `DEV NOT_EXECUTED` · `CONFIRMATION NOT_EXECUTED` · `PM-ASTRA B-008 HOLD`
- **불변 헌장**: Future Knowledge Construction (FKC) · ProtoMind Constitution P01–P18

> **범위 제한 및 효력**: 본 문서는 Rev 2의 N1(`DCOPLCoreNIG_Rev2`)·N2(`SRPGMCore_Rev2`) 핵심 원리와 기존 9개 감사 해소 항목을 변경하지 않는다. ChatGPT의 Rev 2 독립 감사(`01df0c02`)가 제기한 **R2-A~R2-E 평가 계약·구현 게이트 경계 5개 항목**만을 수학적으로 확정하며, 해당 조항에 한해 `PM_ASTRA_NEXT_EXPERIMENT_CONTRACT_REV2.md`를 보완(supersede)한다.

---

## 0. 감사 항목 R2-A~R2-E 요약 및 독립 검증 판정

| 감사 ID | ChatGPT 지적 핵심 | 독립 재검증 결과 (`exp10`) | Rev 2.1 최종 확정 조치 |
|---|---|---|---|
| **R2-A** | W2의 동일 난수 포크 $D(u_{\text{flip}})$ 기준 시 미래 코인 분산만으로 Zero-Contrast의 `71–87%`가 비가역 하한 $\implies$ C1 `<= 50%` 원천 불가 | **타당 확인**: 4-스텝 부분관측 이력에서 비가역 하한이 **Gen1 `93.7%`, Gen2 `80.0%`, Gen3 `78.0%`** | C1 주 평가 대상을 관측 이력 조건부 기대 행동효과 $\Delta_{\text{obs}}^*(h_{1:4};a,a')$로 확정(RB-PF 정확 추정, Bayes 하한 `0`). 실현 포크 MSE 및 비가역 하한은 2차 진단으로 병기. |
| **R2-B** | Rev 2 W1/W2 Gen 2의 단일 스칼라 $b$ 구조에서는 동일 조부모 공유 형제가 게이지 동치(`query_nll_diff=0`) | **타당 확인**: 단순 스케일·부호 형제는 실제로 동치(`0.0745` vs `0.0765`) | W1/W2 Gen 2를 2성분 비비례 법칙 $(b_1,b_2)$로 확정. $\theta_2+\pi/2$ 회전 비게이지 형제를 **실제 경험 $T_{\text{sup}}=24$로 자연 학습**해 C5 주 대조군으로 사용(오라클 대체 금지). 스케일 형제는 진단 대조로 분리. |
| **R2-C** | W3 훈련 전이 수·마일스톤·평가 시점(`t=8`)·`exp07` 해석·`W3_IND_ROT` Haar 샘플링 명세 모호 | **타당 확인**: 명시 동결 필요 | W3 `120 windows × batch 4 × 2 gens × (24+24) = 46,080`, 마일스톤 `0/30/60/120`, `t=8` 평가 스냅샷, Mezzadri Haar $SO(6)$ 확정. `exp07` `88×`는 해석적 구성 증인임을 명시. |
| **R2-D** | `W_IND`의 조건부 갭 $|\omega_2-\omega_1|\ge 2.5$가 독립성 파괴; N2 영 노름 문턱($10^{-12}$) 근방 사영 불변성 경계 미명시 | **타당 확인**: 조건부 절단은 실제 의존성 유발 | `W_IND`를 무조건 분리 구간 $\omega_1\sim U[2.0,3.5]\perp\omega_2\sim U[6.0,7.5]$로 동결. N2 사영 불변성 정의역을 활성 노름 $\|P\|_2 > 10^{-12}$로 명시. |
| **R2-E** | `exp08` 소형/축약 게이트 vs 실제 DEV 규모(1,783 params, 64 프로브, 전 신경망 N2) 간 갭 및 예측 근사 명시 필요 | **타당 확인**: 전체 규모 FP64 검증 완료 (`exp10D`) | 전체 규모 N1(1,783 params, `8×8=64` 프로브, G4 NLL+효과, G6 5텐서, G7 랭크+PyTorch 충실도) + 전 신경망 N2(GRU+NLL, G8)를 필수 구현 게이트로 승격. 모멘트 정합/대각 팽창이 예측 근사임을 명시. |

---

## 1. R2-A 확정: W2 비가역 예측 오차 분해 및 C1 주 평가 대상

### 1.1 정확한 확률 분해 (Pythagorean Risk Decomposition)
W2 동역학($p_{\text{flip}}(q,a)=\sigma(1.8a+0.6q)$, $q'=\tanh(0.55q+0.45 z' f_g(a)+0.15 z)+\epsilon$, $o'=q'+\xi$, $\sigma=0.015$)은 그대로 유지한다. 4-스텝 관측 이력 $h_{1:4}=(o_0, a_0, o_1, \dots, a_3, o_4)$ 이후 임의의 행동 쌍 $(a, a')$에 대해 세 가지 양을 엄밀히 구분한다:

1. **실현 동일-코인 포크 효과 (Realized Common-Coin Fork)**:
   $$D_{\text{fork}}(q_4, z_4, u_{\text{flip}}; a, a') = \tanh\!\big(0.55 q_4 + 0.45 z'(u_{\text{flip}},a) f_g(a) + 0.15 z_4\big) - \tanh\!\big(0.55 q_4 + 0.45 z'(u_{\text{flip}},a') f_g(a') + 0.15 z_4\big)$$
2. **숨은 상태 조건부 기대 효과 (Latent Expected Effect, 미래 코인 $u_{\text{flip}}$ 해석 적분)**:
   $$\Delta_{\text{lat}}^*(q_4, z_4; a, a') = \mathbb{E}_{u_{\text{flip}}}\!\big[D_{\text{fork}} \mid q_4, z_4, a, a'\big] = \sum_{z'\in\{\pm 1\}} P(z'\mid q_4, z_4, a)\,m(q_4, z_4, z', a) - \sum_{z'\in\{\pm 1\}} P(z'\mid q_4, z_4, a')\,m(q_4, z_4, z', a')$$
   단, $m(q, z, z', a) = \tanh(0.55 q + 0.45 z' f_g(a) + 0.15 z)$.
3. **관측 이력 조건부 기대 행동 효과 (Observable-History Bayes Target — C1 주 타깃)**:
   $$\Delta_{\text{obs}}^*(h_{1:4}; a, a') = \mathbb{E}\!\big[o' \mid h_{1:4}, \mathrm{do}(a)\big] - \mathbb{E}\!\big[o' \mid h_{1:4}, \mathrm{do}(a')\big] = \mathbb{E}_{q_4, z_4 \mid h_{1:4}}\!\big[\Delta_{\text{lat}}^*(q_4, z_4; a, a')\big]$$

관측 이력 $h_{1:4}$에만 접근할 수 있는 임의의 비특권 예측기 $\hat{\Delta}(h_{1:4}; a, a')$에 대해 제곱오차는 정확히 직교 분해된다:
$$\mathbb{E}\!\big[(D_{\text{fork}} - \hat{\Delta})^2\big] = \underbrace{\mathbb{E}\!\big[(\Delta_{\text{obs}}^* - \hat{\Delta})^2\big]}_{\text{식별 가능한 C1 주 오차 (하한 } 0\text{)}} + \underbrace{\mathbb{E}\!\big[(\Delta_{\text{obs}}^* - \Delta_{\text{lat}}^*)^2\big]}_{\text{부분관측 비가역 하한 } B_{\text{PO}}} + \underbrace{\mathbb{E}\!\big[\mathrm{Var}(D_{\text{fork}} \mid q_4, z_4)\big]}_{\text{미래 코인 비가역 하한 } B_{\text{aleat}}}$$

### 1.2 `exp10A` 실측 결과 (W2 세대별 96개 무작위 이력 × 2048-입자 RB-PF)

| W2 세대 | 실현 포크 Zero MSE | **주 타깃 $\mathbb{E}[(\Delta_{\text{obs}}^*)^2]$** | 관측 SNR ($\div 2\sigma^2$) | $B_{\text{PO}}$ | $B_{\text{aleat}}$ | 비가역 하한 비율 $(B_{\text{PO}}+B_{\text{aleat}})/\text{ForkZero}$ | RB-PF 2-시드 RMS 오차 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Gen 1** | `0.10863` | **`0.00713`** | `15.85` | `0.00031` | `0.10143` | **`93.66%`** | `8.63e-5` |
| **Gen 2** | `0.14090` | **`0.02793`** | `62.07` | `0.00267` | `0.11001` | **`79.98%`** | `8.67e-5` |
| **Gen 3** | `0.23166` | **`0.04885`** | `108.55` | `0.00093` | `0.17986` | **`78.04%`** | `2.42e-4` |

### 1.3 C1 W2 최종 평가 계약 (단일 동결)
- **주 평가 대상 (Primary C1 Target)**: 모든 W2 C1/C3/C4/C5 행동 효과 MSE 및 AUC는 **`EVALUATOR_ONLY` 조건부 기대 행동효과 $\Delta_{\text{obs}}^*(h_{1:4}; a, a')$**를 정답으로 채점한다.
  - **C1 통과 기준 유지(완화 없음)**: `MSE(Δ_hat, Δ_obs*) <= 0.50 * E[(Δ_obs*)^2]` (즉, 관측 가능한 진정 인과 행동 효과 분산의 **50% 이상 설명**, $R_{\text{obs}}^2 \ge 0.50$), 그리고 동일 경험 `B006_Delta_NLL` 엄격 상회.
- **표준 평가자 추정기 (`EVALUATOR_ONLY` RB-PF 규격)**:
  - 연속 상태 $q_t$만 $N_p = 2,048$ 입자로 추적하고 이산 모드 $z_t \in \{-1, +1\}$는 입자별 4-분기 $(z_{t-1}, z_t)$로 **해석적 주변화**(Rao-Blackwellized Particle Filter)하며, 각 스텝에서 관측 우도 $\mathcal{N}(o_{t+1}; m_{z,z'}, 2\sigma^2)$와 최적 조건부 제안 $q_{t+1} \sim \mathcal{N}(\frac{1}{2}(m+o_{t+1}), \frac{1}{2}\sigma^2)$, ESS $< N_p/2$ 계통 리샘플링을 사용한다.
  - 최종 기대값 $\Delta_{\text{obs}}^*$는 $u_{\text{flip}}$을 해석 적분한 $\Delta_{\text{lat}}^*(q_4^{(i)}, z)$를 사후가중치 $w_4^{(i)}$와 $P(z_4=+1\mid q_{0:4}^{(i)}, h_{1:4})$로 가중합한다.
  - **평가자 MC 정밀도 게이트**: 평가 시드 분리 2회 실행 간 RMS 차이가 `< 5e-4` (또는 `primary_obs_expected_zero_mse`의 `1%` 미만)임을 평가 원장에 기록한다. (`exp10A` 실측: `8.6e-5 ~ 2.4e-4`.)
- **2차 필수 진단 (Secondary Diagnostic)**: W2 평가 원장에 (a) 실현 포크 MSE $\mathbb{E}[(D_{\text{fork}} - \hat{\Delta})^2]$, (b) 해석적 비가역 하한 $B_{\text{PO}} + B_{\text{aleat}}$, (c) 초과 위험(Excess Risk) $\mathbb{E}[(D_{\text{fork}} - \hat{\Delta})^2] - (B_{\text{PO}} + B_{\text{aleat}})$을 함께 기록한다. (단, C1 Pass/Fail 게이트는 주 타깃 $\Delta_{\text{obs}}^*$로만 판정한다.)
- *(주: W1·W3·W4는 미래 이산 코인 전환이 없으므로 기존 결정론적 기대 행동효과가 곧 $\Delta_{\text{obs}}^*$와 동일하다.)*

---

## 2. R2-B 확정: C5 Child-Swap 비게이지 형제 환경 및 자연 학습 대조군

### 2.1 W1·W2 2세대 2성분 비비례 법칙 (Rev 2.1 확정식)
동일한 조부모 $h_1(a)$ 또는 $f_1(a)$를 공유하면서도 **어떠한 0이 아닌 스칼라 배율 $c\in\mathbb{R}\setminus\{0\}$로도 일치시킬 수 없는 비게이지(non-gauge) 형제**를 실제 경험으로 형성하기 위해, W1·W2의 2세대 법칙만 아래와 같이 2성분 균형 기저로 확정한다 (1세대·3세대 구조 및 노이즈·행동 지원은 Rev 2와 동일):

- **계수 생성 (Aligned/Opposite 50:50 층화 완벽 보존)**:
  $$s_2 \in \{+1, -1\}\;(\text{Aligned/Opposite 층화}), \quad r_2 \sim U[0.75, 1.25], \quad \theta_2 \in \left\{\frac{\pi}{6}, \frac{\pi}{3}\right\}$$
  $$(b_1, b_2) = s_2\, r_2\, (\cos\theta_2,\, \sin\theta_2)$$
  *(Aligned $s_2=+1$에서는 $b_1,b_2>0$, Opposite $s_2=-1$에서는 $b_1,b_2<0$이므로 C3의 부호 반전과 `Copy_Init` 붕괴 성질이 100% 유지된다.)*
- **W1 Rev 2.1 Gen 2**:
  $$h_2(a; b_1, b_2) = b_1 \tanh\!\big(2 h_1(a)\big) + b_2 \cdot 2\!\left(h_1(a)^2 - 0.5\right)$$
- **W2 Rev 2.1 Gen 2**:
  $$f_2(a; b_1, b_2) = b_1 f_1(a) + b_2 \cdot 2\!\left(f_1(a)^2 - 0.5\right)$$
  *(두 기저 성분의 RMS가 W1 `0.790 / 0.717`, W2 `0.723 / 0.636`으로 균형을 이루고 상관계수가 W1 $\approx 0$, W2 `0.16`으로 직교에 가깝다.)*

### 2.2 C5 Child-Swap 주 대조군 및 진단 대조군 분류 (오라클 대체 전면 금지)
모든 C5 대조 자녀는 **동일하게 동결된 $\theta$와 동일하게 봉인된 실제 학습 조부모 $\mathcal{O}_1^{\text{sealed}}$** 아래에서 **실제 지원 궤적 $T_{\text{sup}}=24$를 경험해 자연 학습·봉인**한다. 오라클 함수를 학습된 자녀로 대체하는 것은 절대 금지한다.

| C5 대조군 ID | 생성 법칙 (동일 조부모 $\mathcal{O}_1^{\text{sealed}}$ 공유) | 분류 및 판정 역할 |
|---|---|---|
| **`K3[K2_from_N1]`** | 본래 Gen 2 법칙 $(b_1, b_2)$에서 자연 학습된 $\mathcal{O}_2^{\text{sealed}}$ | **주 평가 대상** (조부모 $\mathcal{O}_1$ 완전 삭제 후 Gen 3 투입) |
| **`K3[ChildSwap_NonGauge]`** | **동일 조부모** 아래 각도 $\theta_2^{\text{swap}} = \theta_2 + \frac{\pi}{2} \implies (b_1^{\text{swap}}, b_2^{\text{swap}}) = (-b_2, +b_1)$ 법칙에서 $T_{\text{sup}}=24$ 실제 경험으로 자연 학습된 형제 $\mathcal{O}_{2,\text{ng}}^{\text{sealed}}$ ($\cos^2 < 0.05$, 동일 반경 $r_2$) | **C5 필수 주 음성 대조 (Pass/Fail 게이트)** — 반드시 `K3[K2_from_N1]`가 상회해야 함 |
| **`K3[Unexperienced_Copy_K1]`** | Gen 2 경험 없이 $\mathcal{O}_1^{\text{sealed}}$를 직접 Gen 3에 전달 | **C5 필수 주 음성 대조 (Pass/Fail 게이트)** |
| **`K3[K2_from_Blocked]`** | 조부모 차단(`Blocked`) 상태에서 본래 Gen 2를 자연 학습한 $\mathcal{O}_{2,\text{blk}}^{\text{sealed}}$ | **C5 필수 주 음성 대조 (Pass/Fail 게이트)** |
| **`K3[Blocked]`** | Gen 3에서 부모 완전 차단 | **C5 필수 주 음성 대조 (Pass/Fail 게이트)** |
| **`K3[ChildSwap_ScaleGauge_Diag]`** | 동일 조부모 아래 단순 부호·크기 변환 $(-1.4 b_1, -1.4 b_2)$에서 자연 학습된 형제 $\mathcal{O}_{2,\text{sc}}^{\text{sealed}}$ | **게이지 동치 진단 대조 (Diagnostic ONLY — Pass/Fail 음성 대조군에서 제외)**; `K3[K2_from_N1]`와 근사 동등함을 확인 |

### 2.3 `exp10B` 실측 검증 (24개 독립 root, 자연 학습 형제, 오라클 0)
- 형제 직교성: W1 평균 $\cos^2 = \mathbf{0.0172}$ (`< 0.05`), W2 평균 $\cos^2 = \mathbf{0.0199}$ (`< 0.10`).
- **Gen 3 조부모 삭제 AUC (24 roots 평균, 낮을수록 우수)**:
  - **`K3[K2_from_N1]` = `0.07654`**
  - `K3[ChildSwap_ScaleGauge_Diag]` = `0.07454` *(게이지 동치 진단 예상대로 근사 동등)*
  - `K3[Unexperienced_Copy_K1]` = `0.10555` (`N1` 승률 **23/24 = 95.8%**)
  - `K3[K2_from_Blocked]` = `0.12157` (`N1` 승률 **23/24 = 95.8%**)
  - `K3[Blocked]` = `0.13780` (`N1` 승률 **24/24 = 100.0%**)
  - **`K3[ChildSwap_NonGauge]` = `0.13821`** (`N1` 승률 **24/24 = 100.0%**!)

---

## 3. R2-C · R2-D · R2-E 확정: W3·W_IND·N2 정의역·구현 게이트 및 예측 근사 명시

### 3.1 R2-C: W3 예산·마일스톤·평가 시점·Haar $SO(6)$ 및 `exp07` 해석 범위
1. **`exp07` 해석 경계 명시**: Rev 2 `exp07`의 W3 `88×` 격차는 **N2의 수학적 표현력 존재 증인(closed-form analytical witness, 고정 $W_{\text{met}}$ 구성)**이며, 신경망 `SRPGMCore_Rev2`의 종단간 DEV 학습 성능 주장이 아니다. 실제 N2 vs N1 분리는 Phase 1 DEV W3 학습 실험에서 판정한다.
2. **W3 단일 동결 예산 및 마일스톤**:
   - 훈련 예산: `N_WINDOWS = 120`, `BATCH_LINEAGES = 4`, `N_GENS = 2`, `T_SUP = 24`, `T_QRY = 24` $\implies$ 계보당 `96` 전이, **Job당 정확히 `46,080` training transitions** (W1/W2/W4와 100% 일치).
   - 평가 마일스톤: **`0 / 30 / 60 / 120`** (W1/W2/W4 `0/20/40/80`의 동일 비율 `0% / 25% / 50% / 100%`).
   - **Gen 2 `t=8` 스냅샷 명세**: 훈련은 전 세대 $T_{\text{sup}}=24$로 수행하되, 평가 시 Gen 2 온라인 학습 곡선 시점 $t \in \{4, 8, 12, 16, 24\}$를 모두 기록하고, **`t=8` 소표본 스냅샷 MSE 및 `t in {4, 8, 12, 16, 24}` 정규화 사다리꼴 AUC**를 주 비교 지표로 보고한다.
3. **`W3_IND_ROT` 정확한 Haar $SO(6)$ 샘플링 (Mezzadri 2007 규약)**:
   - $Z \sim \mathcal{N}(0, I_{6\times 6})$ 추출 $\to$ QR 분해 $Z = Q R$ $\to$ $d_i = \mathrm{sign}(R_{ii})$ (단 $0$이면 $+1$)로 $Q \leftarrow Q\,\mathrm{diag}(d)$ $\to$ $\det(Q) < 0$이면 첫 열 부호 반전 $Q_{:,0} \leftarrow -Q_{:,0}$.
   - `exp10C` 1,000회 검증: `max |det - 1| = 1.44e-15`, `max ||Q^T Q - I||_inf = 9.99e-16`, `mean tr(Q) = 0.0429`.

### 3.2 R2-D: 무조건 독립 분리 `W_IND` 및 N2 사영 불변성 정의역
1. **`W_IND` 단일 확정 분포 (독립성과 스펙트럼 분리 동시 만족)**:
   - 조건부 절단(`|ω2 - ω1| >= 2.5` rejection)을 폐지하고, **무조건 분리 구간 독립 추출**로 동결한다:
     $$\omega_1 \sim \mathrm{Uniform}[2.0,\, 3.5]\;\;(\text{Gen 1: } s_1\sin(\omega_1 a)), \qquad \omega_2 \sim \mathrm{Uniform}[6.0,\, 7.5],\;\; \phi \sim U[0, 2\pi)\;\;(\text{Gen 2: } s_2\cos(\omega_2 a + \phi))$$
   - $\omega_1 \perp \omega_2$ (정확한 통계적 독립, 상호정보량 $I(\omega_1;\omega_2)=0$)와 확정적 주파수 격차 $|\omega_2 - \omega_1| \ge 2.5$를 **동시에 만족**한다. (`exp10C` 5,000회 검증: `min_gap = 2.521`, `corr = 0.029`.)
2. **N2 사영 불변성 정의역 명시**:
   - `SRPGMCore_Rev2`의 단위 정규화 계량 $M(P)$는 **활성 비영 노름 정의역** $\mathcal{D}_{\text{active}} = \{P \in \mathbb{R}^{d_f} : \|P\|_2 > \tau_{\text{zero}}\}$ ($\tau_{\text{zero}} = 10^{-12}$) 위에서 정확한 사영 불변성 $M(cP) = M(P)$ ($\forall c \in \mathbb{R}$ with $\|cP\|_2 > \tau_{\text{zero}}$)을 갖는다.
   - $\|P\|_2 \le \tau_{\text{zero}}$ 구간은 영 부모 항등 폴백($M(P) = I_{d_f}$) 경계이며, G8 게이트 검증 시 반드시 비영 활성 부모($\|P\|_2 > 10^{-6}$)에서 사영 불변성을 검증한다.

### 3.3 R2-E: 전체 DEV 규모 필수 구현 게이트 범위 및 예측 근사 명시
1. **구현 전 필수 FP64 게이트(G1–G8)의 전체 규모 승격 (`exp10D` 기준선)**:
   - ChatGPT의 `pm_astra_next` 구현은 `exp08` 소형 테스트가 아닌 **실제 DEV 차원·전체 모듈**에서 아래 강화 범위를 전부 통과해야 한다:
     - **N1 (`DCOPLCoreNIG_Rev2`, 정확 `1,783` slow params, `d_h=16, d_s=6, d_a=12, d_op=4, d_c=20`)**:
       - `G1`: **`8×8 = 64` 카르테시안 가상 프로브**로 3세대 전체 AD vs 중앙차분 FD (`abs < 1e-9, rel < 1e-7`; `exp10D` 실측 `6.29e-13 / 5.70e-11`).
       - `G4`: 직렬화 격리 객체에서 **질의 NLL 차이 `== 0.0` AND 행동 효과 차이 `== 0.0`** 동시 검증 (`exp10D` 실측 `[0.0, 0.0]`).
       - `G6`: 봉인 번들의 **전체 5개 텐서**(`w_state_sealed`, `w_inline`, `s_rms`, `Sigma_sealed`, `sigma2_sealed`)에 대해 미래 세대 교란 시 최대 누출 `== 0.0` (`exp10D` 실측 `0.0`).
       - `G7`: 64-프로브 $\Psi_{\text{virt}}$ 유효 랭크 `> 1.05` 단언 AND **실제 PyTorch 질의 데이터에서 교사 vs 컴파일 불일치 MSE** 직접 보고 (`exp10D` 실측 랭크 `[1.145, 1.144, 1.152]`, 불일치 MSE `3.35e-7 ~ 2.27e-5`).
     - **N2 (`FullNeuralSRPGM_Rev2`, GRU + `W_state` + 중심화 $\phi_f$ + 대각합 안전보폭 PSD 계량 + 가우시안 NLL 헤드, `1,709` slow params)**:
       - `G8`: 전체 신경망 3세대 AD vs FD (`abs < 1e-9`; `exp10D` 실측 `1.93e-11 / 3.80e-10`), 전 세대 내부 손실 단조 감소(`True`), 활성 정의역(`||P_1|| > 1e-6`) 사영 게이지 오차 `< 1e-13` (`exp10D` 실측 `1.11e-16`).
2. **예측 분포 근사의 정확한 공시 (Exactness Boundary Disclosure)**:
   - N1의 질의 예측 우도(`predict_query_nll_sealed`)는 (i) 5-모델 NIG 사후혼합(Student-$t$ 혼합)의 1·2차 모멘트를 단일 가우시안으로 정합한 **모멘트-정합 가우시안 NLL 근사**이며, (ii) 컴파일 잔차 분산의 $\Sigma_{\text{sealed}}$ 대각 팽창($\sigma_{\text{res}}^2 I$) 역시 계산적 안정성을 위한 **보수적 등방 예측 근사**이다.
   - 따라서 NIG 결합 사후분포 및 주변우도 계산의 정확성(exact conjugate NIG updates & marginal likelihoods)과 질의 NLL 헤드의 **추적 가능한 예측 근사(tractable Gaussian predictive approximation)**를 문서·코드·보고서에서 명확히 구분하여 기술한다.
