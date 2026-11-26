# PM-ASTRA-NEXT 차세대 아키텍처 기술 명세 (Architecture Specification)

- **문서 ID**: `PM_ASTRA_NEXT_ARCHITECTURE_SPEC.md`
- **연구 계보**: `PM-ASTRA` (ProtoMind-Growth `research/protomind-next`)
- **설계 출처 / 귀속**: `EXTERNAL_RESEARCH_AGENT (Codex Neon)` — *Core가 자율 발견한 구조가 아니라 인간/외부 연구자가 설계한 초기 계산·학습 기제(`HUMAN_SPECIFIED_PRIOR` / `EXTERNAL_RESEARCH_AGENT`)로 명시한다.*
- **기준 HEAD**: `eef2c55a8c11110cfa8f55550d908e91d746896c` (2026-11-27 KST)
- **현재 상태**: `THEORY_PROPOSED` / `MECHANISM_PASS (CPU FP64 Gate Only)` / `FULL_DEV NOT_EXECUTED` / `CONFIRMATION NOT_EXECUTED`
- **상위 문서**: `PROTOMIND_ASTRA_FOUNDATIONAL_RESEARCH_002_KO.md`, `PM_ASTRA_NEXT_EXPERIMENT_CONTRACT.md`

---

## 0. 명세 목적 및 비임의 변경 규약 (Implementation Integrity Rule)

본 명세는 후속 구현 에이전트(ChatGPT 등)가 핵심 수학적·계산적 원리를 임의로 보완, 단순화 또는 변형하지 않고 그대로 Python/PyTorch 코드로 구현할 수 있도록 **모든 상태 변수, 텐서 형태, 수식, 초기화, 실행 순서, 미분 경계, 수치 안정화, 실패 처리**를 완전히 고정한다.

> **절대 불변 핵심 원리 (구현 중 임의 변경 금지)**:
> 1. **단일 궤적 사실 경험 학습(Single-Trajectory Factual Learning)**: 훈련 목적함수에 환경 분기(fork)가 필요한 인간 지정 `Pair` 대조 손실을 삽입하지 않는다. 행동 효과 분리는 **정확한 $a=0$ 중심화 + 2차 정밀도 직교화(Frisch-Waugh-Lovell / NIG Posterior)**로 달성한다.
> 2. **노이즈 척도 무가정 NIG 4-모델 BMA (Exact Normal-Inverse-Gamma 4-Model Bayesian Model Averaging)**: 관측 노이즈 분산 $\sigma^2$를 상수로 고정하지 않고, $O(D^2)$ 충분통계량으로부터 $W$와 $\sigma^2$를 모두 해석적으로 주변화한 4개 경쟁 모형($\mathcal{M}_0, \mathcal{M}_{\text{base}}, \mathcal{M}_{\text{op}}, \mathcal{M}_{\text{joint}}$)의 정확한 사후 평균을 계산한다.
> 3. **영평균 부호-불변 연산자 승격 (Zero-Mean Sign-Invariant Operator Lifting)**: 부모 지식은 쓰기 MLP의 덧셈 편향($T_P(e)$)이나 가중치 초기값 복사($W_0=P$)가 아니라, **고유 RMS로 정규화된 실행 가능 연산자 $\tilde{\mathcal{O}}_P$**로 변환되어 **영평균 대칭 사전분포**를 갖는 새로운 가설 기저 $\mathcal{B}(\tilde{\mathcal{O}}_P)$를 형성한다.
> 4. **부모 제거 독립 컴파일 (Parent-OFF Confidence-Weighted Functional Compilation)**: 각 세대 종료 시, 승격 학습기의 행동 효과 함수를 환경 추가 상호작용 없이(0회) 내부 가상 질의에 대한 불확실성 가중 능형 투영으로 **부모 포인터가 완전히 제거된 독립 실행 연산자 $\mathcal{O}_{\text{inline}}$**로 컴파일한다.

---

## 1. 주 아키텍처: Candidate N1 — `DC-OPL-Core` (Dual-Closure Operator-Lifting & NIG Precision Learner)

### 1.1 차원 및 하이퍼파라미터 규약 (기본 구성)

| 기호 | 이름 | 기본값 | 설명 및 출처 |
|---|---|---:|---|
| $d_o, d_a$ | 감각/행동 원시 차원 | $1, 1$ | Cold Start 스칼라 입출력 ($o_t \in \mathbb{R}$, $a_t \in [-1, 1]$) |
| $d_h$ | 감각 이력 상태 폭 | $16$ | GRU 은닉 상태 차원 (`d_h=12`는 초소형 CPU 게이트용) |
| $d_s$ | 상태 드리프트 기저 차원 | $6$ | 상수항 $1$ (1차원) + 학습 상태 특징 $d_s - 1 = 5$차원 |
| $d_a^{\text{feat}}$ | 기본 행동 특징 차원 | $12$ | $a=0$에서 정확히 $0$이 되는 2층 MLP 특징 (Cold-Start 기반) |
| $d_{\text{op}}$ | 연산자 폐포 차원 | $4$ | 영역 무관 대수 폐포 $\mathcal{B}(\tilde{\mathcal{O}}_P, a)$ |
| $D$ | 전체 특징 차원 | $22$ | $D = d_s + d_a^{\text{feat}} + d_{\text{op}} = 6 + 12 + 4$ |
| $d_c$ | 독립 컴파일 기저 차원 | $20$ | 부모 제거 독립 연산자 $\mathcal{O}_{\text{inline}}$의 원시 공간 기저 차원 |
| $M_{\text{virt}}$ | 내부 컴파일 가상 질의 수 | $64$ | 환경 상호작용 0회. 내부 분포에서 샘플링한 가상 $(h, a)$ 점 |
| $\epsilon_{\text{chol}}$ | Cholesky 지터 | $10^{-6}$ (FP32) / $10^{-8}$ (FP64) | 양의 정부호성 수치 안정화 하한 |

- **느린 파라미터 수(기본 $d_h=16, d_s=6, d_a^{\text{feat}}=12, d_c=20$)**:
  - `GRUCell(2, 16)`: $3 \times (16 \times 2 + 16 \times 16 + 16 + 16) = 960$
  - `W_state: Linear(16, 5)`: $16 \times 5 + 5 = 85$
  - `W_act1: Linear(17, 12)`: $17 \times 12 + 12 = 216$
  - `W_act2: Linear(12, 12)`: $12 \times 12 + 12 = 156$
  - `W_comp: Linear(17, 20)`: $17 \times 20 + 20 = 360$
  - `W_comp2: Linear(20, 20)` (선택적 2층 컴파일 기저; 최소형은 1층 `W_comp` 360개 고정): 기본 1층 사용 시 총 $1,777 + 6 = \mathbf{1,783}$개 (B-001~008의 3,507개보다 **약 50% 더 경량**).
  - 학습 가능한 스칼라 NIG 초모수 6개: `log_a0, log_b0, log_alpha_state, log_alpha_base, log_alpha_op, log_alpha_base_joint`.
  - *(참고: `exp05` FP64 최소 게이트 구성 $d_h=12, d_s=6, d_a^{\text{feat}}=10, d_c=16$은 정확히 1,121개.)*

---

### 1.2 느린 파라미터 $\theta$ 및 초기화 규약 (Cold Start)

모든 선형층은 `Xavier uniform` 가중치, bias `0`으로 초기화한다. 사전학습 가중치는 **0개**이다.

| 파라미터 | 텐서 형태 | 초기값 | 제약 변환 (순전파) |
|---|---|---|---|
| `gru` | `GRUCell(2, d_h)` | PyTorch 기본 균일 초기화 | — |
| `W_state` | `(d_s - 1, d_h)`, bias `(d_s - 1,)` | Xavier / 0 | — |
| `W_act1` | `(d_a_feat, d_h + 1)`, bias `(d_a_feat,)` | Xavier / 0 | — |
| `W_act2` | `(d_a_feat, d_a_feat)`, bias `(d_a_feat,)` | Xavier / 0 | — |
| `W_comp` | `(d_c, d_h + 1)`, bias `(d_c,)` | Xavier / 0 | — |
| `log_a0` | scalar `()` | $\ln(1.5)$ | $a_0 = 1.01 + \mathrm{softplus\_or\_exp}(\text{log\_a0}) \in [1.02, 50.0]$ (`1.01 + exp(clamp(-4, 3.5))`) |
| `log_b0` | scalar `()` | $\ln(0.01)$ | $b_0 = \exp(\text{clamp}(\text{log\_b0}, -11.5, 2.3)) \in [10^{-5}, 10]$ |
| `log_alpha_state` | scalar `()` | $\ln(0.2)$ | $\alpha_s = \exp(\text{clamp}(\cdot, -6.9, 6.9)) \in [10^{-3}, 10^3]$ |
| `log_alpha_base` | scalar `()` | $\ln(1.5)$ | $\alpha_b = \exp(\text{clamp}(\cdot, -6.9, 6.9)) \in [10^{-3}, 10^3]$ |
| `log_alpha_op` | scalar `()` | $\ln(0.5)$ | $\alpha_{\text{op}} = \exp(\text{clamp}(\cdot, -6.9, 6.9)) \in [10^{-3}, 10^3]$ |
| `log_alpha_base_joint` | scalar `()` | $\ln(8.0)$ | $\alpha_{bj} = \exp(\text{clamp}(\cdot, -6.9, 6.9)) \in [10^{-3}, 10^3]$ |

> **초기화 안전 조건**: $a_0 > 1.01$을 엄격히 보장하여 Inverse-Gamma 사후기댓값 $\hat{\sigma}^2 = b_n / (a_n - 1)$가 $n=0$에서도 항상 유한한 양수가 되도록 한다.

---

### 1.3 빠른 상태(Fast State) 및 실행 가능 연산자 객체 정의

#### (A) 세대 내 빠른 충분통계량 상태 $\mathcal{S}_t$
각 세대 시작 시(또는 비세대 연속 모드 초기화 시) 0으로 초기화한다. 원시 경험 버퍼를 저장하지 않으며 메모리 복잡도는 정확히 $O(D^2)$다.

$$\mathcal{S}_t = \big(G_{xx,t} \in \mathbb{R}^{D \times D},\;\; g_{xy,t} \in \mathbb{R}^{D},\;\; y_{\text{sq},t} \in \mathbb{R}_{\ge 0},\;\; n_t \in \mathbb{R}_{\ge 0}\big)$$

초기값: $G_{xx,0} = \mathbf{0}_{D\times D}$, $g_{xy,0} = \mathbf{0}_{D}$, $y_{\text{sq},0} = 0$, $n_0 = 0$.

#### (B) 독립 컴파일된 실행 가능 연산자(Executable Epistemic Operator, EEO) $\mathcal{O}_k$
세대 $k$의 학습이 완료되면 부모 포인터가 완전히 제거된 순수 연산자 객체 $\mathcal{O}_k$를 생성한다:

$$\mathcal{O}_k = \Big(w_{\text{inline}}^{(k)} \in \mathbb{R}^{d_c},\;\; s_{\text{rms}}^{(k)} \in \mathbb{R}_{>0},\;\; \Pi_k\Big)$$

여기서 $\Pi_k$는 P17 출처 원장 메타데이터(세대 ID, 지원 전이 해시, NIG 사후 모델 확률 $\pi_{\text{BMA}}$, 컴파일 잔차, 버전 SHA-256)이며 모델 순전파 입력으로는 **절대 사용하지 않는다**.

---

### 1.4 정밀 순전파 및 계산 순서 (Exact Forward Execution)

#### 단계 1: 감각 이력 인코딩
에피소드 시작 시 $h_0 = \mathbf{0}_{d_h}, a_0 = 0$. 시각 $t \ge 1$에서 관측 $o_t$가 도착하면:

$$h_t = \mathrm{GRU}_\theta\big([o_t,\; a_{t-1}],\; h_{t-1}\big) \in \mathbb{R}^{d_h}$$

#### 단계 2: 드리프트-행동 직교 중심화 특징 구성 (FWL Separation)
행동 $a_t \in [-1, 1]$에 대하여:

$$\phi_{\text{state}}(h_t) = \begin{bmatrix} 1 \\ \tanh(W_{\text{state}} h_t + b_{\text{state}}) \end{bmatrix} \in \mathbb{R}^{d_s}$$

$$\tilde{f}_a(h_t, a) = \tanh\!\big(W_{\text{act2}} \tanh(W_{\text{act1}} [h_t, a] + b_{\text{act1}}) + b_{\text{act2}}\big) \in \mathbb{R}^{d_a^{\text{feat}}}$$

$$\phi_{\text{act}}(h_t, a_t) = \tilde{f}_a(h_t, a_t) - \tilde{f}_a(h_t, 0) \in \mathbb{R}^{d_a^{\text{feat}}}$$

> **수학적 불변성**: 임의의 $h_t$에 대해 $\phi_{\text{act}}(h_t, 0) \equiv \mathbf{0}$이 항등적으로 성립한다. 이로써 상태 드리프트 $\phi_{\text{state}}(h_t)$와 행동 개입 효과 $\phi_{\text{act}}(h_t, a_t)$의 상수 오프셋 혼동이 구조적으로 제거된다.

#### 단계 3: 독립 컴파일 연산자 평가 및 대수 폐포 $\mathcal{B}$ (Knowledge $\to$ Hypothesis Lifting)
컴파일 기저 역시 $a=0$에서 정확히 $0$이 되도록 중심화한다:

$$\psi_c(h_t, a_t) = \tanh(W_{\text{comp}}[h_t, a_t] + b_{\text{comp}}) - \tanh(W_{\text{comp}}[h_t, 0] + b_{\text{comp}}) \in \mathbb{R}^{d_c}$$

부모 연산자 $\mathcal{O}_P = (w_{\text{inline}}^{(P)}, s_{\text{rms}}^{(P)})$가 존재하고 쓰기 허가 $g_{\text{write}} = 1$일 때:

$$u_t = \frac{\langle w_{\text{inline}}^{(P)},\; \psi_c(h_t, a_t) \rangle}{s_{\text{rms}}^{(P)}}, \qquad \tilde{u}_t = 3 \tanh\!\left(\frac{u_t}{3}\right)$$

$$\phi_{\text{op}}(h_t, a_t; \mathcal{O}_P) = \begin{bmatrix} \tilde{u}_t \\ \tanh(2 \tilde{u}_t) \\ \tilde{u}_t^2 \\ \tilde{u}_t \cdot a_t \end{bmatrix} \in \mathbb{R}^{4}$$

부모가 없거나 $g_{\text{write}} = 0$이면 $\phi_{\text{op}} \equiv \mathbf{0}_{4}$다. (참고: $\psi_c(h_t, 0) \equiv 0 \implies u_t(0)=0 \implies \phi_{\text{op}}(h_t, 0) \equiv \mathbf{0}_4$가 자동 보장된다.)

전체 특징 벡터는 다음과 같이 결합한다:

$$\Phi_t = \Phi(h_t, a_t; \mathcal{O}_P, g_{\text{write}}) = \begin{bmatrix} \phi_{\text{state}}(h_t) \\ \phi_{\text{act}}(h_t, a_t) \\ \phi_{\text{op}}(h_t, a_t; \mathcal{O}_P) \end{bmatrix} \in \mathbb{R}^{D}$$

> **선택적 다중-스케일 확장 (`DC-OPL-MS`, 별도 ablation 전용)**: 기본 4차원 폐포 $\mathcal{B}_4$에는 영역 특이 연산이 없다. 만약 지연/다중스케일 행동 대비(예: Astra 001 F1의 $g_2(a)-g_2(a/2)$)를 시험하는 확장 arm에서만 5번째 채널 $\tilde{u}_t - 3\tanh(\tilde{\mathcal{O}}_P(h_t, 0.5a_t)/3)$을 명시적으로 추가하고 `DC-OPL-MS`로 구분 기록한다. 주 기본 모델은 순수 국소 $\mathcal{B}_4$다.

---

### 1.5 온라인 2차 정밀도 갱신 및 NIG 4-모델 BMA (Exact Online Learning Operator)

#### (A) 세대 모드(Generational Support) 충분통계량 갱신
실제 관측 $o_{t+1}$이 도착한 직후(예측 봉인 이후!), 다음의 $O(D^2)$ 계급-1 갱신을 수행한다:

$$G_{xx,t} = \gamma_t G_{xx,t-1} + \Phi_t \Phi_t^\top, \qquad g_{xy,t} = \gamma_t g_{xy,t-1} + o_{t+1} \Phi_t, \qquad y_{\text{sq},t} = \gamma_t y_{\text{sq},t-1} + o_{t+1}^2, \qquad n_t = \gamma_t n_{t-1} + 1$$

세대 내 표준 모드에서는 $\gamma_t \equiv 1.0$이다. 이는 배치 능형 회귀 및 Sherman-Morrison-Woodbury 온라인 RLS와 수학적으로 정확히 동치이다($\max |\Delta w| < 10^{-15}$, `exp01` 검증 완료).

#### (B) 4개 경쟁 모형의 정확한 NIG 주변우도 및 사후분포
임의의 시각 $t$에서, 다음 4개 인덱스 부분집합과 대각 사전정밀도 행렬 $\Lambda_{0,m} = \mathrm{diag}(\boldsymbol{\lambda}_m)$을 정의한다:

| 모형 $m$ | 활성 특징 인덱스 $I_m$ | 차원 $k_m$ | 대각 사전정밀도 $\boldsymbol{\lambda}_m$ | 과학적 의미 |
|---|---|---:|---|---|
| $\mathcal{M}_0$ (Null/Drift) | $[0 \dots d_s-1]$ | $d_s$ | $\alpha_s \mathbf{1}_{d_s}$ | 행동 효과 없음 (IID Null 자동 탐지) |
| $\mathcal{M}_{\text{base}}$ (Cold Start) | $[0 \dots d_s+d_a^{\text{feat}}-1]$ | $d_s+d_a^{\text{feat}}$ | $[\alpha_s \mathbf{1}_{d_s},\; \alpha_b \mathbf{1}_{d_a^{\text{feat}}}]$ | 부모 미사용 순수 원시 학습 |
| $\mathcal{M}_{\text{op}}$ (Lifted Core) | $[0 \dots d_s-1] \cup [d_s+d_a^{\text{feat}} \dots D-1]$ | $d_s + d_{\text{op}}$ | $[\alpha_s \mathbf{1}_{d_s},\; \alpha_{\text{op}} \mathbf{1}_{d_{\text{op}}}]$ | 부모 연산자 폐포 중심의 저차원 압축 가설 |
| $\mathcal{M}_{\text{joint}}$ (Residual) | $[0 \dots D-1]$ | $D$ | $[\alpha_s \mathbf{1}_{d_s},\; \alpha_{bj} \mathbf{1}_{d_a^{\text{feat}}},\; \alpha_{\text{op}} \mathbf{1}_{d_{\text{op}}}]$ | 부모 연산자 + 강한 축소($\alpha_{bj}$)가 적용된 원시 잔차 |

*(단, $g_{\text{write}} = 0$이거나 $\mathcal{O}_P = \varnothing$인 Blocked/Gen 1 조건에서는 $\mathcal{M}_0, \mathcal{M}_{\text{base}}$ 2개 모형만 계산한다.)*

각 모형 $m$에 대하여 부분행렬 $G_m = (G_{xx,t})_{I_m, I_m}$, $g_m = (g_{xy,t})_{I_m}$를 추출하고 Cholesky 분해를 수행한다:

$$A_m = \mathrm{diag}(\boldsymbol{\lambda}_m) + G_m + \epsilon_{\text{chol}} I_{k_m} = L_m L_m^\top$$

$$w_m^* = A_m^{-1} g_m = L_m^{-\top} (L_m^{-1} g_m), \qquad A_m^{-1} = (L_m^{-1})^\top L_m^{-1}$$

$$\text{SSE}_m = \max\!\big(\epsilon_{\text{sse}},\;\; y_{\text{sq},t} - \langle w_m^*, g_m \rangle\big), \qquad a_n = a_0 + \frac{n_t}{2}, \qquad b_{n,m} = b_0 + \frac{1}{2}\text{SSE}_m$$

$$\hat{\sigma}_m^2 = \frac{b_{n,m}}{\max(0.5,\; a_n - 1)}, \qquad \Sigma_m = \hat{\sigma}_m^2 A_m^{-1}$$

정확한 NIG 로그 주변우도(Log Marginal Likelihood, Occam 인자 포함):

$$\log p(y_{1:t} \mid \mathcal{M}_m) = \frac{1}{2}\!\left(\sum_{j=1}^{k_m}\log \lambda_{m,j} - 2\sum_{j=1}^{k_m}\log (L_m)_{jj}\right) + a_0 \log b_0 - a_n \log b_{n,m} + \log\Gamma(a_n) - \log\Gamma(a_0) - \frac{n_t}{2}\log(2\pi)$$

임베딩 행렬 $P_m \in \{0,1\}^{D \times k_m}$로 $\tilde{w}_m = P_m w_m^* \in \mathbb{R}^D$, $\tilde{\Sigma}_m = P_m \Sigma_m P_m^\top \in \mathbb{R}^{D\times D}$를 구성한 뒤, 전체 분산 법칙에 따른 정확한 BMA 사후분포를 계산한다:

$$\pi_m = \frac{\exp(\log p(y_{1:t} \mid \mathcal{M}_m) - \max_r \log p(y_{1:t}\mid\mathcal{M}_r))}{\sum_{r} \exp(\log p(y_{1:t} \mid \mathcal{M}_r) - \max_{r'} \log p(y_{1:t}\mid\mathcal{M}_{r'}))}$$

$$w_{\text{BMA}} = \sum_m \pi_m \tilde{w}_m, \qquad \Sigma_{\text{BMA}} = \sum_m \pi_m \Big(\tilde{\Sigma}_m + (\tilde{w}_m - w_{\text{BMA}})(\tilde{w}_m - w_{\text{BMA}})^\top\Big), \qquad \hat{\sigma}^2_{\text{BMA}} = \sum_m \pi_m \hat{\sigma}_m^2$$

> **핵심 보장**:
> 1. **영평균 대칭성**: 모든 $\mathcal{M}_m$의 사전평균이 $0$이므로 $+b\mathcal{O}_P$와 $-b\mathcal{O}_P$의 로그 주변우도 및 사후오차가 완전히 동일하다.
> 2. **노이즈 척도 불변성**: $b_{n,m}$이 $\text{SSE}_m$에 자동 적응하므로 관측 잡음이 $0.001$이든 $1.0$(IID Null)이든 오적합하지 않는다.
> 3. **해석 가능성(P17)**: 매 시점의 $\pi = (\pi_0, \pi_{\text{base}}, \pi_{\text{op}}, \pi_{\text{joint}})$는 모델이 현재 경험에서 부모 연산자를 얼마나 채택했는지 직접 보여주는 인과적 추적 지표다.

---

### 1.6 불확실성 가중 내부 기능 컴파일 (Parent-OFF Compilation, $g_{\text{read}}=0$)

세대 $k$의 지원(support) 단계가 끝난 시점($T_{\text{sup}}$ 전이 완료)에, 다음 절차로 부모 포인터가 완전히 제거된 독립 자식 연산자 $\mathcal{O}_k = (w_{\text{inline}}^{(k)}, s_{\text{rms}}^{(k)})$를 컴파일한다.

1. **가상 질의 집합 생성(환경 접근 0회)**:
   - 내부 가상 은닉상태 $\{h^{(i)}\}_{i=1}^{M_{\text{virt}}}$: 지원 구간 중 실제 관찰된 은닉상태 집합 $\{h_1, \dots, h_{T_{\text{sup}}}\}$에서 균일 복원/층화 추출 (또는 결정론적 부분집합 + 미세 가우시안 섭동, `stop_gradient` 경계에서 인덱스 선택).
   - 내부 가상 행동 $\{a^{(i)}\}_{i=1}^{M_{\text{virt}}}$: 행동 범위 $[-1, 1]$의 고정 결정론적 저불일치(Sobol 또는 균등 격자) 샘플.
2. **교사 행동 효과 및 인식적 분산 평가**:
   각 가상 점 $(h^{(i)}, a^{(i)})$에 대해:
   $$\Delta \Phi^{(i)} = \Phi(h^{(i)}, a^{(i)}; \mathcal{O}_P, g_{\text{write}}) - \Phi(h^{(i)}, 0; \mathcal{O}_P, g_{\text{write}})$$
   $$t^{(i)} = \langle w_{\text{BMA}},\; \Delta \Phi^{(i)} \rangle, \qquad v^{(i)} = \hat{\sigma}^2_{\text{BMA}} + \max\!\big(0,\; (\Delta \Phi^{(i)})^\top \Sigma_{\text{BMA}} \Delta \Phi^{(i)}\big)$$
   $$\omega^{(i)} = \frac{(v^{(i)} + 10^{-4})^{-1}}{\frac{1}{M_{\text{virt}}}\sum_{j=1}^{M_{\text{virt}}} (v^{(j)} + 10^{-4})^{-1}}$$
3. **닫힌형 가중 능형 컴파일 및 RMS 표준화**:
   $\Psi \in \mathbb{R}^{M_{\text{virt}} \times d_c}$의 $i$번째 행을 $\psi_c(h^{(i)}, a^{(i)})^\top$로 두고, $\lambda_c = 10^{-2}$에 대해:
   $$w_{\text{inline}}^{(k)} = \big(\Psi^\top \mathrm{diag}(\boldsymbol{\omega}) \Psi + \lambda_c I_{d_c}\big)^{-1} \Psi^\top \mathrm{diag}(\boldsymbol{\omega}) \mathbf{t} \in \mathbb{R}^{d_c}$$
   $$s_{\text{rms}}^{(k)} = \sqrt{\frac{1}{M_{\text{virt}}}\|\Psi w_{\text{inline}}^{(k)}\|_2^2 + 10^{-4}}$$
4. **부모 포인터 완전 절단**: 컴파일 직후 $\mathcal{O}_P$에 대한 참조를 폐기한다. 이후 질의(query) 평가와 차세대($k+1$) 전달에는 **오직 $(w_{\text{inline}}^{(k)}, s_{\text{rms}}^{(k)})$만** 사용한다.

---

### 1.7 질의 예측 (Parent-OFF vs Compositional Dual Mode)

- **주 판별 모드 (`Parent-OFF`, $g_{\text{read}} = 0$)**:
  질의 에피소드 시작 시 $h_0=0, a_0=0$으로 초기화하고 빠른 상태는 **완전히 동결**한다(쓰기 절대 금지).
  상태 드리프트 기준선 $w_{\text{state}}$와 $\Sigma_{ss}, \hat{\sigma}^2_{\text{base}}$는 부모 블록을 전혀 사용하지 않은 기본 충분통계량 $\mathcal{S}^{\text{base}}$의 $\mathcal{M}_0/\mathcal{M}_{\text{base}}$ 사후분포로부터 얻는다. 각 질의 스텝 $(o_t, a_t)$에서:
  $$\mu_t = \langle w_{\text{state}},\; \phi_{\text{state}}(h_t) \rangle + \langle w_{\text{inline}}^{(k)},\; \psi_c(h_t, a_t) \rangle$$
  $$\sigma_t^2 = \hat{\sigma}^2_{\text{base}} + \max\!\big(0,\; \phi_{\text{state}}(h_t)^\top \Sigma_{ss} \phi_{\text{state}}(h_t)\big)$$
  $$\ell_{\text{NLL},t} = \frac{1}{2}\!\left(\log(2\pi \sigma_t^2) + \frac{(o_{t+1} - \mu_t)^2}{\sigma_t^2}\right)$$
  행동 대비 예측 $\hat{\Delta}(h_t; a, a') = \langle w_{\text{inline}}^{(k)},\; \psi_c(h_t, a) - \psi_c(h_t, a') \rangle$.
- **합성 모드 (`Compositional`, $g_{\text{read}} = 1$, 별도 2×2 대조 전용)**:
  $\mu_t = \langle w_{\text{BMA}}, \Phi(h_t, a_t; \mathcal{O}_P, 1) \rangle$, $\sigma_t^2 = \hat{\sigma}^2_{\text{BMA}} + \Phi_t^\top \Sigma_{\text{BMA}} \Phi_t$.

---

### 1.8 미분 경계 및 메타학습 규칙 (Differentiation Boundaries)

- **미분 허용 경로(Exact Arm)**: 3세대 개발 창 내부에서
  $$L_{\text{window}} = \frac{1}{3}\sum_{g=1}^{3} L_{Q_g}^{\text{NLL}}$$
  의 기울기를 $Q_3 \to \mathcal{O}_3 \to \mathcal{S}_3 \to \mathcal{O}_2 \to \mathcal{S}_2 \to \mathcal{O}_1 \to \mathcal{S}_1$와 모든 느린 파라미터 $\theta$에 걸쳐 **정확히 역전파**한다.
- **미분 차단 경계(Stop-Gradient)**:
  - 모든 환경 관측 $o_t$, 행동 $a_t$, 초기 상태, 난수, 가상 질의 인덱스 샘플링은 `stop_gradient`.
  - `Cut` 대조군에서는 세대 경계 $\mathcal{O}_g \to \mathcal{O}_{P, g+1}$에서 `.detach()`를 적용한다.
  - 창과 창 사이(window boundary)에서는 모든 빠른 상태와 연산자를 초기화/분리한다.
  - 평가(evaluation) 및 규칙 전이 시험 시에는 모든 $\theta$와 optimizer 상태를 완전히 동결한다.
- **바깥 최적화**: 창 종료 시 단일 `AdamW(lr=1e-3, weight_decay=1e-4)` 갱신, 전역 기울기 클리핑 `max_norm = 5.0`. (관측 NLL 단독! 인간 지정 `Pair` 손실 미사용!)

---

### 1.9 비세대 연속 생애 확장 (Phase 2: Continual Directional Rejuvenation & Active Inquiry)

세대 경계 없는 단일 지속 생애(Q6) 및 자율 탐구(P08/P18-C) 확장을 위한 정식 수식(Phase 1 검증 통과 후 활성화):

1. **방향성 혁신-게이트 가소성 복원 (Directional Innovation-Gated Rejuvenation)**:
   Sherman-Morrison 공분산 형태 $(w_t, \Sigma_t)$에서, 새로운 관측 $o_{t+1}$의 표준화 혁신량:
   $$r_t = o_{t+1} - \langle w_{t-1}, \Phi_t \rangle, \qquad s_t = \hat{\sigma}^2 + \Phi_t^\top \Sigma_{t-1} \Phi_t, \qquad z_t = \frac{r_t^2}{\max(10^{-8}, s_t)}$$
   $z_t > \tau_{\text{alarm}}$ (기본 $\tau_{\text{alarm}} = 9.0$, 즉 $3\sigma$ 반례 경보)이면 **오직 반증된 방향 $\hat{\Phi}_t = \Phi_t / \|\Phi_t\|_2$에 대해서만** 공분산을 복원한다:
   $$\Sigma_{t-1}^{+} = \Sigma_{t-1} + \beta_{\text{rejuv}} \cdot \min(5.0, z_t - \tau_{\text{alarm}}) \cdot \hat{\Phi}_t \hat{\Phi}_t^\top$$
   이후 표준 Sherman-Morrison 갱신을 수행한다. 직교 방향($\hat{\Phi}_t^\top v = 0$)의 기존 지식은 **정확히 보존**되며 반례 영역만 신속히 수정된다(`exp02 check_2e` 검증 완료).
2. **D-최적 인식적 능동 탐구 (Epistemic Active Inquiry)**:
   후보 행동 집합 $\mathcal{A}_{\text{cand}} \subset [-1, 1]$에서 외부 오라클 없이 순수 내부 인식적 분산 최대화:
   $$a_t^* = \arg\max_{a \in \mathcal{A}_{\text{cand}}} \log\!\left(1 + \frac{\Phi(h_t, a)^\top \Sigma_{\text{BMA}} \Phi(h_t, a)}{\hat{\sigma}^2_{\text{BMA}}}\right)$$
   경쟁 가설 판별(P18-C) 시에는 모형 간 예측 분산 $\sum_m \pi_m (\mu_{m}(a) - \bar{\mu}(a))^2$을 추가 가중한다.

---

### 1.10 완전 의사코드 (`DC-OPL-Core` 3세대 창)

```text
Initialize slow parameters theta (Xavier, bias=0, NIG hypers per §1.2); AdamW(theta, lr=1e-3).
For each meta-training window:
    parent_op = None
    window_losses = []
    For gen in [1, 2, 3]:
        S = init_fast_state(D)           # G_xx=0, g_xy=0, y_sq=0, n=0
        S_base = init_fast_state(D)      # Parent-free state for strict g_read=0 baseline drift
        # --- Support Phase (T_sup transitions) ---
        Reset env to support episode; h = 0; a_prev = 0; h_cache = []
        For t = 1 .. T_sup:
            h = GRU_theta([o_t, a_prev], h)
            h_cache.append(h.detach())
            a_t = sample_support_action()         # stop-gradient
            # Optional prequential prediction logging here (before seeing o_{t+1})
            o_next = env.step(a_t)                # stop-gradient
            phi = build_phi(h, a_t, parent_op, use_parent=(arm != BLOCKED and parent_op is not None))
            S = update_fast_state(S, phi, o_next)
            phi_b = build_phi(h, a_t, None, use_parent=False)
            S_base = update_fast_state(S_base, phi_b, o_next)
            o_t, a_prev = o_next, a_t

        # --- Parent-OFF Internal Functional Compilation (0 env calls) ---
        virtual_h, virtual_a = sample_virtual_probes(h_cache, M_virt=64)
        child_op = compile_child_operator(S, parent_op, use_parent=(arm != BLOCKED and parent_op is not None),
                                          virtual_h=virtual_h, virtual_a=virtual_a)
        # Note: child_op = (w_inline, rms_scale) holds ZERO reference to parent_op!

        # --- Query Phase (T_qry transitions, fast state FROZEN, Parent-OFF g_read=0) ---
        Reset env to independent query episode; h = 0; a_prev = 0
        q_nll = predict_query_nll_parent_off(child_op, S_base, query_stream)
        window_losses.append(q_nll)

        # --- Generation Transition ---
        parent_op = child_op.detach() if (arm == CUT) else child_op

    loss = mean(window_losses)
    AdamW.zero_grad(); loss.backward(); clip_grad_norm_(theta, 5.0); AdamW.step()
```

---

### 1.11 수치 실패 처리 및 안전 규약

1. **Cholesky 비정칙 방어**: $A_m = \mathrm{diag}(\boldsymbol{\lambda}_m) + G_m + \epsilon_{\text{chol}} I$가 FP32에서 실패할 경우, 대칭화 $A_m \leftarrow \frac{1}{2}(A_m + A_m^\top)$ 후 지터를 $10^{-5} \to 10^{-4} \to 10^{-3}$으로 단계 승격하고 실패 카운터를 P17 원장에 기록한다.
2. **NaN / Inf 발생 시**: 해당 스텝의 역전파 갱신을 건너뛰지 않고 명시적 `NUMERICAL_FAILURE`로 기록하며, 조용한 결과 제외를 금지한다(실패도 표본).
3. **불확실성 보류(P11)**: 질의 시 총 예측 분산 $\sigma_t^2$가 임계치 초과이거나 $\pi_0(\mathcal{M}_0) > 0.8$ (행동 효과 증거 부재)일 경우, P11 진단 로그에 `ABSTAIN_NO_ACTION_EVIDENCE` 플래그를 기록한다(주 NLL/MSE 지표는 전 표본에 대해 무결락 보고).

---

## 2. 병렬 비교 아키텍처: Candidate N2 — `SR-PGM` (Self-Referential Preconditioned Gradient-Flow)

`exp03`의 수학적 분리 정리(Regime A: N1 우위 vs Regime B: N2 우위)에 근거하여, **가중치-접공간 계량 전이(Weight-Tangent Metric Transfer)** 가설을 병렬 검증하기 위한 최소 정확 명세다.

### 2.1 핵심 구조 및 수식
- **느린 파라미터**: 감각 인코더 `GRU(2, d_h)`, 특징 추출기 $\phi_\theta(h_t, a_t) \in \mathbb{R}^{d_f}$ ($a=0$ 중심화), 상태 드리프트 $w_s$, 그리고 **PSD 계량 생성기(Metric Hypernetwork)** $W_{\text{met}} \in \mathbb{R}^{(d_f \cdot r) \times d_f}$ ($r=2$ 저랭크 인수) 및 학습 가능한 내부 보폭 $\eta > 0$, 감쇠 $\lambda > 0$.
- **빠른 상태**: 현재 행동 가중치 벡터 $w_t \in \mathbb{R}^{d_f}$ (세대 시작 시 $w_0 = \mathbf{0}$).
- **부호-불변 PSD 계량 연산자 (Sign-Invariant PSD Preconditioner)**:
  부모 가중치 $P \in \mathbb{R}^{d_f}$가 주어지면:
  $$L(P) = \mathrm{reshape}\!\big(W_{\text{met}} (P / (\|P\|_2 + 10^{-4})),\; (d_f, r)\big) \in \mathbb{R}^{d_f \times r}$$
  $$M(P) = \epsilon_M I_{d_f} + \frac{1}{r} L(P) L(P)^\top \succ 0 \qquad (\epsilon_M = \text{softplus}(\beta_M) + 0.05)$$
  - **핵심 성질**:
    1. $L(-P) L(-P)^\top \equiv L(P) L(P)^\top$ (**정확한 부호 불변성**).
    2. 임의의 기울기 $g_t$에 대해 $g_t^\top M(P) g_t \ge \epsilon_M \|g_t\|_2^2 > 0$ (**하강 방향 수학적 보장 — 반대 부호 및 무관 세계에서 오르막 발산 불가능**).
- **내부 학습 갱신 (정확한 손실 기울기 기반)**:
  미니배치 또는 온라인 스텝 $t$에서 실제 관측 손실 $\ell_t(w) = \frac{1}{2}(o_{t+1} - \hat{o}_{\text{drift}} - \langle w, \phi_t \rangle)^2$에 대해:
  $$g_t = \nabla_w \ell_t(w_{t-1}) = (\hat{o}_t - o_{t+1})\phi_t$$
  $$w_t = (1 - \eta \lambda) w_{t-1} - \eta \, M(P) g_t$$
  *(지원 구간 $T_{\text{sup}}$ 전이를 1-pass 온라인 또는 $K_{\text{inner}}=3$회 배치 전파로 갱신; 두 모드의 계산량을 원장에 별도 기록.)*
- **부모 제거 보장**: 세대 종료 시 $w_{T_{\text{sup}}}$ 자체가 부모 포인터 없이 단독 실행 가능하다($g_{\text{read}}=0$ 자동 성립!).

---

## 3. 구현 전 필수 CPU FP64 Mechanism Gate 통과 기준

본 명세를 구현한 코드는 어떤 DEV 훈련보다 먼저 다음 6개 게이트를 **FP64 CPU**에서 100% 통과해야 한다:

| 게이트 ID | 검증 내용 | 합격 기준 |
|---|---|---|
| `G1_AD_FD` | 3세대 전체 창 무작위 단위방향 AD vs 중앙차분 FD ($\epsilon=10^{-5}$) | $|\text{AD}-\text{FD}| < 10^{-9}$ **AND** 상대오차 $< 10^{-7}$ |
| `G2_PARENT_PARITY` | `Blocked` vs 명시적 영(0) 부모 동치성 + 활성 부모 비영 효과 | 패리티 $< 10^{-14}$, $\|w_{\text{child}}^{\text{exact}} - w_{\text{child}}^{\text{blk}}\| > 10^{-4}$ |
| `G3_QUERY_IMMUTABLE` | 질의 실행 전후 모든 빠른 상태 $(G_{xx}, g_{xy}, y_{\text{sq}}, n)$ 비트 동일 | 최대 절대차 $= 0.0$ |
| `G4_PARENT_OFF_ISO` | 부모 객체 삭제 후 독립 프로세스/복제본에서 $\mathcal{O}_{\text{inline}}$ 재현 | 최대 절대차 $= 0.0$ (FP64) / $< 10^{-6}$ (FP32) |
| `G5_PSD_SIMPLEX` | 전 세대 $\Sigma_{\text{BMA}}$ 최소고유값 및 BMA 확률합 | $\lambda_{\min} > 0$, $|\sum_m \pi_m - 1| < 10^{-14}$ |
| `G6_INFO_BOUNDARY` | 미래 세대/숨은 세계 계수 변조 시 과거 상태·연산자 불변 | 최대 절대차 $= 0.0$ |

*(참고: 위 6개 게이트는 Neon의 `exp05_dc_opl_pytorch_gate.py` 최소 참조 구현에서 `abs_err = 8.994e-12`, `rel_err = 3.658e-09`로 이미 `MECHANISM_PASS` 확인 완료.)*
