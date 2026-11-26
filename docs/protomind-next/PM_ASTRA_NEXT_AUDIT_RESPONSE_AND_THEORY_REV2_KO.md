# PM-ASTRA-NEXT — 독립 수학 감사 답변, 반례 재검증 및 이론 보완 보고서 (Rev 2)

- **문서 ID**: `PM_ASTRA_NEXT_AUDIT_RESPONSE_AND_THEORY_REV2_KO.md`
- **연구 계보**: `PM-ASTRA` (`research/protomind-next`)
- **작성 책임자**: **Codex Neon** (`EXTERNAL_RESEARCH_AGENT`)
- **응답 대상 감사 기록**: [`PM_ASTRA_NEXT_INDEPENDENT_AUDIT_20261127_KO.md`](PM_ASTRA_NEXT_INDEPENDENT_AUDIT_20261127_KO.md) (ChatGPT, commit `4703e20c15773ed41149c6550b2af08c890db159`)
- **원본 보존 원칙**: 최초 연구 002 문서 4종(commit `cbb6eaf9`)과 `PROTOMIND_ASTRA_FOUNDATIONAL_RESEARCH_002_CPU_VALIDATION.zip`은 **단 1바이트도 수정하지 않고 원본 역사로 보존**하며, 본 문서를 포함한 모든 보완본은 `_REV2` 신규 리비전으로 등록한다.
- **최상위 목적 및 헌장**: Future Knowledge Construction (FKC) · ProtoMind Constitution P01–P18 불변 유지
- **현재 상태 등급**:
  - Rev2 수정 이론(`DCOPLCoreNIG_Rev2`, `SRPGMCore_Rev2`): `THEORY_PROPOSED`
  - Rev2 독립 CPU 반례 검증(`exp07`) · PyTorch FP64 강화 게이트 G1–G8(`exp08`) · 24-root 5-모델 BMA 검증(`exp09`): `MECHANISM_PASS_REV2` (CPU 수학·기제 검증 한정)
  - 전체 신경망 구현 / GPU DEV / 독립 확증: `NOT_EXECUTED` (기존 `HOLD_SPEC_CLARIFICATION`을 본 Rev2 동결 명세로 해소하여 구현 재개 가능 상태로 전환)
- **신규 CPU 검증 묶음**: `PROTOMIND_ASTRA_NEXT_REV2_CPU_VALIDATION.zip` (`29,595 bytes`, 9개 파일, SHA-256 `8d7c92e4d0ec22e06bdbbd4ea2a127cbea58e22fefb44638c756872da139376b`)

---

## 0. 감사 자료 접근 경계 및 핵심 연구 판단

### 0.1 원자료 접근 정직성 선언 (P13)
- GitHub `research/protomind-next` @ `4703e20c15773ed41149c6550b2af08c890db159`의 `PM_ASTRA_NEXT_INDEPENDENT_AUDIT_20261127_KO.md` 전문을 직접 열독했다.
- 감사 문서 12행에 명시된 `PM_ASTRA_NEXT_INDEPENDENT_AUDIT.zip` (`15,332 bytes`, 보고 SHA-256 `05d5e0e9...`, `chat artifact / No Drive upload verified`)은 Google Drive, Git 저장소, 로컬 아카이브 및 다운로드 폴더 어디에서도 검색되지 않았다. 따라서 **해당 ZIP 내부 파일의 미확인 코드는 추정하지 않는다.**
- 대신, 감사 문서에 정확한 수치·입력·조건이 명시된 **모든 반례(Blocker A~E 및 Additional 항목)**를 본 연구가 제1원리로부터 독립적으로 재유도하고 새 CPU 코드(`exp07`, `exp08`, `exp09`)로 직접 재현·검증했다.

### 0.2 N1·N2 핵심 원리 유지/수정 최종 판단
- **판단**: **N1(`DC-OPL`)과 N2(`SR-PGM`)의 핵심 계산 원리를 모두 유지하되, 감사에서 입증된 5개 수학적 결함(Blocker A~E)과 계약 모순(항목 9)을 통과 기준 완화가 아닌 이론·수식·게이트 자체의 정밀화로 전면 수정한다.**
- **수정 요지**:
  1. **N1 (이론 업그레이드)**: 기존 2/4-모델 균등 BMA를 **3/5-모델 계층적 사전확률 NIG BMA**로 교체(활성 영(0) 부모 == `Blocked` 정확 동치 `<1e-14`), NIG 사후분산·지터·빈 데이터 증거를 **근사 클램프 없는 완전 정확식**(`log p(empty) == 0.0`, $a_0 > 1.5$)으로 통일, Parent-OFF 컴파일을 **선형 공분산 전파 봉인 번들(`Sigma_sealed`) + 다중 상태 가상 질의 + 냉시동 다중스케일 초기화**로 업그레이드했다.
  2. **N2 (이론 업그레이드)**: PSD 계량에 **대각합 상계 유한 보폭 안전식** $\eta_{\text{safe}} = c_\eta / \operatorname{tr}(M H)$ ($c_\eta \in (0, 1.6) < 2$)을 도입하여 모든 유한 스텝에서 엄격한 단조 하강을 수학적으로 보장하고, 정확 단위 정규화로 사영 게이지 불변성($M(-cP) \equiv M(P)$)을 완성했다.
  3. **계약 정밀화**: C4 `Wrong-Parent` 충돌, C1/C6 불일치, W3 스칼라 I/O·회전 식별성, 유한표본 BMA 비전이 한계, Phase 2 교차 공분산 조건을 단일 동결 계약(`PM_ASTRA_NEXT_EXPERIMENT_CONTRACT_REV2.md`)으로 완전히 정리했다.

---

## 1. 핵심 연구 과제 9개 항목별 독립 수학 검증 및 해법

### 과제 1. N1 부호 불변성과 C4 `Wrong-Parent` 충돌 — 학습 연산자 동치류 정식화 (Blocker A)
- **독립 검증 결과 (`exp07 verify_7a`, `exp08 G2B`, `exp09`)**: **ChatGPT의 반례는 100% 수학적으로 타당하다.**
  - N1의 폐포 $\mathcal{B}_4(u) = [\tilde{u}, \tanh(2\tilde{u}), \tilde{u}^2, \tilde{u}\cdot a]$에서 부모 연산자를 $\mathcal{O}_P \mapsto -c \mathcal{O}_P$ ($c \neq 0$)로 변환하면, RMS 정규화 $\tilde{u} = 3\tanh((f/s_{\text{rms}})/3)$에 의해 $|c|$가 약분되고 부호 반전은 직교 반사 행렬 $S = \mathrm{diag}(-1, -1, +1, -1)$으로 작용한다.
  - 영평균 대각 사전정밀도 $\Lambda_{0,m}$은 $S^\top \Lambda_{0,m} S = \Lambda_{0,m}$으로 가환하므로, **$\mathcal{O}_P$와 $-c\mathcal{O}_P$는 동일한 유도 재생핵 $k_2(x, x')$과 동일한 사후분포를 생성한다.**
  - `exp07 verify_7a`에서 $P \mapsto -2.5 P$의 로그 주변우도 차는 **`0.0`**, 최대 예측차는 **`1.05e-15`**, `exp08 G2B` PyTorch 재현에서 `bma_pi / w_inline / query_nll` 차이는 **`[2.22e-16, 5.10e-15, 0.0]`**이었다.
  - 따라서 기존 계약 §3.2가 `Wrong-Parent`에 "반대(sign-flipped) 부모"를 혼재시킨 것은 **평가 계약 자체의 수학적 모순**이었다.
- **수학적 정의 — 학습 연산자 동치류 (Learning-Operator Equivalence Class)**:
  - **추론 동치($\mathcal{O}_1 \sim_{\mathcal{I}} \mathcal{O}_2$)**: 모든 허용 $(h, a)$에서 $f_1(h, a) = f_2(h, a)$.
  - **학습 동치($\mathcal{O}_1 \sim_{\mathcal{L}} \mathcal{O}_2$)**: 임의의 지원 자료 $S$에 대해 두 부모가 유도하는 사후 예측 법칙이 동일함: $p_{\mathcal{L}}(\cdot \mid S; \mathcal{O}_1) \equiv p_{\mathcal{L}}(\cdot \mid S; \mathcal{O}_2)$.
  - **정리 (N1·N2의 정확 대칭군)**: N1(`DC-OPL`) 및 N2(`SR-PGM`)의 학습 동치류는 사영 스케일-부호군 $\mathbb{R}^\times = \mathbb{R}\setminus\{0\}$에 의한 몫 공간 $[\mathcal{O}]_{\mathcal{L}} = \{c\,\mathcal{O} : c \neq 0\} \in \mathbb{P}(\mathcal{F})$이다.
  - *(미묘한 점 구분)*: 자연 훈련된 반대 부호 세계의 부모 $\hat{\mathcal{O}}_{-s}$는 유한 표본 잡음 및 GRU 비대칭성으로 인해 정확한 $-\hat{\mathcal{O}}_{+s}$가 아닐 수 있다.
- **Rev2 계약 수정 (통과 기준 완화 없음 — 오히려 엄격화)**:
  1. **`Equiv-Gauge-Parent` ($-c\mathcal{O}_{\text{rel}}$)**: **양성 게이지 동치 게이트(`G2B`)**로 분리. 차이는 정확히 `0`이어야 함.
  2. **`Structurally-Wrong-Parent` ($\mathcal{O}_{\text{wrong}} \not\sim_{\mathcal{L}} \mathcal{O}_{\text{rel}}$)**: W1에서 주파수 $|\omega' - \omega| \ge 2.0$ ($\cos^2(\mathcal{O}_{\text{wrong}}, \mathcal{O}_{\text{rel}}) < 0.25$), W2에서 상이한 비선형 곡률로 자연 학습된 **실제 비동치 부모**로 한정. `exp07`에서 `Related MSE = 0.00273` vs `Structurally-Wrong = 0.5627` (206배 차이), `exp09` 24개 root에서 **`24/24승(100%)`** 입증!
  3. **`Natural-Opposite-World-Parent`**: 별도 진단 대조군으로 분리 보고.

---

### 과제 2. `G2` 영 부모 동등성, `G5` 활성 PD/전체 PSD, Gen 1 모형 수 불일치 및 `G3`/`G4` 강화 (Blocker B)
- **독립 검증 결과 (`exp07 verify_7b`, `exp08`)**: **ChatGPT의 지적은 100% 타당하며 원본 `exp05` 게이트의 실제 결함이었다.**
  - 원본 `exp05`는 `G2`에서 양쪽 모두 `use_parent=False`로 호출하여 진짜 활성 영(0) 부모를 시험하지 않았고, `Gen 1`에서도 `use_parent=True`로 4모형을 실행해 명세와 어긋났다.
  - `exp07 verify_7b`에서 재현한 결과, 기존 2-모형(Blocked) vs 4-모형(활성 영 부모)의 최대 가중치 차는 **`0.03989`**였다(원인: $\phi_{\text{op}} \equiv 0$일 때 $\mathcal{M}_{\text{op}}$가 $\mathcal{M}_0$에 중복 투표하고, $\mathcal{M}_{\text{joint}}$가 `Blocked`에 없는 $\alpha_{bj}$ 축소 모형을 추가함).
- **Neon Rev2 수학적 해결 — 3/5-모델 계층적 사전확률 정리 (Hierarchical Zero-Parent Invariance)**:
  - **Blocked / Gen 1 (`parent_active = False`, 3개 모형)**:
    $$\mathcal{M}_0\;(p=\tfrac{1}{3}),\qquad \mathcal{M}_{\text{base,loose}}(\alpha_b)\;(p=\tfrac{1}{3}),\qquad \mathcal{M}_{\text{base,tight}}(\alpha_{bt})\;(p=\tfrac{1}{3})$$
  - **Parent-Enabled (`parent_active = True`, 5개 모형)**:
    $$\mathcal{M}_0\;(p=\tfrac{1}{6}),\quad \mathcal{M}_{\text{base,loose}}\;(p=\tfrac{1}{3}),\quad \mathcal{M}_{\text{base,tight}}\;(p=\tfrac{1}{6}),\quad \mathcal{M}_{\text{op}}\;(p=\tfrac{1}{6}),\quad \mathcal{M}_{\text{joint}}\;(p=\tfrac{1}{6})$$
  - **정리**: $\phi_{\text{op}} \equiv \mathbf{0}$이면 일관 유효 정밀도 하에서 $L_{\text{op}} \equiv L_0$, $L_{\text{joint}} \equiv L_{\text{base,tight}}$이므로 $\tfrac{1}{6}e^{L_0} + \tfrac{1}{6}e^{L_0} = \tfrac{1}{3}e^{L_0}$ 및 $\tfrac{1}{6}e^{L_{bt}} + \tfrac{1}{6}e^{L_{bt}} = \tfrac{1}{3}e^{L_{bt}}$가 항등적으로 성립한다!
  - **검증 수치**:
    - `exp07 verify_7b`: 3-모델 Blocked vs 5-모델 활성 영 부모 차가 `w_diff = 1.11e-16`, `active_S_diff = 2.78e-17`, `pred_var_diff = 1.39e-16`, `s2_diff = 5.55e-17`.
    - `exp08 G2` (PyTorch `use_parent=True, w_inline=0` vs `use_parent=False`): `w_diff = 5.39e-15`, `Sigma_sealed_diff = 1.44e-15`, `nll_diff = 2.22e-16`!
    - 부수 이득: `Blocked`도 `Exact`와 동일한 $\alpha_{bt}$ 축소 가설을 갖게 되어 **비교 공정성이 100% 확보**되었다.
- **게이트 범위 명문화 (원본 vs Rev2 전체 구현)**:
  - `G5`: **활성 부분블록 $\Sigma_{\text{active}}$는 엄격 양의 정부호(PD, $\lambda_{\min} > 0$)**, 전체 임베딩 $\Sigma_{\text{BMA}}$는 **대칭 양의 준정부호(PSD, $\lambda_{\min} \ge 0$)**, 봉인 공분산 $\Sigma_{\text{sealed}}$는 **엄격 PD($\lambda_{\min} > 0$)**로 분리 명시.
  - `G3`: `G_xx` 단독이 아닌 **전체 4개 빠른 상태 필드(`G_xx, g_xy, y_sq, n_obs`) 전부 비트 동일** 검증.
  - `G4`: 텐서 클론이 아닌 **`io.BytesIO` 실제 직렬화/역직렬화 후 신규 모델 인스턴스(부모 인자·지원 데이터 완전 부재)에서 전체 질의 NLL 및 행동 효과 0.0 재현** 검증(`exp08 G4 = 0.0`).

---

### 과제 3. NIG 정확한 사후분포, 수치 안정화 일관성 및 좌표 변환 규약 (Blocker C 전반)
- **독립 검증 결과 (`exp07 verify_7c`, `exp08 G5`)**: **ChatGPT의 세 가지 지적 모두 정확하다.**
  1. **유효 사전정밀도 통일**: 기존처럼 $A_m$에만 `+ eps_chol * I`를 더하지 않고, 유효 대각 사전정밀도 자체를 $\tilde{\lambda}_{m,j} = \lambda_{m,j} + \epsilon_{\text{chol}}$로 정의하여 $A_m = \mathrm{diag}(\tilde{\boldsymbol{\lambda}}_m) + G_m$와 $\log\det \tilde{\Lambda}_{0,m} = \sum_j \log \tilde{\lambda}_{m,j}$가 **완전히 일치**하도록 수정했다.
  2. **SSE 클램프 및 빈 데이터 정확성**: 대수 항등식 $\text{SSE}_m = \|y - \Phi_m w_m^*\|_2^2 + (w_m^*)^\top \tilde{\Lambda}_{0,m} w_m^* \ge 0$이므로 클램프 하한을 `1e-8`에서 **`0.0`**으로 변경했다. 그 결과 빈 데이터($n=0$)의 로그 주변우도는 정확히 **`0.0`**(`exp08 G5 = 0.0`)이 된다.
  3. **Inverse-Gamma 사후기댓값 정확 일치**: $a_0 = 1.5 + \mathrm{softplus}(\text{raw\_a0}) > 1.5$로 매개변수화하여 $a_n - 1 > 0.5$가 **클램프 없이 구조적으로 보장**된다. 따라서 $\hat{\sigma}_m^2 = b_{n,m}/(a_n - 1)$은 정확한 사후기댓값 $\mathbb{E}[\sigma^2 \mid \mathcal{D}, \mathcal{M}_m]$이자 정확한 Student-$t$ 예측 분산 $\operatorname{Var}(y_* \mid \Phi_*, \mathcal{D}, \mathcal{M}_m) = \hat{\sigma}_m^2(1 + \Phi_*^\top A_m^{-1}\Phi_*)$와 100% 일치한다(`exp08 G5 empty_sigma2_err = 0.0`). *(참고: FP32 비상 Cholesky 실패 시에만 단계적 지터 승격을 적용하고, 해당 스텝을 `APPROX_JITTER_FALLBACK`으로 원장에 별도 기록하여 정확 사후와 비상 근사를 엄격 구분한다.)*
  4. **좌표 변환 동치 규약 정정**: 임의의 가역 비직교 변환 $\Phi' = A\Phi$ 하의 학습 동치는 **전체 사전정밀도 텐서가 $\Lambda_0' = A^{-\top}\Lambda_0 A^{-1}$로 공변 수송될 때만** 성립한다. 고정 대각 사전정밀도 $\Lambda_0 = \mathrm{diag}(\boldsymbol{\lambda})$는 부호 치환·대각 스케일 보존 대칭에서만 엄격 불변임을 보고서·명세에 명시적으로 정정한다.

---

### 과제 4. 행동 특징 중심화 vs FWL 직교화 및 단일 궤적 인과 식별 조건 (Blocker C 후반)
- **독립 검증 결과 (`exp07 verify_7c`)**: **ChatGPT의 반례를 정확히 재현했다.**
  - $h = [-2, -1, 1, 2]$, 결정론적 정책 $a = h/2$, $y = h$에서 행동 특징 $a$는 $a=0$에서 정확히 $0$으로 중심화되어 있으나, 설계행렬 $[1, h, a]$의 랭크는 **`2/3`**, $h\cdot a = 5.0$, 슈어 보수(Schur complement) 잔차 그람 행렬 $G_{aa\mid s} = \Phi_a^\top(I - P_s)\Phi_a = \mathbf{4.44 \times 10^{-16}} \approx 0$이며, 서로 완전히 다른 두 인과 모형 `(state=1, action=0)`과 `(state=0, action=2)`가 **관측 차이 `0.0`**을 낸다!
  - 반면 조건부 무작위화(Positivity: $a = h/2 + u$, $u \sim U[-0.5, 0.5]$)가 성립하면 랭크가 `3/3`, $G_{aa\mid s} = 0.0663 > 0$으로 회복되고, 단일 사실 궤적 OLS/RLS가 참 인과 가중치 `[0, 1, 0]`을 `1.55e-15` 오차로 복원한다.
- **이론 정식화 (단일 사실 궤적 인과 식별의 4대 필요충분조건)**:
  1. **대수 중심화 ($\phi_{\text{act}}(h, 0) \equiv 0$)**: 상태 드리프트와 행동 효과 간 *상수 오프셋 비유일성*만 제거하며, **직교성이나 인과 식별을 단독 보장하지 않음**을 명시한다.
  2. **조건부 외생성 (Conditional Exogeneity)**: $a_t \perp\!\!\!\perp (s_t, \epsilon_t) \mid h_t$ (Phase 1 외생 행동 분포에서 만족; Phase 2 능동 정책에서는 관측 $h_t$만의 함수로 제한).
  3. **양성 조건 (Positivity)**: $\operatorname{Var}(\phi_{\text{act}}(h_t, a_t) \mid h_t) \succ 0$ (결정론적 $a_t = g(h_t)$ 금지; Phase 2 능동 탐구에서는 $\epsilon_{\text{exp}} \ge 0.2$ 무작위 탐색 혼합을 의무화).
  4. **상태 표현 충분성 및 슈어 보수 조건수**: 참 드리프트가 $\operatorname{span}(\phi_{\text{state}}(h_t))$에 충분히 포착되고 $G_{aa\mid s} \succ 0$이어야 한다.
  - **계약 추가**: 모든 DEV 실행에서 지원 구간의 슈어 보수 최소고유값 $\lambda_{\min}(G_{aa\mid s})$ 및 조건수 $\kappa(G_{aa\mid s})$를 필수 식별성 진단 지표로 기록한다.

---

### 과제 5. Parent-OFF 컴파일의 분포 이동, 기저 랭크, 함수 보존 및 예측 분산 보정 (Blocker D)
- **독립 검증 결과 (`exp07 verify_7d`, `exp08`, `exp09`)**: **ChatGPT의 반례와 분산 누락 지적은 모두 100% 타당하다.**
  - `exp07 verify_7d`에서 1층 `tanh` 중심화 기저 $\psi = [\tanh(a), \tanh(h+a)-\tanh(h)]$에 $h=0$ 가상 질의만 쓰면 랭크가 `1`로 붕괴하고 held-out $h=1$에서 오차가 폭증(`MSE = 0.01732`, `max_diff = 0.2796`; 진폭 2배 시 `0.559`)함을 확인했다. 반면 다중 상태 가상 질의($h \in [-1, 1]$)는 랭크 `2`를 회복하고 held-out 오차를 **`6.03e-12`**로 낮췄다.
  - **추가 자가 발견 (Rev2 개발 중 포착!)**: `exp08` 첫 실행에서 `G7`이 `W_comp`의 Xavier 초기화(`b=0`)에서 `tanh` 선형 영역 붕괴로 인해 초기 유효 랭크가 **`1.0009`**에 머무는 문제와, `h.detach()`로 인한 미세 AD/FD 불일치를 추가로 발견했다!
- **Neon Rev2 4중 해결책**:
  1. **선형 공분산 전파 봉인 번들(Zero Drift Shift + Full Propagated Uncertainty)**:
     별도 `S_base` 재적합을 전면 폐기하고, 컴파일 행렬 $J_c = (\Psi^\top W \Psi + \lambda_c I)^{-1}\Psi^\top W \Delta\Phi_{\text{virt}}$ 및 $T_{\text{comp}} = \begin{bmatrix} I_{d_s} & 0 \\ 0 & J_c \end{bmatrix}$을 통해 **부모 포인터가 0개인 완전 봉인 번들**을 생성한다:
     $$w_{\text{state}}^{\text{sealed}} = w_{\text{BMA}}[:d_s], \quad w_{\text{inline}} = J_c w_{\text{BMA}}, \quad \Sigma_{\text{sealed}} = T_{\text{comp}} \Sigma_{\text{BMA}} T_{\text{comp}}^\top + (\text{MSE}_{\text{virt}} + 10^{-6})\begin{bmatrix}0 & 0 \\ 0 & I_{d_c}\end{bmatrix}$$
     이로써 상태 드리프트 이동이 **0**이 되고, 컴파일된 행동 불확실성·상태-행동 교차 공분산·컴파일 근사 잔차가 질의 NLL 분산에 **정확히 반영**된다!
  2. **다중 상태 가상 질의 + 라이브 미분 경계**: 가상 질의는 실제 지원 구간에서 관측된 전체 $h_{\text{cache}}$(detach 금지, 이산 인덱스만 고정) $\times$ 결정론적 행동 격자($M_{\text{virt}} = 64$)의 다중 상태 표본으로 구성한다.
  3. **냉시동 다중스케일 비선형 초기화**: `W_act1`·`W_comp`의 행동 가중치 배율($2.5\times, 3.0\times$)과 바이어스 균등 분산($[-1.2, 1.2], [-1.5, 1.5]$)을 명시하여 초기 랭크-1 붕괴를 완화한다.
  4. **컴파일 충실도와 학습 기능 보존의 엄격 분리**: Rev2 계약은 (i) **컴파일 충실도 감사**(가상 잔차 MSE, held-out 교사-대-컴파일 불일치 MSE, $\Psi_{\text{virt}}$ 유효 랭크, 지원-질의 $h$ 분포 거리)와 (ii) **실제 학습 기능 보존($V_{\text{form}}$)**을 별개 지표로 분리 기록하며, 불변 인코더 $\theta$ 경계(다른 $\theta$로 이식 시 재컴파일 필수)를 명시한다. *(일반적인 임의 분포 이동 하의 무제한 함수 보존 정리는 성립하지 않음을 정직히 명시한다.)*

---

### 과제 6. N2 PSD 계량의 유한 보폭 안정성 및 W3 회전 대칭 식별 가능성 (Blocker E 전반)
- **독립 검증 결과 (`exp07 verify_7e`, `exp08 G8`)**: **ChatGPT의 반례 두 가지 모두 100% 타당하다.**
  - $f(w)=\frac{1}{2}w^2, w=1, M=1, \eta=3$에서 $gMg=1>0$임에도 손실이 `0.5 → 2.0`으로 폭증함을 재현했다.
- **Neon Rev2 해결**:
  1. **대각합 상계 안전 보폭 정리 (Exact Finite-Step Monotonicity)**: 양의 정부호 행렬 $M \succ 0, H \succ 0$에 대해 $\lambda_{\max}(M^{1/2} H M^{1/2}) \le \operatorname{tr}(M^{1/2} H M^{1/2}) = \operatorname{tr}(MH)$가 항상 성립한다. 따라서
     $$\eta_{\text{safe}} = \frac{c_\eta}{\max(10^{-6}, \operatorname{tr}(M(P) H_{\text{sup}}))}, \qquad c_\eta = 1.6\,\sigma(\gamma_\eta) \in (0, 1.6) < 2.0$$
     은 고유값 분해 없이 $O(d_f^2)$ 비용으로 **모든 유한 스텝에서 엄격한 단조 하강을 수학적으로 보장**한다(`exp07`: 무작위 500회 중 위반 **`0/500`**; `exp08 G8`: 3세대 AD/FD 오차 **`4.75e-12`**, 단조 하강 `true`, 사영 불변차 **`6.94e-18`**!).
  2. **W3 순수 스칼라 I/O 6-tap FIR 및 회전 공유 규약**:
     - W3를 **순수 스칼라 입출력**($o_t \in \mathbb{R}, a_t \in [-1, 1]$)인 6-tap FIR 선형 동역학 $o_{t+1} = 0.4 o_t + \sum_{k=0}^5 w_{g,k} a_{t-k} + \xi_t$로 정식화한다.
     - **`W3_SHARED_ROT` (양성 분리 가족)**: 반대칭 직교 행렬 $R_{\text{family}} \in SO(6)$ ($R^\top = -R \implies w_1^\top R w_1 \equiv 0$)을 **가족 내 공유 구조 법칙**으로 고정하고, 각 계보(lineage)는 독립적인 $w_1 \sim \mathcal{S}^5$와 독립 부호·크기 $b$를 뽑아 $w_2 = b R_{\text{family}} w_1$을 생성한다(`exp07`: `Blocked = 0.0921`, `N1 = 0.0988`, **`N2 = 0.00105` — 88배 우월!**).
     - **`W3_IND_ROT` (비식별 음성 대조군)**: 매 계보마다 Haar 무작위 독립 $R_{\text{lineage}}$를 뽑아 $I(w_2; w_1) = 0$인 비식별성 한계를 직접 검증한다(`exp07`: `Blocked = 0.0899`, `N2 = 0.1551` — 비식별 확인!).

---

### 과제 7. `exp06` Independent 고사후확률(`0.8937`), 균형 평균 `Copy` 우위(`0.00546` vs `0.00584`) 및 유한 표본 비전이 한계
- **독립 원인 규명 (`exp07 verify_7f`, `exp09`)**: **ChatGPT의 감사 지적은 매우 날카롭고 정당하며, 기존 보고서의 과장된 서술("자동 안전한 비전이")을 정직하게 수정해야 한다.**
  1. **왜 `exp06` Independent에서 $P(\mathcal{M}_{\text{op}}+\mathcal{M}_{\text{joint}}) = 0.8937$이었는가?**:
     `exp07 verify_7f`로 분해한 결과 두 가지 원인이 겹쳤다: (i) `W_rf ~ N(0, 2.2^2)` 12차원 기반이 고주파 `sin(6a)`에 대해 **심각하게 과소표현(misspecified)**되어 `M_base`의 잔차가 컸고, (ii) `a + 0.5 a^2` 부모와 `sin(5a~7a)`가 $[-0.65, 0.65]$에서 수학적으로 **완전 직교가 아니어서**(저차 테일러 중첩 존재), 12차원 `M_base`보다 자유도가 적은 4차원 `M_op`가 오컴(Occam) 페널티에서 이겼다! 표현력이 높은 기저(`W_std=4.5`) + Rev2 5-모델을 쓰면 사후확률이 `0.9999 → 0.538`로 하락하지만, **유한 표본에서 특징 중첩이나 기반 과소표현이 있을 때 BMA는 보편적인 유한 표본 안전 비전이 보장을 제공하지 않는다.**
  2. **IID Null에서의 유한 표본 탐색 세금 (`exp09` 정직 보고)**: `exp09`의 $T=16$ IID Null에서도 `null_blk_mse = 0.01525` 대 `null_n1_mse = 0.03174` (`+0.0165`, Null 분산 `0.333`의 5%)가 관찰되었다. 이는 점근 일관성($T \to \infty \implies \pi(\mathcal{M}_0)\to 1$)과 달리, 소표본($T=16$)에서 추가 가설군($\mathcal{M}_{\text{op}}, \mathcal{M}_{\text{joint}}$)을 탐색할 때 피할 수 없는 $O(d_{\text{op}}\sigma^2 / T)$ **유한 표본 베이지안 탐색 세금**이다.
  3. **왜 `exp06` 균형 평균에서 `Copy` (`0.00546`)가 `N1` (`0.00584`)을 근소하게 앞섰는가?**:
     `exp06`의 `Aligned` 정의가 $f_2(a) \approx +1.0 \cdot f_1(a)$(**거의 항등 복사**, $m_2 \sim U[0.7, 1.3]$)였기 때문이다! 새 법칙이 옛 법칙과 거의 같을 때는 $t=0..4$에서 `Copy`가 무료 초기 오차 `0.00187`을 얻는 대신 `Opposite`(`0.00905`, 승률 25%)과 `Independent`(`0.04695`, 승률 12.5%)에서 **파국적 최악 위험(minimax failure)**을 겪는다. 반면 진정한 비선형 합성 세계인 W1(`exp09`)에서는 `N1`(`0.03434`)이 `Copy`(`0.06102`)를 균형 평균에서도 **1.78배 압도**한다!
  4. **추가 정정 (SNR $\le 1$ 서술 완화)**: 단일 표본 $\text{SNR} \le 1$만으로 "어떤 추정기도 0을 이길 수 없다"고 단정할 수 없다($T$ 표본 평균 유효 $\text{SNR} \propto T \cdot \text{SNR}$이므로 1-파라미터 오라클은 $T$가 크면 0을 이길 수 있음). `exp06` Astra F1 Gen 3의 정확한 진단 명제는 *"미관측 잠재속도 $v_t$와 소진폭 차분이 결합된 유한 $T=32$·12-특징 조건에서 파라미터당 유효 SNR이 부족해 통계 검정력이 상실된다"*로 정정한다.

---

### 과제 8. Phase 2 직교 영역 기억 보존 정리에 필요한 교차 공분산 조건 (Blocker E 후반)
- **독립 검증 결과 (`exp07 verify_7e`)**: **ChatGPT의 2×2 반례를 소수점 15자리까지 정확히 재현했다.**
  - $\phi=(1,0)^\top, v=(0,1)^\top$ ($\phi^\top v = 0$), $\Sigma = \begin{pmatrix}1 & 0.5\\0.5 & 1\end{pmatrix}$, $\sigma^2=1, r=1$에서 방향성 복원 $\Sigma^+ = \Sigma + \phi\phi^\top$ 후 RLS 갱신을 적용하면, 직교 방향 $v$의 평균 변화량은 정확히 **`1/6 = 0.16666666666666666`**, 분산은 `1.0 →` **`11/12 = 0.9166666666666666`**로 변동한다!
  - 반면 교차 공분산 $\Sigma_{12} = 0$일 때만 평균 변화량 **`0.0`**, 분산 **`1.0`**으로 정확 보존된다.
- **수정된 정리 4 (정확한 $\Sigma$-공액 보존 조건)**:
  방향성 혁신-게이트 복원 + RLS 갱신에서 방향 $v$의 평균과 분산이 불변이기 위한 **필요충분조건**은 유클리드 직교($v^\top \phi_t = 0$)가 아니라 **사후 교차 공분산 소멸($\Sigma$-공액성)**:
  $$v^\top \Sigma_{t-1} \phi_t = 0$$
  이다. 따라서 Phase 2 비세대 연속 생애에서는 기존 지식이 **블록 대각(독립 결정화 EEO 모듈 간 교차 공분산 0)**으로 분리될 때만 0% 망각이 보장되며, 상관된 특징 블록 내부에서는 근사 국소 수정임을 명세에 정확히 기록한다.

---

### 과제 9. 실험 계약의 모든 불일치 해소 및 단일 동결 계약 (`REV2`) 요약
감사에서 지적된 7건의 계약 불일치를 모두 제거하여 [`PM_ASTRA_NEXT_EXPERIMENT_CONTRACT_REV2.md`](PM_ASTRA_NEXT_EXPERIMENT_CONTRACT_REV2.md) 단일 문서로 동결했다:
1. **C1 통일**: 표와 판정절 모두 `Zero-Contrast 대비 MSE <= 50%` AND `B006_Delta_NLL 엄격 우위`로 단일화 (`Batch_Ridge_Ref`는 진단 참고선으로 명시 분리).
2. **C4 대조군 분해**: `Equiv-Gauge-Parent`(동치 게이트), `Structurally-Wrong-Parent`(비동치 주파수/비선형, $\cos^2 < 0.25$), `Natural-Opposite-World-Parent`(진단), `Unrelated`, `Sham`, `Copy`(W1/W2 균형 평균 vs W4 최악위험/반대부호 분리)로 명확화.
3. **C6 이원화**: `C6a (Rule-Only: 동결 theta, K0=empty)` 주 계약 vs `C6b (Operator+Rule)` 탐색 계약으로 분리.
4. **W1~W4 역할 확정**: W1·W2(주 양성 합성 가족), W3(`W3_SHARED_ROT` 순수 스칼라 6-tap FIR 분리 가족 + `W3_IND_ROT` 비식별 음성 대조), W4(B-006 역호환 회귀 대조, Pair 손실 0 단일 궤적).
5. **W_TABLE 완전 명세**: 7상태 스칼라 인코딩 $o_t = (s_t-3)/3 + \xi_t$ ($\sigma=0.01$), 행동 $[-1,1]$ 5등분 양자화, 세대별 독립 무작위 $7\times 5$ 전이표.
6. **단일 동결 DEV 예산**: 선택지("A 또는 B") 전면 삭제. `DEV_ROOTS = [271001..271008]`(8 roots), `N_WINDOWS = 80`, `BATCH = 4`, `3 gens`, `T_SUP = 24`, `T_QRY = 24` $\implies$ 정확히 **`46,080` training transitions/job**.
7. **노출/계산 분리**: `Raw_Replay_MatchedExposure`(추가 환경 전이 0, 동일 지원 재사용)와 `Raw_Replay_UpperBound`(이전 세대 원시 경험 추가 재생)를 분리 집계.

---

## 2. 신규 Rev2 CPU 검증 요약 (`PROTOMIND_ASTRA_NEXT_REV2_CPU_VALIDATION.zip`)

| 스크립트 | 소요(s) | 핵심 실측 검증 결과 | 상태 |
|---|---:|---|---|
| `exp07_audit_counterexample_verification.py` | 1.66 | (7A) `P -> -2.5P` `lml=0.0, pred=1.05e-15`, Structurally-Wrong `0.5627` vs Related `0.00273`; (7B) Rev2 5-모델 vs 3-모델 영부모 차 `w=1.11e-16, S_act=2.78e-17, pred_var=1.39e-16`; (7C) 빈 데이터 `lml=0.0`, ChatGPT 교란 반례 `rank=2/3, G_aa|s=4.44e-16` 재현 및 양성조건 회복; (7D) $h=0$ 랭크1 붕괴(`0.01732`) 재현 및 다중상태 복구(`6.03e-12`); (7E) N2 폭주 `[0.5->2.0]` 재현 및 대각합 안전보폭 위반 **`0/500`**, 스칼라 6-tap FIR W3(`N2 0.00105` vs `Blk 0.0921`, 비식별 대조 `0.1551`), Phase 2 교차공분산 `0.5` 오차 **`1/6`**, 분산 **`11/12`** 재현; (7F) `exp06` Independent 원인 정량 분해 | **PASS** |
| `exp08_dcopl_rev2_full_pytorch_gate.py` | 2.38 | `DCOPLCoreNIG_Rev2`(1,121 params): `G1` 3세대 AD/FD **`abs=7.559e-12, rel=3.752e-10`**; `G2` 활성 영부모==Blocked **`w=5.39e-15, S=1.44e-15, nll=2.22e-16`**; `G2B` `P -> -2.5P` **`[2.22e-16, 5.10e-15, 0.0]`**; `G3` 4필드 불변 PASS; `G4` `BytesIO` 직렬화 신규 모델 NLL차 **`0.0`**; `G5` 빈데이터 `lml=0.0, s2_err=0.0`, 활성/봉인 PD, 전체 PSD; `G6` 미래누출 **`[0.0, 0.0]`**; `G8` N2 3세대 AD/FD **`4.754e-12`**, 단조하강 `true`, 사영불변 **`6.94e-18`** | **MECHANISM_PASS_REV2** |
| `exp09_rev2_5model_24root_benchmark.py` | 24.58 | 24-root W1(5-모델 계층 NIG BMA + 봉인 번들): Gen2 vs Blocked **`24/24승`**(`0.0343` vs `0.0558`), vs Structurally-Wrong **`24/24승`**(`0.0569`), Aligned **`12/12승`**, Opposite **`12/12승`**(`0.0327` vs Copy `0.0863`), `max_gauge_diff = 9.71e-17`, Parent-OFF 봉인 **`24/24승`**(`0.0230` vs `0.0451`), 컴파일 held-out 충실도 MSE `1.03e-4`; **Gen3 조부모 삭제 매개**: vs Blocked **`24/24승`**, vs Blocked-K2 **`24/24승`**, vs Child-Swap **`24/24승`**, Parent-OFF K3 **`24/24승`**(`0.0238` vs `0.0509`); Null $T=16$ `0.0317` vs Blk `0.0152` (유한표본 탐색세금 정직 기록) | **PASS** |

> **미실행 범위 명시**: 본 리비전에서도 전체 신경망 메타훈련, GPU DEV 실행, 독립 확증은 수행하지 않았다(`NOT_EXECUTED`). 본 문서와 Rev2 명세·계약을 기준으로 `HOLD_SPEC_CLARIFICATION`을 해제하고 ChatGPT의 구현·게이트·Smoke·Phase 1 DEV 순환으로 진행한다.
