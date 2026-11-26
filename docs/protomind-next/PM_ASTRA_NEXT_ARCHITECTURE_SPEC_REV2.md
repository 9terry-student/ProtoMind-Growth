# PM-ASTRA-NEXT 차세대 아키텍처 기술 명세 (Rev 2 — 독립 감사 반영 동결판)

- **문서 ID**: `PM_ASTRA_NEXT_ARCHITECTURE_SPEC_REV2.md`
- **선행 원본**: `PM_ASTRA_NEXT_ARCHITECTURE_SPEC.md` (무변경 보존) · 감사 기준: `PM_ASTRA_NEXT_INDEPENDENT_AUDIT_20261127_KO.md` (`4703e20c`)
- **설계 출처**: `EXTERNAL_RESEARCH_AGENT (Codex Neon)` (`HUMAN_SPECIFIED_PRIOR` 명시)
- **상태**: `THEORY_PROPOSED` / `MECHANISM_PASS_REV2 (CPU FP64 Gate G1–G8)` / `FULL_DEV NOT_EXECUTED` / `CONFIRMATION NOT_EXECUTED`

---

## 0. Rev 2 주요 수정 사항 (Blocker A–E 해소 요약)

1. **5-모델 계층적 사전확률 NIG BMA (`Blocker B` 해결)**: Blocked 및 Gen 1(`parent_active=False`)은 **3-모델 기반 BMA** $(\frac{1}{3}, \frac{1}{3}, \frac{1}{3})$, Parent-Enabled(`parent_active=True`)는 **5-모델 계층 BMA** $(\frac{1}{6}, \frac{1}{3}, \frac{1}{6}, \frac{1}{6}, \frac{1}{6})$를 사용한다. 이로써 `use_parent=True`의 명시적 영(0) 부모와 `use_parent=False`(`Blocked`)가 수학적으로 **정확히 동치**($<10^{-14}$)가 된다.
2. **정확 NIG 일관성 (`Blocker C` 해결)**: 유효 사전정밀도 $\tilde{\lambda}_{m,j} = \lambda_{m,j} + \epsilon_{\text{chol}}$를 $A_m$과 $\log\det \tilde{\Lambda}_{0,m}$에 동일 적용, $\text{SSE}_m = \max(0, y_{\text{sq}} - w_m^\top g_m)$(`min=0.0`)으로 $\log p(\varnothing) \equiv 0.0$ 보장, $a_0 = 1.5 + \mathrm{softplus}(\text{raw\_a0}) > 1.5$로 클램프 없는 정확한 사후분산 $\hat{\sigma}_m^2 = b_{n,m}/(a_n - 1)$ 보장.
3. **선형 공분산 전파 Parent-OFF 봉인 번들 (`Blocker D` 해결)**: 별도 `S_base` 재적합을 폐기하고, 정확한 선형 컴파일 사상 $T_{\text{comp}}$으로 `(w_state_sealed, w_inline, s_rms, Sigma_sealed, sigma2_sealed)`를 봉인하여 드리프트 이동 0 + 행동 불확실성·교차 공분산·컴파일 잔차의 완전한 전파를 달성. 다중 상태 가상 질의(라이브 `h_cache`, detach 금지) + 냉시동 다중스케일 비선형 초기화 명시.
4. **N2 대각합 상계 유한 보폭 안전식 (`Blocker E` 해결)**: $\eta_{\text{safe}} = c_\eta / \operatorname{tr}(M(P) H_{\text{sup}})$ ($c_\eta \in (0, 1.6) < 2.0$)로 모든 유한 스텝에서 엄격한 단조 하강을 보장하며, 정확 단위 정규화 $P/\|P\|_2$로 사영 게이지 불변성 $M(-cP) \equiv M(P)$ 확보.
5. **Phase 2 정확 보존 조건 정정 (`Blocker E` 해결)**: 유클리드 직교($v^\top\phi=0$)가 아닌 **$\Sigma$-공액 조건($v^\top \Sigma_{t-1} \phi_t = 0$)**을 필요충분조건으로 명문화.

---

## 1. 주 후보 N1: `DCOPLCoreNIG_Rev2` 정밀 명세

### 1.1 차원 및 느린 파라미터 $\theta$ (Cold Start, 사전학습 0)

| 구성요소 | 기본(DEV) 차원 | 게이트(Gate) 차원 | 초기화 규약 (Cold Start 다중스케일 비선형 스팬) |
|---|---:|---:|---|
| `gru` (`GRUCell(2, d_h)`) | $d_h = 16$ | $d_h = 12$ | PyTorch 기본 균일 초기화 |
| `W_state` (`Linear(d_h, d_s-1)`) | $d_s = 6$ | $d_s = 6$ | Xavier uniform, bias `0` |
| `W_act1` (`Linear(d_h+1, d_a)`) | $d_a = 12$ | $d_a = 10$ | Xavier uniform 후 **행동 열 `[:, -1]`에 `2.5` 배율**, bias `Uniform[-1.2, 1.2]` |
| `W_act2` (`Linear(d_a, d_a)`) | $d_a = 12$ | $d_a = 10$ | Xavier uniform, bias `0` |
| `W_comp` (`Linear(d_h+1, d_c)`) | $d_c = 20$ | $d_c = 16$ | Xavier uniform 후 **행동 열 `[:, -1]`에 `3.0` 배율**, bias `Uniform[-1.5, 1.5]` |
| `d_op` (연산자 폐포) | $4$ | $4$ | 고정 영역 무관 폐포 $\mathcal{B}_4$ ($D = d_s + d_a + 4 = 22$ / Gate $20$) |
| NIG 초모수 (6 스칼라) | $6$ | $6$ | `raw_a0=0.0`, `log_b0=ln(0.05)`, `log_a_s=ln(0.2)`, `log_a_b=ln(1.5)`, `log_a_bt=ln(8.0)`, `log_a_op=ln(0.5)` |
| **총 느린 파라미터** | **1,783** | **1,121** | **전원 무작위 Cold Start** |

- **초모수 제약 변환 (매 순전파)**:
  $$a_0 = 1.5 + \mathrm{softplus}(\text{raw\_a0}) > 1.5, \qquad b_0 = \exp(\mathrm{clamp}(\text{log\_b0}, -11.5, 2.3))$$
  $$\alpha_{\bullet} = \exp(\mathrm{clamp}(\text{log\_}\alpha_{\bullet}, -6.9, 6.9)) \in [10^{-3}, 10^3] \quad (\bullet \in \{s, b, bt, \text{op}\})$$
- **유효 Cholesky 지터**: $\epsilon_{\text{chol}} = 10^{-8}$ (FP64) / $10^{-6}$ (FP32).

### 1.2 특징 구성 및 대수 폐포 $\mathcal{B}_4$
1. **감각 이력**: $h_t = \mathrm{GRU}_\theta([o_t, a_{t-1}], h_{t-1})$ ($h_0 = 0, a_0 = 0$).
2. **상태 드리프트**: $\phi_s(h_t) = [1,\; \tanh(W_{\text{state}} h_t + b_{\text{state}})]^\top \in \mathbb{R}^{d_s}$.
3. **행동 중심화 기저**: $\phi_a(h_t, a_t) = \tilde{f}_a(h_t, a_t) - \tilde{f}_a(h_t, 0) \in \mathbb{R}^{d_a}$, $\tilde{f}_a(h,a)=\tanh(W_{\text{act2}}\tanh(W_{\text{act1}}[h,a]+b_{\text{act1}})+b_{\text{act2}})$. *(주의: $\phi_a(h,0)\equiv 0$은 상수 오프셋만 제거하며 인과 식별은 외생성·양성조건·슈어보수 $G_{aa\mid s}\succ 0$에 의존한다.)*
4. **컴파일 원시 기저**: $\psi_c(h_t, a_t) = \tanh(W_{\text{comp}}[h_t, a_t] + b_{\text{comp}}) - \tanh(W_{\text{comp}}[h_t, 0] + b_{\text{comp}}) \in \mathbb{R}^{d_c}$.
5. **부모 연산자 폐포 (`parent_active = use_parent and (parent_bundle is not None)`)**:
   - `parent_active == True`이면:
     $$u_t = \frac{\langle w_{\text{inline}}^{(P)},\; \psi_c(h_t, a_t) \rangle}{s_{\text{rms}}^{(P)}}, \qquad \tilde{u}_t = 3\tanh\!\left(\frac{u_t}{3}\right), \qquad \phi_{\text{op}}(h_t, a_t) = \begin{bmatrix}\tilde{u}_t \\ \tanh(2\tilde{u}_t) \\ \tilde{u}_t^2 \\ \tilde{u}_t a_t\end{bmatrix} \in \mathbb{R}^4$$
   - `parent_active == False`이면 $\phi_{\text{op}} \equiv \mathbf{0}_4$.
   - 결합: $\Phi_t = [\phi_s(h_t);\; \phi_a(h_t, a_t);\; \phi_{\text{op}}(h_t, a_t)] \in \mathbb{R}^D$.

### 1.3 $O(D^2)$ 빠른 충분통계량 및 3/5-모델 계층적 NIG BMA
세대 시작 시 $\mathcal{S}_0 = (G_{xx}=0_{D\times D},\; g_{xy}=0_D,\; y_{\text{sq}}=0,\; n=0)$. 실제 관측 $o_{t+1}$ 도착 후:
$$G_{xx} \leftarrow G_{xx} + \Phi_t \Phi_t^\top, \qquad g_{xy} \leftarrow g_{xy} + o_{t+1}\Phi_t, \qquad y_{\text{sq}} \leftarrow y_{\text{sq}} + o_{t+1}^2, \qquad n \leftarrow n + 1$$

#### 5개 부분모형 및 계층적 사전확률 $p_{\text{prior}}(\mathcal{M}_m)$

| 모형 $m$ | 활성 인덱스 $I_m$ | 대각 사전정밀도 $\boldsymbol{\lambda}_m$ | `parent_active=False` (Blocked / Gen 1) | `parent_active=True` (Gen 2 / 3) |
|---|---|---|---|---|
| $\mathcal{M}_0$ (Null/Drift) | $[0 \dots d_s-1]$ | $\alpha_s \mathbf{1}_{d_s}$ | $1/3$ | $1/6$ |
| $\mathcal{M}_{\text{base,loose}}$ | $[0 \dots d_s+d_a-1]$ | $[\alpha_s \mathbf{1}_{d_s},\; \alpha_b \mathbf{1}_{d_a}]$ | $1/3$ | $1/3$ |
| $\mathcal{M}_{\text{base,tight}}$ | $[0 \dots d_s+d_a-1]$ | $[\alpha_s \mathbf{1}_{d_s},\; \alpha_{bt} \mathbf{1}_{d_a}]$ | $1/3$ | $1/6$ |
| $\mathcal{M}_{\text{op}}$ (Lifted Core) | $[0 \dots d_s-1] \cup [d_s+d_a \dots D-1]$ | $[\alpha_s \mathbf{1}_{d_s},\; \alpha_{\text{op}} \mathbf{1}_4]$ | *(미포함)* | $1/6$ |
| $\mathcal{M}_{\text{joint}}$ (Residual) | $[0 \dots D-1]$ | $[\alpha_s \mathbf{1}_{d_s},\; \alpha_{bt} \mathbf{1}_{d_a},\; \alpha_{\text{op}} \mathbf{1}_4]$ | *(미포함)* | $1/6$ |

각 모형 $m$에 대해 일관 유효 정밀도 $\tilde{\boldsymbol{\lambda}}_m = \boldsymbol{\lambda}_m + \epsilon_{\text{chol}} \mathbf{1}_{k_m}$를 사용하여:
$$A_m = \mathrm{diag}(\tilde{\boldsymbol{\lambda}}_m) + (G_{xx})_{I_m, I_m} = L_m L_m^\top, \qquad w_m^* = A_m^{-1} (g_{xy})_{I_m}, \qquad A_m^{-1} = (L_m^{-1})^\top L_m^{-1}$$
$$\text{SSE}_m = \max\!\big(0.0,\;\; y_{\text{sq}} - \langle w_m^*, (g_{xy})_{I_m} \rangle\big), \qquad a_n = a_0 + \frac{n}{2}, \qquad b_{n,m} = b_0 + \frac{1}{2}\text{SSE}_m, \qquad \hat{\sigma}_m^2 = \frac{b_{n,m}}{a_n - 1}$$
$$\log p(y_{1:n}\mid \mathcal{M}_m) = \frac{1}{2}\!\left(\sum_{j=1}^{k_m}\log \tilde{\lambda}_{m,j} - 2\sum_{j=1}^{k_m}\log (L_m)_{jj}\right) + a_0\log b_0 - a_n\log b_{n,m} + \log\Gamma(a_n) - \log\Gamma(a_0) - \frac{n}{2}\log(2\pi)$$
임베딩 $P_m \in \{0,1\}^{D \times k_m}$로 $\tilde{w}_m = P_m w_m^*$, $\tilde{\Sigma}_m = P_m (\hat{\sigma}_m^2 A_m^{-1}) P_m^\top$를 구성한 뒤:
$$\pi_m = \mathrm{softmax}_m\big(\log p_{\text{prior}}(\mathcal{M}_m) + \log p(y_{1:n}\mid \mathcal{M}_m)\big)$$
$$w_{\text{BMA}} = \sum_m \pi_m \tilde{w}_m, \qquad \Sigma_{\text{BMA}} = \frac{1}{2}(\tilde{\Sigma}_{\text{tot}} + \tilde{\Sigma}_{\text{tot}}^\top), \qquad \tilde{\Sigma}_{\text{tot}} = \sum_m \pi_m\big(\tilde{\Sigma}_m + (\tilde{w}_m - w_{\text{BMA}})(\tilde{w}_m - w_{\text{BMA}})^\top\big), \qquad \hat{\sigma}^2_{\text{BMA}} = \sum_m \pi_m \hat{\sigma}_m^2$$

> **수학적 보장**: (1) $n=0 \implies \log p(\varnothing\mid\mathcal{M}_m) \equiv 0.0$ 및 $\hat{\sigma}_m^2 \equiv b_0/(a_0-1)$, (2) $\phi_{\text{op}}\equiv 0 \implies$ 5-모델 BMA $\equiv$ 3-모델 Blocked BMA(활성 블록·예측 분산·봉인 번들 $<10^{-14}$), (3) $\mathcal{O}_P \mapsto -c\mathcal{O}_P$ ($c\neq 0$) $\implies$ 정확 사영 불변($<10^{-14}$).

### 1.4 선형 공분산 전파 Parent-OFF 봉인 컴파일 (0 환경 상호작용)
지원 단계 종료 시 실제 관찰된 **라이브(미분 그래프 보존) 은닉상태 집합** $\{h_1, \dots, h_{T_{\text{sup}}}\}$에서 결정론적 균등 간격 인덱스 $j_i = \lfloor i \cdot T_{\text{sup}} / M_h \rfloor$로 $M_h = \min(8, T_{\text{sup}})$개 상태를 뽑고, 결정론적 행동 격자 $a \in \mathrm{linspace}(-0.90, 0.90, M_a)$ ($M_a = 8$, 총 $M_{\text{virt}} = M_h M_a = 64$개 다중 상태 가상 점)을 구성한다.

각 가상 점 $i = 1, \dots, M_{\text{virt}}$에서 $\Delta\Phi^{(i)} = \Phi(h^{(i)}, a^{(i)}; \mathcal{O}_P) - \Phi(h^{(i)}, 0; \mathcal{O}_P)$ 행렬 $\Delta\Phi \in \mathbb{R}^{M_{\text{virt}}\times D}$와 $\Psi \in \mathbb{R}^{M_{\text{virt}}\times d_c}$ ($\Psi_{i,:} = \psi_c(h^{(i)}, a^{(i)})^\top$)를 만들고:
$$v^{(i)} = \hat{\sigma}^2_{\text{BMA}} + \max\!\big(0,\; (\Delta\Phi^{(i)})^\top \Sigma_{\text{BMA}} \Delta\Phi^{(i)}\big), \qquad \omega^{(i)} = \frac{(v^{(i)} + 10^{-4})^{-1}}{\frac{1}{M_{\text{virt}}}\sum_j (v^{(j)} + 10^{-4})^{-1}}$$
$$J_c = \big(\Psi^\top \mathrm{diag}(\boldsymbol{\omega}) \Psi + \lambda_c I_{d_c}\big)^{-1} \Psi^\top \mathrm{diag}(\boldsymbol{\omega}) \Delta\Phi \in \mathbb{R}^{d_c \times D} \qquad (\lambda_c = 10^{-2})$$
$$w_{\text{state}}^{\text{sealed}} = w_{\text{BMA}}[:d_s], \qquad w_{\text{inline}} = J_c w_{\text{BMA}}, \qquad \text{MSE}_{\text{virt}} = \frac{1}{M_{\text{virt}}}\|\Psi w_{\text{inline}} - \Delta\Phi w_{\text{BMA}}\|_2^2$$
$$s_{\text{rms}} = \sqrt{\frac{1}{M_{\text{virt}}}\|\Psi w_{\text{inline}}\|_2^2 + 10^{-4}}, \qquad T_{\text{comp}} = \begin{bmatrix} I_{d_s} & \mathbf{0}_{d_s \times (D-d_s)} \\ & J_c \end{bmatrix} \in \mathbb{R}^{(d_s+d_c)\times D}$$
$$\Sigma_{\text{sealed}} = \frac{1}{2}\big(T_{\text{comp}}\Sigma_{\text{BMA}}T_{\text{comp}}^\top + (T_{\text{comp}}\Sigma_{\text{BMA}}T_{\text{comp}}^\top)^\top\big) + (\text{MSE}_{\text{virt}} + 10^{-6})\begin{bmatrix}\mathbf{0}_{d_s\times d_s} & 0 \\ 0 & I_{d_c}\end{bmatrix}$$

- **부모 포인터 완전 절단**: 반환되는 **봉인 번들** $\mathcal{B}_k = (w_{\text{state}}^{\text{sealed}}, w_{\text{inline}}, s_{\text{rms}}, \Sigma_{\text{sealed}}, \hat{\sigma}^2_{\text{BMA}})$는 순수 텐서 5개만으로 구성되며, 부모 $\mathcal{O}_P$ 및 지원 상태 $\mathcal{S}$를 전혀 참조하지 않는다.
- **불변 인코더 경계**: $\mathcal{B}_k$는 생성 시점의 느린 인코더 $\theta$와 결합된 좌표계에서만 유효하다. $\theta$가 변경된 후 과거 $\mathcal{B}_k$를 재사용하려면 재컴파일 또는 동결 $\theta$가 필수다.

### 1.5 Parent-OFF 질의 예측 ($g_{\text{read}} = 0$)
질의 시작 시 $h_0=0, a_0=0$. 빠른 상태 $\mathcal{S}$는 접근조차 하지 않으며 오직 봉인 번들 $\mathcal{B}_k$만 사용한다:
$$\mathbf{z}_t = \begin{bmatrix}\phi_s(h_t) \\ \psi_c(h_t, a_t)\end{bmatrix} \in \mathbb{R}^{d_s + d_c}, \qquad \mathbf{w}_{\text{joint}} = \begin{bmatrix}w_{\text{state}}^{\text{sealed}} \\ w_{\text{inline}}\end{bmatrix}$$
$$\mu_t = \langle \mathbf{w}_{\text{joint}}, \mathbf{z}_t \rangle, \qquad \sigma_t^2 = \hat{\sigma}^2_{\text{sealed}} + \max\!\big(0,\; \mathbf{z}_t^\top \Sigma_{\text{sealed}} \mathbf{z}_t\big), \qquad \ell_{\text{NLL}, t} = \frac{1}{2}\!\left(\log(2\pi\sigma_t^2) + \frac{(o_{t+1}-\mu_t)^2}{\sigma_t^2}\right)$$
행동 대비 예측: $\hat{\Delta}(h_t; a, a') = \langle w_{\text{inline}}, \psi_c(h_t, a) - \psi_c(h_t, a') \rangle$.
*(합성 비교군 `N1_Compositional` ($g_{\text{read}}=1$)에서만 $\mu_t = \langle w_{\text{BMA}}, \Phi_t\rangle$, $\sigma_t^2 = \hat{\sigma}^2_{\text{BMA}} + \Phi_t^\top \Sigma_{\text{BMA}}\Phi_t$를 별도 기록한다.)*

---

## 2. 병렬 후보 N2: `SRPGMCore_Rev2` 정밀 명세 (유한 보폭 단조 하강 보장)

- **느린 파라미터**: 감각 `GRU(2, d_h)` ($d_h=16$), 상태 드리프트 `W_state` ($d_s=6$), 행동 특징 $\phi_f(h_t, a_t) \in \mathbb{R}^{d_f}$ ($d_f=12$, $a=0$ 중심화 + 냉시동 다중스케일 초기화), PSD 계량 생성기 $W_{\text{met}} \in \mathbb{R}^{(d_f \cdot r)\times d_f}$ ($r=2$), 스칼라 `raw_eps_m`, `raw_c_eta`, `log_lam`, `log_sigma2_obs`.
- **정확 사영 불변 PSD 계량 $M(P)$**:
  - 부모 $P \in \mathbb{R}^{d_f}$가 없거나 $\|P\|_2 < 10^{-12}$이면 $M = I_{d_f}$.
  - 그렇지 않으면 정확 단위 벡터 $\hat{p} = P / \|P\|_2$에 대해:
    $$L(P) = \mathrm{reshape}(W_{\text{met}} \hat{p},\; (d_f, r)), \qquad M(P) = \big(0.05 + \mathrm{softplus}(\text{raw\_eps\_m})\big) I_{d_f} + \frac{1}{r} L(P) L(P)^\top \succ 0$$
    $\implies$ 임의의 $c \neq 0$에 대해 $M(-cP) \equiv M(P)$ (정확 사영 불변).
- **대각합 상계 안전 유한 보폭 내부 적응 (정확 단조 하강 정리)**:
  지원 구간 $T_{\text{sup}}$의 특징 행렬 $\Phi_{\text{sup}} \in \mathbb{R}^{T_{\text{sup}} \times (d_s + d_f)}$에서 상태-행동 결합 블록 $w = [w_s; w_f]$, 블록 대각 계량 $\tilde{M}(P) = \mathrm{blockdiag}(I_{d_s}, M(P))$, 정규화 헤시안 $H = \frac{1}{T_{\text{sup}}}\Phi_{\text{sup}}^\top \Phi_{\text{sup}} + \lambda I$, $b = \frac{1}{T_{\text{sup}}}\Phi_{\text{sup}}^\top \mathbf{y}$를 구성하고:
  $$c_\eta = 1.6\,\sigma(\text{raw\_c\_eta}) \in (0, 1.6) < 2.0, \qquad \eta_{\text{safe}} = \frac{c_\eta}{\max(10^{-6},\; \operatorname{tr}(\tilde{M}(P) H))}$$
  $w^{(0)} = \mathbf{0}$에서 $K_{\text{inner}} = 3$회 배치 전처리 경사 스텝을 실행한다:
  $$w^{(k)} = w^{(k-1)} - \eta_{\text{safe}}\, \tilde{M}(P)\big(H w^{(k-1)} - b\big), \qquad k = 1, 2, 3$$
  **정리**: $\lambda_{\max}(\tilde{M}^{1/2} H \tilde{M}^{1/2}) \le \operatorname{tr}(\tilde{M} H)$이므로 $\eta_{\text{safe}} < 2 / \lambda_{\max}$가 항상 성립하여 매 스텝 이차 손실의 **엄격 단조 감소**가 보장된다. 다음 세대 부모는 $P_{\text{next}} = w_f^{(3)}$(부모 포인터 0).

---

## 3. Phase 2 비세대 연속 생애 정정 명세 ($\Sigma$-공액 보존 조건)

Phase 2(비세대 연속 생애, 현재 `NOT_EXECUTED`)에서 방향성 혁신-게이트 복원($z_t = r_t^2/s_t > \tau_{\text{alarm}} \implies \Sigma^+ = \Sigma + \beta \hat{\Phi}_t \hat{\Phi}_t^\top$) 후 RLS 갱신 시:
- **정확 무망각 필요충분조건**: 직교 방향 $v \perp \Phi_t$의 평균 및 분산이 불변이기 위해서는 반드시 **사후 교차 공분산이 0($v^\top \Sigma_{t-1} \Phi_t = 0$)**이어야 한다.
- 따라서 Phase 2는 서로 다른 영역의 결정화된 EEO 모듈을 **블록 대각 공분산(모듈 간 교차 공분산 0)**으로 유지할 때만 정확 보존을 주장하며, 동일 블록 내 상관 특징에서는 근사 국소 수정으로 명시한다.
- 능동 탐구(P08) 시에는 양성 조건($\operatorname{Var}(a_t \mid h_t) > 0$) 보존을 위해 최소 $\epsilon_{\text{exp}} = 0.20$ 확률의 균등 무작위 탐색 혼합을 의무화한다.

---

## 4. 전체 구현용 정확 의사코드 (N1 `DCOPLCoreNIG_Rev2`)

```text
Initialize slow theta (Cold Start multi-scale nonlinear init per §1.1); AdamW(theta, lr=1e-3, wd=1e-4).
For each meta-training window (batch of B independent lineages):
    parent_bundle = None
    window_losses = []
    For gen in [1, 2, 3]:
        S = init_fast_state(D)           # G_xx=0, g_xy=0, y_sq=0, n=0
        parent_active = (arm != BLOCKED) and (parent_bundle is not None)
        # --- Support Phase (T_sup = 24 factual transitions; NO Pair forks!) ---
        Reset env to support episode; h = 0; a_prev = 0; h_cache = []
        For t = 1 .. T_sup:
            h = GRU_theta([o_t, a_prev], h)
            h_cache.append(h)            # KEEP IN AUTOGRAD GRAPH (no hidden detach!)
            a_t = sample_exogenous_action()  # stop-gradient, satisfies positivity!
            o_next = env.step(a_t)           # stop-gradient
            phi = build_phi(h, a_t, parent_bundle, use_parent=parent_active)
            S = update_fast_state(S, phi, o_next)
            o_t, a_prev = o_next, a_t

        # --- Deterministic Multi-State Virtual Probes (0 env calls; indices fixed, h live) ---
        h_idx = deterministic_spaced_indices(T_sup, M_h=min(8, T_sup))
        a_grid = linspace(-0.90, 0.90, M_a=8)
        virtual_h, virtual_a = cartesian_product([h_cache[j] for j in h_idx], a_grid)  # M_virt = 64

        # --- Linear Covariance-Propagated Parent-OFF Sealing ---
        child_bundle = compile_sealed_child(S, parent_bundle, use_parent=parent_active,
                                            virtual_h=virtual_h, virtual_a=virtual_a)
        # child_bundle = (w_state_sealed, w_inline, s_rms, Sigma_sealed, sigma2_sealed): ZERO parent ref!

        # --- Query Phase (T_qry = 24 transitions; S NOT ACCESSED; Parent-OFF g_read=0) ---
        Reset env to independent query episode; h = 0; a_prev = 0
        q_nll = predict_query_nll_sealed(child_bundle, query_stream)
        window_losses.append(q_nll)

        # --- Generation Advance (Grandparent automatically discarded!) ---
        parent_bundle = detach_bundle(child_bundle) if (arm == CUT) else child_bundle

    loss = mean(window_losses)
    AdamW.zero_grad(); loss.backward(); clip_grad_norm_(theta, 5.0); AdamW.step()
```

---

## 5. 구현 전 필수 CPU FP64 강화 메커니즘 게이트 (G1–G8)

전체 구현 코드는 Smoke/DEV 실행 전에 아래 **8대 FP64 CPU 게이트**를 100% 통과해야 한다 (참조 구현 `exp08_dcopl_rev2_full_pytorch_gate.py`에서 전 항목 `MECHANISM_PASS_REV2` 실증 완료):

| 게이트 ID | 검증 대상 (Rev2 강화 범위) | 합격 기준 | `exp08` 참조 실측치 |
|---|---|---|---|
| **`G1_AD_FD`** | N1 3세대 전체 창 무작위 단위방향 AD vs 중앙차분 FD ($\epsilon=10^{-5}$) | `abs < 1e-9` AND `rel < 1e-7` | `abs=7.56e-12`, `rel=3.75e-10` |
| **`G2_ZERO_PARENT_EXACT`** | **`use_parent=True` + 명시적 `w_inline=0` == `use_parent=False` (`Blocked`)** + 활성 비영 부모 효과 | `w, Sigma_sealed, NLL` 차 `< 1e-13`; 비영 부모 `> 1e-4` | `w=5.39e-15`, `S=1.44e-15`, `nll=2.22e-16` |
| **`G2B_SIGN_GAUGE_EQUIV`** | **사영 게이지 동치**: `P -> -2.5 * P` (`s_rms -> 2.5 * s_rms`) | `bma_pi, w_inline, NLL` 차 `< 1e-13` | `[2.22e-16, 5.10e-15, 0.0]` |
| **`G3_FULL_4FIELD_IMMUT`** | 질의 전후 빠른 상태 **4개 필드(`G_xx, g_xy, y_sq, n_obs`) 전부** 불변 | 최대 절대차 `= 0.0` | `PASS (0.0)` |
| **`G4_SERIALIZED_ISO`** | **`io.BytesIO` 실제 직렬화/역직렬화** 후 신규 모델 인스턴스(부모 인자·지원 상태 0)에서 전체 질의 NLL 및 행동 효과 재현 | `= 0.0` (FP64) / `< 1e-6` (FP32) | `0.0` |
| **`G5_PD_PSD_EMPTY_EXACT`** | 빈 데이터 `log p(empty) == 0.0` & 정확한 `E[sigma^2] == b0/(a0-1)`; 활성 $\Sigma_{\text{active}}$·봉인 $\Sigma_{\text{sealed}}$ 엄격 PD($>0$); 전체 $\Sigma_{\text{BMA}}$ PSD($\ge 0$); BMA 합 `1.0` | 오차 `< 1e-14`, 전 고유값 조건 만족 | `lml=0.0`, `s2_err=0.0`, 전부 PASS |
| **`G6_INFO_BOUNDARY`** | 미래 세대 데이터/숨은 계수 변조 시 이전 세대 봉인 번들 불변 | 최대 절대차 `= 0.0` | `[0.0, 0.0]` |
| **`G7_COMPILE_FIDELITY`** | 다중 상태 가상 질의 $\Psi_{\text{virt}}$ 유효 랭크(`> 1.0`), 가상 잔차 MSE 및 held-out 교사-대-컴파일 불일치 보고 | 유효 랭크·충실도 전 세대 완결 로깅 | 로깅 완료 (`exp09` `ho_mse=1.03e-4`) |
| **`G8_N2_SRPGM_REV2`** | N2 3세대 FP64 AD/FD + 유한 보폭 단조 하강 + `P -> -2.5*P` 사영 불변 | `AD/FD < 1e-10`, 단조 `True`, 게이지 `< 1e-13` | `abs=4.75e-12`, `True`, `6.94e-18` |
