# UFR-002 (02): 통합 수학 — 적대적 반례(`U2-C1`–`U2-C5`), 정리(`U2-M1`–`U2-M5`) 및 증명

본 문서는 연구 규칙 6(정의·가정·정리·증명·반례·경험적 가설·근사 알고리즘·미해결 문제의 명시적 구분)을 준수한다. 소규모 수치 검증을 일반 수학 증명으로 과장하지 않으며, 모든 정리의 성립 가정과 한계 영역을 명시한다.

---

## 1. 기본 정의 및 문제 설정

- **[정의 1.1: 관측 전이 스트림]** 각 시대(era) $e \in \{1,\dots,E\}$에서 Core는 관측 $O_t \in \mathbb{R}^{d_O}$와 행동 $A_t \in \mathbb{R}^{d_A}$만 관측하며, 전이는 $O_{t+1} = F_e(O_t, A_t) + \varepsilon_t$ ($\mathbb{E}[\varepsilon_t]=0$, $\operatorname{Cov}(\varepsilon_t)=\Sigma_\varepsilon \succ 0$)로 생성된다. 잠재 변수 $z_t$와 시대 라벨 $e$는 `EVALUATOR_ONLY`이며 Core에 제공되지 않는다.
- **[정의 1.2: 이질적 학습기 라이브러리 & 개념세포 DAG]** 시점 $e$의 지식 은행 $\mathcal{B}_e = \{L_1, \dots, L_K\}$는 서로 다른 함수족(선형 연산자, 쌍선형/아다마르 합성 세포, 상태-게이트 세포 등)을 포함할 수 있는 예측 단위들의 집합이며, 각 단위 $L_k$는 (i) 관측-기반 개념 투영 $c_k(O, A) \in \mathbb{R}^{r_k}$, (ii) 예측 함수 $\hat{f}_k(O, A) \in \mathbb{R}^{d_O}$, (iii) 부모 의존성 집합 $\operatorname{Pa}(L_k) \subseteq \mathcal{B}_e$, (iv) 기준 프로브 상의 예측 서명 $\mathcal{S}(L_k)$를 가진다.
- **[정의 1.3: 정규화 혁신 스펙트럼 (Canonical Innovation Spectrum)]** 지식 은행의 협력 예측 잔차 $e_t = O_{t+1} - \hat{F}_{\mathcal{B}}(O_t, A_t)$와 관측 상태 $x_t \in \mathbb{R}^d$ (또는 전랭크 표현 $\phi(O_t, A_t) \in \mathbb{R}^d$)에 대해, $x_t$의 공분산 $\Sigma_x \succ 0$와 잔차에 의해 설명되지 않은 신호의 역상(pullback) 공분산 $\Sigma_{\text{unexp}} = \operatorname{Cov}\!\big(\hat{\mathbb{E}}[x_t \mid e_t]\big)$ 또는 $e_t$와 $x_t$의 정준상관(CCA)/잔차 에너지 투영 행렬 $M_{\text{innov}} \succeq 0$의 일반화 고유분해를 정의한다:
  $$M_{\text{innov}} v_j = \lambda_j \Sigma_x v_j, \qquad v_i^\top \Sigma_x v_j = \delta_{ij}, \qquad \lambda_j \in [0, 1].$$
  여기서 $\lambda_j \to 1$은 **기존 지식이 설명하지 못한 구조적 혁신 방향**, $\lambda_j \to 0$은 **기존 지식이 이미 설명한 알려진 다양체 방향**을 나타낸다. (인간이 지정한 좌표 인덱스가 전혀 없다.)

---

## 2. 적대적 반례 (`U2-C1`–`U2-C5`)

### 반례 `U2-C1` (손실 압축의 충분성 붕괴 vs 단순 직교화의 무효성)
- **주장 (기각 대상 2건)**: (a) 저차원 슬랩+혁신 결합으로 차원을 줄이면 일반 표현이 개선된다; (b) 전랭크 직교 회전만으로 소표본 학습 효율이 개선된다.
- **반례 구성**:
  1. *(손실 압축)* $O_t \in \mathbb{R}^{16}$가 직교 원천 $(s_0, s_1, s_2, s_3)$으로 구성될 때, 10D 슬랩 + 4D 혁신($d=14 < 16$)으로 사영하면 $\operatorname{rank}(P) \le 14 < 16$이므로 최소 2차원의 원천 정보가 소실된다. `G-MIXDOG-02`에서 실제 $h$의 $s_1$ $R^2=0.972$가 14D 코드에서 $0.659$로 급락하고 $y_{\text{bg}}$ MSE가 `+9%~+12.5%` 악화되었다.
  2. *(단순 직교화의 무효성)* 전랭크 직교 변환 $z' = Q z$ ($Q^\top Q = I_d$)를 적용하고 등방 릿지/등방 ML 학습기 $\hat{w} = (Z^\top Z + \gamma I_d)^{-1} Z^\top y$를 쓰면, 예측값 $\hat{y}(z') = z'^\top (Q Z^\top Z Q^\top + \gamma I_d)^{-1} Q Z^\top y = z^\top (Z^\top Z + \gamma I_d)^{-1} Z^\top y$가 **항등적으로 불변**이다. 즉 직교화만으로는 소표본 위험 $O(d/n)$을 0.001%도 줄일 수 없다.

### 반례 `U2-C2` (최적화 실패의 구조 신기성 오인)
- **주장 (기각 대상)**: 잔차 에너지 $\|e_t\|^2$가 임계값을 넘으면 새로운 학습기/세포를 생성해야 한다.
- **반례 구성**: 참된 전이가 기존 선형 모델 클래스 $T_B = \operatorname{span}\{\Phi_{\text{lin}}(O,A)\}$ 내부의 $O_{t+1} = W^* O_t + \varepsilon_t$라 하자. 현재 추정치 $\hat{W}$가 과도한 정규화 또는 미수렴(초기 스텝)으로 $\hat{W} = 0.5 W^*$이면 잔차 $e_t = 0.5 W^* O_t + \varepsilon_t$는 큰 에너지와 강한 자기상관을 가진다. 단순 잔차 임계값 생성기는 **신규 구조가 전혀 없는데도** 가짜 세포를 계속 생성한다. 반면 $e_t$를 $T_B$의 직교 여공간으로 사영한 $\Pi_{T_B^\perp} e_t$의 예측 가능 신호는 **정확히 0**이다.

### 반례 `U2-C3` (무제한 개념 조합의 다중검정 폭발)
- **주장 (기각 대상)**: 발견된 $m$개 개념세포의 모든 쌍/삼중 조합을 후보로 올려 검증 오차 최소치를 채택하면 자율 학습기 합성이 된다.
- **반례 구성**: 잡음만 있는 귀무 환경($y = \varepsilon \sim \mathcal{N}(0, \sigma^2 I_n)$)에서 $m=12$개 세포의 모든 쌍($\binom{12}{2}=66$)과 삼중($220$) 조합을 검증 집합 $n_{\text{val}}=40$에서 탐색하면, 극값 이론상 최대 표본 상관 $\max_k \hat{R}^2_k \approx \frac{2\log(286)}{40} \approx 0.28$이 나타나 비보정 선택기는 거의 확실히 거짓 학습기를 승격시킨다.

### 반례 `U2-C4` (상관 부모 오염 시 연쇄 붕괴 또는 은폐)
- **주장 (기각 대상)**: 합성 세포 $L_3 = c_1 \odot c_2$의 예측 오차가 커지면 $L_3$만 폐기하거나 모든 부모를 일괄 폐기하면 된다.
- **반례 구성**: 관측 분포에서 $c_1(O)$와 $c_2(O)$가 양의 상관 $\rho = 0.85$를 가질 때 $c_1$이 오염되면($\tilde{c}_1 = c_1 + \delta$), 수동 관측만으로는 $L_3$의 실패가 $c_1$ 오염인지 $c_2$ 오염인지 합성식 오류인지 식별이 약화된다. $L_3$만 지우면 오염된 $c_1$이 남아 다음 시대 학습을 오염시키고, 둘 다 지우면 정상 $c_2$가 파괴된다.

### 반례 `U2-C5` (다중 시대 전이의 표본수·앙상블 위장 — `G2-H6` 일반화)
- **주장 (기각 대상)**: $E$개 시대에서 학습한 은행이 1개 시대 단일 모델보다 새 시대에서 낮은 오차를 보이면 다중 시대 구조 전이가 입증된다.
- **반례 구성**: Era $1,\dots,E$가 동일한 기저 법칙 $W^*$에 작은 비상관 섭동 $\eta_e$ ($\|\eta_e\| \ll \sigma/\sqrt{N}$)만 더한 경우, $E$개 시대 은행의 분산은 $\sigma^2/(EN)$으로 1-era 단일 모델 $\sigma^2/N$보다 $E$배 작다. 그러나 동일 표본수($EN$)와 동일 앙상블 크기를 가진 `SingleEra-Matched-N` 대비 구조 이득은 정확히 0이다(`G-MIXDOG-02`에서 실측 `-0.027` vs `-0.0026`).

---

## 3. 핵심 정리 (`U2-M1`–`U2-M5`) 및 증명

### 정리 `U2-M1` (연속 좌표-불변 스펙트럼 계량 수송 — 무손실 충분성과 소표본 효율의 동시 달성)
- **[가정 A1]** 전랭크 표현 $x \in \mathbb{R}^d$ ($\Sigma_x \succ 0$)와 지식 은행의 비지도 정준 혁신 스펙트럼 $\{(v_j, \lambda_j)\}_{j=1}^d$ ($v_i^\top \Sigma_x v_j = \delta_{ij}$, $\lambda_j \in [0,1]$)가 주어지고, 표적 $y = w^{*\top} x + \xi$ ($\xi \sim \mathcal{N}(0, \sigma^2)$)에 대해 연속 스펙트럼 사전 정밀도 학습기
  $$\Omega(\alpha, \beta) = \sum_{j=1}^d \big(\alpha(1-\lambda_j) + \beta \lambda_j\big)^{-1} v_j v_j^\top, \qquad \alpha, \beta > 0$$
  의 사후 평균 $\hat{w}_{\text{ESLS}} = (X^\top X + \sigma^2 \Omega(\alpha,\beta))^{-1} X^\top y$를 주변우도 최대화(Type-II ML)로 추정한다.
- **[정리]**
  1. **(무손실 충분성)** 모든 가역 선형 변환 $G \in GL(d)$에 대해 $x' = G x$이면 $\hat{y}_{\text{ESLS}}(x') = \hat{y}_{\text{ESLS}}(x)$로 **정확히 $GL(d)$-불변**이며, 유한한 $\alpha,\beta > 0$에서 $\Omega(\alpha,\beta) \succ 0$이므로 어떠한 원천 방향($s_0, s_1, s_2, s_3$, $y_{\text{bg}}$)도 사영 소실되지 않는다.
  2. **(적응적 유효 차원 축소)** 만약 신규 법칙 $w^*$가 혁신 부분공간 $V_{\text{innov}} = \operatorname{span}\{v_j : \lambda_j \ge 1 - \epsilon\}$ ($\dim = k \ll d$)에 집중되어 있으면, $\alpha \to 0^+$ 극한에서 유효 자유도 $\operatorname{df}(\alpha,\beta) = \operatorname{tr}\!\big(X(X^\top X + \sigma^2\Omega)^{-1}X^\top\big) \le k + O(\alpha d)$로 수렴하여 초과 예측 위험이 $O(d/n)$에서 $O(k/n)$으로 축소된다. 반대로 배경 법칙 $y_{\text{bg}}$가 알려진 다양체($\lambda_j \le \epsilon$)에 있으면 $\beta \to 0^+$가 선택되어 배경 법칙 위험이 악화되지 않는다.
- **[증명]**
  1. $x' = G x$이면 $\Sigma_{x'} = G \Sigma_x G^\top$, $M_{\text{innov}}' = G M_{\text{innov}} G^\top$이다. $v_j' = G^{-\top} v_j$로 두면 $M_{\text{innov}}' v_j' = G M_{\text{innov}} v_j = \lambda_j G \Sigma_x v_j = \lambda_j \Sigma_{x'} v_j'$이고 $v_i'^\top \Sigma_{x'} v_j' = v_i^\top \Sigma_x v_j = \delta_{ij}$이므로 고유값 $\lambda_j$는 불변이며 $\Omega'(\alpha,\beta) = G^{-\top} \Omega(\alpha,\beta) G^{-1}$이다. 따라서 사후 예측 $\hat{y}' = x'^\top (X'^\top X' + \sigma^2 \Omega')^{-1} X'^\top y = x^\top G^\top G^{-\top}(X^\top X + \sigma^2 \Omega)^{-1} G^{-1} G X^\top y = \hat{y}$가 정확히 일치하며, 로그 주변우도 $\log p(y \mid X, \alpha, \beta, \sigma^2)$도 커널 행렬 $K = X \Omega^{-1} X^\top = X' \Omega'^{-1} X'^\top$의 불변성에 의해 정확히 불변이다.
  2. 고유기저 좌표 $u = V^\top x$에서 $\Omega = \operatorname{diag}((\alpha(1-\lambda_j) + \beta\lambda_j)^{-1})$이며, 표본 그람 행렬 $U^\top U$의 고유값을 $\mu_j$ (대략 $n \cdot O(1)$)라 하자. $\lambda_j \le \epsilon$인 $d-k$개 좌표의 사전 분산 $s_j = \alpha(1-\lambda_j) + \beta\lambda_j$는 $\alpha \to 0^+$일 때 $s_j \le \alpha + \beta\epsilon$이 되어 해당 좌표의 수축 계수 $\frac{\mu_j s_j}{\mu_j s_j + \sigma^2} = O\!\big(\frac{n(\alpha + \beta\epsilon)}{\sigma^2}\big)$가 된다. 따라서 $\alpha = o(\sigma^2 / (nd))$ 영역에서 $\operatorname{df} = \sum_j \frac{\mu_j s_j}{\mu_j s_j + \sigma^2} \le k + (d-k) O\!\big(\frac{n(\alpha + \beta\epsilon)}{\sigma^2}\big)$이며, 대칭적으로 배경 법칙($\lambda_j \approx 0$)에서는 $\beta \to 0^+$가 알려져 있는 $d-k$개 좌표의 사전 분산을 보존하면서 잡음 혁신 좌표만 수축시킨다. $\blacksquare$
- **[적용 한계]** (1) $M_{\text{innov}}$를 유한 표본에서 추정하므로 추정 오차가 크거나($n_{\text{unsup}} \ll d$) 실제 법칙이 알려진 다양체와 혁신 다양체에 완전히 균일하게 퍼져 있으면 등방 릿지 대비 추가 이득은 0으로 수렴한다. (2) 고정된 잔차 $e$에 대해 `ContinuousSpectralMetricLearner`는 정확히 $GL(d)$-불변이나, 선행 Era-1 예측기를 등방 릿지($\gamma I$)로 적합하는 경우 잔차 생성 단계 자체는 근사 $GL$-등변이다.

### 정리 `U2-M2` (접공간 직교 결손 판별 — 최적화 실패 vs 구조 신기성의 엄밀 분리)
- **[가정 A2]** 현재 학습기 클래스 $\mathcal{F}_B$는 국소 선형화(접공간) 기저 $\Phi_B(O,A) \in \mathbb{R}^{p_B}$를 가지며, 보정/검증 분할 $\mathcal{D}_{\text{cal}} \perp \mathcal{D}_{\text{val}}$이 독립이다.
- **[정리]** 잔차 $e_t = O_{t+1} - \hat{F}_B(O_t, A_t)$를 $\mathcal{D}_{\text{cal}}$에서 $\Phi_B$에 직교 분해한
  $$e_t = \underbrace{\Pi_{T_B} e_t}_{\text{최적화/데이터 잔여}} + \underbrace{\Pi_{T_B^\perp} e_t}_{\text{구조 결손 후보}}$$
  에 대해, $\mathcal{D}_{\text{val}}$에서 (i) $\Pi_{T_B} e_t$의 예측 가능 에너지가 유의하게 양수이면 현재 클래스 내부의 최적화/정규화 미완(**`REFINE_EXISTING`**)이고, (ii) 참된 법칙이 $\mathcal{F}_B$ 내부에 있으면($F^* \in \operatorname{span}(\Phi_B)$) 임의의 최적화 미완성 $\hat{F}_B \in \operatorname{span}(\Phi_B)$에 대해 모든 직교 비선형 후보 $\psi \perp \Phi_B$의 모집단 예측 이득 $\mathbb{E}[\Delta L_{\text{val}}(\psi \mid \Pi_{T_B^\perp} e)] \le 0$이다. 따라서 시간-균일 e-process $E_t(\psi)$는 임의의 정지 시점에서 거짓 구조 생성 확률을 $\mathbb{P}(\exists t: E_t \ge 1/\alpha) \le \alpha$로 엄밀히 상한한다.
- **[증명]** $F^* \in \operatorname{span}(\Phi_B)$이고 모집단 접공간 투영 $\Pi_{T_B}$가 정확히 주어지며 잡음 $\varepsilon_t \mid (\mathcal{D}_{\text{cal}}, x_t)$가 조건부 대칭($\varepsilon_t \stackrel{d}{=} -\varepsilon_t$)이라 하자. 그러면 $\Pi_{T_B^\perp}(F^* - \hat{F}_B) = 0$이므로 검증 잔차 차분 $d_i = \|\varepsilon_{\perp, i}\|^2 - \|\varepsilon_{\perp, i} - \hat{f}(x_i)\|^2 = 2\varepsilon_{\perp, i}^\top \hat{f}(x_i) - \|\hat{f}(x_i)\|^2 = a_i - b_i$에서 $b_i \ge 0$이고 $a_i$는 0 중심 조건부 대칭이다. 기함수·단조증가 함수 $\tanh: \mathbb{R} \to (-1, 1)$에 대해 임의의 $\mathcal{D}_{\text{cal}}$-가측 양수 스케일 $s_\ell > 0$에서 $\mathbb{E}[\tanh(d_i / s_\ell) \mid \mathcal{D}_{\text{cal}}, x_i] \le \mathbb{E}[\tanh(a_i / s_\ell) \mid \mathcal{D}_{\text{cal}}, x_i] = 0$이 성립한다. 따라서 임의의 고정 혼합 격자 $(\eta, s_\ell) \in (0, 1) \times \mathbb{R}_{>0}$에 대한 다중 스케일 기함수-단조 베팅 e-과정 $E_n = \frac{1}{L|\mathcal{G}|}\sum_{\ell,\eta}\prod_{i=1}^n (1 + \eta \tanh(d_i/s_\ell))$은 유계·모멘트 가정 없이 정확한 유한표본 슈퍼마팅게일이며 Ville 부등식에 의해 $\mathbb{P}(\exists n: E_n \ge 1/\alpha) \le \alpha$가 성립한다. $\blacksquare$
- **[근사 알고리즘 및 유한표본 주의]** (1) 유한 표본 $\mathcal{D}_{\text{cal}}$에서 추정된 $\hat{\Pi}_{T_B}$를 사용할 경우 검증 잔차에 $O(p_B / n_{\text{cal}})$의 추정 편향항이 남으나, 비선형 증인 기저를 $\Phi_B$에 직교화하고 `cal`에서 추정한 Stein Principal Hessian($H_{\text{PHD}}$) + SAVE 공분산 방향을 사용함으로써 귀무 시뮬레이션에서도 강하게 보수적($\text{mean } E \ll 1$, 거짓 생성률 0%)으로 동작한다. (2) 조건부 대칭 가정이 깨지는 극단적 비대칭 잡음에서는 본 유한표본 경계가 재검토되어야 한다. (3) `REFINE_EXISTING` 분기는 경험적 5% 상대 이득 기준을 사용하며 별도 유의성 검정을 부가하지 않는다.

### 정리 `U2-M3` (개념세포 대수 합성 학습기의 표본 복잡도 분리 — $O(m^2)$ vs $O(d^2)$)
- **[가정 A3]** 이전 $E$개 시대에서 Core가 독립적으로 발견한 $m$개 유효 개념세포 $c_1, \dots, c_m: \mathbb{R}^{d_O+d_A} \to \mathbb{R}$가 존재하고 ($m \ll d$), 새 시대 $E+1$의 미지 법칙이 기존 개념 중 소수 쌍의 비선형 합성(예: $c_a \odot c_b$ 또는 $\sigma(c_a) c_b$)으로 표현된다.
- **[정리]**
  1. 원시 관측 공간 $\mathbb{R}^d$의 전쌍 2차 학습기는 $p_{\text{raw}} = \binom{d+1}{2} = \Theta(d^2)$개 자유도를 가지므로 $n \ll d^2$에서 최소극대화 위험이 $\Omega(d^2 / n)$으로 발산한다.
  2. 반면 Core가 기존 개념세포 라이브러리에서 잔차 유도 스크리닝과 교차적합 e-process(Bonferroni 보정 $\alpha / \binom{m}{2}$)로 합성한 신규 학습기 $L_{\text{new}}$는 탐색 공간 크기가 $O(m^2)$이며, 참된 합성 항의 신호대잡음비가 $\text{SNR} \ge C \sqrt{\frac{\log(m^2/\alpha)}{n}}$일 때 높은 확률로 참된 조합을 합성하고 합성 후 유효 차원 $O(1)$의 오차 $O(1/n)$을 달성한다.
  3. 귀무 환경(새로운 법칙이 기존 개념과 직교)에서는 Bonferroni 보정 e-process가 거짓 합성률을 $\le \alpha$로 통제한다.
- **[증명 스케치]** $M = \binom{m}{2}$개 후보 각각에 대해 독립 검증 분할에서 e-변수 $E^{(k)}$를 계산하고 평균/최대 e-값에 대한 union bound $\mathbb{P}(\max_{k \le M} E^{(k)} \ge M/\alpha) \le \sum_{k=1}^M \mathbb{P}(E^{(k)} \ge M/\alpha) \le M \cdot (\alpha/M) = \alpha$를 적용한다. 대립가설에서는 참된 합성 기저의 잔차 상관이 $\rho > 0$일 때 로그 e-값의 기댓값이 $n \cdot c \rho^2$로 선형 증가하므로 $n \gtrsim \rho^{-2}\log(M/\alpha)$에서 검출 확률이 $1-\delta$로 수렴한다. $\blacksquare$

### 정리 `U2-M4` (DAG 인과 귀속 및 능동 EIG 탐구를 통한 상관 부모 식별)
- **[가정 A4]** 합성 세포 $L_{ij} = \psi(c_i, c_j)$가 실패(e-process 반증)했고, 관측 분포에서 $\operatorname{Corr}(c_i, c_j) = \rho \in (-1, 1)$이지만 행동 $A_t \in \mathcal{A}$가 $c_i$와 $c_j$에 상이한 민감도($\nabla_A c_i \not\parallel \nabla_A c_j$)를 가진다.
- **[정리]** 수동 관측에서 $c_i$ 단독 vs $c_j$ 단독 오염 가설 간의 피셔 정보는 $(1-\rho^2)$ 배로 축소되어 $\rho \to 1$일 때 식별 표본수가 $(1-\rho^2)^{-1}$배 폭발한다. 반면 Core가 가설 집합 $\mathcal{H} = \{H_{\text{clean}}, H_{\text{poison}(c_i)}, H_{\text{poison}(c_j)}, H_{\text{comp-fail}}\}$ 간의 예측 분산을 최대화하는 능동 탐구 행동 $A^* = \arg\max_{A \in \mathcal{A}} \operatorname{Var}_{h \sim P(h|\mathcal{D})}[\hat{f}_h(O, A)]$ (또는 기댓값 정보이득 EIG)를 선택하면, $\nabla_A c_i \not\parallel \nabla_A c_j$ 조건 하에 $\operatorname{Corr}_{\text{active}}(c_i, c_j) < |\rho|$로 탈상관되어 오염 부모를 격리하고 정상 형제 세포를 보존한다.
- **[증명 스케치]** 가우시안 선형 근사에서 두 가설의 평균 예측 차 $\Delta \mu(A) = \hat{f}_{h_1}(O,A) - \hat{f}_{h_2}(O,A)$에 대한 KL 발산은 $\frac{1}{2}\Delta\mu(A)^\top \Sigma_\varepsilon^{-1} \Delta\mu(A)$이며, $A^*$가 이를 최대화하므로 수동 평균 $\mathbb{E}_{A \sim \pi_0}[\Delta\mu^\top \Sigma_\varepsilon^{-1} \Delta\mu]$보다 엄밀히 큰(부등호 성립 조건: $\Delta\mu(A)$가 $A$에 비정상수 의존) 정보이득을 얻는다. $\blacksquare$

### 정리 `U2-M5` (다중 시대 구조 다양성 식별 조건)
- **[정리]** 다중 시대 은행($E$개 시대, 각 $N$표본)이 `SingleEra-Matched-N`($1$개 시대, $E\cdot N$표본, 동일 학습기 수)을 점근적으로 능가하기 위한 **필요조건**은:
  1. **(개념 다양성)** $\dim\big(\operatorname{Span}\{c_1, \dots, c_E\}\big) > \dim(\operatorname{Span}\{c_1\})$ (서로 다른 시대가 선형 독립인 별개 개념/연산자 구조를 노출함), 및
  2. **(교차 시대 조합 의존성)** 표적 시대 $E+1$의 법칙 $F_{E+1}$이 서로 다른 최소 두 시대 $a \neq b$의 개념을 모두 비자명하게 참조함: $I(O_{t+1}^{(E+1)}; c_b \mid c_a, O_t) > 0$.
- **[증명]** 두 조건 중 하나라도 깨지면 Era 1의 개념 공간 $\operatorname{Span}\{c_1\}$만으로 $F_{E+1}$의 근사 오차 하한이 달성되므로, 동일 표본수 $EN$의 `SingleEra-Matched-N` 대비 다중 시대 은행의 초과 점근 이득은 0 이하이다. $\blacksquare$

---

## 4. 미해결 문제 (Open Problems)
1. **비선형 신경 인코더와 연속 스펙트럼 계량 수송의 공동 학습 안정성**: 비경사 단계에서는 고정된 $x$ 또는 1차 신경 표현에 대해 정리 `U2-M1`이 정확히 성립하나, 신경 인코더 가중치와 $\Sigma_{\text{unexp}}$가 동시에 변할 때의 비정상 수렴 보장은 `G-MIXDOG-03` 신경 실증의 경험적 가설로 남는다.
2. **원시 대수 집합 밖의 완전 개방형 학습기 발명**: 본 연구의 개념세포 대수는 `{affine, ⊙, σ·, lag}`로 유계되어 있으며, 미분방정식·기호 추론·무한 깊이 프로그램 합성까지의 확장은 향후 과제다.
