# 03 — New Mathematical Principles

본 문서는 NOUS-QOL 아키텍처를 떠받치는 6개의 핵심 수학적 원리(정의·정리·증명·성립 조건·특수 환원·반례 및 한계)를 엄밀히 정식화한다. 지시서 §10의 원칙에 따라 **이미 알려진 수학적 토대**와 **본 연구가 새롭게 정식화·통합한 원리**를 명확히 구분한다.

---

## 0. 선행 수학 토대 vs 신규 통합 원리의 경계

| 구분 | 기존에 알려진 수학적 토대 | 본 연구의 신규 정식화 및 통합 원리 |
|---|---|---|
| **연산자 실현** | Ho–Kalman (1966) 한켈 최소 실현, Fliess (1976) / Sussmann (1976) 쌍선형 시스템 보편 근사 및 Nerode 동치 | 유한 지지 인증서 $\mathcal{D}_c$와 가역적 소프트 몫 클러스터를 결합한 **지지-인덱스 행동 몫공간 정체성(정리 1)** 및 LTI·SEL·곱셈·HMM을 단일 닫힌 족으로 통합한 **쌍선형-전환 개념 대수(정리 2)** |
| **베이지안 증거** | Zellner (1986) $g$-사전, Liang 등 (2008) 혼합-$g$-사전, Tipping–Faul (2003) SBL, Frisch–Waugh–Lovell (FWL) 정리 | 유한 표본 항등식 $\mathbb{E}_{H_0}[\text{BF}] \equiv 1$을 1차원 원자 지식과 $r$차원 상위 스키마 다양체에 동시 적용하고 다중성 보정 위계적 신뢰 사전과 결합한 **유한 표본 무오염 정리(`HSS-KSE`, 정리 3)** |
| **복리 지식 형성** | Rissanen 전향 MDL, Sylvester/Toeplitz 역합성곱, 생일 역설 그래프 임계 | 고립 부모 없는 자연 다생애에서 복리 학습 가속이 성립하기 위한 **3요소 필연·충분 결합 구조(보정 신뢰 + 결합 행동 소인수분해 + 최소 실현 양자화, 정리 4)** |
| **반증·인과 수정** | Ville (1939) 부등식, Waudby-Smith & Ramdas e-과정, ASTRA NSKE-01 항등식 | NSKE 비절단 제어변량 초과 위험을 e-과정과 결합하고 **4종 간선(`E_op`, `E_alg`, `E_prior`, `E_res`)** 위의 활성 영향 원뿔 차등 전파 및 3분류 라카토슈 수정으로 정식화(**정리 5**) |
| **능동 과학 탐구** | 실험 설계(V-최적/EIG), 커널 능선 LOO 모자 행렬 항등식 | 대수 밖 구조적 잔차에서 비가약 잡음 바닥을 LOO로 제거해 후보 내 불확실성과 결합한 **잡음 면역 이중 불확실성 탐구 원리(정리 6)** |

---

## 1. 원리 1 — 지지-인덱스 행동 몫공간 정체성 (Behavioral Quotient Identity)

### 정의 1.1 (인과 행동 연산자 및 지지-인덱스 몫공간)
관측-행동 이력 공간 $\mathcal{H} = \bigcup_{t \ge 1} (\mathcal{O} \times \mathcal{U})^t$ 위의 확률적·결정론적 예측 연산자 $\mathcal{O}: \mathcal{H} \times \mathcal{U} \to \mathbb{R}^{d_y}$와 경험적 지지 인증서(확률 측도 또는 지지 영역) $\mu_{\mathcal{D}}$에 대해, 두 연산자 $\mathcal{O}_1, \mathcal{O}_2$의 **행동 몫공간 거리**를 다음으로 정의한다.

$$d_{\text{beh}}(\mathcal{O}_1, \mathcal{O}_2; \mu_{\mathcal{D}}) := \frac{\left(\mathbb{E}_{(h, a) \sim \mu_{\mathcal{D}}} \|\mathcal{O}_1(h, a) - \mathcal{O}_2(h, a)\|_2^2\right)^{1/2}}{\max\!\left(\sqrt{\tfrac{1}{2}\mathbb{E}_{\mu_{\mathcal{D}}}[\|\mathcal{O}_1\|_2^2 + \|\mathcal{O}_2\|_2^2]},\; \varepsilon_0\right)}$$

$\mathcal{D} = \mathcal{D}_1 \cap \mathcal{D}_2$에서 $d_{\text{beh}}(\mathcal{O}_1, \mathcal{O}_2; \mu_{\mathcal{D}}) \le \epsilon_{\text{id}}$일 때 두 개념을 **$\mathcal{D}$-경험적 동치**($\mathcal{O}_1 \sim_{\mathcal{D}} \mathcal{O}_2$)라 한다.

### 정리 1 (좌표 불변성과 유한 지지 경계)
1. **(완전 좌표·차원 불변성)** 임의의 최소 상태공간 실현 $\mathcal{O}_1 = (A, B, C, d_0)$ ($\dim = r_1$)과 임의의 가역 변환 $P \in GL(r_2)$ 및 비관측/비가제어 잉여 모드를 포함하는 임의의 비최소 실현 $\mathcal{O}_2 = (P \tilde{A} P^{-1}, P \tilde{B}, \tilde{C} P^{-1}, d_0)$ ($\dim = r_2 \ge r_1$)에 대해, 모든 탐침 측도 $\mu_{\mathcal{D}}$에서 $d_{\text{beh}}(\mathcal{O}_1, \mathcal{O}_2; \mu_{\mathcal{D}}) = 0$이다. 반면 원시 매개변수 행공간 주각 $\angle(\text{row}(C_1), \text{row}(C_2))$는 $[0, \pi/2]$의 임의 값을 가질 수 있다.
2. **(유한 지지 동치 ≠ 전역 OOD 동치 — 반례)** 컴팩트 지지 $\mathcal{D} = [-a, a]$ 위에서 $\mathcal{O}_1(x) = \sin(x)$와 $\mathcal{O}_2(x) = x - x^3/6$은 $d_{\text{beh}}(\mathcal{O}_1, \mathcal{O}_2; \text{Unif}(\mathcal{D})) \le O(a^4)$으로 임의로 작지만, 확장 지지 $\mathcal{D}' = [-M, M]$ ($M \gg 1$)에서는 $\Omega(M^2)$로 발산한다.

**증명 개요**: (1) 임의의 $t \ge 1$에 대해 마르코프 매개변수 $h_t = \tilde{C} P^{-1} (P \tilde{A} P^{-1})^{t-1} P \tilde{B} = \tilde{C} \tilde{A}^{t-1} \tilde{B} = C A^{t-1} B$ (비가관측/비가제어 블록은 $C_{\text{unobs}} = 0$ 또는 $B_{\text{uncon}} = 0$으로 소거)이므로 모든 입력 시퀀스에서 출력이 항등적으로 일치한다. (2) 테일러 나머지 항 $|\sin x - (x - x^3/6)| \le |x|^5 / 120$을 $[-a, a]$에서 적분하면 $O(a^5)/O(a) = O(a^4)$이며, $M=2.2$에서는 $|x|^3/6$ 항이 지배하여 발산한다(E4a 실측: $a=0.25$에서 `1.66e-5` vs $M=2.2$에서 `0.156`, `9,375×` 증폭). $\square$

**설계 귀결**: 개념 병합은 항상 지지 영역 $\mathcal{D}$에 색인된 **가역적 소프트 몫 클러스터**로 유지하며, 새 영역 $\mathcal{D}'$에서 $d_{\text{beh}} > \epsilon_{\text{id}}$가 관측되면 즉시 클러스터를 분할한다.

---

## 2. 원리 2 — 쌍선형-전환 최소 상태공간 대수 (Bilinear-Switched Operator Algebra)

### 정의 2.1 (쌍선형-전환 연산자 족 $\mathcal{B}$)
유한 상태 차원 $r \in \mathbb{N}_0$, 입력 특징 $v_t \in \mathbb{R}^{d_v}$, 조절/게이트 벡터 $g_t \in \mathbb{R}^q$ (원시 행동·사건·또는 기존 인증 개념의 출력)에 대해, 연산자 $\mathcal{O} \in \mathcal{B}$는 다음 동역학으로 정의된다.

$$s_t = \left(A_0 + \sum_{j=1}^q g_{t,j} A_j\right) s_{t-1} + \left(B_0 + \sum_{j=1}^q g_{t,j} B_j\right) v_t, \qquad z_t = C s_t + d_0^\top v_t$$

### 정리 2 (대수적 닫힘과 포괄성)
족 $\mathcal{B}$는 다음을 만족한다.
1. **(특수 환원 포괄성)**
   - $A_j = B_j = 0$ ($\forall j \ge 1$) $\implies$ 임의 차수 $r$의 **LTI 유리 필터 / 순수 지연 / 공진계** (R010–R012, OMEGA Compact).
   - $g_t \in \{0, 1\}$, $r=1$, $A_0 = p_{\text{off}}, A_1 = p_{\text{on}} - p_{\text{off}}$ $\implies$ **RKL-1/2 선택적 상태(SEL)** 및 대각 **Mamba/SSM**.
   - $g_t = u_t$ (연속 입력) $\implies$ **Fliess 쌍선형 시스템** (컴팩트 영역 위 모든 연속 감쇠기억 비선형 인과 범함수의 보편 근사기).
   - $g_{t,m} = \pi_{t,m}$ (전방 필터링 레짐 사후 믿음) $\implies$ **ASTRA K2 HMM 전환 선형계**.
2. **(4대 연산에 대한 대수적 닫힘)** $\mathcal{O}_1, \mathcal{O}_2 \in \mathcal{B}$에 대해 직렬 합성 $\mathcal{O}_2 \circ \mathcal{O}_1$, 병렬 합 $\mathcal{O}_1 \oplus \mathcal{O}_2$, 점별 곱(Kronecker) $\mathcal{O}_1 \odot \mathcal{O}_2$, 개념 제어 게이팅 $\text{Gate}(\mathcal{O}_1, \mathcal{O}_2)$는 모두 $\mathcal{B}$에 속한다.

**증명 (닫힘 구성)**:
- **직렬 합성**: 상태 $s_t = [s_t^{(1)}; s_t^{(2)}]$에서 $v_t^{(2)} = C_1 s_t^{(1)} + d_{0,1}^\top v_t^{(1)}$을 대입하면 블록 하삼각 전이 행렬이 정확히 $A_0 + \sum_j g_{t,j} A_j$ 형태를 유지한다.
- **병렬 합**: 블록 대각 상태 $s_t = [s_t^{(1)}; s_t^{(2)}]$, $C = [C_1, C_2]$.
- **점별 곱 ($\mathcal{O}_1 \odot \mathcal{O}_2$)**: 두 스칼라 출력 $z_t^{(1)} z_t^{(2)} = (C_1 \otimes C_2)(s_t^{(1)} \otimes s_t^{(2)}) + \dots$이며, 혼합 크로네커 곱 항등식 $(M_1 s^{(1)}) \otimes (M_2 s^{(2)}) = (M_1 \otimes M_2)(s^{(1)} \otimes s^{(2)})$에 의해 크로네커 상태 $s_t^{(1)} \otimes s_t^{(2)} \in \mathbb{R}^{r_1 r_2}$의 전이 또한 유한 차원 쌍선형 형태로 닫힌다(단, 게이트 곱 $g_{t,j} g_{t,k}$를 확장 게이트 벡터 $\tilde{g}_t$에 포함).
- **개념 제어 게이팅**: $\mathcal{O}_1$의 출력 $z_t^{(1)}$ (또는 문턱 이진 이벤트 $\mathbb{I}[z_t^{(1)} > \tau]$)을 $\mathcal{O}_2$의 게이트 채널 $g_{t, q+1}$로 주입하면 정의 2.1에 의해 즉시 $\mathcal{B}$에 속한다. $\square$

**실용적 경계(반례)**: 크로네커 곱은 상태 차원을 $r_1 r_2$로 증가시키므로, 모든 합성에 **평형 절단(balanced truncation) / Ho-Kalman 최소 실현**을 적용해 차원 폭발을 방지해야 한다. 또한 양의 리아푸노프 지수를 갖는 장기 혼돈계는 감쇠 기억(fading memory) 조건을 위반하므로 유한 차원 $\mathcal{B}$로 전역 근사되지 않는다.

---

## 3. 원리 3 — 유한 표본 무오염 위계적 스파이크-슬랩 증거 (`HSS-KSE`)

### 정의 3.1 (정확한 부분공간 혼합-$g$-사전 주변 베이즈 인자)
FWL 잔차화된 충분통계 $(S, q, r^2, m)$ ($m = n - \dim D \ge 2$) 위에서, 임의의 정규직교 부분공간 $U \in \mathbb{R}^{L \times r}$ ($1 \le r < m$)—단일 지식 원자($r=1$) 또는 상위 스키마 다양체($r = r_{\mathcal{S}}$)—의 결정계수 $R_U^2 = \frac{q^\top U (U^\top S U)^{-1} U^\top q}{r^2}$에 대해, 양의 가중치 $\sum_{j=1}^J w_j = 1$를 갖는 이산 $g$-사전 혼합 $\{g_j > 0\}$의 **정확한 유한 표본 주변 베이즈 인자**를 다음으로 정의한다.

$$\text{BF}(U) := \sum_{j=1}^J w_j (1 + g_j)^{-r/2} \left(1 - \frac{g_j}{1 + g_j} R_U^2\right)^{-m/2}$$

### 정리 3 (유한 표본 정밀 영가설 항등식 및 $K$-불변 무오염 상계)
잔차 영가설 $H_0: r \sim \mathcal{N}(0, \sigma^2 I_m)$ 아래에서(제프리스 비정보 분산 사전 $p(\sigma^2) \propto \sigma^{-2}$),
1. **(정확한 유한 표본 마팅게일 항등식)** 임의의 표본 자유도 $m > r \ge 1$과 임의의 $g$-혼합에 대해
   $$\mathbb{E}_{H_0}[\text{BF}(U)] \;=\; 1 \quad \text{항등적으로 성립한다.}$$
2. **(라이브러리 크기 $K$에 무관한 비점근적 오활성화 상계)** $K$개의 후보 지식 방향(또는 스키마) $\{U_k\}_{k=1}^K$에 대해 유효 사전 포함 확률을 $\rho_k^{\text{eff}} \in (0, 1/2)$로 두고 사후 오즈 $\text{BF}(U_k) \cdot \frac{\rho_k^{\text{eff}}}{1 - \rho_k^{\text{eff}}} > 1$일 때만 활성화하면, 가족별 오활성화 확률(FWER)은 모든 $K \ge 1$과 모든 유한 표본 $m \ge 2$에서 다음을 만족한다.
   $$\mathbb{P}_{H_0}\!\left(\exists k \le K : \text{BF}(U_k) > \frac{1 - \rho_k^{\text{eff}}}{\rho_k^{\text{eff}}}\right) \;\le\; \sum_{k=1}^K \frac{\rho_k^{\text{eff}}}{1 - \rho_k^{\text{eff}}} \;\le\; 2 \sum_{k=1}^K \rho_k^{\text{eff}}$$
   따라서 $\rho_k^{\text{eff}} = \frac{\alpha_{\text{FWER}}}{2 K_{\text{eff}}} \cdot \tilde{\rho}_k$ ($\sum_k \tilde{\rho}_k / K_{\text{eff}} \le 1$)로 설정하면, $K \to \infty$에서도 오활성화 확률이 $\le \alpha_{\text{FWER}}$로 균일하게 유계된다.

**증명**:
(1) $H_0$ 아래에서 직교 사영 제곱비 $R_U^2$는 정확히 $\text{Beta}(\frac{r}{2}, \frac{m-r}{2})$ 분포를 따른다. 오일러의 초기하 적분 항등식에 의해 $z_j = \frac{g_j}{1+g_j} \in (0, 1)$일 때:
$$\mathbb{E}_{H_0}\!\left[(1 - z_j R_U^2)^{-m/2}\right] = {}_2 F_1\!\left(\frac{m}{2}, \frac{r}{2}; \frac{m}{2}; z_j\right) = (1 - z_j)^{-r/2} = (1 + g_j)^{r/2}.$$
양변에 $(1 + g_j)^{-r/2}$를 곱하면 모든 $j$에서 $\mathbb{E}_{H_0}[\text{BF}_j(U)] = 1$이고, 선형성에 의해 $\mathbb{E}_{H_0}[\text{BF}(U)] = \sum_j w_j \cdot 1 = 1$이다(P0 가우스-크론로드 수치 적분 검증: $r=1$에서 `0.9999999999999919`, $r=3$에서 `1.0000000000000133`).
(2) 합사건 부등식(union bound)과 비음 확률변수 $\text{BF}(U_k) \ge 0$에 대한 마르코프 부등식을 적용하면:
$$\mathbb{P}_{H_0}\!\left(\bigcup_{k=1}^K \left\{\text{BF}(U_k) > \frac{1-\rho_k^{\text{eff}}}{\rho_k^{\text{eff}}}\right\}\right) \le \sum_{k=1}^K \frac{\mathbb{E}_{H_0}[\text{BF}(U_k)]}{(1 - \rho_k^{\text{eff}})/\rho_k^{\text{eff}}} = \sum_{k=1}^K \frac{\rho_k^{\text{eff}}}{1 - \rho_k^{\text{eff}}}. \quad \square$$

**특수 환원 및 주의점**:
- $K=0$이면 `HSS-KSE`는 정확한 일반 안정 스플라인(TC 커널) 주변 우도 추정기(`Fresh`)로 정확히 환원된다.
- **분산 주의(P0에서 실제 관찰된 수치적 교훈)**: $g_j \gg 1$일 때 $\mathbb{E}_{H_0}[\text{BF}_j] = 1$이지만 2차 모멘트 $\mathbb{E}_{H_0}[\text{BF}_j^2]$는 극단 꼬리에서 매우 크다. 따라서 $\text{BF}$는 반드시 **대수적 극대화(MAP)가 아닌 로그 사후 확률 기반 BMA 가중 평균**으로 결합해야 수치 안정성을 얻는다.

---

## 4. 원리 4 — 자연 다생애 복리 성장의 3요소 정리 (Compound Discovery Triad)

### 정리 4 (고립 부모 없는 자연 다생애 복리 성장 조건)
$P$개의 미관측 원시 생성자 $\mathcal{G}^* = \{g_1, \dots, g_P\}$가 존재하는 세계에서, 매 생애 $t = 1, \dots, M$ ($M \le \binom{P}{2}$)가 고립 원시 없이 서로 다른 합성 $T_t = g_{i_t} \circ g_{j_t}$ ($i_t < j_t$)만을 소표본 $n$으로 제시한다고 하자.
1. **(인수분해 부재의 한계)**: 통째 합성만 이월하는 학습기는 매 생애 미경험 조합에 대해 $d_{\text{eff}} = \Theta(L)$을 지불하므로 누적 초과 부호 길이가 $\Theta(M L \log n)$이다.
2. **(정확 양자화 결합 소인수분해의 복리 가속)**:
   - (a) 결합 MDL 소인수분해가 공통 인수를 가진 관측 쌍 $(g_a \circ g_p, g_b \circ g_p)$에서 잠재 원시 $g_p$를 복원하고,
   - (b) 최소 실현 양자화가 복원된 $\hat{g}_p$의 근사 오차를 $\|\hat{g}_p - g_p\| \le \epsilon_q \ll 1/\sqrt{n}$으로 수축시켜 닫힌 합성 $\hat{g}_p \circ \hat{g}_q$의 정밀도를 보존하며,
   - (c) `HSS-KSE`가 $O(P^2)$개의 제안 합성 후보에서 다중성 보정 비용 $O(\log P)$만으로 참 합성을 선별하면,
   랜덤 그래프 $G(P, t)$에서 정점 차수 $\ge 2$가 형성되는 임계 $t_0 = \Theta(P)$ 이후, 나머지 $M - t_0$개 미경험 합성의 생애당 초과 부호 길이는 $\Theta(L \log n)$에서 $\Theta(\log P + \log n)$으로 붕괴한다.
3. **(무료 점심 없음 경계)**: 반대로 각 생애가 서로 직교·비공유인 고랭크 조밀 연산자이면 결합 MDL 이득 $\Delta \mathcal{L}_{\text{fact}} \le 0$이므로 인수가 생성되지 않고, 정리 3에 의해 누적 오차는 `Fresh`와 동등($\approx 1.00$)하게 보존된다.

**증명·반례 경계**:
- E2(`0.940` vs Fresh, 누적 `0.977`)와 E2b(`0.372` vs Fresh, 생애 6 `0.157`, 누적 `0.682`, 비구조 대조 `0.999`)의 직접 대비가 **3요소 중 양자화 하나만 빠져도 복리 효과가 붕괴함**을 실증했다.
- **식별 불가 반례**: $g_a$의 극(pole)과 $g_b$의 영점(zero)이 일치하는 극-영점 상쇄(pole-zero cancellation)가 일어나면, 합성 $g_a \circ g_b$의 한켈 행렬에서 해당 모드가 소멸하므로 입력-출력 행동만으로는 두 인수를 유일하게 분리할 수 없다(제어이론의 가제어성·가관측성 경계, Opus R013 D13-05와 독립 일치).

---

## 5. 원리 5 — 4종 간선 라카토슈 반증 및 언제든 유효한 NSKE E-과정

### 정리 5 (임의 정지 시점 오경보 유계 및 4종 간선 무피해 정밀도)
1. **(Anytime-Valid NSKE 반증 검정)** 각 활성 개념 $c$의 비절단·제어변량 보정 상대 초과 위험 $d'_t(c) = (Y_t - b_c)^2 - (Y_t - b_{\text{ref}})^2 - 2(b_{\text{ref}} - b_c)\hat{g}(A_t)$에 대해, 과거 이력 $\mathcal{F}_{t-1}$에만 의존하는 예측 가능(predictable) 베팅 비율 $\lambda_t \in [0, \lambda_{\max}]$와 대칭 유계 변환 $x_t \in [-1, 1]$로 구성한 과정
   $$E_t(c) = \prod_{s=1}^t (1 + \lambda_s x_s)$$
   는 대칭 잡음 영가설 $H_0: \mathbb{E}[d'_t(c) \mid \mathcal{F}_{t-1}] \le \delta$ 아래에서 비음 슈퍼마팅게일($\mathbb{E}_{H_0}[E_t \mid \mathcal{F}_{t-1}] \le E_{t-1}$)을 이룬다. Ville의 부등식에 의해 **임의의 데이터 의존 정지 시점** $\tau$에서:
   $$\mathbb{P}_{H_0}\!\left(\exists t \ge 1 : E_t(c) \ge \frac{1}{\alpha}\right) \;\le\; \alpha.$$
2. **(4종 간선 차등 전파의 최소 부수 피해)** 개념 격자 $\mathcal{G} = (V, E_{\text{op}}, E_{\text{alg}}, E_{\text{prior}}, E_{\text{res}})$에서 핵심 반증된 노드 $c$의 활성 영향 원뿔을
   $$\mathcal{I}(c) = \left\{v \in \text{Reach}_{E_{\text{op}} \cup E_{\text{alg}}^{\text{uncert}}}(c) \;:\; \text{sens}(c \to v) \cdot \Delta_{\text{err}}(c) > \epsilon_{\text{tol}}\right\}$$
   로 정의하고, $E_{\text{res}}$ 형제는 판독 재보정(비파괴), $E_{\text{prior}}$ 및 독립 행동 인증이 있는 $E_{\text{alg}}^{\text{cert}}$는 보존하면, 전파 계산량은 $O(|\mathcal{I}(c)|)$로 유계되며 독립 인증 지식에 대한 부수 파괴율은 항등적으로 `0`이다.

**한계(반례)**: 비대칭 두꺼운 꼬리 잡음에서는 $\tanh$ 대칭 변환의 기댓값이 미세하게 양수가 될 수 있으므로, 실전 배포 시 비대칭 분포에 강건한 Waudby-Smith–Ramdas 자가정규화 베팅 또는 반복/교차 분기 검증을 병행해야 한다. 또한 NSKE 정리 2에 의해 단일 결과 데이터만으로는 모든 후보의 **절대 반증(`REJECT_ABS`)**을 선언할 수 없다.

---

## 6. 원리 6 — 잡음 면역 이중 불확실성 능동 탐구

### 정의 6.1 (이중 불확실성 획득 목적)
각 후보 행동/국면 $a$에서 대수 모델 $\mathcal{A}_{\mathcal{K}}$의 잔차 $r_{t,a} = y_t - \hat{y}_{\mathcal{A}}(x_t, a)$에 대해, 비모수 커널 잔차 예측기 $\mathcal{R}_\perp$의 정확한 **닫힌형 Leave-One-Out (LOO) 오차**를 다음 모자 행렬 항등식으로 계산한다.

$$\text{MSE}_{\text{LOO}}(a) = \frac{1}{n_a} \sum_{i=1}^{n_a} \left(\frac{r_i - (H_a r)_i}{1 - (H_a)_{ii}}\right)^2, \qquad H_a = K_a (K_a + \lambda I)^{-1}$$

이로부터 **잡음 바닥이 제거된 대수 밖 구조적 잔차**를 $\widehat{\mathcal{U}}_{\text{out}}(a) := \max\!\big(0,\; \widehat{\mathrm{Var}}(r_a) - \text{MSE}_{\text{LOO}}(a)\big)$로 정의하고, 최종 탐구 정책은 커버리지 바닥 $\eta > 0$을 갖는 혼합 분포로 둔다:

$$\pi_{\text{dual}}(a) = (1 - \eta) \frac{\widehat{\mathcal{I}}_{\text{within}}(a) + \beta_{\text{out}} \widehat{\mathcal{U}}_{\text{out}}(a)}{\sum_{a'} (\widehat{\mathcal{I}}_{\text{within}}(a') + \beta_{\text{out}} \widehat{\mathcal{U}}_{\text{out}}(a'))} + \frac{\eta}{|\mathcal{U}|}$$

### 정리 6 (잡음 함정 면역성 및 모형 외 구조 검출 일치성)
1. **(고잡음 방해 국면 면역)** 국면 $a_{\text{noise}}$의 잔차가 $x$와 독립인 순수 잡음 $r_i = \varepsilon_i$ ($\mathrm{Var}(\varepsilon_i) = \sigma_{\text{big}}^2 \gg 1$)이면, 임의의 선형 평활기 $H_a$에 대해 $\mathbb{E}[\text{MSE}_{\text{LOO}}(a_{\text{noise}})] \ge \sigma_{\text{big}}^2 = \mathbb{E}[\widehat{\mathrm{Var}}(r)]$이므로, $\widehat{\mathcal{U}}_{\text{out}}(a_{\text{noise}}) \xrightarrow{p} 0$이다. 반면 단순 놀라움(raw MSE)과 선형 예측 분산(Within-Set EIG)은 모두 $\sigma_{\text{big}}^2$에 비례해 폭주한다.
2. **(대수 밖 구조적 잔차 일관 검출)** 국면 $a_{\text{struct}}$가 $\mathcal{A}_{\mathcal{K}}$ 밖의 매끄러운 비선형 신호 $f_\perp(x)$ ($\mathrm{Var}(f_\perp) > 0$)와 작은 잡음 $\sigma^2$을 가지면, 보편 커널 $K_a$의 LOO 오차는 $\sigma^2 + o(1)$로 수렴하므로 $\widehat{\mathcal{U}}_{\text{out}}(a_{\text{struct}}) \xrightarrow{p} \mathrm{Var}(f_\perp) > 0$이 되어 탐구 예산이 자동으로 미발견 구조 국면에 집중된다. $\square$

**한계(반례)**: 표본 수 $n_a$가 너무 작거나($n_a \lesssim 6$) 대수 밖 신호가 커널 대역폭보다 훨씬 높은 고주파 불연속 함수(예: 암호학적 해시, 고차원 희소 패리티)이면 보편 RBF 커널의 LOO 오차가 $\widehat{\mathrm{Var}}(r)$을 넘지 못해 $\widehat{\mathcal{U}}_{\text{out}} = 0$으로 오판할 수 있다. 이 경우 커버리지 바닥 $\eta$가 탐색 기아를 방지하는 최후 안전망 역할을 한다.
