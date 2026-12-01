# R1-03 — Revised Mathematical Principles (Theorems 1R–7R & Adversarial Retractions)

본 문서는 Rev 0([03_NEW_MATHEMATICAL_PRINCIPLES_KO.md](../../docs/03_NEW_MATHEMATICAL_PRINCIPLES_KO.md))의 6개 수학 원리를 적대적으로 재검토하여 **오류를 전면 철회·교정**하고, 재구성된 JEPA 원리와 통합한 **7개의 개정 수학 원리(정리 1R–7R)**를 엄밀히 정식화한다. 모든 정리에서 **정확 성립 조건**, **근사/경험적 성립 경계**, 그리고 **명시적 반례**를 분리한다.

---

## 0. Rev 0 $\to$ Rev 1 정리별 판정 총괄표

| Rev 0 정리 | 감사 결과 | 핵심 결함 / 반례 | Revision 1 개정 정리 |
|---|---|---|---|
| **정리 1** (행동 몫공간 거리 $d_{\text{beh}}$) | **부분 오류 — 철회 및 재정식화** | (1) $d_{\text{beh}} \le 2$ 항등 유계이므로 $\Omega(M^2)$ 발산 주장 거짓; (2) $\varepsilon_0$-클램프 분모가 $(0, \varepsilon_0 e_1, \sqrt{2}\varepsilon_0 e_1)$에서 삼각부등식 위반($+0.076$); (3) $\epsilon$-근접은 비추이적(연쇄 표류). | **정리 1R**: 비정규 힐베르트 반노름 $\rho_{\mathcal{D}}$ + 당김(pullback) 단위구 현 거리 $\bar{\rho}_{\mathcal{D}}$ + 앵커 유계 몫 공 |
| **정리 2** (쌍선형-전환 대수 $\mathcal{B}$) | **성립 범위 축소·정밀화** | 점별 곱의 고차 게이트 $g_i g_j$, 직접 전달항 $d_0$, 상태 차원 $r_1 r_2$ 팽창, 그리고 **HMM 비선형 베이즈 필터와 선형 게이팅의 계산적 비동치성**이 표기 속에 은폐됨. | **정리 2R**: 게이트 단항식 환 생성 닫힘 조건 & HMM 확률 필터와의 계산 경계 분리 |
| **정리 3** (`HSS-KSE` 무오염 정리) | **고정 부분공간 vs 적응 추정기 엄밀 분리** | 데이터 의존 `tau0` 프로파일 최대화, 후보 선별, 사전 총량 정규화, 비정규/이분산 잔차에서는 고정 부분공간 항등식 $\mathbb{E}_{H_0}[\text{BF}]=1$이 그대로 성립하지 않음. | **정리 3R**: 고정 부분공간 정확 항등식 + `tau0` 정확 주변화(`HSS-KSE-R1`) + 비정규/강건 경계 |
| **정리 4** (3요소 복리 필연 정리) | **과장 — 경험적 가설로 격하** | `R1-V3` 루트 수준 요인 분해 결과 Rev 0 이득의 70%+는 onset/tail 인간 단축 사전(`0.889 -> 0.604`). | **정리 4R (가설화 + 스펙트럼 전이 명제)**: 요인 귀속 분해 + 이종 센서 좌표 불변 스펙트럼 원리 |
| **정리 5** (`tanh` e-과정 + 4종 간선 반증) | **핵심 보조정리 오류 — 전면 교체** | `tanh` 변환은 비대칭 영평균 분포에서 $\mathbb{E}[\tanh(X/c)] > 0$ ($\alpha=0.05$에서 오경보율 `92.5%` / `40.0%`). | **정리 5R**: 분포 무가정 아핀 베팅(Waudby-Smith & Ramdas) & 카토니 e-과정(Wang & Ramdas) + 4종 간선 DAG 정확 전파 |
| *(신규 — JEPA 통합)* | **신규 정식화** | 수동 JEPA의 V6a 방해자 포획 + 행동 제어성만의 수동 결합 원인($s_2$) 맹점 + 비선형 좌표 비식별성. | **정리 6R**: 행동-인과 + C-JEPA 결합 영향 부분공간 식별성 & 조건부 혁신 VISReg $O(d)$ 동치성 |
| **정리 6** (LOO 이중 불확실성 탐구) + FWL 분해 | **LOO 해석 교정 & FWL 한계 명시** | $\text{LOO} = \sigma_\varepsilon^2 + \text{Bias}^2 + \text{Var}$이므로 순수 비가약 잡음이 아님; 평면 FWL은 비선형 곱 $z^{\mathcal{K}} \odot z^{\text{free}}$를 포착 못함. | **정리 7R**: LOO 편향-분산-잡음 분해, 교차-세계 Yoked 분리 원리 및 섬유 다발 게이팅 분해 |

---

## 1. 정리 1R — 당김(Pullback) 행동 몫공간 거리와 앵커 유계 개념 공

### 1.1 Rev 0 정리 1에 대한 두 가지 정확한 반례
Rev 0는 $d_{\text{beh}}(\mathcal{O}_1, \mathcal{O}_2; \mu_{\mathcal{D}}) := \frac{\|\mathcal{O}_1 - \mathcal{O}_2\|_{L^2}}{\max(\sqrt{\frac{1}{2}(\|\mathcal{O}_1\|^2 + \|\mathcal{O}_2\|^2)},\; \varepsilon_0)}$로 정의했다.

- **반례 1A (정리 1(2) $\Omega(M^2)$ 발산 주장의 거짓)**: 임의의 힐베르트 공간 원소 $x, y$에 대해 평행사변형 법칙으로 $\|x - y\|^2 \le 2(\|x\|^2 + \|y\|^2)$이므로, $\|\mathcal{O}_1\|^2 + \|\mathcal{O}_2\|^2 \ge 2\varepsilon_0^2$인 모든 영역에서
  $$d_{\text{beh}}(\mathcal{O}_1, \mathcal{O}_2; \mu_{\mathcal{D}}) \le \frac{\sqrt{2(\|\mathcal{O}_1\|^2 + \|\mathcal{O}_2\|^2)}}{\sqrt{\frac{1}{2}(\|\mathcal{O}_1\|^2 + \|\mathcal{O}_2\|^2)}} = 2$$
  로 **항상 $2$ 이하로 유계**되며, $\|\mathcal{O}_2\| \gg \|\mathcal{O}_1\|$이면 극한은 $\sqrt{2} \approx 1.4142$로 포화된다(`R1-P0` 실측: $\sin x$ vs $x-x^3/6$, $M=100$에서 `1.414212`). 따라서 Rev 0 정리 1(2)의 "$\Omega(M^2)$ 발산" 주장은 **전면 철회**한다.
- **반례 1B ($\varepsilon_0$-클램프 분모의 삼각부등식 위반)**: 무클램프 RMS 상대거리 $M_2(x, y) = \frac{\|x-y\|}{\sqrt{\frac{1}{2}(\|x\|^2+\|y\|^2)}}$ 자체는 Hästö(2002)의 $p$-거듭제곱평균 상대거리($p=2 \ge 1$)로서 $0$ 근방 외부에서는 삼각부등식을 만족하지만, **Rev 0처럼 쌍별 분모에 하한 $\max(\cdot, \varepsilon_0)$을 씌우는 순간 삼각부등식이 파괴된다.**
  실제로 $x = 0$, $y = \varepsilon_0 e_1$, $z = \sqrt{2}\varepsilon_0 e_1$ ($\|e_1\|_{L^2} = 1$)을 대입하면:
  $$d_{\text{beh}}(x, z) = \frac{\sqrt{2}\varepsilon_0}{\max(\varepsilon_0, \varepsilon_0)} = \sqrt{2} \approx 1.41421, \qquad d_{\text{beh}}(x, y) + d_{\text{beh}}(y, z) = \frac{\varepsilon_0}{\varepsilon_0} + \frac{(\sqrt{2}-1)\varepsilon_0}{\sqrt{1.5}\,\varepsilon_0} \approx 1.33820$$
  이므로 $d_{\text{beh}}(x, z) - d_{\text{beh}}(x, y) - d_{\text{beh}}(y, z) = +0.07601 > 0$ (`R1-P0` 수치 확인: `+0.0760096`).

### 1.2 개정 정의 및 정리 1R (이중 당김 의사거리와 무표류 앵커 공)
프로브 분포 $\mu_{\mathcal{D}}$ 위 힐베르트 공간 $H = L^2(\mu_{\mathcal{D}})$에서 다음 **두 개의 정확한 의사거리(pseudometric)**를 병용한다.
1. **비정규 힐베르트 연산자 반노름 (절대 에너지·OOD 발산 탐지용)**:
   $$\rho_{\mathcal{D}}(\mathcal{O}_1, \mathcal{O}_2) := \|\mathcal{O}_1 - \mathcal{O}_2\|_{L^2(\mu_{\mathcal{D}})}$$
2. **정규화 단위구 당김(Pullback) 현 의사거리 (척도 불변 형태·정체성 비교용)**:
   $$\Phi_{\varepsilon_0}(\mathcal{O}) := \frac{\mathcal{O}}{\max(\|\mathcal{O}\|_{L^2(\mu_{\mathcal{D}})}, \varepsilon_0)}, \qquad \bar{\rho}_{\mathcal{D}}(\mathcal{O}_1, \mathcal{O}_2) := \|\Phi_{\varepsilon_0}(\mathcal{O}_1) - \Phi_{\varepsilon_0}(\mathcal{O}_2)\|_{L^2(\mu_{\mathcal{D}})}$$

**정리 1R**:
1. **(전역 삼각부등식과 좌표·차원 불변성)** $\rho_{\mathcal{D}}$와 $\bar{\rho}_{\mathcal{D}}$는 $0$과 근영(near-zero) 연산자를 포함한 **모든** $\mathcal{O}_1, \mathcal{O}_2, \mathcal{O}_3 \in L^2(\mu_{\mathcal{D}})$에서 정확한 삼각부등식을 만족한다. 또한 임의의 가역 내부 좌표 변환 $P \in GL(r)$ 및 비관측/비가제어 모드 추가에 대해 $\rho_{\mathcal{D}} = \bar{\rho}_{\mathcal{D}} = 0$이다.
2. **(정확한 OOD 발산 거동)** $\mathcal{O}_1(x)=\sin x$, $\mathcal{O}_2(x)=x - x^3/6$에 대해 $\bar{\rho}_{[-M, M]} \le 2$로 유계되나, 비정규 반노름은 $\rho_{[-M, M]}(\mathcal{O}_1, \mathcal{O}_2) = \Theta(M^3)$으로 발산한다($M=100$ 실측: `67,185.1`).
3. **(앵커 유계 몫 공의 무표류 직경 보증)** 임의의 개념 클러스터 $C$를 고정 증인 앵커 $\mathcal{O}_C^*$ 중심의 반지름 $\epsilon_{\text{id}}/2$ 공 $B_{\bar{\rho}_{\mathcal{D}}}(\mathcal{O}_C^*, \epsilon_{\text{id}}/2)$으로 정의하면, 병합 횟수 $K \to \infty$에 무관하게 클러스터 내 임의의 두 원소 $\mathcal{O}_a, \mathcal{O}_b \in C$는
   $$\bar{\rho}_{\mathcal{D}}(\mathcal{O}_a, \mathcal{O}_b) \le \bar{\rho}_{\mathcal{D}}(\mathcal{O}_a, \mathcal{O}_C^*) + \bar{\rho}_{\mathcal{D}}(\mathcal{O}_C^*, \mathcal{O}_b) \le \epsilon_{\text{id}}$$
   을 만족한다. 즉, 순진한 쌍별 연쇄 병합($\text{diam} \le K\epsilon_{\text{id}}$, `R1-V4` 실측 `0.916`)의 누적 표류가 완전히 차단된다(`R1-V4` 실측 `0.000`).

**증명**: (1) 임의의 단일 인자 사상 $\Phi: X \to H$를 통해 힐베르트 노름을 당겨온 함수 $d_\Phi(x, y) = \|\Phi(x) - \Phi(y)\|_H$는 $H$의 삼각부등식으로부터 즉시 모든 $x, y, z \in X$에서 삼각부등식을 상속한다(`R1-P0` 3,001회 검사 위반 `0`). (2) $\int_{-M}^M (x^3/6)^2 \frac{dx}{2M} = \frac{M^6}{252} \implies \rho_{[-M,M]} = \frac{M^3}{\sqrt{252}} + O(M) = \Theta(M^3)$. (3) 당김 거리 $\bar{\rho}_{\mathcal{D}}$의 삼각부등식 직접 적용. $\square$

**추가 한계(지지 불일치 & 합성 안정성)**:
- 두 개념의 경험 지지 $\mathcal{D}_1, \mathcal{D}_2$가 거의 겹치지 않으면($\mu(\mathcal{D}_1 \cap \mathcal{D}_2) < \delta_{\min}$) 동치 판정을 **유보(`INCOMPARABLE`)**해야 한다.
- 립시츠 상수 $L_2$를 갖는 외부 연산자 $\mathcal{O}_2$에 대해 직렬 합성 안정성은 $\rho_{\mathcal{D}}(\mathcal{O}_2 \circ \mathcal{O}_1, \mathcal{O}_2 \circ \mathcal{O}_1') \le L_2 \, \rho_{\mathcal{D}}(\mathcal{O}_1, \mathcal{O}_1')$로 **비정규 반노름 $\rho_{\mathcal{D}}$** 위에서 성립한다(정규화 $\bar{\rho}_{\mathcal{D}}$는 비선형 합성에서 척도 상실로 립시츠 바운드가 깨질 수 있으므로, 합성 안정성 인증에는 반드시 $\rho_{\mathcal{D}}$를 병용한다).

---

## 2. 정리 2R — 쌍선형-전환 대수의 정확한 닫힘 조건과 HMM 비동치성

Rev 0 정리 2는 LTI, 선택적 상태(SEL), Fliess 쌍선형계, HMM 전환계를 동일한 행렬 표기 $s_t = (A_0 + \sum_j g_{t,j} A_j) s_{t-1} + (B_0 + \sum_j g_{t,j} B_j) v_t$ 안에 넣고 "단일 닫힌 족으로 통합했다"고 주장했다. Revision 1 감사는 이 표기 통합이 감추고 있던 **4가지 대수적·계산적 조건**을 정확히 드러낸다.

### 정리 2R (정확한 닫힘 조건과 계산 경계)
게이트 알파벳 $\mathcal{G} = \{g_{t,1}, \dots, g_{t,q}\}$와 입력 특징 공간 $\mathcal{V}$ 위의 쌍선형-전환 시스템 족 $\mathcal{B}(\mathcal{G}, \mathcal{V})$에 대해:
1. **(직렬 합성과 병렬 합)**: 고정된 게이트 집합 $\mathcal{G}$에서 병렬 합 $\mathcal{O}_1 \oplus \mathcal{O}_2$는 상태 차원 $r_1 + r_2$로 **정확히 닫힌다**. 직렬 합성 $\mathcal{O}_2 \circ \mathcal{O}_1$은 $\mathcal{O}_1$의 직접 전달항 $d_{0,1} \ne 0$이 존재할 경우 $B^{(2)}(g) d_{0,1} v_t$ 항을 만들며, 이는 여전히 $\mathcal{B}(\mathcal{G}, \mathcal{V})$ 안에 닫힌다(상태 차원 $r_1 + r_2$).
2. **(점별 곱 $\mathcal{O}_1 \odot \mathcal{O}_2$의 비닫힘과 단항식 환 확장 조건)**: 두 스칼라 출력 $z_t^{(1)} = C_1 s_t^{(1)} + d_{0,1}^\top v_t$와 $z_t^{(2)} = C_2 s_t^{(2)} + d_{0,2}^\top v_t$의 곱은
   - 크로네커 상태 $s_t^{(1)} \otimes s_t^{(2)}$ ($\dim = r_1 r_2$)뿐 아니라, 교차항 $(C_1 s_t^{(1)})(d_{0,2}^\top v_t)$, $(d_{0,1}^\top v_t)(C_2 s_t^{(2)})$, 그리고 **2차 직접 전달항 $(d_{0,1}^\top v_t)(d_{0,2}^\top v_t)$**를 생성하며,
   - 상태 전이 $(A^{(1)}(g) \otimes A^{(2)}(g))$에서 **2차 게이트 곱 $g_{t,j} g_{t,k}$**가 발생한다.
   따라서 $\mathcal{B}(\mathcal{G}, \mathcal{V})$ 자체는 점별 곱에 대해 **닫혀 있지 않다**. 점별 곱을 포함해 닫히려면 (a) 게이트 공간이 곱셈 반군(단항식 환 $\mathbb{R}[\mathcal{G}]$)으로 확장되고, (b) 입력 특징이 텐서 대수 $\text{Sym}(\mathcal{V})$로 확장되거나 $d_0 = 0$(엄격 인과, strictly proper)이어야 하며, (c) 상태 차원 $r_1 r_2$는 최대 $k$-차 곱에서 $r^k$로 지수 폭발하므로 **쌍선형 평형 절단(Balanced Truncation / Benner–Damm)** 없이는 계산적으로 실현 불가능하다.
3. **(개념 게이팅과 리아푸노프 안정성 경계)**: $\mathcal{O}_1$의 출력 $z_t^{(1)}$을 $\mathcal{O}_2$의 게이트로 넣는 $\text{Gate}(\mathcal{O}_1, \mathcal{O}_2)$는 상태 $s^{(1)}$이 게이트로 승격되므로 원래 입력 게이트 $\mathcal{G}$에 대해서는 **비선형 다항 상태계(state-affine)**가 된다. 또한 각 고정 게이트 행렬 $A(g)$의 스펙트럼 반경이 $\rho(A(g)) < 1$이더라도, 전환 시퀀스의 **결합 스펙트럼 반경(Joint Spectral Radius, JSR)** $\hat{\rho}(\{A(g)\}) \ge 1$이면 장기 동역학이 발산할 수 있다(따라서 장기 안정성 인증은 공통 이차 리아푸노프 조건 $\exists P \succ 0: A(g)^\top P A(g) \preceq \gamma P$, $\gamma < 1$ 또는 노름 축소 $\|A(g)\|_2 < 1$을 요구한다).
4. **(HMM 확률 추론과의 계산 원리 분리)**: HMM 사후 믿음 $\pi_{t,m} = P(z_t = m \mid o_{1:t})$를 게이트 $g_{t,m} = \pi_{t,m}$에 대입해 적는 것은 **표기상의 동형**일 뿐 **계산 원리의 통합이 아니다**. $\pi_t$의 갱신식
   $$\pi_{t,m} = \frac{p(o_t \mid m) \sum_{k} T_{k,m} \pi_{t-1, k}}{\sum_{m'} p(o_t \mid m') \sum_{k} T_{k,m'} \pi_{t-1, k}}$$
   은 관측 우도 곱과 정규화 나눗셈을 포함하는 **비선형 확률 베이즈 필터**이며, 선형/쌍선형 상태공간 대수로 환원되지 않는다. 따라서 `NOUS-QJEPA`는 (i) **연속/게이팅 잠재 동역학 대수**와 (ii) **이산 레짐/불확실성 추론(확률 필터 + 에너지 기반 JEPA 잠재 변수)**을 억지 합병하지 않고, 단일 변분 자유에너지 아래 두 직교 역할로 분리 통합한다. $\square$

---

## 3. 정리 3R — 고정 부분공간 베이즈 인자 항등식 vs 적응 전체 추정기(`HSS-KSE-R1`)

Rev 0 정리 3은 고정 부분공간 $U$에 대한 정확한 항등식 $\mathbb{E}_{H_0}[\text{BF}(U)] = 1$을 증명한 뒤, 실제 구현인 `fit_hss_kse`(데이터 의존 `tau0` 프로파일 최대화, 후보 선별, 반복 검정 포함) 전체에 동일한 유한 표본 FWER 상계가 보장되는 것처럼 서술했다. 이를 엄밀히 분리하고, 실제 구현 자체를 수학적 정리에 최대한 밀착하도록 **정확 주변화(`HSS-KSE-R1`)**로 개조한다.

### 정리 3R (고정-적응 경계 및 정확 주변화 `HSS-KSE-R1`)
1. **(정확 유한 표본 항등식의 엄밀 성립 범위)**: 사전 고정된(데이터 독립) 정규직교 부분공간들 $\{U_k\}_{k=1}^K$와 사전 고정된 일반 기저-커널 하이퍼파라미터 혼합 $\{(h_b, w_b)\}_{b=1}^B$ ($\sum_b w_b = 1$) 및 사전 고정된 $g$-혼합 $\{(g_j, \omega_j)\}$에 대해, 잔차가 정확히 등방 정규 영가설 $H_0: r \sim \mathcal{N}(0, \sigma^2 I_m)$를 따를 때만 다음이 **정확히** 성립한다.
   $$\text{BF}_{\text{marg}}(U_k) := \frac{\sum_{b=1}^B w_b \, p(y \mid H_k, h_b)}{\sum_{b=1}^B w_b \, p(y \mid H_{\text{gen}}, h_b)} \quad \text{는 } H_{\text{gen}} \text{ 하에서 } \mathbb{E}_{H_{\text{gen}}}[\text{BF}_{\text{marg}}(U_k)] = 1$$
   그리고 사전 총량 정규화 $\pi(H_{\text{gen}}) = 1 - \alpha_0$, $\sum_{k=1}^K \pi(H_k) = \alpha_0$ (라이브러리 성장 시 $\pi(H_k) \propto \frac{\alpha_0}{K_{\text{eff}}}$, 예컨대 $\sum_{k=1}^\infty \frac{6}{\pi^2 k^2} = 1$의 알파-지출 또는 균등 $1/K$ 분할)을 사용하면, 사후 확률 $\mathbb{P}(H_k \mid y) > 1/2$ 또는 전체 지식 사후 질량 $\mathbb{P}(\neg H_{\text{gen}} \mid y) > 1/2$ 판정 규칙의 FWER은 모든 유한 표본 $m > r$과 모든 $K \ge 1$에서
   $$\mathbb{P}_{H_{\text{gen}}}\!\left(\sum_{k=1}^K \pi(H_k) \text{BF}_{\text{marg}}(U_k) > \pi(H_{\text{gen}})\right) \le \frac{\sum_{k=1}^K \pi(H_k)\cdot 1}{1 - \alpha_0} = \frac{\alpha_0}{1 - \alpha_0}$$
   로 **정확히 유계**된다(특히 $\alpha_0' = \frac{\alpha}{1+\alpha}$ 설정 시 FWER $\le \alpha$ 정확 보증!).
2. **(왜 Rev 0 프로파일 최대화 및 데이터 의존 선별이 항등식을 깨는가)**:
   - 데이터로 `tau0`를 프로파일 최대화($\max_b p(y \mid H_k, h_b)$)하면 $\mathbb{E}[\max_b \text{BF}_b] > 1$이 되어 보수성이 깨진다. **`HSS-KSE-R1`은 프로파일 최대화를 제거하고 `tau0` 격자 전체에 대한 정확 주변 로그-합-지수(log-sum-exp) 적분으로 교체했다.**
   - 동일 데이터 $y$를 보고 상위 $M$개 후보 $U_k$를 탐욕적으로 선별(post-selection)하면 유효 다중성은 $M$이 아니라 **선별 전 전체 탐색 풀 크기 $K_{\text{total}}$**로 보정해야 하며, 그렇지 않으면 선택 편향이 발생한다. 따라서 `HSS-KSE-R1`은 선별 전 전체 후보 수 $K_{\text{total}}$에 대해 사전 질량 $\alpha_0$를 배분한다.
   - 반복 검정(생애 $t = 1, 2, \dots$에 걸친 라이브러리 확장)에서는 각 생애의 신규 관측 데이터가 독립이므로 **생애당 조건부 오활성률**은 $\le \alpha$로 유지되나, $T$개 생애에 걸친 누적 1회 이상 오활성 확률은 최대 $1 - (1-\alpha)^T \approx T\alpha$로 커진다(따라서 장기 영구 등록 전에는 `HOLD` $\to$ 독립 검증 승격 관문이 필수다).
3. **(비정규·이분산 잔차의 명시적 한계 및 강건화)**:
   잔차가 두꺼운 꼬리(Student $t_3$)나 입력 의존 이분산(heteroskedastic)일 때는 $R_U^2 \sim \text{Beta}(\frac{r}{2}, \frac{m-r}{2})$가 더 이상 정확히 성립하지 않으므로 위 유한 표본 항등식은 **엄밀 보증이 아닌 근사적 성질**로 축소된다. 이를 완화하기 위해 `HSS-KSE-R1`은 선택적 **Huber IRLS 가중 잔차화**를 제공하며, `R1-V2` 실증에서 $t_3$ 및 이분산 스트레스 하에서도 `Marg-Gauss`와 `Marg-Huber` 모두 $K=24$ 오활성률 `0.0%`(대비 SBL `100%`) 및 학습 잡음 부모 전이 `0.138 / 0.148` (`15~16/16` 승)을 기록했다. 단, 극단적 코시(Cauchy) 이상치나 의도적 적대 오염에서는 여전히 분포 무가정 e-과정(정리 5R)과 결합한 사후 검증이 필요하다. $\square$

---

## 4. 정리 4R (격하 및 재정식화) — 자연 다생애 인수분해 가설과 이종 센서 원리 전이

- **Rev 0 정리 4의 격하 선언**: Rev 0의 "자연 다생애 복리 성장 3요소 필연 정리"는 `R1-V3`의 루트 독립($n=16$) 요인 분해 감사 결과, 범용 역합성곱+양자화(`GenFQ`)의 순수 효과가 누적 `0.889` (`CI [0.787, 1.004]`)에 불과하고 Rev 0의 `0.604` 중 70%+가 onset/tail 인간 단축 사전에서 왔음이 밝혀졌으므로 **수학 정리 지위를 철회하고 "경험적 메커니즘 가설 4R-A"로 격하**한다.
- **가설 4R-A (범용 다생애 인수분해의 실제 병목)**: 고립 부모 없는 자연 다생애에서 진정한 복리 가속이 일어나려면 (1) 신뢰 보정(`HSS-KSE-R1`), (2) 공통 인수 추출, (3) 정밀도 보존 정규화가 필요하지만, **고정 인간 단축 사전 없이 유한 표본 잡음 아래 공통 원시 생성자를 $O(1/\sqrt{n})$보다 정밀하게 복원하는 비지도 분해 알고리즘 자체가 미해결 난제**다.
- **명제 4R-B (이종 센서 행렬 간 좌표 불변 스펙트럼 원리 전이)**: 서로 다른 미지 가역/직교 센서 혼합 행렬 $Q_\ell \in \mathbb{R}^{D \times d}$ ($\ell = 1, 2, 3, 4$)을 통해 관측되는 다생애 동역학 $o_t^{(\ell)} = Q_\ell s_t + \epsilon_t$, $s_{t+1} = A^* s_t + B^* a_t$에서, 각 생애의 잠재 전이 추정 행렬 $\hat{A}^{(\ell)} \approx R_\ell A^* R_\ell^{-1}$의 **고유값 스펙트럼 $\text{spec}(\hat{A}^{(\ell)})$과 특성다항식 계수**는 센서 혼합 $Q_\ell$ 및 내부 회전 $R_\ell$에 완전히 불변이다. 따라서 Core는 호환 불가능한 센서 좌표를 가진 여러 생애로부터 공통 스펙트럼 법칙 $\hat{\lambda}^*$를 추출하여 새 센서 행렬 $Q_4$의 소표본 학습을 정규화할 수 있다(`R1-V3` 실측: 고유값 복원 평균 절대오차 `0.063`, 4번째 생애 전이 `0.912`, `CI [0.767, 1.084]` — 가능성 확인, 방향성 수준).

---

## 5. 정리 5R — 분포 무가정 상시 유효 e-과정과 자율 4종 간선 반증

### 5.1 Rev 0 `tanh` e-과정의 전면 철회 (비대칭 영평균 반례)
Rev 0 정리 5는 비절단 상대 초과위험 $d'_t$에 대해 $\mathbb{E}[d'_t \mid \mathcal{F}_{t-1}] \le 0$이면 `tanh` 변환 곱과정 $E_t = \prod_{s \le t} (1 + \lambda_s \tanh(d'_s / c_s))$가 초마팅게일을 유지한다고 주장했다. **이는 거짓이다.**
- **반례**: $X_t = +1$ (확률 $0.95$), $X_t = -19$ (확률 $0.05$)인 분포를 보자. $\mathbb{E}[X_t] = 0.95 - 0.95 = 0$ (정확한 영가설 $H_0$!). 실제로 제곱 예측오차 차이 $(y-\hat{y}_1)^2 - (y-\hat{y}_2)^2$는 본질적으로 강하게 비대칭이다.
- 그러나 임의의 유한 양수 척도 $c > 0$에 대해 $\tanh(u)$는 $u > 0$에서 오목하고 $u < 0$에서 볼록하며 포화하므로, $c = 2.5\sqrt{19} \approx 10.90$에서:
  $$\mathbb{E}[\tanh(X_t / c)] = 0.95 \tanh(1/10.90) + 0.05 \tanh(-19/10.90) = 0.0869 - 0.0470 = +0.0399 > 0!$$
- 따라서 임의의 양의 베팅 $\lambda > 0$에서 $\mathbb{E}[1 + \lambda \tanh(X_t/c)] > 1$이 되어 초마팅게일이 붕괴하고 $E_t \to +\infty$로 폭발한다(`R1-P0` 실측, $\alpha=0.05$: 동일 고정 베팅 오경보율 **`92.5%`**, Rev 0 원 적응 베팅 오경보율 **`40.0%`**!).

### 5.2 정리 5R (분포 무가정 상시 유효 e-과정 — 대칭성 가정 완전 제거)
$\mathcal{F}_{t-1}$-가측 예측 가능 베팅 $\lambda_t \ge 0$과 비대칭 임의 분포의 상대 초과위험 $X_t$ ($\mathbb{E}[X_t \mid \mathcal{F}_{t-1}] \le \delta$)에 대해:
1. **(유계 아핀 베팅 e-과정 — Waudby-Smith & Ramdas, 2024)**: $X_t \in [-B, B]$가 유계이고 $\lambda_t \in [0, 1)$이면,
   $$E_t^{\text{aff}} := \prod_{s=1}^t \left(1 + \lambda_s \frac{X_s - \delta}{B + |\delta|}\right)$$
   는 대칭성 가정 없이 **모든** 유계 분포에서 정확한 비음 초마팅게일($\mathbb{E}[E_t^{\text{aff}} \mid \mathcal{F}_{t-1}] \le E_{t-1}^{\text{aff}}$)이다.
2. **(비유계 카토니 e-과정 — Wang & Ramdas, 2023)**: $X_t$가 비유계이되 2차 모멘트 상계 $\mathbb{E}[(X_t-\delta)^2 \mid \mathcal{F}_{t-1}] \le v$를 만족하면, 카토니 영향함수 $\psi(u) = \log(1 + u + u^2/2)$ ($u \ge 0$), $-\log(1 - u + u^2/2)$ ($u < 0$)는 모든 $u \in \mathbb{R}$에서 $\exp(\psi(u)) \le 1 + u + u^2/2$를 항등적으로 만족하므로,
   $$E_t^{\text{Cat}} := \prod_{s=1}^t \frac{\exp(\psi(\lambda_s (X_s - \delta)))}{1 + \frac{1}{2}\lambda_s^2 v}$$
   는 **임의의 비유계·비대칭 분포**에서 정확한 비음 초마팅게일이다.
3. **(Ville 부등식 보증)**: 두 과정 모두 임의의 정지시각 $\tau$에서 $\mathbb{P}_{H_0}(\exists t \ge 1 : E_t \ge 1/\alpha) \le \alpha$를 정확히 보증한다(`R1-P0` 비대칭 반례 실측: Affine `0.5%`/`3.5%`, Catoni `2.5%`/`0.0%` $\le 5\%$). $\square$

---

## 6. 정리 6R — 행동-인과 + C-JEPA 결합 영향 식별성 및 조건부 혁신 VISReg

**정리 6R (무라벨 혼합 감각에서의 인과 부분공간 회복 및 방해자 배제)**:
미지 가역 혼합 행렬 $Q \in \mathbb{R}^{D \times D}$로 섞인 관측 $o_t = Q [s_t^{\text{ctrl}};\; s_t^{\text{coup}};\; d_t^{\text{slow}};\; \eta_t]$를 고려하자. 여기서:
- $s_t^{\text{ctrl}}$: 행동 $a_t$가 전이 분포를 변화시키는 행동 제어 잠재 변수,
- $s_t^{\text{coup}}$: 행동이 직접 제어하지 않으나 $s_{t+1}^{\text{ctrl}}$의 조건부 전이 분포에 인과적으로 결합하는 수동 자율 원인,
- $d_t^{\text{slow}}$: 높은 자기상관($\rho \to 1$)을 가지나 $(a_t, s_t^{\text{ctrl}})$와 통계적·인과적으로 독립인 느린 무관 방해자,
- $\eta_t$: 백색 감각 잡음.

이때 다음이 성립한다:
1. **(수동 JEPA 실패 — PR001 V6a 일반화)**: 행동 무관 최소 예측오차 스펙트럼 목적 $\min_W \mathbb{E}\|W^\top o_{t+1} - P W^\top o_t\|^2$ (단위 공분산 제약)은 최대 정준상관(최대 $\rho$)을 갖는 $d_t^{\text{slow}}$를 최우선 추출한다.
2. **(행동 개입 초과 분산 $\Delta\Sigma_{\text{act}}$의 방해자 소거)**: 행동별 조건부 공분산의 평균 $\bar{\Sigma}_{\text{cond}} = \mathbb{E}_a[\text{Cov}(o_{t+1} \mid o_t, a_t=a)]$과 주변 예측 잔차 공분산 $\Sigma_{\text{marg}} = \text{Cov}(o_{t+1} \mid o_t)$의 차이
   $$\Delta\Sigma_{\text{act}} := \Sigma_{\text{marg}} - \bar{\Sigma}_{\text{cond}} = \text{Cov}_{a_t}\!\left(\mathbb{E}[o_{t+1} \mid o_t, a_t]\right) \succeq 0$$
   는 $d_t^{\text{slow}}$와 $\eta_t$ 방향에서 **정확히 $0$**이며, 정확히 $Q \cdot \text{span}(s^{\text{ctrl}})$ 위에 지지된다.
3. **(C-JEPA 결합 영향 $\Sigma_{\text{coup}}$의 수동 원인 $s_t^{\text{coup}}$ 회복)**: 추출된 행동 제어 섬유 $z_t^{\text{ctrl}}$의 조건부 예측 잔차(선형 및 행동-상호작용 잔차) $e_{t+1}^{\text{ctrl}}$과 직교 보공간 관측 $o_t^\perp$ 간의 상호 예측 공분산(C-JEPA 블록 마스킹 에너지의 2차 스펙트럼 대응물)
   $$\Sigma_{\text{coup}} := \text{Cov}(o_t^\perp, e_{t+1}^{\text{ctrl}}) \, \text{Cov}(e_{t+1}^{\text{ctrl}})^{-1} \, \text{Cov}(e_{t+1}^{\text{ctrl}}, o_t^\perp)$$
   는 $d_t^{\text{slow}}$와 $\eta_t$에서 정확히 $0$이며, $s_t^{\text{coup}}$이 $s_{t+1}^{\text{ctrl}}$에 비영(nonzero) 인과 민감도를 가지는 모든 방향을 회복한다(`R1-V1` 실측: `NOUS-QJEPA` 3D $R^2 = 0.888$, 수동 원인 $s_2$ $R^2 = 0.576$, 방해자 누출 $0.155$ vs 수동 JEPA $0.946$).
4. **(조건부 혁신 VISReg의 $O(d)$ 식별성 — Klindt, LeCun & Balestriero 2025/2026 계승 확장)**: 인증된 지식 섬유 $z_t^{\mathcal{K}}$가 주어졌을 때, 자유 섬유 $z_t^{\text{free}}$의 조건부 1-스텝 혁신 잔차 $e_{t+1}^{\text{free}} = z_{t+1}^{\text{free}} - \mathbb{E}[z_{t+1}^{\text{free}} \mid z_t^{\text{free}}, z_t^{\mathcal{K}}]$에 등방 가우시안 정규화(VISReg/Epps–Pulley)를 부과하면, (a) 표현 붕괴가 EMA 없이 차단되고, (b) 느린 자기상관 방해자의 정적 분산 우위가 혁신 차분에서 소거되며, (c) 비선형 좌표 모호성이 $O(d_{\text{free}})$ 직교 회전군으로 축소되고, (d) 이미 $z_t^{\mathcal{K}}$가 설명하는 지식 방향의 중복 재발견이 억제된다. $\square$

---

## 7. 정리 7R — LOO 오차의 정확한 분해, 교차-세계 Yoked 분리 및 FWL 경계

### 7.1 Rev 0 정리 6의 LOO 해석 교정
Rev 0는 커널 능선 회귀의 LOO 오차 $\hat{\sigma}_{\text{LOO}}^2 = \frac{1}{n}\sum_i \left(\frac{r_i}{1 - H_{ii}}\right)^2$를 "순수 비가약 알레아토릭 잡음 바닥"으로 해석했다. **이는 수학적으로 부정확하다.**
임의의 선형 평활기 $\hat{y} = H y$ ($y = f^* + \varepsilon$, $\text{Var}(\varepsilon) = \sigma_\varepsilon^2 I$)에서 기대 LOO 오차는 정확히 세 항으로 분해된다:
$$\mathbb{E}[\hat{\sigma}_{\text{LOO}}^2] \;=\; \underbrace{\sigma_\varepsilon^2}_{\text{순수 비가약 잡음}} \;+\; \underbrace{\frac{1}{n}\sum_{i=1}^n \left(\frac{((I-H)f^*)_i}{1 - H_{ii}}\right)^2}_{\text{평활 편향}^2\text{ (구조적 미모델링!)}} \;+\; \underbrace{\frac{\sigma_\varepsilon^2}{n}\sum_{i=1}^n \frac{\|H_{i,-i}\|_2^2}{(1 - H_{ii})^2}}_{\text{유한 표본 추정 분산}}$$
따라서 LOO는 **충분히 유연한 국소 비모수 커널에서 $n \to \infty$일 때만 $\sigma_\varepsilon^2$에 근접**하며, 유한 표본에서는 구조적 편향과 추정 분산이 섞여 있다.
- **Rev 1 교정**: `QJEPAAdaptiveInquirer`는 LOO 단독 추정 대신 **(i) 최근 이동창(windowed) 구조적 잠재 잔차 $\Delta_{\text{struct}}(r)$** (단기 예측기 vs 기준선 모델의 온라인 개선 가능 잔차)와 **(ii) 온라인 학습 진전도(Learning Progress, 최근 오차 감소율)**를 결합한다. 순수 잡음 함정에서는 오차가 크지만 학습 진전도와 구조적 잔차 개선이 $0$으로 수렴하므로, LOO 편향에 속지 않고 잡음 함정을 회피한다(`R1-V6` 실측: 잡음 함정 낭비 `17.2%` vs Within-EIG `42.1%`).

### 7.2 비정상 전이 세계와 교차-세계 Yoked 대조 원리
고정된 숨은 레짐 위치 세계에서 같은 세계의 과거 Yoked 궤적과 비교하면, "적응 정책의 폐루프 가치"와 "단순히 좋은 영역에 표본이 많았던 정적 분포 효과"가 뒤섞인다.
- **교차-세계 Yoked 대조(Cross-Universe Yoked Control)**: Phase 2에서 숨은 비선형 레짐이 무작위 신규 팔로 이동할 때, **다른 독립 루트 $r'$의 Phase 2 탐구 스케줄을 그대로 재생**하면 주변 탐구 통계량·예산 분포는 완전히 동일하되 현재 세계 $r$에 대한 폐루프 적응만 정확히 $0$이 된다. `R1-V6`에서 `QJEPA-Adaptive`는 교차-세계 Yoked 대비 NMSE **`0.311` (`CI [0.158, 0.611]`, `14/16` 승)**로 순수 폐루프 적응 이득을 분리 입증했다.

### 7.3 FWL 정적 선형 직교화의 경계 $\to$ 섬유 다발 비선형 게이팅
정적 FWL 분해 $y = X_{\mathcal{K}} \beta + r_\perp$는 미지 원인 $u_{\text{unk}}$가 알려진 개념 $z^{\mathcal{K}}$와 **가법적(additive)**으로 결합할 때만 충분하다. 만약 참 동역학이 $y = f(z^{\mathcal{K}}) + g(z^{\mathcal{K}}) \cdot h(u_{\text{unk}})$처럼 **비선형 곱·게이팅 상호작용**을 가지면, 선형 잔차 $r_\perp$는 $z^{\mathcal{K}}$에 조건부 이분산으로 숨어버려 평면 FWL로 복원되지 않는다. 이것이 바로 `NOUS-QJEPA`가 평면 FWL을 넘어 **게이팅 결합 예측기 $F_{\mathcal{K}}(z^{\mathcal{K}}, a) + G_{\mathcal{K}}(z^{\mathcal{K}}, a) \odot P_\phi(z^{\text{free}}, a)$**를 채택하는 근본적 수학 이유다.
