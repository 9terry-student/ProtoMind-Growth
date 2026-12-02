# Phase 1 독립 수학 연구: 표준 JEPA의 한계와 Canonical Operator JEPA (CO-JEPA)

- 연구 식별자: `P1ST-001` (개정판 v2 — 독립 적대적 수학 검토 `p1st001-math-adversarial-review`의 P1 12건·P2·P3 전수 반영, `DESIGN_LOG` D-002)
- 작성 원칙: 연구 규칙 §6에 따라 **정의(Definition), 가정(Assumption), 정리(Theorem), 증명(Proof), 반례(Counterexample), 근사 알고리즘(Approximation Algorithm), 미해결 문제(Open Problem)**를 엄격히 구분한다.
- **연구 범위 정직성 선언**: 본 문서의 정리 T2a·T2b·T3·T4는 **모집단·무오차 조건부 유일성 및 부분공간 배제 정리**다. 유한 표본 비경사 학습기(ACOR-V2)는 이 원리에서 도출된 **유한 표본 아핀-좌표 탐색 알고리즘**이며, 검증 지표만으로 유한 오차 순화나 전역 외삽이 수학적으로 보장되지 않는다(반례 C5–C7 참조).

---

## 1. 핵심 질문과 형식적 정의

### 정의 D1 (외생 무작위 개입 단일 기초도구 환경)
단일 기초도구 환경은 튜플 $(\mathcal{S}, \mathcal{A}, F, \mathcal{N}, G, \mathcal{E}, h, \Psi, \varepsilon)$로 정의된다.
- 잠재 도구 상태 $s_t \in \mathcal{S} \subset \mathbb{R}$ (Phase 1 스칼라).
- **외생 무작위 행동(Exogenously Randomized Action)** $a_t \in \mathcal{A} = \{0, \dots, M-1\}$: 모든 스텝에서 $a_t \perp\!\!\!\perp (s_t, \nu_t, e_t, \varepsilon_t)$이며, 모든 $a \in \mathcal{A}$에 대해 $P(a_t = a) > 0$이다. (외생 무작위화가 없으면 관측 조건부 회귀가 인과 효과를 식별하지 못한다: 반례로 상태 부호에 따라 $s'=s$ 또는 $s'=2s$이고 행동 로그가 부호 지시자이면 행동 개입 효과는 $0$이나 행동별 기울기 적합은 완벽하다.)
- 도구 전이 $s_{t+1} = F(s_t, a_t)$.
- **행동 독립적 방해변수(Nuisance)** $\nu_t \in \mathcal{N} \subset \mathbb{R}^{d_\nu}$: 전이 $\nu_{t+1} = G(\nu_t, \xi_t)$는 $(s_t, a_t)$와 독립이다. 결정론적 선형/비선형 진동자 및 정적 에피소드 오프셋을 포함한다.
- **무기억 행동 메아리(Memoryless Action Echo)** $e_t \in \mathcal{E} \subset \mathbb{R}^{d_e}$: $e_{t+1} = h(a_t)$로 이전 상태 $(s_t, e_t)$에 의존하지 않는다.
- 원시 감각 관측 $x_t = \Psi(s_t, \nu_t, e_t) + \varepsilon_t \in \mathbb{R}^D$, 여기서 양의 세계(SOW-1..3)의 $\Psi$는 $(s, \nu, e)$에 대해 매끄러운 단사(invertible onto its image) 사상이어서 무잡음 관측에서 $s_t$가 식별 가능하다. $\varepsilon_t$는 영평균 독립 관측 잡음이다. **유한 2차 모멘트 가정**: 분석에 등장하는 모든 표현과 특성 사상은 유한 2차 모멘트를 갖는다.

### 정의 D2 (단순 예측 vs 구조적 이해 — 운영적 기능 기준)
- **단순 예측(Mere Prediction)**: 훈련 분포 위의 1-step 관측 예측 오차 또는 비제약 잠재 예측 오차를 최소화하는 매핑의 학습.
- **구조적 이해(Structural Understanding — Phase 1 운영 기준)**: 원시 관측 전이만으로 인코더 $\phi: \mathcal{X} \to \mathbb{R}$와 방향 보존 아핀 연산자 가족 $\{T_a(z) = A_a z + b_a,\; A_a > 0\}_{a \in \mathcal{A}}$를 학습하여 다음 6가지 기능 시험을 통과하는 것(단, 기능적 정확도와 강력 기준선 대비 우위는 P12에 따라 별도 지표로 분리 보고한다):
  1. **연산자 동변성**: 관측 지지집합 위에서 $\phi(x_{t+1}) \approx A_{a_t}\phi(x_t) + b_{a_t}$.
  2. **고정 상태 방해변수 개입 불변성 및 OOD 이동 시험**: 잠재 도구 상태 $u$를 **동일하게 고정**한 채 방해변수·메아리 $(\nu, e)$만 독립/OOD 분포로 바꾼 쌍 $(x^{(1)}, x^{(2)})$에 대해, 동결 훈련 게이지로 환산한 코드 변화량 $\operatorname{RMSE}(\hat{u}^{(1)} - \hat{u}^{(2)}) / \operatorname{sd}(u)$를 직접 측정한다(동변성 잔차만으로는 반례 C7의 정적 방해변수 오염을 감지할 수 없기 때문). 추가로 OOD 방해변수 이동 하의 다중 스텝 롤아웃 오차를 함께 측정한다.
  3. **유한 지평 다중 스텝 합성 롤아웃**: 별도의 평가 에피소드($k = 2, 5, 8$)에서 $T_{a_{k-1}} \circ \dots \circ T_{a_0}(\phi(x_0))$의 기능적 NMSE를 측정하고, 동일 용량의 강력 기준선과 비교 보고한다.
  4. **게이지 불변 대수 관계 판별 및 독립 평가기 상태 교차 검증**: 훈련 분포에서 표준화된 좌표($\mathbb{E}[z]=0, \operatorname{Var}(z)=1$, 부호 $\pm 1$만 자유) 위에서 두 행동 단어 $w_1, w_2$의 $L^2(\mathcal{N}(0,1))$ 연산자 거리
     $$\Delta(w_1, w_2) := \sqrt{(A_{w_1} - A_{w_2})^2 + (b_{w_1} - b_{w_2})^2}$$
     (부호 반전에 불변)로 선언된 단어 예산(길이 1·2 모든 행동 단어)과 사전등록 허용오차($\tau_{\text{alg}} = 0.12$) 아래 항등원·역원·교환·비교환·2-step 동치를 판별한다. 독립 교차 검증은 원시 감각 $x$가 아닌 **평가기 전용 잠재 도구 상태 $u$**에서 수행한다(서로 다른 마지막 행동을 가진 동치 단어는 메아리 채널 $e$가 달라 원시 $x$가 다르기 때문).
  5. **식별 가능한 관계 전이 및 유한 목표 계획**:
     - **2-pair 일반 아핀 관계 전이**: 미경험 신규 아핀 행동 $a_{\text{new}}$에 대해 서로 다른 두 출발점의 관측 쌍 $(x_0 \to x_1), (x'_0 \to x'_1)$ ($|\phi(x_0) - \phi(x'_0)| > \tau_{\text{sep}}$)으로 $(\hat{A}_{\text{new}}, \hat{b}_{\text{new}})$를 유일하게 추론해 세 번째 미경험 상태 $x_2$에 적용한다.
     - **유한 지평 도달 가능 목표 계획**: 최대 길이 $L_{\max}=3$의 미경험 도달 가능 단어로부터 생성된 $(x_{\text{start}}, x_{\text{goal}})$에 대해 허용 오차 $\tau_{\text{goal}} = 0.15$ 이내로 도달하는 행동 열을 잠재 연산자 대수로 탐색한다.
  6. **관측 지지집합 기반 자기 반증(`APPROVED` / `ABSTAIN` / `UNAVAILABLE`)**: 학습·선택에 쓰지 않은 독립 검증 에피소드 분할에서 1차원 방향 보존 아핀 연산자 가설이 기각되면 `ABSTAIN`, 수치·표본·분모 전제가 깨지면 `UNAVAILABLE`을 출력한다. 양의 세계 통과율(coverage)과 음의 세계 기각률을 함께 보고한다.

### 정의 D3 (방향 보존 아핀 공액 스칼라 도구)
도구 $(\mathcal{S}, \mathcal{A}, F)$가 **방향 보존 아핀 공액($Aff^+(1)$-conjugate)**이라 함은, 연속 단사 사상 $u: \mathcal{S} \to \mathbb{R}$과 각 행동 $a \in \mathcal{A}$의 계수 $(\gamma_a, \delta_a) \in \mathbb{R}_{>0} \times \mathbb{R}$가 존재하여
$$u\bigl(F(s, a)\bigr) = \gamma_a\, u(s) + \delta_a \qquad \forall s \in \mathcal{S},\; a \in \mathcal{A}$$
가 성립하는 것이다. 방향 보존 제약($A_a > 0$)을 학습기에도 동일하게 적용하여 반사($A_a = -1$) 및 축퇴($A_a = 0$) 해를 배제한다.

### 정의 D4 (CO-JEPA 관측 에너지와 특성공간 투영 이차형식)
표현 $\phi: \mathcal{X} \to \mathbb{R}$와 방향 보존 아핀 연산자 $T_a(z) = A_a z + b_a$ ($A_a > 0$)에 대해:
1. **행동 조건부 연산자 잔차**: $E_{\text{act}}(\phi, T) := \mathbb{E}[(\phi(x_{t+1}) - (A_{a_t}\phi(x_t) + b_{a_t}))^2]$.
2. **스칼라 행동 맹목(Null) 잔차**: $E_{\text{null}}(\phi) := \min_{A_\emptyset, b_\emptyset} \mathbb{E}[(\phi(x_{t+1}) - (A_\emptyset \phi(x_t) + b_\emptyset))^2]$.
   - *중요 성질(프로파일드 비이차성)*: 유한 기저 $\phi(x) = w^\top \tilde\psi(x)$에서 $E_{\text{null}}(w) = w^\top C_{11} w - \frac{(w^\top C_{01} w)^2}{w^\top C_{00} w}$는 $w$의 고정 이차형식이 **아니다** (예: 독립 표준화 $(X, Y)$에서 $\psi=(X,Y)$, $\psi'=(X,-Y)$이면 두 축에서 $0$이고 $(1,1)$에서 양수). 따라서 $A_\emptyset$를 고정한 행렬을 분모로 쓰면 $E_{\text{null}}(w)$의 상계가 되어 행동 맹목 특징을 잘못 우대할 수 있다.
3. **특성공간 행동 맹목 잔차 이차형식 (비경사 해법의 정확한 분모)**:
   위 비이차성 결함을 근본적으로 제거하기 위해, **출발 특성 $\Psi_0$와 도착 특성 $\Psi_1$을 각각 별도 중심화**(null 선형 회귀에 절편 포함!)한 $\Psi_{0,c}, \Psi_{1,c}$에 대해, 보존된 유한 $p$차원 특성 공간 $\operatorname{span}(\Psi_{0,c})$ 위로의 **비정규화 직교 투영($\lambda_0 = 0$, 잘 조건화된 PCA 백색화 기저 위 최소제곱)** 잔차 행렬
   $$E_{\text{null}}^{\text{feat}}(w) := \min_{v \in \mathbb{R}^p,\; c \in \mathbb{R}} \mathbb{E}\left[\bigl(w^\top \tilde\psi(x_{t+1}) - v^\top \tilde\psi(x_t) - c\bigr)^2\right] = w^\top S_{\text{null}} w, \qquad S_{\text{null}} := C_{11} - C_{10} C_{00}^+ C_{01} \succeq 0$$
   를 사용한다. $S_{\text{null}}$은 $w$에 의존하지 않는 **고정 대칭 PSD 행렬**이며 $E_{\text{null}}^{\text{feat}}(w) \le E_{\text{null}}(w)$다. $\lambda_0 = 0$이므로 다음 스텝 값이 보존된 유한 특성 공간 $\operatorname{span}(\Psi_{0,c})$ 안에 정확히 놓이는 모든 결정론적 방해변수(선형·2D 진동자·정적 오프셋 및 해당 유한 공간 내 비선형 함수)는 정확히 $w^\top S_{\text{null}} w = 0$이 된다(유한 기저 바깥의 임의 비선형 함수까지 제거한다고 주장하지 않는다).
4. **상태 맹목(No-State) 잔차 이차형식**:
   $$E_{\text{no-state}}(w) := \min_{\{b_a\}} \mathbb{E}\left[(w^\top \tilde\psi(x_{t+1}) - b_{a_t})^2\right] = w^\top S_{\text{no-state}} w, \qquad S_{\text{no-state}} := \mathbb{E}_a\bigl[\operatorname{Cov}(\tilde\psi(x_{t+1}) \mid a)\bigr] \succeq 0.$$
   이 역시 $w$에 무관한 고정 대칭 PSD 행렬이며, 무기억 행동 메아리 $e_{t+1} = h(a_t)$에 대해 정확히 $w^\top S_{\text{no-state}} w = 0$이다.
5. **다중 스텝 합성 잔차**: 비음수 가중치 $w_k \ge 0$에 대해 $E_{\text{comp}}(\phi, T) := \sum_{k=2}^{K} w_k \mathbb{E}[(\phi(x_{t+k}) - (T_{a_{t+k-1}} \circ \dots \circ T_{a_t})(\phi(x_t)))^2]$.

---

## 2. 표준 JEPA의 구조적 불충분성 (정리 T1과 반례 C1–C3)

표준 행동 조건부 JEPA는 $\mathcal{L}_{\text{JEPA}}(E, P) = \mathbb{E}[\|P(E(x_t), a_t) - E(x_{t+1})\|^2]$를 백색화 제약 $\mathbb{E}[E(x)] = 0, \operatorname{Cov}(E(x)) = I_r$ 하에 최소화한다.

### 정리 T1 (표준 JEPA의 4가지 구조적 한계)

1. **(T1a: 백색화 하의 정규 아핀 좌표 비식별성 — 반례 C1)**
   $(E, P)$가 $r=1$에서 $\mathcal{L}_{\text{JEPA}} = 0$, $\mathbb{E}[E]=0, \operatorname{Var}(E)=1$을 만족한다고 하자. 비선형 순증가 사상 $g(z) = z + z^3$를 취해 표준화한 $\tilde{g}(z) = (g(z) - \mu_g)/\sigma_g$ ($\mu_g = \mathbb{E}[g(E)], \sigma_g = \operatorname{sd}(g(E)) > 0$, 6차 모멘트 유한 가정)에 대해 $\tilde{E} = \tilde{g} \circ E$, $\tilde{P}(\tilde{z}, a) = \tilde{g}(P(\tilde{g}^{-1}(\tilde{z}), a))$로 두면:
   - $\mathcal{L}_{\text{JEPA}}(\tilde{E}, \tilde{P}) = 0$이며 $\mathbb{E}[\tilde{E}]=0, \operatorname{Var}(\tilde{E})=1$이다.
   - *(정정된 귀결)* 공액 사상 $\tilde{P} = \tilde{g} \circ P \circ \tilde{g}^{-1}$는 추상적인 군 관계(항등·역원·교환) 자체를 파괴하지 않으며, 항등 사상을 공액하면 여전히 항등 사상이다. 그러나 비자명 이동/스케일링에서 표준 JEPA 목적함수는 **정규 아핀 좌표 $E$와 임의의 비선형 왜곡 좌표 $\tilde{E}$를 구별하지 못하며**, 비제약 예측기 $\tilde{P}$는 아핀 연산자 형태를 잃을 수 있다. $\square$

2. **(T1b: 예측 가능한 방해변수 최적해 존재성 — 반례 C2)**
   구체적 감각 사상 $x_t = (s_t + \varepsilon_{s,t},\; \nu_t) \in \mathbb{R}^2$를 보자. 여기서 $\nu_t \in \mathbb{R}$는 영평균 단위분산 결정론적 1차 방해변수 $\nu_{t+1} = \rho \nu_t$ ($|\rho| = 1$, 예: 부호 교대 $\nu_{t+1} = -\nu_t$ 또는 정적 오프셋 $\nu_{t+1} = \nu_t$), $s_t$는 독립 가우시안 관측 잡음 $\varepsilon_{s,t} \sim \mathcal{N}(0, \sigma_s^2)$ ($\sigma_s > 0$)을 통해 관측된다고 하자($r=1$).
   - 인코더 $E_{\text{nuis}}(x_t) = \nu_t$와 행동 무시 예측기 $P_{\text{nuis}}(z, a) = \rho z$는 $\mathbb{E}[E_{\text{nuis}}]=0, \operatorname{Var}(E_{\text{nuis}})=1$ 및 $\mathcal{L}_{\text{JEPA}} = 0$을 달성하는 **전역 최적해**다.
   - 반면 관측된 도구 채널 $x_{t,1} = s_t + \varepsilon_{s,t}$만을 선형 정규화한 인코더는 잡음 분산 $\sigma_s^2 > 0$ 때문에 $\mathcal{L}_{\text{JEPA}} > 0$이다.
   - 따라서 표준 JEPA는 실제 도구 상태 대신 **행동 무관 예측 가능 방해변수를 전역 최적해로 허용**한다. $\square$

3. **(T1c: 비제약 기준선의 무기억 행동 메아리 최적해 — 반례 C3)**
   **비제약** 아핀 연산자 기준선($A_a = 0$ 허용)에서, 감각 관측 $x_t$로부터 무기억 행동 메아리 $e_t$ ($e_{t+1} = h(a_t)$, 비퇴화 분산)가 정확히 복호화 가능하고 행동 $a_t$가 시점 간 독립이라 하자. 그러면 $\phi(x_t) = e_t$와 $A_a = 0, b_a = h(a)$는 $E_{\text{act}}(e) = 0$ 및 $E_{\text{null}}(e) = \operatorname{Var}(h(a_t)) > 0$을 만족하므로, 단순 비율 $E_{\text{act}} / E_{\text{null}}$의 전역 최솟값 $0$을 달성한다. (방향 보존 제약 $A_a > 0$ 하에서는 독립 비퇴화 메아리가 무오차 해가 아니며, 또한 행동이 시점 간 예측 가능하여 $E_{\text{null}}(e) = 0$이면 비율이 $0/0$ 미정이므로 게이트는 $E_{\text{null}} > 0$과 $E_{\text{no-state}} > 0$을 모두 검사한다.) $\square$

4. **(T1d: 작은 스텝 크기 하의 느린 특징 대비 약신호성)**
   $s_t \sim \mathcal{N}(0, 1)$, $s_{t+1} = s_t + \epsilon \delta_{a_t}$ ($\epsilon > 0$, $\mathbb{E}[\delta_a]=0$, $\operatorname{Var}(\delta_a) > 0$)이고, 독립 관측 잡음 $\varepsilon_{s,t} \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, q)$ ($q = \sigma_s^2 > 0$)가 섞인 단위 분산 채널 $z_t = (s_t + \varepsilon_{s,t}) / \sqrt{1+q}$를 관측한다고 하자. 경쟁하는 행동-독립 정상 느린 방해변수는 $\nu_{t+1} = \rho \nu_t + \xi_t$ ($\operatorname{Var}(\nu_t)=1$, $0 < \rho < 1$, $\mathbb{E}[\xi_t \mid \nu_t, a_t] = 0$, $\operatorname{Var}(\xi_t) = \sigma_\xi^2 = 1 - \rho^2 > 0$이므로 $E_{\text{null}}(\nu) = \sigma_\xi^2 > 0$이 양수임이 보장됨)라 하자.
   - 단위 분산 잡음 도구 좌표 $z_t$에서, **플러그인(plug-in)** 행동 예측기 $\hat{z}_{t+1}^{\text{plug}} = z_t + \epsilon \delta_{a_t} / \sqrt{1+q}$의 MSE는 $\frac{2q}{1+q}$이고, **베이즈 최적 선형 행동-조건부 예측기** $\mathbb{E}[z_{t+1} \mid z_t, a_t] = \frac{1}{1+q} z_t + \frac{\epsilon \delta_{a_t}}{\sqrt{1+q}}$의 정확한 최소 MSE는 $1 - (1+q)^{-2} = \frac{q(2+q)}{(1+q)^2}$다.
   - 반면 조건 $\mathbb{E}[\xi_t \mid \nu_t, a_t] = 0$ 하에서 느린 방해변수 $\nu_t$의 최적 예측기 MSE는 정확히 $\sigma_\xi^2$이므로, $0 < \sigma_\xi^2 < 1 - (1+q)^{-2}$ (플러그인 예측기 기준으로는 $0 < \sigma_\xi^2 < \frac{2q}{1+q}$)이기만 하면, 행동 변위 $\epsilon > 0$의 크기와 무관하게 느린 방해변수가 분산 정규화 표준 JEPA에서 잡음 도구 좌표보다 엄격히 낮은 손실을 얻는다.
   - 반대로 양수 분모 조건($E_{\text{null}} > 0$)과 $0 < \rho < 1$ 하의 행동 설명 비율 $1 - E_{\text{act}} / E_{\text{null}}$에서는, 임의의 정상 느린 방해변수($\sigma_\xi^2 > 0$)가 $\sigma_\xi$ 크기에 무관하게 정확히 $0$을 얻는 반면(D4의 양의 기울기 제약 $A_a > 0$과도 일치), 무잡음 도구 상태 $s_t$는 $\epsilon > 0$ 크기에 불변하게 정확히 $1$을 얻는다. $\square$

---

## 3. Canonical Operator JEPA (CO-JEPA)의 핵심 정리와 경계 반례

### 정리 T2a (전역 연속 강성 — 유한 이산 생성자 2개만으로 성립)
**가정 A1.** $\phi: \mathbb{R} \to \mathbb{R}$는 연속이고 상수가 아니며, 하나의 비자명 평행이동 $T_\delta(u) = u + \delta$ ($\delta \neq 0$)와 하나의 비자명 스케일링 $S_\gamma(u) = \gamma u$ ($\gamma > 1$)에 대해 상수 $A_\delta, b_\delta, A_\gamma, b_\gamma \in \mathbb{R}$ ($A_\gamma \neq 0$)가 존재하여 **모든 $u \in \mathbb{R}$**에서
$$\phi(u + \delta) = A_\delta \phi(u) + b_\delta, \qquad \phi(\gamma u) = A_\gamma \phi(u) + b_\gamma$$
를 만족한다. (역스케일링 등식 $\phi(\gamma^{-1}v) = A_\gamma^{-1}(\phi(v) - b_\gamma)$는 $v = \gamma u$ 치환으로 전역 방정식에서 자동 유도된다.)

**결론.** 유일한 $c_1 \neq 0$, $c_0 \in \mathbb{R}$가 존재하여 모든 $u \in \mathbb{R}$에서
$$\phi(u) = c_1 u + c_0, \qquad A_\delta = 1, \quad b_\delta = c_1 \delta, \quad A_\gamma = \gamma, \quad b_\gamma = (1 - \gamma) c_0.$$

**증명.**
1. $v = \gamma u$ 치환으로 $\phi(\gamma^{-1} v) = A_\gamma^{-1}(\phi(v) - b_\gamma)$. 귀납법으로 임의의 $k \ge 1$에 대해 $\phi(\gamma^k u) = A_\gamma^k \phi(u) + \beta_k$, $\phi(\gamma^{-k} v) = A_\gamma^{-k}(\phi(v) - \beta_k)$ ($\beta_k = b_\gamma \sum_{j=0}^{k-1} A_\gamma^j$).
2. $u + \gamma^{-k}\delta = \gamma^{-k}(\gamma^k u + \delta)$를 대입하면 $\phi(u + \gamma^{-k}\delta) = A_\delta \phi(u) + c_k$ ($c_k := A_\gamma^{-k}((A_\delta - 1)\beta_k + b_\delta)$는 $u$에 무관).
3. 비상수성으로 $\phi(u_1) \neq \phi(u_2)$인 두 점을 취해 빼면 $\phi(u_1 + \gamma^{-k}\delta) - \phi(u_2 + \gamma^{-k}\delta) = A_\delta(\phi(u_1) - \phi(u_2))$. $k \to \infty$ ($\gamma^{-k}\delta \to 0$)와 연속성에서 $A_\delta = 1$.
4. $A_\delta = 1$에서 $\phi(u + m \gamma^{-k}\delta) - \phi(u) = m A_\gamma^{-k} b_\delta$ ($\forall m \in \mathbb{Z}, k \ge 1$). $b_\delta = 0$이면 $\phi$가 조밀 부분군 $\mathbb{Z}[\gamma^{-1}]\delta$의 이동에 불변이므로 상수가 되어 모순; 고로 $b_\delta \neq 0$.
5. $m_k = \lfloor \gamma^k \rfloor$ ($m_k \gamma^{-k}\delta \to \delta$)에 연속성을 적용하면 $b_\delta = \lim_{k\to\infty} m_k A_\gamma^{-k} b_\delta \implies A_\gamma = \gamma$.
6. 임의의 $t \in \mathbb{R}$에 대해 $n_k = \lfloor t \gamma^k / \delta \rfloor$로 두면 $\phi(u + t) - \phi(u) = \frac{b_\delta}{\delta} t$. $u=0$ 대입 시 $\phi(t) = c_1 t + c_0$ ($c_1 = b_\delta / \delta \neq 0$). $\square$

### 정리 T2b (유계 구간 $C^1$ 정칙 강성) 및 반례 C4 (유계 구간 특이 해의 존재)
- **정리 T2b (정칙 경우 $\phi'(0) \neq 0$)**: 개구간 $I = (-R, R)$ 위의 $C^1$ 함수 $\phi$가 $\phi'(0) \neq 0$이고, 모든 $u \in (-R/\gamma, R/\gamma)$ ($\gamma > 1$)에서 $\phi(\gamma u) = A_\gamma \phi(u) + b_\gamma$를 만족하면, $u=0$ 미분에서 $A_\gamma = \gamma$, 임의 $u$ 미분에서 $\phi'(\gamma u) = \phi'(u)$, 따라서 $\phi'(u) = \lim_{k\to\infty} \phi'(\gamma^{-k} u) = \phi'(0)$로 $\phi(u) = c_1 u + c_0$이다. $\square$
- **반례 C4 (유계 구간에서의 특이 비선형 해 — 독립 리뷰어 발견)**: 유계 구간 $I = (-1, 1)$에서 $\phi'(0) = 0$인 특이 해는 국소 평행이동을 추가해도 배제되지 않는다. 구체적으로 $\gamma = 2, \delta = 7/4$일 때, $[1/2, 1]$에서 $q(1/2)=1/2$에서 $q(3/4)=1$까지 선형 증가 후 $[3/4, 1]$에서 상수 $1$인 연속 양함수 $q$를 $q(2r) = 2 q(r)$ ($q(0)=0$)로 원점 쪽으로 확장하여 $\phi(u) = \int_0^u q(|v|)\,dv$로 두면: (i) $\phi$는 순증가 $C^1$ 비선형 함수이고 $\phi'(0)=0$, (ii) 정의되는 모든 곳에서 $\phi(2u) = 4\phi(u)$, (iii) 이동 $u \mapsto u + 7/4$가 정의되는 모든 $u \in (-1, -3/4)$에서 $u$와 $u+7/4 \in (3/4, 1)$ 모두 도함수 $q=1$이므로 $\phi(u + 7/4) - \phi(u)$가 상수다. 즉, **유계 구간에서는 정칙 조건($\phi'(0)\neq 0$) 또는 전역 영역 조건(T2a)이 필수**다.
- **따름정리 T2c (조건부 공액 유일성)**: 정의 D3의 아핀 공액 도구에서, 어떤 연속 비상수 인코더가 **이미 방해변수와 메아리로부터 순화되어** $\phi(x) = \tilde\phi(u(s))$ 꼴로 인수분해되고 $\mathbb{R}$ 전역(T2a) 또는 정칙 유계 조건(T2b)의 생성자 방정식을 만족하면, $\phi(x) = c_1 u(s) + c_0$로 유일하게 결정된다. (이는 조건부 유일성 정리이며, 유한 표본 학습기가 자동으로 순화·복원함을 보장하지 않는다.) $\square$

---

### 정리 T3 (결합 지지집합·정지 조건 하의 방해변수 및 행동 메아리 완전 순화 정리)
**가정 A3 (개정 — 결합 전이 지지집합 명시).**
1. 상태·방해변수·메아리·행동의 **결합 출발-도착 전이 지지집합**이
   $$\operatorname{supp}(u_t, \nu_t, \nu_{t+1}, e_t, a_t) = \mathbb{R} \times \Omega_{\nu\nu'} \times \Omega_e \times \mathcal{A}$$
   의 곱 구조를 갖는다(즉 $(u_t, e_t, a_t)$가 $(\nu_t, \nu_{t+1})$ 및 서로에 대해 완전 곱 지지집합을 갖는다; 외생 독립 초기 메아리 $e_0$와 i.i.d. 무작위 행동 $a_t$, 완전지지 초기 $u_0$를 갖는 궤적에서 자동 성립).
2. 행동 집합 $\mathcal{A}$는 정리 T2a의 생성자(이동+스케일링)를 포함하며, 특히 (i) $\gamma_{a_1} = \gamma_{a_2} > 0, \delta_{a_1} \neq \delta_{a_2}$인 쌍과 (ii) $\gamma_{a_3} \neq \gamma_{a_1}$인 행동을 포함한다.
3. 방해변수 전이 지지집합 $\Omega_{\nu\nu'}$의 출발·도착 주변 지지집합이 일치한다: $\operatorname{supp}(\nu_t) = \operatorname{supp}(\nu_{t+1}) =: \Omega_\nu$. 행동 메아리는 $e_{t+1} = h(a_t)$이다.
4. 인코더 $\phi: \mathbb{R} \times \Omega_\nu \times \Omega_e \to \mathbb{R}$는 세 변수 $(u, \nu, e)$에 대해 **결합 연속**이며, 방향 보존 연산자 $A_a > 0$와 함께 $E_{\text{act}}(\phi, T) = 0, E_{\text{null}}(\phi) > 0, E_{\text{no-state}}(\phi) > 0$을 만족한다.

- **주석(결합 지지집합의 필요성 — 리뷰어 반례)**: 출발 메아리 $e_t$가 상태 $u_t$와 상관되어 $e_t = \mathbf{1}_{\{u_t > 1\}}$이면, $a_t$가 $(u_t, e_t)$와 독립이더라도 고정된 $u$에서 $e$를 독립 변화시킬 수 없어 구분적 비선형 해 $\phi(u,0)=g(u), \phi(u,1)=g(u-1)+1$가 허용된다. 따라서 A3.1의 결합 곱 지지집합 조건이 필수적이다.

**결론.** 모든 $(u, \nu, e) \in \mathbb{R} \times \Omega_\nu \times \Omega_e$에 대해
$$\phi(u, \nu, e) = c_1 u + c_0 \quad (c_1 \neq 0, \text{ }\nu, e\text{에 완전히 독립}), \qquad A_a = \gamma_a, \quad b_a = c_1 \delta_a + (1 - \gamma_a) c_0.$$

**증명.**
1. $E_{\text{act}} = 0$과 결합 연속성 및 곱 지지집합 가정에 의해, 모든 도달 가능한 $(u, \nu, \nu', e, a)$에서 점별로
   $$\phi(\gamma_a u + \delta_a, \nu', h(a)) = A_a \phi(u, \nu, e) + b_a \tag{*}$$
   가 성립한다.
2. 좌변은 $e$에 의존하지 않으며 $A_a > 0$이므로, 같은 $(u, \nu, \nu', a)$에서 $e$를 변화시키면 $A_a(\phi(u, \nu, e_1) - \phi(u, \nu, e_2)) = 0 \implies \phi(u, \nu, e)$는 $e$에 무관하다! (만약 $A_a = 0$이 허용되는 경우라도 $E_{\text{no-state}} > 0$이 순수 메아리 해를 배제한다.) 따라서 $\phi(u, \nu, e) = \phi(u, \nu)$이다.
3. 만약 모든 $\nu \in \Omega_\nu$에서 $\phi(u, \nu)$가 $u$에 무관하다면 $\phi(u_{t+1}, \nu_{t+1}) = c_0(\nu_{t+1})$가 되어 $a_t$와 독립이므로 $E_{\text{act}} = 0 \implies E_{\text{null}} = 0$으로 가정에 모순이다. 따라서 $u$에 비자명하게 의존하는 $(\nu, \nu')$가 존재한다.
4. 고정된 도달 쌍 $(\nu, \nu')$에서 임의의 두 행동 $a, a'$에 대해 (*)에서 $\phi(u, \nu)$를 소거하면 $\tilde\phi(u) := \phi(u, \nu')$는 $F_{a'} \circ F_a^{-1}$ (이동과 스케일링을 생성)에 대해 전역 아핀 동변성을 만족한다. 정리 T2a에 의해 $\phi(u, \nu') = c_1(\nu') u + c_0(\nu')$이고, (*)에서 $\phi(u, \nu) = c_1(\nu) u + c_0(\nu)$이다.
5. (*)의 $u$ 계수와 상수항을 비교하면 $c_1(\nu') \gamma_a = A_a c_1(\nu)$ 및 $c_1(\nu') \delta_a + c_0(\nu') = A_a c_0(\nu) + b_a$.
6. $\gamma_{a_1} = \gamma_{a_2}, \delta_{a_1} \neq \delta_{a_2}$에서 $A_{a_1} = A_{a_2}$이고 두 번째 식을 빼면 $c_1(\nu')(\delta_{a_1} - \delta_{a_2}) = b_{a_1} - b_{a_2} \implies c_1(\nu') \equiv c_1 \neq 0$ (모든 $\nu' \in \Omega_\nu$에서 상수).
7. **동일 지지집합 가정** $\operatorname{supp}(\nu_t) = \operatorname{supp}(\nu_{t+1}) = \Omega_\nu$에 의해 $c_1(\nu) \equiv c_1$도 동일 상수이며, 따라서 $A_a = \gamma_a$이다.
8. 마지막으로 $c_1 \delta_a + c_0(\nu') = \gamma_a c_0(\nu) + b_a$에서 $\gamma_{a_3} \neq \gamma_{a_1}$인 두 행동을 빼면 $(\gamma_{a_3} - \gamma_{a_1}) c_0(\nu) = \text{const} \implies c_0(\nu) \equiv c_0$ (상수). $\square$

- **반례 C6 (동일 지지집합 가정이 깨질 때 — 독립 리뷰어 발견)**: 비정상 결정론적 시계 $\nu_t = 0, \nu_{t+1} = 1$에서는 $\operatorname{supp}(\nu_t) \cap \operatorname{supp}(\nu_{t+1}) = \emptyset$이며, $\phi(u, \nu) = (1+\nu)u$, $A_a = 2\gamma_a$, $b_a = 2\delta_a$가 $E_{\text{act}} = 0, E_{\text{null}} > 0, E_{\text{no-state}} > 0$을 모두 만족한다. 따라서 가정 A3.3(동일 지지집합)은 필수적이다.

---

### 정리 T4 (Anderson–Duffin 병렬합 영공간 배제 및 허용 부분공간 제한)
**가정 A4.** 고정 대칭 PSD 행렬 $S_{\text{null}}, S_{\text{no-state}} \succeq 0$ (정의 D4.3–D4.4)에 대해 병렬합 $S_{\text{cp}} := S_{\text{null}} : S_{\text{no-state}} = S_{\text{null}}(S_{\text{null}} + S_{\text{no-state}})^+ S_{\text{no-state}}$를 정의한다.

**결론.**
1. $S_{\text{cp}}$는 대칭 PSD이며 $\ker(S_{\text{cp}}) = \ker(S_{\text{null}}) + \ker(S_{\text{no-state}})$이고, 모든 $w$에 대해 $w^\top S_{\text{cp}} w = \min_{u+v=w}(u^\top S_{\text{null}} u + v^\top S_{\text{no-state}} v) \le \min(w^\top S_{\text{null}} w, w^\top S_{\text{no-state}} w)$이다.
2. **허용 부분공간 제한(Admissible Subspace Restriction — P1-8 해결)**: $S_{\text{cp}} + \eta I$를 분모로 쓰면 영공간 방향이 분모 $\eta\|w\|^2 > 0$으로 살아남아 무잡음 메아리가 최적해가 될 수 있다. 이를 원천 차단하기 위해 $S_{\text{cp}} = U \Lambda U^\top$의 양의 고유공간
   $$\mathcal{V}_+ := \operatorname{span}\{u_i : \lambda_i > \tau_{\text{cp}} \lambda_{\max}(S_{\text{cp}})\}$$
   위에서 $w = U_+ \Lambda_+^{-1/2} v$ ($\|v\|_2 = 1$)로 재매개변수화한다. 그러면 **모든 허용 벡터 $w \in \mathcal{V}_+$는 정확히 $w^\top S_{\text{cp}} w = \|v\|_2^2 = 1$을 만족하며**, $\ker(S_{\text{null}}) + \ker(S_{\text{no-state}})$의 어떤 벡터도 허용 공간에 들어오지 못한다(부정 펜슬 및 $\eta I$ 누설 원천 제거).
3. *주의(병렬합의 해석 한계)*: $S_{\text{cp}}$는 방향별 조화평균이 아니라 분해 변분량 $\min_{u+v=w}(u^\top S_{\text{null}} u + v^\top S_{\text{no-state}} v)$이므로(예: $P=\operatorname{diag}(1,0), Q=\operatorname{diag}(0,1)$이면 $P:Q=0$), $\mathcal{V}_+$ 제한은 유용한 사전 필터이지 개별 스칼라 게이트($R^2_{\text{act}\mid x}, R^2_{\text{state}\mid a}$)의 자동 통과를 보장하지 않는다. 따라서 최종 게이트는 독립 검증 분할에서 개별 스칼라 지표를 직접 검사한다. $\square$

---

### 정리 T5 및 반례 C5–C7 (구조적 한계의 정직한 명시)
1. **정리 T5 (Veronese 고조파 중복성)**: $r \ge 2$에서 $(u, u^2, \dots, u^r)$는 $Aff^+(1)$의 정확한 $r$차원 아핀 표현이다. 비선형 $R^2(z_2 \mid z_1)$가 높아도 독립적 자유도 $v = u^2 + \epsilon y$를 완전히 배제하지 못하므로, Phase 1에서는 **단일 스칼라 도구 사전 제약 $r = 1$ (`HUMAN_SPECIFIED_PRIOR`)**을 명시적으로 사용한다(고차원 랭크 식별은 Phase 2의 미해결 문제 O3).
2. **반례 C5 (유한 표본 롤아웃 오차 누적 및 국소 커널의 원거리 상수 수렴)**: $k$-step 롤아웃에서 초기 인코딩 오차 $\epsilon_0$는 기울기 곱 $\prod_{j=0}^{k-1} A_{a_j}$로 전파되고, 매 스텝의 연산자 추정 오차 $(\epsilon_{A,j}, \epsilon_{b,j})$는 이후 스텝의 기울기 곱 $\prod_{\ell=j+1}^{k-1} A_{a_\ell}$이 곱해져 누적된다(임의 길이 무오차 외삽이 아님). 또한 중심화된 유한 가우시안 Nyström 특징 $\tilde\psi(x) = \psi(x) - \bar\psi$는 랜드마크로부터 대역폭 대비 멀리 떨어지면 $-\bar\psi$(상수)로 수렴하므로 감각 원거리 외삽에 구조적 한계가 있다.
3. **반례 C7 (약한 스케일링 여기 하의 정적 방해변수 오염 — 독립 리뷰어 발견)**: 정적 오프셋 $\nu$와 약한 스케일링 $\gamma = 1 + \epsilon$ ($\epsilon \ll 1$)에서 $z = u + L\nu$ ($L \gg 1$)는 $z' = z + \delta_a$로 잔차가 $(\gamma_a - 1)u = O(\epsilon)$에 불과하지만, $E_{\text{null}}$과 $E_{\text{no-state}}$는 모두 크다. 따라서 높은 인-분포 검증 비율이나 단순 동변성 잔차만으로는 유한 오차 순화가 보장되지 않으며, (i) 충분한 스케일링 여기($\gamma \in \{1.25, 0.80\}$)와 (ii) **고정 도구 상태 방해변수 개입 코드 변화 시험(D2.2)**으로 순화를 직접 검증해야 한다.
4. **반례 C8 (자유 선택 위상·유한 지지집합에서의 삼각함수 우연 선형화 — 독립 리뷰어 발견)**: 구버전의 자유 선택 위상 $\delta$에서는 2점 불변 지지집합 $\{-d, +d\}$ 위에서 항등/반사 선형화가 가능하다(단, 개정된 SOW-4의 고정 6개 위상 $\theta \in \{-1.2,-0.5,0.0,0.6,1.3,2.0\}$에서는 $\cos(2d)=\cos(2.5d)=0$의 공통해가 없어 2점 반사 지지집합이 존재하지 않는다). 개정된 SOW-4는 접힘 양쪽을 모두 탐침하는 연속 초기 지지집합 $s_0 \sim \mathcal{U}(-1.5, 1.5)$를 사용하며 방향 보존 제약 $A_a > 0$을 적용한다.

---

## 4. Phase 1A 비경사 알고리즘: ACOR-V3 (Exact Schur-Complement Monotone ACOR + 2-Stage Chart Straightening, Gradient Step = 0)

모든 에피소드는 **에피소드 단위로 완전히 분리된 3개 관측 분할** `D_train` (60%) / `D_select` (20%) / `D_cert` (20%)로 나눈다(동일 에피소드의 전이나 정적 방해변수가 분할 간에 절대 공유되지 않음; 평가기 라벨 0).

1. **전처리 및 Well-Posedness 검사 (`UNAVAILABLE` 계약)**:
   - `D_train`의 원시 관측 $x_t$만으로 표준화, 다중 대역폭 Nyström RBF 랜드마크(중복 제거·중앙값 거리 하한 검사), PCA 백색화 기저 $\tilde\psi(x) \in \mathbb{R}^p$ ($p \le 40 \ll N_{\text{train}}$)를 적합하고 동결한다.
   - 행동별 최소 표본 수($\ge 5$), $\dim(\mathcal{V}_+) \ge 1$, 2-step 전이 수($\ge 10$) 등 기본 조건이 미달하면 즉시 `UNAVAILABLE`을 반환한다.
2. **비정규화 병렬합 직교 분해 및 Schur 보완 재매개변수화 (T4.2 + F-003/D-004 해결)**:
   - `D_train`의 출발·도착 특성을 **각각 별도 중심화**한 $\Psi_{0,c}, \Psi_{1,c}$에 대해, 잘 조건화된 $p$차원 특성 공간에서 **비정규화 최소제곱($\lambda_0 = 0$)** 직교 잔차 행렬 $S_{\text{null}} = \frac{1}{N} \Psi_{1,c}^\top \Pi_{\text{null}} \Psi_{1,c}$과 행동별 중심화 잔차 $S_{\text{no-state}}$를 계산한다.
   - 대칭 고유분해로 $S_{\text{cp}} = S_{\text{null}} : S_{\text{no-state}} = S^{1/2}(\tilde{P}\tilde{Q})(S^{1/2})^\top$을 구하고, $\lambda_i > \tau_{\text{cp}}\lambda_{\max}$ ($\tau_{\text{cp}} = 10^{-3}$)인 양의 고유부분공간 $(U_+, \Lambda_+)$ ($W_+ = U_+ \Lambda_+^{-1/2} \in \mathbb{R}^{p \times r_+}$)과 직교 여공간(수치 영공간) $U_0 \in \mathbb{R}^{p \times (p - r_+)}$로 분해한다. 절단 스펙트럼 행렬 $S_{\text{cp}}^+ := U_+ \Lambda_+ U_+^\top$을 정의한다.
   - **핵심 구조 발견(F-003)**: 도구 채널이 방해변수와 혼합된 관측($x_0 = g(s) + c\nu$, $x_6 = \nu \in \ker S_{\text{cp}}$)에서 순수 도구 벡터 $w_u = e_0 - c e_6$는 방해변수를 **상쇄**하기 위해 $\ker(S_{\text{cp}})$ 성분을 반드시 포함해야 한다. $w \in \operatorname{ran}(S_{\text{cp}})$로 강제 투영하면 $-c e_6$이 삭제되어 순화가 수학적으로 불가능해진다.
   - 따라서 모든 허용 인코더 벡터를
     $$w = W_+ v + U_0 \alpha, \qquad v \in \mathbb{R}^{r_+},\; \|v\|_2 = 1,\; \alpha \in \mathbb{R}^{p - r_+}$$
     로 매개변수화한다. 그러면 **임의의 $\alpha$에 대해 정확히 $w^\top S_{\text{cp}}^+ w = \|v\|_2^2 = 1$이 성립**해 순수 방해변수·메아리 벡터($v = 0$)를 원천 배제하면서도, 비제약 $\alpha$가 혼합된 방해변수·메아리 성분의 상쇄를 **허용**한다(유한 릿지 $\lambda_{\text{reg}} > 0$에서는 $K(c+\alpha)^2 + \lambda_{\text{reg}}\alpha^2$의 최적해가 $\alpha^* = -\frac{K}{K+\lambda_{\text{reg}}} c$로 수축하며 $\lambda_{\text{reg}} \to 0^+$에서 정확 상쇄 $-c$에 수렴한다).
3. **Schur 보완 단조 비증가 교대 정제 (Exact Schur-Complement ACOR-V3)**:
   릿지 $\lambda_{\text{reg}} \in \{10^{-4}, 10^{-3}, 10^{-2}\}$ 각각에서 $H(A) = Q_{\text{act}}(A) + \lambda_{\text{reg}} I_p \succ 0$에 대한 1-step 목적함수
   $$J_1(v, \alpha, A) = (W_+ v + U_0 \alpha)^\top H(A) (W_+ v + U_0 \alpha), \qquad \|v\|_2 = 1,\; \alpha \in \mathbb{R}^{p-r_+},\; A_a \ge a_{\min} = 0.05$$
   를 최소화한다. $\alpha$에 대해 $Q_{00}(A) = U_0^\top H(A) U_0 \succeq \lambda_{\text{reg}} I \succ 0$이므로 정확한 닫힌형 최적해 $\alpha^*(v, A) = -Q_{00}(A)^{-1} Q_{0+}(A) v$ ($Q_{0+}(A) = U_0^\top H(A) W_+$)를 소거하면 $\|v\|_2 = 1$ 위의 정확한 Schur 보완 이차형식
   $$\min_{\alpha \in \mathbb{R}^{p-r_+}} J_1(v, \alpha, A) = v^\top M_{\text{Schur}}(A) v, \qquad M_{\text{Schur}}(A) = W_+^\top H(A) W_+ - Q_{0+}(A)^\top Q_{00}(A)^{-1} Q_{0+}(A)$$
   을 얻는다.
   - **초기화(Spectral Schur Shortlist)**: `D_train`에서 행동별 릿지 전이 잔차 공분산 $S_{\text{act}}^{\text{full}}$을 계산하고, $S_{\text{act}}^{\text{full}} + \lambda_{\text{reg}} I_p$의 Schur 보완 하위 $\min(6, r_+)$ 고유벡터와 `unit_slopes`($A \equiv 1$)의 Schur 보완 최소 고유벡터(릿지당 최대 7개 결정론적 초기점)에서 출발한다.
   - **Step A (Given $w^{(t)}$)**: $z_t = (w^{(t)})^\top \tilde\psi(x_t)$에서 행동 $a$의 표본 분산 $V_a = \operatorname{Var}(z_t \mid a) \ge 10^{-12}$이면 비정규화 정확한 최솟값 $A_a^{(t+1)} = \max(a_{\min}, \operatorname{Cov}(z_t, z_{t+1} \mid a) / V_a)$로 갱신하고, $V_a < 10^{-12}$이면 기울기 갱신을 건너뛰어 직전 값 $A_a^{(t+1)} = A_a^{(t)}$(초기 $1.0$)를 유지한다. 두 분기 모두 절편 $b_a^{(t+1)} = \mathbb{E}[z_{t+1} \mid a] - A_a^{(t+1)} \mathbb{E}[z_t \mid a]$를 재프로파일링하므로 $J_1$은 단조 비증가한다(단, $0 < V_a < 10^{-12}$ 분기는 기울기 갱신 생략 분기임을 명시한다).
   - **Step B (Given $A^{(t+1)}$)**: $M_{\text{Schur}}(A^{(t+1)})$의 단위 최소 고유벡터 $v^{(t+1)}$과 $\alpha^{(t+1)} = -Q_{00}(A^{(t+1)})^{-1} Q_{0+}(A^{(t+1)}) v^{(t+1)}$로 $w^{(t+1)} = W_+ v^{(t+1)} + U_0 \alpha^{(t+1)}$을 갱신한다. 이는 고정 $A^{(t+1)}$에서 $(v, \alpha)$의 전역 최솟값이므로 $J_1$이 단조 비증가한다.
   - **수렴 성질**: $J_1^{(t)} \ge 0$이고 매 반스텝 $J_1^{(t+1)} \le J_1^{(t)}$이므로 **목적함수 값 열 $\{J_1^{(t)}\}$의 수렴이 보장**된다(정지 조건 $|\Delta J_1| < 10^{-8}$ 또는 최대 60회; 전역 최적성이나 중복 고유치 하의 단일 반복점 수렴은 주장하지 않는다).
4. **2단계 1D 스칼라 비선형 정제 (Stage-2 1D Scalar Nonlinear Refinement)**:
   - Stage 1은 고차원 감각 공간에서 방해변수·메아리를 억제한 1차원 정제 좌표 $z^{(1)}(x)$를 산출한다(고차원 등방성 RBF의 방해변수 거리 간섭 때문에 1차원 비선형 왜곡이 남을 수 있음).
   - Stage 1이 `D_select`에서 유효한 후보를 산출하면, `D_train`의 $z^{(1)}(x)$만으로 1차원 분위수 다중 대역폭 RBF + 선형 기저 $\phi^{(2)}(z^{(1)}(x)) \in \mathbb{R}^{p_2}$ ($p_2 \le 16$, 방해변수 차원 0)를 구성하고 동일한 Schur 보완 ACOR-V3를 한 번 더 수행한다(단, 비제약 스칼라 RBF 조합은 단조성이나 전역 가역성을 강제하지 않으므로 `D_select` 개선이 미분동형 사상임을 보장하지는 않는다).
   - Stage 2 후보는 오직 `D_select` 관측 선택 점수 $S_{\text{sel}}$가 Stage 1보다 엄격히 우수할 때만 채택된다.
5. **재현 가능한 분리 선택 (`D_select`), `UNAVAILABLE` 규칙 및 분리 인증 게이트 (`D_cert`)**:
   - 임의의 분할에서 2-step 맹목 기준선을 $E_{\text{null},2}(z) = \min_{\alpha,\beta} \mathbb{E}[(z_{t+2} - \alpha z_t - \beta)^2]$, $E_{\text{no-state},2}(z) = \mathbb{E}_{(a_t, a_{t+1})}[\operatorname{Var}(z_{t+2} \mid a_t, a_{t+1})]$로 정의하고, 2-step 합성 결정계수를 $R^2_{\text{comp},2} = 1 - E_{\text{comp},2} / \min(E_{\text{null},2}, E_{\text{no-state},2})$로 정의한다.
   - **`D_select` 유효성 필터 및 선택**: `D_select`에서 $E_{\text{null}} < 10^{-10}$, $E_{\text{no-state}} < 10^{-10}$, 2-step 전이 수 $< 10$, $\min(E_{\text{null},2}, E_{\text{no-state},2}) < 10^{-10}$, 또는 유한하지 않은 지표가 나온 후보는 선택 대상에서 제외한다. 유효 후보 중
     $$S_{\text{sel}} = -\bigl(\min(R^2_{\text{act}\mid x},\; R^2_{\text{state}\mid a}) + 0.5\, R^2_{\text{comp},2}\bigr)$$
     을 최소화하는 단일 후보를 선택한다(동점 시 고정 후보 순열의 첫 번째 후보 선택). 유효 후보가 하나도 남지 않으면 `D_cert`에 접근하지 않고 즉시 `UNAVAILABLE`을 반환한다.
   - **동결 및 `D_cert` 인증**: 선택된 단일 승자 후보를 `D_train` 평균·표준편차로 표준화($\mathbb{E}[z]=0, \operatorname{Var}(z)=1$)하고 최종 연산자를 `D_train`에서 재적합해 동결한다. 그 뒤에야 완전히 미접촉된 **`D_cert` 에피소드**에서 1-step/2-step 맹목 기준선 분모를 검사한다. 분모가 $10^{-10}$ 미만이거나 2-step 전이가 10건 미만이면 `UNAVAILABLE`을 반환하고, 그렇지 않으면 사전등록 임계치($R^2_{\text{act}\mid x} \ge 0.70$, $R^2_{\text{state}\mid a} \ge 0.70$, $R^2_{\text{comp},2} \ge 0.65$)를 모두 통과할 때만 `APPROVED`, 미달 시 `ABSTAIN`을 출력한다.

---

## 5. 미해결 문제 (Open Problems)

- **O1 (유한 표본 관측 잡음 하의 오차-변수 편향)**: 관측 잡음 $\sigma > 0$ 하에서 비선형 인코더를 통과한 잠재 오차는 고전적 가법 잡음과 달라 기울기 추정 편향이 표본이 커져도 남을 수 있다. 무잡음 참조 실험과 명시적 잡음 체제를 분리해 측정한다.
- **O2 (연속 행동 공간 $\mathcal{A} \subset \mathbb{R}^p$ 확장)**: 연속 제어 벡터 $a$에서 $(A(a), b(a))$ 초네트워크의 강성 조건.
- **O3 (Phase 2 다차원 벡터 도구와 랭크 식별)**: $r \ge 2$ 벡터 도구($Aff(n), SE(n)$)에서 Veronese 고조파와 참 독립 자유도를 유한 표본 개입으로 분리하는 기준.
- **O4 (비-아핀 공액 리 군)**: 사영 군 $PGL(2, \mathbb{R})$ 등 1차원 전역 아핀 표현이 없는 도구의 최소 강성 연산자 가족.
- **O5 (능동 탐구 L3로의 결합)**: Phase 1B 이후 모델이 스스로 불확실성·반증 가능성이 큰 행동 열을 선택해 $Aff^+(1)$ 강성을 능동적으로 검증하는 폐루프 설계.

