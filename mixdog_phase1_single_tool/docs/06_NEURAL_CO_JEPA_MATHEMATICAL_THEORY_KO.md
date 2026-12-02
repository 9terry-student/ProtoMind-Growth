# Phase 1B 신경 CO-JEPA 독립 수학 연구: Dual-Excitation Hinge CO-JEPA (DEH-CO-JEPA)

- **연구 ID**: `P1ST-001` (`NOUS-JEPA-PHASE1-SINGLE-TOOL-001`)
- **근거 연계**: 선행 문헌 검토(`docs/04`), H8·H10 비경사 기전 진단 및 구 신경 목적함수 반례 검증(`docs/05`), Phase 1A 수학 기초(`docs/02`).
- **작성 원칙(연구 규칙 §6)**: 정의(Definition), 가정(Assumption), 정리(Theorem), 증명(Proof), 반례(Counterexample), 근사 알고리즘(Approximation Algorithm), 미해결 문제(Open Problem)를 엄격히 구분한다.
- **권한 경계**: 본 문서는 순수 수학 및 순방향 프로브(`executed_gradient_steps = 0`)에 기반하며, `G-MIXDOG-05` 경사 실행은 여전히 잠금 상태다.

---

## 1. 해결하려는 근본 문제와 구 목적함수(및 ACOR-V3와의 차이) 분석

### 1.1 ACOR-V3와 구 `neural_co_jepa_g5.py`의 수학적 단절
Phase 1A 비경사 ACOR-V3(`docs/02` §4)는 **곱셈형 $\eta$-분모 비율을 쓰지 않았다**. ACOR-V3는 고정 PSD 병렬합 행렬 $S_{\text{cp}}^+$ 위에서 정확한 등식 제약 $w^\top S_{\text{cp}}^+ w = \|v\|_2^2 = 1$ (Schur 보완 재매개변수화 $w = W_+ v + U_0 \alpha$)을 강제하여 상수 해($w=0$), 정적 방해변수($\ker S_{\text{null}}$), 무기억 메아리($\ker S_{\text{no-state}}$)를 **허용 집합 자체에서 원천 배제**했다.

반면 초안 `core/neural_co_jepa_g5.py`는 비선형 MLP 인코더 $E_\theta(x)$에 이 제약을 그대로 옮기지 못하고,
$$\mathcal{L}_{\text{old}}(\theta, T) = \bigl(E_{\text{act}}(z_n, T) + \lambda_c E_{\text{comp}}(z_n, T)\bigr)\left(\frac{1}{E_{\text{null}}(z_n)+\eta} + \frac{1}{E_{\text{no-state}}(z_n)+\eta}\right)$$
로 변환하면서 **5종의 근본적 퇴화 결함**을 동시에 도입했다:

1. **반례 M1 (외부 검토 지적 — 완전 상수 붕괴 및 sub-clamp 붕괴)**: $E_\theta(x) \equiv c$, $b_a = 0$에서 `z_std.clamp_min(1e-6)`에 의해 $z_n \equiv 0 \implies E_{\text{act}} = E_{\text{comp}} = E_{\text{null}} = E_{\text{no-state}} = 0 \implies \mathcal{L}_{\text{old}} = 0 \cdot \frac{2}{\eta} = 0$ (전역 최솟값). 나아가 $0 < \operatorname{sd}(z) < 10^{-6}$인 준상수 영역에서도 $\mathcal{L}_{\text{old}} \propto \operatorname{sd}(z)^2 \to 0$으로 경사가 정확 0 붕괴로 끌어당긴다.
2. **반례 M2 (독립 발견 — $\eta$-누설 함정: 단위분산 정적 방해변수 전역 최솟값 및 단조 붕괴 흐름)**:
   - `z_std` 붕괴를 완전히 막더라도, 정적 방해변수 $z_t = \nu_{2,t} \sim \mathcal{N}(0,1)$ ($A_a = 1, b_a = 0$)은 단위 분산·정확 가우시안 분포에서 $E_{\text{act}} = E_{\text{comp}} = E_{\text{null}} = 0$, $E_{\text{no-state}} = 1 \implies \mathcal{L}_{\text{old}} = 0 \cdot (\eta^{-1} + (1+\eta)^{-1}) = 0$으로 전역 최솟값이 된다.
   - 더 심각하게, 혼합 표현 $z_t = \nu_{2,t} + \epsilon u_t$ ($A_a = 1, b_a = \epsilon\delta_a$)에서 $E_{\text{act}} = c_1 \epsilon^2, E_{\text{null}} = c_2 \epsilon^2$ ($c_1, c_2 > 0$)일 때 $t = \epsilon^2$에 대한 도함수는
     $$\frac{d}{dt}\left(\frac{c_1 t}{c_2 t + \eta}\right) = \frac{c_1 \eta}{(c_2 t + \eta)^2} > 0 \qquad \forall t \ge 0$$
     이므로, **임의의 $\eta > 0$에 대해 경사 하강이 모든 $\epsilon > 0$ 영역에서 도구 상태 $u_t$를 능동적으로 지워 $\epsilon \to 0$(순수 정적 방해변수)으로 수렴**시킨다.
3. **반례 M3 (단일 스파이크 / 첨도 붕괴)**: $N-1$개 표본을 $0$, 1개 표본을 $M=\sqrt{N}$으로 매핑하면 표본 평균 $1/\sqrt{N}$, 표본 분산 $1 - 1/N$($\approx 1$, 중심화 시 $N-1$개는 $-1/\sqrt{N}$, 1개는 $(N-1)/\sqrt{N}$)으로 분산 조건만 형식적으로 통과하지만 표현의 99%가 단일 값에 붕괴한다.
4. **반례 M4 (H10 기전 진단에서 규명된 잡음 회피 볼록·지수 왜곡)**: 고잡음($\sigma = 0.08$) 하에서 비제약 비선형 인코더가 $z = \psi(u) \approx e^{\kappa u}$ 또는 $|u|^p$ ($p>1$)로 중심부 잡음을 압축하고 꼬리를 팽창시키면 단조성은 유지하면서 아핀 좌표와 기울기($\hat{A}_a / \gamma_a \sim 1.4$–$1.7$)를 파괴한다.
5. **결함 M5 (비율 분모의 경사 폭발)**: 초기화 부근에서 $E_{\text{null}} \ll 1$일 때 $\frac{\partial}{\partial E_{\text{null}}}(E_{\text{null}}+\eta)^{-1} = -(E_{\text{null}}+\eta)^{-2} \sim -\eta^{-2} = -10^6$의 극단적 경사 폭발이 발생한다.

---

## 2. 제안 학습 원리: Dual-Excitation Hinge CO-JEPA (DEH-CO-JEPA)

### 정의 N0 (DEH-CO-JEPA 목적함수)
비정규화 스칼라 인코더 출력 $z_t = E_\theta(x_t) \in \mathbb{R}$와 방향 보존 아핀 연산자 가족 $T_a(z) = A_a z + b_a$ ($A_a = \operatorname{softplus}(\alpha_a) + a_{\min} \ge a_{\min} > 0$)에 대해, 1-step 및 다중 스텝($K=3$) 합성 잔차
$$E_{\text{act}}(z, T) := \mathbb{E}\bigl[(z_{t+1} - T_{a_t}(z_t))^2\bigr], \qquad E_{\text{comp}}(z, T) := \sum_{k=2}^{K} w_k \mathbb{E}\bigl[(z_{t+k} - (T_{a_{t+k-1}} \circ \dots \circ T_{a_t})(z_t))^2\bigr],$$
행동 맹목 최적 1D 선형 잔차 및 상태 맹목 행동 조건부 분산
$$E_{\text{null}}(z) := \min_{\alpha,\beta \in \mathbb{R}} \mathbb{E}\bigl[(z_{t+1} - \alpha z_t - \beta)^2\bigr], \qquad E_{\text{no-state}}(z) := \min_{\{c_a\}} \mathbb{E}\bigl[(z_{t+1} - c_{a_t})^2\bigr] = \mathbb{E}_a\bigl[\operatorname{Var}(z_{t+1} \mid a)\bigr],$$
그리고 표준화 4차 모멘트(첨도) $\kappa_4(z) := \frac{\mathbb{E}[(z - \bar{z})^4]}{(\operatorname{Var}(z) + \varepsilon_{\text{var}})^2}$에 대해 **DEH-CO-JEPA 목적함수**를 다음과 같이 정의한다:
$$\mathcal{L}_{\text{DEH}}(\theta, T) := \underbrace{E_{\text{act}}(z, T) + E_{\text{comp}}(z, T)}_{\text{예측·합성 충실도}} + \underbrace{\mu\Bigl[\max\!\bigl(0,\, 1 - \sqrt{E_{\text{null}}(z) + \varepsilon}\bigr)^2 + \max\!\bigl(0,\, 1 - \sqrt{E_{\text{no-state}}(z) + \varepsilon}\bigr)^2\Bigr]}_{\text{이중 인과-지속 여기 힌지 (Dual-Excitation Hinge)}} + \underbrace{\lambda_k \max\bigl(0,\, \kappa_4(z) - \kappa_{\max}\bigr)^2}_{\text{아핀 불변 첨도 상한 힌지}} + \underbrace{\lambda_m \bar{z}^2}_{\text{평행이동 게이지 고정}}.$$

기본 초매개변수: $\mu = 4.0$, $w_2 = 0.5$, $w_3 = 0.25$, $\varepsilon = 10^{-6}$, $\varepsilon_{\text{var}} = 10^{-6}$, $\kappa_{\max} = 6.5$, $\lambda_k = 0.05$, $\lambda_m = 0.01$, $a_{\min} = 0.05$.

**설계 단순성 근거**:
- 곱셈형 분모 $(E_{\text{null}}+\eta)^{-1}$ 및 배치 `z_std` 나눗셈(`clamp_min`)을 완전히 제거했다.
- EMA 타깃 인코더, stop-gradient 비대칭 네트워크, 별도 역동역학 분류 헤드, 가우시안 코퓰라 왜곡(SIGReg)을 추가하지 않았다.
- 표준편차 힌지 원리는 VICReg(Bardes et al., 2022)에서 계승하되, (1) 전역 분산 $\operatorname{Var}(z)$ 대신 CO-JEPA의 **두 인과-지속 잔차**에 적용하고, (2) 원래의 비제곱 힌지를 **제곱 힌지** $\max(0, 1 - \sqrt{E+\varepsilon})^2$로 변환해 보조정리 L1의 정확한 Rayleigh 등가성과 $C^1$ 경계 매끄러움을 얻었다.

---

## 3. 핵심 수학 정리 및 증명

### 보조정리 L1 (표준편차 힌지의 정확한 척도 불변 Rayleigh 등가성)
**가정.** $e_a \ge 0$, $e_d \ge 0$, $\mu > 0$, $0 < \varepsilon < 1$이라 하고, $g(\kappa) := \kappa^2 e_a + \mu \max(0, 1 - \sqrt{\kappa^2 e_d + \varepsilon})^2$ ($\kappa \ge 0$)로 두자.

**결론.**
1. $e_d = 0$이면 모든 $\kappa \ge 0$에서 $g(\kappa) \ge \mu (1 - \sqrt{\varepsilon})^2$이며, 특히 $e_a = e_d = 0$이어도 $\min_{\kappa \ge 0} g(\kappa) = \mu (1 - \sqrt{\varepsilon})^2 > 0$이다.
2. $e_d > 0$이고 $c := e_a / e_d \ge 0$일 때, $\sqrt{\varepsilon} \le \frac{\mu}{\mu + c}$이면 정확한 전역 최솟값은
   $$\min_{\kappa \ge 0} g(\kappa) = \frac{\mu c}{\mu + c} - c\varepsilon$$
   이다(단, $c = 0$이면 $\kappa^* = \sqrt{(1-\varepsilon)/e_d}$에서 정확히 $0$). 특히 $\frac{\mu c}{\mu + c}$는 정확한 척도 불변 Rayleigh 비율 $c = e_a / e_d$의 엄격 증가 일대일 함수다.

**증명.**
1. $e_d = 0$이면 $\sqrt{\kappa^2 \cdot 0 + \varepsilon} = \sqrt{\varepsilon}$가 $\kappa$에 무관하므로 $g(\kappa) = \kappa^2 e_a + \mu(1 - \sqrt{\varepsilon})^2 \ge \mu(1 - \sqrt{\varepsilon})^2$.
2. $e_d > 0$에서 변수 치환 $y := \sqrt{\kappa^2 e_d + \varepsilon} \in [\sqrt{\varepsilon}, \infty)$를 두면 $\kappa^2 e_d = y^2 - \varepsilon$이고 $\kappa^2 e_a = c(y^2 - \varepsilon)$다.
   - $y \ge 1$ 구간: 힌지가 $0$이므로 $g = c(y^2 - \varepsilon) \ge c(1 - \varepsilon)$.
   - $y \in [\sqrt{\varepsilon}, 1]$ 구간: $q(y) := c(y^2 - \varepsilon) + \mu(1 - y)^2 = (c + \mu)y^2 - 2\mu y + \mu - c\varepsilon$는 엄격 볼록 이차함수이며 무제약 최솟점은 $y^* = \frac{\mu}{\mu + c} \in (0, 1]$이다. 가정 $\sqrt{\varepsilon} \le y^* \le 1$ 하에서 최솟값은
     $$q(y^*) = \mu - \frac{\mu^2}{\mu + c} - c\varepsilon = \frac{\mu c}{\mu + c} - c\varepsilon \le c(1 - \varepsilon)$$
     이다(마지막 부등식은 $\frac{\mu}{\mu+c} \le 1$에서 자명). $\square$

---

### 정리 N1 (DEH-CO-JEPA의 보편적 붕괴·방해변수·메아리·혼합물 하계 정리)
**가정 AN1.** 정의 D1(`docs/02`)의 외생 무작위 행동 환경($a_t \perp\!\!\!\perp (s_t, \nu_t, \nu_{t+1}, e_t, \varepsilon_t)$, $P(a_t = a) > 0$)과 유한 4차 모멘트를 가정한다. $\mu > 0$, $0 < \varepsilon < 10^{-4}$로 둔다.

**결론.** 임의의 가측 인코더 출력 $z_t = E(x_t)$, 임의의 척도 $\kappa \ge 0$, 임의의 아핀 연산자 가족 $T \in Aff^+(1)^M$에 대해:
1. **(N1a — 완전 상수 붕괴 배제)**: $z_t \equiv c$ (상수)이면 $\mathcal{L}_{\text{DEH}} \ge 2\mu(1 - \sqrt{\varepsilon})^2$이다($\mu=4, \varepsilon=10^{-6}$에서 $7.9840$).
2. **(N1b — 임의의 행동 독립 방해변수 보편 배제)**: $z_t = f(\nu_t)$가 행동 독립 방해변수 $\nu_t$의 **임의의 가측 함수**(정적 오프셋, 2D 진동자 성분·반지름, 비선형 혼돈 사상, 느린 정상 AR(1) 모두 포함)이면:
   - $E_{\text{null}}(z) = 0$일 때 $\inf_{\kappa \ge 0, T} \mathcal{L}_{\text{DEH}}(\kappa z, T) \ge \mu(1 - \sqrt{\varepsilon})^2$ ($\approx 3.992$).
   - $E_{\text{null}}(z) > 0$일 때 $E_{\text{act}}(z, T) \ge E_{\text{null}}(z)$이므로 보조정리 L1에 의해
     $$\inf_{\kappa \ge 0,\; T} \mathcal{L}_{\text{DEH}}(\kappa z, T) \ge \frac{\mu}{\mu + 1} - \varepsilon \quad (\mu=4\text{에서 } 0.799999).$$
3. **(N1c — 임의의 무기억 행동 메아리 보편 배제)**: $z_t = g(e_t)$가 무기억 행동 메아리 $e_{t+1} = h(a_t)$의 임의의 가측 함수이면 $E_{\text{no-state}}(z) = 0$이 항등적으로 성립하므로
   $$\inf_{\kappa \ge 0,\; T} \mathcal{L}_{\text{DEH}}(\kappa z, T) \ge \mu(1 - \sqrt{\varepsilon})^2 \quad (\approx 3.992).$$
4. **(N1d — 정적 방해변수 + 무기억 메아리 임의 선형 혼합 배제, 황금비 하계)**: 영평균 단위분산 정적 방해변수 $\nu_{\text{st}}$ ($\nu_{\text{st}, t+1} = \nu_{\text{st}, t}$)와 영평균 단위분산 i.i.d. 메아리 $e_t = h(a_{t-1})$ ($\nu_{\text{st}} \perp\!\!\!\perp e_t$)의 임의의 비자명 선형 혼합 $z_t = \alpha \nu_{\text{st}, t} + \beta e_t$ ($(\alpha,\beta)\neq(0,0)$)에 대해
   $$\max\!\left(\frac{E_{\text{act}}(z, T)}{E_{\text{null}}(z)},\; \frac{E_{\text{act}}(z, T)}{E_{\text{no-state}}(z)}\right) \ge \frac{3 - \sqrt{5}}{2} \approx 0.381966,$$
   따라서 $c_* := \frac{3-\sqrt{5}}{2}$에 대해
   $$\inf_{\kappa \ge 0,\; T} \mathcal{L}_{\text{DEH}}(\kappa z, T) \ge \frac{\mu c_*}{\mu + c_*} - c_* \varepsilon \quad (\mu=4\text{에서 } 0.348668).$$
5. **(N1e — 정적 방해변수 + 미소 도구 상태 혼합 $\nu_{\text{st}} + \epsilon u$의 $\eta$-누설 원천 제거, 1차 선도항 점근 정리)**: 추가 가정으로 행동 생성자에 비자명 스케일링 작용이 존재한다($\mathbb{E}[(\gamma_a - 1)^2] > 0$, SOW-1..3 충족; 만약 $\gamma_a \equiv 1$인 순수 평행이동 세계라면 에피소드별 상수 이동 $\nu_{\text{st}}$는 초기 상태 $u_0$ 이동과 동역학적으로 본질적 동치다). 영평균·유한양분산 정적 방해변수 $\nu_{\text{st}}$ ($\nu_{\text{st}, t+1} = \nu_{\text{st}, t}$, $\nu_{\text{st}} \perp\!\!\!\perp (u_t, a_t)$)와 정규 좌표 $u_t$의 혼합 $z_t = \nu_{\text{st}, t} + \epsilon u_t$ ($\epsilon > 0$)에 대해, $\epsilon \to 0^+$ 극한에서 1-step 최적 비율의 정확한 선도항은
   $$c_{\text{C7}}^{(1)} := \lim_{\epsilon \to 0^+} \frac{\min_{T \in Aff^+(1)^M} E_{\text{act}}(\nu_{\text{st}} + \epsilon u, T)}{E_{\text{null}}(\nu_{\text{st}} + \epsilon u)} = \frac{\mathbb{E}[(\gamma_a - 1)^2]\, \operatorname{Var}(u_t)}{\operatorname{Var}\!\bigl((\gamma_a - 1)u_t + \delta_a\bigr)} > 0$$
   이며 $\epsilon$에 무관한 양의 상수다(유한 $\epsilon > 0$에서는 $O(\epsilon^2)$ 보정항 존재). 따라서 충분히 작은 $\epsilon > 0$에 대해
   $$\inf_{\kappa \ge 0,\; T} \mathcal{L}_{\text{DEH}}(\kappa(\nu_{\text{st}} + \epsilon u), T) \ge \frac{\mu c_{\text{C7}}^{(1)}}{\mu + c_{\text{C7}}^{(1)}} - c_{\text{C7}}^{(1)}\varepsilon - O(\epsilon^2) > 0$$
   이며 $\epsilon = 0$에서는 $\mu(1-\sqrt{\varepsilon})^2$로 상향 도약한다. 즉 구 목적함수의 $\epsilon \to 0$ 단조 붕괴 흐름($\eta$-누설)이 원천 제거된다. (SOW-1 시드 `1100183` $10{,}000$-에피소드 기준: 이론적 모집단 선도항 $0.1274$, 표본-정확 선도항 $c_{\text{C7}}^{(1)} = 0.1228$, 1-step 하계 $f(0.1228) = 0.1191$, 측정 1-step 비율 $0.1228$, 다중 스텝 $w_2 E_{\text{comp},2} + w_3 E_{\text{comp},3}$ 포함 총 비율 $r_{\text{tot}} = 0.3647$, $\min_\kappa \mathcal{L}_{\text{DEH}} = 0.3342$로 $\epsilon \in \{10^{-3}, 10^{-2}, 10^{-1}\}$ 전역에서 사실상 불변.)
6. **(N1f — 무잡음 정규 좌표의 정확 0 달성 및 유한 잡음 분리 조건의 정확한 적용 경계)**:
   - **무잡음($\sigma = 0$)**: $Aff^+(1)$-공액 세계에서 정규 좌표 $z_t = \kappa^*(u(s_t) - \mathbb{E}[u])$ ($\kappa^* = 1/\sqrt{\min(E_{\text{null}}(u), E_{\text{no-state}}(u))}$)와 $T_a = (\gamma_a, \kappa^*(\delta_a + (\gamma_a - 1)\mathbb{E}[u]))$는 $\kappa_4(u) \le \kappa_{\max}$일 때 **정확히 $\mathcal{L}_{\text{DEH}} = 0$**을 달성한다.
   - **증명된 퇴화족(N1a–N1e) 대비 1-step 해석적 분리 하계**: 위 5개 퇴화족 전체의 최악 1-step 해석적 하계는 $c_{\min}^{(1)} := \min(c_*,\, c_{\text{C7}}^{(1)})$이다(SOW-1 모집단 기준 $c_{\text{C7}}^{(1)} = 0.1274 < c_* = 0.382$가 가장 약한 퇴화족이므로 $c_{\min}^{(1)} = c_{\text{C7}}^{(1)}$). 유한 잡음에서 최적 힌지 척도 $\kappa_{\text{opt}}$에서 두 번째 힌지와 첨도 상한($\kappa_4 \le 6.5$)이 비활성(SOW-1에서 $E_{\text{no-state}}/E_{\text{null}} \approx 5.4$로 충족)일 때, 참 정규 좌표 추정치의 총 상대 오차 $r_{\text{tot}} := (E_{\text{act}} + E_{\text{comp}})/\min(E_{\text{null}}, E_{\text{no-state}})$가 $c_{\min}^{(1)}$보다 작으면(예: $\sigma = 0.01$ 오라클 디코더 기준 $r_{\text{tot}} = 0.0045 \ll 0.1274$), 참 정규 좌표는 N1a–N1e의 모든 퇴화족과 엄격한 양의 마진으로 분리된다(1-step 해석적 하계 기준 $27\times$, 실제 다중 스텝 M2e `0.3196` 기준 $70.4\times$).
   - **고잡음($\sigma = 0.08$, H10 영역)에 대한 정직한 적용 경계**: $\sigma = 0.08$에서는 오라클 디코더 기준에서도 $r_{\text{tot}} = 0.1964 > c_{\text{C7}}^{(1)} = 0.1274$ (`L_DEH = 0.1872`)이므로 **정리 N1f의 1-step 해석적 하계는 $\sigma = 0.08$에서 분리 보장을 제공하지 않는다** (실제 다중 스텝 수치에서는 `0.1872 < M2e 0.3196`을 유지하지만, 아래 반례 N-C3의 1차 메아리 정렬 편향까지 존재하므로 $\sigma = 0.08$은 정리에 의한 보장 영역이 아닌 실증 검증 영역이다).

**증명.**
- **(N1a)**: $E_{\text{null}} = E_{\text{no-state}} = 0$이므로 보조정리 L1.1을 두 힌지에 적용하면 $2\mu(1-\sqrt{\varepsilon})^2$.
- **(N1b)**: $a_t \perp\!\!\!\perp (\nu_t, \nu_{t+1})$이므로 모든 $a \in \mathcal{A}$에서 $(z_t, z_{t+1}) \mid (a_t = a)$의 분포가 무조건부 $(z_t, z_{t+1})$ 분포와 동일하다. 따라서 임의의 $(A_a, b_a)$에 대해
  $$E_{\text{act}}(z, T) = \sum_a P(a_t=a)\, \mathbb{E}\bigl[(z_{t+1} - A_a z_t - b_a)^2\bigr] \ge \sum_a P(a_t=a)\, E_{\text{null}}(z) = E_{\text{null}}(z).$$
  $E_{\text{null}} = 0$이면 L1.1, $E_{\text{null}} > 0$이면 $c = E_{\text{act}}/E_{\text{null}} \ge 1$에서 L1.2 적용.
- **(N1c)**: $z_{t+1} = g(h(a_t))$는 $a_t$의 결정론적 함수이므로 모든 $a$에서 $\operatorname{Var}(z_{t+1} \mid a) = 0 \implies E_{\text{no-state}}(z) = 0$. L1.1 적용.
- **(N1d)**: $\alpha = 0$이면 (N1c), $\beta = 0$이면 (N1b)로 더 강한 하계 $\mu(1-\sqrt{\varepsilon})^2$가 성립한다. $\alpha\beta \neq 0$에서 $t := \beta^2 / \alpha^2 > 0$로 두자.
  - $E_{\text{no-state}}(z) = \mathbb{E}_a[\operatorname{Var}(\alpha \nu_{\text{st}} + \beta h(a) \mid a)] = \alpha^2$.
  - $\operatorname{Cov}(z_t, z_{t+1}) = \alpha^2$, $\operatorname{Var}(z_t) = \operatorname{Var}(z_{t+1}) = \alpha^2 + \beta^2$이므로 최적 행동 맹목 기울기 $\alpha^* = \frac{\alpha^2}{\alpha^2+\beta^2} = \frac{1}{1+t}$이고 $E_{\text{null}}(z) = (\alpha^2+\beta^2)(1 - (1+t)^{-2}) = \alpha^2 \frac{t(2+t)}{1+t}$.
  - 임의의 $A_a, b_a$에 대해, $a_t = a$ 조건부로 $z_{t+1} - A_a z_t - b_a = (1-A_a)\alpha \nu_{\text{st}} - A_a \beta e_t + (\beta h(a) - b_a)$이며 세 항은 상호 직교(조건부 평균 $0$인 독립 항 + 상수)이므로 최소 분산은 $b_a = \beta h(a)$, $A_a = \frac{\alpha^2}{\alpha^2+\beta^2} = \frac{1}{1+t}$에서 $E_{\text{act}}(z, T) \ge \alpha^2 \frac{t}{1+t}$이다.
  - 따라서 $r_{\text{state}} := E_{\text{act}}/E_{\text{no-state}} \ge \frac{t}{1+t}$이고 $r_{\text{null}} := E_{\text{act}}/E_{\text{null}} \ge \frac{1}{2+t}$이다.
  - $t \mapsto \frac{t}{1+t}$는 엄격 증가, $t \mapsto \frac{1}{2+t}$는 엄격 감소이므로 $\max(\frac{t}{1+t}, \frac{1}{2+t})$의 전역 최솟값은 등호점 $t^2 + t - 1 = 0$, 즉 $t^* = \frac{\sqrt{5}-1}{2}$에서 $\frac{t^*}{1+t^*} = \frac{3-\sqrt{5}}{2} = c_*$이다.
  - 두 힌지 중 더 큰 비율을 갖는 쪽에 보조정리 L1.2를 적용하면 $\mathcal{L}_{\text{DEH}} \ge \frac{\mu c_*}{\mu + c_*} - c_*\varepsilon$.
- **(N1e)**: $\nu_{\text{st}, t+1} = \nu_{\text{st}, t}$이고 $\nu_{\text{st}} \perp\!\!\!\perp (u_t, a_t)$, $\sigma_\nu^2 := \operatorname{Var}(\nu_{\text{st}}) > 0$이므로 행동 $a$ 조건부 잔차는 $z_{t+1} - A_a z_t - b_a = (1 - A_a)\nu_{\text{st}} + \epsilon((\gamma_a - A_a)u_t + \delta_a) - b_a$다. 최적 기울기는 $A_a^* = \frac{\sigma_\nu^2 + \epsilon^2 \gamma_a \operatorname{Var}(u_t)}{\sigma_\nu^2 + \epsilon^2 \operatorname{Var}(u_t)} = 1 + O(\epsilon^2)$이므로 $(1 - A_a^*)^2 \sigma_\nu^2 = O(\epsilon^4)$이고, 최소 1-step 오차는 $E_{\text{act}}(z, T^*) = \epsilon^2 \mathbb{E}[(\gamma_a - 1)^2]\operatorname{Var}(u_t) + O(\epsilon^4)$다. 마찬가지로 행동 맹목 최적 기울기도 $\alpha^* = \frac{\sigma_\nu^2 + \epsilon^2 \operatorname{Cov}(u_t, u_{t+1})}{\sigma_\nu^2 + \epsilon^2 \operatorname{Var}(u_t)} = 1 + O(\epsilon^2)$이므로 $E_{\text{null}}(z) = \epsilon^2 \operatorname{Var}(u_{t+1} - u_t) + O(\epsilon^4) = \epsilon^2 \operatorname{Var}((\gamma_a - 1)u_t + \delta_a) + O(\epsilon^4)$다. 두 식의 비에서 $\epsilon^2$가 정확히 약분되어 $\epsilon \to 0^+$ 선도항 $c_{\text{C7}}^{(1)} = \frac{\mathbb{E}[(\gamma_a - 1)^2]\operatorname{Var}(u_t)}{\operatorname{Var}((\gamma_a - 1)u_t + \delta_a)}$을 얻고, 보조정리 L1.2로 하계가 성립한다.
- **(N1f)**: 무잡음 경우 $E_{\text{act}} = E_{\text{comp}} = 0$ 및 $\min(\kappa^{*2} E_{\text{null}}, \kappa^{*2} E_{\text{no-state}}) = 1$이므로 두 힌지가 모두 $0$이다. 유한 잡음에서는 보조정리 L1.2의 최적 힌지 척도 $\kappa_{\text{opt}} = \sqrt{\frac{y^{*2}-\varepsilon}{E_{\min}}}$ ($y^* = \frac{\mu}{\mu + r_{\text{tot}}}$, $E_{\min} = \min(E_{\text{null}}, E_{\text{no-state}})$)에서 나머지 힌지 및 첨도 상한이 비활성이면 $\mathcal{L}_{\text{DEH}}(\kappa_{\text{opt}} \hat{u}) = \frac{\mu r_{\text{tot}}}{\mu + r_{\text{tot}}} - r_{\text{tot}}\varepsilon < \frac{\mu c_{\min}^{(1)}}{\mu + c_{\min}^{(1)}} - c_{\min}^{(1)}\varepsilon$가 $r_{\text{tot}} < c_{\min}^{(1)}$에서 성립한다. $\square$

---

### 정리 N2 (첨도 상한 힌지에 의한 스파이크·지수 왜곡 배제 및 유한표본 발동 경계)
1. **단일 이상치 스파이크의 정확한 첨도 및 $\varepsilon_{\text{var}}$ 하의 척도 최소화 하계**: $N \ge 2$개 표본 중 $N-1$개가 $0$, 1개가 $M \neq 0$이면 평균 $\bar{z} = M/N$, 분산 $\operatorname{Var}(z) = \frac{M^2(N-1)}{N^2}$, 4차 중심모멘트 $m_4 = \frac{M^4(N-1)(1+(N-1)^3)}{N^5}$이므로 $\varepsilon_{\text{var}} = 0$에서 정확한 첨도 항등식은
   $$\kappa_4^\infty(z) = \frac{1 + (N-1)^3}{N(N-1)} = N - 2 + \frac{1}{N-1}$$
   이다($N = 1080$에서 `1078.0009`). 실제 목적함수에는 $\varepsilon_{\text{var}} = 10^{-6}$이 포함되므로, 고정 비퇴화 척도($\kappa = 1$)에서는 총 손실이 `57,416.89`(이 중 첨도 벌점 `57,405.69`)에 달한다. 적대자가 척도를 $\kappa \to 0$으로 축소하면 $\kappa_4(\kappa z) = \kappa_4^\infty(z)/(1 + \varepsilon_{\text{var}}/(\kappa^2 \operatorname{Var}(z)))^2$가 임계점 $\kappa_{\text{crit}} := \sqrt{\frac{\varepsilon_{\text{var}}}{\operatorname{Var}(z)(\sqrt{\kappa_4^\infty/\kappa_{\max}} - 1)}}$ 이하에서 $\kappa_{\max} = 6.5$ 아래로 내려가 첨도 항이 꺼진다. 이때 $\kappa \le \kappa_{\text{crit}}$에서는 $\kappa^2 E_{\text{null}}, \kappa^2 E_{\text{no-state}} = O(\varepsilon_{\text{var}})$이므로 여기 힌지가 상수 붕괴 하계 $2\mu(1-\sqrt{\varepsilon})^2 = 7.98401$보다 $O(\sqrt{\varepsilon_{\text{var}}}) \approx 10^{-3}$만큼 미세하게 낮아질 수는 있으나(예: $t=1$ 스파이크에서 $\kappa^* = 9.54 \times 10^{-5}$일 때 `7.98322`), **모든 $\kappa \ge 0$에서 $2\mu(1 - O(\sqrt{\varepsilon_{\text{var}}}))^2 \approx 7.98$ 수준으로 강력히 배제**된다.
2. **근사 아핀 불변성과 유한 표본 확률적 발동 경계**: $\varepsilon_{\text{var}} = 0$ 극한에서 임의의 $c_1 \neq 0, c_0 \in \mathbb{R}$에 대해 $\kappa_4(c_1 z + c_0) = \kappa_4(z)$이며, 실제 $\varepsilon_{\text{var}} = 10^{-6}$에서는 활성 여기 척도($\operatorname{Var}(z) \sim O(1) \gg 10^{-6}$)에서 $O(10^{-6})$ 오차로 아핀 불변이다. **단, 유한 표본에서 첨도 항의 "항상 정확히 0 편향"은 보장되지 않으며 확률적(probabilistic) 성질이다**:
   - 주어진 표본에서 $\hat{\kappa}_4(u) \le \kappa_{\max} = 6.5$이면 첨도 힌지 및 그 경사는 정확히 $0$이다.
   - 재현 프로브(`run_p1st001_deh_math_probes.py`, 전용 미사용 시드 `1100186–1100197` 12루트 + 시드 `1100198` 50,000회 몬테카를로)에서 SOW-1 참 $u_t$의 표본 첨도는:
     - 12루트 표본: $N_{\text{ep}}=108$에서 `[3.483, 7.329]`(중앙값 `3.934`, `1/12` 초과), $N_{\text{ep}}=60$에서 `[3.196, 4.426]`(중앙값 `3.579`, `0/12` 초과).
     - **50,000회 몬테카를로(`seed=1100198`)**: 루트당 $\hat{\kappa}_4(u) > 6.5$ 초과 확률은 $N_{\text{ep}}=108$에서 **`0.66% ± 0.04%`** (24루트 중 1개 이상 발동 확률 **`14.6%`**), $N_{\text{ep}}=60$에서 **`1.64% ± 0.06%`** (24루트 중 1개 이상 발동 확률 **`32.7%`**)이다(독립 감사자의 200,000회 점검 `0.71% ± 0.02%` / `1.70% ± 0.03%`, 24루트 `15.8%` / `33.8%`와 오차 범위 내 일치). 발동 시 꼬리를 살짝 평탄화하는 방향(H8 실패 방향)으로 약한 편향이 작용한다.
   - 또한 상한 첨도 힌지는 **첨도를 낮추는(platykurtic) 왜곡**(예: $\tanh(u)$, $\kappa_4 = 2.10$)을 전혀 감지하지 못하며, 그러한 왜곡은 오직 다중 스텝 합성 잔차 $E_{\text{act}} + E_{\text{comp}}$로만 억제된다.
3. **지수·볼록 꼬리 왜곡 억제**: H10 기전 진단에서 확인된 지수 왜곡 $\psi(u) = e^{2u}$ (`kurt_at_scale1 = 152.45`) 및 3차 왜곡 $u + 2u^3$ (`kurt_at_scale1 = 41.99`)은 고정 척도($\kappa=1$)에서 각각 총 손실 `1,068.58`, `64.51`의 강한 벌점을 받으며, $\kappa \ge 0$ 전역 최소화에서도 임계 척도 $\kappa_{\text{crit}}$(`5.88e-5`, `2.74e-4`)에서 각각 `7.98249`, `7.98084`($\sigma=0.01$ 참 좌표 대비 `1,759×`)로 강하게 배제된다.

---

### 정리 N3 (릿지 정칙화 포락선 정리 기반 경사 안정성 및 근사 경계)
상태 맹목 항 $E_{\text{no-state}}(z) = \min_{\{c_a\}} \mathbb{E}[(z_{t+1} - c_{a_t})^2]$의 최적 계수 $c_a^* = \mathbb{E}[z_{t+1} \mid a]$는 무제약 정지 조건 $\partial / \partial c_a = 0$을 정확히 만족하므로, 포락선 정리(Danskin's theorem)에 의해 $c_a^*$를 `detach`한 잔차 제곱의 경사는 정확한 경사와 일치한다.

반면 행동 맹목 항에서 수치 안정화를 위해 릿지 $\delta_{\text{ridge}} = 10^{-8}$을 넣어 $\alpha_{\text{ridge}}^* = \frac{\operatorname{Cov}(z_0, z_1)}{\operatorname{Var}(z_0) + 10^{-8}}$을 `detach`할 때:
- $\alpha_{\text{ridge}}^*$는 **무릿지 $E_{\text{null}}$이 아니라 릿지 목적함수** $\tilde{E}_{\text{null}}(z) := \min_\alpha \{\mathbb{E}[(z_1 - \bar{z}_1 - \alpha(z_0 - \bar{z}_0))^2] + 10^{-8}\alpha^2\}$의 정확한 최솟점이다.
- 무릿지 $E_{\text{null}}$과의 1차 편미분 차이는 $\frac{\partial E_{\text{null}}}{\partial \alpha}\big|_{\alpha_{\text{ridge}}^*} = -\frac{2\operatorname{Cov}(z_0, z_1)\cdot 10^{-8}}{\operatorname{Var}(z_0) + 10^{-8}}$로 정확히 $0$이 아니다.
- 활성 여기 영역($\operatorname{Var}(z_0) \sim O(1)$)에서는 이 차이가 $O(10^{-8})$로 무시 가능하며, $\operatorname{Var}(z_0) \to 0$ 붕괴 근방에서는 $\alpha_{\text{ridge}}^* \to 0$으로 매끄럽게 감쇠해 $1/\operatorname{Var}(z_0)^2$ 발산을 차단하고 $E_{\text{null}} \to \operatorname{Var}(z_1)$ 위에서 힌지 경사가 비퇴화 척도로 복원한다. (후속 Phase 1B `core/neural_co_jepa_g5.py` 구현에서 `detach`된 $\alpha_{\text{ridge}}^*$에 대응하는 릿지 포락선 항을 일관되게 채택하고, 유한 차분 경사 검증을 계약 테스트에 추가할 예정이다.)

---

## 4. 재현 가능한 순방향 반례 프로브 검증 (`run_p1st001_deh_math_probes.py`, 0 gradient steps)

- **재현 스크립트**: `mixdog_phase1_single_tool/experiments/run_p1st001_deh_math_probes.py`
- **원시 JSON**: `mixdog_phase1_single_tool/results/p1st001_deh_math_probes_nonreporting.json` (측정 비용 `0.000651 CPU-h`, `0 gradient steps`)
- **시드 분리**: 세계 스펙 `1100181`, 에피소드 RNG `1100182` (SOW-1, $N_{\text{ep}}=180$, $H=5$, $N=1080$ 표본; $\sigma=0.01$ 오라클 디코더 잠재 잡음 `sd = 0.00882`). $\min_{\kappa \ge 0}$는 $\kappa \in \{0\} \cup [10^{-9}, 10^5]$ 6,000점 로그 격자 + 해석적 힌지·첨도 임계점($\kappa_{\text{crit}}$) 위에서 $\varepsilon_{\text{var}} = 10^{-6}$이 포함된 정의 N0 목적함수 전체를 최소화한 값이다.

| 대적 조건 | DEH-CO-JEPA ($\kappa=1$) | **DEH-CO-JEPA ($\min_{\kappa \ge 0}$)** | $\kappa^*$ / $\kappa_4(\kappa^* z)$ | $\sigma=0.01$ 참 $\hat{u}$ 대비 배율 |
|---|---|---|---|---|
| 참 정규 좌표 $u$ (무잡음) | `2.91327` | **`0.00000`** | `3.958` / `3.67` | 전역 최솟값 |
| 참 정규 좌표 $\hat{u}$ ($\sigma=0.01$, 오라클 디코더) | `2.91158` | **`0.00454`** | `3.948` / `3.66` | `1.0×` (기준) |
| M1: 상수 붕괴 ($z \equiv 3.14$) | `7.98401` | **`7.98401`** | `0.000` / `0.00` | **1,759× 배제** |
| M1b: 준상수 $1 + 10^{-8}u$ (sub-clamp 공격) | **`7.98401`** (확장 복원 경사) | `0.00000` (정규 $u$ 복원) | `3.96e8` / `3.67` | 구 손실은 `0.0301`에서 `sd→0` 따라 `0`으로 붕괴, DEH는 $u$로 복원 |
| M2a: 정적 가우시안 방해변수 $\nu_2$ | `3.99279` | **`3.99200`** | `1.019` / `3.07` | **880× 배제** |
| M2b: 진동자 반지름 $\sqrt{\nu_0^2+\nu_1^2}$ | `6.48529` | **`3.99200`** | `4.764` / `1.86` | **880× 배제** |
| M2c: 2D 진동자 $\nu_0$ | `2.21704` | **`1.88411`** | `1.305` / `1.75` | **415× 배제** |
| M2d: 정상 AR(1) $\nu_3$ | `1.51357` | **`1.43398`** | `0.901` / `3.00` | **316× 배제** |
| M2e: $\nu_2 + 10^{-2} u$ ($\eta$-누설 시험) | `3.97895` | **`0.31957`** | `362.5` / `3.07` | **70.4× 배제** |
| M2f: $\nu_2 + 10^{-3} u$ ($\epsilon$-불변 확인) | `3.99253` | **`0.31940`** | `3625.0` / `3.07` | **70.4× 배제** ($\epsilon\to 0$ 붕괴 없음) |
| M3: 단일 이상치 스파이크 ($t=1$) | `57,416.89` ($\kappa_4=1078.0$) | **`7.98322`** | `9.54e-5` / `6.50` | **1,759× 배제** ($\kappa_{\text{crit}}$ 회피도 `7.98`) |
| M4: 순수 행동 메아리 $e_t$ | `4.25927` | **`3.99637`** | `1.345` / `1.45` | **881× 배제** |
| M5: 황금비 최적 혼합 $\nu_2 + \sqrt{0.618}\, e_t$ | `0.93416` | **`0.83312`** | `0.896` / `2.77` | **183.6× 배제** |
| M6: 지수 왜곡 $e^{2u}$ (H10형) | `1,068.58` ($\kappa_4=152.45$) | **`7.98249`** | `5.88e-5` / `6.50` | **1,759× 배제** |
| M6b: 3차 왜곡 $u + 2u^3$ | `64.5124` ($\kappa_4=41.99$) | **`7.98084`** | `2.74e-4` / `6.50` | **1,759× 배제** |
| M7: 경계 평탄화 $\tanh(u)$ (H8형) | `3.88384` ($\kappa_4=2.10$) | **`0.17840`** | `5.005` / `2.10` | **39.3× 배제** ($E_{\text{act}}+E_{\text{comp}}$ 단독) |

---

## 5. 남아 있는 반례·한계 및 미해결 문제 (정직한 명시)

1. **반례 N-C3 (독립 적대적 감사에서 발견·재현된 고잡음 하 1차 메아리 정렬 편향)**: 관측 잡음 $\sigma > 0$으로 인해 참 정규 좌표 추정치 $\hat{u}$의 예측 잔차 $E_{\text{act}}(\hat{u}) > 0$가 클 때, 행동 평행이동 $\delta_{a_{t-1}}$과 정렬된 무기억 메아리 항 $\alpha e_\delta$를 소량 더한 $z = \hat{u} + \alpha e_\delta$는 $E_{\text{null}}$(분모 역할)을 **1차 항 $O(\alpha)$**으로 키우는 반면 $E_{\text{act}}$(분자 역할)는 **2차 항 $O(\alpha^2)$**으로만 증가시킨다. 따라서 보조정리 L1의 비율 구조상 고잡음에서는 순수 $\hat{u}$가 $\mathcal{L}_{\text{DEH}}$의 정확한 전역 최솟값이 아니다.
   - **재현 프로브(`seed=1100184`, $N_{\text{ep}}=500$)**:
     - $\sigma = 0.01$ (`oracle_sd = 0.0101`): 순수 $\hat{u}$ `0.00518` vs $\hat{u} + 0.1 e_\delta$ `0.02312` (**오염 시 손실 증가**, 저잡음에서는 실질적 무해).
     - $\sigma = 0.08$ (`oracle_sd = 0.0642`): 순수 $\hat{u}$ `0.18720` vs $\hat{u} + 0.1 e_\delta$ **`0.17597`** (**오염 시 손실 감소 확증**).
   - **실증적 귀결**: 고잡음 H10($\sigma=0.08$) 영역에서 DEH-CO-JEPA가 메아리 오염을 얼마나 허용하는지는 정리로 배제되지 않으며, `G-MIXDOG-05` 승인 후 `D_cert` 및 평가기 지표(`|corr|`, `slope_mae`, `k5_err`, 메아리 부분상관 진단)로 직접 정량 측정해야 하는 핵심 미해결 검증 항목이다.
2. **유한 표본 대 모집단 간극 및 암기 경계 (Counterexample N-C2)**: 정리 N1–N2는 **모집단 기댓값(또는 고정 표현)**에 대한 결과다. `D_train` 전체(약 540 전이) **전배치(full-batch) 경사**는 미니배치 추정량 편향을 `D_train` 목적함수 기준으로 제거할 뿐, 모집단 대비 일반화 오차를 $0$으로 만들지 못한다. 잡음이 있는 유한 `D_train`에서는 모든 관측 $x_t$가 서로 다르므로, 과도하게 큰 MLP는 에피소드별 아핀 사슬을 암기해 훈련 손실 $\mathcal{L}_{\text{DEH}}(D_{\text{train}}) \to 0$에 도달할 수 있다. 따라서 **소형 용량(좁은 은닉폭 + weight decay)**, 분리된 **`D_select` 모델 선택**, 그리고 독립 **`D_cert` 일반화 인증**이 필수 방어선이다.
3. **약한 볼록·오목 왜곡($\kappa_4 \le \kappa_{\max}$ 영역) 반례 (Counterexample N-C1)**: $\kappa_4(\psi(u)) \le 6.5$ 안에 드는 완만한 볼록 왜곡(예: $u + 0.15 u^2$)이나 첨도를 낮추는 오목 왜곡(예: $\tanh(u)$, $\kappa_4 = 2.10$)은 첨도 힌지가 발동하지 않으며 오직 다중 스텝 합성 잔차($k=1,2,3$)로만 억제된다.
4. **비볼록 최적화 국소 최솟값 한계 (Open Problem N-O1)**: 정리 N1–N2는 목적함수의 전역적 퇴화 해 배제(N1a–N1e)를 증명하지만, 비선형 MLP 가중치 공간의 비볼록성 때문에 Adam이 항상 전역 최솟값에 수렴함을 보장하지는 않는다. 다중 결정론적 초기화 + `D_select` 선택으로 실증 검증해야 한다.
5. **고차원 다중 자유도 도구 확장 (Open Problem N-O2)**: 본 정리는 Phase 1 단일 스칼라 도구($r=1$)에 특화됐다. $r \ge 2$에서는 스칼라 잔차 힌지를 행렬 특이값/최소 고유값 힌지(및 Veronese 고조파 배제)로 일반화해야 하며 이는 Phase 2 과제다.
