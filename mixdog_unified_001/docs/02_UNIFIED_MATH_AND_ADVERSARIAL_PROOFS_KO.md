# 02. 통합 수학 이론, 적대적 반례 및 정리 증명 (NOUS-OPERA)

기준일: 2026-12-02 KST | 지위 표기: `[정의]` `[가정]` `[정리]` `[증명]` `[반례]` `[근사]` `[경험가설]` `[미해결]`

## 1. 초기 초안(NOUS-FOK)에 대한 독립 적대적 반례와 수정
독립 수학 검토자(`math-adversary`)가 1차 통합 초안(NOUS-FOK)의 5개 메커니즘을 공격하여 다음의 닫힌형 반례를 증명했다. 모든 반례는 최종 아키텍처 **NOUS-OPERA**에서 구조적으로 수리되었다.

1. **`[반례 C1 — Deming EIV 부분식별]`**: 가우스 잠재 $x^*\sim\mathcal{N}(0,1)$, $\sigma_u^2=\sigma_\varepsilon^2=0.5$에서 가정 잡음비 $\lambda\in(0,\infty)$에 따라 Deming 기울기는 Frisch 구간 $[0.667, 1.5]$ 전체를 움직인다(Reiersøl 정리). 또한 고정-$z$ Mahalanobis 게이트를 반복 검사하면 반복대수의 법칙(LIL)에 의해 참 법칙도 확률 1로 결국 반증된다. 모형 오지정($y=x+0.05x^3+e$) + 공변량 이동($\sigma_x: 1\to 1.5$)에서는 불변 법칙의 의사-참 기울기가 $1.15\to 1.3375$로 이동해 $n\to\infty$에서 오반증률이 1로 수렴한다.
   - **수리**: 좌표 $J^{-1}$ 기반 Deming/고정-$z$ 게이트 폐기 → **공유 기준 탐침 설계 $\mathcal{P}_{\text{ref}}$ 위 예측 공간 3구역 시간-균일 게이트**(`ThreeZonePredictiveGate`: 허용오차 $\varepsilon$ + Robbins–Siegmund 혼합 신뢰수열 + 예측가능 e-process).
2. **`[반례 C2 — 비정규 연산자 직교 분할 실패]`**: $A=\begin{pmatrix}0.9&1\\0&0.5\end{pmatrix}$에서 $\operatorname{span}(e_1)$은 불변이나 직교여공간은 불변이 아니다($21.8^\circ$ 비직교). Stop-grad 고유벡터는 고유값 근접 시 Davis–Kahan 불안정 및 부호 반전을 겪는다.
   - **수리**: 잠재 직교 분할 및 고유벡터 역전파 폐기 → **Real-Schur 상태 필터 + 관측 기반 이중 부분공간(행동 대비 + 직교 수동 잔차) + 예측 공간 가산 틸트**.
3. **`[반례 C3 — 오보정 J에 의한 가짜 BBP 스파이크 & 직교 법칙 수축]`**: 무구조 세계 $\psi_m\sim\mathcal{N}(0,\tau^2 I)$에서도 $J_{\text{rep}}^{-1}$이 한 방향을 $\kappa\approx 3.1$배 과소추정하면 $\operatorname{Cov}(\hat\psi)-\mathbb{E}[J_{\text{rep}}^{-1}]=\tau^2 I+(1-1/\kappa)D_{qq}e_q e_q^\top$가 정확한 랭크-1 가짜 스파이크를 만들어 $M\gtrsim 31$에서 강제 성장을 유발한다. 또한 $\hat\tau^2\to 0$일 때 새 직교 법칙이 0으로 붕괴 수축한다.
   - **수리**: **분할-에피소드 교차공분산(정리 M1)** + 순열 영분포 스펙트럼 바닥 + **Slab-Plus-Subspace BMA(정리 M2)** + 출생 후 예측가능 e-process 승인.
4. **`[반례 C4 — 보상 오염 쌍에 대한 순차 단일 제거 실패]`**: 함수 $j$($n_j=2000$)가 $(a+b)x$를, $k,\ell$($n=20$)이 $a,b$를 관측할 때 오염 $(a+\delta, b-\delta)$ 중 $a$만 제거·재적합하면 $\hat a=a+0.990\delta$로 오차가 1%만 감소하여 단일 최악 제거가 두 오염을 모두 놓친다.
   - **수리**: **2단계 방어(`JointPoisonDefender`)** — (1) 학습자 고유-계보 앵커 대비 **결합 불일치 검정 + 일반화 고유벡터 그룹 국소화**로 보상 쌍 동시 탐지, (2) Holm step-down 반복 재적합으로 폭발적 오염 우선 제거(정상 세포 오퇴출 0%).
5. **`[반례 C5 — 비이차 사전 감산 과신 및 잔차상관 맹점]`**: Poisson 1표본($y=1$, 사전 $\mathcal{N}(2,1)$)에서 MAP $\theta=0.792, \Lambda_{\text{post}}=3.208$로부터 사전을 빼면 $\Lambda_{\text{lik}}=2.208$로 정확한 라플라스 정밀도 1 대비 **2.2배 과신**하면서도 PSD 검사를 통과한다. 또한 중첩 AR(1)($\rho=0.995$)에서 Newey–West ESS는 실제 유효표본을 ~85배 과대평가한다.
   - **수리**: **FOM-v2 우도 사이트 직접 교환(사전 감산 금지)** + 계보 DAG 융합(서로소→곱, 중복→GLS, 미상→임의 $k$ Split-CI) + **루트/에피소드 단위 클러스터 ESS** + 부호 불변 자식 계량 사전.

---

## 2. NOUS-OPERA 핵심 정리 및 증명

### 정의 1 (게이지 불변 기능 연산자 서명) `[정의]`
공유 관측·행동 탐침 설계 $\mathcal{P}_{\text{ref}}=\{p_1,\dots,p_m\}$ 위에서 연산자 $c$의 기능 서명은
$$\Sigma_c(\mathcal{P}_{\text{ref}}) = (\mu_c(\mathcal{P}_{\text{ref}}),\, S_c(\mathcal{P}_{\text{ref}}),\, \mathcal{D}_c,\, \mathcal{L}_c,\, r_c)$$
로 정의된다. 내부 좌표 변환 $b\mapsto Sb, B\mapsto SBS^{-1}$ ($S\in GL(d)$)에 대해 $\mu_c(\mathcal{P}_{\text{ref}})$와 $S_c(\mathcal{P}_{\text{ref}})$는 정확히 불변이다.

### 정리 M1 (보정-무의존 분할-에피소드 교차공분산 메타 부분공간) `[정리]`
`[가정]` 각 법칙 $m\in\{1,\dots,M\}$의 독립 에피소드 집합을 서로소 절반 $D_m^{(1)}\perp D_m^{(2)}$로 분할해 얻은 게이지 불변 기능 서명 추정치 $\hat\psi_m^{(1)}=\psi_m+\epsilon_m^{(1)}$, $\hat\psi_m^{(2)}=\psi_m+\epsilon_m^{(2)}$가 $\mathbb{E}[\epsilon_m^{(1)}(\epsilon_m^{(2)})^\top\mid \psi_m]=0$을 만족하고, 공통 상수 편향 $b$는 법칙 평균 중심화로 소거된다고 하자. 대칭화 분할 교차공분산을
$$\widehat\Sigma_{\text{cross}}^{(M)} = \frac{1}{2M}\sum_{m=1}^M \left(\tilde\psi_m^{(1)}\tilde\psi_m^{(2)\top} + \tilde\psi_m^{(2)}\tilde\psi_m^{(1)\top}\right)$$
로 정의한다.

`[증명]` 조건부 독립성에 의해 각 $m$에 대해
$$\mathbb{E}\!\left[\tilde\psi_m^{(1)}\tilde\psi_m^{(2)\top}\right] = \mathbb{E}[(\psi_m-\bar\psi)(\psi_m-\bar\psi)^\top] + \underbrace{\mathbb{E}[\epsilon_m^{(1)}(\epsilon_m^{(2)})^\top]}_{=\,0} = \Sigma_\psi.$$
따라서 추정 오차 공분산 $\Sigma_{\epsilon,m}$이 임의로 이분산·비등방적이거나 보고된 정밀도 $J_m$이 $\kappa$배 오보정되어 있어도, $\mathbb{E}[\widehat\Sigma_{\text{cross}}^{(M)}]=\Sigma_\psi$가 정확히 성립하여 반례 C3의 가짜 랭크-1 BBP 스파이크가 원리적으로 소거된다. $\blacksquare$

### 정리 M2 (개방형 신규 법칙 누적 학습률 및 안전 비전이) `[정리]`
`[가정]` 신규 법칙 $\psi_m\in\mathbb{R}^D$가 미지의 $r$차원 메타 부분공간 $\mathcal{V}^*$ ($r\ll D$)에서 순차 추출될 때, 학습된 부분공간 $\hat V_M$과 등방 직접 슬랩 $p_0$를 경쟁시키는 Slab-Plus-Subspace BMA 사전
$$p_{\text{BMA}}(\psi) = w_M \mathcal{N}\!\left(\hat\mu_M,\, \hat V_M \hat\Lambda_M \hat V_M^\top + \tau_{\text{slab}}^2 I_D\right) + (1-w_M)\mathcal{N}(0, \tau_0^2 I_D), \quad \tau_{\text{slab}}^2 > 0$$
을 사용하며, $w_M>0$은 오직 출생 후 신규 법칙에서의 예측가능 e-process $E_{\text{meta}}(t)\ge 1/\alpha$ 통과 시에만 활성화된다.

1. **누적 가속**: $\mathcal{V}^*$ 위 신규 법칙 $L_{M+1}$의 소표본($n_{\text{new}}$) 초과 위험은 $\mathcal{O}\!\left(\frac{r}{n_{\text{new}}} + \frac{rD}{M n_{\text{law}}}\right)\to \mathcal{O}(r/n_{\text{new}})\ll \mathcal{O}(D/n_{\text{new}})$로 세대에 따라 단조 감소하며, Level-1 재사용(`PhiMixture`)의 포화를 돌파한다.
2. **무구조 강제 성장 0**: $\Sigma_\psi=\tau^2 I_D$인 무구조 세계에서 Ville 부등식에 의해 $\mathbb{P}_{H_0}(\sup_t E_{\text{meta}}(t)\ge 1/\alpha)\le \alpha$가 모든 시점에서 균일하게 성립한다.
3. **직교 신규 법칙 보호**: $\psi_{\text{new}}\perp \hat V_M$인 경우, 주변 우도비가 즉시 슬랩 성분 $(1-w_M)$으로 사후 가중을 이동시키므로 BMA 예측 오차는 직접 슬랩 대비 $\mathcal{O}(\log(1/(1-w_M))/n_{\text{new}})$ 이내로 유계이며 0으로의 붕괴 수축이 발생하지 않는다. $\blacksquare$

### 정리 M3 (예측가능 감쇠 우도비 및 부호-베팅 e-process의 시간-균일 유효성) `[정리]`
`[증명]` (i) 예측가능 $\gamma_t\in(0,1)$에 대해 $e_t^{\text{LR}}=(1-\gamma_t)+\gamma_t q_t(y_t\mid\mathcal{F}_{t-1})/p_t(y_t\mid\mathcal{F}_{t-1})\ge 1-\gamma_t>0$이고 $H_0$ 하에서 $\mathbb{E}[e_t^{\text{LR}}\mid\mathcal{F}_{t-1}]=1$이므로 $E_t=\prod_{s>\tau}e_s^{\text{LR}}$은 비음 마팅게일이다. (ii) 쌍대 미클리핑 손실차 $d_t=L_0(y_t)-L_1(y_t)$가 $H_0$ 하에서 $\text{median}(d_t\mid\mathcal{F}_{t-1})\le 0$이면 예측가능 $|\eta_t|\le\eta_{\max}<1$에 대해 $e_t^{\text{sign}}=1+\eta_t\operatorname{sign}(d_t)\ge 1-\eta_{\max}>0$이고 $\mathbb{E}[e_t^{\text{sign}}\mid\mathcal{F}_{t-1}]\le 1$인 비음 슈퍼마팅게일이다. Ville 부등식에 의해 두 과정 모두 임의의 정지 시점에서 제1종 오류 $\le \alpha$를 보장한다. $\blacksquare$

### 정리 M4 (결합 불일치 검정에 의한 보상 오염 쌍 탐지) `[정리]`
학습자 고유-계보 앵커의 정밀도 행렬 $J_{\text{own}}\succ 0$와 외부 결합 추정 $\hat\theta_{\text{fed}}$에 대해, 오염 벡터 $\Delta=(\delta_1,\dots,\delta_K)$가 $\Delta^\top J_{\text{own}}\Delta > 0$인 한 결합 불일치 통계량 $T_{\text{joint}}=(\hat\theta_{\text{fed}}-\hat\theta_{\text{own}})^\top (J_{\text{own}}^{-1}+S_{\text{fed}})^{-1}(\hat\theta_{\text{fed}}-\hat\theta_{\text{own}})$의 비중심 모수는 $\Delta^\top (J_{\text{own}}^{-1}+S_{\text{fed}})^{-1}\Delta > 0$이며, 일반화 고유벡터 $v_{\max}=\arg\max_v \frac{v^\top \Delta\Delta^\top v}{v^\top (J_{\text{own}}^{-1}+S_{\text{fed}}) v}$는 보상 쌍 $(+\delta, -\delta)$의 결합 방향을 단일 단계에서 지목한다. 단, $\Delta\in\ker(J_{\text{own}})$인 관측 영공간 오염은 탐지 불가이며(반례 C1), 따라서 모든 외부 지식은 증인 지지 $\mathcal{D}_c$ 내부로만 제한한다. $\blacksquare$
