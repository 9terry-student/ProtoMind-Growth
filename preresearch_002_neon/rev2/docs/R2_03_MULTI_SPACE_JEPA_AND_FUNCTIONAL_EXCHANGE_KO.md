# R2-03 — Multi-Space JEPA Redesign and Coordinate-Free Functional Knowledge Exchange

본 문서는 지시서 §4와 §6의 핵심 문제 — **(1) 이질적 전문 학습기 체제에서 JEPA의 역할을 어떻게 근본 재설계할 것인가?** 및 **(2) 서로 다른 차원과 내부 좌표계를 가진 학습기들이 오염 없이 기능적 지식을 교환하고 공동 원리를 형성하는 수학적 인터페이스는 무엇인가?** — 를 엄밀히 정식화한다.

---

## 1. JEPA의 6가지 구조 후보 비교 및 2단 다중 공간 JEPA 채택

지시서 §4가 제시한 6가지 JEPA 구조 옵션을 비교해 단순 병렬 JEPA의 함정을 피하고 최적의 수학적 통합을 선택한다.

| JEPA 구조 옵션 | 장점 | 구조적 한계 | `NOUS-HFC` 통합 역할 |
|---|---|---|---|
| **1. 공통 단일 JEPA 인코더 + 이질 전문기** | 원시 고차원 감각의 방해자 제거를 1회 공유 | 전문기별 시간척도·국소 기하 이질성을 단일 잠재 차원에 억지 수용; 공유 인코더 갱신 시 전역 표류 위험 | **Tier-1 공유 감각 줄기($E_{\text{shared}}$)**로 채택 + `E_repr` 행동 재앵커링으로 표류 차단 |
| **2. 완전 독립 다중 JEPA** | 학습기 간 간섭 `0` | 고차원 감각 전처리 중복($M\times$ 계산 낭비), 교차 인과 결합($s_2 \to s_1$) 탐지 실패 | 단독 배제 (단순 병렬 실행은 통합이 아님) |
| **3. 공유 표현 + 로컬 표현 동시 보유 (Two-Tier)** | 감각 잡음 제거 공유 + 세포별 자유 차원 $d_k$·고유 좌표계 허용 | 공유-로컬 간 중복 학습 위험 $\to$ **조건부 혁신 VISReg($z_k^{\text{loc}} \mid z^{\text{shared}}, \text{Pa}(k)$)**로 해결 | **핵심 채택 구조!** |
| **4. 서로 다른 잠재 공간 간 예측·기능 교환** | $d_i \ne d_j$, $R_i \ne R_j$에서도 지식 공유 | 원시 잠재 정렬/평균은 비식별 붕괴 $\to$ **좌표 불변 기능 패킷(FKP)**으로 교량 구축 | **핵심 교환 인터페이스 (정리 R2-3)** |
| **5. 기존 지식에 따라 성장·분화하는 JEPA** | 단순 세계는 작게, 복합 세계는 동적 확장 | 무분별 확장 시 FLOPs·과적합 폭발 $\to$ **상각-MDL 전향 검증 게이트** 필수 | **핵심 성장 메커니즘 (정리 R2-5)** |
| **6. JEPA가 새 전문 학습기 필요성을 발견** | 인간 설계 없이 미모델링 구조(곱셈·사건 래치) 자율 탐지 | 순수 잡음과 구조적 잔차 혼동 위험 $\to$ **JEPA 구조적 잔차 탐지기(`jepa_structural_residual_score`)**로 분리 | **자율 세포 탄생(Spawn) 트리거** |

### `NOUS-HFC`의 2단 다중 공간 JEPA 정식화
1. **Tier 1 — 공유 행동-인과 + C-JEPA 감각 줄기 ($E_{\text{shared}}: o_{\le t}, a_{<t} \mapsto z_t^{\text{shared}} \in \mathbb{R}^{d_0}$)**:
   원시 무라벨 감각 스트림에서 행동 개입 초과 분산 $\Delta\Sigma_{\text{act}} = \Sigma_{\text{marg}} - \bar{\Sigma}_{\text{cond}}$과 C-JEPA 결합 영향 $\Sigma_{\text{coup}}$(비기울기: `multi_space_jepa.py`, 신경: §12 제안)으로 느린 무관 방해자($\rho=0.985$)를 선제 제거한다.
2. **Tier 2 — 이질적 개념세포별 국소 JEPA 공간 ($E_k: z_t^{\text{shared}}, \{u_j\}_{j\in\text{Pa}(k)} \mapsto z_{k,t} \in \mathbb{R}^{d_k}$)**:
   각 개념세포 $C_k$는 자신만의 차원 $d_k$와 임의의 국소 좌표계($R_k \in O(d_k)$) 위에서 로컬 예측 표현을 학습한다. 기존 Rev 1 `NOUS-QJEPA`의 2섬유$(z^{\mathcal{K}}, z^{\text{free}})$는 **`NOUS-HFC`에서 인증된 세포가 $1$개 그룹이고 자유 잔차 세포가 $1$개인 특수 사례**로 정확히 환원된다!
3. **JEPA 잔차 기반 자율 세포 탄생(Spawn) 신호**:
   현재 `LIVE` 세포 집합 $\mathcal{C}_{\text{live}}$의 예측 잔차 $r_t = y_t - \hat{y}_t$ (또는 잠재 예측 잔차 $e_{t+1}$)에 대해, 비모수/저비용 구조 프로브(이차 상호작용 및 시간 자기상관 혁신)가 **held-out 전향 분산**을 유의하게 줄일 때($\max(\text{gain}_{\text{bilin}}, \text{gain}_{\text{state}}) > \tau_{\text{spawn}}$)만 "알레아토릭 잡음이 아닌 **학습 가능한 미모델링 구조**"로 판정하고 신규 `HOLD` 세포를 생성한다.

---

## 2. 정리 R2-2 — 이질 좌표계에서 매개변수·원시 잠재 평균의 수학적 붕괴

**정리 R2-2 (`FedAvg` / `FedMA` / `FedProto` 불가능성 및 파괴적 간섭)**:
동일한 인과 법칙 $y = f^*(x)$를 학습하는 두 개념세포 $C_1, C_2$가 각각 내부 잠재 공간 $\mathcal{Z}_1 \in \mathbb{R}^{d_1}$, $\mathcal{Z}_2 \in \mathbb{R}^{d_2}$를 가진다고 하자.
1. **(차원·아키텍처 이질성)**: $d_1 \ne d_2$이거나 동역학 족이 다르면(예: `state_dyn` vs `event_latch`), 매개변수 평균 $\frac{1}{2}(\theta_1 + \theta_2)$와 원시 잠재 평균 $\frac{1}{2}(z_1 + z_2)$는 **수학적으로 정의조차 되지 않는다**.
2. **(연속 직교 대칭 붕괴 — ContraMamba M8a / LeJEPA $O(d)$ 대칭)**: $d_1 = d_2 = d$이고 구조가 완전히 동일하더라도, LeJEPA/VISReg는 잠재 공간을 $O(d)$ 직교군까지만 식별하므로 $E_2 = R E_1$, $w_2 = R w_1$ ($R \in O(d)$)이 항상 발생한다. 두 세포의 행동 출력은 항등적으로 일치($\|C_1(x) - C_2(x)\| \equiv 0$)하지만:
   - `FedAvg` 평균 가중치 $\bar{E} = \frac{1}{2}(I + R)E_1$, $\bar{w} = \frac{1}{2}(I + R)w_1$는 예측 출력 $\frac{1}{4} w_1^\top (I + R^\top)(I + R) E_1 x = \frac{1}{2} w_1^\top (I + \frac{R + R^\top}{2}) E_1 x$를 생성하며, 특히 $R = -I$ (또는 고유값 $-1$ 방향)에서는 **정확히 $0$으로 완전 소멸**한다(`R2-P0` 실측: 행동 오차 `0.0`인 두 세포의 `FedAvg` NMSE **`1.0058`**!).
   - `FedProto` 원시 잠재 평균 $\bar{z} = \frac{1}{2}(I + R) z_1$ 역시 동일하게 소멸하며(`R2-P0` 실측: `FedProto` NMSE **`1.0058`**; `R2-V3` 실측: **`51.83×`** 폭발), 이산 순열만 정렬하는 `FedMA`도 연속 회전 $R \in O(d) \setminus S_d$에서 실패한다.
3. **(무보정 프록시 증류 `FedDF`의 오염 취약성)**: 공용 탐침 위 출력 앙상블 $\bar{f}(x) = \sum_{k=1}^K \pi_k f_k(x)$는 좌표 불변이지만, 오염 동료 $k^*$가 편향 $\delta_{\text{poison}}$을 주입하면 수신기 편향이 $\Omega(\pi_{k^*} \|\delta_{\text{poison}}\|)$로 증폭된다(`R2-V3` 실측: **`43.85×`** 및 공통구조 없는 세계 **`31.85×`** 폭발). $\square$

---

## 3. 정리 R2-3 — 좌표 불변 증거 관문 기능 연합 (Evidence-Gated Functional Federation)

### 정의 3.1 (인증 기능 지식 패킷, Functional Knowledge Packet — FKP)
송신 세포 $C_i$가 이질적 수신 학습기 $L_j$에게 전달하는 교환 화폐는 다음 4-튜플로 정의한다.
$$\mathcal{M}_{i \to j} \;=\; \Bigl(\Phi_i(\mathcal{P}_{\text{shared}}),\;\; \mathcal{I}_i^{\text{inv}},\;\; \mathcal{D}_i = (\mu_i, r_i),\;\; c_i^{\text{cf}}\Bigr)$$
- $\Phi_i(\mathcal{P}_{\text{shared}})$: 공유 경험 탐침 창 위에서의 **좌표 불변 행동 출력**(임의의 $d_i, R_i \in O(d_i)$, 선형/상태/래치 아키텍처에 완전 불변!).
- $\mathcal{I}_i^{\text{inv}}$: 서로 다른 감각 공간(지지 불일치) 사이에서도 전이 가능한 **좌표 불변 구조 불변량**(스펙트럼 고유값, 보존 법칙).
- $\mathcal{D}_i$: 송신 세포의 경험 지지 인증서(중심·반지름).
- $c_i^{\text{cf}}$: 송신 세포의 누적 반사실 전향 신용.

### 정리 R2-3 (3단계 오염 방어 방벽과 창발 공동 지식 형성)
수신 학습기 $L_j$가 $K$개의 이질적 동료 패킷 $\{\mathcal{M}_{i \to j}\}_{i=1}^K$을 다음 **3단계 방벽**으로 수용할 때:
1. **(1단계 — 지지 겹침 관문)**: $\|\mu_i - \mu_j\|_2 > 2.5(r_i + r_j)$인 OOD 동료는 적합 전에 즉시 배제한다(`R2-V3`: OOD 채택률 **`0.0%`**).
2. **(2단계 — `tau0=0` 포함 정확 주변화 `HSS-KSE-R1` 관문)**: 동료 출력 $u_i = \Phi_i(X)$가 수신기의 설계 행렬 $\text{span}(X)$ 내부에 놓일 수 있으므로, 단순 OLS 직교 투영(동료 신호 소거 위험!) 대신 **Sherman–Morrison 정확 주변 우도**로 경쟁시킨다:
   $$H_{\text{local}}: y - b_0 \sim \mathcal{N}\!\bigl(0, \sigma^2(I + \tau_0 X X^\top)\bigr), \qquad H_i: y - b_0 \sim \mathcal{N}\!\bigl(0, \sigma^2(I + \tau_0 X X^\top + g u_i u_i^\top)\bigr)$$
   양 가설 모두에 $\tau_0 = 0$을 동일하게 포함한 격자 위에서 주변화하고 사전 총량을 $\pi(H_{\text{local}}) = 1-\alpha_0$, $\sum_{i=1}^K \pi(H_i) = \alpha_0$로 정규화하면:
   - 참 동료 $u_i$는 $\tau_0 \approx 0$에서 $D$-차원 로그 행렬식 페널티를 면제받아 **정확한 베이즈 오컴 보상**을 획득하고(`R2-V3`: 참 동료 채택률 **`87.5%`**, NMSE **`0.330`**),
   - 모든 동료가 무관한 영가설($H_{\text{local}}$) 하에서는 $K \to \infty$에서도 가족별 오활성 확률이 $\le \frac{\alpha_0}{1-\alpha_0}$로 유계된다(`R2-V3B`: R013-N형 세계 거짓 통합 **`0.0%`**, `NMSE = 1.000`).
3. **(3단계 — `HOLD` $\to$ 반사실 전향 신용 관문, Anti-R013-Poisoning)**: 2단계를 통과한 동료는 즉시 `LIVE`가 되지 않고 `HOLD`로 진입한 뒤, 분리된 전향 검증 구간 $D_{\text{val}}$에서 **동료를 제거했을 때의 전향 부호 손실**
   $$\Delta \ell_{\text{cf}}(i) := L_{\text{fwd}}(\text{local only}; D_{\text{val}}) - L_{\text{fwd}}(\text{local} + u_i; D_{\text{val}}) > \tau_{\text{cf}}$$
   을 엄격히 통과할 때만 승격한다. 따라서 R013에서 발생했던 "잔차 보상으로 가려진 오염 지식의 사용"이 원천 차단된다(`R2-P0` 오염 퇴출 **`100%`**, `R2-V3` 오염 채택 **`0.0%`**).
4. **(개별 학습기 단독 불가 창발 공동 지식)**: 학습기 $A$(뷰 $X_A$, 개념 $C_A$)와 학습기 $B$(뷰 $X_B$, 개념 $C_B$)가 각자의 좌표 불변 출력 $(u_A, u_B)$를 교환하면, 어느 한 학습기도 단독 관측 공간에서 표현할 수 없는 **교차 비선형 곱($u_A \cdot u_B$) 및 교차 사건-게이트 상태 래치($\text{latch}(u_B, \mathbb{I}[u_A > \tau])$)**를 공동 형성하고 신규 복합 전문 학습기 $U_{AB}$로 승격할 수 있다(`R2-V4`: 승격 `100%`, 신규 생애 `FF = 0.088` vs Fresh / `0.095` vs 가법 연합, `16/16` 전승). $\square$
