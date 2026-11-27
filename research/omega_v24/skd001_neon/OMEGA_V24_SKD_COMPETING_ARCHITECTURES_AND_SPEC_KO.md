# ProtoMind-OMEGA v2.4 (`H-OMEGA-SKD-001`) — 경쟁 아키텍처 분석 및 최종 수학적 명세

- 작성자: **Neon** | 작성일: **2026-11-27 (KST)**
- 가설 ID: **`H-OMEGA-SKD-001`** (*Self-organizing Knowledge Differentiation inside Shared Latent Dynamics*)
- 연구 계보: RKG-001(`omega_v23_rkg_neon`) · RKG-002(`omega_v23_rkg_followup_neon`)의 Level 2/3 개발 기준 미충족 진단에서 출발

---

## 1. 핵심 연구 가설 (`H-OMEGA-SKD-001`) 및 RKG와의 관계

### 1.1 기존 RKG 가설과의 관계
- **RKG-001/002 가설**은 소형 기저망(`8,980` params) 바깥에 **가법 잔차 출력 슬롯** $\Delta \hat{z}_k$을 추가하고, 저차원 외부 버스(`48D`)로 신규 슬롯을 초기화·변조함으로써 지식 매개 재귀 성장을 시도했다.
- **RKG-002에서 확인된 구조적 한계**:
  1. **표현력 천장**: 외부 가법 슬롯은 공유 잠재 표현을 형성하지 못해, 동등 Replay를 갖춘 단일망(`C0_Replay_Monolithic`)의 밀집 표현 적응력에 크게 열세였다.
  2. **전역 오차 오귀인**: 비정상 다단계 전환에서 전역 NLL 상승이 국소적으로 옳은 슬롯까지 조기 강등(`10강등`)시켰다.
  3. **수동 관찰의 식별 한계**: 수동 외생 행동만으로는 동일한 과거 데이터를 설명하는 경쟁 잠재 메커니즘을 구별할 수 없었다.

### 1.2 `H-OMEGA-SKD-001` 명제 및 반증 가능한 예측
> **명제**: 공유 잠재 표현과 전이 동역학 **내부**에서 경험적 잔차 구조에 의해 자율적으로 분화되고, 자체 학습된 문맥 게이트로 국소적 설명 책임을 지는 기능적 부분공간 단위들이 **새로운 문제의 잠재 표현 조합과 학습 과정에 직접 참여**할 때, (a) 기존 가법 잔차 연산자(`RPC`)보다 강한 인과적 지식 매개 신규 학습이 나타나며, (b) 조합적·문맥 재등장·능동 식별 환경에서 동등 자원의 비모듈형 단일망(`Monolithic + Replay`)을 유의미하게 상회할 수 있다.

**이 가설은 참으로 전제되지 않는다.** 다음 중 하나라도 DEV에서 관측되면 해당 세부 명제는 **반증(`DEV_FALSIFIED`)**된다:
- **F1 (인과 매개 반증)**: 조합적 신규 프로브에서 `SKD_Normal`이 동일 warm-start·동일 추론(`b0 diff=0`)·동일 경험의 `SKD_Blocked` 및 `SKD_NonlinearSham`을 사전 등록 절대 대응 효과 크기(`Δ_NLL >= +0.040 nats`, 승률 `>= 3/4`) 이상 상회하지 못함.
- **F2 (단일망 우월성 반증)**: 조합적·문맥 재등장 환경에서도 `Monolithic_MaxMatched` 및 `Monolithic_ActiveMatched`가 `SKD_Unified`를 일관되게 능가함.
- **F3 (국소 보존·반례 수정 반증)**: 문맥 전환 시 비활성 지식을 보존하지 못하거나, 국소 반례 주입 시 해당 지식만 선택적으로 강등·수정하지 못하고 무관한 지식까지 훼손함.
- **F4 (능동 탐구 반증)**: 행동 식별 환경에서 `Active_SKD_Inquiry`가 `Passive_Exogenous` 및 `Random_BudgetMatched`를 상회하지 못하거나, 노이즈 미끼 채널(noisy TV)에 포획됨.

---

## 2. Phase A1 — 4가지 경쟁 아키텍처 비교 및 선정 근거

| 방향 | 핵심 메커니즘 | 장점 | 근본적 한계 / 반증 위험 | 선정 여부 |
|---|---|---|---|---|
| **D1. 공유 잠재 동역학 내부의 가역적 기능 부분공간 분화 (`SKD-Subspace`)** | 강력한 공유 인코더·잠재 전이망 $h_t \in \mathbb{R}^D$ **내부**에 자체 문맥 게이트 $c_k(h_t, a_t)$와 저랭크 변환 $\Phi_k(h_t, a_t) \in \mathbb{R}^D$을 자율 분화하고, 신규 학습 시 기존 단위 출력을 잠재 공간에서 선형+쌍선형 조합 | 단일망 수준의 공유 표현력 유지; 문맥별 국소 보존·반례 국소화 가능; 기존 추론(`b0`)을 건드리지 않고 지식 매개 경로만 정확히 차단·Sham 가능 | 분화가 단순 표현 분할에 그치면 `Monolithic` 대비 이득 없이 연산비만 증가할 위험 | **선정 (OMEGA v2.4-SKD 주 아키텍처)** |
| **D2. 순수 조합 연산자 그래프 (`SKD-OpGraph`)** | 밀집 공유망 없이 이산적 학습 연산자들의 합성 그래프만으로 전이 함수 구성 | 구조적 해석성 극대화 | 초기 냉시동 최적화 경직성 및 밀집 결합 환경(`monolithic_dense_coupled`)에서 극심한 표현 열세 | 기각 (회귀·밀집 환경 취약) |
| **D3. 지식 기반 메타-가소성·초기화 전용 (`SKD-MetaInit`)** | 과거 지식이 신규 과제에서 단일망의 학습률·초기화·경사 투영만 변조 | 구현 단순, 파라미터 증가 최소 | 명시적 문맥-보존 단위가 없어 문맥 재등장·국소 반례 수정(Phase A2) 불가 | 기각 (A2 요구 미충족) |
| **D4. 강력한 비모듈형 학습자 내부의 암묵적 분화 (`Monolithic + Replay`)** | 단일 밀집 GRU/MLP 잠재 세계 모델 + 앵커 리플레이 | 밀집 연속 결합 환경에서 최적화·표현 효율 최상, 오버헤드 최소 | 비정상 문맥 전환 시 표현 얽힘(interference)과 국소 반례 수정 취약성 가설 | **필수 최강 경쟁 대조군** (`MaxMatched` & `ActiveMatched` 2종 유지) |

**표현의 단순 분할 vs 실제 기능적 지식 분화의 판별 기준**:
- 단순 클러스터링·게이트 활성화 분산은 지식 분화로 인정하지 않는다. 단위 $k$는 반드시 **(1) 자체 문맥 영역 $c_k > \tau$에서의 반사실적 NLL 개선(local knockout $\Delta_k > 0$)**, **(2) 무관 문맥에서의 저간섭($c_k \approx 0$)**, **(3) 신규 조합 과제에서의 인과적 매개 기여(`Normal` vs `Blocked/Sham`)**로 기능적 지식을 입증해야 한다.

---

## 3. OMEGA v2.4-SKD 최종 수학적 명세

### 3.1 부분관측 상태 인코더 및 공유 잠재 전이 기저망 (인간 개념/레짐 ID 무주입)
Core는 원시 관측 $o_t \in \mathbb{R}^{d_o}$와 행동 $a_t \in \mathbb{R}^{d_a}$만 입력받는다.
1. **부분관측 신념(Belief) 인코더** (단일층 GRU, 은닉 차원 $D$):
   $$h_t = \operatorname{GRU}_\theta\big([o_t; a_{t-1}],\, h_{t-1}\big) \in \mathbb{R}^D, \quad u_t = [h_t;\, o_t;\, a_t] \in \mathbb{R}^{D + d_o + d_a}$$
2. **공유 기저 전이망 + 불확실성 헤드 (앙상블 경량 헤드 $E=2$ 포함)**:
   $$z^{\text{base}}_t = \operatorname{MLP}_{\text{base}}(u_t) \in \mathbb{R}^D$$
   $$\hat{\mu}^{\text{base}}_{t+1} = o_t + W_\mu z^{\text{base}}_t + b_\mu, \quad \log \hat{\sigma}^2_{t+1} = \operatorname{clip}\big(W_\sigma z^{\text{base}}_t + b_\sigma,\; \log \sigma_{\min}^2,\; \log \sigma_{\max}^2\big)$$
   별도의 경량 보조 헤드 $W_{\mu}^{(2)} z^{\text{base}}_t$가 기저 앙상블 불일치(epistemic disagreement)를 추정하며, 학습 손실은 가우시안 NLL + 앵커 리플레이($\mathcal{L}_{\text{replay}}$)다.

### 3.2 자율 분화 기능 부분공간 단위 (Knowledge Subspace Units, 최대 $K_{\max} = 6$)
각 단위 $k \in \{1, \dots, K_{\max}\}$는 다음 4-상태 가역 생명주기를 갖는다:
$$\text{EMPTY} \longrightarrow \text{SHADOW\_HOLD} \longrightarrow \text{PROVISIONAL} \longleftrightarrow \text{CERTIFIED} \longleftrightarrow \text{DORMANT}$$

각 비어있지 않은 단위 $k$는 다음 파라미터로 구성된다:
- **자체 학습 문맥 게이트 (Context Scope Gate, 레짐 ID 무사용)**:
  $$c_k(u_t) = \sigma\!\Big(w_{c,k}^\top \operatorname{tanh}(W_{c,k} u_t + b_{c,k}) + \beta_{c,k}\Big) \in (0, 1)$$
  *문맥 학습 규칙*: `SHADOW_HOLD` 시드 버퍼에서 **기저 오차가 유의하게 큰 표본($y^{\text{ctx}}_i = 1$)**과 **기저가 이미 잘 설명하는 표본($y^{\text{ctx}}_i = 0$)**에 대해 이진 교차엔트로피로 $c_k$를 초기화·갱신함으로써, 인간 레이블 없이 **단위 $k$가 실제로 책임져야 할 상태-행동 문맥**을 스스로 학습한다.
- **저랭크 잠재 변환 연산자** (랭크 $r = 12$):
  $$\phi_k(u_t) = \tanh(U_k u_t + b_{u,k}) \in \mathbb{R}^r, \qquad \Phi^{\text{lat}}_k(u_t) = V_k \phi_k(u_t) \in \mathbb{R}^D, \qquad \Delta\hat{\mu}_k(u_t) = W^{\text{out}}_k \phi_k(u_t) \in \mathbb{R}^{d_o}$$
  - `SHADOW_HOLD`: 주 추론 가중치 $\pi_k = 0$ (**Shadow HOLD 불변량**: 회수 시 추론 절단 충격 정확히 `0.0`).
  - `PROVISIONAL` / `CERTIFIED`: 활성 가중치 $\pi_k \in (0, 1]$로 **기존 추론 경로**에 기여:
    $$\hat{\mu}^{\text{infer}}_{t+1} = \hat{\mu}^{\text{base}}_{t+1} + \sum_{k \in \mathcal{A}} \pi_k\, c_k(u_t)\, \Delta\hat{\mu}_k(u_t)$$

### 3.3 Phase A2 — 문맥 국소화 반사실 검증·보존·반례 수정 (전역 NLL 오귀인 제거)
매 블록 $b$의 독립 검증 배치 $\mathcal{D}_b$에서, 각 활성 단위 $k$의 **문맥-가중 국소 반사실 이득(context-weighted local counterfactual gain)**을 계산한다:
$$g_{k,i} = \ell\!\Big(o_{i+1};\, \hat{\mu}^{\text{infer}}_{i+1} - \pi_k c_k(u_i)\Delta\hat{\mu}_k(u_i),\, \hat{\sigma}_{i+1}^2\Big) - \ell\!\Big(o_{i+1};\, \hat{\mu}^{\text{infer}}_{i+1},\, \hat{\sigma}_{i+1}^2\Big)$$
$$W_{k,b} = \sum_{i \in \mathcal{D}_b} c_k(u_i), \qquad \bar{g}^{\text{loc}}_{k,b} = \frac{\sum_{i \in \mathcal{D}_b} c_k(u_i)\, g_{k,i}}{\max(\epsilon,\, W_{k,b})}$$
1. **비활성 문맥 보존 (Out-of-Context Preservation)**:
   - 만약 평균 문맥 활성도 $\bar{c}_{k,b} = W_{k,b} / |\mathcal{D}_b| < \tau_{\text{active}}$ (`0.12`)이면, 현재 환경은 단위 $k$의 적용 범위 밖이다.
   - **전역 NLL이 아무리 올라도 단위 $k$의 신뢰 점수·e-process·파라미터를 일체 갱신·강등하지 않는다!** 단위 $k$는 동결 보존(`PRESERVED_INACTIVE`)되어 향후 문맥 재등장 시 즉시 재활성화된다.
2. **국소 반례 검출 및 수정 (Localized Counterexample Revision)**:
   - 오직 $\bar{c}_{k,b} \ge \tau_{\text{active}}$일 때만 단위 $k$가 현재 현상에 대해 설명 책임을 진다.
   - **승격 e-process (`PROVISIONAL → CERTIFIED`)**: 승격 후 표본분리(sample-split) 무할인 예측가능 선형 베팅 로그-자산 $E^{\text{cert}}_{k,b} = E^{\text{cert}}_{k,b-1} + \log\big(1 + \lambda_k \operatorname{clip}(\bar{g}^{\text{loc}}_{k,b} - \delta_{\text{null}}, -0.5, 0.5)\big)$. $E^{\text{cert}}_{k,b} \ge \log(1/\alpha_{\text{cert}})$이고 연속 양수 블록을 충족하면 `CERTIFIED` 승격.
   - **국소 반례 강등 (`→ DORMANT`)**: 자기 문맥 내부에서 $\bar{g}^{\text{loc}}_{k,b} < -\delta_{\text{harm}}$(단위 $k$를 켜는 것이 끄는 것보다 나쁨!)이 누적되는 국소 반례 CUSUM $S^{\text{harm}}_{k,b} = \max(0, S^{\text{harm}}_{k,b-1} - \bar{g}^{\text{loc}}_{k,b} - \delta_{\text{harm}})$이 임계값 $h_{\text{harm}}$을 넘으면 **오직 단위 $k$만 `DORMANT`로 강등**한다. 무관한 단위 $m \neq k$는 전혀 훼손되지 않는다.
   - **경쟁 설명 공존 및 기억 예산 선택**: 서로 다른 문맥 또는 동일 문맥에서 경쟁하는 단위들은 각자의 반사실 이득으로 공존·경쟁하며, $K_{\max}$ 도달 시 국소 누적 효용이 최하위인 비인증 단위만 교체한다.

### 3.4 Phase A3 — 지식 매개 신규 학습 버스 및 정확한 인과 개입 설계
신규 과제(또는 신규 후보 단위 $j$의 분화·적응) 시, **동결된 부모 지식 집합 $\mathcal{K}_{\text{prior}}$**이 신규 학습에 참여하는 유일한 경로를 **Latent Knowledge Mediation Bus** $\mathbf{m}_{\text{prior}}(u_t) \in \mathbb{R}^{K_{\max} \cdot r}$로 수학적으로 격리한다:
$$\mathbf{m}_{k}(u_t) = \begin{cases} c_k(u_t)\,\operatorname{detach}(\phi_k(u_t)) \in \mathbb{R}^r, & k \in \mathcal{K}_{\text{prior}} \\ \mathbf{0}, & \text{otherwise} \end{cases}$$
신규 학습 적응기(Compositional Latent Adapter $\mathcal{C}_{\text{new}}$)는 자기 경로 $u_t$와 Prior Bus $\mathbf{m}_{\text{prior}}(u_t)$를 **선형 + 쌍선형 조합**하여 잠재 공간 내에서 신규 전이 보정을 형성한다:
$$q_{\text{self}}(u_t) = \tanh(W_s u_t + b_s) \in \mathbb{R}^{d_a}, \qquad q_{\text{prior}}(\mathbf{m}) = \tanh\!\Big(W_p \mathbf{m} + W_{\text{pair}}\big[(P_1 \mathbf{m}) \odot (P_2 \mathbf{m})\big] + b_p\Big) \in \mathbb{R}^{d_a}$$
$$\Delta \hat{\mu}_{\text{new}}(u_t, \mathbf{m}) = W^{\text{out}}_{\text{self}}\, q_{\text{self}}(u_t) + W^{\text{out}}_{\text{prior}}\, \big(q_{\text{prior}}(\mathbf{m}) \odot (1 + \gamma\, q_{\text{self}}(u_t))\big)$$
*(초기화 시 $W^{\text{out}}_{\text{self}} = \mathbf{0},\, W^{\text{out}}_{\text{prior}} = \mathbf{0}$ → 신규 적응기 부착 직후 블록 $b=0$에서 **기존 추론 예측이 정확히 `0.0` 보존**됨!)*

**4대 인과 개입 모드의 엄밀한 정의**:
1. **`Normal`**: $\mathbf{m} = \mathbf{m}_{\text{prior}}(u_t)$.
2. **`Knowledge_Blocked`**: 기존 추론 $\hat{\mu}^{\text{infer}}_{t+1}$(부모 단위 포함)과 기저망 warm-start·리플레이는 100% 보존하고, 오직 $\mathbf{m} \leftarrow \mathbf{0}$ 및 $W^{\text{out}}_{\text{prior}}, W_p, W_{\text{pair}}$ 기울기 차단.
   - **무부모 No-Op 정리**: $\mathcal{K}_{\text{prior}} = \emptyset \implies \mathbf{m}_{\text{prior}} \equiv \mathbf{0} \implies$ `Normal`과 `Knowledge_Blocked`는 모든 스텝·파라미터에서 **정확히 `0.0` 동일**.
3. **`Nonlinear_Sham` (비선형 정보 파괴·노름 일치 Sham)**: 기존 추론은 100% 보존하고, 각 부모 슬롯 $k \in \mathcal{K}_{\text{prior}}$의 버스 벡터를 **스텝-인덱스 결정론적 등방성 가우시안 난수** $\tilde{\mathbf{m}}_k(t)$로 대체하되 노름을 정확히 일치시킨다:
   $$\tilde{\mathbf{m}}_k(t) = \frac{\|\mathbf{m}_k(u_t)\|_2}{\|\epsilon_k(t)\|_2 + 10^{-12}}\, \epsilon_k(t), \qquad \epsilon_k(t) \sim \mathcal{N}(\mathbf{0}, I_r) \perp (u_t, h_t, a_t)$$
   - $\tilde{\mathbf{m}}_k(t)$는 입력 $u_t$와 통계적으로 독립이므로 **선형 Ridge $R^2 \le 0$**뿐 아니라 **2층 비선형 MLP 프로브 $R^2 \le 0$** 및 **거리상관(Distance Correlation, dCor) 붕괴**를 동시에 검증한다!
   - 무부모 시 $\|\mathbf{m}_k\|_2 = 0 \implies$ **정확히 `0.0` No-Op**.
4. **`Restored_Knowledge`**: 전반부 블록($b_0 \dots b_{H/2}$)은 `Knowledge_Blocked`와 정확히 동일(`max_diff = 0.0`), 후반부 블록($b_{H/2+1} \dots b_H$)에서 $\mathbf{m}_{\text{prior}}$를 복원한다.

### 3.5 Phase A4 — 독립 능동 탐구 (Knowledge-Driven Active Inquiry) 및 경험 교환 통제
동일한 OMEGA v2.4-SKD 코어에 외생 보상 없이 순수 내부 지식 상태만으로 후보 행동 $\{a^{(1)}, \dots, a^{(M)}\}$ ($M=12$)을 평가하는 탐구 점수를 정의한다:
$$I_{\text{SKD}}(h_t, a) = \underbrace{\big\|\hat{\mu}^{\text{base},(1)}(h_t, a) - \hat{\mu}^{\text{base},(2)}(h_t, a)\big\|_2^2}_{\text{기저 인식 불확실성 (Epistemic)}} + \underbrace{\operatorname{Var}_{k \in \mathcal{A}}\!\big(c_k \Delta\hat{\mu}_k(h_t, a)\big)}_{\text{경쟁 지식 단위 불일치}} + \underbrace{\eta_{\text{res}}\, \hat{e}_{\text{unexp}}(h_t, a)}_{\text{미설명 잔차 예측기}} - \underbrace{\eta_{\text{noise}}\, \frac{1}{d_o}\sum_{d=1}^{d_o} \hat{\sigma}_{d}^2(h_t, a)}_{\text{우연 잡음 회피 (Anti-Noisy-TV)}}$$
- **독립 비교 4조건 (구조 전환과 절대 혼합 금지)**:
  1. `Passive_Exogenous`: 표준 외생 행동.
  2. `Random_BudgetMatched`: 동일 행동 노름·예산의 무작위 탐색.
  3. `Active_SKD_Inquiry`: $\arg\max_{a^{(m)}} I_{\text{SKD}}(h_t, a^{(m)})$ 선택.
  4. **Yoked Experience-Swap (`Yoked_ActiveData → Passive_SKD / Monolithic`)**: `Active_SKD_Inquiry`가 수집한 동일한 `(o_t, a_t, o_{t+1})` 원시 궤적을 수동 `SKD`와 `Monolithic+Replay`에 주입하여 **(i) 자기 선택 경험의 정보 가치**와 **(ii) 지식 매개 학습 동역학의 고유 이득**을 완전히 분리한다.
