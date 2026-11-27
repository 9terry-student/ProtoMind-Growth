# ProtoMind-OMEGA v2.5 (`H-OMEGA-RKI-001`) — 경쟁 아키텍처 연구 및 최종 수학적 명세

- 작성자: **Neon** | 작성일: **2026-11-27 (KST)**
- 가설 ID: **`H-OMEGA-RKI-001`** (*Revisioned Knowledge and Inquiry: Encoder-Invariant Immutable Knowledge Revisions with Zero-Influence Structural Reparameterization and Hypothesis-Driven Inquiry*)
- 출발 근거: Phase A 직접 인과 감사(`V24_CONFOUND_VERIFICATION_REPORT_KO.md`)의 4대 실측(① `Frozen-Parent Cancellation`이 v2.4 격차의 `76.3%`였으나 제거 후에도 `+0.0366 nats, 4/4` 순수 이득 생존, ② 공유 GRU 드리프트가 동결 단위 출력을 `35.2%` 훼손, ③ `CERTIFIED` 온라인 덮어쓰기, ④ 스텝별 노름 Sham의 `r=0.893` 문맥 누출)

---

## 1. 경쟁 아키텍처 검토 (Phase B · C · D) 및 선정 근거

### 1.1 기능적 불변성(Phase B2) 경쟁 접근 비교
| 접근 | 핵심 원리 | 장점 | 한계 / 선정 여부 |
|---|---|---|---|
| **B-Opt1. 인코더-불변 다중-시간척도 감각운동 궤적 $\Psi(\tilde{x}_t)$ + 불변 Revision + 기능 Witness (채택)** | 각 Revision $K_i^{(r)}$가 공유 GRU 은닉상태 $h_t$ 대신 고정된 결정론적 인과 EMA 궤적 $\tilde{x}_t = [o_t, \bar{o}_t^{(0.5)}, \bar{o}_t^{(0.85)}, a_t, a_{t-1}] \in \mathbb{R}^{18}$ 위에서 표현·변환·문맥 게이트를 정의하고, 인증 시 32-표본 기능 Witness $W_i^{(r)}$를 동결 보존 | **공유 GRU가 아무리 변해도 기존 인증 지식의 의미·기능·문맥 드리프트가 수학적으로 정확히 `0.0`**; 인간 물리 공식·레짐 ID 무주입; 부모-자식 계보 의미 불변 | 장기 비마르코프 지연이 EMA 시간상수를 넘으면 공유 GRU 보조가 필요(단, 공유 백본이 장기 신념을 병행 처리) → **채택** |
| B-Opt2. 공유 표현과 불변 지식 간 좌표 정렬 어댑터 | 공유 GRU가 바뀔 때마다 정렬 행렬 $A_t$로 과거 좌표계에 재투영 | 공유 GRU 표현 직접 재사용 | 정렬 오차가 단계마다 누적되어 장기 기능 불변성 보장 불가 → 기각 |
| B-Opt3. 공유 GRU 전체를 단계마다 스냅샷 복사 | 각 Revision이 탄생 시점의 GRU 전체 사본 보유 | 표현력 유지 | 메모리·FLOPs가 $O(K \cdot |\text{GRU}|)$로 폭발, 동등 예산 비교 불가 → 기각 |

### 1.2 선택적 지식 재사용(Phase C) 경쟁 접근 비교
| 접근 | 핵심 원리 | 장점 | 한계 / 선정 여부 |
|---|---|---|---|
| **C-Opt1. Zero-Influence 읽기 전용 뱅크 + 비대칭 0-초기화 FiLM 구조 재매개변수화 + 쌍선형 조합기 (채택)** | 신규 과제에서 부모 추론 출력을 **강제 합산하지 않음**(`ParentOut_OFF`); 읽기 전용 불변 뱅크 특징 $\mathbf{m}_{\text{bank}}(\tilde{x}_t)$가 공유 백본 은닉층 $z_t$를 FiLM 변조($\tilde{z}_t = z_t \odot (1 + W_\gamma q) + W_\beta q$)하고 쌍선형 조합 출력 $W_{\text{comp}} q$을 형성. **외부 투영($W_\gamma, W_\beta, W_{\text{comp}}$)만 `0` 초기화하고 내부 선택·조합 가중치($W_p, P_1, P_2$)는 비영 Xavier 초기화** | **`b0` 초기 편향 정확히 `0.0`**, **Step-1 비영 기울기 보장(Gradient Starvation 원천 차단!)**, `Frozen-Parent Cancellation` 100% 제거, 표현·전이 함수 구조 자체를 재매개변수화 | 초기 1스텝은 기저망과 동일하므로 즉각 0-shot 추론 이득은 별도 선택 게이트 학습 후 발현 → **채택** |
| C-Opt2. 게이트와 변환 동시 0 초기화 | $g_k=0$과 $W_k=0$ 동시 초기화 | 초기 영향 0 | $\partial L/\partial g_k = \partial L/\partial W_k = 0$ 안장점(Gradient Starvation) → 기각 |
| C-Opt3. 초기 가중치 Warm-start 전용 | 이전 파라미터로 신규망 초기화만 수행 | 구현 단순 | 단순 전이와 지식 내용 매개 구분 불가, 다중 Revision 선택 조합 불가 → 대조군으로만 유지 |

---

## 2. OMEGA v2.5-RKI 최종 수학적 명세

### 2.1 인코더-불변 감각운동 궤적 및 공유 세계 모델 백본
원시 관측 $o_t \in \mathbb{R}^{4}$, 행동 $a_t \in \mathbb{R}^{3}$만 입력받는다(레짐/메커니즘 ID·공식 무노출):
1. **인코더-불변 다중-시간척도 궤적 $\Psi$** (파라미터 없음, 모든 학습에 대해 `0.0` 불변):
   $$\bar{o}_t^{(0.5)} = 0.5\,\bar{o}_{t-1}^{(0.5)} + 0.5\,o_t, \qquad \bar{o}_t^{(0.85)} = 0.85\,\bar{o}_{t-1}^{(0.85)} + 0.15\,o_t$$
   $$\tilde{x}_t = \big[o_t;\; \bar{o}_t^{(0.5)};\; \bar{o}_t^{(0.85)};\; a_t;\; a_{t-1}\big] \in \mathbb{R}^{18}$$
2. **공유 부분관측 백본 + 경쟁 내부 설명 분기 ($H^{(1)}, H^{(2)}$)**:
   $$h_t = \operatorname{GRU}_\theta([o_t; a_{t-1}], h_{t-1}) \in \mathbb{R}^D, \qquad u_t = [h_t; o_t; a_t]$$
   $$z_t = \operatorname{MLP}_{\text{base}}(u_t) \in \mathbb{R}^D$$
   두 개의 독립 **경쟁 내부 설명 헤드(Competing Internal Explanation Branches)** $H^{(1)}, H^{(2)}$가 서로 다른 에피소드 부트스트랩 부분집합으로 학습되어 서로 다른 설명 $\hat{\mu}^{(1)}_{t+1}, \hat{\mu}^{(2)}_{t+1}$을 유지한다:
   $$\hat{\mu}^{(e)}_{t+1} = o_t + \operatorname{Head}^{(e)}(z_t) \;\; (e \in \{1, 2\}), \qquad \hat{\mu}^{\text{base}}_{t+1} = \tfrac{1}{2}(\hat{\mu}^{(1)}_{t+1} + \hat{\mu}^{(2)}_{t+1})$$
   이분산 우연 잡음 헤드 $\log \hat{\sigma}^2_{t+1} = \operatorname{clip}(W_\sigma z_t + b_\sigma, -5.5, 2.5)$ 및 초과 미설명 잔차 예측기 $\hat{r}_{\text{unexp}}(u_t)$를 병행한다. **생애/프로브 전체에 걸쳐 지속적인 Adam 옵티마이저 상태**를 유지한다(A3 교정).

### 2.2 불변 지식 Revision의 수학적 정의 ($K_i^{(r)}$)
각 지식 단위(개념 $i$, Revision 번호 $r \ge 1$)는 6-튜플로 정의된다:
$$K_i^{(r)} = \big(\Phi_i^{(r)},\; F_i^{(r)},\; C_i^{(r)},\; W_i^{(r)},\; P_i^{(r)},\; E_i^{(r)}\big)$$
- **$\Phi_i^{(r)}(\tilde{x}_t, \mathbf{m}_{P_i}) \in \mathbb{R}^{r_u}$**: 인코더-불변 궤적 $\tilde{x}_t$와 명시적 부모 Revision 뱅크 출력 $\mathbf{m}_{P_i}$(부모가 있으면 조합 입력, 없으면 $\mathbf{0}$)로부터 계산되는 저랭크 기능 표현 (`r_u = 12`).
- **$F_i^{(r)}(\Phi_i^{(r)}) \in \mathbb{R}^{d_o}$**: 해당 지식의 기능적 전이 예측 변환 $\Delta\hat{\mu}_i^{(r)}$.
- **$C_i^{(r)}(\tilde{x}_t) \in (0, 1)$**: 고잔차 vs 저잔차 경험에서 자체 학습된 인코더-불변 적용 문맥 게이트.
- **$W_i^{(r)} = \{(\tilde{x}^{(m)}, \Phi_i^{(r)}(\tilde{x}^{(m)}), F_i^{(r)}(\tilde{x}^{(m)}))\}_{m=1}^{32}$**: 인증 시점 동결 저장되는 **기능적 Witness 집합**. 모든 후속 학습 후에도 $\max_m \|F_{\text{now}}(\tilde{x}^{(m)}) - F_{\text{cert}}(\tilde{x}^{(m)})\|_2 = 0.0$ (**진짜 기능 불변성**)을 검증한다.
- **$P_i^{(r)}$**: 불변 부모 Revision ID 튜플 목록 `[(parent_concept_id, parent_rev_num), ...]` 및 분기 사유(`ROOT_DISCOVERY`, `COMPOSITIONAL_CHILD`, `COUNTEREXAMPLE_REVISION`).
- **$E_i^{(r)}$**: 표본분리 인증 e-process 로그-자산, 문맥-가중 반사실 이득 이력, 비활성 보존 블록 수, 반례 CUSUM 통계.

**불변 Revision 생명주기 및 반례 분기(Phase B3)**:
1. `SHADOW_HOLD` ($\pi=0$, 절단 충격 `0.0`) → 독립 검증 통과 시 `PROVISIONAL` ($\pi=1$, 표본분리 e-process 시작) → $E_{\text{cert}} \ge \log(1/0.05)$ 충족 시 **`CERTIFIED` (가중치 영구 동결, 온라인 Adam 영구 제외, Witness $W_i^{(r)}$ 기록!)**.
2. **문맥 외 비활성 보존**: $\bar{c}_{i,b} < \tau_{\text{ctx}}$ (`0.10`)이면 전역 NLL과 무관하게 강등·갱신 `0회`, `preserved_inactive_blocks` 누적.
3. **문맥 내부 반례 검출 및 Revision 분기**: $\bar{c}_{i,b} \ge \tau_{\text{ctx}}$에서 국소 반사실 이득 $\bar{g}^{\text{loc}}_{i,b} < -\delta_{\text{harm}}$이 누적되어 반례 CUSUM이 임계값을 초과하면:
   - 기존 $K_i^{(r)}$의 가중치는 **절대 덮어쓰지 않고** 상태를 `SUPERSEDED_DORMANT`로 전환(원래 문맥 재등장 시 재활성화 가능, 뱅크에 계보 보존!).
   - 즉시 **신규 분기 Revision $K_i^{(r+1)}$** (`parent_rev = (i, r)`, `branch_reason = 'COUNTEREXAMPLE_REVISION'`)를 반례 문맥에 대해 `SHADOW_HOLD`로 생성·검증·승격한다!

### 2.3 Phase C — Zero-Influence 읽기 전용 지식 뱅크 + FiLM 구조 재매개변수화
신규 과제(또는 $K_1 \to K_2 \to K_3$ 조합 학습)에서, 읽기 전용 불변 뱅크 $\mathcal{B}_{\text{anchor}}$는 **신규 과제의 추론에 부모 출력을 강제 합산하지 않는다(`ParentOut_OFF`)**. 대신 불변 표현 벡터를 노출한다:
$$\mathbf{m}_k(\tilde{x}_t) = c_k(\tilde{x}_t)\,\big[\Phi_k(\tilde{x}_t);\; F_k(\tilde{x}_t)\big] \in \mathbb{R}^{r_u + d_o}$$
신규 학습자는 다음 **구조적 재매개변수화(FiLM) + 쌍선형 조합 경로**로 뱅크를 선택적 활용한다:
$$q_{\text{bank}}(\mathbf{m}) = \tanh\!\Big(W_p \mathbf{m} + W_{\text{pair}}\big[(P_1 \mathbf{m}) \odot (P_2 \mathbf{m})\big] + b_p\Big) \in \mathbb{R}^{d_a}$$
$$\tilde{z}_t = z_t \odot \big(1 + W_\gamma\, q_{\text{bank}}(\mathbf{m})\big) + W_\beta\, q_{\text{bank}}(\mathbf{m}), \qquad \hat{\mu}_{t+1} = o_t + \operatorname{Head}(\tilde{z}_t) + W_{\text{comp}}\, q_{\text{bank}}(\mathbf{m})$$
- **비대칭 Zero-Influence 초기화**: $W_\gamma = \mathbf{0},\, W_\beta = \mathbf{0},\, W_{\text{comp}} = \mathbf{0}$ (초기 `b0` 편향 **정확히 `0.0`**!), 반면 $W_p, P_1, P_2, W_{\text{pair}}$는 **비영 Xavier 초기화** → Step 1에서 $\frac{\partial \mathcal{L}}{\partial W_\gamma}, \frac{\partial \mathcal{L}}{\partial W_\beta}, \frac{\partial \mathcal{L}}{\partial W_{\text{comp}}} \neq \mathbf{0}$ (**Gradient Starvation 0%!**).
- **4대 엄밀 인과 개입 (모두 동일 지속 Adam 파라미터 집합 사용!)**:
  1. `Normal`: 실제 불변 뱅크 $\mathbf{m}_{\text{bank}}(\tilde{x}_t)$.
  2. `Knowledge_Blocked`: $\mathbf{m}_{\text{bank}} \leftarrow \mathbf{0}$ (무부모 시 정확히 `0.0` No-Op).
  3. **`CapacityMatched_ConstNorm_Sham`**: 각 슬롯 $k$를 입력과 통계적으로 독립인 스텝-인덱스 등방 가우시안으로 대체하되 **배치 평균 상수 RMS 노름**으로 스케일링 → **선형 $R^2 \le 0$, 2층 비선형 MLP $R^2 \le 0$, dCor 붕괴, AND `corr(norm, c_k) == 0.0000`!**
  4. `Restored_Knowledge`: 전반부 `Knowledge_Blocked`(`0.0` 일치), 후반부 `Normal` 복원.
- **Train × Eval 교차 검증**: `Normal` 학습 후 `Normal Eval`과 `Blocked Eval`을 모두 기록해 기저 전이와 조합 뱅크 의존도를 분리 측정.

### 2.4 Phase D — 5대 내부 진단 및 비언어적 자율 탐구 목표 (`RKI_Active`)
매 블록 시작 시 Core는 내부 통계만으로 현재 지배적 미설명 현상 유형을 진단하고 비언어적 탐구 목표 $G_b$를 자율 선택한다:
1. **`DISAMBIGUATE_HYPOTHESES`**: 경쟁 설명 분기 불일치 $\operatorname{mean}\|\hat{\mu}^{(1)} - \hat{\mu}^{(2)}\|^2$가 우연 잡음 바닥을 초과할 때 → 후보 행동 $a^{(1..M)}$ 중 $I_{\text{disambig}}(a) = \|\hat{\mu}^{(1)}(a) - \hat{\mu}^{(2)}(a)\|^2 + 0.6 \operatorname{Var}_k(c_k F_k(a)) - \eta_{\text{noise}}\hat{\sigma}^2(a) + \eta_{\text{div}} d_{\text{min}}(a, \mathcal{A}_{\text{recent}})$를 최대화(최근 선택 행동과의 **거리 반발 다양성 항 $\eta_{\text{div}} d_{\text{min}}$** 추가로 v2.4의 $R^2$ 열세 교정!).
2. **`FALSIFY_PROVISIONAL`**: 미인증 `PROVISIONAL` Revision이 존재할 때 → 그 문맥 내부($c_k(a) > 0.35$)에서 불일치·예측 잔차가 가장 큰 반례 후보 행동을 선택해 능동 검증.
3. **`BOUNDARY_PROBE`**: 인증된 Revision의 문맥 경계 $4 c_k(a)(1 - c_k(a))$가 큰 영역을 탐구해 적용 범위 경계 정밀화.
4. **`STRUCTURE_DISCOVERY`**: 미설명 초과 잔차 $\hat{r}_{\text{unexp}}(a) - \eta_{\text{noise}}\hat{\sigma}^2(a)$ 최대화(단, 순수 우연 잡음 영역은 $-\eta_{\text{noise}}\hat{\sigma}^2$로 회피).
