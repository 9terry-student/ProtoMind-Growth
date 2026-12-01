# 04 — Unified Architecture: NOUS-QOL (Quotient-Operator Lattice)

본 문서는 §11의 경쟁 아키텍처 후보 4종을 근본 계산 원리 수준에서 비교한 뒤, 최종 주후보 **NOUS-QOL (Quotient-Operator Lattice)**의 전체 내부 상태, 14개 핵심 구성 요소(§10), 학습 능력 자기 발전 경로(§8), 능동 탐구(§9), 복잡도 분석 및 구현 가능한 의사코드를 완전하게 정의한다.

---

## 1. 독립 경쟁 아키텍처 후보 비교 (§11)

단순 점수표 대신 각 후보의 **근본 계산 원리, 성립 조건, 결정적 취약점**에 근거해 비교한다.

### 후보 A — `RQ-JEPA` (근본 개조 잔차-몫공간 JEPA, §6A)
- **원리**: 다중 시간척도 잠재 예측기 $z_{t+1} = f_\theta(z_t, a_t)$ + 이층 닫힌형 연산자 헤드(R004) + 슬롯 분해 + 사후 증류.
- **장점**: 고차원 연속 센서(시각 등)와 비닫힘 비선형 동역학에 자연스럽게 확장됨.
- **치명적 약점**: ① ContraMamba M8a의 경로 의존 직교 비식별성(`87–90°`)으로 슬롯 정체성 표류, ② 비양자화 잠재의 다단 합성 붕괴(R012 `3.4×`), ③ 공유 신경 가중치 때문에 4종 간선 외과적 반증과 P17 인과 추적이 불가능, ④ 소표본 효율 열세(R010 GRU `7–20×` 열세) 및 미승인 gradient 의존.

### 후보 B — `AK-OP` (순수 적응형 Koopman / 확장 연산자 사전, §6B)
- **원리**: 성장하는 명시적 연산자 기저 $\Psi_{\mathcal{K}}$ 위의 선형 Koopman / 희소 베이즈 추정과 사전 인수분해.
- **장점**: 닫힌형 대수, 소표본 효율, 높은 해석 가능성.
- **치명적 약점**: ① 진자 같은 연속 스펙트럼 비선형계에서 유한 차원 선형 폐쇄 실패(`3–22×` 열세, 외삽 `9×` 폭주), ② 사전 밖 구조를 스스로 탐지할 직교 비모수 잔차 계층 부재, ③ 순수 사전 확장만으로는 상위 연속 다양체·법칙→목적 컴파일이 부재.

### 후보 C — `CAT-SYN` (범주론적 각성-수면 프로그램 합성, §6D)
- **원리**: 타입 함수형 DSL/조합자 위 베이지안 프로그램 유도 + 각성-수면 라이브러리 압축 + 형식 증명기.
- **장점**: 고차 추상 조합자 생성과 P18 F축 형식 지식 발견에 가장 직접적.
- **치명적 약점**: ① 연속 동역학·부분 관측·확률 잡음 바닥(NSKE)에서 탐색 마비(R009 X1 지연 `3.6–8.1×` 열세), ② 큰 조합자 추가 시 분기 수 지수 폭발(R009 `72 CPU-h`), ③ 초기 DSL 설계가 인간 사전(P05/P06)을 과도하게 선점할 위험.

### 후보 D (최종 주후보) — **`NOUS-QOL` (Quotient-Operator Lattice)**
- **원리**: **단일 FWL 직교 이중 분해** $\mathcal{F} = \mathcal{F}_{\mathcal{A}}(\mathcal{K}, \mathcal{C}) \oplus \mathcal{F}_{\mathcal{R}_\perp}$ 아래에서, 명시적 지식은 **쌍선형-전환 최소 상태공간 대수($\mathcal{B}$)**와 **지지-인덱스 행동 몫공간**으로 표현하고, 비닫힘 잔차는 **직교 비모수 예측기($\mathcal{R}_\perp$)**가 맡으며, 학습·인수분해·상위 스키마·법칙 컴파일·라카토슈 반증·이중 불확실성 탐구를 **엄격한 전향 MDL + 유한 표본 `HSS-KSE` + Anytime-Valid NSKE**로 통합한다.
- **선정 근거**: 후보 A의 비선형 유연성($\mathcal{R}_\perp$, 향후 승인 시 선택적 gradient 플러그인 가능), 후보 B의 닫힌형 소표본 효율·대수 합성($\mathcal{A}_{\mathcal{K}}$), 후보 C의 소인수분해·상위 원리 추상화($\mathcal{T}$)를 부품 나열이 아닌 **FWL 직교 몫공간 대수라는 하나의 계산 원리**로 통합한다.
- **보조 경쟁 후보 유지**: 장기적으로 시각 등 초고차원 비구조 센서에 진입할 때 `RQ-JEPA`의 인코더를 NOUS-QOL의 $\mathcal{R}_\perp$ 직교 잔차 계층 내부 모듈로 결합하는 하이브리드 경로를 열어 둔다(단, 별도 gradient 승인 후).

---

## 2. NOUS-QOL의 14개 핵심 구성 요소 수학적 정의 (§10)

### 2.1 Core의 전체 내부 상태 $\mathcal{M}_t$
시점 $t$에서 Core의 완전하고 직렬화·복원 가능한 내부 상태는 7-튜플이다.

$$\mathcal{M}_t \;=\; \Big(\;\mathcal{K}_t,\;\; \mathcal{G}_t,\;\; \mathcal{T}_t,\;\; \mathcal{C}_t,\;\; \mathcal{S}^{\text{live}}_t,\;\; \mathcal{R}_{\perp, t},\;\; \mathcal{L}^{\text{epist}}_t\;\Big)$$

| 기호 | 구성 요소 | 수학적 정의 및 역할 |
|---|---|---|
| $\mathcal{K}_t$ | **개념 격자(Concept Lattice)** | 버전 관리된 기능적 개념 노드 집합 $\{c_i\}$ (불변 ID, 단조 revision, Snapshot/Live/Hold 상태) |
| $\mathcal{G}_t$ | **타입 분리 4종 간선 DAG** | $(V_t, E_{\text{op}}, E_{\text{alg}}, E_{\text{prior}}, E_{\text{res}})$ — 실행·대수·사전·형제 결합 의존성 분리 |
| $\mathcal{T}_t$ | **상위 이론 계층(Theory Layer)** | $(\mathcal{T}_{\text{man}}, \mathcal{T}_{\text{inv}}, \mathcal{T}_{\text{gram}})$ — 연속 스키마 다양체, 보존/대칭 법칙, 타입 생성 문법 |
| $\mathcal{C}_t$ | **문맥·좌표 어댑터 상태** | 이산 문맥 라이브러리(A→B→A 재활성화) + 연속 표류 임베딩 + 액추에이터 앵커 직교 정렬 $Q_{\text{sens}}$ |
| $\mathcal{S}^{\text{live}}_t$ | **운영 지속 잠재 상태** | 활성 개념들의 최소 상태공간 벡터 $\{s_{c, t} \in \mathbb{R}^{r_c}\}$ (원시 이력 버퍼 없이 $O(\sum r_c)$ 갱신, 정확 차단·복원 가능) |
| $\mathcal{R}_{\perp, t}$ | **직교 잔차 몫공간 예측기** | $P_{\mathcal{A}}^\perp$ 위에서 작동하는 비모수 커널/RKHS 작업 표현 (비저장 작업 예측 + 대수 불완전성 탐지 + LOO 잡음 분리) |
| $\mathcal{L}^{\text{epist}}_t$ | **인식론적 원장(Epistemic Ledger)** | 각 개념별 Beta 신뢰 $(\alpha_c, \beta_c)$, Anytime-valid NSKE e-과정 $E_t(c)$, 행동 효과 제어변량 $\hat{g}$, provenance 로그 |

### 2.2 감각과 행동의 표현
- 관측 벡터 $o_t \in \mathbb{R}^{d_o}$, 결측 마스크 $m_t \in \{0, 1\}^{d_o}$, 행동 $a_t \in \mathcal{U}$ (이산 원-핫 또는 연속 벡터). 언어 토큰·정답 차원 이름 미주입(P03–P05).
- 센서 좌표 변환이 감지되고 공통 액추에이터 앵커의 특잇값 랭크 조건($\sigma_{\min} \ge \tau_{\text{rank}} \sigma_{\max}$, OMEGA v4.2)을 통과하면 직교 정렬 $\tilde{o}_t = o_t Q_{\text{sens}}$를 적용하고, 랭크 부족 시 항등 행렬 유지.

### 2.3 학습되는 잠재 상태
- **대수적 운영 상태**: 각 활성 개념 $c \in \mathcal{K}_t^{\text{active}}$가 자신의 최소 실현 차원 $r_c$에 따라 $s_{c,t} = (A_{c,0} + \sum_j g_{t,j} A_{c,j}) s_{c,t-1} + (B_{c,0} + \sum_j g_{t,j} B_{c,j}) v_{c,t}$로 전이한다.
- **작업 잠재 상태**: $\mathcal{R}_{\perp,t}$가 잔차 스트림에서 형성하는 일시 상태. 대수화(양자화) 전에는 `WORKING_RESIDUAL`로만 표기되며 장기 격자 $\mathcal{K}_t$에 직접 진입하지 않는다.

### 2.4 기능적 지식의 정의 및 2.5 개념 형성 기준
개념 $c$는 6-튜플 $c = (\text{id}, \text{rev}, \mathcal{O}_c, \mathcal{H}_c, \mathcal{D}_c, \mathcal{E}_c)$이며, 다음 **4대 전향 승격 관문**을 모두 통과할 때만 `Hold → ACTIVE`로 승격된다.
1. **엄격한 시간 순서 전향 MDL 이득**: $\Delta \mathcal{L}_{\text{fwd}}(c) - \text{DL}_{\text{store}}(\mathcal{O}_c) > 0$.
2. **좌표 불변 행동 신규성**: 기존 활성 개념들과 지지 영역 $\mathcal{D}_c$에서 $d_{\text{beh}}(\mathcal{O}_c, \mathcal{O}_{c'}; \mu_{\mathcal{D}_c}) > \epsilon_{\text{id}}$ (중복 시 새 노드 대신 가역 소프트 몫 연결 + 증거 통합).
3. **최소 실현 양자화 안정성**: 모든 고유값 $|\lambda(A_c)| < 1$ (비정상 적분기 발산 F12-08 방지; 단, 명시적 게이트-리셋 적분기 제외).
4. **지지 인증서 등록**: 경험 분포의 공분산·경계 반경 $\mathcal{D}_c = (\mu_{\mathcal{D}}, \Sigma_{\mathcal{D}}^{-1}, R_{\mathcal{D}})$ 기록.

### 2.6 지식 간 관계 형성
네 유형의 방향 간선이 형성 출처에 따라 기계적으로 부여된다:
- `E_op`: $v$의 입력 $v_t$ 또는 게이트 $g_t$가 $u$의 출력 $z_{u,t}$를 직접 호출.
- `E_alg`: `PrimeFactor` 또는 `TLX`로 $u, v$ 사이에 대수적 인수/파생 관계가 성립.
- `E_prior`: $u$가 `HSS-KSE` 사전 또는 스키마 제안에 기여하여 $v$가 형성됨(단 $v$는 자체 전향 데이터로 독립 검증됨).
- `E_res`: $u$와 $v$가 동일 목표 채널 $y_k$의 선형/잔차 판독에 공동 참여.

### 2.7 상위 지식 및 공통 원리의 형성 ($\mathcal{T}_t$)
1. **결합 행동 소인수분해 (`PrimeFactor`)**: 축적된 합성 개념들 $\{M_1, \dots, M_m\}$에서 지연·극 군집·Toeplitz 역합성곱을 통해 미관측 공유 원시 $g^*$와 공동인수 $q_i$를 추출하고, **전체 격자의 결합 MDL이 엄격히 줄어드는 경우**에만 양자화하여 승격한다.
2. **연속 스키마 다양체 (`SchemaManifold`)**: 상이한 개념 집합 $\{c_1, \dots, c_m\}$의 행동 임펄스 행렬에 부호 정렬 중심 SVD를 수행하여, 저랭크 다양체 $\mathcal{S} = (\mu_{\mathcal{S}}, U_r)$가 독립 기술 길이를 압축할 때 $\mathcal{T}_{\text{man}}$에 등록한다.
3. **보존 법칙·대칭성 (`TLX` / $\mathcal{T}_{\text{inv}}$)**: 학습된 행동 연산자 $\{T_a\}$의 대칭 부분공간 영공간 $\text{sym}(T_a^\top W T_a - W) = 0$ 및 교환자 $[T_a, T_b] = 0$을 풀고, **별도 보류 전이에서 전체 변동비 및 행동별 불변성 검정**을 모두 통과할 때만 $\mathcal{T}_{\text{inv}}$에 인증한다.
4. **타입 기반 생성 문법 ($\mathcal{T}_{\text{gram}}$)**: 인증된 DAG 파생 트리의 추상 타입 규칙(`Delay → Gate → SelectiveState`, `Factor ∘ Factor` 등)을 생성 신용(GKC)으로 가중하여 차기 제안 분포를 형성한다.

### 2.8 기존 지식에 의한 후속 학습 능력 자체의 변화 (§8)
NOUS-QOL은 고정 메타러닝 파라미터 적응을 넘어 **4가지 구조적 경로**로 학습 방법 자체를 바꾼다.
1. **추정 기하 및 리만 전조건화 변형**: `HSS-KSE`가 개별 원자 $h_k$와 상위 스키마 다양체 $U_{\mathcal{S}}$를 사전 공분산 $\Sigma(\mathcal{K}, \mathcal{T})$로 투입하며, 반복/경사 경로(승인 시)에서는 $M(\mathcal{K}) = (\Sigma(\mathcal{K}, \mathcal{T})^{-1} + H_{\text{data}})^{-1}$이 **선택적 가소성 계량**으로 작용한다(검증 지식 방향 보호 + 미설명 직교 방향 가속).
2. **법칙 → 학습 목적 컴파일 (Endogenous Objective Synthesis)**: 인증된 보존 법칙 $W \in \mathcal{T}_{\text{inv}}$가 후속 생애의 예측·추정에 제약 사영 $\Pi_W(\hat{x}_{t+1}; x_t)$ 또는 정규화 손실 $\lambda_W (x_{t+1}^\top W x_{t+1} - x_t^\top W x_t)^2$로 컴파일된다. 즉 **Core가 스스로 발견한 과학 법칙이 새로운 학습 목적을 만든다**(E4c: 25단계 전개 오차 `0.411×`, 법칙 깨짐 시 `100%` 자동 해제).
3. **제안·탐색 알고리즘의 구조 변화**: `PrimeFactor`와 $\mathcal{T}_{\text{gram}}$이 탐색 공간의 원시 기저와 조합 우선순위를 재구성하여 미경험 합성 탐색 비용을 절감한다.
4. **NSKE 제어변량을 통한 검증력 가속**: 검증된 행동 효과 개념 $\hat{g}(h,a)$가 후속 개념의 상대 위험 검증식 $d'_t$의 영편향 제어변량으로 작동하여, **지식이 많을수록 새 가설 검증에 필요한 표본 수 $n_{\text{needed}}$ 자체가 감소**한다.

### 2.9–2.10 신뢰도·적용성·반증과 선택적 수정
(상세 알고리즘은 `05_KNOWLEDGE_ORGANISATION_AND_FALSIFICATION_KO.md`에 전담 기술.) 요약: Beta-Bernoulli 전향 실적 신뢰 $\rho_c$ + 지지 영역 인증서 $\mathcal{D}_c$ + Anytime-valid NSKE e-과정 $E_t(c)$ + 3분류(`Noise/Scope-Split/Core`) + 4종 간선 활성 영향 원뿔 전파 + 역방향 귀인 및 비식별 보류.

### 2.11 내부 표현 및 학습 구조의 성장
- FWL 직교 잔차 $\mathcal{R}_\perp$가 현재 대수 $\mathcal{A}_{\mathcal{K}}$보다 전향 MDL로 유의하게 앞설 때만 구조 성장이 발동한다(선형 세계에서는 오성장 `0%`, E4b 확인).
- 성장 순서: ① `HSS-KSE` 기존 원자/스키마 재사용 → ② 닫힌 대수 합성/게이팅 → ③ Ho-Kalman 차원 증가 → ④ 쌍선형 Kronecker 확장 → ⑤ 미닫힘 시 `WORKING_RESIDUAL` 유지.

### 2.12 능동 탐구와 사고실험 (§9)
- **내부 사고실험(Thought Experiment)**: 활성 격자 $(\mathcal{A}_{\mathcal{K}}, \mathcal{R}_\perp)$ 내부에서 행동 시퀀스 $\mathbf{a}_{1:H}$를 가상 전개하여 경쟁 가설 간 예측 분기와 대수 밖 잔차 감소를 평가한다. 모든 사고실험 산출물은 `INTERNAL_SIMULATION`으로 격리되며 절대 경험적 증거로 승격되지 않는다(P18).
- **실제 실험 선택**: 정리 6의 이중 불확실성 목적 $\pi_{\text{dual}}$(후보 내 불확실성 + NSKE LOO 잡음 제거 대수 밖 잔차 + 커버리지 바닥 $\eta$)로 행동을 선택하고, 불확실성과 잔차가 모두 정지 문턱 아래이거나 NSKE 비식별 판정이 나면 탐구를 중단한다.

### 2.13 기억 및 계산 복잡도 분석
- **온라인 추론 (스텝당)**: 운영 상태 $O(\sum_{c \in \text{act}} r_c^2)$ (원시 이력 저장 불필요, 스칼라/소형 벡터만 유지).
- **`HSS-KSE` 추정 (생애/블록당)**: 일반 고유분해 $O(L^3)$ 1회 + 후보 사전 선별 $O(K L)$ + 상위 후보 정밀 평가 $O(K_{\text{top}} \cdot r^3)$.
- **결합 소인수분해 (생애 말 통합)**: $O(M \cdot L^2 + |C_{\text{cand}}| \cdot M \cdot L^2)$ — 생애당 수 밀리초(E2b 6생애 × 16시드 전체 7.09초).
- **반증 전파**: 전체 격자 $O(|V| + |E|)$가 아니라 활성 영향 원뿔 $O(|\mathcal{I}(c)|)$로 유계.
- **LOO 잔차 탐구**: 국면별 표본 수 $n_a$에 대해 $O(n_a^3)$ (대규모 $n_a > 500$에서는 Nyström 랭크-$m$ 근사로 $O(n_a m^2)$ 절감).

### 2.14 전체 학습 순환 (구현 가능 의사코드)

```python
# NOUS-QOL Unified Online + Cross-Life Loop (Closed-Form Core, Gradient Optional)
def nous_qol_step_and_life(M: CoreState, env, life_budget: int):
    # --- Phase A: Online Perception, Prediction, Active Inquiry & E-Process Monitoring ---
    for t in range(life_budget):
        o_t, mask_t = env.observe()
        o_aligned = align_sensor_if_rank_certified(o_t, M.C.Q_sens)

        # 1. Dual-Layer Prediction: Algebraic Lattice + Orthogonal Residual Quotient
        y_alg, act_ids, s_next = M.K.rollout_active(M.S_live, o_aligned, M.C)
        y_alg_proj = apply_certified_invariants(y_alg, M.T.invariants)
        y_res = M.R_perp.predict_orthogonal(o_aligned, y_alg_proj)
        y_hat = y_alg_proj + y_res

        # 2. Internal Thought Experiment & Dual-Uncertainty Active Inquiry
        a_t, stop_flag = M.inquirer.select_action(
            algebraic_model=M.K, residual_model=M.R_perp,
            invariants=M.T.invariants, coverage_floor=0.15
        )
        y_obs = env.step(a_t)  # Empirical reality only (strictly separated from simulation)
        M.S_live = update_live_state(s_next, a_t, y_obs)

        # 3. Anytime-Valid NSKE Falsification Monitoring & Three-Way Lakatosian Triage
        for c_id in act_ids:
            d_prime = nske_control_variate_excess(y_obs, y_alg[c_id], y_ref, g_hat_cv)
            if M.epist.e_monitor[c_id].update(d_prime):
                event = M.G.triage_and_propagate(
                    node_id=c_id, ctx=o_aligned, excess_err=d_prime,
                    in_support_probe_valid=check_original_support(M, c_id)
                )
                if event["action"] == "CORE_FALSIFICATION":
                    recalibrate_siblings(M, event["recalibrated_res"])
                    if is_composite(c_id):
                        blame = M.G.reverse_abductive_blame(c_id, counterfactual_losses(M, c_id))
                        if blame["verdict"] == "ABSTAIN_UNIDENTIFIABLE":
                            M.inquirer.queue_discriminating_probe(c_id)
        check_and_release_violated_invariants(M.T.invariants, o_aligned, y_obs)
        if stop_flag:
            break

    # --- Phase B: Strict Prequential Knowledge Formation & HSS-KSE Estimation ---
    stats = build_time_ordered_sufficient_stats(M.episode_buffer)
    proposals = build_closed_algebra_proposals(M.K, M.T.grammar)
    fit = fit_hss_kse(stats, atoms=proposals, schemas=M.T.manifolds, fwer_alpha=0.05)

    # Check if Orthogonal Residual signals Out-of-Algebra Nonlinearity (e.g. Bilinear/Kronecker)
    bilin_res = bilinear_residual_expand(stats, M.episode_buffer)
    candidate_op = quantize_minimal_realization_mdl(fit, bilin_res)

    # Four-Gate Atomic Hold -> Active Promotion with Behavioral Quotient Dedup
    if passes_prequential_mdl_and_stability(candidate_op):
        matched = find_behavioral_quotient_match(M.K, candidate_op, eps_id=0.03)
        if matched is None:
            promote_atomic_to_lattice(M.K, M.G, candidate_op, provenance=fit["parents"])
        else:
            attach_soft_quotient_witness(M.K, matched, candidate_op)

    # --- Phase C: Cross-Life Consolidation (Factorization, Schemas, Laws, Trust) ---
    update_beta_trust_from_oos_prequential_bf(M.K, M.T, fit)
    new_primes = joint_prime_factorize_and_quantize(M.K.composites, M.K.atoms)
    for p_atom in new_primes:
        register_factor_with_alg_edges(M.K, M.G, p_atom)
    M.T.manifolds = induce_schema_manifolds(M.K.active_atoms)
    M.T.invariants = discover_and_certify_tlx_invariants(M.K.action_ops, M.heldout_val)
    M.T.grammar.update_from_verified_dag_gkc(M.G, M.epist)
    return M
```
