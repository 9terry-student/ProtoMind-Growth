# R1-04 — Unified Architecture: NOUS-QJEPA (Structured-Energy Fiber-Bundle Quotient-JEPA)

본 문서는 Revision 1이 독립적으로 도출하고 채택한 최종 통합 아키텍처(후보 C) **`NOUS-QJEPA`**를 완전히 정식화한다. `NOUS-QJEPA`는 JEPA와 QOL의 모듈을 나란히 이어 붙인 하이브리드가 아니라, **"구조화된 잠재 섬유 다발 위의 단일 변분 에너지 최소화"**라는 하나의 계산 원리 아래 **표현 학습, 개념 결정화, 지식 전이, 상위 스키마, 보존 법칙, 자율 반증 및 능동 탐구**를 양방향으로 통합한다.

---

## 1. 아키텍처의 핵심 직관: 잠재 섬유 다발 (Factored Latent Fiber Bundle)

Rev 0 `NOUS-QOL`은 원시 감각 위에서 평면 FWL 직교 차감($y = y_{\mathcal{K}} + r_\perp$)을 수행했고, 표준 JEPA는 단일 비구조 잠재 벡터 $z_t \in \mathbb{R}^d$ 안에서 모든 것을 암묵적으로 섞어버렸다. `NOUS-QJEPA`는 잠재 상태를 **두 직교 기능 섬유(Fiber)의 다발**로 구조화한다.

$$z_t \;=\; \bigl(z_t^{\mathcal{K}},\; z_t^{\text{free}}\bigr) \;=\; E_\theta(o_{\le t}, a_{<t}) \;\in\; \mathbb{R}^{d_{\mathcal{K}} + d_{\text{free}}}$$

- **인증 지식 섬유 ($z_t^{\mathcal{K}}$)**: 지금까지 Core가 스스로 발견·결정화·인증한 개념 연산자 $\mathcal{K}$와 보존 불변량 $\mathcal{T}_{\text{inv}}$에 의해 구조화된 잠재 좌표. 좌표계의 정체성은 원시 신경 가중치가 아니라 **앵커 유계 행동 몫공간 공(`AnchorQuotientCluster`, 정리 1R)**으로 보존되므로 인코더가 표류해도 깨지지 않는다.
- **자유 잔차 섬유 ($z_t^{\text{free}}$)**: 아직 개념화·지식화되지 않은 세계의 미지 동역학을 수용하는 적응형 탐색 잠재 공간. **조건부 혁신 VISReg**에 의해 $z_t^{\mathcal{K}}$가 이미 설명하는 정보를 중복 저장하지 않고 순수하게 새로운 인과 동역학만 $O(d_{\text{free}})$ 직교 회전 수준까지 식별 가능하게 추출한다.

---

## 2. 단일 통합 에너지 원리 ($\mathcal{J}_{\text{QJEPA}}$)

`NOUS-QJEPA`의 모든 학습(표현 학습, 개념 결정화, 지식-스키마 전이, 법칙 반영, 반증 후 재적응)은 다음 **단일 에너지 + 최소 기술길이(MDL) 범함수**의 계층적 최소화로부터 도출된다.

$$\mathcal{J}_{\text{QJEPA}}(\theta, \phi, \mathcal{K}, \mathcal{T}) \;=\; \underbrace{\mathcal{E}_{\text{pred}}\!\left(z_{t+1},\, \mathcal{P}_{\mathcal{K},\phi}(z_t, a_t)\right)}_{\text{(1) 행동-인과 + 지식 게이팅 예측}} \;+\; \lambda_{\text{mask}} \underbrace{\mathcal{E}_{\text{C-mask}}\!\left(z_{t+1}^{(i)},\, \mathcal{P}_{\mathcal{K},\phi}(z_{\le t}^{(-i)}, a_{\le t})\right)}_{\text{(2) C-JEPA 결합 인과 마스킹}} \;+\; \lambda_{\text{iso}} \underbrace{\mathcal{R}_{\text{innov-VISReg}}\!\left(z^{\text{free}} \mid z^{\mathcal{K}}\right)}_{\text{(3) 조건부 혁신 등방 정규화}} \;+\; \lambda_{\text{law}} \underbrace{\mathcal{E}_{\text{inv}}\!\left(z_t, z_{t+1};\, \mathcal{T}_{\text{inv}}\right)}_{\text{(4) 내생 보존 법칙 에너지}} \;+\; \underbrace{\text{DL}_{\text{HSS}}(\mathcal{K}, \mathcal{T})}_{\text{(5) 주변화 HSS-KSE 구조 부호길이}}$$

각 항의 정확한 역할과 상호작용은 다음과 같다.
1. **게이팅 결합 예측기 $\mathcal{P}_{\mathcal{K},\phi}$**:
   $$\hat{z}_{t+1} \;=\; F_{\mathcal{K}}(z_t^{\mathcal{K}}, a_t) \;+\; G_{\mathcal{K}}(z_t^{\mathcal{K}}, a_t) \odot P_\phi(z_t^{\text{free}}, a_t)$$
   - **평면 FWL 극복**: $G_{\mathcal{K}}(z_t^{\mathcal{K}}, a_t)$가 알려진 개념으로 미지 자유 동역학 $P_\phi(z_t^{\text{free}}, a_t)$를 비선형 게이팅·변조할 수 있으므로, 가법적 직교 분해가 놓치는 곱셈/레짐 상호작용을 단일 식으로 표현한다.
   - **행동 개입성 내장**: 예측 오차는 항상 행동 $a_t$에 조건화되어 비기울기 프로토타입에서는 $\Delta\Sigma_{\text{act}}$로, 신경 경로에서는 행동-조건 예측 손실로 실현된다.
2. **C-JEPA 결합 인과 마스킹 ($\mathcal{E}_{\text{C-mask}}$)**:
   잠재 슬롯 $i$를 마스킹하고 나머지 슬롯 $z_{\le t}^{(-i)}$와 행동 $a_{\le t}$로 $z_{t+1}^{(i)}$를 예측하게 함으로써, **행동이 직접 조작하지 않지만 행동 제어 변수의 동역학에 인과적으로 결합하는 수동 자율 원인($s_2$)**을 포착하고, 상호작용이 없는 느린 방해자($\rho = 0.985$)를 자연 배제한다.
3. **조건부 혁신 VISReg ($\mathcal{R}_{\text{innov-VISReg}}$)**:
   자유 섬유의 조건부 1-스텝 혁신 잔차 $e_{t+1}^{\text{free}} = z_{t+1}^{\text{free}} - \mathbb{E}[z_{t+1}^{\text{free}} \mid z_t^{\text{free}}, z_t^{\mathcal{K}}]$에 분산 힌지 + 1차원 랜덤 사영 등방 가우시안 정규화(Epps–Pulley / Sliced-Wasserstein)를 적용한다. **EMA/stop-grad를 제거**하고, 붕괴 근방 기울기 소실을 방지하며, 좌표 모호성을 $O(d_{\text{free}})$로 축소한다.
4. **내생 보존 법칙 에너지 ($\mathcal{E}_{\text{inv}}$)**:
   Core가 행동-불변 일반화 고유값 문제로 발견하고 표본 외(out-of-sample) 인증한 보존 법칙 $l \in \mathcal{T}_{\text{inv}}$만 에너지 페널티 $w_l(t)\|\Psi_l(z_{t+1}) - \Psi_l(z_t)\|_2^2$로 활성화한다. e-과정 반증이 발화하면 즉시 $w_l(t) \to 0$으로 자동 해제한다.
5. **주변화 HSS-KSE 구조 부호길이 ($\text{DL}_{\text{HSS}}$)**:
   잠재 섬유 위의 후보 연산자 및 연속 스키마 다양체에 대해 `tau0` 정확 주변화 베이즈 증거와 사전 총량 정규화($\pi(H_{\text{gen}}) = 1-\alpha_0$)를 적용해, 우연한 잡음의 개념화를 차단하고 검증된 지식만 $\mathcal{K}$로 승격시킨다.

---

## 3. 전체 아키텍처 데이터 흐름도

```mermaid
flowchart TD
    O["Raw Unlabeled Sensory Stream o_t & Action a_t"] --> E["Causal Encoder E_theta (Spectral in Rev1 / Neural SSM-GRU in Sec18)"]
    E --> ZK["Certified Knowledge Fiber z_t^K"]
    E --> ZF["Free Residual Fiber z_t^free"]

    ZK --> P["Factored Gated Predictor P_{K,phi} = F_K + G_K * P_phi"]
    ZF --> P
    O --> P

    P --> CM["C-JEPA Coupled-Influence Masking & Prediction Energy"]
    ZF --> VIS["Conditional Innovation VISReg (z^free | z^K)"]
    ZK --> VIS
    P --> LAW["Endogenous Conservation Law Energy E_inv (T_inv)"]

    ZF --> CRYST["Periodic Crystallization: Pullback Quotient Anchor Balls + Marginal HSS-KSE-R1 + Schema Manifold"]
    CRYST -->|"HOLD -> Independent Prequential Validation -> PROMOTE"| DAG["Autonomous 4-Edge Lakatosian DAG (E_op, E_alg, E_prior, E_res)"]
    DAG -->|"1. Cond. Innovation Shrinking\n2. Gated Predictor F_K, G_K\n3. Law Energy T_inv\n4. Riemannian Preconditioning M(K,T)"| E
    DAG -->|"Valid Catoni / Affine E-Process Trigger"| FALS["Surgical 4-Edge Propagation: Detach E_alg + Sibling Recalibration + Selective Unfreeze of Coupled z^free"]
    FALS --> ZF

    P --> INQ["Active Inquiry: Windowed Structural Discrepancy + Learning Progress + Latent Thought Experiment"]
    INQ -->|"Next Experimental Action a_t"| O
```

---

## 4. 지식이 표현·후속 학습 구조를 바꾸는 5대 양방향 메커니즘 (FKC 재귀 핵심)

"표현 $\to$ 지식"만 있으면 후보 A(단방향)에 불과하다. `NOUS-QJEPA`는 지식이 쌓일수록 이후의 표현 학습과 발견 능력이 구조적으로 진화하도록 **5가지 구체적 역방향(지식 $\to$ 표현/학습) 메커니즘**을 단일 아키텍처에 내장한다.

| # | 메커니즘 | 작동 원리 | FKC 재귀 효과 |
|---|---|---|---|
| **M1** | **조건부 혁신 차원 축소** (`z^free \| z^K`) | 인증된 $z^{\mathcal{K}}$를 조건화해 자유 섬유의 혁신 잔차만 탐색 | 이미 이해한 자유도를 반복 재학습하지 않으므로 새 미지 원인($s_2$) 탐지 유효 표본 효율 증가 (`R1-V1`: 1D 자유 섬유 $s_2$ 포착 $2.12\times$ 증가) |
| **M2** | **지식-게이팅 예측기 구조화** ($F_{\mathcal{K}} + G_{\mathcal{K}} \odot P_\phi$) | 발견된 개념을 후속 예측기의 고정·준고정 연산 블록과 곱셈 게이트로 승격 | 복잡한 비선형/계층 동역학을 처음부터 다시 근사하지 않고 기존 개념 위의 저차원 변조로 압축 |
| **M3** | **내생 보존 법칙의 JEPA 에너지 편입** ($\mathcal{E}_{\text{inv}}$) | 발견·인증된 불변량을 인코더/예측기 목적함수의 보조 에너지 항으로 컴파일 | 잠재 궤적이 물리적 보존 다양체 위에 머물도록 강제하여 장기 롤아웃 안정성 및 소표본 일반화 가속 |
| **M4** | **연속 스키마 다양체 + 주변화 `HSS-KSE` 사전** | 여러 개념에 걸친 공통 생성 원리(연속 다양체·좌표 불변 스펙트럼 법칙)를 후속 생애의 보정된 사전으로 주입 | 이종 감각 행렬 세계에서도 영오염 보증(`FA 0%`)을 지키며 새로운 개념 발견 속도 가속 (`R1-V2`, `R1-V3`) |
| **M5** | **리만 선택적 가소성 & 반증 연동 선택 해동** ($M_t(\mathcal{K}, \mathcal{T})$) | 인증된 섬유 가중치는 신뢰도에 비례해 부드럽게 보호하되, 4종 간선 반증이 발화하면 **영향 원뿔에 결합된 $z^{\text{free}}$ 섬유만 선택적 해동** + 형제 재보정 | 치명적 망각 없이 국소 법칙 붕괴에 신속 적응 (`R1-V5`: 형제 재보정 `0.764`, $A$ 수정 `4.07e-5`) |

---

## 5. `NOUS-QJEPA` 전체 생애 주기 의사코드

```python
# NOUS-QJEPA Unified Lifecycle (Non-Gradient Closed-Form in Rev 1 / Neural E_theta in Sec 18)
def run_nous_qjepa_life(env_interface, long_term_dag, schema_bank, law_bank):
    # 1. Initialize Factored Latent Fiber Bundle z = (z^K, z^free)
    encoder = init_encoder(known_concepts=long_term_dag.live_concepts(), d_free=d_free_init)
    predictor = init_gated_predictor(F_K=long_term_dag.live_operators(), G_K=init_gates(), P_phi=init_free_pred())
    inquirer = QJEPAAdaptiveInquirer(window=W)

    for step in range(T_life):
        # 2. Active Inquiry & Counterfactual Latent Thought Experiment
        a_t = inquirer.select_action(encoder, predictor, long_term_dag)
        o_next = env_interface.step(a_t)     # Raw unlabeled observation ONLY (Category C)
        replay.append((o_t, a_t, o_next))

        # 3. Online Anytime-Valid Falsification (Bounded Affine Betting & Catoni E-Processes)
        for c in long_term_dag.active_concepts():
            d_excess = compute_unclipped_excess_risk(c, o_t, a_t, o_next)
            if c.e_process.update(d_excess, margin=c.margin):
                # Surgical 4-Edge Propagation (E_op, E_alg, E_prior, E_res)
                plan = long_term_dag.triage_and_propagate(c.id, probe_window=replay.recent())
                if plan.action == "SCOPE_SPLIT":
                    branch = create_hold_branch(c, replay.recent())      # Starts in HOLD!
                    if validate_independent_prequential(branch, next_window):
                        long_term_dag.promote(branch)
                    else:
                        long_term_dag.rollback(branch)
                elif plan.action == "CORE_FALSIFY":
                    long_term_dag.detach_broken_E_alg_edges(plan.broken_edges)
                    long_term_dag.recalibrate_E_res_siblings(plan.affected_siblings, replay.recent())
                    encoder.selectively_unfreeze_free_fiber(coupled_to=plan.impact_cone)

        # 4. Update Representation & Gated Predictor via Unified Energy J_QJEPA
        #    Rev 1: Closed-form Action-Causal + C-JEPA Spectral Update (0 gradient steps)
        #    Sec 18 (Approval Required): Riemannian-Preconditioned Gradient Step M(K, T) * grad(J_QJEPA)
        update_representation_and_predictor(
            encoder, predictor, replay.batch(),
            laws=law_bank.certified_laws(),
            preconditioner=compute_riemannian_metric(long_term_dag)
        )

        # 5. Periodic Crystallization: Free Fiber -> Concept / Schema / Conservation Law
        if step % K_crystallize == 0:
            cand_ops = extract_candidate_operators_from_free_fiber(encoder, predictor, replay)
            for op in cand_ops:
                # Pullback Unit-Sphere Chordal + Hilbert Seminorm Anchor Ball Check (Zero Chain Drift)
                match = long_term_dag.find_anchor_ball(op, probe_inputs=replay.probes())
                if match is None:
                    # Marginalized HSS-KSE-R1 (tau0 marginalized, strict prior mass normalization)
                    ev = fit_marginal_hss_kse(op_design, op_target, schema_bank.candidate_subspaces(), alpha_0=0.05)
                    if ev.passes_hold_validation(replay.holdout()):
                        new_c = long_term_dag.register_autonomous_concept(op, ev, edges=infer_4edges_from_data(op, replay))
                        encoder.promote_to_knowledge_fiber(new_c)

            # Discover & Certify Action-Invariant Conservation Laws + Coordinate-Invariant Spectral Schemas
            law_bank.discover_and_certify(encoder, replay)
            schema_bank.update_continuous_manifolds_and_spectral_invariants(long_term_dag)
```

---

## 6. 단일 원리 통합 여부 자가 검증

"모든 모듈을 나열하는 것은 통합이 아니다"라는 헌장 기준에 비추어 `NOUS-QJEPA`를 점검한다.
- **표현과 지식의 분리 vs 통합**: `z^K`와 `z^free`는 두 별도 파이프라인이 아니라 **단일 잠재 벡터의 직교 섬유 분해**이며, 동일한 예측 에너지 $\mathcal{E}_{\text{pred}} + \lambda_{\text{mask}}\mathcal{E}_{\text{C-mask}} + \lambda_{\text{iso}}\mathcal{R}_{\text{innov-VISReg}} + \lambda_{\text{law}}\mathcal{E}_{\text{inv}}$ 아래 함께 최적화된다.
- **반증과 표현 학습의 연결**: 반증이 단순 지식 그래프 상태 변경에 머무르지 않고, `E_res` 형제 재보정과 `z^free` 결합 섬유의 선택적 해동으로 **표현 학습 공간 자체를 즉각 재구성**한다.
- **비기울기(Rev 1) $\leftrightarrow$ 신경 기울기(§18)의 연속성**: Rev 1의 스펙트럼 `spectral_jepa.py`는 바로 $\mathcal{J}_{\text{QJEPA}}$의 **선형-이차 2차 근사 닫힌 해**이며, §18의 신경 `NOUS-QJEPA`는 동일한 목적함수 $\mathcal{J}_{\text{QJEPA}}$를 비선형 순환 인코더 $E_\theta$ 위로 올린 자연 확장이다.
