# R2-04 — Learnable Concept Cells, Autonomous Structural Growth, and Unified NOUS-HFC Mathematics

본 문서는 지시서 §7, §9, §10을 통합하여 **학습 가능 개념세포(Learnable Concept Cell)**를 지능의 기본 계산 단위로 재정의하고, 기존 학습 단위들의 결합으로부터 **새로운 학습기 자체가 자율 형성·성장·병합·퇴출되는 통합 아키텍처 `NOUS-HFC`**의 전체 수식, 상각-MDL 정리(정리 R2-5), 시스템 다이어그램 및 실행 의사코드를 완성한다.

---

## 1. 전체 Core의 내부 상태와 학습 가능 개념세포의 정의

### 정의 4.1 (Core의 전체 내부 상태 $\mathcal{S}_t^{\text{Core}}$)
시점 $t$에서 `NOUS-HFC` Core의 전체 상태는 다음 5-튜플이다.
$$\mathcal{S}_t^{\text{Core}} \;=\; \Bigl(\mathbb{K}_{\text{exact}},\;\; E_{\text{shared}}^{(t)},\;\; \mathcal{C}_t = \{C_1, \dots, C_{M_t}\},\;\; \mathcal{G}_t = (\mathcal{C}_t, \mathcal{E}_t^{\text{6-type}}),\;\; \mathcal{B}_t^{\text{mem}}\Bigr)$$
- $\mathbb{K}_{\text{exact}}$: 불변 정확 수학·증거 커널 (다중선형 대수, 당김 거리, 주변화 `HSS-KSE-R1`, Affine/Catoni e-과정, Vovk–Wang 병합, 반사실 부호).
- $E_{\text{shared}}^{(t)}$: Tier-1 공유 행동-인과 + C-JEPA 감각 줄기.
- $\mathcal{C}_t$: 동적으로 성장·축소하는 이질적 **학습 가능 개념세포** 집단 (`LIVE`, `HOLD`, `HISTORICAL`, `SUSPECT`, `PRUNED`).
- $\mathcal{G}_t$: 경험과 학습에서 자율 형성되는 **6종 인과 간선 의존 그래프** (`E_op`, `E_repr`, `E_prior`, `E_state`, `E_deriv`, `E_comp`).
- $\mathcal{B}_t^{\text{mem}}$: 경험 계보 해시(`exp_id`)가 부착된 순환 탐침·검증 버퍼 및 스키마·보존 법칙 저장소.

### 정의 4.2 (학습 가능 개념세포 — Learnable Concept Cell $C_k$)
초기 ProtoMind의 정적 개념세포를 확장해, 모든 개념세포 $C_k \in \mathcal{C}_t$를 **고유 상태·국소 잠재공간·학습 규칙·자가 라우팅 지지·반증 검정기를 보유한 자율 소형 학습기**로 정의한다.
$$C_k \;=\; \Bigl(\text{id}_k,\; \text{rev}_k,\; \text{kind}_k,\; \mathcal{Z}_k \cong \mathbb{R}^{d_k},\; E_k,\; \mathcal{P}_k,\; s_k,\; \mathcal{D}_k,\; \mathcal{L}_k,\; \mathcal{M}_k^{\text{plast}},\; \mathcal{E}_k^{\text{val}},\; \text{credit}_k^{\text{cf}},\; \text{cost}_k,\; \text{status}_k\Bigr)$$
- **이질적 목적함수 협력 원리 (지시서 §10)**: 모든 세포에 동일한 손실함수를 강제하지 않는다!
  - `repr_linear` / 신경 로컬 JEPA 세포: 국소 예측 에너지 + 조건부 혁신 VISReg 최소화.
  - `state_dyn` 세포: 지속 상태 감쇠극 $\rho$ 및 상태 전이 순차 예측 오차 최소화.
  - `bilinear_rel` 세포: 회전 불변 2차 교차 모멘트 고유쌍 또는 부모 세포 출력 곱 $(u_a \cdot u_b)$ 잔차 설명.
  - `event_latch` 세포: 혁신 점프 크기 $(r_t - \hat{\rho} r_{t-1})^2$와 정렬된 트리거 방향 $v_g$, 임계 $\tau$, 감쇠 $\gamma$의 이산-연속 상태 래치 학습.
  - `composite_specialist` 세포: 두 부모 세포 출력으로부터 컴파일된 고차 복합 전문 학습기($U_{ab}$).
- **협력의 단일 최상위 법칙**: 서로 다른 국소 목적 $\mathcal{L}_k$를 가진 세포들이 하나의 지능으로 충돌 없이 협력할 수 있는 이유는, 모든 세포의 **외부 입출력 계약(FKP)**과 **생사·승격·결합 결정(상각-MDL 전향 부호 + 3단계 방벽 + Vovk–Wang e-과정)**이 **단일 공통 증거 척도(전향 nats & 상시 유효 e-값)** 위에서 통일되기 때문이다!

---

## 2. 자율 학습 구조 성장의 5대 연산과 상각-MDL 정리 (정리 R2-5)

"외부 연구자가 새 모델을 추가하는 것"은 자율 성장이 아니다. `NOUS-HFC`는 경험 중 **5가지 구조 연산**을 Core 스스로 제안·검증·실행한다.

1. **`SPAWN` (잔차 구동 세포 탄생)**: `LIVE` 세포 집합의 예측 잔차에서 JEPA 구조적 잔차 탐지기가 비잡음 학습 가능 구조($\text{gain}_{\text{bilin}}$ 또는 $\text{gain}_{\text{state}} > \tau_{\text{spawn}}$)를 포착하면, `HOLD` 후보 세포들(`state_dyn`, 회전/축 `bilinear_rel`, 혁신-점프/축 `event_latch`)을 자율 생성한다.
2. **`COMPOSE & PROMOTE` (반복·비가법 경로의 신규 전문 학습기 승격)**: 복수 세포 $(C_a, C_b)$의 좌표 불변 출력 $(u_a, u_b)$ 위에서 비가법적 상호작용(곱셈, 사건-게이트 래치, 또는 결합)이 단순 가법 결합을 크게 능가하면, Core는 이를 **고유 상태와 경량 고속 적응 매개변수($O(4\sim 9)$개)를 가진 새로운 1급 전문 학습기 $U_{ab}$로 컴파일·승격**한다(`R2-V4`: `100%` 승격, 신규 생애 `FF = 0.088`, `+167.4 nats`).
3. **`SPLIT` (지지 이탈 분화)**: 세포 $C_k$가 기존 지지 $\mathcal{D}_k$ 내부에서는 유효하나 새 영역 $\mathcal{D}'$에서만 e-과정 반증이 발화하면, 원본을 보존하고 $\mathcal{D}'$ 전용 자식 세포를 `HOLD`로 분화한다.
4. **`MERGE` (앵커 몫공간 중복 병합)**: 동일 유형 두 `LIVE` 세포가 공유 탐침에서 단위구 당김 현 거리 $\bar{\rho}_{\mathcal{D}}(C_i, C_j) \le \epsilon_{\text{id}}/2$ 이내이면 하나로 병합하여 중복 FLOPs와 메모리를 즉각 회수한다.
5. **`PRUNE` & `REACTIVATE` (반사실 신용 퇴출 및 이력 재활성)**:
   - 매 통합 시점에서 각 `LIVE` 세포의 **반사실 전향 신용** $\Delta\ell_{\text{cf}}(C_k) = L_{\text{fwd}}(\mathcal{C}\setminus\{C_k\}) - L_{\text{fwd}}(\mathcal{C})$을 측정한다.
   - 누적 신용이 미미하면 영구 `PRUNED`(오염·불량 세포 소각!), 과거에는 확실히 기여했으나 현재 레짐에서만 쉬고 있으면 **`HISTORICAL`로 보관**(활성 FLOPs `0`!)한다.
   - 이후 과거 레짐이 되돌아오면 신규 생성 비용 없이 `HISTORICAL` 세포를 즉시 **`REACTIVATE`**한다(`R2-V6`: 복귀 레짐 재활성률 **`81.25%`**, 대비 R013-R `20%`!).

### 정리 R2-5 (상각-MDL 자율 성장 승인 법칙 및 계산·기억 유계성)
현재 활성 세포 집합 $\mathcal{C}$에서 후보 구조 변경 $\mathcal{C} \to \mathcal{C}'$ (활성 연산량 변화 $\Delta\text{FLOPs}$, 매개변수/기억 변화 $\Delta\text{Params}$)이 전향 검증 스트림 $D_{\text{val}}$에서 실행될 때, 다음 **상각 순효용(Amortized Net Utility)** 조건을 만족할 때만 `HOLD` $\to$ `LIVE`로 승격한다:
$$\Delta \mathcal{U}(\mathcal{C} \to \mathcal{C}') \;=\; \underbrace{\bigl(L_{\text{fwd}}(\mathcal{C}; D_{\text{val}}) - L_{\text{fwd}}(\mathcal{C}'; D_{\text{val}})\bigr)}_{\text{전향 예측 부호 절약 (nats)}} \;-\; \underbrace{\bigl(\kappa_{\text{comp}} [\Delta\text{FLOPs}]_+ + \kappa_{\text{mem}} [\Delta\text{Params}]_+\bigr)}_{\text{생성 + 활성 계산 + 기억 상각 비용}} \;>\; \tau_{\text{grow}} > 0$$

**직접 귀결**:
1. **(단순 세계 무성장 규율)**: 이미 $\mathcal{C}$가 참 동역학을 포괄하는 단순 균질 세계에서는 기대 전향 이득이 $O(1)$ 이하이므로 $\Delta\mathcal{U} \le 0$이 되어 불필요한 세포 증식이 차단된다(`R2-V2`: 활성 세포 `1.125`, FLOPs `157.5` vs Single `152.0`).
2. **(장기 활성 계산량 유계성)**: 생성 시 상각 비용을 부과하고 비활성 세포는 `HISTORICAL`(활성 FLOPs `0`) 또는 `PRUNED`로 전환하므로, 생애 수 $L \to \infty$에서도 활성 FLOPs는 전체 과거 레짐 수가 아니라 **현재 활성 레짐의 본질 복잡도 $O(K_{\text{active}})$로 유계**된다(`R2-V6`: 8생애 후 활성 FLOPs `44.6`, 미가지치기 `135.1`의 $1/3$, 동일 비교 Fixed-MoE `52.0`보다도 적음!). $\square$

---

## 3. `NOUS-HFC` 통합 아키텍처 다이어그램

```mermaid
flowchart TD
    RAW["Raw Unlabeled Sensory Stream o_t & Action a_t (Category C)"] --> T1["Tier-1 Shared Action-Causal + C-JEPA Backbone E_shared"]
    T1 -->|"z_shared (distractor-free trunk)"| POOL["Dynamic Population of Heterogeneous Learnable Concept Cells C_t"]

    subgraph CELLS ["Tier-2 Heterogeneous Local Concept Cells (Arbitrary d_k, Arbitrary Local Coordinates)"]
        C1["Repr Cell (Local JEPA Z_1)"]
        C2["State Cell (Persistent Memory Z_2)"]
        C3["Relational / Event-Latch Cell (Z_3)"]
        C4["Autonomously Promoted Composite Specialist U_ab"]
    end
    POOL --> CELLS

    CELLS <-->|"Coordinate-Free FKP: Behavior + Invariants + Support + CF-Credit\n(NO raw weights / NO raw latents!)"| FED["Three-Stage Anti-Contamination Barrier\n1. Support Overlap\n2. Marginal HSS-KSE-R1 (tau0=0)\n3. HOLD Counterfactual Forward Credit"]

    CELLS -->|"Unexplained Structural Residual"| GROW["Amortized-MDL Structural Growth Controller\nSPAWN | COMPOSE-PROMOTE | SPLIT | MERGE | PRUNE | REACTIVATE"]
    GROW -->|"HOLD -> Forward Validation -> LIVE / HISTORICAL"| CELLS

    CELLS -->|"Per-Cell E-Process + exp_id Provenance"| FALS["6-Edge Distributed Falsification DAG\n(E_op, E_repr, E_prior, E_state, E_deriv, E_comp)\n+ Vovk-Wang Arithmetic E-Merging"]
    FALS -->|"E_repr Re-anchoring / Localized Unfreeze / Sibling Recalibration / Wake Competitors"| CELLS
    T1 -.->|"E_repr Drift Notification"| FALS
```

---

## 4. 전체 생애 실행 및 계산·기억 비용 회계

- **단일 스텝 활성 추론 비용**: $C_{\text{step}}(\mathcal{C}_{\text{live}}) = C(E_{\text{shared}}) + \sum_{k \in \text{LIVE}} C_{\text{cell}}(C_k) + 2|\mathcal{C}_{\text{live}}|$ (`HISTORICAL` 세포는 평시 FLOPs `0`, 레짐 전이 탐색 시에만 일시 평가).
- **연합 통신 비용**: 패킷당 $8 \times (|\mathcal{P}_{\text{probe}}| + |\mathcal{I}^{\text{inv}}| + d_{\text{supp}} + 2)$ bytes (`R2-V1` 실측: `Func-Fed` `3,616 B` vs `Naive-FL` `23,040 B` — $6.4\times$ 절감).
- **능동 탐구와 행동 선택**: 기존 Rev 1의 이동창 구조 불일치 + 학습 진전도 + 잠재 사고실험을 다중 세포로 확장하여, **`HOLD` 신규 세포와 `LIVE` 세포 사이의 예측 불일치(Epistemic Disagreement)**가 최대인 행동을 우선 선택해 `HOLD` 승격·기각을 최소 경험으로 가속한다.
