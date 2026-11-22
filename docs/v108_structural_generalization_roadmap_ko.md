# ProtoMind Track B 후속 구조 일반화 연구 설계 로드맵
## Stage I — 환경 구조 가정 제거 · Stage II — 관계 표현 자율 성장 · Stage III — 교차 연구 인터페이스

- **문서 위치**: `docs/v108_structural_generalization_roadmap_ko.md`
- **작성 기준**: Track B v0.10.8 (`research/ag-blind-compositional-v108`) 및 2026-11-22 Argon 독립 과학 감사 반영
- **설계 원칙**: v0.10.8의 주 실험(행동 이전 문맥 유효성·유령 관계 충돌 검증)을 희석하지 않으면서, 현행 `BlindWorld` / `Learner`에 내재된 9대 환경 가정을 **한 번에 하나씩** 통제 제거하고 표현 성장·교차 연구 통합으로 넘어가는 단계적 반증 가능 설계를 명세한다.

---

## Stage I — 환경 구조 가정 제거 (Controlled Single-Factor Assumption Removal)

현행 Track B `Learner`(`track_b_v101/learner.py`, `fitting.py`, `planner.py`)의 높은 성능에는 다음 **9개 환경 구조 가정**이 직접 결합되어 있다. Stage I은 이 가정을 **처음부터 전부 동시에 제거하지 않고, 한 번에 정확히 하나씩만 변경하는 9개 통제 환경군(`E-A1`~`E-A9`)**을 구성하여, 어떤 가정을 깼을 때 어떤 능력(기본 동역학 적합·관계 발견·문맥 게이팅·다단계 조합 계획)이 실제로 붕괴하는지 정량 측정한다.

### 1.1 9대 단일 요인 제거 실험 매트릭스

| 코드 | 제거할 현행 가정 | 통제된 변형 환경 설계 | 예상 붕괴 지점 (현행 `S1` 기준선) | 동일 경험 예산 비교 대조군 |
|---|---|---|---|---|
| **`E-A1`** | **고정 불변 드라이버 축** ($\gamma_{\text{drv}}=1.0, Y_{\text{drv}}=X_{\text{drv}}$) | 드라이버 축도 감쇠·행동 의존적 전이($Y_{\text{drv}} = 0.85 X_{\text{drv}} + u_a$)를 갖도록 변경 | `_build_node_bank()`의 `inv_err < 1e-5` 탐지 실패 및 1D `node_lut` 외삽 붕괴 | ① 현행 `S1`, ② 다축 상태 전이 근사기(Ridge/MLP 기본 동역학), ③ 일반 MLP(`N2`) |
| **`E-A2`** | **대각 선형 감쇠** ($Y_d = \gamma_d X_d + g_d(X_{\text{drv}}, a)$) | 축 간 비대각 선형 결합($Y = A_{\text{base}} X + g(X, a)$, 비대각 항 $A_{ij} \ne 0$) 도입 | `self.gamma` 6-스칼라 벡터가 교차축 동역학을 흡수하지 못해 잔차 오염 → 오승인 폭증 | ① 현행 `S1`, ② 전행렬 $6\times 6$ 기본 동역학 + 슬롯 잔차, ③ 일반 MLP |
| **`E-A3`** | **1차원 힌지 관계** ($c \cdot \max(s_{\text{dir}} x_k - \text{th}, 0)$) | 비힌지 관계 도입: (a) 2D 교차곱($x_{k_1} x_{k_2}$), (b) 구간 대역폭($\mathbb{I}[a < x_k < b]$), (c) 포화 시그모이드 | `fit_hinge()`의 1D ReLU 제약(`th ∈ [-0.52, 0.52]`, `c ∈ [0.48, 2.50]`)으로 발견율 급락 | ① 현행 `S1`, ② 다형식 후보 선택기(Stage II 프로토타입), ③ 잔차 MLP |
| **`E-A4`** | **고정 5개 행동** ($|A| = 5$) | 행동 수 가변($|A| \in \{4, 8, 12\}$) 환경 | `route` 30-슬롯 고정(`5 + 5*prev + curr`), $5^H$ 전수 계획기 조합 폭발 | ① 현행 `S1` ($|A|=5$ 전용), ② 동적 $|A|$ 인덱싱 + Beam/CEM 계획기 |
| **`E-A5`** | **고정 6개 센서** ($W = 6$) | 센서 차원 확장($W \in \{10, 16, 24\}$, 교란 잡음 축 포함) | `Sparse(19, 6)` 고정 텐서 크기 불가, 다중 축 검정 오탐(FPR) 상승 | ① 현행 `S1`, ② 차원 불변 동적 블록 + FWER/e-process 보정 |
| **`E-A6`** | **1스텝 직전 행동쌍 의존성** (`prev_a, curr_a`) | (a) 단일 행동 의존(`curr_a`만), (b) 2스텝 지연(`a_{t-2}, a_t`), (c) 상태-행동 조건부(행동쌍 무관) | `slot = 5 + 5*prev + curr`가 단일 행동 관계를 4개 중복 슬롯으로 쪼개거나 지연 관계를 미탐지 | ① 현행 `S1`, ② 이력 길이 $L \in \{0, 1, 2\}$ 후보 통합 라우터 |
| **`E-A7`** | **고유 비충돌 관계 슬롯** (7개 관계가 서로 다른 7개 슬롯 점유) | 동일 행동쌍 `(prev_a, curr_a)`에 문맥 $C_1$에서는 관계 $R_1$, 문맥 $C_2$에서는 다른 축/부호의 관계 $R_2$ 배정 | `self.net.blocks[str(slot)]` 1슬롯-1관계 구조가 덮어쓰기 또는 영구 비활성 충돌 발생 | ① 현행 `S1`, ② 다중 문맥 가설 풀(Slot당 멀티 인스턴스 + 문맥 유효성 분리) |
| **`E-A8`** | **선형 관계 중첩** (`delta_state = delta * gamma + rel_delta`) | 상태 의존 비선형 포화/억제 결합($\tanh$ 포화 또는 동시 발화 시 억제 항) | `rollout_sequences()`의 분리 누적기 `h_base + delta_state`가 실제 상태 궤적과 괴리 | ① 현행 `S1`, ② 통합 상태 전파 롤아웃(`x_{t+1} = f_base(x_t) + f_rel(x_t)`) |
| **`E-A9`** | **전수 행동 시퀀스 계획** ($5^H$ exhaustive search) | 긴 호라이즌($H \in \{8, 12\}$) 또는 확대된 행동 공간($|A| \ge 8$) | $5^8 = 390,625$ / $8^8 = 1.67\times 10^7$로 CPU 타임아웃 불가 | ① 전수 탐색(소규모 상한), ② 학습 관계 그래프 기반 계층 Beam / MCTS / Subgoal 계획기 |

### 1.2 최우선 병목 우선순위 (v0.10.9 즉시 착수 권장 순서)
1. **1순위 (`E-A1` + `E-A2`: 불변 드라이버 축 및 대각 감쇠 제거)**: 현행 학습기가 연구 A(`E2World`) 등 다른 환경에 이식되지 못하는 직접적 코드 병목.
2. **2순위 (`E-A7`: 동일 슬롯 다중 문맥 충돌)**: 현재 `Ret=100%`가 비충돌 7슬롯 딕셔너리 보존에 의존한다는 Argon 감사의 핵심 지적을 정면 검증.
3. **3순위 (`E-A3` + `E-A6`: 관계 형식 및 행동 조건 확장)**: Stage II 자율 표현 성장의 직접 진입점.

### 1.3 공정 비교 규율 (신경망 대조군 포함)
모든 Stage I 실험은 다음 8대 공정 기준을 동시에 준수한다:
1. 동일 실제 관측·행동 경험 예산 (동일 에피소드 스트림)
2. 동일 환경별 초기 상태 분포
3. 실제 CPU 시간 및 최대 RSS 보고
4. 공통 입력 및 행동 이력 제공
5. 구조적 사전지식(inductive bias) 차이 명시 표기
6. 실제 추론 사용 파라미터 수 및 LUT/버퍼 스칼라 수 공개
7. 일반 특징을 제공한 신경망 대조군(`N2_neural_analytic_features`) 포함
8. 동일 `fit`/`hold` 분할 및 동일 평가 과제에서 비교

---

## Stage II — 관계 표현 자율 성장 (Autonomous Relation Representation Growth)

고정된 1D 힌지 슬롯에서 벗어나 **경험으로 표현 구조를 확장**하기 위해, 다음 5단계를 엄격히 분리·검증한다.

1. **Level 1 — 고정 슬롯 매개변수 학습** (현행 Track B `v0.10.1~v0.10.8`): 고정 1D 힌지 $(k, d, s_{\text{dir}}, \text{th}, c)$ 추정.
2. **Level 2 — 학습 관계의 문맥별 활성화·유효성 분리** (Track B `v0.10.8` 확립): `knowledge_exists`와 `context_validity` 분리, 행동 이전 능동 검증 및 실행 피드백.
3. **Level 3 — 경험 기반 관계 형식 선택 (Model Family Selection)**:
   - 훈련 `fit` 잔차의 구조적 패턴에 따라 `{1D-Hinge, 1D-Step, 2D-Partition, 2D-Product, Local-Quadratic}` 중 **가장 단순하면서 홀드아웃/e-process 기준을 통과하는 형식**을 자율 선택.
   - 평가 세계의 정답 관계 형식은 Core에 절대 노출하지 않으며, **복잡도 패널티(MDL / 자유도 보정 + FWER e-value)**를 적용해 단순 1D 세계에서의 거짓 2D 승인을 `<= 1%`로 통제.
4. **Level 4 — 미표현 잔차에 대한 구조 확장 (Residual-Triggered Expansion & Concept Reification)**:
   - 기존 형식 군으로 설명되지 않는 반복적 고에너지 잔차(`residual_energy > tau` & 재현성 확인)가 관측될 때만, (a) 소형 국소 신경 잔차 블록(regularized micro-MLP cell) 또는 (b) 이미 발견된 1차 관계/특징의 출력을 새로운 내부 잠재 좌표 $z_m$으로 승격(reify)하여 2차(Depth-2) 관계의 입력 피연산자로 연결.
5. **Level 5 — 확장된 표현을 이용한 미경험 목표 조합 및 인과 절제 검증**:
   - 새로 성장한 표현을 제거(`drop_expanded_repr`)하거나 셔플했을 때 예측 MSE와 미경험 다단계 목표 성공률이 실제로 떨어지는지 인과적으로 증명.
   - 모델 복잡도(파라미터 수), 계산 비용(CPU), 거짓 승인율(Null FPR)을 항상 동시 보고.

---

## Stage III — 교차 연구 공통 개념 인터페이스 (Track B ↔ P18 Core ↔ AI-Edison)

지금 당장 P18 Core나 AI-Edison을 Track B 코드에 강제 통합하지 않는다. 대신 향후 단일 ProtoMind Core 통합 시 상태·기억·검증 계층이 충돌하지 않도록 **최소 공통 스키마(Interface Contract)**를 명세한다. 외부 연구의 숨은 정답·시드·평가 결과는 절대 Track B 학습 입력으로 전달하지 않는다.

| 공통 개념 | 엄격한 의미 정의 | Track B v0.10.8 매핑 | P18 Core (`v8`/`v9-E2`) 매핑 | 통합 시 필수 불변식 (Invariant) |
|---|---|---|---|---|
| **`RelationID`** | 저장된 인과 관계의 불변 고유 식별자 | `(slot, instance_idx)` (Stage I `E-A7`에서 다중 인스턴스 확장) | `(action, target, revision_id)` | 문맥이 바뀌어도 ID와 가중치는 유지되며 덮어쓰지 않음 |
| **`RelationSpecification`** | 관계의 입출력·조건·매개변수·표현 형식 명세 | `discovered_specs[s]` (`form='hinge_1d'`, `k, d, s_dir, th, c`) | `THRESHOLD_1D` / `PARTITION_2D` / `PRODUCT_2D` | 표현 형식(`form`)을 명시 필드로 통합; 평가자 진리 스펙과 완전 격리 |
| **`ContextValidity`** | 현재 문맥에서의 유효성 상태 및 신념도 | `RelationValidityTracker.states[s]` (`CONFIRMED`, `UNTESTED`, `CONTRADICTED`, `p_valid`, `context_epoch`) | Phase-2 `ACTIVE` / `CONTESTED` / `RETRACTED` | **지식 존재(`knowledge_exists`)와 문맥 유효성(`status`)의 영구 분리**; 일시적 반증은 `context_epoch`에 귀속 |
| **`SupportingEvidence`** | 현재 문맥에서 관계를 지지하는 정량 관측 증거 | `supporting_evidence`, `alpha`, `mse_after <= on_ratio * mse_before` (fit-only) | 전향적 쌍대 `t-evalue`, `de la Peña` e-value, 지지 표본 수 | `hold` 세트 또는 미래 상태 참조 엄격 금지 |
| **`ContradictingEvidence`** | 현재 문맥에서 관계를 반박하는 정량 관측 증거 | `contradicting_evidence`, `err_without + margin < err_with` | `is_ce` 반례 플래그, 잔차 급등량 | 반례 발생 시 **문맥 전환(Dormancy)**과 **영구 구조 변화(Revision)**를 구분하는 상위 분기 허용 |
| **`KnowledgeRetention`** | 과거 문맥 지식을 간섭 없이 보존하는 메커니즘 | 동결 `net.blocks` + `knowledge_exists=True` + 스냅샷 SHA-256 | 무관 법칙 딕셔너리 보존 | 보존 테스트는 비충돌 딕셔너리뿐 아니라 슬롯 충돌(`E-A7`) 조건에서 재검증 |
| **`KnowledgeRevision`** | 구조적 변화 시 기존 명세를 수정하거나 병렬 분화하는 메커니즘 | 미구현 (v0.10.8은 게이트 전환만 수행) | `v8` `CONTESTED → REVISED` | `Revision`이 과거 문맥의 `RelationID`를 파괴하지 않고 문맥 조건부 분기 생성 가능 |
| **`CompositionalPlanning`** | 검증된 관계들을 조합해 미경험 목표를 해결하는 계획기 | `PreActionValidityPlanner` (`S_crit` 식별 → 표적 능동 검증 → 검증 게이트 롤아웃 + 실행 피드백) | `v9-E2` 깊이-4 BFS 목표 계획 | `plan_always_on` 우회 금지; 행동 이전 검증 비용(probe steps/resets) 투명 회계 |
| **`RepresentationExpansion`** | 기존 표현으로 미설명 잔차 발생 시 표현 공간 확장 | Stage II 예정 (`form` 선택 + `reify` 잠재 축) | `v9-E2` 1D→2D 합성 (`PARTITION_2D`, `PRODUCT_2D`) | 새 표현의 인과적 절제(`drop_repr`) 및 Null FPR `<= 1%` 필수 검증 |
