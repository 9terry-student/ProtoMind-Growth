# P18 H008 실험 설계서 — Functional Concept Formation, Selective Revision & Learning from Failed Theories

- **연구 ID:** `H-P18-H008-FUNCTIONAL-CONCEPT-AND-REVISION`
- **상태:** `DEVELOPMENT_ONLY / SCIENTIFIC_HOLD` / `NOT_INDEPENDENTLY_VERIFIED`

---

## 1. 핵심 경쟁 가설 및 반증 조건 (H8-A ~ H8-F)

| 가설 | 진술 | 결정적 반증 조건 |
|---|---|---|
| **H8-A (개념의 고유 기능)** | 경험으로 형성된 공유·조건 개념 구조가 동일 변화 감지·수정 알고리즘 및 동일/이하 비용의 고정 구조보다 미래 예측·목표 수행에서 우수하다. | `STATIC_WITH_REVISION` 또는 `FIXED_CAPACITY_WITH_REVISION`이 동일 비용·동일 수정 하에서 `H8_E_SHARED` 및 Phase 2 `D1/D3`에서 `GROWTH_WITH_REVISION`을 재현하거나 앞선다. |
| **H8-B (수정 알고리즘 충분성)** | 공유 개념을 생성하지 않아도 동일한 변화 감지와 채널별 국소 재학습(`STATIC_WITH_REVISION`)만으로 H007 `W5_E` 성능을 재현한다. | `GROWTH_WITH_REVISION`이 `STATIC_WITH_REVISION` 대비 `H8_E_SHARED`에서 유의하고 큰 예측·목표 우위(양의 `Growth × Revision` 상호작용)를 보인다. |
| **H8-C (개념의 잠재적 미래 가치)** | 정적 환경(Static C)에서 즉각적 MSE 이득이 거의 없는 공유 개념도, 후속 변화·합성 환경(Stage D: `D1_SHARED_SHIFT`, `D3_COMPOSED_NEW_LAW`)에서는 무개념/무작위 개념보다 유의한 적응 이득을 만든다. | `CONCEPT_RETAIN`이 Stage D(`D1`, `D3`)에서 `CONCEPT_BLOCK`·`CONCEPT_RANDOM`보다 실질적 이득이 없거나 `D4_SHARED_INVALIDATED`에서 퇴행한다. |
| **H8-D (구조 발견과 개념 활용의 분리)** | 공유 집합을 정확히 추정하는 능력(예: Static C 100% 복구)과 이를 예측·행동·개정에 활용하는 능력은 분리될 수 있다. | 정적 C에서 정확히 발견된 구조가 `GROWTH_NO_REVISION`에서는 변화 후 붕괴하고, 의존성 그래프를 개정 경로에 연결한 `GROWTH_WITH_REVISION`에서만 활용 효과가 나타난다. |
| **H8-E (실패 지식의 재사용)** | 반증된 가설과 반증 조건을 구조화해 보존(`FAILURE_MEMORY_FULL`)하면 후속 유사 함정(`H8_FM_TRAP`)에서 반복 오류·탐구 비용을 줄인다. | `FAILURE_MEMORY_FULL`이 `FAILURE_MEMORY_BLOCK`, `FAILURE_MEMORY_SHUFFLED`, `EXPERIENCE_REPLAY_BASELINE`보다 거짓 승인/오차/탐구 비용을 줄이지 못한다. |
| **H8-F (부정적 기억 효과)** | 실패 기억의 영구 금지(`PERMANENT_REJECTION`)가 새로운 환경에서 참이 된 가설(`H8_FM_REVALID`)까지 부당 배제하며, 재검증 조건을 갖춘 `FAILURE_MEMORY_FULL`은 이를 극복해 재승인할 수 있다. | `FAILURE_MEMORY_FULL`도 `PERMANENT_REJECTION`처럼 재승인에 실패하거나, 반대로 `PERMANENT_REJECTION`과 유의한 차이를 만들지 못한다. |

---

## 2. 4단계 실험 구조

### Phase 1 — 결정적 2×2 요인 실험 (`Growth × Revision`) + 동일 개정 강기준선 (`N = 8` 독립 세계/군)
- **세계군 (4종 × 8루트 = 32세계):**
  - `H8_E_SHARED`: 비밀 3출력 공유 요인이 `shift_step ∈ {14, 18, 22}`에서 반전 (독립 출력 1개 불변)
  - `H8_E_PRIVATE`: 공유 요인은 불변, 단 1개 사적 분기만 `shift_step ∈ {14, 18, 22}`에서 변화
  - `H8_F_OUTLIER`: 무변화 정적 법칙 + 12% 일시적 `±0.85` 이상치 스파이크
  - `H8_A_STATIC_COND`: 정적 상태 의존 조건부 관계 (시간적 변화 없음; 원인 구별기 Section 9가 경계 오차를 시간 변화로 오인하지 않는지 직접 반증!)
- **8개 공정 비교군 (동일한 B 종료 봉인 체크포인트 + 동일한 변화 감지 신호·창·임계값·재학습 예산):**
  - 2×2 핵심 요인: `STATIC_NO_REVISION`, `STATIC_WITH_REVISION`, `GROWTH_NO_REVISION`, `GROWTH_WITH_REVISION`
  - 동일 개정 추가 기준선: `FIXED_LOWRANK_WITH_REVISION`(고정 랭크-1 병목+개정), `FIXED_CAPACITY_WITH_REVISION`(40-wave RFF+개정), `REPLAY_NEURAL_WITH_REVISION`(PyTorch 리플레이+개정), `MOE_WITH_REVISION`(PyTorch MoE+개정)
- **분해 지표:** 주효과(Growth), 주효과(Revision), 상호작용(`(G_R - G_NR) - (S_R - S_NR)`), 내용 특이성(`CONCEPT_RANDOM` 대조), 비용 곡선(파라미터 수·CPU 시간·메모리·경험 행 수 대비 MSE/목표 성공률).

### Phase 2 — 정적 개념의 잠재적 미래 가치 (`A → B → Static C → Shifted/Composed D`, `N = 8` 루트 × 5개 D 조건)
- Stage A/B/Static C는 정적 공유 요인 세계(`H8_B_LATENT`). Static C 종료 시점의 **동일 봉인 체크포인트**에서 4개 개념 인과 조건(`CONCEPT_RETAIN`, `CONCEPT_BLOCK`, `CONCEPT_RANDOM`, `CONCEPT_RESTORE`)을 분기하여 5개 D 조건(`D1_SHARED_SHIFT`, `D2_PRIVATE_SHIFT`, `D3_COMPOSED_NEW_LAW`, `D4_SHARED_INVALIDATED`, `D5_EASY_CONTROL`)을 소표본 예산(`D=20` 스텝)으로 평가한다.

### Phase 3 — 실패 기억·재승인, 비식별성 적용 범위, 원인 구별, B-분기 6-arm 질문 절제 (`N = 8` 루트/군)
1. **실패 기억 5-arm 비교 (`H8_FM_TRAP` & `H8_FM_REVALID`):**
   - `FAILURE_MEMORY_FULL`, `FAILURE_MEMORY_BLOCK`, `FAILURE_MEMORY_SHUFFLED`, `PERMANENT_REJECTION`, `EXPERIENCE_REPLAY_BASELINE`
   - `H8_FM_TRAP`: C에서 거짓 관측 상관(`x0 ≈ x1`) 기반 공유 가설이 반증됨 → D(유사 함정)에서 실패 기억으로 즉시 off-manifold 구별 실험을 선택해 반복 오류 감소 여부 검증.
   - `H8_FM_REVALID`: C에서 거짓 상관으로 공유 가설이 반증됨 → D에서는 실제 공유 요인이 참으로 발현 → `FAILURE_MEMORY_FULL`이 재검증 조건을 통해 재승인하고 `PERMANENT_REJECTION`의 부정적 기억 편향(`H8-F`)을 피하는지 검증.
2. **적용 범위 5상태 추적 (`H8_D_SCOPE`):**
   - `VALID_IN_SOURCE`, `PREDICTIVE_IN_TARGET`, `TARGET_UNIDENTIFIABLE`, `TARGET_REFUTED`, `HOLD_PENDING_EVIDENCE`를 노드·채널별로 추적.
   - Source A에서는 출력 0·1에 유효한 공유 요인이 존재하고 출력 2·3은 $x_2$에 의존. Target C에서 $x_2$ 마스킹 시 출력 0·1의 공유 구조는 `PREDICTIVE_IN_TARGET`으로 보존하고 출력 2·3은 `VALID_IN_SOURCE` + `TARGET_UNIDENTIFIABLE`로 분리(거짓 반증·거짓 공유·과잉 철회 방지).
3. **동일 B-종료 체크포인트 분기 6-arm 질문 절제 (`H8_FM_TRAP` 및 `H8_A_STATIC_COND`):**
   - `Q_STRUCT_GUIDED`, `Q_STATIC_ONLY`, `Q_RANDOM`, `Q_PATH_BLOCK`, `Q_PATH_RESTORE`(실제 차단 플래그 복구), `Q_FAILURE_MEMORY_GUIDED`.

### Phase 4 — 소규모 복수 구조 조합 확장 (`H8_G_COMP`, `N = 6` 루트)
- 단일 세계 내에 **2개의 독립 공유 요인**(예: 비밀 2출력 쌍 `S1`의 공유 요인 $h_1$ + 나머지 2출력 쌍 `S2`의 공유 요인 $h_2$)이 공존하고, Target C에서 그중 1개 공유 요인만 변화하는 환경에서 Core가 다중 노드 의존 그래프를 자율 구성하고 영향 받은 노드만 선택 개정하는지 검증한다.
