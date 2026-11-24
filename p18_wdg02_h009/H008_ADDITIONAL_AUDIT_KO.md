# H008 추가 감사 보고서 (`H008_ADDITIONAL_AUDIT_KO.md`)

- **연구 ID:** `H-P18-H009-COMPOSITIONAL-CONCEPT-DISCOVERY` (Phase 0 사전 감사)
- **감사 대상 기준 브랜치 / HEAD:** `research/ag-p18-h008-functional-concept-revision` @ `9cc08291b98f639517d3bccc79e781389b389146`
- **보호 원칙:** 기존 `p18_wdg02_h008/`의 코드·원시 실행·증거 파일은 일절 수정하지 않고 읽기 전용으로 감사했으며, 발견 사항을 H009 설계의 직접 교정 근거로 기록한다.
- **과학적 상태:** `DEVELOPMENT_ONLY / SCIENTIFIC_HOLD` / `NOT_INDEPENDENTLY_VERIFIED`

---

## 2.1 `H8_E_SHARED` 세계별 변화 탐지·개정 라우팅·성능 원인 감사

H008 Phase 1의 `H8_E_SHARED`(공유 요인 변화, $K=3$ 출력 채널, 8개 세계 `881101..881108`) 원시 실행 로그를 세계 단위로 재감사한 결과는 다음과 같다.

| Seed | Shift 시점 | `GROWTH_WITH_REVISION` MSE | `GROWTH_WITH_REVISION` 개정 이벤트 | `STATIC_WITH_REVISION` MSE | `STATIC_WITH_REVISION` 개정 이벤트 | 우세 모델 |
|---:|---:|---:|---|---:|---|---|
| `881101` | 14 | `0.0630` | `[(23, 'REVISE_SHARED_FACTOR_NODE')]` | `0.0790` | 3채널 `REVISE_CHANNEL_LOCAL` (@23) | Growth |
| `881102` | 22 | `0.1752` | `[(31, 'REVISE_SHARED_FACTOR_NODE')]` | `0.1764` | 3채널 `REVISE_CHANNEL_LOCAL` (@31–32) | Growth (미세) |
| `881103` | 18 | `0.0546` | `[(26, 'REVISE_SHARED_FACTOR_NODE')]` | `0.0667` | 3채널 `REVISE_CHANNEL_LOCAL` (@26–30) | Growth |
| `881104` | 22 | `0.1666` | `[(31, 'REVISE_SHARED_FACTOR_NODE')]` | `0.1283` | 3채널 `REVISE_CHANNEL_LOCAL` (@31–32) | Static |
| `881105` | 22 | **`0.4589`** | **`[]` (변화 미탐지)** | `0.1055` | 3채널 `REVISE_CHANNEL_LOCAL` (@35) | Static (큰 격차) |
| `881106` | 18 | `0.1331` | `[(25, 'REVISE_PRIVATE_BRANCH_ONLY'), (26, 'REVISE_SHARED_FACTOR_NODE')]` | `0.0669` | 3채널 `REVISE_CHANNEL_LOCAL` (@25–26) | Static |
| `881107` | 14 | **`0.2960`** | `[(19, 'REVISE_SHARED_FACTOR_NODE')]` | `0.0483` | 3채널 `REVISE_CHANNEL_LOCAL` (@19–20) | Static (큰 격차) |
| `881108` | 14 | `0.0613` | `[(19, 'REVISE_SHARED_FACTOR_NODE')]` | `0.0508` | 3채널 `REVISE_CHANNEL_LOCAL` (@19) | Static |
| **평균** | — | **`0.1761`** | 평균 개정 `1.00`회 | **`0.0902`** | 평균 개정 `3.00`회 | Static 우세 |

**핵심 진단:**
1. 8개 중 3개 세계(`881101`, `881102`, `881103`)에서는 공유 요인 개정이 소폭 우세했으나, `881105`에서 **변화 탐지 자체가 실패(`revs=[]`, MSE `0.4589`)** 했고, `881107`에서는 단일 랭크-1 공유 요인 업데이트가 3채널 독립 리셋(`0.0483`) 대비 심하게 과소적합(`0.2960`)했다.
2. 무엇보다 $K=3$ 저팬아웃 환경에서 변화 후 관측 표본이 14~22스텝 확보되면 각 채널이 독립적으로 국소 리셋을 수행해도 충분한 추정 정밀도를 얻으므로, 공유 요인 결합의 통계적 이점이 구조 오지정·탐지 지연 위험을 넘지 못했다.
3. **H009 반영:** `H9-A`에서는 $K \in \{4, 12, 24\}$ × 변화 후 입력 상태 스텝 $n_{\text{post}} \in \{1, 3, 6, 12, 24\}$ 격자(독립 잡음·상관 잡음·개별 변화·오지정 공유)에서 공유 요인의 **조건부 유용성 경계**를 정량 검증한다.

---

## 2.2 H008 실패 기억(`FAILURE_MEMORY`)의 전역 레버리지 의존 한계 감사

`p18_wdg02_h008/core.py` Lines 1241–1263의 실제 구현을 감사한 결과:

- `h008/core.py:1241–1254`: `choose_menu_query()`는 `self.failure_memory`가 비어 있지 않기만 하면(`if self.failure_memory:`) 모든 후보 상태에 전역 레버리지 가중치 `fm_boost = 0.25 * lev`를 더했다.
- 결과적으로 H008 Phase 3에서 `FAILURE_MEMORY_FULL`(`0.0518`)과 `FAILURE_MEMORY_SHUFFLED`(`0.0518`)이 **수치적으로 완전히 동일**해졌고, 이는 “반증된 가설의 내용”이 아니라 “실패 기억의 존재 여부 + 전역 레버리지”가 성능을 주도했음을 드러냈다.
- **H009 반영:** `H9-C`에서는 반증된 내부 예측기 $\hat{y}_{\text{refuted}}$ 자체를 직렬화 저장하고, Stage D 메뉴 선택 시 `FAILURE_CONTENT_FULL`이 **저장된 반증 예측기를 실제 재실행**해 현재 모델과의 가설-특이적 불일치 $|\hat{y}_{\text{current}}(x,a) - \hat{y}_{\text{refuted}}(x,a)|$로 질문을 선택하도록 설계하며, `FAILURE_CONTENT_BLOCK`, `FAILURE_CONTENT_SHUFFLED`, `FAILURE_EXISTS_ONLY`, `GLOBAL_LEVERAGE`, `RANDOM_QUERY`, `PERMANENT_REJECTION`, `EXPERIENCE_REPLAY`와 직접 대조한다.

---

## 2.3 `checkpoint_digest()` 누락 상태 감사 및 H009 전상태 직렬화 계약

`p18_wdg02_h008/core.py` Lines 393–408 감사 결과, `checkpoint_digest()`는 `base_A`, `base_B`, `gate_node`, `shared_nodes`, `failure_memory`, `permanent_blacklist`, `node_counter`, `growth_trace_len`, `exp_hashes`, `rng_state`만 포함하고 다음 상태를 누락했다.

- **누락 목록:** 타깃 단계 국소 예측기(`base_T`), 전이 모델(`trans_T`), `mapper`, `target_factor_overrides`, `shared_revised_at`, `revised_outputs`, `channel_scope`, `local_gate_T`, `local_shared_T`, `query_struct_path_enabled`, `query_path_transitions`, `pre_baseline_sq`, 신경망 비교군 optimizer 상태.
- **H009 반영:** `CompositionalCore`는 `full_state_dict()`, `full_state_digest()`, `seal_full_state()`, `restore_full_state()`를 구현하여 모든 단계 예측기·전이 모델·개념 은행·개념 간 의존 에지·인식적 적용 범위·개정 상태·직렬화된 반증 가설·경험 해시·RNG 상태·정책 플래그를 빠짐없이 직렬화하고, `test_h009.py`에서 복원 후 예측·해시 100% 결정론적 재현을 자동 테스트한다.

---

## 2.4 Phase 2 `A → B → C → D` 연속 경험 부재 감사

`p18_wdg02_h008/study.py` Lines 371–388 감사 결과, H008 Phase 2(`H8_B_LATENT`)는 World B 종료 시점의 `sealed_b` 체크포인트에서 `STATIC_C`와 `D1/D2/D3`를 각각 분기 실행했으므로, 단일 Core가 `A → B → C → D`를 연속 경험하며 C의 발견이 D의 개정·일반화로 이어지는 누적 발견 경로를 검증하지 못했다.

- **H009 반영:** Phase 4(`H9_CUMULATIVE_ABCD`)는 단일 Core가 `A → B → C → D`를 연속 경험하도록 설계하고, `D_UPSTREAM_REFUTED`(상위 개념 $c_1$ 반증 시 하위 합성 개념 $c_3$ 선택적 전파 및 독립 개념 $c_2$ 보존)와 `D_UNSEEN_COMBO`(미관측 $(c_1, c_2)$ 조합 사분면 일반화 및 3-스텝 합성 목표)를 검증한다.

---

## 2.5 H008 보고서 표 2.2(`H8_E_SHARED` vs 32세계 패널 평균) 수치 정정 기록

H008 원시 실행 집계 재검증 결과, H008 보고서 표 2.2의 `GROWTH_WITH_REVISION` 파라미터·CPU 수치(`424.5` params / `3.26s`)는 Phase 1 전체 32개 세계 평균이었으며, **`H8_E_SHARED` 8개 세계만의 정확한 수치**는 아래와 같다. (H008 기존 파일은 보호 원칙상 수정하지 않고 본 감사 문서에 정정 기록으로 남긴다.)

| 비교군 | `H8_E_SHARED` (8세계) Params | `H8_E_SHARED` CPU (s) | `H8_E_SHARED` MSE | Phase 1 전체 (32세계) Params | Phase 1 전체 CPU (s) |
|---|---:|---:|---:|---:|---:|
| `GROWTH_WITH_REVISION` | `483.0` | `2.62` | `0.1761` | `424.5` | `3.26` |
| `STATIC_WITH_REVISION` | `240.0` | `0.87` | `0.0902` | `240.0` | `0.99` |
| `FIXED_CAPACITY_WITH_REVISION` | `528.0` | `0.86` | `0.1309` | `528.0` | `0.95` |
| `FIXED_LOWRANK_WITH_REVISION` | `544.0` | `1.33` | `0.1254` | `544.0` | `1.49` |
| `REPLAY_NEURAL_WITH_REVISION` | `1840.0` | `1.38` | `0.1758` | `1840.0` | `1.44` |
| `MOE_WITH_REVISION` | `1183.0` | `2.81` | `0.1637` | `1183.0` | `2.86` |

---

## 2.6 H009 시드 대역 사전 중복 감사 (`920000..929999`)

저장소 내 전체 1,712개 파일에서 추출한 3,707개 기존 시드(H007 격리 시드 `771105` 포함)와 대조한 결과, H009 예약 대역 `920000..929999`의 중복 시드 수는 **`0`개**로 확인됐다. 실제 프로토콜 시드(`921101..924208`, 총 90개)는 실행 전 개별 시드 단위로 다시 교차 검증하여 `evidence/SEED_AUDIT.json`에 봉인한다.
