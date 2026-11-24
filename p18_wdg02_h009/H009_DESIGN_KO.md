# P18 H009 연구 설계서 (`H009_DESIGN_KO.md`)

- **연구 ID:** `H-P18-H009-COMPOSITIONAL-CONCEPT-DISCOVERY`
- **상위 프로그램:** `WDG-02 / World Discovery`
- **과학적 상태:** `DEVELOPMENT_ONLY / SCIENTIFIC_HOLD` / `NOT_INDEPENDENTLY_VERIFIED`
- **핵심 질문:**
  > Core가 자신의 경험에서 형성한 개념을 다음 개념의 구성 요소(입력)로 사용하고, 그 결과로 이전에는 불가능했던 설명·예측·개입·발견을 가능하게 할 수 있는가?

---

## 1. 6개 경쟁 가설 및 반증 조건 (사전 고정)

모든 가설은 독립적으로 판정하며, 각 핵심 대비에 대해 쌍대 Wilcoxon 검정, 95% 부트스트랩 신뢰구간, Cohen's $d_z$를 보고하고 보정된 판정 라벨(`SUPPORTED_IN_DEVELOPMENT`, `COUNTEREXAMPLE_OBSERVED`, `EQUIVALENCE_SUPPORTED`, `INCONCLUSIVE`)을 부여한다.

| 가설 | 핵심 주장 | 사전 반증 / 반례 조건 |
|---|---|---|
| **H9-A** | 고팬아웃($K \in \{4,12,24\}$) · 소표본 변화 후($n_{\text{post}} \in \{1,3,6,12,24\}$) 공유 법칙 변화에서 공유 요인 구조+개정이 독립 채널 개정보다 빠른 적응 우위를 보이지만, 저팬아웃/대표본/강상관 잡음/오지정 공유에서는 우위가 소멸하거나 역전된다. | 고팬아웃($K=24$) · 소표본($n_{\text{post}} \le 6$) `SHARED_CLEAN`에서도 `CORE_SHARED_REVISION`이 `INDEP_RIDGE_REV` 또는 `HIERARCHICAL_SHRINKAGE`에 열세이거나, 반대로 오지정 공유에서 우위가 깨지지 않는 경우. |
| **H9-B** (최우선) | A, B에서 경험으로 형성한 개념 $c_1, c_2$를 C의 구성 요소(입력)로 재사용하는 `COMPOSITION_FULL`이 `COMPOSITION_BLOCK`, `STATIC_WITH_REVISION`, `FIXED_COMPOSITION`, `RANDOM_COMPOSITION`, `CONTENT_SWAP` 및 동등 예산 신경망(`REPLAY_NEURAL_WITH_REVISION`, `MODULAR_NEURAL`) 대비 비선형 합성 세계 C의 예측·개입·3-스텝 목표에서 우세하다. | `COMPOSITION_FULL`이 `STATIC_WITH_REVISION` 또는 `MODULAR_NEURAL` 대비 유의 우위를 보이지 못하거나, `CONTENT_SWAP` / `RANDOM_COMPOSITION`과 동등한 성능을 보이는 경우. |
| **H9-C** | 반증된 내부 가설 예측기 자체를 재실행해 가설-특이적 불일치로 질문을 고르는 `FAILURE_CONTENT_FULL`이 `FAILURE_CONTENT_BLOCK`, `FAILURE_CONTENT_SHUFFLED`, `FAILURE_EXISTS_ONLY`, `GLOBAL_LEVERAGE`, `RANDOM_QUERY`, `PERMANENT_REJECTION`, `EXPERIENCE_REPLAY`보다 정확한 식별·재승인을 달성한다. | `FAILURE_CONTENT_FULL`이 `FAILURE_CONTENT_SHUFFLED`, `FAILURE_EXISTS_ONLY`, 또는 `GLOBAL_LEVERAGE`와 유의 차이가 없거나 열세인 경우. |
| **H9-D** | 일반 학습기 충분성: 동등한 경험·용량·개정·연산 예산을 가진 신경망(`REPLAY_NEURAL_WITH_REVISION`) 또는 모듈형 신경망(`MODULAR_NEURAL`)이 Core의 합성·누적 이득을 재현하거나 능가한다. | `MODULAR_NEURAL` 또는 `REPLAY_NEURAL_WITH_REVISION`이 `H9_COMP_ABC` 및 `H9D_UNSEEN_COMBO`에서 `COMPOSITION_FULL`과 동등(CI 내)하거나 우세하면 H9-D 지지. |
| **H9-E** | 음의 오염(Negative Contamination): 잘못된 중간 개념, 거짓 합성 함정(`H9_FALSE_COMP_TRAP`), 오지정 공유(`H9A_MISSPECIFIED_SHARING`), 오적용 실패 기억(`H9C_FM_MISAPPLIED_TRAP`)이 오히려 성능을 악화시킨다. | 오염/함정 세계에서 합성·공유·실패기억이 비활성 기준선 대비 유의하게 악화되면 H9-E 지지(실패 경계 확인). |
| **H9-F** | 누적 발견 인과 필요성: World C 발견 **이전**에 상위 개념 $c_1$을 차단(`PRE_DISCOVERY_BLOCK_C1`)하면 C의 합성 개념 형성 자체가 저해되고, 복원(`RESTORE_C1_PRE_C`) 시 회복되며, 이 효과는 발견 **이후** 추론 차단(`POST_DISCOVERY_BLOCK_C1`)과 분리 관측된다. | 발견 전 차단과 발견 후 차단이 분리되지 않거나, `PRE_DISCOVERY_BLOCK_C1`이 `CUMULATIVE_FULL`과 차이가 없고 복원 효과도 없는 경우. |

---

## 2. 8개 세계 유형 매핑 및 4단계 실행 계획

| Phase | 세계 유형 (Section 8 대응) | 세계 수 (시드 범위) | 주요 비교군 | 진입·중단 규칙 |
|---|---|---:|---|---|
| **Phase 1** | 1. `H9_COMP_ABC` (A→B→C 비선형 합성 + 3-스텝 목표)<br>2. `H9_EASY_CONTROL` (단순 제어)<br>3. `H9_FALSE_COMP_TRAP` (거짓 합성/잘못된 중간 개념 함정)<br>4. `H9_UNIDENT_SCOPE` (비식별 교란·HOLD 검증) | 28 (`921101..921406`) | 9개 비교군 (`COMPOSITION_FULL`, `COMPOSITION_BLOCK`, `STATIC_WITH_REVISION`, `FIXED_COMPOSITION`, `RANDOM_COMPOSITION`, `CONTENT_SWAP`, `REPLAY_NEURAL_WITH_REVISION`, `MODULAR_NEURAL`, `ORACLE_STRUCTURE`) + 발견 전/후 인과 개입 5종 | Phase 0 감사 완료 + 25개 자동 테스트 통과 후 진입. CPU 상한 10분/Phase, 실패/반례 삭제 금지. |
| **Phase 2** | 5. `H9A_SHARED_CLEAN`, `H9A_SHARED_CORR_NOISE`, `H9A_PRIVATE_SHIFT_ONLY`, `H9A_MISSPECIFIED_SHARING` ($K \in \{4,12,24\} \times n_{\text{post}} \in \{1,3,6,12,24\}$) | 24 (`922101..922406`) | 6개 비교군 (`CORE_SHARED_REVISION`, `INDEP_RIDGE_REV`, `MULTI_OUTPUT_RIDGE`, `FIXED_LOWRANK_REV`, `HIERARCHICAL_SHRINKAGE`, `MULTITASK_NEURAL_REV`) | Phase 1 원시 기록 완결 후 진입. 입력 상태 스텝 수 엄격 고정. |
| **Phase 3** | 6. `H9C_FM_MULTI_DIR` (다방향 반증 + 고레버리지 교란)<br>7. `H9C_FM_REVALID` (재유효화)<br>8. `H9C_FM_MISAPPLIED_TRAP` (오적용 실패 기억 함정) | 22 (`923101..923306`) | 8개 비교군 (`FAILURE_CONTENT_FULL`, `FAILURE_CONTENT_BLOCK`, `FAILURE_CONTENT_SHUFFLED`, `FAILURE_EXISTS_ONLY`, `GLOBAL_LEVERAGE`, `RANDOM_QUERY`, `PERMANENT_REJECTION`, `EXPERIENCE_REPLAY`) | Phase 2 완결 후 진입. `FAILURE_CONTENT_FULL`은 반드시 직렬화된 반증 예측기 재실행. |
| **Phase 4** | 연속 `A → B → C → D` 누적 발견:<br>- `H9D_UPSTREAM_REFUTED` (상위 $c_1$ 반증·하위 전파·$c_2$ 보존)<br>- `H9D_UNSEEN_COMBO` (미관측 $(c_1, c_2)$ 사분면 일반화 + 3-스텝 목표) | 16 (`924101..924208`) | 7개 비교군 (`CUMULATIVE_FULL`, `PRE_DISCOVERY_BLOCK_C1`, `POST_DISCOVERY_BLOCK_C1`, `RESTORE_C1_PRE_C`, `STATIC_WITH_REVISION`, `REPLAY_NEURAL_WITH_REVISION`, `MODULAR_NEURAL`) | Phase 3 완결 후 진입. B 분기 금지, 단일 Core 연속 A→B→C→D 필수. |

---

## 3. 연산·메모리·비용 완전 회계 계약

모든 비교군과 모든 단계에 대해 다음 비용 지표를 원시 실행 JSON에 기록하고 분석 표에 병기한다.
- `param_count`: 활성 예측기 + 개념 노드 + 신경망 전체 파라미터 수
- `wall_cpu_s`: 단일 스레드 고정 CPU 경과 시간(초)
- `peak_rss_kb`: 파이썬 `tracemalloc` 피크 할당 메모리(KB)
- `n_queries`: 평가기에 질의한 실제 입력-상태 스텝 수
- `n_revisions`: 수행된 개정 이벤트 수
- `n_concepts_discovered`: 승인된 개념 수 및 개념 간 의존 에지 수
- `hold_rate`: 인식적 범위 초과에 따른 `HOLD` 선언 비율
