# P18 H008 후속 연구 및 독립 확증 사전등록 초안 (NEXT_PREREG_DRAFT_KO)

- **문서 상태:** `DRAFT_ONLY / NOT_RATIFIED / DEVELOPMENT_ONLY / SCIENTIFIC_HOLD`
- **중요 결정 (Section 12 Phase 5 준수):** H008에서 H007 `W5_E`의 주 효과가 공유 구조 자체가 아닌 **개정 알고리즘(`MainR = -0.2360`)**이었음이 반증되었고(`H8-B` 지지), 정적 공유 개념의 Stage D 미래 가치(`H8-C`)도 현재 `D=24` / rank-1 RFF 구조에서는 반증되었다. 따라서 **기존 H007의 180세계 확증 초안은 폐기(실행 금지)**하며, 반증 결과에서 도출된 새로운 반증 가능 가설(H009 개발 → 통과 시 독립 확증)로 재설계한다.

---

## 1. H008 반증에서 도출된 차기 핵심 반증 가능 가설 (H009 후보)

H008은 왜 `SharedFactorNode`가 `STATIC_WITH_REVISION`에 패배한 반면 `RegimeGateNode`는 `H8_A_STATIC_COND`에서 우세를 보였는지 명확한 수학적 원인을 드러냈다.
- **원인:** `SharedFactorNode`는 `StaticRidge4`와 **동일한 20차원 RFF 선형 생성공간(linear span)** 내부에 있으며, 출력 수 $K=3$ 및 변화 후 표본 $n_{\text{post}} \approx 14\sim 22$ 조건에서는 채널별 독립 리지 회귀(`STATIC_WITH_REVISION`)가 이미 충분한 통계적 효율로 수렴한다. 반면 `SharedFactorNode`는 좌표 매핑 잔차와 고정 적재치 편향까지 부담했다.

따라서 차기 H009 개발 연구는 다음 **세 가지 수학적으로 구별되는 조건**에서 개념 구조가 동일 개정 고정 구조를 능가하는지 반증해야 한다.

1. **H9-A (고팬아웃 극소표본 공유 개념 — High-Fanout Few-Shot Adaptation):**
   - 출력 차원 $K \ge 12$개 중 비밀 $8$개 출력이 1~2개 비선형 잠재 개념 $h(x,a)$를 공유하고, 변화 후 관측 예산이 극소표본($n_{\text{post}} \in \{3, 6\}$, 즉 행동당 1~2표본 $\ll d=20$)일 때, **공유 개념 개정(`GROWTH_WITH_REVISION`)이 `STATIC_WITH_REVISION`을 압도하는가?** (수학적으로 $n_{\text{post}} < d$ 영역에서는 독립 채널 회귀가 미결정(underdetermined)인 반면, $K=8$ 출력 풀링은 $8\times$ 유효 표본을 제공하므로 진짜 `Growth × Revision` 상호작용이 나타나야 함.)
2. **H9-B (비선형 표현 확장 개념 — Out-of-Span Concept Composition):**
   - 고정 RFF 기저의 선형 결합으로 근사 불가능한 **계층적 조건부·조각별·재귀 합성 개념**(예: `RegimeGateNode`가 발견한 경계 상태 $g(x)$가 후속 세계의 전이·보상·다른 관계의 입력 특징으로 재사용됨)이 동일 비용 `FIXED_CAPACITY_WITH_REVISION`과 `REPLAY_NEURAL_WITH_REVISION`을 능가하는가?
3. **H9-C (가설 특이적 실패 기억 탐구 — Hypothesis-Specific Failure Memory):**
   - H008에서 `FAILURE_MEMORY_FULL`이 `FAILURE_MEMORY_SHUFFLED`와 동일 MSE(`0.0518`)를 기록한 원인은 실패 기억이 **전역 레버리지 부스트**만 주었기 때문이었다. H009에서는 Core가 반증된 **구체적 출력 쌍과 반증 방향(minor-PC 벡터)에 특화된 예측 불일치 탐구**를 수행하여 `FAILURE_MEMORY_FULL`이 `FAILURE_MEMORY_SHUFFLED` 및 `FAILURE_MEMORY_BLOCK`을 유의하게 앞서는지 검증한다.

---

## 2. 차기 독립 확증(Phase 5) 진입 전 필수 충족 조건

1. **개발 게이트:** H009 개발 단계에서 H9-A·H9-B·H9-C 중 최소 1개 이상이 **동일 개정·동일/이하 CPU 비용 `STATIC_WITH_REVISION` 및 `FIXED_CAPACITY_WITH_REVISION` 대비** 최소 의미 효과(MSE $\ge 20\%$ 상대 개선 또는 목표 성공률 $\ge +8\%\text{p}$)를 달성하고, 외부 Codex 독립 감사를 통과해야 한다.
2. **표본 규모 및 안전 상한:**
   - 안전 지표(`H8_F` 거짓 성장·거짓 개정, `H8_FM_TRAP` 거짓 공유, `H8_D_SCOPE` 식별 가능 채널 오기권)의 단측 95% Clopper-Pearson 상한 $\le 10\%$ 확보: 실패 0건 기준 최소 **$N = 29$** 독립 세계/군 ($\le 5\%$는 **$N = 59$**).
   - 주 대조군 6개에 대해 가족별 $\alpha = 0.05$ **Holm-Bonferroni 다중비교 보정** 적용, $N = 30$/군 기준 검정력 $\ge 0.90$.
3. **시드 격리:** 예약 범위 `990000..999999` 사전 전수 감사(기존 3,633+ 시드 및 `evidence/EXPOSED_SEED_QUARANTINE.json`의 `771105` 영구 배제 포함, `overlap_count == 0`).
4. **단회 실행 및 실패 수용 계약:** 확증 시드 개봉 후 코드·임계값 수정 금지; 반증 시 `FALSIFIED / SCIENTIFIC_HOLD`로 기록하며 원시 증거 삭제 금지.
