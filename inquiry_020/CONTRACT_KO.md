# H-B-INQUIRY-020 사전 연구 계약

**연구명:** Coherent Hierarchical Inference & Iterative Bidirectional Discovery  
**단계 / 보호 경계:** `DEVELOPMENT_ONLY` (`v0.10.10 HOLD`, 공식 확인 시드 추출·실행 `0`, `001`–`019` 및 `world_discovery_b/core.py` 무수정)  
**기준 커밋:** `835bdf37102faee58c73faba35d2b7e9a206bcee`

## 1. 세 실험 축의 엄격한 분리 (교차 상쇄 금지)

### 실험 A — 정합적인 계층 추론 (완전 동일 경험 재생, 33체인 × 8정책)
- 모든 8개 정책(`BASE-019`, `NORMALIZED-BINDING`, `ORBIT-MARGINALIZED`, `SHRINKAGE-ONLY`, `CROSS-ARITY-ONLY`, `HIERARCHICAL-FULL`, `NO-INVARIANT`, `STRONG-HIERARCHICAL`)에 **비트 단위로 동일한 `W1`, `W2`, `W3` 원천 및 대상 관측**을 제공한다.
- **명시적 정규화 계층 사전분포:**
  - 공유 여부 $S \in \{0, 1\}$: $P(S=0)=0.5,\; P(S=1)=0.5$.
  - 발견 단계 정렬 주변화: 전체 대칭군 $G = \text{Perm}(k)\times\{0,1\}^{k+1}$에 대해 $\log \text{BF}_{\text{marg}} = \log\!\left(\frac{1}{|G|}\sum_{g\in G}\exp(\log \text{BF}_{\text{pool}}(R_1, g(R_2)))\right)$을 계산하고, 각 정렬의 정규화 사후 질량 $w_a$를 보존한다.
  - 차수 교차 발견: $W_1, W_2$ 차수가 다를 때 고차수 관계의 균형 주변 사영(projection)에 사영 다중도 $\log(k_{\text{high}})$를 반영해 공통 부분 불변량을 추출하며, 단일 원천 잠정 전이(`SINGLE_SOURCE_PROVISIONAL`)는 복수 세계 불변량(`MULTI_WORLD_INVARIANT`)과 엄격히 구분한다(검증 원리 승격 대상에서 단일 원천은 제외).
  - 동치류 질량 보존 및 일관성: `(idx64, transformed_counts)` 쌍이 동일하여 현재 예측뿐 아니라 향후 `W3` 갱신 구조까지 동치인 바인딩만 병합하고 사전 질량을 합산하여 $\sum_b P(b)=1$을 유지한다. 증거 주변화와 최종 예측은 **정확히 동일한 바인딩 집합**을 사용한다.
  - 연속 계층 축소: $\lambda \in \{0.2, 0.5, 1.0\}$(균등 사전 $1/3$)와 독립 경로 $\lambda=0$ ($S=0$)을 모두 보존한다.
  - **엄밀한 순차 범위 수정(zero lookahead):** 각 시점 $t$에서 바인딩 선택과 예외 범위 선택을 모두 오직 과거 `obs[:t]`로만 수행하고 `obs[t]`를 예측한다.

### 실험 B — 셀 수준 불확실성을 포함한 능동 탐구 (동일 `HIERARCHICAL-FULL` 백본 + 공통 난수 CRN, 8정책)
- 희소/모호/함정/귀무 계열에서 8개 탐색 정책(`RANDOM`, `BALANCED-COVERAGE`, `MODEL-BALD`, `CELL-EPISTEMIC`, `JOINT-MODEL-CELL`, `TOPDOWN-ONLY`, `TOPDOWN-JOINT`, `STRONG-GENERAL-ACTIVE`)을 **동일 `HIERARCHICAL-FULL` 추론 백본**, **동일 정책당 추가 훈련 예산(`14`회) + 미노출 1회성 신규 검증 예산(`10`회)**, 그리고 **(문맥 $x$, 반복 번호 `rep`)별 공통 난수(CRN)**로 비교한다.
- **`CELL-EPISTEMIC`:** 5점 Gauss-Legendre 적분으로 Beta-Bernoulli 셀의 정확한 내재 정보이득 $H(\mathbb{E}[\theta]) - \mathbb{E}_{\theta\sim \text{Beta}(o+0.5, f+0.5)}[H(\theta)]$을 계산해, 학습 가능한 모수 불확실성과 순수 IID 잡음의 제거 불가능한 결과 엔트로피를 구분한다.
- **검증 분리:** 탐색은 오직 `D_src_train`만 사용하며, 탐색 종료 후 잠금된 후보 개념은 탐색에 단 1회도 노출되지 않은 신규 `D_src_verify`(`10`회)에서 1회만 독립 검증한다.

### 실험 C — 3라운드 반복 양방향 지식 형성 (원천 vs 대상 자율 선택, 3정책)
- `ITER-BIDIRECTIONAL`은 3개 라운드(`8`회/라운드 = `24`회)마다 **하위 원천 불확실성**과 **상위 원리/대상 불확실성**을 비교해 `PROBE_SOURCE` 또는 `PROBE_TARGET`을 자율 선택하고, 매 라운드 하위 개념 갱신·신규 검증과 상위 원리 재평가·개정을 순환한다.
- `ITER-NO-UPPER-GUIDANCE`(상위 원리 탐색 유도 제거) 및 `ITER-FIXED-SCHEDULE`(고정 분할, 자율 모달리티 선택 제거)과 동일 총 예산에서 비교한다.

## 2. 11개 신규 반증 패밀리 × 3독립 체인 = 33개 독립 `di20-*` 체인

1. `rich_shared` (`r01..03`, `r03`은 4-입력, 미경험 조합 외삽 포함)
2. `scarce_shared` (`s01..03`, `s03`은 4-입력, `W3 src_a=1` 희소/편향 시작)
3. `wrong_provisional_src` (`w01..03`, 초기 희소 표본 잡음으로 초기 MAP 개념 오답)
4. `no_lower_concept` (`z01..03`, `W3 src_a=1` 실재하지 않는 순수 잡음, 타깃은 `c0, r4`만 의존)
5. `cross_arity_shared` (`x01..03`, `W1` 3-입력 / `W2` 4-입력 또는 반대 차수 간 공통 부분 구조)
6. `same_struct_diff_params` (`d01..03`, 동일 불리언 구조, `W3`는 완화된 확률 모수 `0.74/0.26`)
7. `partial_multi_exception` (`p01..03`, 부분 공유 및 복수 예외)
8. `wrong_upper_invariant` (`m01..03`, 틀린 상위 원리 + 희소 원천)
9. `mutually_reinforcing_trap` (`f01..03`, 초기 `b5==0` 구간에서 거짓 개념+거짓 원리가 서로를 강화하나 `b5==1`에서 동시 반증)
10. `independent_no_common` (`u01..03`, 공통 구조 없는 독립 세계, 표면 유사 빈도 포함)
11. `iid_null` (`n01..03`, 순수 IID `0.5` 타깃 + `W3 src_a=1` 잡음)

## 3. 사전 고정 성공·실패 기준 및 방향 전환 조건 (수집 후 변경 금지)

- **`C_A` (실험 A — 정합 계층 추론):** 양성 4패밀리(`rich_shared + cross_arity_shared + same_struct_diff_params + scarce_shared`, 12체인)에서 `HIERARCHICAL-FULL`이 `BASE-019` 대비 `>= 0.04`, `NO-INVARIANT` 대비 `>= 0.05` 개선, `STRONG-HIERARCHICAL`과 격차 `<= 0.015`, 긍정 참 원리 승격률 `>= 0.30`과 부정 거짓 원리 승격률 `<= 0.05` 동시 충족, `iid_null` 적응형 `NULL` 대비 추가 손실 `<= 0.005` 및 구조 지배 `0`.
- **`C_B` (실험 B — 셀 불확실성 능동 탐구):** 희소-양성 6체인(`scarce_shared + wrong_provisional_src`)에서 `TOPDOWN-JOINT`의 의미 정확 복구율(`>= 0.90` 정확도 + 승인) `>= 0.65`, `RANDOM` 대비 최종 LL `>= 0.015`, `STRONG-GENERAL-ACTIVE` 대비 `>= 0.005` 개선, 부정/부재 환경 잘못된 개념 승인률 `<= 0.05`.
- **`C_C` (실험 C — 반복 양방향 순환):** `ITER-BIDIRECTIONAL`이 `ITER-FIXED-SCHEDULE` 대비 `>= 0.01`, `ITER-NO-UPPER-GUIDANCE` 대비 `>= 0.005` 개선, `mutually_reinforcing_trap` 거짓 승격 `0`건.
- **12절 방향 전환 조건:** `C_A` 통과 여부와 무관하게 `C_B`에서 `TOPDOWN-JOINT`가 `RANDOM` 및 `STRONG-GENERAL-ACTIVE`보다 열세이면, BALD 계열 탐색 정책 미세 조정을 주 연구에서 중단하고 **표현·연산 생성 및 이론 계보 확장(`H-B-INQUIRY-021`)**으로 연구 방향을 공식 전환한다.
