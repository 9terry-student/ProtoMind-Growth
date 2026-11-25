# H-B-INQUIRY-021 사전 연구 계약

**연구명:** Experience-Driven Operator Invention, Compositional Program Synthesis & Theory Genealogy  
**단계 / 보호 경계:** `DEVELOPMENT_ONLY` (`v0.10.10 HOLD`, 공식 확인 시드 추출·실행 `0`, `001`–`020` 및 `world_discovery_b/core.py` 무수정)  
**기준 커밋:** `0f722169b4e0311df8686b8a29e87d97531c04d9`

## 1. 최소 실행 문법과 선험 경계 (`HUMAN_SPECIFIED_PRIOR` vs `PROTOMIND_CORE_GENERATED`)

- **사전 제공 최소 문법 (`HUMAN_SPECIFIED_PRIOR`):**
  - `("x", i)`: 원시 관측 비트 참조 ($i \in \{0..5\}$)
  - `("arg", s)`: 추상화된 연산자의 가변 입력 슬롯
  - `("not", e)`: 단항 부정
  - `("and", e1, e2)`: 이항 논리곱
  - `("if", c, t, f)`: 반례 기반 국소 범위 개정을 위한 조건 분기
  - `("call", op_id, (e_1, ...))`: 활성 라이브러리 내 연산자 실행 호출
  - **비제공 선언:** `XOR`, `OR`, `EQ`, `MAJ3`, `MUX`, `PARITY`, 환경 생성기 정답 프로그램, 숨은 변수 대응은 Core에 일절 제공하지 않는다.
- **Core 자율 생성 (`PROTOMIND_CORE_GENERATED`):**
  - **경로 A (반복 구조 추상화):** 복수 세계(`W1`, `W2`)에서 적합된 실행 프로그램들의 공통 비자명 하위 트리(`size >= 3`)를 변수 반단일화(anti-unification)하여 가변 슬롯 연산자 `OP_k(arg0, ...)`로 추출.
  - **경로 B (반례 기반 구조 생성):** 현재 최선 프로그램의 오분류 반례 집합 $E$에서 잔차 패치·결합기 및 조건부 예외 구조를 구성하고 재사용 가능한 복합 연산자를 잠정 등록.
  - **경로 C (다계층 합성, Level >= 2):** 1단계 연산자 `OP_1`을 직접 `("call", "OP_1", ...)`로 호출하는 2단계 이상 연산자 `OP_2`를 생성하여 실제 실행 그래프 의존성 DAG를 형성.
- **표현 성장의 정직한 정의 (6절):** `{not, and}` 기본 문법도 이론적으로는 불리언 함수적으로 완전하므로 이론적 표현력 확장을 주장하지 않는다. 대신 **유한한 깊이(`max_depth`), 노드 수(`max_nodes`), 후보 평가 예산(`max_evals`) 내에서 실질적으로 도달 가능한 가설 공간이 확장되는지**와 **인라인 펼침 동치(`INLINE-EQUIVALENT`)**를 검증한다.

## 2. 9개 의무 인과 대조군 (동일 경험 및 명시적 계산·저장 예산 비교)

| 정책 | 기본 문법 | 신규 연산 생성 | 후속 합성 재사용 | 후보 평가 예산 (`max_evals`) | 최대 깊이/노드 | 분리 목적 |
|---|---|---|---|---:|---:|---|
| `FIXED-BASE` | `{x, not, and}` | 불가 | 불가 | `320` | `2 / 7` | 최소 문법 기준선 |
| `FIXED-LARGE` | `{x, not, and}` | 불가 | 불가 | **`960` (3배)** | **`4 / 13`** | 대형 고정 문법·고예산 대조 |
| **`LIBRARY-GROWTH`** | `{x, not, and}` | **경로 A+B+C** | **허용** | **`320`** | **`2 / 7`** | **주 가설 (동일 예산)** |
| `COMPRESSION-ONLY` | `{x, not, and}` | 허용(압축용) | **차단** | `320` | `2 / 7` | 저장 압축 vs 발견 기여 분리 |
| `INLINE-EQUIVALENT` | `{x, not, and}` | `LIBRARY-GROWTH` 인라인 | 동치 검증 | `320` | 인라인 펼침 | 기능 동치성 검증 |
| `NO-OPERATOR-REUSE` | `{x, not, and}` | 허용(`W1/W2`) | **`W3` 차단** | `320` | `2 / 7` | 학습 시 재사용 인과 효과 분리 |
| `RANDOM-MACRO` | `{x, not, and}` | **동일 수/차수 무작위** | 허용 | `320` | `2 / 7` | 우연 매크로 대조 |
| `STRONG-PROGRAM-SYNTHESIS` | `{x, not, and}` | 불가 | 불가 | **`960` (3배)** | **빔+잔차 합성** | 강한 일반 합성기 대조 |
| `STRONG-HIERARCHICAL` | 확률표 계층 축소 | 불가 | 정렬 풀링 | `020` 방식 | — | `020` 강한 계층 대조 |

## 3. 실제 참조 연산자의 4대 인과 개입 검증 (8절)

`LIBRARY-GROWTH`가 `W3` 프로그램에서 실제로 `("call", op_id, ...)`로 호출하는 연산자에 대해 다음 4개 개입을 모두 계측한다:
1. **사용 차단 (`block_use`):** 최종 readout에서 연산자 호출을 비활성화(학습 시 재사용 차단 `NO-OPERATOR-REUSE`와 별도 구분).
2. **비동치 내용 치환 (`non_equiv_sub`):** 실제 참조 연산자 본문을 평가 공간 64문맥에서 **사전 검증된 비동치(`hamming >= 12` 및 보수·순열 비동치)** 실행 AST로 교체.
3. **원본 복원 (`restore_orig`):** 원래 본문 복구 시 예측 오차 `<= 1e-6` 완전 복원 확인.
4. **Sham 및 인라인 동치 (`sham`, `inline_equiv`):** `not(not(body))` 및 완전 인라인 치환 시 예측 오차 `<= 1e-6` 확인.

## 4. 8개 신규 세계 패밀리 × 3독립 체인 = 24개 독립 `di21-*` 체인

- **정적 구조 계열 (7패밀리, 21체인):**
  1. `repeated_subexpr` (`r01..03`): `W1`/`W2`가 공통 비원시 하위 구조(`XOR`, `OR`, `EQUIV`)를 서로 다른 맥락에 내장하고, `W3`가 이를 새 축과 결합.
  2. `deep_multilayer_comp` (`d01..03`): `W1`(1단계 2-비트 `XOR` 계열) → `W2`(2단계 3-비트 합성) → `W3`(4-비트 다계층 합성 + 미경험 조합 외삽).
  3. `surface_similar_diff_comp` (`s01..03`): 표면 빈도(50%)는 유사하나 `W3`가 전혀 다른 연산(`MAJ3`/임계)을 요구.
  4. `hard_beyond_shallow` (`h01..03`): 얕은 고정 문법으로 도달하기 어려운 중첩 조건/비선형 합성(`MUX` 및 중첩 패리티).
  5. `partial_and_revision` (`p01..03`, **실험 C**): `W3`가 `W1/W2` 파생 프로그램에 반례(조건부 예외 또는 슬롯 교체)를 제시해 국소 개정을 시험하고, `W1` 버전 스냅샷 보존(`v1`)과 후속 `W4`에서의 유효 하위 연산 재사용을 검증.
  6. `no_common_structure` (`u01..03`): `W1`, `W2`, `W3` 간 공통 구조 전무.
  7. `iid_null` (`n01..03`): 순수 IID `Bernoulli(0.5)`.
- **신규 시간·상태 전이 계열 (1패밀리, 3체인 — 별도 시간 지표로 평가):**
  8. `stateful_delayed_temporal` (`t01..03`): 숨은 이진 상태 $z_t$ 전이 + 1-스텝 지연 효과 $u_{t-1}$를 포함하는 순차 환경. 정적 6-비트 평균에 섞지 않고 순차 스텝-앞 예측 LL·지연 연산 재사용·상태 전이 정확도를 별도 보고한다.

## 5. 사전 고정 판정 기준 (`P_A`, `P_B`, `P_C`, `P_S` 독립 판정)

- **`P_A` (실험 A — 연산자 발명·재사용 및 4대 인과 개입):** 양성 정적 12체인(`r + d + h + p`)에서 `LIBRARY-GROWTH`가 `FIXED-BASE` (`>= 0.06`), `NO-OPERATOR-REUSE` (`>= 0.05`), `COMPRESSION-ONLY` (`>= 0.05`), `RANDOM-MACRO` (`>= 0.04`)를 앞서고, 참조 연산자 `block_use` 악화 `>= 0.04`, `non_equiv_sub` 악화 `>= 0.05`, `restore`/`sham`/`inline` 오차 `<= 1e-6`.
- **`P_B` (실험 B — 다계층 합성 및 강한 대조 대비):** `deep_multilayer_comp + hard_beyond_shallow` (6체인)에서 `LIBRARY-GROWTH`가 `FIXED-LARGE` (`>= 0.05`), `STRONG-PROGRAM-SYNTHESIS` (`>= 0.02`), `STRONG-HIERARCHICAL` (`>= 0.04`)를 앞서고, 2단계 이상(`Level >= 2`) 경험 기반 파생 연산자 형성률 `>= 0.33`, 미경험 외삽 `FIXED-BASE` 대비 `>= 0.10`.
- **`P_C` (실험 C — 반례 국소 개정·버전 보존·`W4` 재사용):** `partial_and_revision`에서 국소 개정 후 `W3` LL이 미개정 대비 `>= 0.04` 개선, `W1` 스냅샷 보존 퇴화 `<= 0.001`, `W4` 유효 하위 연산 재사용이 `FIXED-BASE` 대비 `>= 0.03` 개선.
- **`P_S` (비통합·`IID Null` 안전성):** `no_common_structure` 퇴화 `<= 0.02`, `iid_null` 적응형 `NULL` 대비 추가 손실 `<= 0.01`, `iid_null` 검증 연산자 승인 `0`건, 구조 지배 `0`건.
