# H-B-INQUIRY-022 사전 고정 연구 계약 (`CONTRACT_KO`)

- **연구명:** Evidence-Grounded Operator Learning, Verified Program Synthesis & Genuine Theory Revision
- **단계:** `DEVELOPMENT_ONLY` (`confirmation = HOLD`, 공식 확증 시드 허용량 = `0`)
- **부모 커밋:** `b3c3ff1d78a18b5fb9f36af846d2813e7e63e0a1`
- **선행 감사 문서:** `PRIOR_AUDIT_021_KO.md`

---

## 1. 연구 목적 및 단계적 분리

본 연구는 `021` 사전 감사에서 식별된 14개 한계를 교정하고, 다음 세 실험 축과 안전성 축을 **독립적으로 판정**한다.

1. **실험 A (`P_A`) — 경험 기반 연산 생성·독립 검증·외부 템플릿 통제:**
   - 모든 후보 AST에 생성 시점 불변 계보(`event_id`, `generator_path`, `parent_event_ids`, `parent_ops`, `world_idx`, `n_obs`, `eval_cost`)를 기록한다.
   - `EXTERNAL_RESIDUAL_TEMPLATE_PRIOR`(XOR형 반전·OR형 결합 템플릿)를 명시 분리하여, 이를 완전히 제외한 일반 `{not, and, if}` 합성군(`LIBRARY-NO-RESIDUAL-TEMPLATE`)과 직교 비교한다.
   - 연산자 승격(`PROVISIONAL_OP -> VERIFIED_OP`)은 합성·모수 적합에 쓰지 않은 **독립 홀드아웃/순차 검증 자료**에서 NULL 및 비호출 대조 프로그램을 모두 상회할 때만 허용한다.
   - `FIXED-STRONG`에 `LIBRARY-VERIFIED`의 W1+W2+W3 누적 평가 수 이상(`1,200` evals)과 동일한 생성 연산자·동일 `max_nodes = 13` 상한(`force_allow_size` 전면 폐지)을 부여한다.
   - 4종 인과 개입(`block_readout`/`block_training` 분리, `non_equiv_sub` 고정모수+재적합 진단 및 연산자·프로그램 양수준 비동치 검증, `restore_orig`, `sham`·`inline_equiv` 무캐시 독립 실행)을 수행하고 참조 체인 및 전체 분모 결과를 모두 보고한다.

2. **실험 B (`P_B`) — 깊은 합성 불확실성 보정 및 적응형 계산 자원 배분:**
   - `di21-h01` 과적합 반례를 직접 교정하기 위해, **탐색 공간 크기 보정 사전분포 + 순차/홀드아웃 외표본 증거 가중 BMA + 보수적 모수 수축 + 미경험 조합 불확실성 완화 + 독립 지역 전문가 혼합**을 적용한 근사 베이지안 프로그램 추론을 구현한다. (완전 프로그램 공간 주변화가 아닌 근사 추론임을 명시한다.)
   - `prior_harmful_transfer` 환경에서 원시 전용(`FIXED-STRONG`), 라이브러리 우선(`LIBRARY-LIB-FIRST`), 사전 균등 배분(`LIBRARY-BALANCED`), 외표본 증거 기반 적응 배분(`LIBRARY-VERIFIED`)을 직접 비교한다.

3. **실험 C (`P_C`) — 비동형 순차 반례 기반 실제 구조 개정 및 버전 관리:**
   - 기존 XOR형 연산으로 즉시 동형 치환되지 않는 6종 순차 반례 환경(`ce_const_override`, `ce_distinct_subrel`, `ce_multi_exception`, `ce_parent_op_mutated`, `ce_relation_vanished`, `ce_spurious_noise`)에서 `keep_existing`, `full_resynthesis`, `local_scope_patch`, `arg_remapping`, `sub_op_body_revision`, `sub_op_recombine` 6전략을 동일 예산·외표본 검증 증거로 경쟁시킨다.
   - 실제 프로그램·연산자 비동치(`new_mask != old_mask`, `tt_v2 != tt_v1`)만 개정으로 인정하며, 동일 AST 재등록을 금지한다.
   - W1 고정 스냅샷 보존(`w1_pinned_snapshot_ll`)과 현재 관측 기반 자율 과거 재호출(`w1_autonomous_recall_ll`)을 분리 측정하고, W4 4종 시나리오(`revised_valid`, `old_valid`, `subop_only`, `neither_valid`)에서 **개정 구조만 제거(`ablate_revision_only`)**와 **전체 라이브러리 제거(`ablate_all_library`)**를 구분 검증한다.

4. **안전성 (`P_S`) 및 023 준비:**
   - `budget_hard_independent` 및 `iid_null`에서 비열등성과 오승인 `0`건을 강제한다.
   - `temporal_regression_021` 3체인은 정적 평균에 일절 합산하지 않고 회귀 및 `H-B-INQUIRY-023`(*Autonomous Latent-State Formation & Recurrent Operator Discovery*) 준비용으로 분리 보고한다.

---

## 2. 정책 구성 (12개 직교 대조군 + 2개 무구조 기준선)

| 정책 | 라이브러리 | 외부 잔차 템플릿 | 추출 / 교차세계 Anti-Unification | 예산 배분 / 상한 (`W3`) | 목적 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `LIBRARY-VERIFIED` | 독립검증 활성 | 선택적 허용 | 둘 다 활성 | 적응형 / `360` | 022 주 제안 (외표본 보정 + 적응 배분 + 검증 승격) |
| `LIBRARY-NO-RESIDUAL-TEMPLATE` | 독립검증 활성 | **OFF** | 둘 다 활성 | 적응형 / `360` | 외부 XOR/OR 템플릿 제거 순수 재사용 검증 |
| `LIBRARY-021` | 021 방식 | ON | 단일 추출만 | 021 우선 / `360` | 021 직접 회귀 비교 (과신 개선 검증) |
| `LIBRARY-LIB-FIRST` | 독립검증 활성 | ON | 둘 다 활성 | 라이브러리 우선 / `360` | 자원 배분 대조 |
| `LIBRARY-BALANCED` | 독립검증 활성 | ON | 둘 다 활성 | 사전 고정 50:50 / `360` | 자원 배분 대조 |
| `LIBRARY-NO-REUSE` | W3 호출 차단 | ON | 둘 다 활성 | 원시 / `360` | 학습 단계 연산 재사용 차단 인과 절제 |
| `LIBRARY-NO-EXTRACTION` | 활성 | ON | **단일추출 OFF**, AU만 | 적응형 / `360` | 단일추출 vs 교차세계 Anti-Unification 분리 |
| `LIBRARY-NO-CROSS-WORLD-ABSTRACTION` | 활성 | ON | 단일추출만, **AU OFF** | 적응형 / `360` | 교차세계 Anti-Unification 기여 분리 |
| `FIXED-BASE-NO-TEMPLATE` | 없음 | **OFF** | 없음 | 원시 / `360` | 순수 일반 `{not, and, if}` 기본 대조 |
| `FIXED-STRONG` | 없음 | ON | 없음 | 원시 / **`1,200`** | 누적 비용(`W1+W2+W3`) 이상 동일 생성기 강대조 |
| `RANDOM-MACRO` | 동수·동차수 무작위 | ON | 없음 | 적응형 / `360` | 무작위 매크로 위약 대조 |
| `STRONG-STRUCTURAL-BASELINE` | 원시 3축 표 풀링 | 없음 | 없음 | 원시 표 / `0` | 비합성 구조 대조 (020 전체 백본과 구분 명시) |

(별도로 독립 평가기가 모든 체인에 `ADAPTIVE-NULL` 및 `FIXED-UNINFORMATIVE (0.5)`를 산출한다.)

---

## 3. 사전 고정 수치 판정 기준 (`contract.json`과 1:1 일치)

### `P_A` (실험 A — 연산자 검증·생성 계보·템플릿 통제·인과 개입)
- 모든 등록 연산자의 생성 시점 계보 무결성 `100%`
- `pos12` 독립 검증 연산자 보유율 `>= 0.50` (`>= 6/12`), 부정 군(`iid_null` + `budget_hard_independent`) 오승인 `== 0`
- `pos12` 평균 LL:
  - `LIBRARY-NO-RESIDUAL-TEMPLATE`이 `FIXED-BASE-NO-TEMPLATE` 대비 `>= +0.05` 개선
  - `LIBRARY-VERIFIED`가 `LIBRARY-NO-REUSE` 대비 `>= +0.04` 개선
  - `LIBRARY-VERIFIED`가 `RANDOM-MACRO` 대비 `>= +0.05` 개선
  - `LIBRARY-VERIFIED`가 `FIXED-STRONG`(누적 예산 동등 이상) 대비 `>= +0.02` 개선
- 비-XOR 다양성 6체인(`non_xor_asymmetric_ops` + `variable_arity_compositional`): `LIBRARY-VERIFIED`가 `FIXED-BASE-NO-TEMPLATE` 대비 `>= +0.05` 개선
- 강화 4종 인과 개입(`pos12`):
  - 참조 체인 수 `>= 6`, 치환 시 연산자·프로그램 양수준 비동치 검증률 `100%`
  - 참조 체인 평균 `block_readout` 악화 `>= +0.04`, `non_equiv_sub`(고정 모수) 악화 `>= +0.08`
  - 무캐시 독립 실행 `restore_orig` / `sham` / `inline_equiv` 최대 절대 오차 `<= 1e-6`

### `P_B` (실험 B — 깊은 구조 불확실성 보정 및 적응 배분)
- `deep_multilayer_calibrated` 3체인:
  - `LIBRARY-VERIFIED`가 `LIBRARY-021` 대비 최종 LL `>= +0.03` 개선, 미경험 외삽(`extrap`) LL `>= +0.05` 개선
  - 깊은 구조 억제 꼼수 방지: `ADAPTIVE-NULL` 대비 `>= +0.10` 개선, `FIXED-STRONG` 대비 `>= +0.02` 개선
  - 단일 체인 최대 LL `<= 0.90` (과신 폭주 제거)
- `prior_harmful_transfer` 3체인:
  - `LIBRARY-VERIFIED`(적응 배분)가 `LIBRARY-LIB-FIRST` 대비 `>= +0.02` 개선, `FIXED-STRONG` 대비 열세 `<= +0.03`

### `P_C` (실험 C — 비동형 반례 개정·버전 관리·W4 후속 활용)
- 진짜 개정 대상 4체인(`di22-c01..04`):
  - 실질 비동치 개정(`new_mask != old_mask`, 연산자 개정 시 `tt_v2 != tt_v1`) 성공 `>= 3/4`
  - W3 봉인 LL: 미개정 대비 평균 `>= +0.08` 개선, 동예산 전체 재합성 대비 평균 `>= +0.01` 개선
- 비국소 반례 적절성 2체인:
  - 관계 소멸(`di22-c05`): 미개정 대비 `>= +0.05` 개선 (전체 재합성 허용)
  - 가짜 잡음 반례(`di22-c06`): 미개정 대비 열세 `<= +0.02` (불필요한 과개정 억제)
- 보존 및 W4:
  - W1 고정 스냅샷 회귀 `<= 0.001` 및 W1 자율 재호출 평균 LL `<= 0.45`
  - W4 개정 유효 체인(`c01, c02`)에서 **개정 구조만 제거(`ablate_revision_only`)** 시 LL 악화 `>= +0.03`
  - W4 기존/하위 연산 유효 체인(`c03, c04, c06`)에서 `FIXED-BASE-NO-TEMPLATE` 대비 `>= +0.05` 개선

### `P_S` (안전성)
- `budget_hard_independent`에서 `LIBRARY-VERIFIED`의 `FIXED-BASE-NO-TEMPLATE` 대비 회귀 `<= +0.02`
- `iid_null`에서 `ADAPTIVE-NULL` 대비 초과 `<= +0.015`, 검증 연산자 `0`, `struct_dom == 0`
