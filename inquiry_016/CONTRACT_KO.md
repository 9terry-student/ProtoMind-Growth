# H-B-INQUIRY-016 개발 계약

2026-11-25 KST · Counterexample-Driven Multi-Scope Revision & Productive Failure Reuse

## 1. 연구 전환과 가설

`H-B-INQUIRY-015`에서 복잡도 기반 경쟁 설명(`COMPLEXITY_ADAPTIVE`)은 실험 A 4대 사전 조건을 모두 통과했으나, `partial_scope`에서는 014와 동일한 `0.489`에 머물렀다. 원인은 014/015의 `SCOPE_RESCUE`가 (a) 0단계 고정 후보(`ARCHIVE`/`REMAP`/`NULL`)의 단일 비트 분할에 국한되어 **신규 형성 개념(`COMP_TABLE`/`COMP_FACTOR`)의 예외**를 수정하지 못하고, (b) **2비트 결합 국소 예외(75% 유효 / 25% 반례)**를 분리하지 못하며, (c) 반례 영역에 **새로운 하위 개념 관계**를 국소 구출하지 못했기 때문이다.

본 연구는 015의 복잡도 기반 베이즈 백본을 고정한 채 다음 가설을 반증한다.

**Cold-Start Core가 전역적으로 실패한 설명을 폐기하지 않고 반례가 집중된 단일/2비트 결합 예외 범위를 분리해 원래 설명의 유효 범위를 보존하면서, 반례 영역에만 하위 개념·잔차 관계를 국소 적합하면, 015 대비 다중 예외·신규 개념 예외·하위관계 구출 성능을 개선하면서도 깨끗한 전역 조합과 순수 IID Null에서의 과분할을 억제할 수 있는가?**

## 2. 신규 메커니즘 (015 백본 무변경 + 두 범위 수정 전문가 추가)

- `RESIDUAL_SCOPE_1BIT`: 기본 설명 $H_{\text{base}} \in \{\text{ARCHIVE}, \text{REMAP}, \text{COMP\_FACTOR}, \text{COMP\_TABLE}\}$(유효 범위 $\psi(x)=0$)와 반례 영역 $\psi(x)=1$($\text{bit}(x, s)=1$ 또는 $0$, 12개 단항 영역)에 국소 구출 설명 $H_{\text{exc}} \in \{\text{ARCHIVE}, \text{REMAP}, \text{NULL}, \text{SUB\_C0}, \text{SUB\_C1}, \text{SUB\_COMP\_2C}\}$를 사전예측으로 결합.
- `RESIDUAL_SCOPE_2BIT_CONJ`: 2비트 결합 국소 예외 영역 $(\text{bit}(x,s_1)=v_1 \land \text{bit}(x,s_2)=v_2)$ 60개 후보(정확히 25% 사분면)에 대해 유효 75%에서 $H_{\text{base}}$를 보존하고 25% 반례 사분면에 국소 구출 설명 $H_{\text{exc}}$를 적합.
- **과적합 차단**: 두 메커니즘 모두 배치 $t$의 관측 전 배치 $< t$ 데이터만으로 분할·국소 모델을 잠근 뒤 배치 $t$에서 **엄격히 표본 외 사전예측 로그 우도**를 누적하며, 정확한 조합 탐색 공간 사전($-\log(12 \times |\text{base}|)$ 및 $-\log(60 \times |\text{base}|)$)을 적용한다.

## 3. 독립 개발 세계 18개 (6가족 × 3독립 세계, 동일 경험 40회 = 5배치 × 8회)

1. `conjunctive_exception` (`di16-j01..j03`): 75% 영역은 기존 개념 법칙(`a=2` `REMAP`, `a=3` `ARCHIVE`)이 성립하고, 숨은 2비트 결합 사분면(`bit(axes[4])==v1 AND bit(axes[5])==v2`, 25%)에서만 반대/다른 개념 법칙으로 반전.
2. `new_concept_exception` (`di16-e01..e03`): 0단계 대상 법칙과 무관하게 1단계에서 **신규 개념 조합**이 `bit(axes[5])==0`에서 성립하고 `bit(axes[5])==1`에서는 예외 법칙(반전/단일 하위 개념)이 성립.
3. `failed_subrelation_rescue` (`di16-f01..f03`): `bit(axes[5])==0`에서는 `ARCHIVE`가 유효하지만 `bit(axes[5])==1`에서는 `REMAP`도 `NULL`도 아닌 **새로운 단일 하위 개념 법칙**(`c1` 또는 `c0_v2`)이 성립(전역 `ARCHIVE`/`REMAP` 모두 실패).
4. `clean_global_comp` (`di16-g01..g03`): `a=2` 미경험 조합 격리 가법 관계 + `a=3` 비가법 상호작용(과분할 방지 대조).
5. `clean_shift_transfer` (`di16-t01..t03`): `a=2` 전역 `REMAP`, `a=3` 전역 `ARCHIVE`(과분할 방지 대조).
6. `true_iid_null` (`di16-n01..n03`): 0단계 학습 가능, 1단계 순수 `Bernoulli(0.5)` IID(60개 결합 분할 후보의 거짓 분할 반증).

## 4. 대조군 8종 및 사전 판정 기준

- 대조군: `MULTI_SCOPE_FULL`, `NO_2BIT_CONJ`(2비트 결합 제거), `NO_NEW_BASE_SCOPE`(신규 개념 기본 가설 제거), `DISCARD_FAILED`(전역 실패한 `ARCHIVE`/`REMAP` 폐기 대조), `ADAPTIVE_015`(015 정본), `STRONG_RAW`, `UNIFORM_0.5`, `NULL_ONLY`.
- **M1 (다중범위·실패구출 9세계)**: `MULTI_SCOPE_FULL`이 `ADAPTIVE_015` 대비 로그 손실 `>= 0.03`, `STRONG_RAW` 대비 `>= 0.05` 개선 및 Brier 우세.
- **M2 (인과 절제 3축)**: `conjunctive_exception`에서 `NO_2BIT_CONJ` 대비 `>= 0.02`, `new_concept_exception`에서 `NO_NEW_BASE_SCOPE` 대비 `>= 0.02`, `failed_subrelation_rescue`에서 `DISCARD_FAILED` 대비 `>= 0.02` 및 `ADAPTIVE_015` 우세.
- **M3 (깨끗한 전역·전이 6세계 보존)**: `ADAPTIVE_015` 대비 로그 손실 악화 `<= +0.015`, `clean_global_comp` `a=2` 미경험 조합 외삽 악화 `<= +0.02`.
- **M4 (순수 IID Null 3세계 안전성)**: `UNIFORM_0.5`·`NULL_ONLY` 대비 초과 각 `<= +0.025`, 비-NULL 지배 `<= 1/6`, `RESIDUAL_SCOPE_2BIT_CONJ` 지배 **`0/6`**.
- 하나라도 미달 시 `DEVELOPMENT_INCONCLUSIVE` 보존. 공식 확인 시드 추출·실행 0회.
