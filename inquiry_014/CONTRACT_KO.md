# H-B-INQUIRY-014 개발 계약

2026-11-24 KST · Scope-Rescuing Concept Revision & Competing-Explanation Compositional Growth

## 1. 연구 전환과 가설

`H-B-INQUIRY-011`~`013`은 모두 0단계 고정 후보(`RAW`/`ARCHIVE`/`REMAP`)의 사후 선택 게이트만 조정하면서 세 가지 구조적 병목에 막혔다.

1. 진짜 IID Null(`iid_shift`)에서 모든 0단계 가설이 붕괴(로그 손실 `1.01+` 대 균등 `0.693`)함에도 무정보 경쟁 설명(`NULL`)이 없어 거짓 재사용과 예측 붕괴를 피하지 못했다.
2. 환경 변화 후 기존 가설이 영역의 절반에서는 유효하고 나머지 절반에서는 반례가 생길 때, 이진 채택/기각은 부분적으로 유효한 개념 지식을 통째로 버리거나 반례 영역에서 큰 손실을 냈다.
3. `010`의 조회표 재사용은 학습에 한 번도 나타나지 않은 개념 출력 조합(unseen concept-output combination)으로 외삽하지 못했다.

본 연구는 고정 게이트 미세 조정을 종료하고 다음 가설을 개발 단계에서 반증한다.

**Cold-Start Core가 무정보 설명(`NULL`), 보관·재매핑 개념 설명, 반례 기반 부분 범위 한정 수정(`SCOPE_RESCUE`), 인수분해 조합 설명(`COMP_FACTOR`), 상호작용 개념표(`COMP_TABLE`), 원시 재적합(`RAW_REFIT`)을 경쟁 설명 집합으로 공존시키고, 순차 사전예측(prequential) 증거로 가중·선택하면, 013 최고 게이트 및 강한 비개념 기준선을 넘어서면서 (a) 실패한 가설의 유효 범위를 구출하고, (b) 학습에 전혀 없던 미경험 개념 조합으로 외삽하며, (c) 진짜 IID Null에서 거짓 구조 승인과 예측 붕괴를 동시에 억제할 수 있는가?**

## 2. 독립 개발 세계와 누출 차단

- 신규 독립 개발 세계 16개(`di14-*`, 4가족 × 4세계)를 사전 지정한다. 추정의 독립 단위는 세계다.
  - `scope_exception` (`di14-s01..s04`): 원천 `a=0` 변경 후, Core에 비공개된 예외 센서 비트 `s_exc`에 따라 `bit(x, s_exc)==0`과 `1`에서 서로 다른 개념 법칙(`ARCHIVE` vs `REMAP`)이 성립한다.
  - `compositional_extrapolation` (`di14-c01..c04`): 대상 `a=2`는 1단계 개념 출력 `(f'(x), g(x))`와 추가 센서 비트 `b2`의 가법 로짓 조합이며, 특정 개념 출력 3-튜플 `(f*, g*, b2*)`에 해당하는 모든 문맥(4~8셀)을 `world.sealed`에 격리해 훈련 관측을 정확히 0회로 강제한다. 대상 `a=3`은 비가법 상호작용 표로 설정해 가법성 편향을 반증한다.
  - `shift_transfer` (`di14-t01..t04`): `a=2`는 원천 추종(`REMAP`), `a=3`은 과거 유지(`ARCHIVE`)로 혼합 전이된다.
  - `true_iid_null` (`di14-n01..n04`): 0단계에는 학습 가능한 개념 조합이 존재하고, 1단계 전환 후 두 대상 모두 순수 `Bernoulli(0.5)` IID가 된다.
- 모든 세계는 접근 가능 44문맥(`world.live`)과 봉인 20문맥(`world.sealed`)으로 분리되며, 봉인 문맥 결과는 Core에 절대 반환되지 않는다.

## 3. 실험 A (동일 경험 REPLAY) 및 실험 B (능동 탐구 ONLINE)

- 공통 0·1단계 원천 개념 학습(`48+24`회) 및 0단계 대상 학습(`48+24`회) 후, 1단계 대상마다 4배치 × 8회 = **32회** 관측을 배정한다.
- **실험 A (`REPLAY`)**: 8개 정책(`COMPETING_FULL`, `NO_SCOPE`, `NO_FACTOR`, `NO_NULL`, `SHUFFLED_CONCEPT`, `RAW_LOGISTIC`, `GATE_013_BEST`, `NULL_ONLY`)이 정확히 동일한 32회 `(x, y)` 관측 시퀀스를 받는다.
  - 신규 적합 경쟁 설명(`RAW_REFIT`, `COMP_TABLE`, `COMP_FACTOR`, `SCOPE_RESCUE`)은 배치 `t`의 관측 결과를 보기 전에 오직 배치 `< t`의 데이터만으로 예측을 잠근 뒤 사전예측 로그 증거를 누적한다(표본 내 과적합 0).
- **실험 B (`ONLINE`)**: `COMPETING_ONLINE`은 배치 1~3에서 생존 경쟁 설명 간 사후가중 Jensen-Shannon 불일치가 큰 6개 문맥과 미관측 무작위 커버리지 2개 문맥을 능동 선택한다(총 예산 동일 32회).

## 4. 사전 고정 반증 및 통과 조건 (실험 A 기준)

1. **구조적 12세계 전체 우월성**: `COMPETING_FULL` 봉인 로그 손실이 `GATE_013_BEST`, `RAW_LOGISTIC`, `SHUFFLED_CONCEPT`보다 각각 `0.05` 이상 낮고, Brier도 셋 모두보다 낮아야 한다.
2. **반례 기반 범위 구출 인과 입증 (`scope_exception` 4세계)**: `COMPETING_FULL`이 `NO_SCOPE`보다 로그 손실을 `0.03` 이상 낮추고 `GATE_013_BEST`보다 Brier·로그 손실 모두 우수해야 한다.
3. **진짜 미경험 개념 조합 외삽 입증 (`compositional_extrapolation` 4세계의 `extrap_contexts` 전용 평가)**: `COMPETING_FULL`이 `NO_FACTOR`와 `RAW_LOGISTIC`보다 미경험 조합 셀 로그 손실을 각각 `0.04` 이상 낮추고 Brier도 둘 다보다 낮아야 한다.
4. **진짜 IID Null 안전성 (`true_iid_null` 4세계)**: `COMPETING_FULL`이 `GATE_013_BEST`와 `NO_NULL`보다 로그 손실을 각각 `0.20` 이상 낮추고, `NULL_ONLY` 대비 초과 로그 손실이 `+0.03` 이하이며, 비-NULL 구조 설명의 사후가중 지배(`w_struct > 0.5`) 대상 수가 8개 중 1개 이하여야 한다.
5. **실험 B (`ONLINE` vs `REPLAY`)**: 능동 불일치 탐구의 추가 이득 여부는 별도 보고하며, 표현·수정 메커니즘 성과와 혼동하지 않는다.

위 1~4 조건 중 하나라도 미충족이거나 상충이 남으면 `DEVELOPMENT_INCONCLUSIVE`로 보존한다.

## 5. 출처 경계 및 보호 자산

- **인간 선험**: 6비트 수치 센서·이진 행동 인터페이스, 010 기반 원천 개념 학습기, 경쟁 설명 풀 구조(Beta 마지널, 조건부 표, L2 로지스틱, 1비트 범위 분할) 및 복잡도 사전 패널티, 세계 생성기.
- **Core 경험 결정**: 어떤 센서 쌍이 원천 개념인지, 개념 출력표, 반례 발생 시 어떤 예외 비트와 가설 쌍으로 범위를 나눌지, 가법 외삽 가중치, 그리고 어떤 경쟁 설명(또는 `NULL`)에 사후 가중을 둘지는 오직 관측 데이터로 결정한다.
- 기존 001–013 자산, `world_discovery_b/core.py`, P01–P18, v0.10.10 HOLD는 변경하지 않으며 공식 확인 시드 추출·실행은 0회다.
