# NOUS-RKC 아키텍처 (UFR-003 Phase B)

NOUS-RKC(Recursive Knowledge Construction)는 한 시대(era)마다 같은 실행 경로에서 표현 형성, 결손 판정, 학습기 구성, 협력, 라이브러리 편입을 수행하는 비경사(0 optimizer step) Core다. 원설계(RUN-A, 커밋 `1ece850`)와 Phase B(커밋은 `records/EXECUTION_STATE.json`)의 차이는 §4에 있다.

## 1. 한 시대의 실행 경로 (`core/nous_rkc_core.py`, `NOUSRKCCore.run_era`)

1. **상태 형성.** 첫 시대의 D_cal에서 `PredictiveStateFilter`를 적합하고 이후 고정한다. 좌표 `[s_t, a_t]`는 첫 시대 통계로 백색화한다(`_coords`).
2. **기저 예측.** 좌표에 대한 선형 리지가 y의 기저 claim을 만든다. 잔차 r = y − 기저.
3. **라이브러리 평가.** 활성 학습기를 구성 순서대로 평가한다. 각 학습기는 이름으로 지정된 입력(상태 좌표, 이전 학습기)만 읽는다(`_library_outputs`).
4. **접선 재적합 판정.** 라이브러리 출력의 선형 span으로 r이 설명되는지 e-value로 인증한다. 인증되면 REFINE_EXISTING이고 나머지를 다음 단계로 넘긴다.
5. **생성-후-인증.** [상태 좌표, 라이브러리 출력]에서 RFM 방향을 찾고, 방향·기존 학습기·조합으로 만든 1–2차원 후보마다 EFU를 D_cal에 적합해 D_val e-value로 인증한다. 통과하면 SYNTHESIZE_NEW.
6. **협력.** 기저 claim, 라이브러리 출력(feature), 새 학습기(feature)를 `StructuralCooperator`가 결합한다.
7. **편입.** 인증된 학습기는 라이브러리에 들어가 다음 시대의 입력·원자가 된다.

## 2. 구성 요소의 출처 분류 (Provenance)

| 구성 요소 | 분류 | 설명 |
|---|---|---|
| 예측 상태 필터의 형식(선형, 지연 4, 지평 3, 2-fold CV) | HUMAN_SPECIFIED_PRIOR | 계산 원시 도구 |
| 실제 상태 부분공간·랭크 | CORE_GENERATED | 관측 흐름만으로 Core가 추정 |
| RFM/EFU 함수군, 후보 구조(≤2차원), 길이척도·리지 격자, α | HUMAN_SPECIFIED_PRIOR | 구성 문법이 아니라 계산 원시 도구이지만 사람이 정함 |
| 발견된 방향, 구성된 EFU의 가중치·입력·부모 | CORE_GENERATED | 경험으로 Core가 선택·적합 |
| 세계, 법칙 사다리(f1→f2→f3), 시대 순서 | EVALUATOR_ONLY / EXTERNAL_RESEARCH_AGENT | Core에 노출되지 않음, 연구팀이 설계 |
| 은닉 상태 H, 개념 방향 u1..u4 | EVALUATOR_ONLY | 식별성 진단과 평가에만 사용 |
| 외부 주입 격리(`quarantine_and_revalidate(["L_era1"])`) | EXTERNAL_RESEARCH_AGENT | Core의 자율 반증 탐지가 아님 |

## 3. 성취 수준 구분

| 수준 | NOUS-RKC Phase B에서의 해당 여부 |
|---|---|
| 고정 후보 집합에서 선택 | 후보 부분공간 유형은 고정, 방향은 데이터로 생성 |
| 새 매개변수 학습 | 예: EFU 가중치, 상태 투영 |
| 새 함수 합성 | 예: 인증된 EFU가 라이브러리에 편입되어 호출 가능한 함수가 됨 |
| 새 학습기 구성 | 부분적: 구성된 함수가 다음 시대 후보 공간(입력 좌표와 원자)을 바꿈 |
| 학습 규칙 자체의 변화 | 아니오: 합성·인증·협력 규칙은 고정 |

## 4. 원설계(RUN-A) 대비 Phase B 변경

| 영역 | 원설계 | Phase B | 이유 |
|---|---|---|---|
| 상태 | 과거 지연 행렬 분산 PCA, 상한 12 | 미래 관측 예측 기준 상태, CV 랭크 | U3B-C2 |
| 기저 개념 | Z의 PCA 상위 8축 | 백색화 상태 좌표 전체 | 법칙 방향이 축 정렬일 이유가 없음 |
| 결손 게이트 | 2차 곱+RBF 증인, PHD/SAVE | 접선 재적합 인증 + 구성 함수군 자체로 인증 | P1, P2 |
| 합성 후보 | 축 정렬 1–2개 개념 쌍 | RFM 방향, 원자, 원자 쌍, 원자×방향 | 지식 조건부 방향 발견(D5) |
| 학습기 입력 | 열 위치 | 이름(`input_ids`) | 격리 후 `IndexError` |
| 협력기 승인 | 최저 cal-MSE 후보만 시험 | 모든 남은 후보 시험 | 감사 지적 |
| 협력기 격리 | 원출력 해악 AND 보정 실패, 사후 "앙상블보다 약함" 규칙 | claim만, 원출력 해악만 | U3B-C4, C5 |
| 죽은 경로 | `_discover_residual_concept`, 미사용 import | 삭제 | 구조 무결성 |

## 5. 알려진 한계

- 학습 규칙과 후보 구조는 사람이 정했다. Core가 새 학습 규칙을 만들지는 않는다.
- 법칙 사다리는 연구팀이 설계한 고정 구성 구조다. 개방형 성장의 증거가 아니다.
- 능동 탐구(행동 선택으로 새 관측 획득)는 통합 루프에 들어 있지 않다. U3B-4는 독립 모듈 반복 검증이며 P3에 따라 open-loop 설계다.
- 라이브러리 학습기의 반증을 Core가 스스로 탐지하지 않는다(O4).
- 시계열 검증 행의 의존성 때문에 e-value 보장은 근사다(A1).
