# NOUS-JEPA R004-05 — ASTRA·OMEGA 연구 자산 통합 인터페이스와 G-C 제안

연구 ID NOUS-JEPA-FOUNDATION-004 · 2026-11-29 KST · 출처 분류 `EXTERNAL_RESEARCH_AGENT`
근거 자료: R001 자산 지도(`NOUS_JEPA_02_ASTRA_OMEGA_RESEARCH_ASSET_MAP_KO.md`, Drive 로컬 동기화본), R003 코드·결과, R004 실험. 이번 연구에서 공식 ASTRA·OMEGA 코드나 환경은 실행하지 않았다. 아래의 자산 판정 상태는 원 기록을 옮긴 것이고 바꾸지 않았다.

## 1. 원칙: 블랙박스 연결이 아니라 같은 수학 문제의 재구성

R004에서 실제로 작동한 NOUS-LOOM-H의 부품은 다섯 개의 수학 문제로 정리된다. ASTRA·OMEGA 자산 대부분이 이 다섯 문제 중 하나의 다른 풀이다. 통합은 모듈을 이어 붙이는 것이 아니라, 문제별로 하나의 인터페이스를 정하고 풀이들을 그 인터페이스의 구현으로 경쟁시키는 방식으로 한다.

| 문제 | R004 구현 | ASTRA 자산 | OMEGA 자산 |
|---|---|---|---|
| P1 좌표 공급 | 문법 lift, 학습 인코더 $z_\theta$, 학습 재귀 $h_\theta$ | A-6 EBOF (증거 경사 기저), A-8 LC-EBOF K2 잠재 모드 필터 | O-15 RPI 재귀 상태 (λ 감쇠 슬롯), O-16 경계 없는 상태 출생 |
| P2 행동별 연산자 추정 | 행동별 능선 닫힌형 (LOOM, NousH cf 헤드) | A-2 FWL / 온라인 RLS, A-3 NIG BMA | O-14 행동별 함수 객체 (AFI), O-10 공유 부분공간 사전 |
| P3 지식 입장·신용 | 전향 입장 (탄생 이후 자료, 지평 정합), 체계 선택 | A-13 NSKE 3상태 판정, A-11 PDC/PBC, A-5 Parent-OFF | O-3 HOLD→PROVISIONAL→CERTIFIED, O-11 Guard·적용 범위, O-5 Witness |
| P4 법칙 | LAW-LIFT, TLX, LAW-SFA, LawSeeker, 법칙 사영 | A-9 법칙 맹목 인코더 불가능성 (원리) | O-5 Witness (법칙 표류 감시) |
| P5 경험 획득·문맥 | 고정 행동 정책 (R004 미구현), 결손 표 $d_t$ | A-12 효과 점수 | O-13 Info 질문, O-12 변화 감지, O-7 Yoked 대조, O-18 누적 비용 |

## 2. 문제별 인터페이스와 이식 방법

### 2.1 P2 — 행동별 연산자: 충분통계 인터페이스

R004의 닫힌형 헤드와 LOOM의 `fit_ops`는 행동별 충분통계 $G_a=\Psi_a^\top\Psi_a$, $B_a=\Psi_a^\top Y_a$만 있으면 된다.

```python
class OperatorStats:            # 행동 a별
    G: (d, d); B: (d, q); n: int
    def update(psi, y, a)       # rank-1: Sherman–Morrison (ASTRA A-2 온라인 RLS와 같은 대수)
    def K(ridge) -> (d, q)      # 사후 평균 (NIG 사전이면 A-3의 사후)
    def cov(ridge) -> (d, d)    # 사후 공분산 G_a^{-1} — P5 Info 질문에 바로 쓰임
```

- ASTRA A-2: 배치 능선과 $2.4\times10^{-16}$ 일치가 이미 확인된 온라인 갱신이다. LOOM·NousH의 닫힌형 적합을 스트리밍으로 바꾸는 구현이 된다.
- R004 F1의 FWL 분해(문서 01 §2.2)는 ASTRA의 잔차화와 같은 연산이다. 지식 조건 좌표 학습을 온라인으로 옮길 때 같은 코드가 쓰인다.
- OMEGA O-14의 교훈("affine 범위에서 함수 객체 = 평탄 행렬")은 R004에서도 유지된다. 행동 분해의 이득은 객체성이 아니라 **분포 이동 하 합성**에서 나온다 (R004-02 H-L4). 평탄 대조(행동을 입력으로 받는 단일 사상: GRU·ESN)는 계속 필수 비교군이다.

### 2.2 P1 — 좌표 공급자 인터페이스

```python
class CoordBlock:
    kind: "measurement" | "history"
    sig: str; provenance: CORE_GENERATED | HUMAN_SPECIFIED_PRIOR
    support: (lo, hi)                         # 적용 범위 (R004 지지 가드, OMEGA O-11)
    def eval(O) -> (T, k)                     # measurement
    def step(R, o_t, a_t) -> R                # history
    def step_ad(...)                          # 미분 가능 판 (F1 조건화에 필요)
    n_params: int
```

R004는 이 인터페이스로 문법 lift·학습 인코더·학습 GRU 블록을 같은 SHADOW → 전향 입장 경로에 태웠다. 다음 후보를 같은 경로로 시험한다.

- ASTRA A-8 LC-EBOF K2 잠재 모드 필터 → history 블록. 숨은 모드 세계에서 R004 학습 GRU 블록과 직접 경쟁시킨다 (R004 mode 세계는 ProtoMind W2 유형과 같은 구조다).
- OMEGA O-15 RPI 재귀 상태 → LOOM `mem` 가족과 수학적으로 같다 ($z_{t+1}=\lambda z_t+b^\top u$). 별도 이식 없이 λ 메뉴와 슬롯 수 규칙만 비교한다.
- ASTRA A-6 EBOF → measurement 블록 생성기. 기울기 원천이 다를 뿐(NIG 주변우도 vs 다단계 예측) R004 인코더와 같은 자리다. 오컴 항 $-\tfrac12\log\det$가 R003 병목 2(큰 블록 과적합)의 직접 해법 후보다.

### 2.3 P3 — 입장·신용: 3상태 원장

R004의 입장 규칙은 이진(개선 ≥ 2%면 LIVE)이다. 학습 블록에서 경계 사례가 많았다 (예: 개선 1.4%로 기각된 뒤 다음 순환에서 입장). 통합 제안은 다음과 같다.

| 상태 | 조건 | 근거 자산 |
|---|---|---|
| SHADOW | 생성됨, 탄생 이후 자료 부족 | R003/R004 |
| DEFER | 탄생 이후 자료의 상대 신용 구간이 0을 포함 | ASTRA NSKE `DEFER`, P11 |
| LIVE (PROVISIONAL) | 상대 신용 > 0, 적용 범위 기록 | NSKE `ACCEPT`, OMEGA O-3 |
| CERTIFIED | 독립 이후 자료와 Witness 서명 안정 | OMEGA O-3, O-5 |
| RETIRED | 반복 결과로 열세 | NSKE `REJECT_ABS` |

- 신용 통계: LOOM의 k단계 오차비 대신 NSKE의 통제변수 중심화 상대 credit $d'$를 쓴다. 학습 블록과 문법 후보에 같은 원장을 쓴다.
- 체계 선택(R004 §2의 LOOM 체계 vs 학습 체계)도 같은 원장의 두 항목으로 처리한다. R004에서는 최근 에피소드의 점추정으로 골랐고, 진자에서 외삽 실패를 보지 못했다 (R004-02). 적용 범위 정보를 원장에 함께 기록해야 하는 이유다.

### 2.4 P4 — 법칙: 승인·감시

- 후보 생성: LAW-SFA(임의 좌표), LawSeeker(법칙 가지), TLX(연산자). 
- 승인: R003의 분산비 문턱 0.05는 근사 법칙과 정확한 법칙을 구분하지 못했다 (R004-02 B-4: 2차 근사도 통과). 통합 시 ASTRA NSKE 방식의 **상대 타당성**(경쟁 법칙 대비 credit)으로 바꾼다. 정밀도 순위는 이미 R004 자료에서 일관적이었다.
- 감시: OMEGA O-5 Witness를 법칙 값에 적용해 표류를 감지한다. 법칙 사영의 채택은 R004처럼 자기 자료 시험으로 한다.
- ASTRA A-9 (법칙 맹목 인코더 불가능성)은 R004의 "예측과 법칙의 공동 표현이 둘 다 나빠졌다"는 결과와 같은 방향이다. 법칙 가지를 예측 인코더와 분리해 두는 설계를 유지한다.

### 2.5 P5 — 경험 획득과 문맥

R004는 행동 정책을 고정했다 (균등 또는 지속 0.9). 이것이 다음 단계의 가장 큰 공백이다.

- OMEGA O-13 Info: $\max_a x^\top G_a^{-1}x$. P2 인터페이스의 `cov`가 바로 제공한다. 합성 일반화(H-L4)는 행동 조합의 다양성에 달려 있으므로, 연산자 불확실성이 큰 행동·상태를 고르는 정책이 편향 경험의 손해를 줄이는지 직접 시험할 수 있다.
- OMEGA O-7 Yoked 대조를 필수로 둔다 (능동 정책의 이득이 경험 선택에서 오는지 분리).
- OMEGA O-12 변화 감지: R004 F2의 결손 표 $d_t$를 예측분산 정규화 탐지기에 넣어, 고정 일정(16/32/64) 대신 **결손이 커질 때 학습 순환을 연다**.
- OMEGA O-18 누적 비용: R004는 optimizer 단계와 CPU 시간을 기록했다. 생애 비용 $U_{\rm life}$ 계측에 그대로 넣는다.

R005 착수 순서, 재사용할 코드, 사전 등록 초안은 R004-07에 정리했다.

## 3. G-C 제안 (승인 요청, 실행하지 않음)

**목표.** NOUS-LOOM-H를 공식 ASTRA·OMEGA 환경(W1/W2 계열, OMEGA v4.x 세계)에 연결해, R004 합성 세계에서 얻은 세 가지 주장이 공식 환경에서도 성립하는지 개발 검증한다.

1. 학습 좌표 + 행동별 닫힌형 연산자가 강한 재귀 기준선 대비 같거나 낫다 (B-1·B-3).
2. 행동 분해가 편향 경험에서 미경험 행동 조합의 일반화를 지킨다 (H-L4).
3. 법칙 가지가 예측 표현과 분리된 좌표에서 보존량을 정밀하게 찾는다 (B-4).

**단계.**

| 단계 | 내용 | 산출물 |
|---|---|---|
| G-C0 | 공식 환경 어댑터 (관측·행동 스트림만 Core로, 평가자 분리), P0 검사 이식 | 어댑터 + 정보 경계 정적 검사 |
| G-C1 | P2 충분통계 인터페이스로 LOOM·NousH 닫힌형 적합을 ASTRA 온라인 RLS와 교차 검증 | 비트 수준 대조 |
| G-C2 | LC-EBOF K2 vs 학습 GRU 블록 vs LOOM-R 무작위 블록 (W2 유형) | 좌표 공급자 경쟁 |
| G-C3 | NSKE 3상태 원장으로 입장 규칙 교체, 체계 선택 포함 | 경계 사례 기록 |
| G-C4 | Info 능동 정책 + Yoked 대조, 결손 기반 학습 순환 | 경험 비용 대비 이득 |

**범위 밖.** 보호 시드, 봉인 확증, 공식 브랜치 병합, 공식 모델의 학습 경로 변경. 확증용 시드는 SEED_REGISTRY 규약에 따라 코드·계약 동결 후 새로 만든다.

**필요한 승인.** 공식 환경 읽기 전용 접근, 새 gradient 경로 등록(공식 `GRADIENT_OWNERSHIP_REGISTRY`의 `approved_new_training_paths`에 R004 경로 추가는 사용자 권한), 945xxx 이후 DEV 시드 범위.
