# NOUS-JEPA R004-07 — R005 최종 인계: KC-LOOM과 ASTRA·OMEGA 통합

연구 ID NOUS-JEPA-FOUNDATION-004 → 005 · 작성 2026-11-30 KST (FOUNDATION-004 최종 복구) · 출처 분류 `EXTERNAL_RESEARCH_AGENT`
상태: **설계 인계**. R005 학습·실험·시드 할당은 실행하지 않았다. 아래 R005 항목은 모두 제안이다.

## 1. 출발점 (재현 위치)

| 항목 | 값 |
|---|---|
| 브랜치 | `research/nous-jepa-f004-koopman-jepa-loom` (R003 커밋 `38fa83a` 계승, 공식 브랜치 미병합) |
| 복구 전 HEAD | `d712fcf78573e014f8ac9d7ce4359ccfbcf94a34` (복구 커밋은 이 위에 쌓임. 최종 해시는 증거 manifest) |
| 복구 원본 | `NOUS_JEPA_FOUNDATION_004_FULL.zip`, sha256 `412439d25678f9f49c915f5a02e5d467da568916fd3ae94dc58c36f3c4e2a29c` |
| 저장 | Drive `Claude outputs/FOUNDATION_004_KOOPMAN_JEPA_LOOM/`, GitHub `9terry-student/ProtoMind-Growth` 같은 이름의 브랜치 |
| 의존성 | Python 3.13, numpy 2.5 (B-4b 실행기 `exp_laws_b.py`는 scipy 필요). PyTorch 없음 |
| 실행 | `LOOM0_RUNS=<runs 폴더>`, 작업 폴더 `code/`, Windows에서는 `PYTHONUTF8=1` |
| 공식 상태 | 공식 등록부·브랜치·보호 시드 변경 0, 확증 판정 0 |

## 2. R005가 물려받는 증거 (모두 합성 CPU DEV)

### 2.1 물려받는 개발 결과와 그 강도

| 결과 | 강도 | 근거 |
|---|---|---|
| 학습 좌표 + 행동별 닫힌형 연산자가 LOOM의 비선형 한계를 메운다 | 진자·숨은 모드에서 6/6 root | R004-02 §1 |
| LOOM 지식 조건(F1+F5)이 맞는 세계에서 학습 모델을 개선하며 단계 수 효과가 아니다 | poly 6/6, hidden @20 6/6, 2배 단계 대조 3/3 | §2, §5 |
| 지식이 맞지 않는 영역(진자 외삽)에서는 상속 손해 | 6 root 중 대부분 | §2 |
| 이어 학습의 초기 가속 (같은 가족) | 6/6 생애열 | R004-03 §6 |
| 다른 구조에서 이어 학습의 부정적 전이 | @20 0/6 열 개선 | R004-03 §6.2 |
| 자기 자료에서 시험한 법칙 사영은 해를 내지 않았다 | 채택 13/13 개선, 거짓 법칙 채택 0/8 | R004-02 §4 |
| 지지 가드 | LOOM 발산을 줄였으나(진자 root 944501: 3687 → 0.447) F1 상속 문제는 해결하지 못함. G-pend 미충족(0.59 [0.13, 1.80]), root 2개는 다른 플랫폼 | R004-02 §6 |
| 후보 구조 C·D·JEPA 항·공통 생성자 | C·D는 진자에서 0.61·0.49(2/3 root)로 미확립, JEPA 항 효과 미확립, 공통 생성자 미지지(0/3). 기억 없는 구조는 hidden에서 GRU의 약 100–170배 | R004-02 §7 |

### 2.2 전제로 쓰면 안 되는 것

- 강한 재귀 기준선(ESN-400, GRU) 대비 **일반적 우위**: 확립되지 않았다.
- 후기(20 에피소드) 재사용 이득: 생애열 단위에서는 불확실하다 (J_warm t 구간 [0.73, 1.06], H_lib [0.34, 4.36]).
- 법칙 가지의 정밀도·안정성: 행동별 검정 통과 2/12, 새 root 3/6 학습 실패.
- 자기 자료 점추정 체계 선택: 분포 이동과 외삽 실패를 보지 못한다.
- 합성 일반화에서의 학습 재귀 좌표: 숨은 속도에서 GRU 대비 약하다.
- 공통 생성자(행동 연산자의 저랭크 족)를 이용한 미경험 행동 예측: 전제가 B-5에서 지지되지 않았다.
- 후보 C(국소 연산자)·D(비선형 잔차)의 우위: root 3개에서 확립되지 않았다. 채택하려면 R005에서 root 수를 늘려 다시 비교한다.

## 3. KC-LOOM: 만들 대상

**정의.** LOOM 체계와 학습 체계를 경쟁시키지 않고 하나의 좌표 원장과 하나의 행동별 충분통계 위에 올린 단일 체계.

```
Core 경험 (o_t, a_t)
   │
   ├─ 좌표 공급자 (CoordBlock): 문법 측정/기억 · 학습 인코더 z · 행동분해 재귀 h · 법칙 q
   │        각 블록 = sig, provenance, support(적용 범위), eval/step, step_ad
   ├─ 원장 (3상태): SHADOW → DEFER → LIVE → (CERTIFIED) / RETIRED
   │        판정 = 블록 탄생 이후 자료의 사용 지평 상대 신용
   ├─ 연산자 (OperatorStats, 행동별): G_a, B_a, n_a → K_a, G_a^{-1}
   ├─ 학습 순환: 결손 지식(LIVE)을 고정 좌표로 두고 새 좌표만 학습 (F1)
   ├─ 법칙: 후보 → 분산비 + 행동별 불변성 → 자기 자료 사영 시험
   └─ 행동 선택: 고정 → Info(x^T G_a^{-1} x), Yoked 대조
```

### 3.1 재사용할 코드와 새로 쓸 코드

| 부품 | 현재 위치 | R005에서 할 일 |
|---|---|---|
| 행동별 닫힌형 적합 | `code/loom0/core.py` `fit_ops`, `code/nous_h/model.py` `NousH.cf_operators` | 하나의 `OperatorStats(update, K, cov)`로 통합. 배치 해와 rank-1 갱신의 일치 검사를 먼저 |
| LOOM 문법·전향 입장 | `code/loom0/core.py` `LoomCore` | 원장 분리. 현재 이진 입장(≥ 2%)을 3상태로 |
| 학습 블록 입장 | `code/nous_h/loom_bridge.py` `LoomH`, `offer` | `CoordBlock` 인터페이스로 일반화 |
| F1 미분 가능 lift·지지 가드 | `code/nous_h/lift_ad.py` `LiftAD` (`set_guard`) | `support`를 블록 속성으로 옮기고 항상 기록 |
| 생애 실행기 | `code/nous_h/life.py` `run_life` | `system_select` 제거(원장으로 대체), 중단 규칙 구현 |
| 재사용 초기값 | `life.py` `_warm`, `scripts_r004/exp_reuse.py` | 이어 학습과 새 학습을 첫 순환에 함께 두고 탄생 이후 자료로 선택 |
| 법칙 | `code/nous_h/laws.py`, `scripts_r004/exp_laws_b.py` | 다중 시작, 불변 부분공간 제약 $K_a^\top w=w$ |
| 행동분해 재귀 | 없음 | 새로 작성: $h_{t+1}=\sigma(A_{a_t}h_t+Bx_t)$ + 기울기 검사 |

### 3.2 R005 첫 작업 (학습 전에 끝낼 것)

1. 실패 기록 D-1: 중단 규칙(잠재 붕괴 표시, 2순환 연속 입장 실패 중단, 비유한 기록)을 구현하고 원시 결과에 남긴다.
2. 실패 기록 D-2: gradient 경로 등록의 순환당 단계 상한과 실험별 단계 수를 한 문서에서 일치시킨다.
3. 모든 실행기가 모델 상태(`NousH.state()`)와 `RUN_META`(코드 해시, 환경, 시각)를 저장한다. R004 본 실험의 가중치는 남아 있지 않다.
4. 짝 비교 실행은 같은 플랫폼에서 돌린다 (R004 지지 가드는 root 2개가 다른 플랫폼).
5. 계약 검사: P0 (C1–C3) + LOOM_full 회귀를 자동 실행.

### 3.3 사전 등록할 가설 (초안)

| ID | 내용 | 비교군 | 판정 초안 |
|---|---|---|---|
| R5-H1 | KC-LOOM은 모든 개발 세계에서 R004의 LOOM 체계·학습 체계 중 나은 쪽에 비열등 | 두 R004 체계 | 비 상한 < 1.10 |
| R5-H2 | poly·hidden에서 그보다 우위 | 같음 + GRU, ESN-400 | 비 ≤ 0.8, 상한 < 1 |
| R5-H3 | 적용 범위가 있는 지식 조건은 진자 외삽 손해를 없앤다 | F1 가드 없음, J | 비 상한 < 1.10 vs J |
| R5-H4 | 행동분해 재귀는 편향 경험 합성에서 GRU에 비열등 | GRU, R004 학습 재귀 | H-L4 설계 재사용 |
| R5-H5 | 시험을 거친 재사용은 탐침 부정적 전이를 없애고 초기 이득을 유지 | J_none, J_warm | 탐침 상한 < 1.10, 초기 비 ≤ 0.8 |
| R5-H6 | Info 정책의 이득은 Yoked 대조 대비로도 남는다 | 균등, Yoked | 비 ≤ 0.8 |

- 통계 단위는 독립 root 또는 생애열이다. 재사용 실험은 생애열 수를 6보다 늘린다 (n = 6의 정확 검정 최소 p = 0.031).
- 시드: R004 할당(944001–946999) 밖에서 충돌 검사 후 **새로 할당**한다. R005 DEV·확증 시드는 아직 없다.

## 4. ASTRA·OMEGA 통합

상세 매핑은 R004-05. 요약하면 다섯 문제마다 인터페이스 하나를 정하고 자산을 구현 후보로 경쟁시킨다.

| 문제 | KC-LOOM 인터페이스 | 첫 이식 후보 | 경쟁 상대 | 통과 기준 초안 |
|---|---|---|---|---|
| P1 좌표 | `CoordBlock` | ASTRA A-8 LC-EBOF K2 | 학습 GRU 블록, LOOM-R | W2 유형 전향 신용 |
| P2 연산자 | `OperatorStats` | ASTRA A-2 온라인 RLS | R004 배치 능선 | 수치 일치 후 교체 |
| P3 입장 | 원장 | ASTRA NSKE 3상태, OMEGA O-3/O-11 | 이진 입장 | 경계 사례 오판 감소 |
| P4 법칙 | 승인·감시 | OMEGA O-5 Witness | 분산비 + Levene | 거짓 승인·검출 |
| P5 경험 | 정책 | OMEGA O-13 Info, O-12 변화 감지 | 균등, O-7 Yoked | 경험 비용 대비 오차 |

단계는 G-C0(어댑터·정보 경계) → G-C1(연산자 교차 검증) → G-C2(좌표 경쟁) → G-C3(원장) → G-C4(능동 정책)이다. G-C0·C1은 gradient 학습 없이 할 수 있다.

## 5. 사용자 승인이 필요한 것

| 승인 | 이유 |
|---|---|
| R005 착수와 범위 | R004의 G-B 승인은 R004에 한정해 등록됐다 |
| 공식 ASTRA·OMEGA 환경 읽기 전용 접근 | R004에서 공식 코드·환경을 실행하지 않았다 |
| 새 gradient 경로 등록 | 공식 `GRADIENT_OWNERSHIP_REGISTRY`의 `approved_new_training_paths`는 사용자 권한 |
| 새 DEV 시드 범위, 이후 확증 시드 | SEED_REGISTRY 규약 |

## 6. 보존 원칙

출처 분류(`CORE_GENERATED` / `EXTERNAL_RESEARCH_AGENT` / `HUMAN_SPECIFIED_PRIOR` / `EVALUATOR_ONLY`)를 유지한다. 평가자 정보는 학습·선택에 넣지 않는다. 실패 실행을 지우지 않는다. 기존 공식 판정(Golden, TAU-Z, v3.9, v4.0, NOUS_HPS)의 상태를 바꾸지 않는다.
