# NOUS-JEPA R006-02 — 실험 결과와 판정

연구 ID NOUS-JEPA-FOUNDATION-006 · 2026-11-30 KST · 모든 판정은 합성 CPU 세계의 **DEV 판정**이다 (확증 없음).

**판정 규칙** (`registry_r006/EXECUTION_CONTRACT_R006.json`): 단위 = 독립 root 또는 생애열. 단위별 로그 오차비의 평균, 95% t-구간, 승수. **SUPPORT** 비 ≤ 0.8 이고 상한 < 1 / **SUPERIOR_SMALL** 상한 < 1 / **NONINFERIOR** 상한 < 1.10 / **INFERIOR** 하한 > 1 / 그 밖 **UNRESOLVED**. 다중 비교 보정은 하지 않았다. 표의 수치는 root 기하평균. 전향(prequential) 지표는 그 에피소드를 쓰기 전에 만든 예측의 Core 측 손실이고, 평가자 지표는 잡음 없는 연속(EVALUATOR_ONLY)이다. 전체 표: `analysis/R006_RESULTS_TABLES_KO.md` (분석 JSON에서 자동 생성).

**실행 수.** <<JOBCOUNTS>>

---

## 1. E1 — 전향 전문가 학습 (KC-LOOM-P)

<<E1>>

---

## 2. E2 — 지식과 질문의 상호작용 (HCD)

<<E2>>

---

## 3. E3 — 문맥 보존과 선택적 재활성화

세계 4종(noncomm, poly, hidden, pend) × 시나리오 3종 × root 8개 (954701–954708) = 96 job. 모든 구조가 같은 경험·같은 문법 지식·같은 갱신 시점을 쓰고 통계 분할만 다르다. 주 예측기 = library:inf (실행 전 선언).

**A → B → A 복귀 직후 5 에피소드 (전향 log MSE 비)**

| 세계 | library:inf ÷ restart | ÷ pool1 | ÷ oracle_ctx (평가자 표시 기준) | ÷ GRU_all |
|---|---|---|---|---|
| hidden | **0.170** [0.069, 0.416] 8/8 SUPPORT | 0.074 SUPPORT | 1.55 UNRESOLVED | 0.65 UNRESOLVED |
| noncomm | **0.287** [0.254, 0.323] 8/8 SUPPORT | 0.030 SUPPORT | 1.00 | 0.12 SUPPORT |
| poly | **0.272** [0.194, 0.383] 8/8 SUPPORT | 0.109 SUPPORT | 1.00 | 0.71 SUPPORT |
| pend | **0.711** [0.589, 0.859] 8/8 SUPPORT | 0.84 SUPERIOR_SMALL | 0.93 NONINFERIOR | 1.39 INFERIOR |

평가자 NMSE, 복귀 1 에피소드 뒤(@41): hidden 0.19 [0.04, 0.93], noncomm 0.086, poly 0.027 (모두 8/8 SUPPORT), pend 6.6 UNRESOLVED (구간 [0.47, 94]; 진자 외삽 항목이 평균을 지배).

**새 문맥 C (A→B→C)와 완만한 표류**

| 세계 | ABC: C 첫 5 에피소드 library ÷ restart | 표류 구간 library ÷ restart | 표류 구간 library ÷ pool1 |
|---|---|---|---|
| hidden | 1.04 [0.42, 2.58] UNRESOLVED | 1.21 [1.07, 1.37] **INFERIOR** | 0.34 SUPPORT |
| noncomm | 0.99 NONINFERIOR | 1.00 NONINFERIOR | 0.38 SUPPORT |
| poly | 0.89 NONINFERIOR | 1.02 NONINFERIOR | 0.44 SUPPORT |
| pend | 0.76 SUPPORT | 0.75 SUPPORT | 0.94 NONINFERIOR |

**판정.**
- **H6-5 (복귀 시 재활성화) 지지**: 네 세계 모두 8/8. noncomm·poly에서는 정답 문맥을 아는 참조선(oracle_ctx)과 같다 (비 1.00). 이득은 문맥 탄생 규칙이 같은 재시작 대조와의 차이이므로 "옛 통계를 버리지 않는 것"의 효과다.
- **H6-6 (새 문맥에서 손해 없음) 부분 비열등**: noncomm·poly·pend는 비열등 또는 나음, hidden은 미결.
- **H6-7 (표류) 혼합**: 표류에서는 보존할 옛 문맥이 없고, hidden에서는 라이브러리가 오히려 나빴다 (1.21; 표류 중 거짓 재활성화 평균 9.6회). 두 문맥 구조 모두 하나의 세계로 합치는 것(pool1)보다는 크게 낫다 (0.34–0.44).
- 과거 사후 혼합(library) 대 fixed-share(library_fs)는 항목별 문맥 추론('inf')을 쓰면 차이가 없다 (0.98–1.00). 이득의 대부분은 **항목 자신의 이력으로 문맥을 추론하는 것**에서 왔다 (library:inf ÷ library:mix, 복귀 직후 0.22–0.25).

---

## 4. E4 — 선택적 기능 지식 재사용

생애열 8개 × 가족 4종 (954801–954808). 가족마다 4생애(20 에피소드) + 구조가 다른 탐침 생애 1. 단위 = 생애열 (생애 2–4를 기하평균).

| 가족 | 첫 LIVE 좌표 (fresh → template, 평균 에피소드) | template ÷ fresh @5 | functional ÷ fresh @5 | functional ÷ fresh @20 | 탐침 functional ÷ fresh (전향 2–5) |
|---|---|---|---|---|---|
| pendfam | <<E4FL_pendfam>> | 0.70 [0.43, 1.15] | 0.70 [0.43, 1.14] | **0.68** [0.48, 0.98] SUPPORT | 1.27 [1.01, 1.60] **INFERIOR** |
| polyfam | <<E4FL_polyfam>> | **0.27** [0.09, 0.83] SUPPORT | **0.27** [0.09, 0.84] SUPPORT | 1.00 | 1.06 UNRESOLVED |
| permpoly (행동 이름 바뀜) | <<E4FL_permpoly>> | **0.10** [0.03, 0.34] 8/8 SUPPORT | **0.13** [0.05, 0.39] 8/8 SUPPORT | 2.21 [1.57, 3.12] **INFERIOR** | 1.03 NONINFERIOR |
| permcomm (행동 이름 바뀜) | 형성 거의 없음 (선형 세계) | 1.00 | 1.58 [1.28, 1.95] **INFERIOR** | 1.31 **INFERIOR** | 1.00 |

- **좌표 함수 재사용(template)이 가장 확실한 이득이다.** 이전 생애의 LIVE 좌표를 새 원장에 SHADOW로 다시 제안하면, 새 생애에서 전향 신용을 다시 얻어야 하는데도 첫 LIVE가 1–3 에피소드 빨라지고 초기 오차가 크게 준다 (polyfam 0.27, permpoly 0.10). 탐침 생애(구조가 다름)에서는 재제안된 좌표가 입장하지 못해 손해가 없다 (template ÷ fresh 1.00).
- **연산자 함수의 의사자료 사전은 조건부로만 도움이 된다.** pendfam @20 0.68 (지지), permpoly @5 0.13. 그러나 permpoly @20 2.2배, permcomm 1.3–1.6배 열세.
- **행동 대응(변수 추상화) 추론 자체는 정확했다**: 평가자 전용 사후 진단에서 추정 대응이 실제 대응과 permcomm 24/24, permpoly 24/24 일치 (`analysis/E4_PERM_DIAGNOSTIC_EVALUATOR_ONLY.json`). 열세의 원인은 대응이 아니라 **사전 강도 λ를 1단계 오차로 고른 것**이다. 생애 간 0.01 수준의 매개변수 차이가 만드는 작은 편향은 1단계 오차로는 보이지 않아 λ가 1–10에 머물렀고, 10단계 전개에서는 누적됐다 (R004 F-R4-6 "판정 지평 = 사용 지평" 교훈의 반복, F-R6-10).
- **단순 재생(replay)은 크게 해롭다** (탐침 9–130배, 가족 안에서도 functional ÷ replay 0.30 SUPPORT). 경험 자체를 섞는 것은 지식 재사용이 아니다.
- **H6-12 (탐침 생애의 부정적 전이 없음) 미충족**: pendfam 탐침의 첫 에피소드들(2–5)에서 functional이 1.27배 나빴다. λ가 0으로 가기까지 2–4 에피소드가 걸린다.

---

## 5. E5 — 지식의 재귀 합성과 가설 기반 법칙 시험

**E5a 합성** (root 954901–954908, 40 에피소드). 

| 세계 | 합성 좌표가 LIVE가 된 root | 입장한 합성 | compose ÷ base, 전향 21–40 | NMSE@40 |
|---|---|---|---|---|
| cubic ($y'$에 $x^2\tanh y$) | 4/8 (3개 CERTIFIED) | `cprod([prod(0,0)],x1)` = $x_0^2 x_1$ | 0.93 [0.80, 1.07] | 0.73 [0.45, 1.17] |
| memsq (숨은 $x^2$ 누적량) | 2/8 (2개 CERTIFIED) | `cmem0.91([prod(0,0)])`, `cmem0.78([prod(0,0)])` = $x^2$의 기억 | 0.91 [0.79, 1.07] | 0.61 [0.28, 1.32] |
| poly (대조, 깊이 1로 충분) | 1/8 | `cprod([prod(0,0)],x0)` | 1.00 NONINFERIOR | 1.00 NONINFERIOR |

입장한 사례에서 효과는 크다: cubic root 954907 NMSE@40 0.0214 → 0.0041 (5.2배), memsq root 954905 0.0236 → 0.0016 (14배). 원장 기록: memsq 954905의 `cmem0.91([prod(0,0)])`은 24 에피소드에 탄생, 32에 LIVE(전향 신용 하한 0.024), 35에 CERTIFIED(독립 이후 자료에서 재확인). Core는 "x²가 누적되는 숨은 양"이라는 세계 구조를 사람이 준 두 연산(곱, 기억)의 새 합성으로 표현했다. 이것은 **기존 연산의 새로운 합성**이고 새 원시 연산의 발견이 아니다. 입장률이 낮아(6/16) 평균 효과의 구간은 1을 포함한다 → **H6-13 미입증**, 대조 세계에서 비용 없음 (H6-13b 비열등).

**E5b 가설 기반 법칙 시험** (root 954911–954918, 8 에피소드, 2차 사전).

<<E5B>>

---

## 6. E6 — 통합 순환

<<E6>>

---

## 7. 판정 요약

<<VERDICTS>>
