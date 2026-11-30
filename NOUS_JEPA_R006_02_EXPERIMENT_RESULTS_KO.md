# NOUS-JEPA R006-02 — 실험 결과와 판정

연구 ID NOUS-JEPA-FOUNDATION-006 · 2026-11-30 KST · 모든 판정은 합성 CPU 세계의 **DEV 판정**이다 (확증 없음).

**판정 규칙** (`registry_r006/EXECUTION_CONTRACT_R006.json`): 단위 = 독립 root 또는 생애열. 단위별 로그 오차비의 평균, 95% t-구간, 승수. **SUPPORT** 비 ≤ 0.8 이고 상한 < 1 / **SUPERIOR_SMALL** 상한 < 1 / **NONINFERIOR** 상한 < 1.10 / **INFERIOR** 하한 > 1 / 그 밖 **UNRESOLVED**. 다중 비교 보정은 하지 않았다. 표의 수치는 root 기하평균. 전향(prequential) 지표는 그 에피소드를 쓰기 전에 만든 예측의 Core 측 손실이고, 평가자 지표는 잡음 없는 연속(EVALUATOR_ONLY)이다. 전체 표: `analysis/R006_RESULTS_TABLES_KO.md` (분석 JSON에서 자동 생성).

**실행 수.** 등록 실험 403 job — E1 56, E2 75, E3 96, E4 32, E5 96, E6 48 — 모두 완료, 최종 실패 0. 결함 수정 뒤 같은 시드로 다시 실행한 job: E1 2, E2 1, P1E6 1 (원본은 `failed_preserved/`). 그 밖에 P0 검사 1, P1 탐색 5 (판정에 쓰지 않음).

---

## 1. E1 — 전향 전문가 학습 (KC-LOOM-P)

균등 경험 80 에피소드 (poly, pend, hidden, mode, gate; root 954511–954518) + 편향 경험(지속 0.9) 40 에피소드 (noncomm, pend; root 954521–954528) = 56 job. 학습 좌표(KC v2)와 GRU는 같은 순환(10/20/40/60, 순환당 1,500단계)으로 학습. 주 예측기 = 풀 'kc'(K, RPI, LIN, Mfull, Mind)의 mpp 규칙 (실행 전 선언). 풀 'all'(+GRU)은 기울기 예산 2배다.

**평가자 NMSE (마지막 체크포인트, root 기하평균)**

| 세계 / 평가 | KC-LOOM-P (kc:mpp) | R005 sel | R005 bma | GRU | ESN-400 | LOOM_full (R003) |
|---|---:|---:|---:|---:|---:|---:|
| poly @80 u | **0.00151** | 0.00227 | 0.00171 | 0.00817 | 0.00948 | 0.00160 |
| poly @80 shift | **0.00088** | 0.00246 | 0.00109 | 0.0275 | 0.0304 | 0.00106 |
| hidden @80 u | **0.00087** | 0.00140 | 0.00147 | 0.00124 | 0.00127 | 0.00153 |
| hidden @80 shift | **0.00019** | 0.00170 | 0.00191 | 0.00114 | 0.00209 | 0.00058 |
| mode @80 u | 0.406 | 0.414 | 0.414 | 0.648 | **0.388** | 0.771 |
| gate @80 u | **0.0378** | 0.0382 | 0.0383 | 0.0445 | 0.0493 | 0.0845 |
| pend @80 u | 0.0409 | 0.0337 | 0.0313 | 0.0285 | **0.0282** | 0.123 |
| E1b noncomm @40 alt | 0.00154 | 0.00274 | 0.00154 | 0.610 | 0.367 | **0.00153** |
| E1b pend @40 alt | 0.0925 | 0.0926 | 0.0925 | 0.105 | 0.496 | 0.100 |

**짝 비 (KC-LOOM-P ÷ 비교 대상, [95% 구간], 승/root)**

| 세계 | ÷ R005 sel | ÷ GRU | ÷ min(LOOM_full, GRU) | ÷ min(ESN, GRU) |
|---|---|---|---|---|
| poly u / shift | **0.67** [0.55, 0.81] 8/8 / **0.36** 7/8 | **0.18** / **0.03** | 0.94 / 0.83 (비열등) | **0.21** / **0.05** |
| hidden u / shift | **0.62** [0.51, 0.77] 8/8 / **0.11** 8/8 | **0.70** [0.62, 0.81] / **0.16** | **0.77** / **0.38** | 0.81 소폭 / **0.18** |
| mode u / shift | 0.98 / 0.96 소폭 | **0.63** [0.57, 0.69] / 0.99 | **0.63** / 1.03 | 1.05 / 1.16 (미결) |
| gate u / shift | 0.99 / 1.00 | 0.85 [0.72, 0.99] 소폭 / 1.12 | 0.85 소폭 / 1.12 | 0.88 / 1.14 (미결) |
| pend u / shift | 1.22 / 1.15 (미결) | 1.43 / 1.51 (미결) | 1.43 / 1.87 | **2.68** [1.49, 4.81] **열세** / 2.03 |
| E1b noncomm alt / u | **0.56** [0.42, 0.76] 7/8 / **0.63** 8/8 | **0.0025** / **0.0032** | 1.00 / 1.00 (비열등) | **0.004** / **0.006** |
| E1b pend alt / u | 1.00 / 1.00 (비열등) | 0.88 / 0.68 (미결) | 1.19 / 0.89 | 0.88 / 0.68 |

**전향(Core 측) 지표.** KC-LOOM-P의 생애 누적 손실은 사후에 본 최선 단일 전문가와 거의 같다 (비 0.998–1.001: poly, pend, hidden, gate, noncomm). 예외는 mode (1.031, 열세)와 편향 경험 pend (1.12, 열세) — 전문가 순위가 생애 중 바뀌는 곳에서 과거 사후 혼합이 늦게 따라갔다. R005 sel 대비 전향 손실은 hidden 0.84, E1b noncomm 0.86, poly 0.97 (모두 8/8 또는 7/8). 행동별 기능 합성(pa)은 mode에서만 전향 0.977 (7/8) 소폭 이득이고 gate (1.04, 평가자 1.19)와 편향 pend (1.14)에서 열세였다.

**판정.**
- **H6-1 (KC-LOOM-P > R005 sel) 지지 (세계 의존)**: hidden·poly·E1b noncomm에서 평가자·전향 모두 지지, gate·mode·E1b pend 비열등, 균등 pend 미결. R005 원장이 4–16 보류 에피소드로는 지식 전용 전문가(poly·noncomm)로 거의 옮기지 못했던 문제(R005 F-R5-7)를 생애 누적 신용이 풀었다: poly·noncomm에서 R003 LOOM_full과 같아졌다 (R005 KC2는 R003 LOOM_full과 R004 J 중 나은 쪽 대비 poly 1.49–2.33배, E1b noncomm 1.35–1.42배 열세였다).
- **H6-2 (강한 기준선) 혼합**: GRU 대비 다섯 세계에서 지지·소폭 우위, 강한 기준선의 나은 쪽 대비 hidden·poly·noncomm 지지 또는 비열등, mode·gate 동률, **진자 균등 경험에서 ESN 대비 2.7배 열세**. 진자 평균 NMSE는 학습 범위 밖으로 회전하는 소수 항목이 지배한다 (R004부터 같은 병목).
- **H6-3 (최선 전문가 대비 후회 무시 가능) 대부분 충족**, mode·편향 pend 예외.
- **H6-4 (행동별 기능 합성) 미지지**: mode만 소폭.

---

## 2. E2 — 지식과 질문의 상호작용 (HCD)

세계 3종(modek, gate, pend) × 정책 5종 × root 5개 (954601–954605) = 75 job (계산 예산 때문에 root 8 → 5, mode 세계 제외 — 등록 기록). 획득 20 에피소드: 행동하는 Core가 매 에피소드 지식·풀·모드 가설을 갱신하고 10·20 에피소드에 학습 좌표를 학습한다. 정책: uniform, info (R005 1단계 Info), r005 (R005 질문 정책, propensity 없음), hcd, hcd_op (같은 계획 메뉴에서 연산자 정보만 = 가설 항 제거). 주 비교 = 행동하는 Core(KCon)의 풀 mpp 평가자 NMSE (실행 전 선언).

**평가자 NMSE (root 기하평균, KCon 풀 mpp)**

| 세계 / 평가 | uniform | info | r005 | hcd_op | **hcd** |
|---|---:|---:|---:|---:|---:|
| modek u | 0.286 | 0.458 | 0.339 | 0.288 | **0.271** |
| modek shift | 0.408 | 0.465 | 0.399 | **0.365** | 0.483 |
| gate u | 0.144 | 0.149 | 0.138 | 0.146 | **0.116** |
| gate shift | 0.298 | 0.284 | 0.253 | 0.153 | **0.130** |
| gate charge (숨은 국면) | 0.775 | 0.485 | 0.470 | 0.335 | **0.190** |
| pend u | 0.075 | 0.074 | 0.051 | 0.033 | **0.027** |
| pend shift | 0.678 | 0.134 | 0.133 | **0.082** | 0.164 |

**HCD ÷ 다른 정책 (짝 비, [95% 구간], 승/root)**

| 세계 / 평가 | ÷ info | ÷ r005 | ÷ hcd_op (가설 항 효과) | ÷ uniform |
|---|---|---|---|---|
| modek u | **0.59** [0.44, 0.81] 5/5 | 0.80 비열등 | 0.94 | 0.95 |
| modek shift | 1.04 | 1.21 | 1.32 | 1.18 (모두 미결) |
| gate u | **0.78** [0.62, 0.97] 4/5 | 0.84 비열등 | **0.79** [0.73, 0.86] 5/5 | 0.80 미결 |
| gate shift | **0.46** [0.30, 0.69] 5/5 | **0.51** [0.29, 0.90] 5/5 | 0.85 비열등 | **0.44** [0.20, 0.96] 5/5 |
| gate charge | **0.39** [0.22, 0.71] 5/5 | **0.41** [0.31, 0.53] 5/5 | **0.57** [0.35, 0.92] 5/5 | **0.25** [0.17, 0.37] 5/5 |
| pend u | **0.37** [0.18, 0.76] 5/5 | 0.53 미결 | 0.83 미결 | 0.36 미결 |
| pend shift | 1.22 | 1.23 | 2.00 [1.11, 3.62] **열세** | 0.24 미결 |

**Yoked 분해 (HCD 정책, 짝 비)**

| 효과 | modek u | gate u / charge | pend u / shift |
|---|---|---|---|
| A 선택된 경험의 가치 (Yoked GRU: HCD 경험 ÷ 균등 경험) | 1.10 | 1.00 / **0.22** [0.13, 0.37] | 0.60 / **0.53** [0.34, 0.84] |
| B 같은 경험에서 지식 구조 (Yoked KC ÷ Yoked GRU) | 0.68 | 0.85 / 1.07 | 0.66 / 0.84 (모두 미결) |
| C 상호작용 (행동하는 Core ÷ Yoked KC) | 1.00 | **0.90** [0.83, 0.99] 소폭 / 0.95 | 1.00 / 1.01 |
| D 이후 학습 (같은 이후 에피소드의 전향 손실, HCD Core ÷ 균등 Core) | 1.13 | 1.17 | 1.49 (모두 미결) |

**탐구 행동.** gate에서 HCD Core는 균등 행동보다 숨은 국면 안의 전이를 2.8배 자주 경험했다 (평가자 전용 재시뮬레이션: hcd 0.33, info 0.15, r005 0.18, uniform 0.12). 숨은 상태 식별 정확도(modek, 평가자): hcd 0.73, r005 0.72, hcd_op 0.71, uniform 0.70, info 0.64 — HCD가 가장 높지만 차이는 작다. 결정 과제(4단계 목표 도달)에서는 정책 간 차이가 없었다 (모두 미결).

**판정.**
- **H6-8a (HCD > Info) 부분 지지**: 균등 평가에서 세 세계 모두 지지 (0.37–0.78). R005 E3에서 mode 세계를 해쳤던 불확실성 최대화(Info)의 문제를 HCD가 고쳤다.
- **H6-8b/d (HCD > R005 탐구, > 균등) 부분 지지**: gate에서만 지지 (행동 순서 이동 0.44–0.51, 숨은 국면 0.25–0.41). modek·pend에서는 미결.
- **H6-8c (가설 항의 효과) 혼합**: gate에서 지지 (u 0.79, 국면 0.57), **pend 행동 순서 이동에서 2.0배 열세** — 진자에서 모델 가설 간 불일치를 쫓는 계획이 특정 행동 패턴에 몰려 교대 행동열 일반화를 해쳤다.
- **H6-10 (분해)**: 이득의 대부분은 **선택된 경험 자체**다 (A: gate 국면 0.22, pend 이동 0.53 — 같은 경험을 받은 GRU도 좋아진다; R005 E3와 같은 결론). 행동하는 Core의 충돌 기반 가설 형성(C)은 gate u에서 0.90의 작은 추가 이득만 냈다. 같은 이후 경험에서의 학습(D)에는 이득이 없었다.
- **H6-9 (결정 과제) 미지지.**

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
- 과거 사후 혼합(library) 대 fixed-share(library_fs)는 항목별 문맥 추론('inf')을 쓰면 차이가 없다 (0.98–1.00). 이득의 대부분은 **항목 자신의 이력으로 문맥을 추론하는 것**에서 왔다 (library:inf ÷ library:mix, 복귀 직후 hidden·noncomm·poly 0.22–0.25, pend 1.08).

---

## 4. E4 — 선택적 기능 지식 재사용

생애열 8개 × 가족 4종 (954801–954808). 가족마다 4생애(20 에피소드) + 구조가 다른 탐침 생애 1. 단위 = 생애열 (생애 2–4를 기하평균).

| 가족 | 첫 LIVE 좌표 (fresh → template, 평균 에피소드) | template ÷ fresh @5 | functional ÷ fresh @5 | functional ÷ fresh @20 | 탐침 functional ÷ fresh (전향 2–5) |
|---|---|---|---|---|---|
| pendfam | 9.0 (24/24) → 7.2 (23/24) | 0.70 [0.43, 1.15] | 0.70 [0.43, 1.14] | **0.68** [0.48, 0.98] SUPPORT | 1.27 [1.01, 1.60] **INFERIOR** |
| polyfam | 8.3 (23/24) → 7.0 (23/24) | **0.27** [0.09, 0.83] SUPPORT | **0.27** [0.09, 0.84] SUPPORT | 1.00 | 1.06 UNRESOLVED |
| permpoly (행동 이름 바뀜) | 7.7 (24/24) → 5.6 (24/24) | **0.10** [0.03, 0.34] 8/8 SUPPORT | **0.13** [0.05, 0.39] 8/8 SUPPORT | 2.21 [1.57, 3.12] **INFERIOR** | 1.03 NONINFERIOR |
| permcomm (행동 이름 바뀜) | 형성 거의 없음 (선형 세계) | 1.00 | 1.58 [1.28, 1.95] **INFERIOR** | 1.31 **INFERIOR** | 1.00 |

- **좌표 함수 재사용(template)이 가장 확실한 이득이다.** 이전 생애의 LIVE 좌표를 새 원장에 SHADOW로 다시 제안하면, 새 생애에서 전향 신용을 다시 얻어야 하는데도 첫 LIVE가 평균 1.3–2.1 에피소드 빨라지고 초기 오차가 크게 준다 (polyfam 0.27, permpoly 0.10). 탐침 생애(구조가 다름)에서는 재제안된 좌표가 입장하지 못해 손해가 없다 (template ÷ fresh 1.00).
- **연산자 함수의 의사자료 사전은 조건부로만 도움이 된다.** pendfam @20 0.68 (지지), permpoly @5 0.13. 그러나 permpoly @20 2.2배, permcomm 1.3–1.6배 열세.
- **행동 대응(변수 추상화) 추론 자체는 정확했다**: 평가자 전용 사후 진단에서 추정 대응이 실제 대응과 permcomm 24/24, permpoly 24/24 일치 (`analysis/E4_PERM_DIAGNOSTIC_EVALUATOR_ONLY.json`). 열세의 원인은 대응이 아니라 **사전 강도 λ를 1단계 오차로 고른 것**이다. 생애 간 0.01 수준의 매개변수 차이가 만드는 작은 편향은 1단계 오차로는 보이지 않아 λ가 1–10에 머물렀고, 10단계 전개에서는 누적됐다 (R004 F-R4-6 "판정 지평 = 사용 지평" 교훈의 반복, F-R6-10).
- **단순 재생(replay)은 크게 해롭다**: 탐침 생애 9–130배 열세, 같은 가족 안에서도 functional ÷ replay 0.03–0.31 (네 가족 모두 SUPPORT). 다른 세계의 경험 자체를 섞는 것은 지식 재사용이 아니다.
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

| 세계 (참 조건 집합) | uniform | R005 능동 시험 | HCD 법칙 계획 |
|---|---:|---:|---:|
| conserve ({0,1,2,3}) | 0.375 | 0.625 | **0.750** |
| condconserve ({0,1}) | 0.125 | **0.625** | 0.375 |
| nonconserve (없음) | 1.000 | 0.875 (거짓 공통 0.125) | 0.875 (거짓 공통 0.125) |

정답 조건 집합 비율 (root 8개). HCD 법칙 계획(행동별 보존 가설의 이진 엔트로피가 가장 큰 행동을 3단계 연속 실행)은 공통 법칙 세계에서 가장 좋았지만 조건부 법칙 세계에서는 R005 능동 시험보다 나빴다. R005 시험은 열린 가설의 조건 집합 안에서 연속 행동을 몰아 lag 검정 증거를 모으는데, 조건부 법칙(행동 0, 1만 보존)에서는 그 방식이 맞았다. HCD 계획은 한 행동씩만 반복해 "0과 1이 함께 보존된다"는 결합 가설의 연속 증거(0→1, 1→0 전이)를 덜 모았다. **H6-14 미지지 (혼합)**: 가설의 단위(행동 하나 vs 행동 집합)가 질문의 단위와 맞아야 한다.

---

## 6. E6 — 통합 순환

세계 2종(modek, hidden) × root 6개 (955001–955006) × 변형 4 = 48 job. 한 생애 30 에피소드: A 10 → B 10 (알리지 않은 재추출) → A 10. 기울기 학습 없음 (모든 변형의 계산 예산 동일). 변형: full (지식 + 문맥 라이브러리 + 모드 가설 + HCD + 충돌 경보), parent_off (형성한 지식이 다음 형성에 쓰이지 않음: 문법 라운드·모드 가설·문맥 탄생 없음, 연산자 정보 질문만), wrong (다른 세계 종류에서 형성된 좌표·모드 모델·경험을 주입하고 시작), passive (full 구조 + 균등 행동).

**주의 — 선언한 주 지표의 혼동.** 실행 전에 E6 주 지표를 "자기 에피소드의 전향 log MSE"로 선언했다. 그러나 정책이나 지식이 다르면 Core가 겪는 에피소드 자체가 달라진다 (탐구하는 Core는 놀라운 에피소드를 고른다). 그래서 이 지표는 변형 간 비교에서 경험의 차이와 혼동된다. 아래는 선언한 지표와 평가자 지표(같은 평가 집합)를 함께 보이고, 해석은 평가자 지표로 한다.

| 비교 | 세계 | 평가자 @23 | 평가자 @30 | 전향(선언) 전체 |
|---|---|---|---|---|
| full ÷ parent_off | hidden | **0.39** [0.24, 0.63] 6/6 SUPPORT | **0.30** [0.12, 0.76] 6/6 SUPPORT | 0.44 [0.27, 0.74] 6/6 |
| | modek | 0.74 [0.52, 1.05] NONINFERIOR | 0.62 [0.38, 1.02] NONINFERIOR | 0.78 NONINFERIOR |
| full ÷ passive | hidden | 0.79 [0.35, 1.80] UNRESOLVED | 0.55 [0.14, 2.15] UNRESOLVED | 1.89 (혼동) |
| | modek | 0.83 [0.66, 1.05] NONINFERIOR | 0.87 [0.53, 1.45] UNRESOLVED | 1.30 (혼동) |

| 잘못된 지식 | 세계 | 평가자 @10 (주입 직후 국면) | @13 | @30 |
|---|---|---|---|---|
| full ÷ wrong | hidden | **0.20** [0.08, 0.52] 6/6 SUPPORT | 0.70 UNRESOLVED | 0.53 [0.23, 1.25] UNRESOLVED |
| | modek | 0.72 [0.40, 1.31] UNRESOLVED | **0.68** [0.53, 0.88] 6/6 SUPPORT | 0.75 [0.51, 1.10] NONINFERIOR |

modek 숨은 상태 식별 정확도 (평가자, 모드 순열 최적화): full 0.60 / 0.71 / 0.69 (@10/20/30), passive 0.59 / 0.74 / 0.67, wrong 0.59 / 0.68 / 0.72, parent_off 0.37 (모드 가설 없음 = 다수 모드 비율).

**판정.**
- **H6-15 (형성한 지식이 다음 지식 형성에 기여) 부분 지지**: hidden에서 평가자로도 강하게 지지 (생애 끝 0.30배, 6/6), modek에서는 방향은 같고 비열등. 같은 계산 예산이므로 차이는 지식 경로(문법 좌표 → 문맥 통계 → 모드 가설 → 질문)에서 온다.
- **H6-16 (잘못된 지식)**: 주입 직후에는 해롭다 (hidden 0.20, modek @13 0.68, 둘 다 6/6). 생애 끝에는 유의한 잔여 손해가 없다 (hidden 0.53 [0.23, 1.25], modek 0.75 [0.51, 1.10]) — 원장이 주입 좌표를, 모드 재적합이 주입 모드를, 문맥 검정이 주입 경험을 대체했다. 다만 hidden의 점추정은 여전히 손해 방향이고 root 6개로는 회복을 확정할 수 없다. 또 hidden B 국면 끝(@20)에서는 오히려 잘못된 지식으로 시작한 Core가 나았다 (full ÷ wrong 1.98 [1.13, 3.49], INFERIOR) — 주입 경험이 첫 문맥에 섞여 B를 새 문맥으로 분리하는 시점이 달라진 결과로 보이며, 원인 분석은 하지 않았다.
- **H6-17 (통합 순환 안의 탐구가 수동보다 낫다) 미지지**: 평가자 기준 0.55–0.87, 모두 미결 또는 비열등. E2와 같은 결론이다.

---

## 7. 판정 요약

가설별 비교·요약 판정은 `R006_HYPOTHESES_AND_VERDICTS.json`(분석 JSON에서 기계적으로 생성)과 `analysis/R006_RESULTS_TABLES_KO.md` 끝의 표에 있다. 요약 규칙: 모든 주 비교가 SUPPORT면 SUPPORTED, SUPPORT·SUPERIOR_SMALL이 일부 있고 INFERIOR가 없으면 PARTIAL, 둘 다 있으면 MIXED.

| 가설 | 요약 |
|---|---|
| H6-1a KC-LOOM-P (pool kc, mpp) has lower prequential loss than R005 sel | PARTIAL |
| H6-1b KC-LOOM-P has lower evaluator NMSE than R005 sel (final checkpoint, primary eval set) | PARTIAL |
| H6-1c KC-LOOM-P vs R005 bma (evaluator) | MIXED |
| H6-2a KC-LOOM-P beats the GRU world model at equal gradient budget (evaluator) | PARTIAL |
| H6-2b KC-LOOM-P vs the better of R003 LOOM_full and GRU, and vs the better of ESN-400 and GRU (strong-baseline generality) | MIXED |
| H6-3 prequential regret of KC-LOOM-P against the best single expert in hindsight is negligible (non-inferiority) | NOT_NONINFERIOR |
| H6-4 per-action functional composite (pa) improves on whole-model mpp | MIXED |
| H6-4b pool with a GRU expert (2x gradient budget) vs GRU alone, prequential | PARTIAL |
| H6-5 preserved contexts with reactivation (library:inf) beat restart on the return to A (first 5 episodes, prequential) | SUPPORTED |
| H6-5b same, evaluator NMSE one episode after the return | PARTIAL |
| H6-6 library is not worse than restart when the new context is genuinely new (ABC, first 5 episodes of C) | PARTIAL_NONINFERIOR |
| H6-7 library vs restart under gradual drift (prequential, drift window) | MIXED |
| H6-7b context structures (library) vs one-world pooling under change (prequential after the change) | PARTIAL |
| H6-8a HCD beats Info (acting Core, pool mpp, evaluator u and shift) | PARTIAL |
| H6-8b HCD beats the R005 inquiry policy | PARTIAL |
| H6-8c the hypothesis term matters: HCD beats HCD without hypotheses (hcd_op) | MIXED |
| H6-8d HCD beats uniform behaviour | PARTIAL |
| H6-9 decision task: HCD-acquired knowledge plans better than uniform-acquired | NOT_SUPPORTED |
| H6-10a A: value of the selected experience (Yoked GRU on HCD experience vs on uniform experience) | PARTIAL |
| H6-10b B: knowledge structure on the same experience (Yoked KC vs Yoked GRU, HCD experience) | NOT_SUPPORTED |
| H6-10c C: interaction (acting Core with conflict-driven hypothesis formation vs Yoked KC) | PARTIAL |
| H6-10d D: later learning on identical experience (HCD Core vs uniform Core) | NOT_SUPPORTED |
| H6-11a functional reuse speeds early learning in the same family (prequential episodes 2-5, lives 2-4) | NOT_SUPPORTED |
| H6-11b functional reuse vs fresh, evaluator NMSE after 3 and 5 episodes | MIXED |
| H6-11c functional reuse vs replay of old experience | SUPPORTED |
| H6-11d variable abstraction: functional with action correspondence vs without (relabeled families) | CONTRADICTED |
| H6-12 no negative transfer in the structurally different probe life (non-inferiority vs fresh) | NOT_NONINFERIOR |
| H6-13 composites of admitted knowledge improve prediction where the world needs them | NOT_SUPPORTED |
| H6-13b composition costs nothing where depth 1 suffices (poly, non-inferiority) | NONINFERIOR |
| H6-15 knowledge feeds later knowledge formation: full beats Parent-OFF (evaluator @23, @30; declared prequential reported) | PARTIAL |
| H6-16a wrong initial knowledge costs early learning: full beats wrong at the start (evaluator @10, @13; prequential A1) | PARTIAL |
| H6-16b a Core started with wrong knowledge recovers by the end of the life (non-inferiority of wrong vs full is the claim; evaluator @30) | NO_SIGNIFICANT_REMAINING_COST |
| H6-17 inquiry inside the integrated cycle beats passive behaviour (evaluator @23, @30) | NOT_SUPPORTED |
| H6-14 hypothesis-driven law experiments identify the correct condition set more often than the R005 active test and uniform behaviour | see counts |
