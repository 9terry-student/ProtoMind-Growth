# P18 H014 설계 명세 (`H014_DESIGN_KO`)

- **연구 ID**: `H-P18-H014-EXPERIENCE-DRIVEN-HYPOTHESIS-FORMATION`
- **과학적 상태**: `DEVELOPMENT_ONLY / SCIENTIFIC_HOLD`
- **독립 검증 상태**: `NOT_INDEPENDENTLY_VERIFIED`

---

## 1. 기존 설계 가지치기 (제외된 구조)

H014 주 연구 경로에서 다음 구조를 제외한다(역사적 증거 및 기준선 비교로만 보존):
- 단계별 동결 슬롯 성장(H011 반증), 학습 의존 COW(H012/H013 반증), 세계·출력 고정 개념 슬롯, 공유 신경 전이 강제(H013 OLS 대안 우세), 무조건적 전역 과거 모델 재사용(H013 RETURN 반증), 예측 분산 최대화 단독 탐구(H013 일반 수신기 `p=0.9485`), 질문 예산 강제 전량 소비(H013 NONIDENT 유해 탐구), 고정 6개 인간 템플릿(`HYPOTHESES`).

기반 도구로 유지하는 요소: 소형 일반 `Warm` 인코더(경험 표현기), 강건 Huber-Ridge 개정기, 실행 가능 버전 스냅샷, 별도 OS 프로세스 평가기 및 SHA-256 예측 잠금, 폐루프 온라인 계획.

---

## 2. Phase 1 — 최소 경험 기반 가설 생성 기전 (`core.py`)

### 2.1 잔차 분석 및 동적 계산 구조 합성
Core는 기본 예측기(`Warm` 현재 모델)의 잔차 $r_i = y_i - \hat{y}_{\text{base}}(x_i, a_i)$를 경험적 교정 잡음 분산 $\hat{\sigma}^2(x_i, a_i)$와 대조한다.
1. **신호 대 잡음 검증**: 표본 잔차 제곱 평균이 교정 잡음 기대치와 안전 마진을 넘지 않으면 새 가설을 억제하여 잡음 과적합(`H14-G`)을 방지한다.
2. **범용 원시 입력 풀 (공시된 선험)**: Core가 관측에서 접근 가능한 원시 원자 표현은 입력 $x_0, x_1$, 행동 지시자 $a_0, a_1, a_2$, `Warm` 은닉 활성 $h_0 \dots h_{11}$ (경험으로 학습된 압축 표현), 기본 예측 $\hat{y}_0, \hat{y}_1$이다.
3. **범용 계산 연산 (공시된 선험)**: 단항 연산 `{id, sq, abs, tanh, relu_pos, relu_neg}`, 이항 연산 `{prod}` 및 **경험적 잔차 분기 국소 게이트** `gate(v > tau)` / `gate(v <= tau)` (여기서 분기 변수 $v$와 임계값 $\tau$는 고정 상수가 아니라 실제 잔차 분포의 2-평균/분산 감소 최대 분할에서 경험으로 추정한다!).
4. **동적 가설 객체 (`DynamicHypothesis`)**:
   - 각 신규 가설은 최대 4개의 경험 합성 항(term) + 절편으로 구성된 실행 가능 AST(`expr_spec`, 최대 10개 온라인 릿지 가중치)와 자체 **적용 범위 모델(`ScopeModel`)**을 가진다.
   - 최대 활성 동적 후보 수 `K_active = 4` (총 온라인 가중치 상한 `<= 40`), 모든 동적 후보 생성 시점의 유발 잔차·특징 선택 근거·사전 잠금 예측·지지/기각 이력을 `NATIVE_HYPOTHESIS_TRACE.jsonl`과 `HYPOTHESIS_PROVENANCE.json`에 기록한다.
   - **중요 구분**: 이는 공시된 범용 계산 연산 공간에서 Core가 경험 잔차에 따라 새로운 구체적 계산식과 국소 분기를 구성하는 **경험 기반 구조 구성**이며, 새로운 기본 수학 연산자 자체의 발명이 아니다.

### 2.2 용량 일치 비교군 (Phase 1)
- `DYNAMIC_HYPOTHESIS_FULL`: 잔차 기반 동적 가설 생성 + 경험적 지지 통합 (`K=4`, 용량 상한 40 온라인 가중치).
- `DYNAMIC_FORMATION_BLOCK`: 동적 생성 차단 (기본 모델 + 범위 인지 과거 스냅샷만 유지).
- `FIXED_TEMPLATE_MATCHED`: 동일 후보 수(`K=4`), 동일 총 온라인 가중치(`40`), 동일 릿지 갱신 규칙을 가진 고정 일반 템플릿 4종(선형+행동, 이차, 은닉선형, 은닉×행동 일부).
- `RANDOM_STRUCTURE_MATCHED`: 정확히 같은 연산자 공간에서 잔차 유도 없이 무작위로 샘플링한 `K=4` 구조(동일 가중치 `40`).
- `GENERIC_FEATURE_SEARCH`: 동일 원자+단항/이항 풀에서 표준 전진 직교 매칭 추구(OMP)로 선택한 단일/다중 회귀(`<= 40` 가중치).
- `ADAPTIVE_NEURAL`: 동일/유사 온라인 파라미터 예산의 소형 적응형 잔차 MLP(Huber 손실 + 리플레이, 24 스텝).
- `GENERIC_MODEL_ENSEMBLE`: 서로 다른 정규화/초기화/부분표본으로 적합한 `K=4` 일반 릿지 앙상블(`<= 40` 가중치).
- `SYMBOLIC_REGRESSION_MATCHED`: 동일 연산자 공간에서 토너먼트 변이·교차를 수행하는 일반 진화적 상징 회귀 기준선(동일 탐색 예산 및 `K=4` 상한).

---

## 3. Phase 2 — 기대 후속 손실 감소(EVOI) 및 2×2 요인 + 증거 교차

### 3.1 기대 정보가치(EVOI) 수식
평가자 홀드아웃 참값은 **절대 사용하지 않는다**. Core는 자신이 접근 가능한 참조 상태 풀 $\mathcal{P}$(경험 입력 + 메뉴 조건)에서 다음을 계산한다:
$$V(q) = \widehat{L}_{\text{cur}}(\mathcal{P}) - \mathbb{E}_{\tilde{y} \sim \hat{p}(y \mid q)}\!\left[\widehat{L}_{\text{virtual}}(\mathcal{P} \mid q, \tilde{y})\right] - c_{\text{query}}$$
- $\hat{p}(y \mid q)$는 현재 경쟁 가설들의 경험적 지지 가중치 $w_m$과 각 가설의 예측 평균·분산 및 교정 잡음 $\hat{\sigma}^2(q)$의 혼합 분포에서 3-점 가우스-에르미트(또는 가설 대표점) 표본 $\tilde{y}$로 근사한다.
- 각 가상 관측 $(q, \tilde{y})$에 대해 **Sherman-Morrison rank-1 가상 릿지 갱신** 및 가상 지지도 갱신을 수행하여 갱신 후 참조 풀 예측 분산/기대 손실 감소를 직접 계산한다.
- `EXPECTED_INFORMATION_GAIN`(경쟁 가설 지지 엔트로피 감소 $\Delta H(w)$)와 `EXPECTED_FUTURE_LOSS_REDUCTION`(위 $V(q)$)를 명확히 분리 비교한다.
- 평가자 전용 `REALIZED_ORACLE_VALUE`는 평가기 내부에서만 각 후보 질문 $q$의 실제 관측을 주었을 때의 실제 홀드아웃 MSE 감소를 사후 진단하여, Core의 예상 가치 $V(q)$와 실제 실현 가치 사이의 **Spearman/Pearson 상관**을 `EXPECTED_VS_REALIZED_QUERY_VALUE.json`에 기록한다.

### 3.2 2×2 요인 및 증거 교차
- 2×2 요인: `STATIC_DISAGREEMENT`, `STATIC_EVOI`, `DYNAMIC_DISAGREEMENT`, `DYNAMIC_EVOI` (동일 초기 경험, 동일 `K=4` 용량, 동일 질의 예산).
- 6종 탐구 정책 비교: `RANDOM_QUERY`, `ENSEMBLE_DISAGREEMENT`, `H013_NOISE_NORMALIZED`, `EXPECTED_INFORMATION_GAIN`, `EXPECTED_FUTURE_LOSS_REDUCTION`, `NO_QUERY`.
- 증거 교차: 4개 핵심 정책(`DYNAMIC_EVOI`, `STATIC_EVOI`, `ENSEMBLE_DISAGREEMENT`, `RANDOM_QUERY`)이 수집한 증거를 **공정한 공통 수신기**(`GENERIC_MODEL_ENSEMBLE`, `ADAPTIVE_NEURAL`, `FIXED_TEMPLATE_MATCHED`, `DYNAMIC_HYPOTHESIS_FULL`)에 교차 공급하여 **증거 획득 주효과 · 증거 활용 주효과 · 상호작용**을 완전히 분리한다.

---

## 4. Phase 3 — 자율 중단(`STOP`)과 보류(`ABSTAIN`) 및 비용 회계

- **상태 구분**: `STOP` = 추가 질문 구매 중단(예상 후속 손실 감소 $\max_q V(q) \le 0$ 또는 비용 기준 미달); `ABSTAIN` = 특정 미경험/비식별 입력 $(x, a)$에 대한 예측·행동 보류.
- **사전 고정 비용 계수**: 질문 1회 비용 $c_{\text{query}} = 0.0015$ MSE-등가 단위(진단 2세계 `dev-v1/v2` 레버리지 스케일 교정 후 본 평가 실행 전 `H014-DEV-v3` 동결; 8회 전량 비용 = `0.012`). 순수 `MSE`, `n_queries`, 복합 효용 `MSE + 0.0015 * n_queries`, 유해 탐구율(무질의 대비 `MSE + 0.015` 악화 비율 + 단측 95% 신뢰상한), 질의 수별 성능 곡선을 **각각 분리 보고**한다.
- **비교군**: `FIXED_8`, `FIXED_3`, `NO_QUERY`, `UNCERTAINTY_THRESHOLD_STOP`, `EVOI_STOP`, `COST_MATCHED_RANDOM`(EVOI_STOP과 동일한 평균 질의 수의 기준선).

---

## 5. Phase 4 — 경험 기반 적용 범위 학습 (`ScopeModel`)

Core는 과거 모델(Stage A)과 신규 가설의 경험 표본에서 비모수 국소 지지 밀도(kNN 거리 분율) + 국소 잔차 검정을 학습하여 각 $(x, a)$를 5범주로 분류한다:
`SUPPORTED` / `REFUTED` / `OUT_OF_SCOPE` / `AMBIGUOUS_INTERVENTION` / `UNIDENTIFIABLE`.
- **8개 비교군**: `SCOPE_AWARE_REUSE`, `GLOBAL_REUSE`, `MEMORY_BLOCK`, `CONTENT_PERTURB`, `SCOPE_ONLY_PERTURB`, `EXACT_RESTORE`, `EXPERIENCE_REPLAY`, `LOCAL_OOD_REGRESSION`.
- **반례 검증 포함**: (a) `W14_E_COEXIST`에서 Stage A가 유효한 영역이 확대될 때 과도한 범위 제한이 유효 일반화를 막는지 검사, (b) 이전에 반증되었던 가설이 `W14_E_COEXIST` 일부 조건에서 다시 유효할 때 재활성화 여부 검사, (c) `W14_H_FALSE_REUSE`에서 해로운 과거 모델의 안전 거부 여부 검사.

---

## 6. 신규 8종 세계군 (`W14-A` ~ `W14-H`) 및 통계·게이트 계약

- `W14_A_SUFFICIENT`: A/B/C 기본 법칙이 D에서도 유지됨(무변화; STOP 검증).
- `W14_B_NEW_REL`: D에서 기존 선형/단순 표현으로 잡기 어려운 새로운 비선형·상호작용 법칙 발생.
- `W14_C_NOISE_TRAP`: D의 특정 영역에서 높은 반복 평균 가능 이분산 잡음(법칙 변화 없음; `H14-G` 과적합 함정).
- `W14_D_LOCAL_COUNTEREX`: 특정 국소 조건(회전 좌표 영역 + 특정 행동)에서만 반례 법칙 발생(국소 조건 가설 형성 검증).
- `W14_E_COEXIST`: Stage A 법칙이 부분 영역에서 복귀하고 나머지 영역은 Stage C 또는 새 법칙이 공존(범위 인지 재사용 및 과보수 일반화 차단 동시 검증).
- `W14_F_INTERV_IDENT`: A/B/C 지원 영역에서는 두 경쟁 메커니즘이 일치하나, D의 특정 개입 조건에서만 강하게 갈라짐(EVOI 검증).
- `W14_G_STRUCT_NONIDENT`: 세계당 고정된 숨은 잠재 메커니즘 `z_hidden`이 허용된 모든 관측·개입에서 동일한 조건부 관측 분포(대칭 혼합 + 비식별 편향)를 생성하여 추가 질의로 해소 불가(구조적 비식별성 및 자율 STOP/ABSTAIN 검증).
- `W14_H_FALSE_REUSE`: Stage A 아카이브가 D에서 반전/유해하게 작용하는 잘못된 지식 재사용 함정.
- **표본·게이트 사전 동결**: 진단 2세계(`994011`, `994012`) + 독립 평가 **48세계(8계열 × 6세계, `994101..994806`)**. 통계 단위는 **독립 세계(`n = 48`)**. 사전 최소 의미 효과 `min_mse_gain = 0.015` (출력 스케일 및 `BEFORE_D` 분산 기준 사전 고정, H013 회귀 기준 `0.020` 병기).
- **Phase 5 진입 게이트**: (1) Phase 1에서 `DYNAMIC_HYPOTHESIS_FULL`이 `DYNAMIC_FORMATION_BLOCK` 및 `RANDOM_STRUCTURE_MATCHED` 대비 `>= 0.015` MSE 개선(95% CI 상한 `< 0`), 또는 (2) Phase 2에서 `EVOI`가 `ENSEMBLE_DISAGREEMENT` 대비 공통 수신기 또는 동적 수신기에서 `>= 0.010` 개선(95% CI 상한 `< 0`) 및 Phase 3 `EVOI_STOP`이 `FIXED_8` 대비 유해 탐구율 감소 + `W14_B/D/F` 학습 이득 유지. **원시 행동 조합(메뉴 밖 실험 구성)은 H014에서 자동 실행하지 않으며 별도 승인이 없는 한 `NOT_TESTED`로 유지한다.**
