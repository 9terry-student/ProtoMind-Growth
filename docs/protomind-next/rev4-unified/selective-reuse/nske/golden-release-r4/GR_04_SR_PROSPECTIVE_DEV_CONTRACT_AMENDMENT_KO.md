# SR-PROSPECTIVE-DEV 계약 보완 (GR-04, AMENDMENT_DRAFT / NOT_FROZEN / NOT_APPROVED / NOT_EXECUTED)

2026-11-29 KST

- **문서 관계:** NSKE3_05(최종 초안)는 보존하며, 이 문서는 그 위에 적용하는 보완이다. 충돌하면 이 문서가 우선한다.
- **바뀌지 않는 것:** 환경 수 64, 경험 상한, 고정 대조, 정책 arm 목록, 표본 추가 금지.
- **실행 조건:** 최종 감사와 별도 사용자 승인 전에는 실행하지 않는다.

## 1. 판정기: NSKE-3.1

| 항목 | NSKE-3 | NSKE-3.1 |
|---|---|---|
| 비트 동일 credit 후보 | 결함으로 거부 | **동률로 기록**(`tie_groups`, `identical_to_control`). 같은 이름 중복, 대조를 후보로 지정, 정렬·유한성 오류는 계속 거부 |
| pooled 행의 경계 | D/W̄를 상수 정규화한 뒤 −δ, 0, +δ와 비교 | **선형화 대비**: 경계 c마다 E[D − cW]를 0과 비교 |
| 통계 규칙 | NSKE-1 (t와 bootstrap-t의 보수적 경계, Bonferroni k) | 같음 |

- **선형화 규칙(θ = E[D]/E[W], W_e = Σ_v ω_ev는 사전 행동 양):**
  - ACCEPT_REL ⇔ UCB(D + δW) < 0
  - REJECT_REL ⇔ LCB(D) > 0
  - DEFER_EQUIVALENT ⇔ LCB(D + δW) > 0 이고 UCB(D − δW) < 0
- **선형화 규칙의 성질:**
  - W가 상수면 NSKE-1과 정확히 같은 판정이다(단위 시험 N02).
  - W가 변하면 그 분산이 경계에 들어간다(N03).
  - DEFER_IMPRECISE의 n_needed는 (D + δW)/W̄ 행으로 계산한다.
- **개발 범위:** 이 변경은 감사 요구(pooled 비율의 비영 경계)를 명세로 옮긴 것이다. 새 판정기를 반복 개발한 것이 아니다. NSKE-1과 NSKE-2 원본, 계약 해시는 불변이다.
- **NSKE-3.1 CONTRACT_SHA256:** `NSKE3_1_TEST_RESULTS.json`에 기록되어 있다. 실행 전 동결 대상이다.

## 2. 환경을 독립 단위로 유지하는 PD-H4

- **cell은 독립 표본이 아니다.** 384개 결정 cell(64 환경 × 3 G × 2 bin)은 같은 환경의 cell끼리 세계 법칙, 모델 적응, 경험을 공유한다.
- **집계 방식:**
  - 모든 PD-H4 비율은 **환경 수준의 분자 a_i와 분모 n_i**로 집계한다.
  - 추론 단위는 환경 64개(family별 32)다.
- **조건부 비율과 기준값 R₀:**

| 하위 기준 | 분모 n_i (환경 i의 cell 수) | 분자 a_i | R₀ | 대립가설 |
|---|---|---|---|---|
| (b) 유해 승인 | B가 ACCEPT한 cell | TEST θ_cell(채택) > 0 | .10 | R < .10 |
| (c) 유용 승인 | 정보 충분 기회 cell | B ACCEPT이고 TEST θ_cell(채택) < −δ | .50 | R > .50 |
| (d) 적절한 유보 | 정보 불충분 cell | B DEFER | .90 | R > .90 |

- **검정(비율의 선형화):**
  - u_i = a_i − R₀·n_i로 둔다. 분모가 0인 환경도 u_i = 0으로 포함한다.
  - family별 평균 ū_F를 구하고, family 동일 가중 통계량을 쓴다.

    T = ½(ū_W1 + ū_W2) / √(¼(s²_W1/32 + s²_W2/32)), Welch 자유도

  - 경계는 t 경계와 환경 군집 bootstrap-t(family 안에서 환경 재표집, B = 9,999, seed `SRPD-H4-BOOT`) 중 **보수적인 쪽**을 쓴다.
  - 각 하위 기준은 단측 α = .0125다.
  - (b)는 상한 < 0, (c)와 (d)는 하한 > 0이어야 한다.
- **NOT_EVALUABLE:** 어느 family에서든 Σn_i = 0이면 그 하위 기준은 NOT_EVALUABLE이다.
- **정보 충분 판정:** 평가자가 TEST 이후에 판정한다. 그 cell의 실제 UPDATE 사건 수와 credit 표본 표준편차, 참 θ로 계산한 oracle 검출력(α/3)이 0.8 이상이면 정보 충분이다.
  - 이 정의는 결정에 쓰지 않으며, 실행 전에 동결한다.
  - 분모가 결과에 의존하는 문제는 인정한다. (c)와 (d)가 같은 정의를 공유하므로 분모를 유리하게 고를 수 없다. 두 분모의 합이 전체 cell이 되도록 정의를 고정한다(비기회 cell은 정보 불충분 쪽에 포함).

## 3. Rademacher 부호 진단의 위치

- **PD-H4에서 제외한다.** CALIBRATION_DIAGNOSTIC으로 보고만 한다.
- **실제 귀무 오류율의 보장이 아닌 이유:**
  1. 부호 반전 귀무는 credit 분포가 0을 중심으로 대칭이라고 가정한다. 실제 귀무(θ = 0)에서 credit이 비대칭이면 보장이 성립하지 않는다.
  2. 부호를 무작위로 뒤집으면 문맥 bin, 가중, credit 사이의 실제 의존 구조가 사라진다.
  3. 실제 오류율의 관측치는 평가자 참값으로 판정한 유해 승인 비율(b)이다.
- **보고 형식:** 환경별 귀무 승인 비율과 환경 수준 평균을 보고한다. 성공 판정에는 쓰지 않는다.

## 4. 세 가지 결과의 구분 (cell 단위 보고 라벨)

| 라벨 | 조건 | 해석 |
|---|---|---|
| USEFUL_ACCEPT | ACCEPT이고 TEST θ < −δ | 유용한 지식의 **상대적** 승인 |
| NEUTRAL_ACCEPT | ACCEPT이고 −δ ≤ θ ≤ 0 | 무해하지만 유용성 미달 |
| HARMFUL_ACCEPT | ACCEPT이고 θ > 0 | 잡음을 지식으로 오인 |
| DEFER_INSUFFICIENT | n < n_min 또는 빈 bin | **증거 부족**(정상 상태) |
| DEFER_IMPRECISE | 경계가 δ 폭 안으로 좁혀지지 않음 (n_needed 기록) | 증거 부족 + 필요 표본 예측 |
| DEFER_NO_GAIN | EQUIVALENT 또는 REJECT | 대조 대비 이득 없음 (상대 판정) |
| ABS_UNDEMONSTRATED | 단일 결과 설계 전체 | **절대 부적합은 판정하지 않는다** |

- REJECT_REL이나 DEFER_NO_GAIN을 **절대 부적합으로 읽지 않는다.**
- 절대 부적합(REJECT_ABS, ALL_INADEQUATE)은 반복 결과 설계(NSKE3_06)에서만 정의되며, fork 설계에서는 그마저도 유효하지 않다.

## 5. 실제 UPDATE 가치에 관한 주장과 sham

- **Sham의 성질:** Sham은 B와 같은 UPDATE 사건과 같은 절차를 쓰되, Y 대신 사전 BL1 수준을 쓰고 행동 정보를 쓰지 않는다. 즉 추가 경험이 0이다.
- **"실제 UPDATE가 가치를 만든다"는 주장의 조건:** 다음을 **모두** 요구한다.
  1. PD-H2(B 대 Sham, r = .98) SUPPORTED
  2. PD-H4 SUPPORTED
  3. 보조 보고: Sham의 USEFUL_ACCEPT 비율(환경 수준)이 B보다 낮을 것(기대값 ≈ 0)
- **H2 없이 H1/H3만 SUPPORTED인 경우:** "B 정책 절차가 기존 대조보다 낫다"고만 쓴다. 신규 경험의 기여로 귀속하지 않는다.

## 6. 3상태 판정

| 가설 | SUPPORTED | REFUTED | NOT_DEMONSTRATED |
|---|---|---|---|
| PD-H1–H3 | H₀: E D ≥ 0을 Holm(α = .05, 단측)으로 기각 | 반대 방향 H₀′: E[L_B − L_ctrl] ≤ 0(r = 1)을 같은 Holm 수준으로 기각. 즉 B가 대조보다 확실히 나쁨 | 그 밖 |
| PD-H4 | (b)(c)(d) 모두 통과 | (b) 하한 > .10, (c) 상한 < .50, (d) 상한 < .90 중 하나라도 성립 (α = .0125) | 그 밖 (NOT_EVALUABLE 포함) |

- REFUTED에는 사전 등록한 반대 방향 검정이 통과해야 한다. 미입증(NOT_DEMONSTRATED)을 반증(REFUTED)으로 쓰지 않는다.
- **최종 분류(사전 해석표 갱신):**

| 결과 | 분류 |
|---|---|
| H4 SUPPORTED + H2 SUPPORTED + (H1 또는 H3) SUPPORTED | ADAPTIVE_REUSE_SUPPORTED (전향 DEV 수준) |
| H4 SUPPORTED, H2 미입증 | REUSE_PROCEDURE_ONLY (신규 경험 기여 미입증) |
| H4(b)(d) 통과, (c) NOT_EVALUABLE 또는 미입증 | SAFE_ABSTENTION_ONLY |
| H4 REFUTED (b) | CALIBRATION_FAILURE |
| H1–H3 중 하나라도 REFUTED | 해당 대조 대비 REFUTED로 별도 기록 |
| 무결성 게이트 실패 | ENGINEERING_HOLD (과학 판정 없음) |

## 7. 실행 전 동결 목록 (추가분)

- **NSKE-3.1 코드와 CONTRACT_SHA256**
- **실행기 v3와 R4 adapter 해시:**
  - `sr_online3.py`, `r4_source.py`, `r4_live.py`, `evaluator_gl256.py`
  - 실제 해시는 GR_09 매니페스트에 있다.
- **TAU-Z-1 결과:** τ_z(W1), τ_z(W2). CROSS 결과를 주로 쓴다. PROXY를 쓰는 경우 라벨을 TAU_Z_PROXY로 명기한다.
- **R4-CONNECTION-1 Kaggle 층 결과:** R4_CONNECTION_QUALIFIED여야 한다.
- **SR-GOLDEN-1.1 결과:** SINGLE_RUNTIME_QUALIFIED여야 하고, 같은 fingerprint를 써야 한다.
- **평가자:** GL256 (`evaluator_gl256.py`)
- **난수 seed namespace:** 군집 bootstrap seed `SRPD-H4-BOOT`, Rademacher 진단 seed `SRPD-H4A`(평가자 전용)
- **금지:** 64환경 결과를 본 뒤 표본, 환경, lane, 경험을 추가하지 않는다. 기준, 분모 정의, R₀, α, δ를 바꾸지 않는다.
