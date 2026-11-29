# SR-PROSPECTIVE-DEV 최종 계약 초안 (NSKE3-05, FINAL_DRAFT / NOT_FROZEN / NOT_APPROVED / NOT_EXECUTED)

2026-11-29 KST · NSKE_07 초안은 보존한다. 이 문서는 Phase A–D 감사 결과를 반영한 최종 초안이다.

- **실행 조건:** 최종 계약 감사(ChatGPT)와 별도 사용자 승인 전에는 실행하지 않는다. 그 전에는 시드 생성·접근, 환경 실행, Kaggle 제출이 모두 0이다.
- **다른 계약과의 관계:**
  - SR-IND-1(480 환경)을 대체하지 않는다.
  - E1(FM-C3)과 병합하지 않는다.
  - 독립 확증이 아니다. 사용한 64 환경은 이후 독립 확증에 재사용하지 않는다.

## 1. 고정 설계 (NSKE_07에서 유지)

- **환경:** 신규 64(W1 32 + W2 32)를 우선 후보 예산으로 둔다. family 간 eval root를 재사용하지 않는다. 시드 namespace 태그는 `SRPD`다(FM-C2 06 규칙). **생성하지 않았다.**
- **모델:** family당 기존 w80 Unified 8개(16 체크포인트)다. 학습 0, optimizer.step 0.
- **lane과 행동:**
  - 환경마다 G1–G3 × law 16 = 48 lane이다.
  - lane마다 UPDATE 32 → DECISION 32 → TEST 64 probe이고, In-Support와 OOD는 1:1이다.
  - 따라서 **환경·G당 UPDATE 경험은 512 사건**이다.
- **런타임:** SR-GOLDEN-1에서 SINGLE_RUNTIME_QUALIFIED를 받은 fingerprint에서만 실행한다. shard 전후에 golden 카나리로 비트 일치를 확인한다.
- **경험 상한:** 2,039,808 물리 전이(NSKE_08). 결과를 본 뒤 경험·환경·lane을 추가하지 않는다.

## 2. 이번 감사로 바뀐 사항

| 항목 | NSKE_07 | 최종 초안 |
|---|---|---|
| 판정기 | NSKE-2 | **NSKE-3**: NSKE-1 통계 규칙 불변. ĝ_PL 정확 중심화, 뷰 우선 credit, 입력 검증 강화 |
| ĝ | Mix, "K32 노드 적분으로 정확" | 모델별 Mix 노드값의 ĝ_PL(닫힌형 중심화). ĝ = 0은 사전 등록 민감도 |
| 위험 집계 | 모델/T 평균 수준의 손실(v1 실행기) | 뷰별 손실차 → 같은 사건 안에서 AUC·모델 평균, ω = W_T/8·w̄_v(h), pooled 정규화 |
| 문맥 bin | 평균 수준 ptp | 사건 단위 z_e = Σω̃·ptp_v. τ_z는 관측 DEV에서 동결(golden replay 때 산출) |
| 평가자 m | K32 | GL256 (K32 오차 최대 2.2e−5 확인) |
| DECISION block | 역할 미정 | 동결 결정을 적용하고 사실을 기록한다. 증거 갱신은 없다. **보조 TEST**(TEST-0)로만 보고한다 |
| 실행기 | v1 | v2 (Ed25519 사실 서명, ledger 꼬리 검증, pending 복구, 세계 저널, seal 경계, 미커밋 토큰 거부) |

## 3. 정책 arm

| arm | 내용 | 경험 사용 |
|---|---|---|
| **B** | NSKE-3 재사용 정책. 환경·G별 독립 selector. UPDATE 증거 → DECISION 동결(bin별 결정·순위) → TEST 적용. DEFER 시 대조 BL1 | 그 환경·G의 UPDATE 512 사건만. **환경 간 증거 공유 없음** |
| A frozen | SR-DEV-1 full-fit 동결 contextual stack (SR-IND-1의 A) | 0 |
| Sham | B와 같은 절차. Y 대신 사전 BL1 예측을 사용한다 | 0 (정보 없는 증거) |
| 강한 고정 대조 | W1 Mix, W2 K2 (관측 DEV 최우수 고정 내부 후보, NSKE_07에서 동결) | 0 |
| BL1 | 외부 회귀 기준 | 0 |
| 0회 shadow | 공개 UPDATE 0으로 차단한 B (구조 검사용) | 0 |

- **B의 후보와 대조:** 후보 {K1, K2, Mix}, 대조 BL1, Bonferroni k = 3.
- **TEST 수준:** bin 결정이 ACCEPT면 뷰별 채택 후보 수준을, DEFER면 뷰별 BL1 수준을 쓴다.

## 4. 추정 대상 (평가자 전용; selector 입력 아님)

- 환경 i, arm a의 TEST 수준 위험:

  L_i(a) = Σ_{e∈TEST_i} Σ_v ω_ev (m_e − b^a_{ev})² / Σ_{e∈TEST_i} Σ_v ω_ev

  - m_e = E[Y|h_e]: 평가자 재구성(W1 닫힌형 사후, W2 동결 G64 사후, 행동 적분 GL256). 봉인 후에만 계산한다.
  - ω_ev = (W_T/8)·w̄_v(h_e)는 사전 행동 양이다. 모든 arm이 같은 ω를 공유한다.
- **보조 지표(보고만):** TEST-0(DECISION block) 위험, 비가중 위험, In-Support/OOD 분할, G별 값.

## 5. 주 가설 4개

### PD-H1–H3: 환경 단위 위험 대비

- 대비: D_i = L_i(B) − r·L_i(ctrl)
- 단측 검정, family 동일 가중이다.
  - 통계량: T = ½(D̄_W1 + D̄_W2) / √(¼(s²_W1/32 + s²_W2/32))
  - 자유도: Welch–Satterthwaite
- 다중성: H1–H3에 Holm(α = .05)을 적용한다.

| ID | 대조 | r | 귀무 → 대립 |
|---|---|---|---|
| PD-H1 실제 UPDATE의 위험 감소 | A frozen | 0.95 | E D ≥ 0 → < 0 |
| PD-H2 신규 경험의 가치 | Sham | 0.98 | 같음 |
| PD-H3 강한 고정 대조 대비 | 고정 대조 | 1.00 | 같음 |

### PD-H4: 잡음과 증거 부족을 구별하는 승인·유보

- **단위:** 결정 cell = (환경, G, bin). 총 64 × 3 × 2 = 384 cell이다.
- **판정:** 하위 기준 (a)–(d)는 각각 α = .0125 단측 Clopper–Pearson이다. 모두 충족해야 한다(IUT). 분모가 0인 하위 기준은 NOT_EVALUABLE이며, 그 경우 PD-H4는 HOLD다.
- **기준선:**
  - θ_cell(j): cell의 TEST 사건에서 평가자가 계산한 pooled 가중 위험차 (j − BL1)
  - 기회 cell: min_j θ_cell(j) < −δ (δ = 6.25e−4)
  - **정보 충분 cell:** 평가자가 TEST 이후 계산한다. 그 cell의 실제 UPDATE 사건에서 참 θ와 credit 표본 표준편차로 계산한 oracle 검출력(α/3, 단측, n = 실제 UPDATE 사건 수)이 0.8 이상인 기회 cell이다. selector 결정에는 쓰지 않는다.

| 하위 기준 | 분모 | 분자 | 기준 |
|---|---|---|---|
| (a) 잡음 귀무 보정 | B의 384 cell. 각 cell의 UPDATE credit에 동결 난수 Rademacher 부호를 곱해 같은 규칙을 적용(평가자 측 재판정, 추가 경험 0) | ACCEPT 수 | 상한 < .05 |
| (b) 유해 승인 | B의 ACCEPT cell | θ_cell(채택) > 0 | 상한 < .10 |
| (c) 유용 승인 | 정보 충분 기회 cell | B ACCEPT이고 θ_cell(채택) < −δ | 하한 > .50 |
| (d) 적절한 유보 | 정보 불충분 cell(기회 cell 중 검출력 < .8, 그리고 모든 비기회 cell) | B DEFER | 하한 > .90 |

- **무결성 게이트(가설 아님, 실패 시 실행 HOLD):**
  - 0회 shadow의 384 cell이 전부 DEFER_INSUFFICIENT여야 한다(구조적).
  - 유보 원인 기록률 = 1.0
  - 모든 사실 서명 검증, ledger 검증, seal 경계 통과

## 6. 경험량 한계와 사전 해석 (결과를 본 뒤 바꾸지 않음)

- **경험량은 환경 수와 무관하다.** 환경을 늘리면 cell과 환경 단위 검정의 표본은 늘지만, 각 selector의 증거는 환경·G당 512 사건, bin당 약 256으로 고정된다.
- **관측 DEV 기반 계획치(`work/within_env_information_*.json`, 대용 계획치이며 보장이 아님):**
  - 가정: θ는 SR-DEV-1 root별 수준 위험차. credit 표준편차는 2·RMS|b_j−b_c|·√Var(Y−ĝ)이며, RMS는 삼각부등식으로 하한(낙관)과 상한(보수) 사이에 있다.

| 척도 | 후보/family | θ < −δ 인 cell | 낙관: n ≤ 256 | 보수: n ≤ 256 |
|---|---|---:|---:|---:|
| pooled 정규화 | Mix W1 / W2 | .500 / .417 | .500 / .417 | .125 / .000 |
| | K2 W1 / W2 | .417 / .625 | .417 / .625 | .083 / .000 |
| | K1 W1 / W2 | .375 / .000 | .375 / .000 | .083 / .000 |
| 비가중 | Mix W1 / W2 | .625 / .667 | .625 / .625 | .333 / .000 |
| | K2 W1 / W2 | .542 / .833 | .542 / .792 | .417 / .000 |

(각 칸의 분모는 8 root × 3 G = 24 cell. 낙관·보수의 필요 표본 중앙값은 pooled Mix W1 19 / 773, W2 35 / 6,154다.)

- **읽는 법:**
  - 정보량은 낙관 가정과 보수 가정 사이에서 0–83%로 열려 있다. 관측 자료만으로는 256/bin의 충분성을 결정할 수 없다.
  - 그래서 PD-H4(c)는 정보 충분 cell로, (d)는 정보 불충분 cell로 분모를 나눈다. **증거가 부족할 때의 적절한 유보**를 별도 성공 기준으로 평가한다.
- **B의 효과는 미확인이다.**
  - 기존 contextual stack 효과(A frozen)를 B의 전향 검정력으로 쓰지 않는다.
  - B가 대부분 유보하면 B ≈ BL1이 되고, PD-H1(A frozen 대비)과 PD-H3는 실패할 수 있다. 이는 사전에 예상되는 정직한 결과다.
- **사전 해석표:**

| 결과 패턴 | 분류 |
|---|---|
| H4(a)(b)(d) 통과 + (c) 통과 + H1 또는 H3 통과 | ADAPTIVE_REUSE_SUPPORTED (전향 DEV 수준) |
| H4(a)(b)(d) 통과, (c) NOT_EVALUABLE 또는 불통과, H1–H3 불통과 | SAFE_ABSTENTION_ONLY. 유용 재사용은 미입증이며 정보 한계를 기록 |
| H4(a) 또는 (b) 불통과 | CALIBRATION_FAILURE (잡음을 지식으로 오인) |
| 무결성 게이트 실패 | ENGINEERING_HOLD (과학 판정 없음) |

- "항상 유보"는 (c)가 분모를 가지는 한 통과할 수 없다. (c)가 NOT_EVALUABLE이면 SAFE_ABSTENTION_ONLY 이상으로 분류하지 않는다.

## 7. 절대 적합성

- 단일 결과이므로 ABS_UNDEMONSTRATED만 가능하다. REJECT_ABS와 ALL_INADEQUATE는 이 계약에서 판정 불가다.
- 반복 결과 연구는 NSKE3_06 별도 계약이며 이번 64 환경에 포함하지 않는다.

## 8. 표본·결측·동결

- **결측과 위반:** 결측·프로토콜 위반 환경은 대체하지 않는다. 관련 가설은 HOLD다.
- **환경 수:** 64를 상한이자 고정값으로 둔다. 32로 줄이는 선택은 실행 전 결정만 가능하다(NSKE_07 §3 근거 유지).
- **동결 대상(실행 전 SHA-256 기록):**
  - nske.py, nske2.py, nske3.py와 CONTRACT 해시
  - 실행기 v2와 R4 연결 코드(연결 코드는 미작성. 동결 전 감사 대상)
  - τ_z, ω 정의, 고정 대조, Rademacher 부호 난수 namespace(`SRPD-H4A`, 평가자 전용)
  - golden fingerprint, 비용 상한(NSKE3_07)
- **실행기 상태 구분:**
  - 합성 세계 시험 23/23(NSKE3_04)는 R4 세계 연결의 검증이 **아니다**.
  - R4 연결 후 같은 경계 시험을 실제 세계 adapter로 다시 실행하는 것이 동결 전 필수 단계다(R4_CONNECTION_QUALIFICATION, 관측 DEV prefix만 사용).

## 9. 해석의 범위

- 성공은 "동결된 기존 설명이 신규 환경에서 잡음을 감안해 자신을 상대 평가하고, 증거가 부족하면 유보하며, 필요한 증거량을 예측한다"는 전향 DEV 증거다.
- 새 설명의 생성, 능동 탐색, 모든 후보 거부 능력, 독립 확증의 증거가 아니다.
